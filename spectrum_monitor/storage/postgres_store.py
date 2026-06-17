import json
import numpy as np
from typing import List, Dict, Optional, Any
from contextlib import contextmanager
import time

from ..config import config

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor, execute_values
    PG_AVAILABLE = True
except ImportError:
    PG_AVAILABLE = False

from ..backend.spectrum_sensing import SpectrumOccupancy, PSDResult
from ..backend.interference_detection import InterferenceEvent
from ..backend.tdoa_localization import LocalizationResult, StationPosition


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS monitoring_stations (
    station_id VARCHAR(64) PRIMARY KEY,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    altitude DOUBLE PRECISION DEFAULT 0,
    active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP
);

CREATE TABLE IF NOT EXISTS iq_data_batches (
    batch_id BIGSERIAL PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL REFERENCES monitoring_stations(station_id),
    start_timestamp BIGINT NOT NULL,
    end_timestamp BIGINT NOT NULL,
    center_frequency DOUBLE PRECISION NOT NULL,
    sample_rate DOUBLE PRECISION NOT NULL,
    num_samples INTEGER NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_iq_station_time ON iq_data_batches (station_id, start_timestamp);

CREATE TABLE IF NOT EXISTS psd_measurements (
    psd_id BIGSERIAL PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL REFERENCES monitoring_stations(station_id),
    timestamp BIGINT NOT NULL,
    center_frequency DOUBLE PRECISION NOT NULL,
    sample_rate DOUBLE PRECISION NOT NULL,
    noise_floor DOUBLE PRECISION NOT NULL,
    freq_start DOUBLE PRECISION NOT NULL,
    freq_end DOUBLE PRECISION NOT NULL,
    num_points INTEGER NOT NULL,
    frequencies BYTEA,
    power_db BYTEA,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_psd_station_time ON psd_measurements (station_id, timestamp);

CREATE TABLE IF NOT EXISTS spectrum_occupancy (
    occupancy_id BIGSERIAL PRIMARY KEY,
    station_id VARCHAR(64) REFERENCES monitoring_stations(station_id),
    timestamp BIGINT NOT NULL,
    freq_min DOUBLE PRECISION NOT NULL,
    freq_max DOUBLE PRECISION NOT NULL,
    total_occupied_bw DOUBLE PRECISION NOT NULL,
    occupancy_ratio DOUBLE PRECISION NOT NULL,
    bands JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_occupancy_time ON spectrum_occupancy (timestamp);

CREATE TABLE IF NOT EXISTS interference_events (
    event_id BIGSERIAL PRIMARY KEY,
    timestamp BIGINT NOT NULL,
    frequency DOUBLE PRECISION NOT NULL,
    bandwidth DOUBLE PRECISION NOT NULL,
    power_db DOUBLE PRECISION NOT NULL,
    baseline_power_db DOUBLE PRECISION NOT NULL,
    power_increase_db DOUBLE PRECISION NOT NULL,
    station_ids VARCHAR(64)[] NOT NULL,
    severity VARCHAR(16) NOT NULL,
    localized BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_interference_time_freq ON interference_events (timestamp, frequency);
CREATE INDEX IF NOT EXISTS idx_interference_severity ON interference_events (severity);

CREATE TABLE IF NOT EXISTS localization_results (
    loc_id BIGSERIAL PRIMARY KEY,
    event_id BIGINT REFERENCES interference_events(event_id),
    success BOOLEAN NOT NULL,
    message TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    altitude DOUBLE PRECISION,
    latitude_error DOUBLE PRECISION,
    longitude_error DOUBLE PRECISION,
    num_stations_used INTEGER,
    rmse DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_localization_event ON localization_results (event_id);
CREATE INDEX IF NOT EXISTS idx_localization_time ON localization_results (created_at);
"""


class PostgresStorage:
    def __init__(self, connection_string: Optional[str] = None):
        self.connection_string = connection_string or config.pg_connection_string
        self._conn = None

    def connect(self):
        if not PG_AVAILABLE:
            raise RuntimeError("psycopg2 is not installed. PostgreSQL support is unavailable.")
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self.connection_string)
        return self._conn

    def close(self):
        if self._conn and not self._conn.closed:
            self._conn.close()
            self._conn = None

    @contextmanager
    def cursor(self, cursor_factory=RealDictCursor):
        conn = self.connect()
        cur = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def initialize_schema(self):
        with self.cursor() as cur:
            for statement in SCHEMA_SQL.split(';'):
                statement = statement.strip()
                if statement:
                    cur.execute(statement)

    def register_station(self, station: StationPosition):
        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO monitoring_stations (station_id, latitude, longitude, altitude, active, last_seen)
                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (station_id) DO UPDATE SET
                    latitude = EXCLUDED.latitude,
                    longitude = EXCLUDED.longitude,
                    altitude = EXCLUDED.altitude,
                    active = EXCLUDED.active,
                    last_seen = CURRENT_TIMESTAMP
            """, (station.station_id, station.latitude, station.longitude, station.altitude, station.active))

    def get_station(self, station_id: str) -> Optional[Dict]:
        with self.cursor() as cur:
            cur.execute("SELECT * FROM monitoring_stations WHERE station_id = %s", (station_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_all_stations(self) -> List[Dict]:
        with self.cursor() as cur:
            cur.execute("SELECT * FROM monitoring_stations ORDER BY station_id")
            return [dict(row) for row in cur.fetchall()]

    def insert_iq_batch(self, station_id: str, start_timestamp: int, end_timestamp: int,
                        center_frequency: float, sample_rate: float, num_samples: int) -> int:
        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO iq_data_batches (station_id, start_timestamp, end_timestamp,
                    center_frequency, sample_rate, num_samples)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING batch_id
            """, (station_id, start_timestamp, end_timestamp, center_frequency, sample_rate, num_samples))
            return cur.fetchone()['batch_id']

    def insert_psd(self, psd: PSDResult) -> int:
        freqs_bytes = psd.frequencies.astype(np.float64).tobytes()
        power_bytes = psd.power_db.astype(np.float64).tobytes()

        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO psd_measurements (station_id, timestamp, center_frequency,
                    sample_rate, noise_floor, freq_start, freq_end, num_points, frequencies, power_db)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING psd_id
            """, (
                psd.station_id, psd.timestamp, psd.center_frequency,
                psd.sample_rate, psd.noise_floor,
                float(psd.frequencies[0]), float(psd.frequencies[-1]),
                psd.num_points, freqs_bytes, power_bytes
            ))
            return cur.fetchone()['psd_id']

    def get_psd(self, station_id: str, timestamp: int) -> Optional[Dict]:
        with self.cursor() as cur:
            cur.execute("""
                SELECT * FROM psd_measurements
                WHERE station_id = %s AND timestamp <= %s
                ORDER BY timestamp DESC LIMIT 1
            """, (station_id, timestamp))
            row = cur.fetchone()
            if row:
                data = dict(row)
                if data['frequencies']:
                    data['frequencies'] = np.frombuffer(data['frequencies'], dtype=np.float64)
                if data['power_db']:
                    data['power_db'] = np.frombuffer(data['power_db'], dtype=np.float64)
                return data
            return None

    def insert_occupancy(self, occupancy: SpectrumOccupancy) -> int:
        bands_json = json.dumps([{
            k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in band.items()
        } for band in occupancy.bands])

        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO spectrum_occupancy (station_id, timestamp, freq_min, freq_max,
                    total_occupied_bw, occupancy_ratio, bands)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                RETURNING occupancy_id
            """, (
                occupancy.station_id, occupancy.timestamp,
                occupancy.freq_min, occupancy.freq_max,
                occupancy.total_occupied_bw, occupancy.occupancy_ratio,
                bands_json
            ))
            return cur.fetchone()['occupancy_id']

    def insert_interference_event(self, event: InterferenceEvent) -> int:
        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO interference_events (timestamp, frequency, bandwidth,
                    power_db, baseline_power_db, power_increase_db, station_ids, severity, localized)
                VALUES (%s, %s, %s, %s, %s, %s, %s::varchar(64)[], %s, %s)
                RETURNING event_id
            """, (
                event.timestamp, event.frequency, event.bandwidth,
                event.power_db, event.baseline_power_db, event.power_increase_db,
                event.station_ids, event.severity, event.localized
            ))
            return cur.fetchone()['event_id']

    def query_interference_events(self, start_time: Optional[int] = None,
                                   end_time: Optional[int] = None,
                                   freq_min: Optional[float] = None,
                                   freq_max: Optional[float] = None,
                                   severity: Optional[str] = None,
                                   limit: int = 100) -> List[Dict]:
        query = "SELECT * FROM interference_events WHERE 1=1"
        params = []

        if start_time:
            query += " AND timestamp >= %s"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= %s"
            params.append(end_time)
        if freq_min:
            query += " AND frequency >= %s"
            params.append(freq_min)
        if freq_max:
            query += " AND frequency <= %s"
            params.append(freq_max)
        if severity:
            query += " AND severity = %s"
            params.append(severity)

        query += " ORDER BY timestamp DESC LIMIT %s"
        params.append(limit)

        with self.cursor() as cur:
            cur.execute(query, params)
            return [dict(row) for row in cur.fetchall()]

    def insert_localization_result(self, result: LocalizationResult) -> int:
        with self.cursor() as cur:
            cur.execute("""
                INSERT INTO localization_results (event_id, success, message,
                    latitude, longitude, altitude, latitude_error, longitude_error,
                    num_stations_used, rmse)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING loc_id
            """, (
                result.event_id, result.success, result.message,
                result.latitude, result.longitude, result.altitude,
                result.latitude_error, result.longitude_error,
                result.num_stations_used, result.rmse
            ))
            return cur.fetchone()['loc_id']

    def query_localization_history(self, start_time: Optional[int] = None,
                                    end_time: Optional[int] = None,
                                    limit: int = 100) -> List[Dict]:
        query = "SELECT * FROM localization_results WHERE 1=1"
        params = []

        if start_time:
            query += " AND created_at >= to_timestamp(%s::bigint / 1000000000)"
            params.append(start_time)
        if end_time:
            query += " AND created_at <= to_timestamp(%s::bigint / 1000000000)"
            params.append(end_time)

        query += " ORDER BY created_at DESC LIMIT %s"
        params.append(limit)

        with self.cursor() as cur:
            cur.execute(query, params)
            return [dict(row) for row in cur.fetchall()]

    def get_occupancy_stats(self, start_time: int, end_time: int) -> Dict:
        with self.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*) as total_measurements,
                    AVG(occupancy_ratio) as avg_occupancy,
                    AVG(total_occupied_bw) as avg_occupied_bw,
                    MIN(occupancy_ratio) as min_occupancy,
                    MAX(occupancy_ratio) as max_occupancy
                FROM spectrum_occupancy
                WHERE timestamp BETWEEN %s AND %s
            """, (start_time, end_time))
            row = cur.fetchone()
            return dict(row) if row else {}

    def get_occupancy_history(self,
                              station_id: Optional[str] = None,
                              hours: float = 24.0,
                              freq_min: Optional[float] = None,
                              freq_max: Optional[float] = None,
                              limit: Optional[int] = None) -> List[Dict]:
        end_time = int(time.time() * 1e9)
        start_time = end_time - int(hours * 3600 * 1e9)

        query = "SELECT * FROM spectrum_occupancy WHERE timestamp >= %s AND timestamp <= %s"
        params = [start_time, end_time]

        if station_id:
            query += " AND station_id = %s"
            params.append(station_id)

        if freq_min:
            query += " AND freq_max >= %s"
            params.append(freq_min)

        if freq_max:
            query += " AND freq_min <= %s"
            params.append(freq_max)

        query += " ORDER BY timestamp ASC"

        if limit:
            query += " LIMIT %s"
            params.append(limit)

        with self.cursor() as cur:
            cur.execute(query, params)
            results = []
            for row in cur.fetchall():
                data = dict(row)
                if data.get('bands'):
                    if isinstance(data['bands'], str):
                        data['bands'] = json.loads(data['bands'])
                results.append(data)
            return results
