import numpy as np
from scipy.optimize import least_squares
from scipy.signal import correlate, correlation_lags
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import time
import math

from .iq_data import IQDataBatch
from .interference_detection import InterferenceEvent

SPEED_OF_LIGHT = 299792458.0
EARTH_RADIUS = 6371000.0


@dataclass
class StationPosition:
    station_id: str
    latitude: float
    longitude: float
    altitude: float
    active: bool = True

    def to_ecef(self) -> np.ndarray:
        lat_rad = math.radians(self.latitude)
        lon_rad = math.radians(self.longitude)

        a = 6378137.0
        f = 1 / 298.257223563
        e2 = 1 - (1 - f) ** 2

        N = a / math.sqrt(1 - e2 * math.sin(lat_rad) ** 2)

        x = (N + self.altitude) * math.cos(lat_rad) * math.cos(lon_rad)
        y = (N + self.altitude) * math.cos(lat_rad) * math.sin(lon_rad)
        z = (N * (1 - e2) + self.altitude) * math.sin(lat_rad)

        return np.array([x, y, z])

    @staticmethod
    def from_ecef(x: float, y: float, z: float) -> Tuple[float, float, float]:
        a = 6378137.0
        f = 1 / 298.257223563
        e2 = 1 - (1 - f) ** 2

        p = math.sqrt(x ** 2 + y ** 2)
        theta = math.atan2(z * a, p * (1 - e2) * a)

        lon = math.atan2(y, x)
        lat = math.atan2(
            z + e2 * (1 - e2) * a * math.sin(theta) ** 3,
            p - e2 * a * math.cos(theta) ** 3
        )

        N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        alt = p / math.cos(lat) - N

        return math.degrees(lat), math.degrees(lon), alt


@dataclass
class TDOAMeasurement:
    station_id_1: str
    station_id_2: str
    tdoa_seconds: float
    tdoa_uncertainty: float = 1e-7

    @property
    def distance_difference(self) -> float:
        return self.tdoa_seconds * SPEED_OF_LIGHT


@dataclass
class LocalizationResult:
    success: bool
    message: str
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0
    latitude_error: float = 0.0
    longitude_error: float = 0.0
    num_stations_used: int = 0
    rmse: float = 0.0
    event_id: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            'success': self.success,
            'message': self.message,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'altitude': self.altitude,
            'latitude_error': self.latitude_error,
            'longitude_error': self.longitude_error,
            'num_stations_used': self.num_stations_used,
            'rmse': self.rmse,
            'event_id': self.event_id,
        }


class TDOACalculator:
    def __init__(self):
        pass

    def compute_tdoa(self, batch1: IQDataBatch, batch2: IQDataBatch,
                    target_freq: Optional[float] = None) -> TDOAMeasurement:
        signal1 = batch1.complex_samples
        signal2 = batch2.complex_samples

        if target_freq is not None:
            signal1 = self._filter_signal(signal1, batch1.sample_rate, target_freq)
            signal2 = self._filter_signal(signal2, batch2.sample_rate, target_freq)

        min_len = min(len(signal1), len(signal2))
        signal1 = signal1[:min_len]
        signal2 = signal2[:min_len]

        signal1_norm = signal1 / (np.std(signal1) + 1e-12)
        signal2_norm = signal2 / (np.std(signal2) + 1e-12)

        correlation = correlate(signal2_norm, signal1_norm, mode='full', method='fft')
        lags = correlation_lags(len(signal2_norm), len(signal1_norm), mode='full')

        max_idx = np.argmax(np.abs(correlation))
        sample_lag = lags[max_idx]

        tdoa = sample_lag / batch1.sample_rate

        uncertainty = self._estimate_uncertainty(correlation, max_idx, batch1.sample_rate)

        return TDOAMeasurement(
            station_id_1=batch1.station_id,
            station_id_2=batch2.station_id,
            tdoa_seconds=float(tdoa),
            tdoa_uncertainty=uncertainty
        )

    def _filter_signal(self, signal: np.ndarray, sample_rate: float,
                       target_freq: float, bandwidth: float = 1e5) -> np.ndarray:
        n = len(signal)
        freqs = np.fft.fftfreq(n, 1 / sample_rate)

        fft_signal = np.fft.fft(signal)

        mask = np.abs(freqs - target_freq) < bandwidth / 2
        fft_filtered = fft_signal * mask

        return np.fft.ifft(fft_filtered)

    def _estimate_uncertainty(self, correlation: np.ndarray, max_idx: int,
                              sample_rate: float) -> float:
        peak = np.abs(correlation[max_idx])

        half_max = peak / np.sqrt(2)

        left_idx = max_idx
        while left_idx > 0 and np.abs(correlation[left_idx]) > half_max:
            left_idx -= 1

        right_idx = max_idx
        while right_idx < len(correlation) - 1 and np.abs(correlation[right_idx]) > half_max:
            right_idx += 1

        width_samples = max(right_idx - left_idx, 2)
        uncertainty = width_samples / (2 * sample_rate * peak)

        return max(uncertainty, 1e-9)


class TDOALocalizer:
    def __init__(self):
        self.calculator = TDOACalculator()
        self.stations: Dict[str, StationPosition] = {}

    def register_station(self, position: StationPosition) -> None:
        self.stations[position.station_id] = position

    def get_station_position(self, station_id: str) -> Optional[StationPosition]:
        return self.stations.get(station_id)

    def localize(self, measurements: List[TDOAMeasurement], event_id: Optional[int] = None) -> LocalizationResult:
        start_time = time.time()

        station_ids = set()
        for m in measurements:
            station_ids.add(m.station_id_1)
            station_ids.add(m.station_id_2)

        available_stations = [sid for sid in station_ids if sid in self.stations]
        num_stations = len(available_stations)

        if num_stations < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 stations, only {num_stations} available with valid positions",
                num_stations_used=num_stations,
                event_id=event_id
            )

        valid_measurements = []
        for m in measurements:
            if m.station_id_1 in self.stations and m.station_id_2 in self.stations:
                valid_measurements.append(m)

        if len(valid_measurements) < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 valid TDOA measurements, only {len(valid_measurements)} available",
                num_stations_used=num_stations,
                event_id=event_id
            )

        station_ecef = {}
        for sid in available_stations:
            station_ecef[sid] = self.stations[sid].to_ecef()

        ref_station = available_stations[0]
        ref_pos = station_ecef[ref_station]

        equations = []
        for m in valid_measurements:
            if m.station_id_1 == ref_station:
                pos1 = ref_pos
                pos2 = station_ecef[m.station_id_2]
                tdoa = m.tdoa_seconds
                equations.append((pos1, pos2, tdoa))
            elif m.station_id_2 == ref_station:
                pos1 = ref_pos
                pos2 = station_ecef[m.station_id_1]
                tdoa = -m.tdoa_seconds
                equations.append((pos1, pos2, tdoa))
            else:
                pos1 = station_ecef[m.station_id_1]
                pos2 = station_ecef[m.station_id_2]
                tdoa = m.tdoa_seconds
                equations.append((pos1, pos2, tdoa))

        initial_guess = self._get_initial_guess(available_stations, station_ecef)

        try:
            result = least_squares(
                self._residuals,
                initial_guess,
                args=(equations, station_ecef, ref_station),
                method='lm',
                max_nfev=1000
            )

            if not result.success and result.status < 2:
                result = least_squares(
                    self._residuals,
                    initial_guess,
                    args=(equations, station_ecef, ref_station),
                    method='trf',
                    bounds=([-1e8, -1e8, -1e8], [1e8, 1e8, 1e8]),
                    max_nfev=2000
                )

            x, y, z = result.x
            lat, lon, alt = StationPosition.from_ecef(x, y, z)

            rmse = float(np.sqrt(np.mean(result.fun ** 2)))

            lat_err, lon_err = self._estimate_errors(result, x, y, z)

            elapsed = time.time() - start_time

            return LocalizationResult(
                success=True,
                message=f"Localization completed in {elapsed * 1000:.2f}ms",
                latitude=float(lat),
                longitude=float(lon),
                altitude=float(max(alt, 0.0)),
                latitude_error=lat_err,
                longitude_error=lon_err,
                num_stations_used=num_stations,
                rmse=rmse,
                event_id=event_id
            )

        except Exception as e:
            return LocalizationResult(
                success=False,
                message=f"Localization failed: {str(e)}",
                num_stations_used=num_stations,
                event_id=event_id
            )

    def _get_initial_guess(self, station_ids: List[str],
                           station_ecef: Dict[str, np.ndarray]) -> np.ndarray:
        positions = np.array([station_ecef[sid] for sid in station_ids])
        return np.mean(positions, axis=0)

    def _residuals(self, pos: np.ndarray, equations: List,
                   station_ecef: Dict[str, np.ndarray], ref_station: str) -> np.ndarray:
        x, y, z = pos
        source_pos = np.array([x, y, z])

        residuals = []
        for pos1, pos2, tdoa in equations:
            dist1 = np.linalg.norm(source_pos - pos1)
            dist2 = np.linalg.norm(source_pos - pos2)

            predicted_tdoa = (dist2 - dist1) / SPEED_OF_LIGHT
            residuals.append(predicted_tdoa - tdoa)

        return np.array(residuals)

    def _estimate_errors(self, result, x: float, y: float, z: float) -> Tuple[float, float]:
        try:
            if result.jac is not None and hasattr(result, 'cost'):
                J = result.jac
                n = len(result.fun)
                p = 3

                if n > p:
                    try:
                        cov = np.linalg.inv(J.T @ J) * (result.cost / (n - p))
                        ecef_std = np.sqrt(np.diag(cov))
                    except np.linalg.LinAlgError:
                        ecef_std = np.array([100.0, 100.0, 100.0])
                else:
                    ecef_std = np.array([100.0, 100.0, 100.0])
            else:
                ecef_std = np.array([100.0, 100.0, 100.0])
        except Exception:
            ecef_std = np.array([100.0, 100.0, 100.0])

        lat, lon, _ = StationPosition.from_ecef(x, y, z)
        lat_rad = math.radians(lat)
        lon_rad = math.radians(lon)

        dx, dy, dz = ecef_std

        dlat_dx = -math.sin(lat_rad) * math.cos(lon_rad) / (EARTH_RADIUS + z)
        dlat_dy = -math.sin(lat_rad) * math.sin(lon_rad) / (EARTH_RADIUS + z)
        dlat_dz = math.cos(lat_rad) / (EARTH_RADIUS + z)

        dlon_dx = -math.sin(lon_rad) / (EARTH_RADIUS * math.cos(lat_rad))
        dlon_dy = math.cos(lon_rad) / (EARTH_RADIUS * math.cos(lat_rad))
        dlon_dz = 0.0

        lat_var = (dlat_dx * dx) ** 2 + (dlat_dy * dy) ** 2 + (dlat_dz * dz) ** 2
        lon_var = (dlon_dx * dx) ** 2 + (dlon_dy * dy) ** 2 + (dlon_dz * dz) ** 2

        lat_err = math.degrees(math.sqrt(lat_var))
        lon_err = math.degrees(math.sqrt(lon_var))

        return float(lat_err), float(lon_err)

    def localize_from_batches(self, batches: Dict[str, IQDataBatch],
                              target_freq: Optional[float] = None,
                              event_id: Optional[int] = None) -> LocalizationResult:
        if len(batches) < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 station batches, got {len(batches)}",
                num_stations_used=len(batches),
                event_id=event_id
            )

        measurements = []
        station_ids = list(batches.keys())

        for i in range(len(station_ids)):
            for j in range(i + 1, len(station_ids)):
                m = self.calculator.compute_tdoa(
                    batches[station_ids[i]],
                    batches[station_ids[j]],
                    target_freq
                )
                measurements.append(m)

        return self.localize(measurements, event_id)
