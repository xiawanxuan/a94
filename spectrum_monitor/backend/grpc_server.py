import sys
import os
import time
import numpy as np
from concurrent import futures
from typing import Dict, List

try:
    import grpc
    from . import spectrum_pb2
    from . import spectrum_pb2_grpc
    GRPC_AVAILABLE = True
except ImportError:
    GRPC_AVAILABLE = False

from ..config import config
from ..backend.iq_data import IQDataImporter, IQDataBatch
from ..backend.spectrum_sensing import SpectrumProcessor
from ..backend.interference_detection import InterferenceDetector
from ..backend.tdoa_localization import TDOALocalizer, StationPosition, TDOAMeasurement
from ..storage.postgres_store import PostgresStorage
from ..storage.redis_cache import RedisCache


class IQDataServiceServicer:
    def __init__(self, importer: IQDataImporter, processor: SpectrumProcessor,
                 detector: InterferenceDetector, storage: PostgresStorage,
                 cache: RedisCache, localizer: TDOALocalizer):
        self.importer = importer
        self.processor = processor
        self.detector = detector
        self.storage = storage
        self.cache = cache
        self.localizer = localizer
        self._station_batches: Dict[str, IQDataBatch] = {}

    def StreamIQData(self, request_iterator, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        total_samples = 0
        last_station_id = None

        for chunk in request_iterator:
            i_data = np.array(chunk.i_data, dtype=np.float32)
            q_data = np.array(chunk.q_data, dtype=np.float32)

            batch = self.importer.import_arrays(
                i_data, q_data,
                station_id=chunk.station_id,
                center_frequency=chunk.center_frequency,
                sample_rate=chunk.sample_rate,
                start_timestamp=chunk.timestamp
            )

            self._process_batch(batch)
            total_samples += batch.num_samples
            last_station_id = chunk.station_id

        return spectrum_pb2.StreamStatus(
            success=True,
            message=f"Received {total_samples} samples",
            samples_received=total_samples
        )

    def SendIQData(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        i_data = np.array(request.i_data, dtype=np.float32)
        q_data = np.array(request.q_data, dtype=np.float32)

        batch = self.importer.import_arrays(
            i_data, q_data,
            station_id=request.station_id,
            center_frequency=request.center_frequency,
            sample_rate=request.sample_rate,
            start_timestamp=request.start_timestamp
        )

        self._process_batch(batch)

        batch_id = self.storage.insert_iq_batch(
            batch.station_id, batch.start_timestamp, batch.end_timestamp,
            batch.center_frequency, batch.sample_rate, batch.num_samples
        )

        return spectrum_pb2.SendStatus(
            success=True,
            message=f"Batch processed: {batch.num_samples} samples",
            batch_id=batch_id
        )

    def GetStationStatus(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        station_id = request.station_id
        station = self.storage.get_station(station_id)

        if not station:
            return spectrum_pb2.StationStatus(
                station_id=station_id,
                online=False,
                last_seen=0
            )

        cache_status = self.cache.get_station_status(station_id)
        last_seen = cache_status.get('last_update', 0) if cache_status else 0
        current_band = cache_status.get('frequency_band', '') if cache_status else ''

        return spectrum_pb2.StationStatus(
            station_id=station_id,
            online=station.get('active', False),
            last_seen=last_seen,
            latitude=station.get('latitude', 0.0),
            longitude=station.get('longitude', 0.0),
            altitude=station.get('altitude', 0.0),
            total_samples=0,
            current_frequency_band=current_band
        )

    def _process_batch(self, batch: IQDataBatch):
        self._station_batches[batch.station_id] = batch

        self.cache.update_station_heartbeat(batch.station_id)

        psd = self.processor.compute_psd(batch)
        self.storage.insert_psd(psd)

        freq_list = psd.frequencies.tolist()
        power_list = psd.power_db.tolist()
        self.cache.set_realtime_psd(
            batch.station_id, freq_list, power_list,
            psd.noise_floor, psd.timestamp
        )

        occupancy = self.processor.detect_occupancy(psd)
        self.storage.insert_occupancy(occupancy)
        self.cache.set_spectrum_occupancy(batch.station_id, psd.timestamp, {
            'timestamp': occupancy.timestamp,
            'freq_min': occupancy.freq_min,
            'freq_max': occupancy.freq_max,
            'total_occupied_bw': occupancy.total_occupied_bw,
            'occupancy_ratio': occupancy.occupancy_ratio,
            'bands': occupancy.bands
        })

        events = self.detector.detect(psd)
        for event in events:
            event_id = self.storage.insert_interference_event(event)
            event.event_id = event_id
            self.cache.set_interference_event(event_id, event.to_dict())

            if len(event.station_ids) >= 3:
                self._try_localize(event)

    def _try_localize(self, event):
        station_batches = {
            sid: self._station_batches[sid]
            for sid in event.station_ids
            if sid in self._station_batches
        }

        if len(station_batches) >= 3:
            result = self.localizer.localize_from_batches(
                station_batches, event.frequency, event.event_id
            )
            if result.success:
                self.storage.insert_localization_result(result)
                self.cache.set_localization_result(event.event_id, result.to_dict())


class SpectrumServiceServicer:
    def __init__(self, processor: SpectrumProcessor, detector: InterferenceDetector,
                 storage: PostgresStorage, cache: RedisCache):
        self.processor = processor
        self.detector = detector
        self.storage = storage
        self.cache = cache

    def GetSpectrumOccupancy(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        start_time = request.start_time or (time.time_ns() - 3600 * int(1e9))
        end_time = request.end_time or time.time_ns()

        station_ids = list(request.station_ids) if request.station_ids else []

        if station_ids:
            recent = []
            for sid in station_ids:
                recent.extend(self.cache.get_recent_occupancy(sid))
        else:
            recent = []

        if recent:
            latest = recent[0]
            bands = [
                spectrum_pb2.OccupancyBand(
                    freq_start=b.get('freq_start', 0),
                    freq_end=b.get('freq_end', 0),
                    max_power=b.get('max_power', 0),
                    avg_power=b.get('avg_power', 0),
                    station_id=b.get('station_id', ''),
                    is_occupied=b.get('is_occupied', True)
                ) for b in latest.get('bands', [])
            ]

            return spectrum_pb2.SpectrumOccupancy(
                timestamp=latest.get('timestamp', 0),
                freq_min=latest.get('freq_min', 0),
                freq_max=latest.get('freq_max', 0),
                bands=bands,
                total_occupied_bw=latest.get('total_occupied_bw', 0),
                occupancy_ratio=latest.get('occupancy_ratio', 0)
            )

        return spectrum_pb2.SpectrumOccupancy(
            timestamp=end_time,
            freq_min=request.freq_min,
            freq_max=request.freq_max,
            bands=[],
            total_occupied_bw=0,
            occupancy_ratio=0
        )

    def GetInterferenceEvents(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        events = self.cache.get_recent_interference_events(request.limit or 50)

        if not events:
            db_events = self.storage.query_interference_events(
                start_time=request.start_time or None,
                end_time=request.end_time or None,
                freq_min=request.freq_min or None,
                freq_max=request.freq_max or None,
                limit=request.limit or 50
            )
            events = db_events

        pb_events = []
        for e in events:
            pb_events.append(spectrum_pb2.InterferenceEvent(
                event_id=e.get('event_id', 0),
                timestamp=e.get('timestamp', 0),
                frequency=e.get('frequency', 0),
                bandwidth=e.get('bandwidth', 0),
                power_db=e.get('power_db', 0),
                baseline_power_db=e.get('baseline_power_db', 0),
                power_increase_db=e.get('power_increase_db', 0),
                station_ids=e.get('station_ids', []),
                severity=e.get('severity', ''),
                localized=e.get('localized', False)
            ))

        return spectrum_pb2.InterferenceEventList(
            total_events=len(pb_events),
            events=pb_events
        )

    def GetPowerSpectralDensity(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        cached = self.cache.get_realtime_psd(request.station_id)

        if cached:
            return spectrum_pb2.PSDData(
                station_id=cached.get('station_id', ''),
                timestamp=cached.get('timestamp', 0),
                frequencies=cached.get('frequencies', []),
                power_db=cached.get('power_db', []),
                noise_floor=cached.get('noise_floor', 0)
            )

        return spectrum_pb2.PSDData(
            station_id=request.station_id,
            timestamp=request.timestamp,
            frequencies=[],
            power_db=[],
            noise_floor=0
        )

    def GetRealtimeHeatmap(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        heatmap = self.cache.get_heatmap()

        if heatmap:
            return spectrum_pb2.HeatmapData(
                start_time=heatmap.get('start_time', 0),
                end_time=heatmap.get('end_time', 0),
                freq_min=heatmap.get('freq_min', 0),
                freq_max=heatmap.get('freq_max', 0),
                time_axis=heatmap.get('time_axis', []),
                freq_axis=heatmap.get('freq_axis', []),
                power_matrix=heatmap.get('power_matrix', []),
                max_power=heatmap.get('max_power', 0),
                min_power=heatmap.get('min_power', 0)
            )

        return spectrum_pb2.HeatmapData(
            start_time=request.start_time,
            end_time=request.end_time,
            freq_min=request.freq_min,
            freq_max=request.freq_max,
            time_axis=[],
            freq_axis=[],
            power_matrix=[],
            max_power=0,
            min_power=0
        )


class LocalizationServiceServicer:
    def __init__(self, localizer: TDOALocalizer, storage: PostgresStorage, cache: RedisCache):
        self.localizer = localizer
        self.storage = storage
        self.cache = cache

    def LocalizeInterference(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        measurements = []
        for m in request.tdoa_measurements:
            measurements.append(TDOAMeasurement(
                station_id_1=m.station_id_1,
                station_id_2=m.station_id_2,
                tdoa_seconds=m.tdoa_seconds,
                tdoa_uncertainty=m.tdoa_uncertainty
            ))

        result = self.localizer.localize(measurements, request.event_id)

        if result.success:
            self.storage.insert_localization_result(result)
            self.cache.set_localization_result(request.event_id, result.to_dict())

        return spectrum_pb2.LocalizationResult(
            success=result.success,
            message=result.message,
            latitude=result.latitude,
            longitude=result.longitude,
            altitude=result.altitude,
            latitude_error=result.latitude_error,
            longitude_error=result.longitude_error,
            num_stations_used=result.num_stations_used,
            rmse=result.rmse,
            event_id=result.event_id or 0
        )

    def GetLocalizationHistory(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        history = self.storage.query_localization_history(
            start_time=request.start_time or None,
            end_time=request.end_time or None,
            limit=request.limit or 50
        )

        results = []
        for h in history:
            results.append(spectrum_pb2.LocalizationResult(
                success=h.get('success', False),
                message=h.get('message', ''),
                latitude=h.get('latitude', 0),
                longitude=h.get('longitude', 0),
                altitude=h.get('altitude', 0),
                latitude_error=h.get('latitude_error', 0),
                longitude_error=h.get('longitude_error', 0),
                num_stations_used=h.get('num_stations_used', 0),
                rmse=h.get('rmse', 0),
                event_id=h.get('event_id', 0)
            ))

        return spectrum_pb2.LocalizationHistory(
            total_results=len(results),
            results=results
        )

    def GetStationPositions(self, request, context):
        if not GRPC_AVAILABLE:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "gRPC not available")
            return

        if request.station_ids:
            stations = []
            for sid in request.station_ids:
                pos = self.localizer.get_station_position(sid)
                if pos:
                    stations.append(pos)
        else:
            all_stations = self.storage.get_all_stations()
            stations = []
            for s in all_stations:
                pos = StationPosition(
                    station_id=s['station_id'],
                    latitude=s['latitude'],
                    longitude=s['longitude'],
                    altitude=s.get('altitude', 0),
                    active=s.get('active', True)
                )
                stations.append(pos)
                self.localizer.register_station(pos)

        pb_stations = []
        for s in stations:
            pb_stations.append(spectrum_pb2.StationPosition(
                station_id=s.station_id,
                latitude=s.latitude,
                longitude=s.longitude,
                altitude=s.altitude,
                active=s.active
            ))

        return spectrum_pb2.StationPositionList(
            total_stations=len(pb_stations),
            stations=pb_stations
        )


def serve(host: str = None, port: int = None):
    if not GRPC_AVAILABLE:
        print("Error: gRPC is not available. Install grpcio and grpcio-tools.")
        print("  pip install grpcio grpcio-tools")
        print("Then compile protobuf:")
        print("  python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. spectrum_monitor/protos/spectrum.proto")
        return

    host = host or config.grpc_host
    port = port or config.grpc_port

    importer = IQDataImporter()
    processor = SpectrumProcessor()
    detector = InterferenceDetector()
    storage = PostgresStorage()
    cache = RedisCache()
    localizer = TDOALocalizer()

    all_stations = storage.get_all_stations()
    for s in all_stations:
        localizer.register_station(StationPosition(
            station_id=s['station_id'],
            latitude=s['latitude'],
            longitude=s['longitude'],
            altitude=s.get('altitude', 0),
            active=s.get('active', True)
        ))

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))

    iq_servicer = IQDataServiceServicer(importer, processor, detector, storage, cache, localizer)
    spectrum_pb2_grpc.add_IQDataServiceServicer_to_server(iq_servicer, server)

    spectrum_servicer = SpectrumServiceServicer(processor, detector, storage, cache)
    spectrum_pb2_grpc.add_SpectrumServiceServicer_to_server(spectrum_servicer, server)

    loc_servicer = LocalizationServiceServicer(localizer, storage, cache)
    spectrum_pb2_grpc.add_LocalizationServiceServicer_to_server(loc_servicer, server)

    server.add_insecure_port(f"{host}:{port}")
    server.start()

    print(f"gRPC server started on {host}:{port}")
    print("Press Ctrl+C to stop...")

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(0)
        print("\nServer stopped.")


if __name__ == '__main__':
    serve()
