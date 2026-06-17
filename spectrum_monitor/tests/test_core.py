import pytest
import numpy as np
import time
import os
import tempfile
import csv
import math

from spectrum_monitor.backend.iq_data import IQDataImporter, IQDataBatch, IQData
from spectrum_monitor.backend.spectrum_sensing import SpectrumProcessor
from spectrum_monitor.backend.interference_detection import InterferenceDetector, InterferenceEvent
from spectrum_monitor.backend.tdoa_localization import (
    TDOALocalizer, TDOACalculator, StationPosition, LocalizationResult,
    SPEED_OF_LIGHT
)


def generate_test_iq(num_samples, sample_rate=10e6, center_freq=1e9,
                     signal_freqs=None, signal_amps=None, noise_amp=0.1, seed=42):
    np.random.seed(seed)
    t = np.arange(num_samples) / sample_rate

    signal = np.zeros(num_samples, dtype=np.complex128)
    if signal_freqs is None:
        signal_freqs = [5e5, -2e5]
    if signal_amps is None:
        signal_amps = [1.0, 0.8]

    for freq, amp in zip(signal_freqs, signal_amps):
        signal += amp * np.exp(1j * 2 * np.pi * freq * t)

    noise = noise_amp * (np.random.randn(num_samples) + 1j * np.random.randn(num_samples))

    iq = signal + noise
    return iq.real.astype(np.float32), iq.imag.astype(np.float32)


class TestIQData:
    def test_import_arrays(self):
        num_samples = 100000
        i_data, q_data = generate_test_iq(num_samples)

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data,
            station_id='test_station',
            center_frequency=1e9,
            sample_rate=10e6
        )

        assert batch.num_samples == num_samples
        assert batch.station_id == 'test_station'
        assert batch.center_frequency == 1e9
        assert batch.sample_rate == 10e6
        assert len(batch.complex_samples) == num_samples

    def test_validate_iq_data(self):
        num_samples = 1000
        i_data, q_data = generate_test_iq(num_samples)

        valid, errors = IQDataImporter.validate_iq_data(i_data, q_data)
        assert valid is True
        assert len(errors) == 0

    def test_validate_iq_data_mismatch(self):
        i_data, _ = generate_test_iq(1000)
        _, q_data = generate_test_iq(500)

        valid, errors = IQDataImporter.validate_iq_data(i_data, q_data)
        assert valid is False
        assert len(errors) >= 1

    def test_estimate_power(self):
        num_samples = 100000
        i_data, q_data = generate_test_iq(num_samples, noise_amp=0.0)

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )

        power = IQDataImporter.estimate_power(batch)
        assert power > -50
        assert power < 10

    def test_import_csv(self):
        num_samples = 10000
        i_data, q_data = generate_test_iq(num_samples)
        timestamps = np.arange(num_samples, dtype=np.int64) + int(time.time() * 1e9)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'i', 'q', 'station_id', 'center_frequency', 'sample_rate'])
            for i in range(num_samples):
                writer.writerow([
                    timestamps[i],
                    f"{i_data[i]:.6f}",
                    f"{q_data[i]:.6f}",
                    'csv_test',
                    1e9,
                    10e6
                ])
            temp_path = f.name

        try:
            importer = IQDataImporter()
            batch = importer.import_csv(temp_path)

            assert batch.num_samples == num_samples
            assert batch.station_id == 'csv_test'
            assert batch.center_frequency == 1e9
        finally:
            os.unlink(temp_path)

    def test_large_file_performance(self):
        num_samples = 1000000
        i_data, q_data = generate_test_iq(num_samples)

        importer = IQDataImporter()
        start = time.time()
        batch = importer.import_arrays(
            i_data, q_data, station_id='perf_test',
            center_frequency=1e9, sample_rate=10e6
        )
        elapsed = time.time() - start

        assert batch.num_samples == num_samples
        assert elapsed < 1.0


class TestSpectrumSensing:
    def test_compute_psd(self):
        num_samples = 100000
        i_data, q_data = generate_test_iq(num_samples, signal_freqs=[1e6], signal_amps=[5.0])

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )

        processor = SpectrumProcessor(window_size=1024)
        psd = processor.compute_psd(batch)

        assert psd.num_points > 0
        assert len(psd.frequencies) == len(psd.power_db)
        assert psd.noise_floor < 0
        assert psd.station_id == 'test'

    def test_psd_performance(self):
        num_samples = 10000000
        i_data, q_data = generate_test_iq(num_samples)

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data, station_id='perf',
            center_frequency=1e9, sample_rate=10e6
        )

        processor = SpectrumProcessor(window_size=2048)
        start = time.time()
        psd = processor.compute_psd(batch)
        elapsed = time.time() - start

        print(f"PSD computation for {num_samples} samples: {elapsed:.3f}s")
        assert elapsed < 3.0

    def test_detect_occupancy(self):
        num_samples = 100000
        signal_freq = 2e6
        i_data, q_data = generate_test_iq(
            num_samples, signal_freqs=[signal_freq],
            signal_amps=[10.0], noise_amp=0.1
        )

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )

        processor = SpectrumProcessor()
        psd = processor.compute_psd(batch)
        occupancy = processor.detect_occupancy(psd)

        assert len(occupancy.bands) >= 1
        assert occupancy.occupancy_ratio > 0

        found_signal = False
        for band in occupancy.bands:
            band_center = (band['freq_start'] + band['freq_end']) / 2
            expected_center = 1e9 + signal_freq
            if abs(band_center - expected_center) < 500e3:
                found_signal = True
                break

        assert found_signal

    def test_aggregate_psd(self):
        processor = SpectrumProcessor()
        importer = IQDataImporter()

        psd_results = []
        for i in range(3):
            i_data, q_data = generate_test_iq(50000, seed=42 + i)
            batch = importer.import_arrays(
                i_data, q_data, station_id=f'station_{i}',
                center_frequency=1e9, sample_rate=10e6
            )
            psd = processor.compute_psd(batch)
            psd_results.append(psd)

        agg = processor.aggregate_psd(psd_results, method='mean')
        assert agg.station_id == 'aggregated'
        assert len(agg.frequencies) == len(psd_results[0].frequencies)

    def test_smooth_psd(self):
        num_samples = 100000
        i_data, q_data = generate_test_iq(num_samples)

        importer = IQDataImporter()
        batch = importer.import_arrays(
            i_data, q_data, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )

        processor = SpectrumProcessor()
        psd = processor.compute_psd(batch)
        smoothed = processor.smooth_psd(psd, sigma=2.0)

        assert len(smoothed.power_db) == len(psd.power_db)
        orig_std = np.std(psd.power_db)
        smooth_std = np.std(smoothed.power_db)
        assert smooth_std < orig_std


class TestInterferenceDetection:
    def test_baseline_initialization(self):
        importer = IQDataImporter()
        processor = SpectrumProcessor()
        detector = InterferenceDetector()

        baseline_psds = []
        for i in range(5):
            i_data, q_data = generate_test_iq(50000, seed=100 + i)
            batch = importer.import_arrays(
                i_data, q_data, station_id='test',
                center_frequency=1e9, sample_rate=10e6
            )
            psd = processor.compute_psd(batch)
            baseline_psds.append(psd)

        detector.initialize_baseline(baseline_psds)
        assert 'test' in detector.baselines
        assert detector.baselines['test'].num_samples == 5

    def test_detect_interference(self):
        importer = IQDataImporter()
        processor = SpectrumProcessor()
        detector = InterferenceDetector(threshold_db=15.0)

        baseline_data, baseline_q = generate_test_iq(50000, noise_amp=0.1, seed=42)
        baseline_batch = importer.import_arrays(
            baseline_data, baseline_q, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )
        baseline_psd = processor.compute_psd(baseline_batch)
        detector.initialize_baseline([baseline_psd])

        interference_freq = 2e6
        interference_data, interference_q = generate_test_iq(
            50000, signal_freqs=[interference_freq],
            signal_amps=[100.0], noise_amp=0.1, seed=999
        )
        interference_batch = importer.import_arrays(
            interference_data, interference_q, station_id='test',
            center_frequency=1e9, sample_rate=10e6
        )
        interference_psd = processor.compute_psd(interference_batch)

        events = detector.detect(interference_psd, update_baseline=False)

        assert len(events) >= 1
        max_event = max(events, key=lambda e: e.power_increase_db)
        assert max_event.power_increase_db > 15.0

    def test_correlate_events(self):
        detector = InterferenceDetector()

        events_by_station = {}
        for i in range(3):
            events = []
            for j in range(2):
                events.append(InterferenceEvent(
                    event_id=i * 10 + j,
                    timestamp=int(time.time() * 1e9),
                    frequency=1e9 + j * 1e6,
                    bandwidth=100e3,
                    power_db=-50.0,
                    baseline_power_db=-80.0,
                    power_increase_db=30.0,
                    station_ids=[f'station_{i}'],
                    severity='high',
                    localized=False
                ))
            events_by_station[f'station_{i}'] = events

        correlated = detector.correlate_events(events_by_station)
        assert len(correlated) >= 2
        for event in correlated:
            assert len(event.station_ids) >= 1

    def test_severity_levels(self):
        detector = InterferenceDetector()

        assert detector._calculate_severity(50.0) == 'critical'
        assert detector._calculate_severity(35.0) == 'high'
        assert detector._calculate_severity(25.0) == 'medium'
        assert detector._calculate_severity(10.0) == 'low'


class TestTDOALocalization:
    def test_station_position_ecef_conversion(self):
        pos = StationPosition(
            station_id='station_001',
            latitude=39.9042,
            longitude=116.4074,
            altitude=50.0
        )

        ecef = pos.to_ecef()
        assert ecef.shape == (3,)

        lat, lon, alt = StationPosition.from_ecef(ecef[0], ecef[1], ecef[2])
        assert abs(lat - 39.9042) < 0.001
        assert abs(lon - 116.4074) < 0.001
        assert abs(alt - 50.0) < 1.0

    def test_register_station(self):
        localizer = TDOALocalizer()

        pos = StationPosition(
            station_id='test',
            latitude=0.0,
            longitude=0.0,
            altitude=0.0
        )

        localizer.register_station(pos)
        retrieved = localizer.get_station_position('test')

        assert retrieved is not None
        assert retrieved.station_id == 'test'

    def test_localize_known_position(self):
        np.random.seed(42)

        localizer = TDOALocalizer()

        stations = [
            StationPosition('s1', 39.90, 116.40, 50),
            StationPosition('s2', 39.91, 116.41, 50),
            StationPosition('s3', 39.90, 116.41, 50),
            StationPosition('s4', 39.91, 116.40, 50),
        ]

        for s in stations:
            localizer.register_station(s)

        target_lat = 39.905
        target_lon = 116.405

        target_pos = StationPosition('target', target_lat, target_lon, 50).to_ecef()

        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement
        measurements = []
        for i in range(1, len(stations)):
            pos1 = stations[0].to_ecef()
            pos2 = stations[i].to_ecef()

            dist1 = np.linalg.norm(target_pos - pos1)
            dist2 = np.linalg.norm(target_pos - pos2)

            tdoa = (dist2 - dist1) / SPEED_OF_LIGHT
            tdoa += np.random.normal(0, 1e-9)

            measurements.append(TDOAMeasurement(
                station_id_1=stations[0].station_id,
                station_id_2=stations[i].station_id,
                tdoa_seconds=tdoa
            ))

        result = localizer.localize(measurements)

        assert result.success is True
        assert result.num_stations_used >= 3

        lat_error = abs(result.latitude - target_lat)
        lon_error = abs(result.longitude - target_lon)

        print(f"Target: ({target_lat}, {target_lon})")
        print(f"Estimated: ({result.latitude}, {result.longitude})")
        print(f"Errors: lat={lat_error * 1000:.2f}m, lon={lon_error * 1000:.2f}m")

        assert lat_error < 0.01
        assert lon_error < 0.01

    def test_localization_performance(self):
        localizer = TDOALocalizer()

        for i in range(4):
            localizer.register_station(StationPosition(
                f'station_{i}',
                39.90 + i * 0.01,
                116.40 + (i % 2) * 0.01,
                50
            ))

        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement
        measurements = [
            TDOAMeasurement('station_0', 'station_1', 1e-6),
            TDOAMeasurement('station_0', 'station_2', 2e-6),
            TDOAMeasurement('station_0', 'station_3', 1.5e-6),
            TDOAMeasurement('station_1', 'station_2', 1e-6),
        ]

        start = time.time()
        result = localizer.localize(measurements)
        elapsed = time.time() - start

        print(f"Localization time: {elapsed * 1000:.2f} ms")
        assert elapsed < 0.1

    def test_localize_insufficient_stations(self):
        localizer = TDOALocalizer()

        localizer.register_station(StationPosition('s1', 0.0, 0.0, 0.0))
        localizer.register_station(StationPosition('s2', 0.01, 0.0, 0.0))

        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement
        measurements = [
            TDOAMeasurement('s1', 's2', 1e-6)
        ]

        result = localizer.localize(measurements)
        assert result.success is False


class TestMultipathMitigation:
    def test_multipath_station_rejection(self):
        np.random.seed(42)

        localizer = TDOALocalizer(enable_multipath_rejection=True)

        stations = [
            StationPosition('s_los_1', 39.900, 116.400, 50),
            StationPosition('s_los_2', 39.910, 116.410, 50),
            StationPosition('s_los_3', 39.900, 116.410, 50),
            StationPosition('s_los_4', 39.910, 116.400, 50),
            StationPosition('s_nlos_1', 39.905, 116.395, 50),
            StationPosition('s_nlos_2', 39.895, 116.405, 50),
        ]

        for s in stations:
            localizer.register_station(s)

        target_lat = 39.905
        target_lon = 116.405
        target_pos = StationPosition('target', target_lat, target_lon, 50).to_ecef()

        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement
        measurements = []

        los_stations = [s for s in stations if s.station_id.startswith('s_los')]
        nlos_stations = [s for s in stations if s.station_id.startswith('s_nlos')]

        for i in range(len(los_stations)):
            for j in range(i + 1, len(los_stations)):
                pos1 = los_stations[i].to_ecef()
                pos2 = los_stations[j].to_ecef()
                dist1 = np.linalg.norm(target_pos - pos1)
                dist2 = np.linalg.norm(target_pos - pos2)
                tdoa = (dist2 - dist1) / SPEED_OF_LIGHT + np.random.normal(0, 1e-9)
                measurements.append(TDOAMeasurement(
                    station_id_1=los_stations[i].station_id,
                    station_id_2=los_stations[j].station_id,
                    tdoa_seconds=float(tdoa),
                    correlation_peak_ratio=5.0,
                    multipath_probability=0.05
                ))

        for nlos in nlos_stations:
            for los in los_stations[:2]:
                pos1 = los.to_ecef()
                pos2 = nlos.to_ecef()
                dist1 = np.linalg.norm(target_pos - pos1)
                dist2 = np.linalg.norm(target_pos - pos2)
                tdoa = (dist2 - dist1) / SPEED_OF_LIGHT + np.random.normal(0, 1e-6)
                measurements.append(TDOAMeasurement(
                    station_id_1=los.station_id,
                    station_id_2=nlos.station_id,
                    tdoa_seconds=float(tdoa),
                    correlation_peak_ratio=1.1,
                    multipath_probability=0.85
                ))

        result = localizer.localize(measurements)

        assert result.success is True
        print(f"\nMultipath rejection test:")
        print(f"  LOS stations: {result.los_stations}")
        print(f"  Rejected stations: {result.rejected_stations}")
        print(f"  Target: ({target_lat}, {target_lon})")
        print(f"  Estimated: ({result.latitude:.5f}, {result.longitude:.5f})")
        print(f"  Error: {(abs(result.latitude - target_lat) * 1000):.1f}m lat, "
              f"{(abs(result.longitude - target_lon) * 1000):.1f}m lon")

        lat_error_m = abs(result.latitude - target_lat) * 111000
        lon_error_m = abs(result.longitude - target_lon) * 111000 * math.cos(math.radians(target_lat))

        assert lat_error_m < 500, f"Latitude error too large: {lat_error_m:.1f}m"
        assert lon_error_m < 500, f"Longitude error too large: {lon_error_m:.1f}m"

        for nlos in nlos_stations:
            assert nlos.station_id in result.rejected_stations or \
                   nlos.station_id not in result.los_stations, \
                   f"NLOS station {nlos.station_id} should be rejected"

    def test_multipath_vs_standard_localization(self):
        np.random.seed(123)

        localizer_robust = TDOALocalizer(enable_multipath_rejection=True)
        localizer_standard = TDOALocalizer(enable_multipath_rejection=False)

        stations = [
            StationPosition('s1', 39.900, 116.400, 50),
            StationPosition('s2', 39.910, 116.410, 50),
            StationPosition('s3', 39.900, 116.410, 50),
            StationPosition('s4', 39.910, 116.400, 50),
            StationPosition('s5_multipath', 39.905, 116.390, 50),
        ]

        for s in stations:
            localizer_robust.register_station(s)
            localizer_standard.register_station(s)

        target_lat = 39.905
        target_lon = 116.405
        target_pos = StationPosition('target', target_lat, target_lon, 50).to_ecef()

        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement

        def make_measurements(add_multipath_bias=True):
            meas = []
            station_ids = [s.station_id for s in stations]
            station_ecef = {s.station_id: s.to_ecef() for s in stations}

            for i in range(len(station_ids)):
                for j in range(i + 1, len(station_ids)):
                    pos1 = station_ecef[station_ids[i]]
                    pos2 = station_ecef[station_ids[j]]
                    dist1 = np.linalg.norm(target_pos - pos1)
                    dist2 = np.linalg.norm(target_pos - pos2)
                    tdoa = (dist2 - dist1) / SPEED_OF_LIGHT

                    noise_std = 1e-9
                    is_multipath_pair = 's5_multipath' in [station_ids[i], station_ids[j]]

                    if is_multipath_pair and add_multipath_bias:
                        tdoa += np.random.normal(5e-7, 1e-7)
                        peak_ratio = 1.2
                        mp_prob = 0.9
                    else:
                        tdoa += np.random.normal(0, noise_std)
                        peak_ratio = 4.0
                        mp_prob = 0.05

                    meas.append(TDOAMeasurement(
                        station_id_1=station_ids[i],
                        station_id_2=station_ids[j],
                        tdoa_seconds=float(tdoa),
                        correlation_peak_ratio=peak_ratio,
                        multipath_probability=mp_prob
                    ))
            return meas

        measurements = make_measurements(add_multipath_bias=True)

        result_robust = localizer_robust.localize(measurements)
        result_standard = localizer_standard.localize(measurements)

        assert result_robust.success is True
        assert result_standard.success is True

        lat_err_robust = abs(result_robust.latitude - target_lat) * 111000
        lon_err_robust = abs(result_robust.longitude - target_lon) * 111000
        err_robust = math.sqrt(lat_err_robust ** 2 + lon_err_robust ** 2)

        lat_err_std = abs(result_standard.latitude - target_lat) * 111000
        lon_err_std = abs(result_standard.longitude - target_lon) * 111000
        err_std = math.sqrt(lat_err_std ** 2 + lon_err_std ** 2)

        print(f"\nRobust vs Standard localization comparison:")
        print(f"  Robust:   {err_robust:.1f}m error (stations: {result_robust.los_stations}, "
              f"rejected: {result_robust.rejected_stations})")
        print(f"  Standard: {err_std:.1f}m error")
        print(f"  Improvement: {(1 - err_robust / err_std) * 100:.1f}%")

        assert err_robust < err_std, \
            f"Robust localization ({err_robust:.1f}m) should outperform standard ({err_std:.1f}m)"
        assert err_robust < 200, f"Robust error too large: {err_robust:.1f}m"

    def test_tdoa_multipath_detection_metrics(self):
        from spectrum_monitor.backend.tdoa_localization import TDOAMeasurement

        good_meas = TDOAMeasurement(
            's1', 's2', 1e-6,
            correlation_peak_ratio=5.0,
            multipath_probability=0.1
        )
        bad_meas = TDOAMeasurement(
            's1', 's2', 1e-6,
            correlation_peak_ratio=1.1,
            multipath_probability=0.9
        )

        assert good_meas.is_los_candidate is True
        assert bad_meas.is_los_candidate is False

    def test_irls_weighted_residuals(self):
        localizer = TDOALocalizer()

        test_measurements = [1.0, 2.0, 100.0]
        result = localizer._huber_weights(np.array(test_measurements), k=1.345)

        assert result[0] == 1.0
        assert result[1] == 1.0
        assert result[2] < 1.0

    def test_median_absolute_deviation(self):
        localizer = TDOALocalizer()

        values = [10, 12, 11, 1000, 9, 11, 10]
        mad = localizer._median_absolute_deviation(values)

        assert 0 < mad < 10


class TestSpectrumPrediction:
    def test_generate_simulated_history(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        assert len(records) > 0

        for rec in records:
            assert 'timestamp' in rec
            assert 'bands' in rec
            assert 'occupancy_ratio' in rec
            assert rec['occupancy_ratio'] >= 0

    def test_prepare_time_series(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        ts_list = predictor.prepare_time_series(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert len(ts_list) > 0

        for ts in ts_list:
            assert len(ts.timestamps) == len(ts.occupancy_ratios)
            assert ts.center_frequency >= 1e9

    def test_statistical_prediction(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor, PROPHET_AVAILABLE

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        result = predictor.predict(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert result is not None
        assert result.station_id == 'test_station'
        assert len(result.band_predictions) > 0
        assert result.num_future_steps > 0

        for bp in result.band_predictions:
            assert len(bp.occupancy_probabilities) == result.num_future_steps
            assert np.all(bp.occupancy_probabilities >= 0)
            assert np.all(bp.occupancy_probabilities <= 1)

    def test_prediction_heatmap_data(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        result = predictor.predict(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert result is not None

        freqs, timestamps, heatmap = result.get_heatmap_data()

        assert len(freqs) > 0
        assert len(timestamps) > 0
        assert heatmap.shape[0] == len(freqs)
        assert heatmap.shape[1] == len(timestamps)

    def test_prediction_render_no_color(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor
        from spectrum_monitor.frontend.formatters import render_prediction_heatmap

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        result = predictor.predict(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert result is not None

        output = render_prediction_heatmap(result, use_color=False, width=50, height=10)

        assert 'Prediction Heatmap' in output
        assert 'MHz' in output

    def test_prediction_render_with_color(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor
        from spectrum_monitor.frontend.formatters import render_prediction_heatmap

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        result = predictor.predict(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert result is not None

        output = render_prediction_heatmap(result, use_color=True, width=50, height=10)

        assert '\033[' in output
        assert 'Probability' in output

    def test_prediction_summary(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor
        from spectrum_monitor.frontend.formatters import render_prediction_summary

        predictor = SpectrumPredictor(
            prediction_horizon_hours=1.0,
            time_interval_minutes=5,
            freq_bandwidth_mhz=1.0
        )

        records = predictor.generate_simulated_history(
            station_id='test_station',
            freq_min=1e9,
            freq_max=1.005e9,
            hours=24.0
        )

        result = predictor.predict(records, 'test_station', freq_min=1e9, freq_max=1.005e9)

        assert result is not None

        summary = render_prediction_summary(result)

        assert 'Prediction Summary' in summary
        assert 'Mean Probability' in summary
        assert 'Risk Assessment' in summary

    def test_empty_prediction(self):
        from spectrum_monitor.backend.spectrum_prediction import SpectrumPredictor

        predictor = SpectrumPredictor()

        result = predictor.predict([], 'test')
        assert result is None

    def test_occupancy_time_series_len(self):
        from spectrum_monitor.backend.spectrum_prediction import OccupancyTimeSeries

        ts = OccupancyTimeSeries(
            station_id='test',
            frequency_band=(1e9, 1.001e9),
            center_frequency=1.0005e9,
            bandwidth=1e6,
            timestamps=[1, 2, 3],
            occupancy_ratios=[0.1, 0.5, 0.3]
        )

        assert len(ts) == 3

    def test_band_prediction_properties(self):
        from spectrum_monitor.backend.spectrum_prediction import BandPrediction

        bp = BandPrediction(
            center_frequency=1e9,
            bandwidth=1e6,
            freq_start=999.5e6,
            freq_end=1000.5e6,
            timestamps=[1, 2, 3],
            occupancy_probabilities=np.array([0.1, 0.5, 0.9]),
            lower_bound=np.array([0.0, 0.3, 0.7]),
            upper_bound=np.array([0.2, 0.7, 1.0])
        )

        assert abs(bp.average_probability - 0.5) < 0.01
        assert abs(bp.peak_probability - 0.9) < 0.01


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
