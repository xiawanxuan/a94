"""
Quick verification script for Spectrum Monitor core functionality.
Tests the core algorithms without requiring PostgreSQL, Redis, or gRPC.
"""
import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_test_iq(num_samples, sample_rate=10e6, signal_freqs=None,
                     signal_amps=None, noise_amp=0.1, seed=42):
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


def test_iq_data():
    print("[1/5] Testing IQ Data Module...")
    from spectrum_monitor.backend.iq_data import IQDataImporter, IQData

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
    assert len(batch.complex_samples) == num_samples

    valid, errors = IQDataImporter.validate_iq_data(i_data, q_data)
    assert valid

    print(f"  OK: {num_samples} samples imported, validated")
    return batch


def test_spectrum_sensing(batch):
    print("[2/5] Testing Spectrum Sensing...")
    from spectrum_monitor.backend.spectrum_sensing import SpectrumProcessor

    processor = SpectrumProcessor(window_size=1024)

    start = time.time()
    psd = processor.compute_psd(batch)
    elapsed = time.time() - start

    assert psd.num_points > 0
    assert len(psd.frequencies) == len(psd.power_db)

    print(f"  OK: PSD computed ({psd.num_points} points) in {elapsed * 1000:.1f} ms")
    print(f"      Noise floor: {psd.noise_floor:.2f} dB")

    occupancy = processor.detect_occupancy(psd)
    print(f"      Occupancy: {occupancy.occupancy_ratio * 100:.1f}%, "
          f"{len(occupancy.bands)} bands")

    return psd, occupancy


def test_large_file_performance():
    print("[3/5] Testing Performance (10M samples)...")
    from spectrum_monitor.backend.iq_data import IQDataImporter
    from spectrum_monitor.backend.spectrum_sensing import SpectrumProcessor

    num_samples = 10000000
    print(f"  Generating {num_samples} samples...")
    i_data, q_data = generate_test_iq(num_samples, seed=123)

    importer = IQDataImporter()
    batch = importer.import_arrays(
        i_data, q_data, station_id='perf_test',
        center_frequency=1e9, sample_rate=10e6
    )

    processor = SpectrumProcessor(window_size=2048)
    start = time.time()
    psd = processor.compute_psd(batch)
    elapsed = time.time() - start

    print(f"  PSD computed in {elapsed:.3f}s (target: <3s)")
    assert elapsed < 3.0, f"PSD computation too slow: {elapsed:.3f}s"
    print(f"  OK: Performance requirement met")


def test_interference_detection():
    print("[4/5] Testing Interference Detection...")
    from spectrum_monitor.backend.iq_data import IQDataImporter
    from spectrum_monitor.backend.spectrum_sensing import SpectrumProcessor
    from spectrum_monitor.backend.interference_detection import InterferenceDetector

    importer = IQDataImporter()
    processor = SpectrumProcessor()
    detector = InterferenceDetector(threshold_db=15.0)

    baseline_i, baseline_q = generate_test_iq(50000, noise_amp=0.1, seed=42)
    baseline_batch = importer.import_arrays(
        baseline_i, baseline_q, station_id='test',
        center_frequency=1e9, sample_rate=10e6
    )
    baseline_psd = processor.compute_psd(baseline_batch)
    detector.initialize_baseline([baseline_psd])

    interference_i, interference_q = generate_test_iq(
        50000, signal_freqs=[2e6], signal_amps=[100.0],
        noise_amp=0.1, seed=999
    )
    interference_batch = importer.import_arrays(
        interference_i, interference_q, station_id='test',
        center_frequency=1e9, sample_rate=10e6
    )
    interference_psd = processor.compute_psd(interference_batch)

    events = detector.detect(interference_psd, update_baseline=False)

    print(f"  Detected {len(events)} interference events")
    assert len(events) >= 1

    max_event = max(events, key=lambda e: e.power_increase_db)
    print(f"  Strongest event: +{max_event.power_increase_db:.1f} dB at "
          f"{max_event.frequency / 1e6:.2f} MHz, severity={max_event.severity}")
    assert max_event.power_increase_db > 15.0

    print("  OK: Interference detection working")


def test_tdoa_localization():
    print("[5/5] Testing TDOA Localization...")
    from spectrum_monitor.backend.tdoa_localization import (
        TDOALocalizer, StationPosition, TDOAMeasurement, SPEED_OF_LIGHT
    )

    localizer = TDOALocalizer()

    stations = [
        StationPosition('s1', 39.9000, 116.4000, 50),
        StationPosition('s2', 39.9100, 116.4100, 50),
        StationPosition('s3', 39.9000, 116.4100, 50),
        StationPosition('s4', 39.9100, 116.4000, 50),
    ]

    for s in stations:
        localizer.register_station(s)

    target_lat = 39.9050
    target_lon = 116.4050

    target_ecef = StationPosition('target', target_lat, target_lon, 50).to_ecef()

    measurements = []
    np.random.seed(42)
    for i in range(1, len(stations)):
        pos1 = stations[0].to_ecef()
        pos2 = stations[i].to_ecef()

        dist1 = np.linalg.norm(target_ecef - pos1)
        dist2 = np.linalg.norm(target_ecef - pos2)
        tdoa = (dist2 - dist1) / SPEED_OF_LIGHT + np.random.normal(0, 1e-9)

        measurements.append(TDOAMeasurement(
            station_id_1=stations[0].station_id,
            station_id_2=stations[i].station_id,
            tdoa_seconds=tdoa
        ))

    start = time.time()
    result = localizer.localize(measurements)
    elapsed = time.time() - start

    print(f"  Localization completed in {elapsed * 1000:.2f} ms (target: <100ms)")
    assert elapsed < 0.1

    assert result.success, f"Localization failed: {result.message}"
    assert result.num_stations_used >= 3

    lat_error = abs(result.latitude - target_lat)
    lon_error = abs(result.longitude - target_lon)

    print(f"  Target:     ({target_lat:.4f}°, {target_lon:.4f}°)")
    print(f"  Estimated:  ({result.latitude:.4f}°, {result.longitude:.4f}°)")
    print(f"  Error:      lat={lat_error * 1000:.1f}m, lon={lon_error * 1000:.1f}m")
    print(f"  Stations:   {result.num_stations_used}, RMSE={result.rmse * 1e9:.2f}ns")
    if hasattr(result, 'los_stations') and result.los_stations:
        print(f"  LOS:        {', '.join(result.los_stations)}")
    if hasattr(result, 'rejected_stations') and result.rejected_stations:
        print(f"  Rejected:   {', '.join(result.rejected_stations)}")

    assert lat_error < 0.01
    assert lon_error < 0.01

    print("  OK: TDOA localization working")


def test_multipath_mitigation():
    print("--- Test Multipath Mitigation ---")
    import numpy as np
    import math
    from spectrum_monitor.backend.tdoa_localization import (
        TDOALocalizer, StationPosition, TDOAMeasurement, SPEED_OF_LIGHT
    )

    np.random.seed(777)

    localizer_robust = TDOALocalizer(enable_multipath_rejection=True)
    localizer_standard = TDOALocalizer(enable_multipath_rejection=False)

    stations = [
        StationPosition('los_1', 39.900, 116.400, 50),
        StationPosition('los_2', 39.910, 116.410, 50),
        StationPosition('los_3', 39.900, 116.410, 50),
        StationPosition('los_4', 39.910, 116.400, 50),
        StationPosition('nlos_1', 39.905, 116.388, 50),
    ]

    for s in stations:
        localizer_robust.register_station(s)
        localizer_standard.register_station(s)

    target_lat, target_lon = 39.905, 116.405
    target_ecef = StationPosition('target', target_lat, target_lon, 50).to_ecef()

    measurements = []
    station_ids = [s.station_id for s in stations]
    station_ecef_map = {s.station_id: s.to_ecef() for s in stations}

    for i in range(len(station_ids)):
        for j in range(i + 1, len(station_ids)):
            p1 = station_ecef_map[station_ids[i]]
            p2 = station_ecef_map[station_ids[j]]
            d1 = np.linalg.norm(target_ecef - p1)
            d2 = np.linalg.norm(target_ecef - p2)
            tdoa = (d2 - d1) / SPEED_OF_LIGHT

            is_multipath = 'nlos_1' in (station_ids[i], station_ids[j])
            if is_multipath:
                tdoa += np.random.normal(3e-7, 8e-8)
                peak_ratio = 1.15
                mp_prob = 0.88
            else:
                tdoa += np.random.normal(0, 8e-10)
                peak_ratio = 4.5
                mp_prob = 0.04

            measurements.append(TDOAMeasurement(
                station_id_1=station_ids[i],
                station_id_2=station_ids[j],
                tdoa_seconds=float(tdoa),
                correlation_peak_ratio=peak_ratio,
                multipath_probability=mp_prob
            ))

    start = time.time()
    r_robust = localizer_robust.localize(measurements)
    r_std = localizer_standard.localize(measurements)
    elapsed = time.time() - start

    lat_err_r = abs(r_robust.latitude - target_lat) * 111000
    lon_err_r = abs(r_robust.longitude - target_lon) * 111000
    err_r = math.sqrt(lat_err_r ** 2 + lon_err_r ** 2)

    lat_err_s = abs(r_std.latitude - target_lat) * 111000
    lon_err_s = abs(r_std.longitude - target_lon) * 111000
    err_s = math.sqrt(lat_err_s ** 2 + lon_err_s ** 2)

    print(f"  Robust:   {err_r:.1f}m error  (LOS: {r_robust.los_stations}, rejected: {r_robust.rejected_stations})")
    print(f"  Standard: {err_s:.1f}m error")
    print(f"  Speed:    {elapsed * 1000:.1f} ms total")
    improvement = (1 - err_r / err_s) * 100 if err_s > 0 else 0
    print(f"  Improvement: {improvement:.1f}%")

    assert r_robust.success, f"Robust failed: {r_robust.message}"
    assert err_r < err_s, f"Robust ({err_r:.1f}m) not better than standard ({err_s:.1f}m)"
    assert err_r < 300, f"Robust error too large: {err_r:.1f}m"
    assert 'nlos_1' in r_robust.rejected_stations or 'nlos_1' not in r_robust.los_stations, \
        "NLOS station should be rejected"

    print("  OK: Multipath mitigation working")


def test_spectrum_prediction():
    print("--- Test Spectrum Prediction ---")
    from spectrum_monitor.backend.spectrum_prediction import (
        SpectrumPredictor, PROPHET_AVAILABLE, OccupancyTimeSeries, BandPrediction
    )
    from spectrum_monitor.frontend.formatters import (
        render_prediction_heatmap, render_prediction_summary
    )

    predictor = SpectrumPredictor(
        prediction_horizon_hours=1.0,
        time_interval_minutes=5,
        freq_bandwidth_mhz=1.0
    )

    freq_min = 1e9
    freq_max = 1.005e9

    print(f"  Generating 24h simulated history ({freq_min/1e9:.3f}-{freq_max/1e9:.3f} GHz)...")

    records = predictor.generate_simulated_history(
        station_id='verify_station',
        freq_min=freq_min,
        freq_max=freq_max,
        hours=24.0
    )
    assert len(records) > 0, f"No simulated records generated"
    print(f"  Generated {len(records)} data points")

    start = time.time()
    result = predictor.predict(records, 'verify_station', freq_min=freq_min, freq_max=freq_max)
    elapsed = time.time() - start

    assert result is not None, "Prediction returned None"
    assert len(result.band_predictions) > 0, "No band predictions"
    assert result.num_future_steps > 0, "No future steps"

    print(f"  Prediction completed in {elapsed:.2f}s")
    print(f"  Bands: {len(result.band_predictions)}, Steps: {result.num_future_steps}")
    print(f"  Prophet available: {PROPHET_AVAILABLE}")

    freqs, timestamps, heatmap = result.get_heatmap_data()
    assert heatmap.shape[0] == len(freqs), "Heatmap freq dimension mismatch"
    assert heatmap.shape[1] == len(timestamps), "Heatmap time dimension mismatch"

    summary = render_prediction_summary(result)
    assert 'Prediction Summary' in summary

    heatmap_no_color = render_prediction_heatmap(result, use_color=False, width=50, height=10)
    assert 'Prediction Heatmap' in heatmap_no_color

    heatmap_color = render_prediction_heatmap(result, use_color=True, width=50, height=10)
    assert '\033[' in heatmap_color, "No ANSI codes in colored output"

    print(f"  Heatmap dimensions: {heatmap.shape}")
    print(f"  Summary and heatmap rendering OK")
    print("  OK: Spectrum prediction working")


def main():
    print("=" * 60)
    print("  Spectrum Monitor - Core Functionality Verification")
    print("=" * 60)
    print()

    try:
        batch = test_iq_data()
        print()
        test_spectrum_sensing(batch)
        print()
        test_large_file_performance()
        print()
        test_interference_detection()
        print()
        test_tdoa_localization()
        print()
        test_multipath_mitigation()
        print()
        test_spectrum_prediction()
        print()
        print("=" * 60)
        print("  ALL TESTS PASSED ✓")
        print("=" * 60)
        return 0
    except AssertionError as e:
        print(f"\n[FAIL] Assertion failed: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
