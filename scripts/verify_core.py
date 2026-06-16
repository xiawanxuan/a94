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

    assert lat_error < 0.01
    assert lon_error < 0.01

    print("  OK: TDOA localization working")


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
