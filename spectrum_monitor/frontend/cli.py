import click
import os
import sys
import time
import numpy as np
from typing import Optional, List

from ..config import config
from ..backend.iq_data import IQDataImporter
from ..backend.spectrum_sensing import SpectrumProcessor
from ..backend.interference_detection import InterferenceDetector
from ..backend.tdoa_localization import TDOALocalizer, StationPosition
from ..storage.postgres_store import PostgresStorage
from ..storage.redis_cache import RedisCache

from .formatters import (
    render_psd_plot, render_heatmap, render_occupancy_table,
    render_interference_table, render_localization_result,
    render_station_table, render_progress_bar,
    render_prediction_heatmap, render_prediction_summary,
    format_frequency, format_power, format_timestamp
)
from .report import generate_markdown_report


def _get_storage():
    try:
        storage = PostgresStorage()
        storage.connect()
        return storage
    except Exception:
        return None


def _get_cache():
    cache = RedisCache()
    return cache if cache.available else None


@click.group()
@click.version_option(version='1.0.0', prog_name='spectrum-monitor')
def cli():
    """Distributed Radio Spectrum Monitoring and Interference Localization System"""
    pass


@cli.group()
def data():
    """Data import and management commands"""
    pass


@data.command('import')
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--station-id', required=True, help='Monitoring station ID')
@click.option('--center-freq', type=float, help='Center frequency in Hz')
@click.option('--sample-rate', type=float, help='Sample rate in Hz')
@click.option('--no-db', is_flag=True, help='Skip database storage')
def import_data(file_path, station_id, center_freq, sample_rate, no_db):
    """Import IQ data from CSV file"""
    click.echo(f"Importing IQ data from: {file_path}")
    click.echo(f"Station: {station_id}")

    importer = IQDataImporter()
    processor = SpectrumProcessor()
    detector = InterferenceDetector()

    storage = None if no_db else _get_storage()
    cache = _get_cache()

    try:
        start = time.time()

        file_size = os.path.getsize(file_path)
        click.echo(f"File size: {file_size / 1024 / 1024:.1f} MB")

        if file_size > 50 * 1024 * 1024:
            click.echo("Large file detected, streaming import...")
            batch_count = 0
            total_samples = 0

            for batch in importer.import_csv_stream(file_path):
                batch_count += 1
                total_samples += batch.num_samples

                psd = processor.compute_psd(batch)
                events = detector.detect(psd)

                if storage:
                    storage.insert_iq_batch(
                        batch.station_id, batch.start_timestamp, batch.end_timestamp,
                        batch.center_frequency, batch.sample_rate, batch.num_samples
                    )
                    storage.insert_psd(psd)
                    for event in events:
                        storage.insert_interference_event(event)

                click.echo(render_progress_bar(batch_count * 1000000, file_size // 4,
                                                label=f"Processing batch {batch_count}"))

            elapsed = time.time() - start
            click.echo('\n')
            click.echo(f"Import completed in {elapsed:.3f}s")
            click.echo(f"Total batches: {batch_count}, samples: {total_samples}")
            click.echo(f"Throughput: {total_samples / elapsed:.0f} samples/sec")
        else:
            batch = importer.import_csv(
                file_path, station_id=station_id,
                center_frequency=center_freq, sample_rate=sample_rate
            )

            elapsed = time.time() - start
            click.echo(f"Loaded {batch.num_samples} samples in {elapsed:.3f}s")

            psd = processor.compute_psd(batch)
            events = detector.detect(psd)

            if storage:
                storage.insert_iq_batch(
                    batch.station_id, batch.start_timestamp, batch.end_timestamp,
                    batch.center_frequency, batch.sample_rate, batch.num_samples
                )
                storage.insert_psd(psd)
                for event in events:
                    storage.insert_interference_event(event)

            click.echo(f"\nPSD computed: {psd.num_points} frequency points")
            click.echo(f"Noise floor: {format_power(psd.noise_floor)}")
            if events:
                click.echo(f"Interference events detected: {len(events)}")

        click.echo("\n✓ Import completed successfully")

    except Exception as e:
        click.echo(f"\n✗ Error during import: {e}", err=True)
        sys.exit(1)
    finally:
        if storage:
            storage.close()


@data.command('generate')
@click.option('--output', required=True, type=click.Path(), help='Output CSV file path')
@click.option('--station-id', default='test_station', help='Station ID')
@click.option('--num-samples', type=int, default=1000000, help='Number of IQ samples')
@click.option('--center-freq', type=float, default=1e9, help='Center frequency in Hz')
@click.option('--sample-rate', type=float, default=10e6, help='Sample rate in Hz')
@click.option('--num-signals', type=int, default=3, help='Number of signals to generate')
@click.option('--add-interference', is_flag=True, help='Add interference signals')
@click.option('--seed', type=int, default=42, help='Random seed')
def generate_test_data(output, station_id, num_samples, center_freq, sample_rate,
                        num_signals, add_interference, seed):
    """Generate synthetic IQ test data"""
    click.echo(f"Generating test data: {num_samples} samples")

    np.random.seed(seed)

    t = np.arange(num_samples) / sample_rate
    noise = np.random.randn(num_samples) + 1j * np.random.randn(num_samples)
    noise *= 0.1

    signal = np.zeros(num_samples, dtype=np.complex128)
    freq_offsets = np.random.uniform(-sample_rate / 3, sample_rate / 3, num_signals)
    amplitudes = np.random.uniform(0.5, 2.0, num_signals)

    for i in range(num_signals):
        signal += amplitudes[i] * np.exp(1j * 2 * np.pi * freq_offsets[i] * t)

    if add_interference:
        n_interference = num_samples // 5
        interference_start = np.random.randint(0, num_samples - n_interference)
        interference_freq = np.random.uniform(-sample_rate / 4, sample_rate / 4)
        interference_amp = np.random.uniform(5.0, 10.0)
        signal[interference_start:interference_start + n_interference] += \
            interference_amp * np.exp(1j * 2 * np.pi * interference_freq *
                                       t[interference_start:interference_start + n_interference])

    iq_data = signal + noise

    start_ts = int(time.time() * 1e9)
    timestamps = start_ts + (t * 1e9).astype(np.int64)

    import csv
    with open(output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'i', 'q', 'station_id', 'center_frequency', 'sample_rate'])

        step = max(1, num_samples // 100000)
        for i in range(0, num_samples, step):
            writer.writerow([
                timestamps[i],
                f"{iq_data.real[i]:.6f}",
                f"{iq_data.imag[i]:.6f}",
                station_id,
                center_freq,
                sample_rate
            ])

    click.echo(f"Generated signals at frequencies (relative to center):")
    for i, (f, a) in enumerate(zip(freq_offsets, amplitudes)):
        click.echo(f"  Signal {i + 1}: {format_frequency(center_freq + f)}, amplitude={a:.2f}")

    if add_interference:
        click.echo(f"  Interference: {format_frequency(center_freq + interference_freq)}, "
                   f"amplitude={interference_amp:.2f}, duration={n_interference / sample_rate * 1000:.1f}ms")

    file_size = os.path.getsize(output)
    click.echo(f"\n✓ Saved to {output} ({file_size / 1024:.1f} KB)")


@cli.group()
def spectrum():
    """Spectrum analysis commands"""
    pass


@spectrum.command('analyze')
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--station-id', help='Monitoring station ID')
@click.option('--threshold', type=float, help='Occupancy threshold in dB above noise floor')
@click.option('--plot/--no-plot', default=True, help='Show PSD plot')
@click.option('--plot-width', type=int, default=80, help='Plot width in characters')
def spectrum_analyze(file_path, station_id, threshold, plot, plot_width):
    """Analyze spectrum from IQ data file"""
    click.echo(f"Analyzing spectrum from: {file_path}")

    importer = IQDataImporter()
    processor = SpectrumProcessor()

    try:
        batch = importer.import_csv(file_path, station_id=station_id)

        click.echo(f"Station: {batch.station_id}")
        click.echo(f"Center frequency: {format_frequency(batch.center_frequency)}")
        click.echo(f"Sample rate: {format_frequency(batch.sample_rate)}/s")
        click.echo(f"Duration: {batch.duration_seconds * 1000:.1f} ms")
        click.echo(f"Samples: {batch.num_samples:,}")

        click.echo("\nComputing PSD...")
        start = time.time()
        psd = processor.compute_psd(batch)
        elapsed = time.time() - start
        click.echo(f"PSD computed in {elapsed * 1000:.1f} ms ({psd.num_points} points)")

        click.echo(f"\nNoise floor: {format_power(psd.noise_floor)}")
        click.echo(f"Max power: {format_power(float(np.max(psd.power_db)))}")
        click.echo(f"Min power: {format_power(float(np.min(psd.power_db)))}")

        if plot:
            click.echo("\n" + render_psd_plot(psd, width=plot_width))

        click.echo("\nDetecting occupancy...")
        occupancy = processor.detect_occupancy(psd, threshold_db=threshold)
        click.echo(render_occupancy_table(occupancy))

    except Exception as e:
        click.echo(f"✗ Analysis failed: {e}", err=True)
        sys.exit(1)


@spectrum.command('heatmap')
@click.argument('file_paths', nargs=-1, type=click.Path(exists=True))
@click.option('--time-bins', type=int, default=50, help='Number of time bins')
@click.option('--freq-bins', type=int, default=100, help='Number of frequency bins')
@click.option('--width', type=int, default=100, help='Heatmap width')
@click.option('--height', type=int, default=25, help='Heatmap height')
def spectrum_heatmap(file_paths, time_bins, freq_bins, width, height):
    """Generate spectrum heatmap from multiple IQ files"""
    if not file_paths:
        click.echo("✗ Please provide at least one IQ data file", err=True)
        sys.exit(1)

    click.echo(f"Generating heatmap from {len(file_paths)} files...")

    importer = IQDataImporter()
    processor = SpectrumProcessor()

    batches = []
    for fp in file_paths:
        try:
            batch = importer.import_csv(fp)
            batches.append(batch)
        except Exception as e:
            click.echo(f"  Warning: Could not load {fp}: {e}")

    if not batches:
        click.echo("✗ No valid data files loaded", err=True)
        sys.exit(1)

    heatmap = processor.generate_spectrum_heatmap(batches, time_bins=time_bins, freq_bins=freq_bins)

    if not heatmap:
        click.echo("✗ Could not generate heatmap", err=True)
        sys.exit(1)

    click.echo("\n" + render_heatmap(heatmap, width=width, height=height))


@spectrum.command('predict')
@click.option('--station-id', default=None, help='Station ID (uses aggregated data if omitted)')
@click.option('--hours', type=float, default=24.0, help='Hours of historical data to use')
@click.option('--horizon', type=float, default=1.0, help='Prediction horizon in hours')
@click.option('--interval', type=int, default=5, help='Time interval in minutes for prediction')
@click.option('--bandwidth-mhz', type=float, default=1.0, help='Frequency bandwidth per band in MHz')
@click.option('--freq-min', type=float, default=None, help='Minimum frequency in Hz')
@click.option('--freq-max', type=float, default=None, help='Maximum frequency in Hz')
@click.option('--simulate', is_flag=True, help='Use simulated data instead of database')
@click.option('--no-color', is_flag=True, help='Disable colored output')
@click.option('--show-confidence', is_flag=True, help='Show 95%% confidence intervals')
@click.option('--width', type=int, default=100, help='Heatmap width')
@click.option('--height', type=int, default=25, help='Heatmap height')
@click.option('--summary/--no-summary', default=True, help='Show prediction summary')
def spectrum_predict(station_id, hours, horizon, interval, bandwidth_mhz,
                     freq_min, freq_max, simulate, no_color, show_confidence,
                     width, height, summary):
    """Predict future spectrum occupancy using Prophet model"""
    from ..backend.spectrum_prediction import SpectrumPredictor, PROPHET_AVAILABLE

    if not PROPHET_AVAILABLE:
        click.echo("⚠ Prophet not installed, using statistical fallback model")
        click.echo("  Install prophet for better predictions: pip install prophet")

    predictor = SpectrumPredictor(
        prediction_horizon_hours=horizon,
        time_interval_minutes=interval,
        freq_bandwidth_mhz=bandwidth_mhz
    )

    occupancy_records = []

    if simulate:
        click.echo(f"Generating simulated {hours}h history for prediction...")
        f_min = freq_min or config.freq_min
        f_max = freq_max or (config.freq_min + 10e6)
        occupancy_records = predictor.generate_simulated_history(
            station_id=station_id or 'sim_station',
            freq_min=f_min,
            freq_max=f_max,
            hours=hours
        )
        click.echo(f"  Generated {len(occupancy_records)} simulated data points")
    else:
        storage = _get_storage()
        if not storage:
            click.echo("✗ Database not available. Use --simulate for demo mode.", err=True)
            sys.exit(1)

        try:
            click.echo(f"Loading {hours}h occupancy history from database...")
            occupancy_records = storage.get_occupancy_history(
                station_id=station_id,
                hours=hours,
                freq_min=freq_min,
                freq_max=freq_max
            )
            click.echo(f"  Loaded {len(occupancy_records)} records")
        finally:
            storage.close()

        if not occupancy_records:
            click.echo("✗ No occupancy data found. Import data first or use --simulate.", err=True)
            sys.exit(1)

    click.echo(f"\nRunning Prophet prediction (horizon={horizon}h, interval={interval}min, "
               f"bands={bandwidth_mhz}MHz)...")

    start = time.time()
    result = predictor.predict(
        occupancy_records,
        station_id=station_id or 'aggregated',
        freq_min=freq_min,
        freq_max=freq_max
    )
    elapsed = time.time() - start

    if result is None:
        click.echo("✗ Prediction failed. No occupancy data available.", err=True)
        sys.exit(1)

    click.echo(f"  Prediction completed in {elapsed:.2f}s")
    click.echo(f"  {len(result.band_predictions)} bands predicted, "
               f"{result.num_future_steps} future steps")

    if summary:
        click.echo("\n" + render_prediction_summary(result))

    click.echo("\n" + render_prediction_heatmap(
        result,
        width=width,
        height=height,
        use_color=not no_color,
        show_confidence=show_confidence
    ))


@cli.group()
def interference():
    """Interference detection and management commands"""
    pass


@interference.command('detect')
@click.argument('file_paths', nargs=-1, type=click.Path(exists=True))
@click.option('--baseline', type=click.Path(exists=True), help='Baseline data for comparison')
@click.option('--threshold', type=float, help='Interference threshold in dB')
@click.option('--correlate/--no-correlate', default=True, help='Correlate events across stations')
def detect_interference(file_paths, baseline, threshold, correlate):
    """Detect interference events in IQ data"""
    if not file_paths:
        click.echo("✗ Please provide at least one IQ data file", err=True)
        sys.exit(1)

    click.echo(f"Running interference detection on {len(file_paths)} files...")

    importer = IQDataImporter()
    processor = SpectrumProcessor()
    detector = InterferenceDetector(threshold_db=threshold)

    if baseline:
        click.echo(f"Loading baseline from: {baseline}")
        baseline_batch = importer.import_csv(baseline)
        baseline_psd = processor.compute_psd(baseline_batch)
        detector.initialize_baseline([baseline_psd])
    else:
        click.echo("No baseline provided, will initialize from first samples")

    events_per_station = {}
    all_psds = []

    for fp in file_paths:
        try:
            batch = importer.import_csv(fp)
            psd = processor.compute_psd(batch)
            all_psds.append(psd)

            events = detector.detect(psd, update_baseline=False)
            if batch.station_id not in events_per_station:
                events_per_station[batch.station_id] = []
            events_per_station[batch.station_id].extend(events)

            click.echo(f"  {os.path.basename(fp)}: {len(events)} events found")

        except Exception as e:
            click.echo(f"  Warning: Error processing {fp}: {e}")

    total_events = sum(len(e) for e in events_per_station.values())
    click.echo(f"\nTotal raw events: {total_events}")

    if correlate and len(events_per_station) >= 1:
        click.echo("Correlating events across stations...")
        correlated = detector.correlate_events(events_per_station)
        click.echo(render_interference_table(correlated))
    else:
        all_events = []
        for events in events_per_station.values():
            all_events.extend(events)
        click.echo(render_interference_table(all_events))


@interference.command('list')
@click.option('--start-time', type=int, help='Start timestamp (ns)')
@click.option('--end-time', type=int, help='End timestamp (ns)')
@click.option('--severity', type=click.Choice(['critical', 'high', 'medium', 'low']),
              help='Filter by severity')
@click.option('--limit', type=int, default=50, help='Maximum number of events')
@click.option('--use-cache/--no-cache', default=True, help='Use Redis cache')
def list_interference(start_time, end_time, severity, limit, use_cache):
    """List interference events from database"""
    cache = _get_cache() if use_cache else None
    storage = _get_storage()

    events = []

    if cache:
        events_cache = cache.get_recent_interference_events(limit)
        if events_cache:
            from ..backend.interference_detection import InterferenceEvent
            for e in events_cache:
                events.append(InterferenceEvent(**{k: v for k, v in e.items()
                                                   if k in InterferenceEvent.__dataclass_fields__}))

    if not events and storage:
        db_events = storage.query_interference_events(
            start_time=start_time, end_time=end_time,
            severity=severity, limit=limit
        )
        from ..backend.interference_detection import InterferenceEvent
        for e in db_events:
            events.append(InterferenceEvent(**{k: v for k, v in e.items()
                                               if k in InterferenceEvent.__dataclass_fields__}))

    if not events:
        click.echo("No interference events found.")
        if storage:
            storage.close()
        return

    click.echo(render_interference_table(events))

    if storage:
        storage.close()


@cli.group()
def locate():
    """TDOA localization commands"""
    pass


@locate.command('run')
@click.argument('file_paths', nargs=-1, type=click.Path(exists=True))
@click.option('--event-id', type=int, help='Associated interference event ID')
@click.option('--target-freq', type=float, help='Target frequency for TDOA calculation')
@click.option('--station', multiple=True, nargs=4,
              help='Station position: --station ID LAT LON ALT')
def run_localization(file_paths, event_id, target_freq, station):
    """Run TDOA localization on multiple station data files"""
    if len(file_paths) < 3:
        click.echo("✗ Need at least 3 station files for TDOA localization", err=True)
        sys.exit(1)

    if not station or len(station) < 3:
        click.echo("✗ Need at least 3 station positions (--station ID LAT LON ALT)", err=True)
        sys.exit(1)

    click.echo("Setting up localization...")

    localizer = TDOALocalizer()
    importer = IQDataImporter()

    for s in station:
        try:
            sid, lat, lon, alt = s
            pos = StationPosition(
                station_id=sid,
                latitude=float(lat),
                longitude=float(lon),
                altitude=float(alt)
            )
            localizer.register_station(pos)
            click.echo(f"  Registered station {sid}: ({lat}, {lon}, {alt}m)")
        except Exception as e:
            click.echo(f"  Warning: Invalid station {s}: {e}")

    batches = {}
    for fp in file_paths:
        try:
            batch = importer.import_csv(fp)
            batches[batch.station_id] = batch
            click.echo(f"  Loaded {os.path.basename(fp)}: station={batch.station_id}, "
                       f"{batch.num_samples} samples")
        except Exception as e:
            click.echo(f"  Warning: Could not load {fp}: {e}")

    if len(batches) < 3:
        click.echo(f"✗ Only {len(batches)} valid station files, need at least 3", err=True)
        sys.exit(1)

    click.echo(f"\nComputing TDOA and localizing...")
    start = time.time()
    result = localizer.localize_from_batches(batches, target_freq=target_freq, event_id=event_id)
    elapsed = time.time() - start

    click.echo(f"\nComputation time: {elapsed * 1000:.1f} ms")
    click.echo(render_localization_result(result))

    storage = _get_storage()
    if storage and result.success:
        storage.insert_localization_result(result)
        click.echo("✓ Result saved to database")
        storage.close()


@locate.command('stations')
@click.option('--register', nargs=4, metavar='ID LAT LON ALT',
              help='Register a station: ID LATITUDE LONGITUDE ALTITUDE')
@click.option('--remove', help='Remove a station by ID')
@click.option('--use-db/--no-db', default=True, help='Use PostgreSQL for persistence')
def manage_stations(register, remove, use_db):
    """Manage monitoring station positions"""
    storage = _get_storage() if use_db else None
    localizer = TDOALocalizer()

    if storage:
        for s in storage.get_all_stations():
            localizer.register_station(StationPosition(
                station_id=s['station_id'],
                latitude=s['latitude'],
                longitude=s['longitude'],
                altitude=s.get('altitude', 0),
                active=s.get('active', True)
            ))

    if register:
        try:
            sid, lat, lon, alt = register
            pos = StationPosition(
                station_id=sid,
                latitude=float(lat),
                longitude=float(lon),
                altitude=float(alt)
            )
            localizer.register_station(pos)

            if storage:
                storage.register_station(pos)

            click.echo(f"✓ Registered station {sid}: ({lat}, {lon}, {alt}m)")
        except Exception as e:
            click.echo(f"✗ Failed to register station: {e}", err=True)
            sys.exit(1)

    if remove:
        click.echo(f"Note: Station removal not implemented (soft-delete only)")

    stations = []
    for sid, pos in localizer.stations.items():
        stations.append({
            'station_id': pos.station_id,
            'latitude': pos.latitude,
            'longitude': pos.longitude,
            'altitude': pos.altitude,
            'active': pos.active
        })

    click.echo(render_station_table(stations))

    if storage:
        storage.close()


@locate.command('history')
@click.option('--start-time', type=int, help='Start timestamp (ns)')
@click.option('--end-time', type=int, help='End timestamp (ns)')
@click.option('--limit', type=int, default=50, help='Maximum results')
def localization_history(start_time, end_time, limit):
    """View localization history"""
    storage = _get_storage()

    if not storage:
        click.echo("✗ Database not available", err=True)
        sys.exit(1)

    results_db = storage.query_localization_history(
        start_time=start_time, end_time=end_time, limit=limit
    )

    if not results_db:
        click.echo("No localization results found.")
        storage.close()
        return

    from ..backend.tdoa_localization import LocalizationResult
    results = []
    for r in results_db:
        results.append(LocalizationResult(**{k: v for k, v in r.items()
                                             if k in LocalizationResult.__dataclass_fields__}))

    click.echo(f"Found {len(results)} localization results:\n")
    for r in results:
        click.echo(render_localization_result(r))
        click.echo()

    storage.close()


@cli.group()
def report():
    """Report generation commands"""
    pass


@report.command('generate')
@click.option('--output', required=True, type=click.Path(), help='Output Markdown file path')
@click.option('--input', 'inputs', multiple=True, type=click.Path(exists=True),
              help='Input IQ data files')
@click.option('--title', default='Spectrum Monitoring Report', help='Report title')
@click.option('--with-events/--no-events', default=True, help='Include interference events')
@click.option('--with-localization/--no-localization', default=True, help='Include localization results')
def generate_report(output, inputs, title, with_events, with_localization):
    """Generate Markdown spectrum monitoring report"""
    click.echo(f"Generating report: {output}")

    importer = IQDataImporter()
    processor = SpectrumProcessor()
    detector = InterferenceDetector()
    localizer = TDOALocalizer()
    storage = _get_storage()

    all_batches = []
    all_psds = []
    all_events = []
    all_localizations = []
    stations = []

    if storage:
        stations = storage.get_all_stations()
        for s in stations:
            localizer.register_station(StationPosition(
                station_id=s['station_id'],
                latitude=s['latitude'],
                longitude=s['longitude'],
                altitude=s.get('altitude', 0),
                active=s.get('active', True)
            ))

    occupancy = None

    if inputs:
        baseline_initialized = False
        for fp in inputs:
            try:
                batch = importer.import_csv(fp)
                all_batches.append(batch)

                psd = processor.compute_psd(batch)
                all_psds.append(psd)

                if not baseline_initialized:
                    detector.initialize_baseline([psd])
                    baseline_initialized = True
                else:
                    events = detector.detect(psd)
                    all_events.extend(events)

                click.echo(f"  Processed {os.path.basename(fp)}")

            except Exception as e:
                click.echo(f"  Warning: Error processing {fp}: {e}")

        if all_psds:
            agg_psd = processor.aggregate_psd(all_psds)
            occupancy = processor.detect_occupancy(agg_psd)

        if with_events and all_events:
            correlated = detector.correlate_events(
                {e.station_ids[0]: [e] for e in all_events if e.station_ids}
            )
            all_events = correlated

            if with_localization and len(all_batches) >= 3:
                batches_by_station = {b.station_id: b for b in all_batches}
                for event in all_events:
                    if len(event.station_ids) >= 3:
                        station_batches = {sid: batches_by_station[sid]
                                           for sid in event.station_ids
                                           if sid in batches_by_station}
                        if len(station_batches) >= 3:
                            result = localizer.localize_from_batches(
                                station_batches, event.frequency, event.event_id
                            )
                            if result.success:
                                event.localized = True
                                event.latitude = result.latitude
                                event.longitude = result.longitude
                                all_localizations.append(result)

    additional = {}
    if inputs:
        additional['Data Files Processed'] = str(len(inputs))
        additional['Total Samples'] = f"{sum(b.num_samples for b in all_batches):,}"

    generate_markdown_report(
        output_path=output,
        occupancy=occupancy,
        psd_results=all_psds if all_psds else None,
        interference_events=all_events if all_events and with_events else None,
        localization_results=all_localizations if all_localizations and with_localization else None,
        stations=stations if stations else None,
        report_title=title,
        additional_data=additional if additional else None
    )

    click.echo(f"\n✓ Report saved to {output}")

    if storage:
        storage.close()


@cli.command('serve')
@click.option('--host', default=None, help='gRPC server host')
@click.option('--port', type=int, default=None, help='gRPC server port')
def serve_grpc(host, port):
    """Start the gRPC service server"""
    from ..backend.grpc_server import serve

    try:
        storage = _get_storage()
        if storage:
            click.echo("Initializing database schema...")
            try:
                storage.initialize_schema()
                click.echo("✓ Database schema initialized")
            except Exception as e:
                click.echo(f"Warning: Schema init may have issues: {e}")
            storage.close()

        click.echo(f"Starting gRPC server on {host or config.grpc_host}:{port or config.grpc_port}")
        serve(host=host, port=port)
    except KeyboardInterrupt:
        click.echo("\nServer stopped.")
    except Exception as e:
        click.echo(f"✗ Server failed to start: {e}", err=True)
        click.echo("\nMake sure you have compiled the protobuf definitions:")
        click.echo("  python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. spectrum_monitor/protos/spectrum.proto")
        sys.exit(1)


@cli.command('init-db')
def init_db():
    """Initialize the PostgreSQL database schema"""
    storage = _get_storage()

    if not storage:
        click.echo("✗ Could not connect to PostgreSQL database", err=True)
        click.echo("Please check your .env configuration")
        sys.exit(1)

    try:
        click.echo("Initializing database schema...")
        storage.initialize_schema()
        click.echo("✓ Database schema created successfully")
    except Exception as e:
        click.echo(f"✗ Schema initialization failed: {e}", err=True)
        sys.exit(1)
    finally:
        storage.close()


@cli.command('status')
def system_status():
    """Check system status and connections"""
    click.echo("=== Spectrum Monitor System Status ===\n")

    click.echo("Configuration:")
    click.echo(f"  Sample rate: {format_frequency(config.sample_rate)}/s")
    click.echo(f"  Frequency range: {format_frequency(config.freq_min)} - {format_frequency(config.freq_max)}")
    click.echo(f"  PSD window size: {config.psd_window_size}")
    click.echo(f"  Noise threshold: +{config.noise_threshold_db} dB")
    click.echo(f"  Interference threshold: +{config.interference_threshold_db} dB")
    click.echo(f"  Stations: {', '.join(config.station_ids)}")
    click.echo()

    click.echo("PostgreSQL:")
    storage = _get_storage()
    if storage:
        click.echo("  ✓ Connected")
        stations = storage.get_all_stations()
        click.echo(f"  Registered stations: {len(stations)}")
        storage.close()
    else:
        click.echo("  ✗ Not connected")
    click.echo()

    click.echo("Redis:")
    cache = _get_cache()
    if cache and cache.available:
        click.echo("  ✓ Connected")
        active = cache.get_active_stations()
        click.echo(f"  Active stations: {len(active)}")
        cache.close()
    else:
        click.echo("  ✗ Not connected")
    click.echo()

    click.echo("gRPC:")
    click.echo(f"  Address: {config.grpc_address}")
    click.echo(f"  Status: Not running (use 'spectrum serve' to start)")


if __name__ == '__main__':
    cli()
