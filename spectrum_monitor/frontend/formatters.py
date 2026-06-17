import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import sys

from ..backend.spectrum_sensing import SpectrumOccupancy, PSDResult
from ..backend.interference_detection import InterferenceEvent
from ..backend.tdoa_localization import LocalizationResult
from ..backend.spectrum_prediction import SpectrumPredictionResult, BandPrediction

try:
    from rich.console import Console
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


HEATMAP_CHARS = ' .:-=+*#%@'
HEATMAP_LEVELS = len(HEATMAP_CHARS)


def format_frequency(freq_hz: float) -> str:
    if freq_hz >= 1e9:
        return f"{freq_hz / 1e9:.3f} GHz"
    elif freq_hz >= 1e6:
        return f"{freq_hz / 1e6:.3f} MHz"
    elif freq_hz >= 1e3:
        return f"{freq_hz / 1e3:.3f} kHz"
    else:
        return f"{freq_hz:.1f} Hz"


def format_power(power_db: float) -> str:
    return f"{power_db:+.2f} dB"


def format_timestamp(timestamp_ns: int) -> str:
    ts = timestamp_ns / 1e9
    return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]


def format_duration_ns(duration_ns: int) -> str:
    seconds = duration_ns / 1e9
    if seconds >= 3600:
        return f"{seconds / 3600:.2f}h"
    elif seconds >= 60:
        return f"{seconds / 60:.2f}m"
    elif seconds >= 1:
        return f"{seconds:.2f}s"
    elif seconds >= 1e-3:
        return f"{seconds * 1000:.2f}ms"
    else:
        return f"{seconds * 1e6:.2f}μs"


def format_bandwidth(bw_hz: float) -> str:
    return format_frequency(bw_hz)


def render_psd_plot(psd: PSDResult, width: int = 80, height: int = 20) -> str:
    power = psd.power_db
    freqs = psd.frequencies

    if len(power) < 2:
        return "Insufficient data for PSD plot"

    p_min = float(np.min(power)) - 5
    p_max = float(np.max(power)) + 5

    downsample = max(1, len(power) // width)
    power_ds = power[::downsample]
    freqs_ds = freqs[::downsample]

    lines = []

    for row in range(height):
        power_level = p_max - (row / (height - 1)) * (p_max - p_min)

        line = f"{power_level:>+7.1f} dB │"

        for p in power_ds:
            if p >= power_level:
                line += '█'
            elif p >= power_level - (p_max - p_min) / height:
                line += '▄'
            else:
                line += ' '

        lines.append(line)

    freq_ticks = ' ' * 10 + '└'
    for i in range(len(power_ds)):
        freq_ticks += '─'
    lines.append(freq_ticks)

    freq_label_start = format_frequency(float(freqs_ds[0]))
    freq_label_end = format_frequency(float(freqs_ds[-1]))
    freq_label_mid = format_frequency(float(freqs_ds[len(freqs_ds) // 2]))

    padding_total = width - len(freq_label_start) - len(freq_label_end) - len(freq_label_mid)
    padding1 = ' ' * max(0, padding_total // 2 - len(freq_label_mid) // 2)
    padding2 = ' ' * max(0, padding_total - len(padding1) - len(freq_label_mid))

    lines.append(' ' * 10 + ' ' + freq_label_start + padding1 + freq_label_mid + padding2 + freq_label_end)

    lines.append('')
    lines.append(f"  Station: {psd.station_id} | "
                 f"Noise Floor: {format_power(psd.noise_floor)} | "
                 f"Points: {psd.num_points}")

    return '\n'.join(lines)


def render_heatmap(heatmap_data: Dict, width: int = 100, height: int = 25) -> str:
    if not heatmap_data or 'power_matrix' not in heatmap_data:
        return "No heatmap data available"

    matrix = np.array(heatmap_data['power_matrix'])
    if matrix.size == 0:
        return "Empty heatmap matrix"

    p_min = float(heatmap_data.get('min_power', np.min(matrix)))
    p_max = float(heatmap_data.get('max_power', np.max(matrix)))

    if p_max - p_min < 1:
        p_max = p_min + 10

    if matrix.shape[0] > height:
        step_t = matrix.shape[0] // height
        matrix = matrix[::step_t, :]

    if matrix.shape[1] > width:
        step_f = matrix.shape[1] // width
        matrix = matrix[:, ::step_f]

    lines = []

    freq_max = heatmap_data.get('freq_max', 0)
    freq_min = heatmap_data.get('freq_min', 0)

    title = f" Spectrum Heatmap: {format_frequency(freq_min)} - {format_frequency(freq_max)} "
    lines.append('=' * width)
    lines.append(title.center(width, '='))
    lines.append('=' * width)

    freq_range = freq_max - freq_min
    for i, row in enumerate(matrix):
        freq_label = format_frequency(freq_max - (i / max(matrix.shape[0] - 1, 1)) * freq_range)
        line = f"{freq_label:>12} │"

        for p in row:
            norm = max(0, min(1, (p - p_min) / (p_max - p_min)))
            char_idx = min(int(norm * HEATMAP_LEVELS), HEATMAP_LEVELS - 1)
            line += HEATMAP_CHARS[char_idx]

        lines.append(line)

    lines.append(' ' * 12 + '└' + '─' * matrix.shape[1])

    time_start = format_timestamp(int(heatmap_data.get('start_time', 0)))[11:]
    time_end = format_timestamp(int(heatmap_data.get('end_time', 0)))[11:]
    time_line = ' ' * 13 + time_start
    time_padding = ' ' * max(0, matrix.shape[1] - len(time_start) - len(time_end))
    time_line += time_padding + time_end
    lines.append(time_line)

    legend = f"  Power Scale: "
    for i in range(HEATMAP_LEVELS):
        legend += HEATMAP_CHARS[i]
    legend += f"  ({format_power(p_min)} → {format_power(p_max)})"
    lines.append('')
    lines.append(legend)

    return '\n'.join(lines)


def render_occupancy_table(occupancy: SpectrumOccupancy) -> str:
    lines = []

    title = f" Spectrum Occupancy Report "
    lines.append('=' * 80)
    lines.append(title.center(80, '='))
    lines.append('=' * 80)

    lines.append(f"  Timestamp: {format_timestamp(occupancy.timestamp)}")
    lines.append(f"  Frequency Range: {format_frequency(occupancy.freq_min)} - {format_frequency(occupancy.freq_max)}")
    lines.append(f"  Station: {occupancy.station_id or 'Aggregated'}")
    lines.append(f"  Total Bandwidth: {format_bandwidth(occupancy.freq_max - occupancy.freq_min)}")
    lines.append(f"  Occupied Bandwidth: {format_bandwidth(occupancy.total_occupied_bw)}")
    lines.append(f"  Occupancy Ratio: {occupancy.occupancy_ratio * 100:.2f}%")
    lines.append('')

    if not occupancy.bands:
        lines.append("  No occupied bands detected.")
        return '\n'.join(lines)

    lines.append(f"  {'#':<3} {'Start Freq':<15} {'End Freq':<15} {'Bandwidth':<15} {'Max Power':<12} {'Avg Power':<12} {'Station':<15}")
    lines.append('  ' + '-' * 87)

    for i, band in enumerate(occupancy.bands, 1):
        lines.append(
            f"  {i:<3} "
            f"{format_frequency(band['freq_start']):<15} "
            f"{format_frequency(band['freq_end']):<15} "
            f"{format_bandwidth(band['bandwidth']):<15} "
            f"{format_power(band['max_power']):<12} "
            f"{format_power(band['avg_power']):<12} "
            f"{band.get('station_id', 'N/A'):<15}"
        )

    return '\n'.join(lines)


def render_interference_table(events: List[InterferenceEvent], show_location: bool = True) -> str:
    lines = []

    title = f" Interference Events ({len(events)} found) "
    lines.append('=' * 100 if show_location else '=' * 80)
    lines.append(title.center(100 if show_location else 80, '='))
    lines.append('=' * 100 if show_location else '=' * 80)

    if not events:
        lines.append("  No interference events detected.")
        return '\n'.join(lines)

    severity_colors = {
        'critical': '!!!',
        'high': '!! ',
        'medium': '!  ',
        'low': '   '
    }

    header = (
        f"  {'ID':<5} {'Time':<20} {'Frequency':<15} {'BW':<12} "
        f"{'Power':<10} {'Baseline':<10} {'ΔdB':<7} {'Sev':<4} {'Stations':<15}"
    )
    if show_location:
        header += f" {'Latitude':<10} {'Longitude':<10}"

    lines.append(header)
    lines.append('  ' + '-' * (96 if show_location else 76))

    for event in events:
        sev_marker = severity_colors.get(event.severity, '   ')

        line = (
            f"  {event.event_id:<5} "
            f"{format_timestamp(event.timestamp)[5:]:<20} "
            f"{format_frequency(event.frequency):<15} "
            f"{format_bandwidth(event.bandwidth):<12} "
            f"{format_power(event.power_db):<10} "
            f"{format_power(event.baseline_power_db):<10} "
            f"{event.power_increase_db:>+5.1f}  "
            f"{sev_marker:<4} "
            f"{','.join(event.station_ids):<15}"
        )

        if show_location:
            if event.localized and event.latitude is not None:
                line += f" {event.latitude:<10.5f} {event.longitude:<10.5f}"
            else:
                line += f" {'N/A':<10} {'N/A':<10}"

        lines.append(line)

    lines.append('')
    lines.append(f"  Severity Legend: !!! Critical (≥40dB)  !! High (≥30dB)  ! Medium (≥20dB)")

    return '\n'.join(lines)


def render_localization_result(result: LocalizationResult) -> str:
    lines = []

    title = f" TDOA Localization Result "
    lines.append('=' * 80)
    lines.append(title.center(80, '='))
    lines.append('=' * 80)

    lines.append(f"  Success: {'YES' if result.success else 'NO'}")
    lines.append(f"  Message: {result.message}")

    if result.success:
        lines.append('')
        lines.append(f"  Estimated Position:")
        lines.append(f"    Latitude:  {result.latitude:+.6f}°  (± {result.latitude_error * 1000:.2f}m)")
        lines.append(f"    Longitude: {result.longitude:+.6f}°  (± {result.longitude_error * 1000:.2f}m)")
        lines.append(f"    Altitude:  {result.altitude:.1f}m")
        lines.append('')
        lines.append(f"  Quality Metrics:")
        lines.append(f"    Stations Used: {result.num_stations_used}")
        lines.append(f"    RMSE:          {result.rmse * 1e9:.2f} ns")
        if result.iterations_run:
            lines.append(f"    Iterations:    {result.iterations_run}")
        if result.num_tdoa_measurements:
            lines.append(f"    TDOA Pairs:    {result.num_tdoa_measurements - result.num_tdoa_rejected}/"
                         f"{result.num_tdoa_measurements} used")

    if hasattr(result, 'los_stations') and result.los_stations:
        lines.append('')
        lines.append(f"  LOS (Line-of-Sight) Stations: {', '.join(result.los_stations)}")

    if hasattr(result, 'rejected_stations') and result.rejected_stations:
        lines.append(f"  Rejected (Multipath) Stations: {', '.join(result.rejected_stations)}")

    if hasattr(result, 'station_residuals_ns') and result.station_residuals_ns:
        lines.append('')
        lines.append(f"  Station Residuals (median absolute, ns):")
        for sid in sorted(result.station_residuals_ns.keys()):
            res = result.station_residuals_ns[sid]
            if np.isnan(res) if isinstance(res, float) else False:
                res_str = "N/A (rejected)"
            else:
                res_str = f"{res:.1f} ns"
            marker = " ✓" if (hasattr(result, 'los_stations') and sid in result.los_stations) else ""
            marker += " ✗" if (hasattr(result, 'rejected_stations') and sid in result.rejected_stations) else ""
            lines.append(f"    {sid:<15}: {res_str}{marker}")

    if hasattr(result, 'station_multipath_prob') and result.station_multipath_prob:
        lines.append('')
        lines.append(f"  Station Multipath Probability:")
        for sid in sorted(result.station_multipath_prob.keys()):
            prob = result.station_multipath_prob[sid]
            bar = '█' * int(prob * 20) + '░' * (20 - int(prob * 20))
            severity = "HIGH" if prob >= 0.6 else ("MED" if prob >= 0.3 else "LOW ")
            lines.append(f"    {sid:<15}: [{bar}] {prob * 100:>5.1f}%  [{severity}]")

    if result.event_id:
        lines.append(f"  Event ID: {result.event_id}")

    return '\n'.join(lines)


def render_station_table(stations: List[Dict]) -> str:
    lines = []

    title = f" Monitoring Stations ({len(stations)}) "
    lines.append('=' * 80)
    lines.append(title.center(80, '='))
    lines.append('=' * 80)

    if not stations:
        lines.append("  No stations registered.")
        return '\n'.join(lines)

    lines.append(f"  {'ID':<15} {'Latitude':<12} {'Longitude':<12} {'Altitude':<10} {'Status':<10}")
    lines.append('  ' + '-' * 60)

    for s in stations:
        status = 'ACTIVE' if s.get('active', True) else 'INACTIVE'
        lines.append(
            f"  {s.get('station_id', 'N/A'):<15} "
            f"{s.get('latitude', 0):<+11.5f} "
            f"{s.get('longitude', 0):<+11.5f} "
            f"{s.get('altitude', 0):<9.1f}m "
            f"{status:<10}"
        )

    return '\n'.join(lines)


def render_progress_bar(current: int, total: int, width: int = 50, label: str = "") -> str:
    if total <= 0:
        total = 1
    progress = min(current / total, 1.0)
    filled = int(width * progress)

    bar = '█' * filled + '░' * (width - filled)
    percent = progress * 100

    return f"\r  {label} [{bar}] {percent:>5.1f}% ({current}/{total})"


_PROB_COLORS = [
    (0.00, (16, 16, 16)),
    (0.10, (0, 0, 128)),
    (0.20, (0, 0, 200)),
    (0.30, (0, 64, 200)),
    (0.40, (0, 128, 200)),
    (0.50, (0, 180, 128)),
    (0.60, (64, 200, 0)),
    (0.70, (180, 200, 0)),
    (0.80, (220, 160, 0)),
    (0.90, (240, 80, 0)),
    (1.00, (220, 0, 0)),
]


def _prob_to_rgb(prob: float) -> Tuple[int, int, int]:
    prob = max(0.0, min(1.0, prob))
    for i in range(len(_PROB_COLORS) - 1):
        lo_p, lo_c = _PROB_COLORS[i]
        hi_p, hi_c = _PROB_COLORS[i + 1]
        if prob <= hi_p:
            t = (prob - lo_p) / (hi_p - lo_p) if hi_p > lo_p else 0.0
            r = int(lo_c[0] + t * (hi_c[0] - lo_c[0]))
            g = int(lo_c[1] + t * (hi_c[1] - lo_c[1]))
            b = int(lo_c[2] + t * (hi_c[2] - lo_c[2]))
            return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    return _PROB_COLORS[-1][1]


def _rgb_to_ansi_fg(r: int, g: int, b: int) -> str:
    return f'\033[38;2;{r};{g};{b}m'


def _rgb_to_ansi_bg(r: int, g: int, b: int) -> str:
    return f'\033[48;2;{r};{g};{b}m'


ANSI_RESET = '\033[0m'
ANSI_BOLD = '\033[1m'
ANSI_DIM = '\033[2m'


def render_prediction_heatmap(result: SpectrumPredictionResult,
                              width: int = 100,
                              height: int = 25,
                              use_color: bool = True,
                              show_confidence: bool = False) -> str:
    if not result.band_predictions:
        return "No prediction data available"

    freqs, timestamps, heatmap = result.get_heatmap_data()
    if heatmap.size == 0:
        return "Empty prediction heatmap"

    num_freq = heatmap.shape[0]
    num_time = heatmap.shape[1]

    if num_freq > height:
        step_f = num_freq / height
        indices_f = [int(i * step_f) for i in range(height)]
        heatmap = heatmap[indices_f, :]
        disp_freqs = freqs[indices_f]
    else:
        disp_freqs = freqs

    if num_time > width:
        step_t = num_time / width
        indices_t = [int(i * step_t) for i in range(width)]
        heatmap = heatmap[:, indices_t]
        disp_timestamps = timestamps[indices_t]
    else:
        disp_timestamps = timestamps

    lines = []
    freq_min_hz = float(disp_freqs[0])
    freq_max_hz = float(disp_freqs[-1])

    title = f" Spectrum Prediction Heatmap: {format_frequency(freq_min_hz)} - {format_frequency(freq_max_hz)} "
    if use_color:
        lines.append(ANSI_BOLD + '=' * width + ANSI_RESET)
        lines.append(ANSI_BOLD + title.center(width, '=') + ANSI_RESET)
        lines.append(ANSI_BOLD + '=' * width + ANSI_RESET)
    else:
        lines.append('=' * width)
        lines.append(title.center(width, '='))
        lines.append('=' * width)

    info = (f"  Station: {result.station_id} | "
            f"Horizon: {result.prediction_end - result.prediction_start:.0f}ns | "
            f"Step: {result.time_step_seconds * 60}min | "
            f"Bands: {len(result.band_predictions)} | "
            f"History: {result.historical_data_points} pts")
    lines.append(info)

    if use_color:
        lines.append(ANSI_DIM + '-' * width + ANSI_RESET)
    else:
        lines.append('-' * width)

    freq_range = freq_max_hz - freq_min_hz

    for row_idx in range(heatmap.shape[0]):
        freq_val = freq_max_hz - (row_idx / max(heatmap.shape[0] - 1, 1)) * freq_range
        freq_label = format_frequency(freq_val)
        line = f"{freq_label:>12} │"

        for col_idx in range(heatmap.shape[1]):
            prob = float(heatmap[row_idx, col_idx])

            if use_color:
                r, g, b = _prob_to_rgb(prob)
                bg = _rgb_to_ansi_bg(r, g, b)
                fg_r = 255 if (r * 0.299 + g * 0.587 + b * 0.114) < 128 else 0
                fg_g = fg_r
                fg_b = fg_r
                fg = _rgb_to_ansi_fg(fg_r, fg_g, fg_b)
                char = '█'
                line += f"{bg}{fg}{char}"
            else:
                char_idx = min(int(prob * (HEATMAP_LEVELS - 1)), HEATMAP_LEVELS - 1)
                line += HEATMAP_CHARS[char_idx]

        if use_color:
            line += ANSI_RESET

        lines.append(line)

    if use_color:
        lines.append(ANSI_DIM + ' ' * 12 + '└' + '─' * heatmap.shape[1] + ANSI_RESET)
    else:
        lines.append(' ' * 12 + '└' + '─' * heatmap.shape[1])

    ts_start = datetime.fromtimestamp(int(disp_timestamps[0]) / 1e9)
    ts_end = datetime.fromtimestamp(int(disp_timestamps[-1]) / 1e9)
    time_start = ts_start.strftime('%H:%M')
    time_end = ts_end.strftime('%H:%M')
    time_mid = datetime.fromtimestamp(
        (int(disp_timestamps[0]) + int(disp_timestamps[-1])) / 2 / 1e9
    ).strftime('%m-%d %H:%M')

    padding_total = heatmap.shape[1] - len(time_start) - len(time_end)
    p1 = max(0, padding_total // 2 - len(time_mid) // 2)
    p2 = max(0, padding_total - p1 - len(time_mid))
    time_line = ' ' * 13 + time_start + ' ' * p1 + time_mid + ' ' * p2 + time_end
    lines.append(time_line)

    lines.append('')

    if use_color:
        legend = "  Probability: "
        steps = 20
        for i in range(steps):
            prob = i / (steps - 1)
            r, g, b = _prob_to_rgb(prob)
            bg = _rgb_to_ansi_bg(r, g, b)
            fg_r = 255 if (r * 0.299 + g * 0.587 + b * 0.114) < 128 else 0
            fg = _rgb_to_ansi_fg(fg_r, fg_r, fg_r)
            legend += f"{bg}{fg}█"
        legend += ANSI_RESET
        legend += f"  0% → 100%"
        lines.append(legend)
    else:
        legend = "  Probability: "
        for i in range(HEATMAP_LEVELS):
            legend += HEATMAP_CHARS[i]
        legend += "  0% → 100%"
        lines.append(legend)

    lines.append('')
    top_bands = sorted(result.band_predictions,
                       key=lambda bp: bp.peak_probability, reverse=True)[:5]
    lines.append(f"  Top 5 High-Probability Bands:")
    for i, bp in enumerate(top_bands, 1):
        avg_pct = bp.average_probability * 100
        peak_pct = bp.peak_probability * 100
        lines.append(
            f"    {i}. {format_frequency(bp.freq_start)}-{format_frequency(bp.freq_end)} "
            f"(avg={avg_pct:.1f}%, peak={peak_pct:.1f}%)"
        )

    if show_confidence and result.band_predictions:
        lines.append('')
        lines.append(f"  Confidence Intervals (95%):")
        for bp in result.band_predictions[:5]:
            if len(bp.lower_bound) > 0 and len(bp.upper_bound) > 0:
                avg_low = float(np.mean(bp.lower_bound)) * 100
                avg_high = float(np.mean(bp.upper_bound)) * 100
                lines.append(
                    f"    {format_frequency(bp.center_frequency)}: "
                    f"[{avg_low:.1f}%, {avg_high:.1f}%]"
                )

    lines.append('')
    lines.append(f"  Model fit: {result.model_fit_time:.2f}s | "
                 f"Prediction: {result.prediction_time:.2f}s | "
                 f"Bands predicted: {len(result.band_predictions)}/{len(result.band_predictions)}")

    return '\n'.join(lines)


def render_prediction_summary(result: SpectrumPredictionResult) -> str:
    lines = []

    title = f" Spectrum Prediction Summary "
    lines.append('=' * 80)
    lines.append(title.center(80, '='))
    lines.append('=' * 80)

    lines.append(f"  Station:           {result.station_id}")
    lines.append(f"  Prediction Range:  {format_timestamp(result.prediction_start)} → "
                 f"{format_timestamp(result.prediction_end)}")
    lines.append(f"  Time Step:         {result.time_step_seconds // 60} min")
    lines.append(f"  Future Steps:      {result.num_future_steps}")
    lines.append(f"  Frequency Bands:   {len(result.band_predictions)}")
    lines.append(f"  Historical Data:   {result.historical_data_points} points")
    lines.append(f"  Model Fit Time:    {result.model_fit_time:.2f}s")
    lines.append(f"  Prediction Time:   {result.prediction_time:.2f}s")

    if result.band_predictions:
        all_probs = np.concatenate([bp.occupancy_probabilities for bp in result.band_predictions])
        lines.append('')
        lines.append(f"  Overall Statistics:")
        lines.append(f"    Mean Probability:    {np.mean(all_probs) * 100:.2f}%")
        lines.append(f"    Max Probability:     {np.max(all_probs) * 100:.2f}%")
        lines.append(f"    Min Probability:     {np.min(all_probs) * 100:.2f}%")
        lines.append(f"    Std Deviation:       {np.std(all_probs) * 100:.2f}%")

        high_risk = [bp for bp in result.band_predictions if bp.peak_probability > 0.7]
        medium_risk = [bp for bp in result.band_predictions
                       if 0.4 < bp.peak_probability <= 0.7]

        lines.append('')
        lines.append(f"  Risk Assessment:")
        lines.append(f"    High-risk bands   (P>70%): {len(high_risk)}")
        lines.append(f"    Medium-risk bands (40-70%): {len(medium_risk)}")
        lines.append(f"    Low-risk bands    (P≤40%): "
                     f"{len(result.band_predictions) - len(high_risk) - len(medium_risk)}")

    return '\n'.join(lines)
