import os
import time
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import numpy as np

from ..backend.spectrum_sensing import SpectrumOccupancy, PSDResult
from ..backend.interference_detection import InterferenceEvent
from ..backend.tdoa_localization import LocalizationResult
from .formatters import (
    format_frequency, format_power, format_timestamp,
    format_bandwidth
)


def generate_pie_chart_mermaid(labels: List[str], values: List[float],
                               title: str = "") -> str:
    lines = []
    if title:
        lines.append(f"### {title}")
    lines.append("```mermaid")
    lines.append("pie showData")
    if title:
        lines.append(f"    title {title}")

    for label, value in zip(labels, values):
        if value > 0:
            lines.append(f'    "{label}" : {value:.2f}')

    lines.append("```")
    return '\n'.join(lines)


def generate_occupancy_pie(occupancy: SpectrumOccupancy) -> str:
    total_bw = occupancy.freq_max - occupancy.freq_min
    occupied_bw = occupancy.total_occupied_bw
    free_bw = max(0, total_bw - occupied_bw)

    labels = []
    values = []

    for i, band in enumerate(occupancy.bands[:8]):
        center = (band['freq_start'] + band['freq_end']) / 2
        label = format_frequency(center)
        labels.append(label)
        values.append(band['bandwidth'])

    if len(occupancy.bands) > 8:
        other_bw = sum(b['bandwidth'] for b in occupancy.bands[8:])
        labels.append("Other")
        values.append(other_bw)

    labels.append("Free")
    values.append(free_bw)

    return generate_pie_chart_mermaid(
        labels, values,
        title=f"Bandwidth Distribution (Total: {format_bandwidth(total_bw)})"
    )


def generate_severity_pie(events: List[InterferenceEvent]) -> str:
    severity_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
    for e in events:
        sev = e.severity.lower()
        if sev in severity_counts:
            severity_counts[sev] += 1

    labels = []
    values = []

    for sev_name, sev_label in [('critical', 'Critical'), ('high', 'High'),
                                 ('medium', 'Medium'), ('low', 'Low')]:
        if severity_counts[sev_name] > 0:
            labels.append(f"{sev_label} ({severity_counts[sev_name]})")
            values.append(severity_counts[sev_name])

    if not labels:
        return "### Interference Severity Distribution\n\nNo interference events detected."

    return generate_pie_chart_mermaid(
        labels, values,
        title=f"Interference Severity Distribution (Total: {len(events)})"
    )


def generate_markdown_report(
    output_path: str,
    occupancy: Optional[SpectrumOccupancy] = None,
    psd_results: Optional[List[PSDResult]] = None,
    interference_events: Optional[List[InterferenceEvent]] = None,
    localization_results: Optional[List[LocalizationResult]] = None,
    stations: Optional[List[Dict]] = None,
    report_title: str = "Spectrum Monitoring Report",
    additional_data: Optional[Dict] = None
) -> str:
    lines = []

    lines.append(f"# {report_title}")
    lines.append('')
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append('')

    lines.append("---")
    lines.append('')

    lines.append("## 1. Executive Summary")
    lines.append('')

    if occupancy:
        total_bw = occupancy.freq_max - occupancy.freq_min
        lines.append(f"- **Frequency Range:** {format_frequency(occupancy.freq_min)} - {format_frequency(occupancy.freq_max)}")
        lines.append(f"- **Total Bandwidth:** {format_bandwidth(total_bw)}")
        lines.append(f"- **Occupied Bandwidth:** {format_bandwidth(occupancy.total_occupied_bw)}")
        lines.append(f"- **Occupancy Ratio:** {occupancy.occupancy_ratio * 100:.2f}%")
        lines.append(f"- **Occupied Bands:** {len(occupancy.bands)}")
        lines.append('')

    if interference_events:
        lines.append(f"- **Interference Events:** {len(interference_events)}")
        severity_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        for e in interference_events:
            sev = e.severity.lower()
            if sev in severity_counts:
                severity_counts[sev] += 1
        lines.append(f"  - Critical: {severity_counts['critical']}")
        lines.append(f"  - High: {severity_counts['high']}")
        lines.append(f"  - Medium: {severity_counts['medium']}")
        lines.append(f"  - Low: {severity_counts['low']}")
        lines.append('')

    if localization_results:
        successful = [r for r in localization_results if r.success]
        lines.append(f"- **Localization Results:** {len(localization_results)} total, {len(successful)} successful")
        lines.append('')

    lines.append("---")
    lines.append('')

    if stations:
        lines.append("## 2. Monitoring Stations")
        lines.append('')
        lines.append("| Station ID | Latitude | Longitude | Altitude (m) | Status |")
        lines.append("|------------|----------|-----------|--------------|--------|")
        for s in stations:
            status = "Active" if s.get('active', True) else "Inactive"
            lines.append(
                f"| {s.get('station_id', 'N/A')} "
                f"| {s.get('latitude', 0):+.5f} "
                f"| {s.get('longitude', 0):+.5f} "
                f"| {s.get('altitude', 0):.1f} "
                f"| {status} |"
            )
        lines.append('')
        lines.append("---")
        lines.append('')

    lines.append("## 3. Spectrum Occupancy")
    lines.append('')

    if occupancy:
        lines.append(generate_occupancy_pie(occupancy))
        lines.append('')

        lines.append("### Occupied Bands")
        lines.append('')
        lines.append("| # | Start Frequency | End Frequency | Bandwidth | Max Power | Avg Power | Station |")
        lines.append("|---|-----------------|---------------|-----------|-----------|-----------|---------|")

        for i, band in enumerate(occupancy.bands, 1):
            lines.append(
                f"| {i} "
                f"| {format_frequency(band['freq_start'])} "
                f"| {format_frequency(band['freq_end'])} "
                f"| {format_bandwidth(band['bandwidth'])} "
                f"| {format_power(band['max_power'])} "
                f"| {format_power(band['avg_power'])} "
                f"| {band.get('station_id', 'N/A')} |"
            )
        lines.append('')
    else:
        lines.append("No occupancy data available.")
        lines.append('')

    lines.append("---")
    lines.append('')

    lines.append("## 4. Interference Events")
    lines.append('')

    if interference_events:
        lines.append(generate_severity_pie(interference_events))
        lines.append('')

        lines.append("### Event Details")
        lines.append('')
        lines.append(
            "| Event ID | Timestamp | Frequency | Bandwidth | Power | Baseline | Δ dB | Severity | Stations | Localized |"
        )
        lines.append(
            "|----------|-----------|-----------|-----------|-------|----------|------|----------|----------|-----------|"
        )

        for event in interference_events:
            localized = "Yes" if event.localized else "No"
            lines.append(
                f"| {event.event_id} "
                f"| {format_timestamp(event.timestamp)} "
                f"| {format_frequency(event.frequency)} "
                f"| {format_bandwidth(event.bandwidth)} "
                f"| {format_power(event.power_db)} "
                f"| {format_power(event.baseline_power_db)} "
                f"| {event.power_increase_db:+.1f} "
                f"| {event.severity.capitalize()} "
                f"| {', '.join(event.station_ids)} "
                f"| {localized} |"
            )
        lines.append('')
    else:
        lines.append("No interference events detected.")
        lines.append('')

    lines.append("---")
    lines.append('')

    lines.append("## 5. TDOA Localization Results")
    lines.append('')

    if localization_results:
        lines.append("| Event ID | Success | Latitude | Longitude | Altitude (m) | Lat Error | Lon Error | Stations | RMSE (ns) |")
        lines.append("|----------|---------|----------|-----------|--------------|-----------|-----------|----------|-----------|")

        for result in localization_results:
            success = "Yes" if result.success else "No"
            if result.success:
                lines.append(
                    f"| {result.event_id or '-'} "
                    f"| {success} "
                    f"| {result.latitude:+.6f} "
                    f"| {result.longitude:+.6f} "
                    f"| {result.altitude:.1f} "
                    f"| {result.latitude_error * 1000:.2f}m "
                    f"| {result.longitude_error * 1000:.2f}m "
                    f"| {result.num_stations_used} "
                    f"| {result.rmse * 1e9:.2f} |"
                )
            else:
                lines.append(
                    f"| {result.event_id or '-'} "
                    f"| {success} "
                    f"| - | - | - | - | - | - | - |"
                )
        lines.append('')
    else:
        lines.append("No localization results available.")
        lines.append('')

    lines.append("---")
    lines.append('')

    if additional_data:
        lines.append("## 6. Additional Information")
        lines.append('')
        for key, value in additional_data.items():
            lines.append(f"- **{key}:** {value}")
        lines.append('')

    lines.append("---")
    lines.append('')
    lines.append(f"*Report generated by Spectrum Monitor v1.0*")

    report_content = '\n'.join(lines)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    return output_path
