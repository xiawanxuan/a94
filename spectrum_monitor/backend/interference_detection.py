import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from collections import deque
import time

from ..config import config
from .spectrum_sensing import PSDResult, SpectrumProcessor


@dataclass
class InterferenceEvent:
    event_id: int
    timestamp: int
    frequency: float
    bandwidth: float
    power_db: float
    baseline_power_db: float
    power_increase_db: float
    station_ids: List[str]
    severity: str
    localized: bool = False
    latitude: Optional[float] = None
    longitude: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            'event_id': self.event_id,
            'timestamp': self.timestamp,
            'frequency': self.frequency,
            'bandwidth': self.bandwidth,
            'power_db': self.power_db,
            'baseline_power_db': self.baseline_power_db,
            'power_increase_db': self.power_increase_db,
            'station_ids': self.station_ids,
            'severity': self.severity,
            'localized': self.localized,
            'latitude': self.latitude,
            'longitude': self.longitude,
        }


@dataclass
class PSDBaseline:
    station_id: str
    frequencies: np.ndarray
    mean_power: np.ndarray
    std_power: np.ndarray
    num_samples: int
    last_updated: int

    def update(self, psd_result: PSDResult, alpha: float = 0.1) -> None:
        if len(psd_result.power_db) != len(self.mean_power):
            self.mean_power = (1 - alpha) * self.mean_power + alpha * np.interp(
                self.frequencies, psd_result.frequencies, psd_result.power_db
            )
            self.std_power = (1 - alpha) * self.std_power + alpha * np.abs(
                np.interp(self.frequencies, psd_result.frequencies, psd_result.power_db) - self.mean_power
            )
        else:
            self.mean_power = (1 - alpha) * self.mean_power + alpha * psd_result.power_db
            self.std_power = (1 - alpha) * self.std_power + alpha * np.abs(
                psd_result.power_db - self.mean_power
            )
        self.num_samples += 1
        self.last_updated = psd_result.timestamp


class InterferenceDetector:
    def __init__(self, threshold_db: Optional[float] = None, processor: Optional[SpectrumProcessor] = None):
        self.threshold_db = threshold_db or config.interference_threshold_db
        self.processor = processor or SpectrumProcessor()
        self.baselines: Dict[str, PSDBaseline] = {}
        self._event_counter = 0
        self._recent_events: deque = deque(maxlen=1000)

    def initialize_baseline(self, psd_results: List[PSDResult]) -> None:
        grouped: Dict[str, List[PSDResult]] = {}
        for psd in psd_results:
            if psd.station_id not in grouped:
                grouped[psd.station_id] = []
            grouped[psd.station_id].append(psd)

        for station_id, station_psds in grouped.items():
            all_powers = np.array([p.power_db for p in station_psds])
            self.baselines[station_id] = PSDBaseline(
                station_id=station_id,
                frequencies=station_psds[0].frequencies,
                mean_power=np.mean(all_powers, axis=0),
                std_power=np.std(all_powers, axis=0),
                num_samples=len(station_psds),
                last_updated=station_psds[-1].timestamp
            )

    def detect(self, current_psd: PSDResult, update_baseline: bool = True) -> List[InterferenceEvent]:
        station_id = current_psd.station_id

        if station_id not in self.baselines:
            self.baselines[station_id] = PSDBaseline(
                station_id=station_id,
                frequencies=current_psd.frequencies,
                mean_power=current_psd.power_db.copy(),
                std_power=np.ones_like(current_psd.power_db) * 1.0,
                num_samples=1,
                last_updated=current_psd.timestamp
            )
            return []

        baseline = self.baselines[station_id]

        if len(current_psd.power_db) != len(baseline.mean_power):
            interp_power = np.interp(
                baseline.frequencies,
                current_psd.frequencies,
                current_psd.power_db
            )
            power_diff = interp_power - baseline.mean_power
            freqs = baseline.frequencies
            actual_power = interp_power
        else:
            power_diff = current_psd.power_db - baseline.mean_power
            freqs = current_psd.frequencies
            actual_power = current_psd.power_db

        above_threshold = power_diff > self.threshold_db

        events = self._extract_events(
            freqs, actual_power, baseline.mean_power, power_diff,
            above_threshold, current_psd.timestamp, station_id
        )

        for event in events:
            self._recent_events.append(event)

        if update_baseline:
            baseline.update(current_psd)

        return events

    def _extract_events(self, freqs: np.ndarray, actual_power: np.ndarray,
                        baseline_power: np.ndarray, power_diff: np.ndarray,
                        mask: np.ndarray, timestamp: int, station_id: str) -> List[InterferenceEvent]:
        events = []

        i = 0
        while i < len(mask):
            if mask[i]:
                start_idx = i
                while i < len(mask) and mask[i]:
                    i += 1
                end_idx = i - 1

                if end_idx > start_idx:
                    self._event_counter += 1
                    event_freqs = freqs[start_idx:end_idx + 1]
                    event_power = actual_power[start_idx:end_idx + 1]
                    event_baseline = baseline_power[start_idx:end_idx + 1]
                    event_diff = power_diff[start_idx:end_idx + 1]

                    max_diff_idx = np.argmax(event_diff)

                    severity = self._calculate_severity(float(event_diff[max_diff_idx]))

                    event = InterferenceEvent(
                        event_id=self._event_counter,
                        timestamp=timestamp,
                        frequency=float(event_freqs[max_diff_idx]),
                        bandwidth=float(event_freqs[-1] - event_freqs[0]),
                        power_db=float(event_power[max_diff_idx]),
                        baseline_power_db=float(event_baseline[max_diff_idx]),
                        power_increase_db=float(event_diff[max_diff_idx]),
                        station_ids=[station_id],
                        severity=severity,
                        localized=False
                    )
                    events.append(event)
            i += 1

        return events

    def _calculate_severity(self, power_increase_db: float) -> str:
        if power_increase_db >= 40:
            return 'critical'
        elif power_increase_db >= 30:
            return 'high'
        elif power_increase_db >= self.threshold_db:
            return 'medium'
        else:
            return 'low'

    def correlate_events(self, events_per_station: Dict[str, List[InterferenceEvent]],
                         freq_tolerance_hz: float = 1e6,
                         time_tolerance_ns: int = int(1e9)) -> List[InterferenceEvent]:
        all_events = []
        for station_events in events_per_station.values():
            all_events.extend(station_events)

        if not all_events:
            return []

        all_events.sort(key=lambda e: (e.frequency, e.timestamp))

        correlated = []
        used = [False] * len(all_events)

        for i in range(len(all_events)):
            if used[i]:
                continue

            group = [all_events[i]]
            used[i] = True

            for j in range(i + 1, len(all_events)):
                if used[j]:
                    continue

                ref = group[0]
                candidate = all_events[j]

                freq_ok = abs(candidate.frequency - ref.frequency) < freq_tolerance_hz
                time_ok = abs(candidate.timestamp - ref.timestamp) < time_tolerance_ns

                if freq_ok and time_ok:
                    group.append(candidate)
                    used[j] = True

            if len(group) >= 1:
                combined = self._combine_events(group)
                correlated.append(combined)

        return correlated

    def _combine_events(self, events: List[InterferenceEvent]) -> InterferenceEvent:
        station_ids = list(set(s for e in events for s in e.station_ids))
        max_power_event = max(events, key=lambda e: e.power_db)
        avg_power = np.mean([e.power_db for e in events])
        avg_baseline = np.mean([e.baseline_power_db for e in events])
        avg_diff = np.mean([e.power_increase_db for e in events])

        max_diff = max(e.power_increase_db for e in events)
        severity = self._calculate_severity(max_diff)

        bandwidths = [e.bandwidth for e in events]
        avg_bandwidth = np.mean(bandwidths) if bandwidths else 0.0

        return InterferenceEvent(
            event_id=events[0].event_id,
            timestamp=events[0].timestamp,
            frequency=max_power_event.frequency,
            bandwidth=float(avg_bandwidth),
            power_db=float(avg_power),
            baseline_power_db=float(avg_baseline),
            power_increase_db=float(avg_diff),
            station_ids=station_ids,
            severity=severity,
            localized=len(station_ids) >= 3
        )

    def get_recent_events(self, limit: int = 100) -> List[InterferenceEvent]:
        return list(self._recent_events)[-limit:]

    def clear_events(self) -> None:
        self._recent_events.clear()
