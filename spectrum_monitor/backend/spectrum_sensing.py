import numpy as np
from scipy.signal import welch, hann
from scipy.ndimage import gaussian_filter1d
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import time

from ..config import config
from .iq_data import IQDataBatch


@dataclass
class PSDResult:
    frequencies: np.ndarray
    power_db: np.ndarray
    station_id: str
    center_frequency: float
    sample_rate: float
    noise_floor: float
    timestamp: int

    @property
    def num_points(self) -> int:
        return len(self.frequencies)

    def get_occupied_mask(self, threshold_db: Optional[float] = None) -> np.ndarray:
        threshold = threshold_db if threshold_db is not None else self.noise_floor + config.noise_threshold_db
        return self.power_db > threshold

    def get_occupied_bands(self, threshold_db: Optional[float] = None) -> List[dict]:
        mask = self.get_occupied_mask(threshold_db)
        return self._extract_bands(mask)

    def _extract_bands(self, mask: np.ndarray) -> List[dict]:
        bands = []
        freqs = self.frequencies
        power = self.power_db

        i = 0
        while i < len(mask):
            if mask[i]:
                start_idx = i
                while i < len(mask) and mask[i]:
                    i += 1
                end_idx = i - 1

                if end_idx > start_idx:
                    band_freqs = freqs[start_idx:end_idx + 1]
                    band_power = power[start_idx:end_idx + 1]

                    bands.append({
                        'freq_start': float(band_freqs[0]),
                        'freq_end': float(band_freqs[-1]),
                        'center_freq': float(np.mean(band_freqs)),
                        'bandwidth': float(band_freqs[-1] - band_freqs[0]),
                        'max_power': float(np.max(band_power)),
                        'avg_power': float(np.mean(band_power)),
                        'station_id': self.station_id,
                        'is_occupied': True
                    })
            i += 1

        return bands


@dataclass
class SpectrumOccupancy:
    timestamp: int
    freq_min: float
    freq_max: float
    bands: List[dict]
    total_occupied_bw: float
    occupancy_ratio: float
    station_id: Optional[str] = None


class SpectrumProcessor:
    def __init__(self, window_size: Optional[int] = None, overlap: Optional[int] = None):
        self.window_size = window_size or config.psd_window_size
        self.overlap = overlap or config.psd_overlap

    def compute_psd(self, iq_batch: IQDataBatch, window_size: Optional[int] = None) -> PSDResult:
        start_time = time.time()
        ws = window_size or self.window_size
        complex_data = iq_batch.complex_samples

        if len(complex_data) < ws:
            ws = len(complex_data)

        window = hann(ws, sym=False)
        freqs, psd = welch(
            complex_data,
            fs=iq_batch.sample_rate,
            window=window,
            nperseg=ws,
            noverlap=self.overlap if ws > self.overlap else ws // 2,
            scaling='density',
            axis=0,
            return_onesided=False
        )

        freqs_shifted = np.fft.fftshift(freqs)
        psd_shifted = np.fft.fftshift(psd)

        freqs_absolute = freqs_shifted + iq_batch.center_frequency

        psd_db = 10 * np.log10(psd_shifted + 1e-18)

        noise_floor = self._estimate_noise_floor(psd_db)

        elapsed = time.time() - start_time

        return PSDResult(
            frequencies=freqs_absolute,
            power_db=psd_db,
            station_id=iq_batch.station_id,
            center_frequency=iq_batch.center_frequency,
            sample_rate=iq_batch.sample_rate,
            noise_floor=noise_floor,
            timestamp=iq_batch.start_timestamp
        )

    def _estimate_noise_floor(self, psd_db: np.ndarray, method: str = 'median') -> float:
        if method == 'median':
            return float(np.median(psd_db))
        elif method == 'percentile':
            return float(np.percentile(psd_db, 10))
        elif method == 'histogram':
            hist, bin_edges = np.histogram(psd_db, bins=100)
            max_idx = np.argmax(hist)
            return float((bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2)
        else:
            return float(np.median(psd_db))

    def detect_occupancy(self, psd_result: PSDResult, threshold_db: Optional[float] = None) -> SpectrumOccupancy:
        threshold = threshold_db or (psd_result.noise_floor + config.noise_threshold_db)

        bands = psd_result.get_occupied_bands(threshold)

        total_bw = psd_result.frequencies[-1] - psd_result.frequencies[0]
        occupied_bw = sum(b['bandwidth'] for b in bands)
        occupancy_ratio = occupied_bw / total_bw if total_bw > 0 else 0.0

        return SpectrumOccupancy(
            timestamp=psd_result.timestamp,
            freq_min=float(psd_result.frequencies[0]),
            freq_max=float(psd_result.frequencies[-1]),
            bands=bands,
            total_occupied_bw=float(occupied_bw),
            occupancy_ratio=float(occupancy_ratio),
            station_id=psd_result.station_id
        )

    def aggregate_psd(self, psd_results: List[PSDResult], method: str = 'mean') -> PSDResult:
        if not psd_results:
            raise ValueError("No PSD results provided for aggregation")

        if len(psd_results) == 1:
            return psd_results[0]

        all_powers = np.array([r.power_db for r in psd_results])

        if method == 'mean':
            agg_power = np.mean(all_powers, axis=0)
        elif method == 'max':
            agg_power = np.max(all_powers, axis=0)
        elif method == 'median':
            agg_power = np.median(all_powers, axis=0)
        else:
            agg_power = np.mean(all_powers, axis=0)

        reference = psd_results[0]
        noise_floor = self._estimate_noise_floor(agg_power)

        return PSDResult(
            frequencies=reference.frequencies,
            power_db=agg_power,
            station_id='aggregated',
            center_frequency=reference.center_frequency,
            sample_rate=reference.sample_rate,
            noise_floor=noise_floor,
            timestamp=reference.timestamp
        )

    def smooth_psd(self, psd_result: PSDResult, sigma: float = 2.0) -> PSDResult:
        smoothed_power = gaussian_filter1d(psd_result.power_db, sigma=sigma)
        noise_floor = self._estimate_noise_floor(smoothed_power)

        return PSDResult(
            frequencies=psd_result.frequencies,
            power_db=smoothed_power,
            station_id=psd_result.station_id,
            center_frequency=psd_result.center_frequency,
            sample_rate=psd_result.sample_rate,
            noise_floor=noise_floor,
            timestamp=psd_result.timestamp
        )

    @staticmethod
    def get_psd_at_frequency(psd_result: PSDResult, target_freq: float) -> Tuple[float, float]:
        idx = (np.abs(psd_result.frequencies - target_freq)).argmin()
        return float(psd_result.frequencies[idx]), float(psd_result.power_db[idx])

    def generate_spectrum_heatmap(self, iq_batches: List[IQDataBatch],
                                   time_bins: int = 50, freq_bins: int = 100) -> dict:
        if not iq_batches:
            return {}

        all_psds = []
        timestamps = []

        for batch in iq_batches:
            psd = self.compute_psd(batch)
            all_psds.append(psd.power_db)
            timestamps.append(batch.start_timestamp)

        if not all_psds:
            return {}

        reference_freqs = all_psds[0]
        if len(all_psds) == 1:
            psd_matrix = np.array([all_psds[0]])
        else:
            min_len = min(len(p) for p in all_psds)
            psd_matrix = np.array([p[:min_len] for p in all_psds])

        n_time, n_freq = psd_matrix.shape

        if n_time > time_bins:
            step = n_time // time_bins
            psd_matrix = psd_matrix[::step, :]
            timestamps = timestamps[::step]

        if n_freq > freq_bins:
            step = n_freq // freq_bins
            psd_matrix = psd_matrix[:, ::step]

        first_batch = iq_batches[0]

        return {
            'start_time': timestamps[0],
            'end_time': timestamps[-1] if len(timestamps) > 1 else timestamps[0],
            'freq_min': float(first_batch.center_frequency - first_batch.sample_rate / 2),
            'freq_max': float(first_batch.center_frequency + first_batch.sample_rate / 2),
            'time_axis': np.array(timestamps),
            'freq_axis': np.linspace(
                first_batch.center_frequency - first_batch.sample_rate / 2,
                first_batch.center_frequency + first_batch.sample_rate / 2,
                psd_matrix.shape[1]
            ),
            'power_matrix': psd_matrix,
            'max_power': float(np.max(psd_matrix)),
            'min_power': float(np.min(psd_matrix))
        }
