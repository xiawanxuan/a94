import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import time

from ..config import config
from .spectrum_sensing import SpectrumProcessor

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


@dataclass
class OccupancyTimeSeries:
    station_id: str
    frequency_band: Tuple[float, float]
    center_frequency: float
    bandwidth: float
    timestamps: List[int] = field(default_factory=list)
    occupancy_ratios: List[float] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            'ds': [datetime.fromtimestamp(ts / 1e9) for ts in self.timestamps],
            'y': self.occupancy_ratios
        })

    def __len__(self) -> int:
        return len(self.timestamps)


@dataclass
class BandPrediction:
    center_frequency: float
    bandwidth: float
    freq_start: float
    freq_end: float
    timestamps: List[int]
    occupancy_probabilities: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    trend: Optional[np.ndarray] = None

    @property
    def average_probability(self) -> float:
        return float(np.mean(self.occupancy_probabilities))

    @property
    def peak_probability(self) -> float:
        return float(np.max(self.occupancy_probabilities))


@dataclass
class SpectrumPredictionResult:
    station_id: str
    prediction_start: int
    prediction_end: int
    time_step_seconds: int
    num_future_steps: int
    band_predictions: List[BandPrediction]
    historical_data_points: int
    model_fit_time: float
    prediction_time: float

    def get_heatmap_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.band_predictions:
            return np.array([]), np.array([]), np.array([])

        timestamps = np.array(self.band_predictions[0].timestamps)
        freqs = np.array([bp.center_frequency for bp in self.band_predictions])
        heatmap = np.vstack([bp.occupancy_probabilities for bp in self.band_predictions])

        return freqs, timestamps, heatmap


class SpectrumPredictor:
    def __init__(self,
                 prediction_horizon_hours: float = 1.0,
                 time_interval_minutes: int = 5,
                 freq_bandwidth_mhz: float = 1.0,
                 changepoint_prior_scale: float = 0.05):
        self.prediction_horizon_hours = prediction_horizon_hours
        self.time_interval_minutes = time_interval_minutes
        self.freq_bandwidth_mhz = freq_bandwidth_mhz
        self.changepoint_prior_scale = changepoint_prior_scale

    def prepare_time_series(self,
                          occupancy_records: List[Dict],
                          station_id: str,
                          freq_min: Optional[float] = None,
                          freq_max: Optional[float] = None) -> List[OccupancyTimeSeries]:
        freq_min = freq_min or config.freq_min
        freq_max = freq_max or config.freq_max

        bandwidth_hz = self.freq_bandwidth_mhz * 1e6
        num_bands = int(np.ceil((freq_max - freq_min) / bandwidth_hz))

        band_series = {}

        for i in range(num_bands):
            band_start = freq_min + i * bandwidth_hz
            band_end = min(freq_min + (i + 1) * bandwidth_hz, freq_max)
            center = (band_start + band_end) / 2
            bw = band_end - band_start
            band_series[i] = OccupancyTimeSeries(
                station_id=station_id,
                frequency_band=(band_start, band_end),
                center_frequency=center,
                bandwidth=bw
            )

        for record in occupancy_records:
            ts = record['timestamp']
            bands = record.get('bands', [])

            for i in range(num_bands):
                band_start = freq_min + i * bandwidth_hz
                band_end = min(freq_min + (i + 1) * bandwidth_hz, freq_max)

                occupancy = 0.0
                for b in bands:
                    b_start = b.get('freq_start', b.get('center_freq', 0) - b.get('bandwidth', 0) / 2)
                    b_end = b.get('freq_end', b.get('center_freq', 0) + b.get('bandwidth', 0) / 2)

                    overlap_start = max(band_start, b_start)
                    overlap_end = min(band_end, b_end)

                    if overlap_end > overlap_start:
                        overlap = overlap_end - overlap_start
                        occupancy += overlap / (band_end - band_start)

                occupancy = min(1.0, occupancy)

                band_series[i].timestamps.append(ts)
                band_series[i].occupancy_ratios.append(occupancy)

        return list(band_series.values())

    def predict_band(self, ts_data: OccupancyTimeSeries) -> Optional[Tuple[BandPrediction, float, float]]:
        if len(ts_data) < 10:
            return None

        df = ts_data.to_dataframe()

        model_start = time.time()

        m = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            daily_seasonality=True,
            weekly_seasonality='auto',
            yearly_seasonality=False
        )

        df_cap = df.copy()
        df_cap['cap'] = 1.0
        df_cap['floor'] = 0.0

        m.fit(df_cap)

        model_fit_duration = time.time() - model_start

        future_steps = int(self.prediction_horizon_hours * 60 / self.time_interval_minutes)

        prediction_start = time.time()

        future = m.make_future_dataframe(
            periods=future_steps,
            freq=f'{self.time_interval_minutes}T'
        )
        future['cap'] = 1.0
        future['floor'] = 0.0

        forecast = m.predict(future)

        prediction_duration = time.time() - prediction_start

        future_forecast = forecast.tail(future_steps)

        now_ns = int(time.time() * 1e9)
        timestamps = []
        probs = []
        lower = []
        upper = []

        for i, row in enumerate(future_forecast.itertuples()):
            ts = now_ns + int(i * self.time_interval_minutes * 60 * 1e9)
            timestamps.append(ts)
            probs.append(np.clip(float(row.yhat), 0.0, 1.0))
            lower.append(np.clip(float(row.yhat_lower), 0.0, 1.0))
            upper.append(np.clip(float(row.yhat_upper), 0.0, 1.0))

        return BandPrediction(
            center_frequency=ts_data.center_frequency,
            bandwidth=ts_data.bandwidth,
            freq_start=ts_data.frequency_band[0],
            freq_end=ts_data.frequency_band[1],
            timestamps=timestamps,
            occupancy_probabilities=np.array(probs),
            lower_bound=np.array(lower),
            upper_bound=np.array(upper),
            trend=future_forecast['trend'].values
        ), model_fit_duration, prediction_duration

    def predict(self,
                occupancy_records: List[Dict],
                station_id: str,
                freq_min: Optional[float] = None,
                freq_max: Optional[float] = None) -> Optional[SpectrumPredictionResult]:
        if not occupancy_records:
            return None

        time_series_list = self.prepare_time_series(
            occupancy_records,
            station_id,
            freq_min,
            freq_max
        )

        if PROPHET_AVAILABLE:
            return self._predict_prophet(time_series_list, station_id)
        else:
            return self._predict_statistical(time_series_list, station_id)

    def _predict_prophet(self, time_series_list: List[OccupancyTimeSeries],
                         station_id: str) -> Optional[SpectrumPredictionResult]:
        predictions = []
        total_fit_time = 0.0
        total_pred_time = 0.0

        for ts_data in time_series_list:
            result = self.predict_band(ts_data)
            if result:
                band_pred, fit_t, pred_t = result
                predictions.append(band_pred)
                total_fit_time += fit_t
                total_pred_time += pred_t

        if predictions:
            return SpectrumPredictionResult(
                station_id=station_id,
                prediction_start=int(time.time() * 1e9),
                prediction_end=int(time.time() * 1e9) + int(self.prediction_horizon_hours * 3600 * 1e9),
                time_step_seconds=self.time_interval_minutes * 60,
                num_future_steps=len(predictions[0].occupancy_probabilities),
                band_predictions=predictions,
                historical_data_points=len(time_series_list[0].timestamps),
                model_fit_time=total_fit_time,
                prediction_time=total_pred_time
            )

        return None

    def _predict_statistical(self, time_series_list: List[OccupancyTimeSeries],
                             station_id: str) -> Optional[SpectrumPredictionResult]:
        predictions = []
        start_time = time.time()

        future_steps = int(self.prediction_horizon_hours * 60 / self.time_interval_minutes)

        for ts_data in time_series_list:
            if len(ts_data) < 2:
                continue

            ratios = np.array(ts_data.occupancy_ratios)
            ts_arr = np.array(ts_data.timestamps, dtype=np.float64)

            if len(ts_arr) > 24:
                recent = ratios[-24:]
            else:
                recent = ratios

            mean_occ = float(np.mean(recent))

            hours_arr = np.array([
                datetime.fromtimestamp(t / 1e9).hour + datetime.fromtimestamp(t / 1e9).minute / 60.0
                for t in ts_arr
            ])

            hourly_avg = {}
            for h, r in zip(hours_arr, ratios):
                h_bin = int(h)
                if h_bin not in hourly_avg:
                    hourly_avg[h_bin] = []
                hourly_avg[h_bin].append(r)

            hourly_profile = {}
            for h_bin, vals in hourly_avg.items():
                hourly_profile[h_bin] = float(np.mean(vals))

            now_ns = int(time.time() * 1e9)
            timestamps = []
            probs = []
            lower = []
            upper = []

            std_occ = float(np.std(recent)) if len(recent) > 1 else 0.1

            for i in range(future_steps):
                ts = now_ns + int(i * self.time_interval_minutes * 60 * 1e9)
                timestamps.append(ts)

                hour = datetime.fromtimestamp(ts / 1e9).hour + datetime.fromtimestamp(ts / 1e9).minute / 60.0
                h_bin = int(hour)

                if h_bin in hourly_profile:
                    prob = hourly_profile[h_bin]
                else:
                    prob = mean_occ

                prob = prob + np.random.normal(0, std_occ * 0.1)
                prob = np.clip(prob, 0.0, 1.0)

                probs.append(float(prob))
                lower.append(float(np.clip(prob - 1.96 * std_occ, 0.0, 1.0)))
                upper.append(float(np.clip(prob + 1.96 * std_occ, 0.0, 1.0)))

            predictions.append(BandPrediction(
                center_frequency=ts_data.center_frequency,
                bandwidth=ts_data.bandwidth,
                freq_start=ts_data.frequency_band[0],
                freq_end=ts_data.frequency_band[1],
                timestamps=timestamps,
                occupancy_probabilities=np.array(probs),
                lower_bound=np.array(lower),
                upper_bound=np.array(upper)
            ))

        elapsed = time.time() - start_time

        if predictions:
            return SpectrumPredictionResult(
                station_id=station_id,
                prediction_start=int(time.time() * 1e9),
                prediction_end=int(time.time() * 1e9) + int(self.prediction_horizon_hours * 3600 * 1e9),
                time_step_seconds=self.time_interval_minutes * 60,
                num_future_steps=future_steps,
                band_predictions=predictions,
                historical_data_points=len(time_series_list[0].timestamps),
                model_fit_time=0.0,
                prediction_time=elapsed
            )

        return None

    def generate_simulated_history(self,
                                  station_id: str,
                                  freq_min: float,
                                  freq_max: float,
                                  hours: float = 24.0) -> List[Dict]:
        bandwidth_hz = self.freq_bandwidth_mhz * 1e6
        num_bands = int(np.ceil((freq_max - freq_min) / bandwidth_hz))

        time_step = self.time_interval_minutes * 60
        num_points = int(hours * 3600 / time_step)

        now_ns = int(time.time() * 1e9)

        records = []

        for i in range(num_points):
            ts = now_ns - int((num_points - i) * time_step * 1e9)

            hour_of_day = datetime.fromtimestamp(ts / 1e9).hour

            base_occupancy = 0.1 + 0.3 * np.sin(2 * np.pi * hour_of_day / 24 + np.pi / 3)

            bands = []
            for b in range(num_bands):
                center = freq_min + (b + 0.5) * bandwidth_hz
                band_occ = base_occupancy * (0.5 + 0.5 * np.sin(2 * np.pi * b / num_bands)) + np.random.normal(0, 0.1)
                band_occ = np.clip(band_occ, 0.0, 1.0)

                if band_occ > 0.2:
                    bands.append({
                        'freq_start': freq_min + b * bandwidth_hz,
                        'freq_end': freq_min + (b + 1) * bandwidth_hz,
                        'center_freq': center,
                        'bandwidth': bandwidth_hz,
                        'max_power': -80 + band_occ * 40
                    })

            total_occ = sum(b['bandwidth'] for b in bands) / (freq_max - freq_min)

            records.append({
                'timestamp': ts,
                'freq_min': freq_min,
                'freq_max': freq_max,
                'total_occupied_bw': sum(b['bandwidth'] for b in bands),
                'occupancy_ratio': min(1.0, total_occ),
                'bands': bands
            })

        return records
