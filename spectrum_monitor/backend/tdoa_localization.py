import numpy as np
from scipy.optimize import least_squares
from scipy.signal import correlate, correlation_lags
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import time
import math

from .iq_data import IQDataBatch
from .interference_detection import InterferenceEvent

SPEED_OF_LIGHT = 299792458.0
EARTH_RADIUS = 6371000.0


@dataclass
class StationPosition:
    station_id: str
    latitude: float
    longitude: float
    altitude: float
    active: bool = True

    def to_ecef(self) -> np.ndarray:
        lat_rad = math.radians(self.latitude)
        lon_rad = math.radians(self.longitude)

        a = 6378137.0
        f = 1 / 298.257223563
        e2 = 1 - (1 - f) ** 2

        N = a / math.sqrt(1 - e2 * math.sin(lat_rad) ** 2)

        x = (N + self.altitude) * math.cos(lat_rad) * math.cos(lon_rad)
        y = (N + self.altitude) * math.cos(lat_rad) * math.sin(lon_rad)
        z = (N * (1 - e2) + self.altitude) * math.sin(lat_rad)

        return np.array([x, y, z])

    @staticmethod
    def from_ecef(x: float, y: float, z: float) -> Tuple[float, float, float]:
        a = 6378137.0
        f = 1 / 298.257223563
        e2 = 1 - (1 - f) ** 2

        p = math.sqrt(x ** 2 + y ** 2)
        theta = math.atan2(z * a, p * (1 - e2) * a)

        lon = math.atan2(y, x)
        lat = math.atan2(
            z + e2 * (1 - e2) * a * math.sin(theta) ** 3,
            p - e2 * a * math.cos(theta) ** 3
        )

        N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        alt = p / math.cos(lat) - N

        return math.degrees(lat), math.degrees(lon), alt


@dataclass
class TDOAMeasurement:
    station_id_1: str
    station_id_2: str
    tdoa_seconds: float
    tdoa_uncertainty: float = 1e-7
    correlation_peak_ratio: float = 1.0
    correlation_peak_width: float = 1.0
    multipath_probability: float = 0.0

    @property
    def distance_difference(self) -> float:
        return self.tdoa_seconds * SPEED_OF_LIGHT

    @property
    def is_los_candidate(self) -> bool:
        return self.multipath_probability < 0.5 and self.correlation_peak_ratio > 1.5


@dataclass
class LocalizationResult:
    success: bool
    message: str
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0
    latitude_error: float = 0.0
    longitude_error: float = 0.0
    num_stations_used: int = 0
    rmse: float = 0.0
    event_id: Optional[int] = None
    los_stations: List[str] = field(default_factory=list)
    rejected_stations: List[str] = field(default_factory=list)
    station_residuals_ns: Dict[str, float] = field(default_factory=dict)
    station_multipath_prob: Dict[str, float] = field(default_factory=dict)
    num_tdoa_measurements: int = 0
    num_tdoa_rejected: int = 0
    iterations_run: int = 0

    def to_dict(self) -> dict:
        return {
            'success': self.success,
            'message': self.message,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'altitude': self.altitude,
            'latitude_error': self.latitude_error,
            'longitude_error': self.longitude_error,
            'num_stations_used': self.num_stations_used,
            'rmse': self.rmse,
            'event_id': self.event_id,
            'los_stations': self.los_stations,
            'rejected_stations': self.rejected_stations,
            'station_residuals_ns': {k: v for k, v in self.station_residuals_ns.items()},
            'station_multipath_prob': {k: v for k, v in self.station_multipath_prob.items()},
            'num_tdoa_measurements': self.num_tdoa_measurements,
            'num_tdoa_rejected': self.num_tdoa_rejected,
            'iterations_run': self.iterations_run,
        }


class TDOACalculator:
    def __init__(self):
        pass

    def compute_tdoa(self, batch1: IQDataBatch, batch2: IQDataBatch,
                    target_freq: Optional[float] = None) -> TDOAMeasurement:
        signal1 = batch1.complex_samples
        signal2 = batch2.complex_samples

        if target_freq is not None:
            signal1 = self._filter_signal(signal1, batch1.sample_rate, target_freq)
            signal2 = self._filter_signal(signal2, batch2.sample_rate, target_freq)

        min_len = min(len(signal1), len(signal2))
        signal1 = signal1[:min_len]
        signal2 = signal2[:min_len]

        signal1_norm = signal1 / (np.std(signal1) + 1e-12)
        signal2_norm = signal2 / (np.std(signal2) + 1e-12)

        correlation = correlate(signal2_norm, signal1_norm, mode='full', method='fft')
        corr_abs = np.abs(correlation)
        lags = correlation_lags(len(signal2_norm), len(signal1_norm), mode='full')

        max_idx = int(np.argmax(corr_abs))
        sample_lag = lags[max_idx]
        tdoa = sample_lag / batch1.sample_rate

        peak_ratio = self._compute_peak_ratio(corr_abs, max_idx)
        peak_width = self._compute_peak_width(corr_abs, max_idx, batch1.sample_rate)
        multipath_prob = self._compute_multipath_probability(
            corr_abs, max_idx, peak_ratio, peak_width, batch1.sample_rate
        )
        uncertainty = self._estimate_uncertainty(corr_abs, max_idx, batch1.sample_rate, peak_ratio)

        return TDOAMeasurement(
            station_id_1=batch1.station_id,
            station_id_2=batch2.station_id,
            tdoa_seconds=float(tdoa),
            tdoa_uncertainty=uncertainty,
            correlation_peak_ratio=peak_ratio,
            correlation_peak_width=peak_width,
            multipath_probability=multipath_prob
        )

    def _filter_signal(self, signal: np.ndarray, sample_rate: float,
                       target_freq: float, bandwidth: float = 1e5) -> np.ndarray:
        n = len(signal)
        freqs = np.fft.fftfreq(n, 1 / sample_rate)

        fft_signal = np.fft.fft(signal)

        mask = np.abs(freqs - target_freq) < bandwidth / 2
        fft_filtered = fft_signal * mask

        return np.fft.ifft(fft_filtered)

    def _compute_peak_ratio(self, corr_abs: np.ndarray, max_idx: int,
                            min_separation: int = 50) -> float:
        n = len(corr_abs)
        peak_value = corr_abs[max_idx]

        if peak_value < 1e-9:
            return 1.0

        mask = np.ones(n, dtype=bool)
        left = max(0, max_idx - min_separation)
        right = min(n, max_idx + min_separation + 1)
        mask[left:right] = False

        remaining = corr_abs[mask]
        if len(remaining) == 0:
            return 10.0

        second_peak = float(np.max(remaining))

        if second_peak < 1e-9:
            return 10.0

        return float(peak_value / second_peak)

    def _compute_peak_width(self, corr_abs: np.ndarray, max_idx: int,
                            sample_rate: float) -> float:
        peak = corr_abs[max_idx]
        if peak < 1e-9:
            return float(sample_rate)

        half_max = peak / 2.0

        left_idx = max_idx
        while left_idx > 0 and corr_abs[left_idx] > half_max:
            left_idx -= 1

        right_idx = max_idx
        while right_idx < len(corr_abs) - 1 and corr_abs[right_idx] > half_max:
            right_idx += 1

        width_samples = max(right_idx - left_idx, 2)
        width_seconds = width_samples / sample_rate

        return float(width_seconds)

    def _compute_multipath_probability(self, corr_abs: np.ndarray, max_idx: int,
                                        peak_ratio: float, peak_width: float,
                                        sample_rate: float) -> float:
        prob = 0.0

        expected_width = 2.0 / sample_rate * 100
        if peak_width > expected_width * 3:
            prob += 0.4
        elif peak_width > expected_width * 2:
            prob += 0.2
        elif peak_width > expected_width * 1.5:
            prob += 0.1

        if peak_ratio < 1.5:
            prob += 0.4
        elif peak_ratio < 2.0:
            prob += 0.2
        elif peak_ratio < 3.0:
            prob += 0.1

        n = len(corr_abs)
        quarter = n // 4
        region_start = max(0, max_idx - quarter)
        region_end = min(n, max_idx + quarter)
        region = corr_abs[region_start:region_end]

        if len(region) > 100:
            from scipy.signal import find_peaks
            try:
                peaks, properties = find_peaks(region, height=np.mean(region) + np.std(region),
                                               distance=20)
                if len(peaks) >= 3:
                    prob += 0.2
            except Exception:
                pass

        return float(min(prob, 1.0))

    def _estimate_uncertainty(self, corr_abs: np.ndarray, max_idx: int,
                              sample_rate: float, peak_ratio: float = 1.0) -> float:
        peak = corr_abs[max_idx]

        if peak < 1e-9:
            return 1e-6

        half_max = peak / np.sqrt(2)

        left_idx = max_idx
        while left_idx > 0 and corr_abs[left_idx] > half_max:
            left_idx -= 1

        right_idx = max_idx
        while right_idx < len(corr_abs) - 1 and corr_abs[right_idx] > half_max:
            right_idx += 1

        width_samples = max(right_idx - left_idx, 2)

        base_uncertainty = width_samples / (2 * sample_rate * peak)

        snr_factor = max(1.0, 3.0 / peak_ratio)
        uncertainty = base_uncertainty * snr_factor

        return float(max(uncertainty, 1e-9))


class TDOALocalizer:
    def __init__(self, residual_threshold_ns: float = 500.0,
                 max_iterations: int = 10, enable_multipath_rejection: bool = True):
        self.calculator = TDOACalculator()
        self.stations: Dict[str, StationPosition] = {}
        self.residual_threshold_ns = residual_threshold_ns
        self.max_iterations = max_iterations
        self.enable_multipath_rejection = enable_multipath_rejection

    def register_station(self, position: StationPosition) -> None:
        self.stations[position.station_id] = position

    def get_station_position(self, station_id: str) -> Optional[StationPosition]:
        return self.stations.get(station_id)

    def localize(self, measurements: List[TDOAMeasurement], event_id: Optional[int] = None) -> LocalizationResult:
        start_time = time.time()

        station_ids = set()
        for m in measurements:
            station_ids.add(m.station_id_1)
            station_ids.add(m.station_id_2)

        available_stations = [sid for sid in station_ids if sid in self.stations]
        num_stations = len(available_stations)

        if num_stations < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 stations, only {num_stations} available with valid positions",
                num_stations_used=num_stations,
                event_id=event_id,
                num_tdoa_measurements=len(measurements)
            )

        valid_measurements = []
        for m in measurements:
            if m.station_id_1 in self.stations and m.station_id_2 in self.stations:
                valid_measurements.append(m)

        if len(valid_measurements) < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 valid TDOA measurements, only {len(valid_measurements)} available",
                num_stations_used=num_stations,
                event_id=event_id,
                num_tdoa_measurements=len(measurements)
            )

        station_ecef = {}
        for sid in available_stations:
            station_ecef[sid] = self.stations[sid].to_ecef()

        station_multipath_prob = self._aggregate_station_multipath_prob(
            valid_measurements, available_stations
        )

        if self.enable_multipath_rejection:
            result = self._robust_localize_ransac(
                valid_measurements, available_stations, station_ecef,
                station_multipath_prob, start_time, event_id
            )
        else:
            result = self._standard_localize(
                valid_measurements, available_stations, station_ecef,
                start_time, event_id
            )

        result.num_tdoa_measurements = len(measurements)
        result.station_multipath_prob = station_multipath_prob
        return result

    def _aggregate_station_multipath_prob(self, measurements: List[TDOAMeasurement],
                                           station_ids: List[str]) -> Dict[str, float]:
        station_probs: Dict[str, List[float]] = {sid: [] for sid in station_ids}

        for m in measurements:
            if m.station_id_1 in station_probs:
                station_probs[m.station_id_1].append(m.multipath_probability)
            if m.station_id_2 in station_probs:
                station_probs[m.station_id_2].append(m.multipath_probability)

        result = {}
        for sid, probs in station_probs.items():
            if probs:
                result[sid] = float(np.mean(probs))
            else:
                result[sid] = 0.0
        return result

    def _robust_localize_ransac(self, measurements: List[TDOAMeasurement],
                                 station_ids: List[str],
                                 station_ecef: Dict[str, np.ndarray],
                                 station_multipath_prob: Dict[str, float],
                                 start_time: float, event_id: Optional[int]) -> LocalizationResult:
        best_result = None
        best_inlier_count = 0
        best_residual = float('inf')
        best_inlier_stations = set(station_ids)
        best_rejected = []
        iterations = 0

        candidate_stations = [sid for sid in station_ids
                              if station_multipath_prob.get(sid, 1.0) < 0.8]

        if len(candidate_stations) < 3:
            candidate_stations = station_ids.copy()

        initial_guess = self._get_initial_guess(candidate_stations, station_ecef)

        current_stations = candidate_stations.copy()
        rejected_stations = []

        for iteration in range(self.max_iterations):
            iterations += 1

            if len(current_stations) < 3:
                break

            current_measurements = [
                m for m in measurements
                if m.station_id_1 in current_stations and m.station_id_2 in current_stations
            ]

            if len(current_measurements) < 3:
                break

            irls_result = self._irls_localize(
                current_measurements, current_stations, station_ecef, initial_guess
            )

            if not irls_result['success']:
                break

            residuals_per_measurement = irls_result['residuals_ns']
            station_residuals = self._aggregate_station_residuals(
                current_measurements, residuals_per_measurement, current_stations
            )

            mad = self._median_absolute_deviation(list(station_residuals.values()))
            threshold = max(self.residual_threshold_ns, 3.0 * mad + 50.0)

            worst_station = None
            worst_residual = 0.0
            for sid, res in station_residuals.items():
                multipath_factor = (1.0 + station_multipath_prob.get(sid, 0.0))
                adjusted_residual = res * multipath_factor
                if adjusted_residual > threshold and adjusted_residual > worst_residual:
                    worst_station = sid
                    worst_residual = adjusted_residual

            current_rmse = irls_result['rmse_ns']

            if worst_station is None:
                if best_result is None or current_rmse < best_residual:
                    best_result = irls_result
                    best_inlier_count = len(current_stations)
                    best_residual = current_rmse
                    best_inlier_stations = set(current_stations)
                    best_rejected = rejected_stations.copy()
                break

            if len(current_stations) - 1 < 3:
                if best_result is None:
                    best_result = irls_result
                    best_inlier_stations = set(current_stations)
                    best_rejected = rejected_stations.copy()
                break

            if best_result is None or current_rmse < best_residual:
                best_result = irls_result
                best_inlier_count = len(current_stations)
                best_residual = current_rmse
                best_inlier_stations = set(current_stations)
                best_rejected = rejected_stations.copy()

            current_stations.remove(worst_station)
            rejected_stations.append(worst_station)

            valid_positions = np.array([station_ecef[sid] for sid in current_stations])
            initial_guess = np.mean(valid_positions, axis=0)

        if best_result is None:
            return self._standard_localize(
                measurements, station_ids, station_ecef, start_time, event_id
            )

        x, y, z = best_result['position']
        lat, lon, alt = StationPosition.from_ecef(x, y, z)
        lat_err, lon_err = self._estimate_errors_from_cov(
            best_result.get('covariance', None), x, y, z
        )

        station_residuals_final = self._aggregate_station_residuals(
            [m for m in measurements
             if m.station_id_1 in best_inlier_stations and m.station_id_2 in best_inlier_stations],
            best_result['residuals_ns'],
            list(best_inlier_stations)
        )

        station_residuals_ns = {sid: float(res) for sid, res in station_residuals_final.items()}
        for sid in best_rejected:
            station_residuals_ns[sid] = float('nan')

        elapsed = time.time() - start_time
        num_rejected_tdoa = len(measurements) - len([
            m for m in measurements
            if m.station_id_1 in best_inlier_stations and m.station_id_2 in best_inlier_stations
        ])

        return LocalizationResult(
            success=True,
            message=(f"Robust localization completed in {elapsed * 1000:.2f}ms, "
                     f"used {len(best_inlier_stations)}/{len(station_ids)} stations "
                     f"({len(best_rejected)} rejected: {', '.join(best_rejected)})"),
            latitude=float(lat),
            longitude=float(lon),
            altitude=float(max(alt, 0.0)),
            latitude_error=lat_err,
            longitude_error=lon_err,
            num_stations_used=len(best_inlier_stations),
            rmse=float(best_result['rmse_ns'] * 1e-9),
            event_id=event_id,
            los_stations=sorted(list(best_inlier_stations)),
            rejected_stations=sorted(best_rejected),
            station_residuals_ns=station_residuals_ns,
            num_tdoa_rejected=num_rejected_tdoa,
            iterations_run=iterations
        )

    def _irls_localize(self, measurements: List[TDOAMeasurement],
                        station_ids: List[str],
                        station_ecef: Dict[str, np.ndarray],
                        initial_guess: np.ndarray) -> dict:
        equations = self._build_equations(measurements, station_ids, station_ecef)

        if len(equations) < 3:
            return {'success': False}

        weights = np.ones(len(equations))
        position = initial_guess.copy()
        final_residuals = np.zeros(len(equations))

        for irls_iter in range(5):
            try:
                result = least_squares(
                    self._weighted_residuals,
                    position,
                    args=(equations, weights),
                    method='lm',
                    max_nfev=500
                )

                if not result.success and result.status < 2:
                    result = least_squares(
                        self._weighted_residuals,
                        position,
                        args=(equations, weights),
                        method='trf',
                        bounds=([-1e8, -1e8, -1e8], [1e8, 1e8, 1e8]),
                        max_nfev=1000
                    )

                position = result.x
                raw_residuals = self._residuals(position, equations)

                abs_res = np.abs(raw_residuals)
                mad = self._median_absolute_deviation(abs_res)
                c = max(1.4826 * mad, 1e-9)

                weights = self._huber_weights(raw_residuals / c, k=1.345)
                final_residuals = raw_residuals

            except Exception:
                break

        rmse_ns = float(np.sqrt(np.mean(final_residuals ** 2))) * 1e9
        residuals_ns = final_residuals * 1e9

        covariance = None
        try:
            from scipy.optimize import least_squares as _ls
            result_check = least_squares(
                self._weighted_residuals,
                position,
                args=(equations, weights),
                method='lm',
                max_nfev=100
            )
            if result_check.jac is not None and result_check.fun is not None:
                J = result_check.jac
                n = len(result_check.fun)
                p = 3
                if n > p:
                    try:
                        covariance = np.linalg.inv(J.T @ J) * (result_check.cost / (n - p))
                    except np.linalg.LinAlgError:
                        pass
        except Exception:
            pass

        return {
            'success': True,
            'position': position,
            'rmse_ns': rmse_ns,
            'residuals_ns': residuals_ns,
            'covariance': covariance,
            'measurements_used': measurements
        }

    def _standard_localize(self, measurements: List[TDOAMeasurement],
                            station_ids: List[str],
                            station_ecef: Dict[str, np.ndarray],
                            start_time: float, event_id: Optional[int]) -> LocalizationResult:
        ref_station = station_ids[0]
        equations = self._build_equations(measurements, station_ids, station_ecef)
        initial_guess = self._get_initial_guess(station_ids, station_ecef)

        try:
            result = least_squares(
                self._residuals,
                initial_guess,
                args=(equations,),
                method='lm',
                max_nfev=1000
            )

            if not result.success and result.status < 2:
                result = least_squares(
                    self._residuals,
                    initial_guess,
                    args=(equations,),
                    method='trf',
                    bounds=([-1e8, -1e8, -1e8], [1e8, 1e8, 1e8]),
                    max_nfev=2000
                )

            x, y, z = result.x
            lat, lon, alt = StationPosition.from_ecef(x, y, z)

            raw_residuals_ns = result.fun * 1e9
            rmse_ns = float(np.sqrt(np.mean(raw_residuals_ns ** 2)))

            station_residuals = self._aggregate_station_residuals(
                measurements, raw_residuals_ns, station_ids
            )

            lat_err, lon_err = self._estimate_errors(result, x, y, z)

            elapsed = time.time() - start_time

            return LocalizationResult(
                success=True,
                message=f"Standard localization completed in {elapsed * 1000:.2f}ms (multipath rejection disabled/failed)",
                latitude=float(lat),
                longitude=float(lon),
                altitude=float(max(alt, 0.0)),
                latitude_error=lat_err,
                longitude_error=lon_err,
                num_stations_used=len(station_ids),
                rmse=float(rmse_ns * 1e-9),
                event_id=event_id,
                los_stations=sorted(station_ids),
                rejected_stations=[],
                station_residuals_ns={sid: float(res) for sid, res in station_residuals.items()}
            )

        except Exception as e:
            return LocalizationResult(
                success=False,
                message=f"Localization failed: {str(e)}",
                num_stations_used=len(station_ids),
                event_id=event_id
            )

    def _build_equations(self, measurements: List[TDOAMeasurement],
                          station_ids: List[str],
                          station_ecef: Dict[str, np.ndarray]) -> List:
        ref_station = station_ids[0]
        ref_pos = station_ecef[ref_station]
        equations = []

        for m in measurements:
            if m.station_id_1 == ref_station:
                pos1 = ref_pos
                pos2 = station_ecef[m.station_id_2]
                tdoa = m.tdoa_seconds
                sigma = m.tdoa_uncertainty
                equations.append((pos1, pos2, tdoa, sigma, m))
            elif m.station_id_2 == ref_station:
                pos1 = ref_pos
                pos2 = station_ecef[m.station_id_1]
                tdoa = -m.tdoa_seconds
                sigma = m.tdoa_uncertainty
                equations.append((pos1, pos2, tdoa, sigma, m))
            else:
                pos1 = station_ecef[m.station_id_1]
                pos2 = station_ecef[m.station_id_2]
                tdoa = m.tdoa_seconds
                sigma = m.tdoa_uncertainty
                equations.append((pos1, pos2, tdoa, sigma, m))

        return equations

    def _aggregate_station_residuals(self, measurements: List[TDOAMeasurement],
                                       residuals_ns: np.ndarray,
                                       station_ids: List[str]) -> Dict[str, float]:
        station_residuals: Dict[str, List[float]] = {sid: [] for sid in station_ids}

        for i, m in enumerate(measurements):
            if i >= len(residuals_ns):
                break
            abs_res = abs(float(residuals_ns[i]))
            if m.station_id_1 in station_residuals:
                station_residuals[m.station_id_1].append(abs_res)
            if m.station_id_2 in station_residuals:
                station_residuals[m.station_id_2].append(abs_res)

        result = {}
        for sid, res_list in station_residuals.items():
            if res_list:
                result[sid] = float(np.median(res_list))
            else:
                result[sid] = float('inf')
        return result

    def _huber_weights(self, normalized_residuals: np.ndarray, k: float = 1.345) -> np.ndarray:
        abs_r = np.abs(normalized_residuals)
        weights = np.ones_like(normalized_residuals)
        mask = abs_r > k
        weights[mask] = k / abs_r[mask]
        return weights

    def _median_absolute_deviation(self, values) -> float:
        arr = np.array(list(values), dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return 1e-6
        median = np.median(arr)
        return float(np.median(np.abs(arr - median)))

    def _get_initial_guess(self, station_ids: List[str],
                           station_ecef: Dict[str, np.ndarray]) -> np.ndarray:
        positions = np.array([station_ecef[sid] for sid in station_ids])
        return np.mean(positions, axis=0)

    def _weighted_residuals(self, pos: np.ndarray, equations: List, weights: np.ndarray) -> np.ndarray:
        x, y, z = pos
        source_pos = np.array([x, y, z])

        residuals = []
        for i, eq in enumerate(equations):
            pos1, pos2, tdoa, sigma, _ = eq
            dist1 = np.linalg.norm(source_pos - pos1)
            dist2 = np.linalg.norm(source_pos - pos2)

            predicted_tdoa = (dist2 - dist1) / SPEED_OF_LIGHT
            res = (predicted_tdoa - tdoa) / max(sigma, 1e-12)
            residuals.append(res * weights[i])

        return np.array(residuals)

    def _residuals(self, pos: np.ndarray, equations: List, *args) -> np.ndarray:
        x, y, z = pos
        source_pos = np.array([x, y, z])

        residuals = []
        for eq in equations:
            if len(eq) == 3:
                pos1, pos2, tdoa = eq
            else:
                pos1, pos2, tdoa, _, _ = eq

            dist1 = np.linalg.norm(source_pos - pos1)
            dist2 = np.linalg.norm(source_pos - pos2)

            predicted_tdoa = (dist2 - dist1) / SPEED_OF_LIGHT
            residuals.append(predicted_tdoa - tdoa)

        return np.array(residuals)

    def _estimate_errors(self, result, x: float, y: float, z: float) -> Tuple[float, float]:
        return self._estimate_errors_from_cov(
            result.cov if hasattr(result, 'cov') else None, x, y, z
        )

    def _estimate_errors_from_cov(self, covariance: Optional[np.ndarray],
                                   x: float, y: float, z: float) -> Tuple[float, float]:
        try:
            if covariance is not None:
                ecef_std = np.sqrt(np.abs(np.diag(covariance)))
            else:
                ecef_std = np.array([100.0, 100.0, 100.0])
        except Exception:
            ecef_std = np.array([100.0, 100.0, 100.0])

        lat, lon, _ = StationPosition.from_ecef(x, y, z)
        lat_rad = math.radians(lat)
        lon_rad = math.radians(lon)

        dx, dy, dz = ecef_std

        dlat_dx = -math.sin(lat_rad) * math.cos(lon_rad) / (EARTH_RADIUS + z)
        dlat_dy = -math.sin(lat_rad) * math.sin(lon_rad) / (EARTH_RADIUS + z)
        dlat_dz = math.cos(lat_rad) / (EARTH_RADIUS + z)

        dlon_dx = -math.sin(lon_rad) / (EARTH_RADIUS * math.cos(lat_rad))
        dlon_dy = math.cos(lon_rad) / (EARTH_RADIUS * math.cos(lat_rad))
        dlon_dz = 0.0

        lat_var = (dlat_dx * dx) ** 2 + (dlat_dy * dy) ** 2 + (dlat_dz * dz) ** 2
        lon_var = (dlon_dx * dx) ** 2 + (dlon_dy * dy) ** 2 + (dlon_dz * dz) ** 2

        lat_err = math.degrees(math.sqrt(lat_var))
        lon_err = math.degrees(math.sqrt(lon_var))

        return float(lat_err), float(lon_err)

    def localize_from_batches(self, batches: Dict[str, IQDataBatch],
                              target_freq: Optional[float] = None,
                              event_id: Optional[int] = None) -> LocalizationResult:
        if len(batches) < 3:
            return LocalizationResult(
                success=False,
                message=f"Need at least 3 station batches, got {len(batches)}",
                num_stations_used=len(batches),
                event_id=event_id
            )

        measurements = []
        station_ids = list(batches.keys())

        for i in range(len(station_ids)):
            for j in range(i + 1, len(station_ids)):
                m = self.calculator.compute_tdoa(
                    batches[station_ids[i]],
                    batches[station_ids[j]],
                    target_freq
                )
                measurements.append(m)

        return self.localize(measurements, event_id)
