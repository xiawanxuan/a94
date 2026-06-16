import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import time
import csv
import io


@dataclass
class IQData:
    station_id: str
    timestamp: int
    center_frequency: float
    sample_rate: float
    i_samples: np.ndarray
    q_samples: np.ndarray
    num_samples: int = 0

    def __post_init__(self):
        if self.num_samples == 0:
            self.num_samples = len(self.i_samples)

    @property
    def complex_samples(self) -> np.ndarray:
        return self.i_samples + 1j * self.q_samples

    @property
    def duration_seconds(self) -> float:
        return self.num_samples / self.sample_rate

    def get_duration_ms(self) -> float:
        return self.duration_seconds * 1000.0


@dataclass
class IQDataBatch:
    station_id: str
    start_timestamp: int
    end_timestamp: int
    center_frequency: float
    sample_rate: float
    num_samples: int
    i_samples: np.ndarray
    q_samples: np.ndarray
    format: str = 'float32'

    @property
    def complex_samples(self) -> np.ndarray:
        return self.i_samples + 1j * self.q_samples

    @property
    def duration_seconds(self) -> float:
        return self.num_samples / self.sample_rate


class IQDataImporter:
    def __init__(self):
        pass

    def import_csv(self, file_path: str, station_id: Optional[str] = None,
                   center_frequency: Optional[float] = None,
                   sample_rate: Optional[float] = None) -> IQDataBatch:
        start_time = time.time()

        df = pd.read_csv(file_path, dtype={
            'i': np.float32,
            'q': np.float32,
            'timestamp': np.int64,
        }, engine='c')

        i_data = df['i'].values.astype(np.float32)
        q_data = df['q'].values.astype(np.float32)

        if 'timestamp' in df.columns:
            start_ts = df['timestamp'].iloc[0]
            end_ts = df['timestamp'].iloc[-1]
        else:
            current_ts = int(time.time() * 1e9)
            start_ts = current_ts
            end_ts = current_ts

        if 'station_id' in df.columns and station_id is None:
            station_id = str(df['station_id'].iloc[0])

        if 'center_frequency' in df.columns and center_frequency is None:
            center_frequency = float(df['center_frequency'].iloc[0])

        if 'sample_rate' in df.columns and sample_rate is None:
            sample_rate = float(df['sample_rate'].iloc[0])

        station_id = station_id or 'unknown'
        center_frequency = center_frequency or 1e9
        sample_rate = sample_rate or 10e6

        elapsed = time.time() - start_time
        num_samples = len(i_data)
        print(f"Imported {num_samples} samples from {file_path} in {elapsed:.3f}s")

        return IQDataBatch(
            station_id=station_id,
            start_timestamp=start_ts,
            end_timestamp=end_ts,
            center_frequency=center_frequency,
            sample_rate=sample_rate,
            num_samples=num_samples,
            i_samples=i_data,
            q_samples=q_data,
            format='float32'
        )

    def import_csv_stream(self, file_path: str, chunk_size: int = 1000000):
        for chunk in pd.read_csv(file_path, chunksize=chunk_size,
                                 dtype={'i': np.float32, 'q': np.float32, 'timestamp': np.int64},
                                 engine='c'):
            i_data = chunk['i'].values.astype(np.float32)
            q_data = chunk['q'].values.astype(np.float32)

            station_id = str(chunk['station_id'].iloc[0]) if 'station_id' in chunk.columns else 'unknown'
            center_frequency = float(chunk['center_frequency'].iloc[0]) if 'center_frequency' in chunk.columns else 1e9
            sample_rate = float(chunk['sample_rate'].iloc[0]) if 'sample_rate' in chunk.columns else 10e6

            start_ts = chunk['timestamp'].iloc[0] if 'timestamp' in chunk.columns else int(time.time() * 1e9)
            end_ts = chunk['timestamp'].iloc[-1] if 'timestamp' in chunk.columns else start_ts

            yield IQDataBatch(
                station_id=station_id,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                center_frequency=center_frequency,
                sample_rate=sample_rate,
                num_samples=len(i_data),
                i_samples=i_data,
                q_samples=q_data,
                format='float32'
            )

    def import_arrays(self, i_data: np.ndarray, q_data: np.ndarray,
                      station_id: str, center_frequency: float,
                      sample_rate: float, start_timestamp: Optional[int] = None) -> IQDataBatch:
        i_data = np.asarray(i_data, dtype=np.float32)
        q_data = np.asarray(q_data, dtype=np.float32)

        if start_timestamp is None:
            start_timestamp = int(time.time() * 1e9)

        duration_ns = int((len(i_data) / sample_rate) * 1e9)
        end_timestamp = start_timestamp + duration_ns

        return IQDataBatch(
            station_id=station_id,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            center_frequency=center_frequency,
            sample_rate=sample_rate,
            num_samples=len(i_data),
            i_samples=i_data,
            q_samples=q_data,
            format='float32'
        )

    @staticmethod
    def validate_iq_data(i_data: np.ndarray, q_data: np.ndarray) -> Tuple[bool, List[str]]:
        errors = []
        if len(i_data) != len(q_data):
            errors.append(f"I and Q sample length mismatch: {len(i_data)} vs {len(q_data)}")

        if not np.all(np.isfinite(i_data)):
            non_finite_count = np.sum(~np.isfinite(i_data))
            errors.append(f"I data contains {non_finite_count} non-finite values")

        if not np.all(np.isfinite(q_data)):
            non_finite_count = np.sum(~np.isfinite(q_data))
            errors.append(f"Q data contains {non_finite_count} non-finite values")

        return (len(errors) == 0, errors)

    @staticmethod
    def estimate_power(iq_batch: IQDataBatch) -> float:
        complex_data = iq_batch.complex_samples
        power = np.mean(np.abs(complex_data) ** 2)
        return 10 * np.log10(power + 1e-12)
