import os
from dotenv import load_dotenv
from dataclasses import dataclass
from typing import List

load_dotenv()


@dataclass
class Config:
    pg_host: str = os.getenv('PG_HOST', 'localhost')
    pg_port: int = int(os.getenv('PG_PORT', '5432'))
    pg_database: str = os.getenv('PG_DATABASE', 'spectrum_monitor')
    pg_user: str = os.getenv('PG_USER', 'spectrum')
    pg_password: str = os.getenv('PG_PASSWORD', 'spectrum123')

    redis_host: str = os.getenv('REDIS_HOST', 'localhost')
    redis_port: int = int(os.getenv('REDIS_PORT', '6379'))
    redis_db: int = int(os.getenv('REDIS_DB', '0'))
    redis_password: str = os.getenv('REDIS_PASSWORD', '')

    grpc_host: str = os.getenv('GRPC_HOST', '0.0.0.0')
    grpc_port: int = int(os.getenv('GRPC_PORT', '50051'))

    sample_rate: float = float(os.getenv('SAMPLE_RATE', '10000000'))
    freq_min: float = float(os.getenv('FREQ_MIN', '10000'))
    freq_max: float = float(os.getenv('FREQ_MAX', '6000000000'))
    psd_window_size: int = int(os.getenv('PSD_WINDOW_SIZE', '1024'))
    psd_overlap: int = int(os.getenv('PSD_OVERLAP', '512'))
    noise_threshold_db: float = float(os.getenv('NOISE_THRESHOLD_DB', '10'))
    interference_threshold_db: float = float(os.getenv('INTERFERENCE_THRESHOLD_DB', '20'))

    station_ids: List[str] = os.getenv('STATION_IDS', 'station_001,station_002,station_003').split(',')

    @property
    def pg_connection_string(self) -> str:
        return f"host={self.pg_host} port={self.pg_port} dbname={self.pg_database} user={self.pg_user} password={self.pg_password}"

    @property
    def redis_url(self) -> str:
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def grpc_address(self) -> str:
        return f"{self.grpc_host}:{self.grpc_port}"


config = Config()
