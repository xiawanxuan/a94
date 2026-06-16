import json
import time
from typing import Dict, List, Optional, Any
import pickle
import numpy as np

from ..config import config

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class RedisCache:
    def __init__(self, url: Optional[str] = None, host: Optional[str] = None,
                 port: Optional[int] = None, db: Optional[int] = None):
        if not REDIS_AVAILABLE:
            self._client = None
            return

        if url:
            self._client = redis.Redis.from_url(url, decode_responses=False)
        else:
            self._client = redis.Redis(
                host=host or config.redis_host,
                port=port or config.redis_port,
                db=db if db is not None else config.redis_db,
                decode_responses=False
            )

    @property
    def available(self) -> bool:
        if self._client is None:
            return False
        try:
            return self._client.ping()
        except Exception:
            return False

    def close(self):
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def set_json(self, key: str, value: Any, ttl_seconds: Optional[int] = None):
        if not self.available:
            return
        data = json.dumps(value, default=str)
        if ttl_seconds:
            self._client.setex(key, ttl_seconds, data)
        else:
            self._client.set(key, data)

    def get_json(self, key: str) -> Optional[Any]:
        if not self.available:
            return None
        data = self._client.get(key)
        if data is None:
            return None
        try:
            return json.loads(data)
        except (json.JSONDecodeError, TypeError):
            return None

    def delete(self, key: str):
        if not self.available:
            return
        self._client.delete(key)

    def set_spectrum_occupancy(self, station_id: str, timestamp: int, data: dict):
        key = f"spectrum:occupancy:{station_id}:{timestamp}"
        self.set_json(key, data, ttl_seconds=3600)
        self._client.lpush(f"spectrum:occupancy:recent:{station_id}", timestamp)
        self._client.ltrim(f"spectrum:occupancy:recent:{station_id}", 0, 99)

    def get_recent_occupancy(self, station_id: str, limit: int = 10) -> List[dict]:
        if not self.available:
            return []

        timestamps = self._client.lrange(f"spectrum:occupancy:recent:{station_id}", 0, limit - 1)
        results = []
        for ts in timestamps:
            key = f"spectrum:occupancy:{station_id}:{ts.decode()}"
            data = self.get_json(key)
            if data:
                results.append(data)
        return results

    def set_interference_event(self, event_id: int, data: dict):
        key = f"interference:event:{event_id}"
        self.set_json(key, data, ttl_seconds=86400)
        self._client.zadd("interference:events:recent", {event_id: event_id})
        self._client.zremrangebyrank("interference:events:recent", 0, -1001)

    def get_recent_interference_events(self, limit: int = 50) -> List[dict]:
        if not self.available:
            return []

        event_ids = self._client.zrevrange("interference:events:recent", 0, limit - 1)
        results = []
        for eid in event_ids:
            key = f"interference:event:{eid.decode()}"
            data = self.get_json(key)
            if data:
                results.append(data)
        return results

    def set_localization_result(self, event_id: int, data: dict):
        key = f"localization:result:{event_id}"
        self.set_json(key, data, ttl_seconds=86400)

    def get_localization_result(self, event_id: int) -> Optional[dict]:
        return self.get_json(f"localization:result:{event_id}")

    def set_station_status(self, station_id: str, status: dict):
        key = f"station:status:{station_id}"
        status['last_update'] = time.time_ns()
        self.set_json(key, status, ttl_seconds=300)

    def get_station_status(self, station_id: str) -> Optional[dict]:
        return self.get_json(f"station:status:{station_id}")

    def get_all_station_statuses(self) -> Dict[str, dict]:
        if not self.available:
            return {}

        statuses = {}
        for key in self._client.scan_iter(match="station:status:*"):
            station_id = key.decode().replace("station:status:", "")
            status = self.get_json(key.decode())
            if status:
                statuses[station_id] = status
        return statuses

    def set_heatmap(self, data: dict, ttl_seconds: int = 60):
        key = "spectrum:heatmap:latest"
        self.set_json(key, data, ttl_seconds=ttl_seconds)

    def get_heatmap(self) -> Optional[dict]:
        return self.get_json("spectrum:heatmap:latest")

    def set_realtime_psd(self, station_id: str, frequencies: list, power_db: list,
                         noise_floor: float, timestamp: int):
        key = f"spectrum:psd:realtime:{station_id}"
        data = {
            'station_id': station_id,
            'timestamp': timestamp,
            'frequencies': frequencies,
            'power_db': power_db,
            'noise_floor': noise_floor
        }
        self.set_json(key, data, ttl_seconds=60)

    def get_realtime_psd(self, station_id: str) -> Optional[dict]:
        return self.get_json(f"spectrum:psd:realtime:{station_id}")

    def update_station_heartbeat(self, station_id: str):
        if not self.available:
            return
        key = f"station:heartbeat:{station_id}"
        self._client.setex(key, 60, str(time.time_ns()))

    def get_active_stations(self) -> List[str]:
        if not self.available:
            return []

        active = []
        for key in self._client.scan_iter(match="station:heartbeat:*"):
            station_id = key.decode().replace("station:heartbeat:", "")
            if self._client.get(key):
                active.append(station_id)
        return active
