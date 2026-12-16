"""Slows password guessing: blocks an (account, address) pair after repeated failures."""
from __future__ import annotations

import threading
import time


class LoginLimiter:
    """In memory, so it is per server process and resets on restart."""

    def __init__(self, max_failures: int = 5, window_s: float = 900) -> None:
        self._max_failures = max_failures
        self._window_s = window_s
        self._failures: dict[tuple[str, str], list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: tuple[str, str]) -> list[float]:
        cutoff = time.monotonic() - self._window_s
        recent = [t for t in self._failures.get(key, []) if t > cutoff]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def is_blocked(self, account: str, address: str) -> bool:
        with self._lock:
            return len(self._recent((account.lower(), address))) >= self._max_failures

    def record_failure(self, account: str, address: str) -> None:
        with self._lock:
            key = (account.lower(), address)
            self._failures[key] = self._recent(key) + [time.monotonic()]

    def reset(self, account: str, address: str) -> None:
        with self._lock:
            self._failures.pop((account.lower(), address), None)
