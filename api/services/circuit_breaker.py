"""A small time-window circuit breaker for one model version and format (G5).

After ``failure_threshold`` failures within ``window_seconds`` the breaker
opens and :meth:`CircuitBreaker.allow` returns ``False`` for
``cooldown_seconds``. After the cool-down it is half-open: requests go
through again, the first success closes it, and the first failure opens it
for another cool-down.

Hand-written rather than ``pybreaker``: that library counts consecutive
failures, not failures in a time window, and adding it would mean a new
runtime dependency in the image for about sixty lines of code.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

BreakerState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True)
class BreakerSettings:
    """Thresholds shared by every breaker in the registry.

    Attributes:
        failure_threshold: Failures within ``window_seconds`` that open it.
        window_seconds: Length of the failure-counting window.
        cooldown_seconds: How long an open breaker rejects requests.
    """

    failure_threshold: int = 5
    window_seconds: float = 60.0
    cooldown_seconds: float = 30.0


class CircuitBreaker:
    """Thread-safe breaker; sync routes run in a thread pool.

    Args:
        settings: Failure threshold, window and cool-down.
        clock: Monotonic clock in seconds; tests pass a fake one.
    """

    def __init__(
        self,
        settings: BreakerSettings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a closed breaker."""
        self.settings = settings
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None

    def _state_at(self, now: float) -> BreakerState:
        """Return the state at ``now``; the caller holds the lock."""
        if self._opened_at is None:
            return "closed"
        if now - self._opened_at < self.settings.cooldown_seconds:
            return "open"
        return "half_open"

    @property
    def state(self) -> BreakerState:
        """Return ``closed``, ``open`` or ``half_open``."""
        with self._lock:
            return self._state_at(self._clock())

    def allow(self) -> bool:
        """Return whether a request may use this format now."""
        return self.state != "open"

    def retry_after_seconds(self) -> int:
        """Return whole seconds until an open breaker turns half-open, else 0."""
        with self._lock:
            now = self._clock()
            if self._state_at(now) != "open" or self._opened_at is None:
                return 0
            remaining = self.settings.cooldown_seconds - (now - self._opened_at)
            return max(1, math.ceil(remaining))

    def record_success(self) -> None:
        """Close the breaker and forget earlier failures."""
        with self._lock:
            self._failures.clear()
            self._opened_at = None

    def record_failure(self) -> None:
        """Count one failure; open the breaker when the threshold is reached."""
        with self._lock:
            now = self._clock()
            if self._state_at(now) == "half_open":
                self._failures.clear()
                self._opened_at = now
                return
            self._failures.append(now)
            horizon = now - self.settings.window_seconds
            while self._failures and self._failures[0] <= horizon:
                self._failures.popleft()
            if len(self._failures) >= self.settings.failure_threshold:
                self._failures.clear()
                self._opened_at = now
