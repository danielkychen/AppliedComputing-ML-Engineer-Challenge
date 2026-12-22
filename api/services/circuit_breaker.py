"""A small time-window circuit breaker for one model version and format (G5).

Closed: every request may run. Failures are timestamped, and those older
than ``window_seconds`` are dropped; when ``failure_threshold`` remain the
breaker opens. Successes do not clear the window, so a format that fails
most runs opens even if it sometimes succeeds.

Open: requests are refused for ``cooldown_seconds``.

Half-open: after the cool-down, exactly one request takes the probe and
the rest are refused until it reports. A successful probe closes the breaker
and clears the window; a failed probe opens it for another cool-down. A
probe that never reports is given up after one more cool-down.

Each permission is a :class:`BreakerTicket` carrying the breaker's
*generation*, which changes whenever the breaker opens or closes. A result
reported with a ticket from an older generation is ignored, so a slow run
that finishes after the breaker opened can neither close it nor count twice,
and a probe given up on cannot reopen a breaker that has since closed.

Hand-written rather than ``pybreaker``: that library counts consecutive
failures, not failures in a time window, and adding it would mean a new
runtime dependency in the image for under a hundred lines of code.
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


@dataclass(frozen=True)
class BreakerTicket:
    """Permission for one run, returned by :meth:`CircuitBreaker.acquire`.

    Attributes:
        generation: Breaker generation when the ticket was issued.
        probe: Whether this run is the half-open probe.
    """

    generation: int
    probe: bool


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
        self._probe_started_at: float | None = None
        self._generation = 0

    def _state_at(self, now: float) -> BreakerState:
        """Return the state at ``now``; the caller holds the lock."""
        if self._opened_at is None:
            return "closed"
        if now - self._opened_at < self.settings.cooldown_seconds:
            return "open"
        return "half_open"

    def _probe_busy(self, now: float) -> bool:
        """Return whether a half-open probe is in flight; the caller holds the lock."""
        if self._probe_started_at is None:
            return False
        return now - self._probe_started_at < self.settings.cooldown_seconds

    def _open(self, now: float) -> None:
        """Open for a cool-down and start a new generation; caller holds the lock."""
        self._failures.clear()
        self._opened_at = now
        self._probe_started_at = None
        self._generation += 1

    @property
    def state(self) -> BreakerState:
        """Return ``closed``, ``open`` or ``half_open``."""
        with self._lock:
            return self._state_at(self._clock())

    @property
    def available(self) -> bool:
        """Return whether :meth:`acquire` would grant a ticket now (takes none)."""
        with self._lock:
            now = self._clock()
            state = self._state_at(now)
            if state == "open":
                return False
            return state == "closed" or not self._probe_busy(now)

    def acquire(self) -> BreakerTicket | None:
        """Ask to run once; reserve the probe when half-open.

        Returns:
            A ticket to pass to :meth:`record_success` or
            :meth:`record_failure`, or ``None`` when the run is refused.
        """
        with self._lock:
            now = self._clock()
            state = self._state_at(now)
            if state == "closed":
                return BreakerTicket(generation=self._generation, probe=False)
            if state == "open" or self._probe_busy(now):
                return None
            self._probe_started_at = now
            return BreakerTicket(generation=self._generation, probe=True)

    def retry_after_seconds(self) -> int:
        """Return whole seconds until the breaker may let a request through.

        Returns:
            0 when it would grant a ticket now, the rest of the cool-down
            when open, and 1 while another request holds the probe.
        """
        with self._lock:
            now = self._clock()
            state = self._state_at(now)
            if state == "open" and self._opened_at is not None:
                remaining = self.settings.cooldown_seconds - (now - self._opened_at)
                return max(1, math.ceil(remaining))
            if state == "half_open" and self._probe_busy(now):
                return 1
            return 0

    def record_success(self, ticket: BreakerTicket) -> None:
        """Report a successful run; only the half-open probe closes the breaker.

        Args:
            ticket: The ticket :meth:`acquire` returned for this run.
        """
        with self._lock:
            if ticket.generation != self._generation or not ticket.probe:
                return
            self._failures.clear()
            self._opened_at = None
            self._probe_started_at = None
            self._generation += 1

    def record_failure(self, ticket: BreakerTicket) -> None:
        """Report a failed run; open the breaker at the threshold or on a probe.

        Args:
            ticket: The ticket :meth:`acquire` returned for this run.
        """
        with self._lock:
            if ticket.generation != self._generation:
                return
            now = self._clock()
            if ticket.probe:
                self._open(now)
                return
            self._failures.append(now)
            horizon = now - self.settings.window_seconds
            while self._failures and self._failures[0] <= horizon:
                self._failures.popleft()
            if len(self._failures) >= self.settings.failure_threshold:
                self._open(now)
