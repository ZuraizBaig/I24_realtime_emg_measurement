
"""
I24 Real-Time EMG Measurement
Acquisition Buffer

Provides a thread-safe, fixed-capacity FIFO buffer
for storing I24 EMG acquisition frames.

When the buffer reaches maximum capacity, the oldest
frame is discarded and the overflow counter is updated.
"""

from __future__ import annotations

from collections import deque
from itertools import islice
from threading import Lock

from .models import EMGFrame


class EMGBuffer:
    """
    Thread-safe FIFO buffer for I24 EMG frames.

    Features:
        - Fixed maximum capacity.
        - Automatic removal of oldest frames.
        - Thread-safe read/write operations.
        - Dropped-frame monitoring.
        - Chronological frame retrieval.
        - Buffer status information.
    """

    def __init__(self, max_size: int) -> None:

        if (
            isinstance(max_size, bool)
            or not isinstance(max_size, int)
            or max_size <= 0
        ):
            raise ValueError(
                "max_size must be a positive integer."
            )

        self._buffer: deque[EMGFrame] = deque(
            maxlen=max_size
        )

        self._lock = Lock()

        # Lifetime acquisition statistics.
        self._total_appended = 0
        self._dropped_frames = 0

    # =====================================================
    # Modification
    # =====================================================

    def append(self, frame: EMGFrame) -> None:
        """
        Append one EMG acquisition frame.

        If the buffer is full, the oldest frame
        is automatically discarded.

        Dropped frames are counted explicitly.
        """

        if not isinstance(frame, EMGFrame):
            raise TypeError(
                "Only EMGFrame objects can be appended."
            )

        with self._lock:

            # Detect automatic deque overflow.
            if len(self._buffer) == self.max_size:
                self._dropped_frames += 1

            self._buffer.append(frame)

            self._total_appended += 1

    def clear(
        self,
        reset_counters: bool = False,
    ) -> None:
        """
        Remove all buffered frames.

        By default, lifetime statistics are preserved.

        Args:
            reset_counters:
                If True, reset both appended-frame
                and dropped-frame counters.
        """

        with self._lock:

            self._buffer.clear()

            if reset_counters:

                self._total_appended = 0
                self._dropped_frames = 0

    # =====================================================
    # Information
    # =====================================================

    @property
    def size(self) -> int:
        """Return the current number of buffered frames."""

        with self._lock:
            return len(self._buffer)

    @property
    def max_size(self) -> int:
        """Return the maximum buffer capacity."""

        return int(self._buffer.maxlen or 0)

    @property
    def is_empty(self) -> bool:
        """Check whether the buffer is empty."""

        with self._lock:
            return not self._buffer

    @property
    def is_full(self) -> bool:
        """Check whether the buffer has reached capacity."""

        with self._lock:
            return len(self._buffer) == self.max_size

    @property
    def total_appended(self) -> int:
        """Return the total number of frames appended."""

        with self._lock:
            return self._total_appended

    @property
    def dropped_frames(self) -> int:
        """
        Return the number of frames discarded because
        the buffer reached maximum capacity.
        """

        with self._lock:
            return self._dropped_frames

    # =====================================================
    # Access
    # =====================================================

    def get_all(self) -> tuple[EMGFrame, ...]:
        """
        Return all buffered frames in chronological order.

        The oldest frame is returned first.
        The newest frame is returned last.
        """

        with self._lock:
            return tuple(self._buffer)

    def get_latest(
        self,
        count: int,
    ) -> tuple[EMGFrame, ...]:
        """
        Retrieve the latest requested number of frames.

        Args:
            count:
                Number of latest frames requested.

        Returns:
            Tuple of frames in chronological order.
        """

        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(
                "count must be an integer."
            )

        if count <= 0:
            return ()

        with self._lock:

            start = max(
                len(self._buffer) - count,
                0,
            )

            return tuple(
                islice(
                    self._buffer,
                    start,
                    None,
                )
            )

    @property
    def latest(self) -> EMGFrame | None:
        """Return the newest frame, or None if empty."""

        with self._lock:

            if not self._buffer:
                return None

            return self._buffer[-1]

    # =====================================================
    # Python Protocol
    # =====================================================

    def __len__(self) -> int:
        """Return the current number of buffered frames."""

        return self.size

    def __bool__(self) -> bool:
        """Return True if the buffer contains frames."""

        return not self.is_empty
