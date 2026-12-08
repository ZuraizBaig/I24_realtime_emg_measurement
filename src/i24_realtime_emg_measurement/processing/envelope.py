"""
Real-time EMG rectification and RMS envelope processing.
"""

import numpy as np

from .config import EMGProcessingConfig


class StatefulEMGEnvelope:
    """
    Stateful EMG rectification and RMS envelope processor.

    Input shape:
        (channels, samples)

    Output:
        Rectified signal and RMS envelope.

    The RMS calculation uses a trailing window and maintains
    state across chunks.
    """

    def __init__(
        self,
        sampling_rate_hz: float,
        channels: tuple[str, ...],
        config: EMGProcessingConfig | None = None,
    ) -> None:

        if sampling_rate_hz <= 0:
            raise ValueError("Sampling rate must be positive.")

        if not channels:
            raise ValueError("At least one channel is required.")

        if len(set(channels)) != len(channels):
            raise ValueError("Channel names must be unique.")

        self.sampling_rate_hz = float(sampling_rate_hz)
        self.channels = tuple(channels)
        self.config = config or EMGProcessingConfig()

        self.config.validate(self.sampling_rate_hz)

        self.window_samples = self.config.rms_window_samples(
            self.sampling_rate_hz
        )

        self._squared_buffer = np.zeros(
            (len(self.channels), self.window_samples),
            dtype=np.float64,
        )

        self._running_sum_squares = np.zeros(
            len(self.channels),
            dtype=np.float64,
        )

        self._buffer_position = 0
        self._samples_processed = 0

    @property
    def samples_processed(self) -> int:
        """Total number of samples processed since reset."""

        return self._samples_processed

    def reset(self) -> None:
        """Reset the RMS calculation state."""

        self._squared_buffer.fill(0.0)

        self._running_sum_squares.fill(0.0)

        self._buffer_position = 0

        self._samples_processed = 0

    def process(
        self,
        data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Process an EMG data chunk.

        Parameters
        ----------
        data:
            Input signal of shape (channels, samples).

        Returns
        -------
        tuple:
            rectified_signal, rms_envelope

        RMS envelope is None if RMS processing is disabled.
        """

        data = np.asarray(data, dtype=np.float64)

        if data.ndim != 2:
            raise ValueError(
                "Input must be a 2D array "
                "(channels, samples)."
            )

        if data.shape[0] != len(self.channels):
            raise ValueError(
                "Input channel count does not match configured channels."
            )

        if data.shape[1] == 0:
            raise ValueError("Input chunk cannot be empty.")

        if not np.all(np.isfinite(data)):
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        # Full-wave rectification
        if self.config.rectification_enabled:
            rectified = np.abs(data)
        else:
            rectified = data.copy()

        if not self.config.rms_enabled:
            return rectified, None

        rms_output = np.empty_like(rectified)

        for sample_index in range(rectified.shape[1]):

            current_sample = rectified[:, sample_index]

            current_squared = current_sample ** 2

            # Remove the squared sample leaving the window.
            old_squared = self._squared_buffer[
                :, self._buffer_position
            ]

            # Update rolling sum of squares.
            self._running_sum_squares += (
                current_squared - old_squared
            )

            # Store the new squared sample.
            self._squared_buffer[
                :, self._buffer_position
            ] = current_squared

            # Compute RMS.
            rms_output[:, sample_index] = np.sqrt(
                np.maximum(
                    self._running_sum_squares,
                    0.0,
                ) / self.window_samples
            )

            # Advance circular buffer.
            self._buffer_position = (
                self._buffer_position + 1
            ) % self.window_samples

            self._samples_processed += 1

        return rectified, rms_output
