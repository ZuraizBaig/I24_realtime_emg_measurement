"""
Stateful real-time EMG filtering.

Implements:
    - Butterworth bandpass filtering
    - Optional mains-frequency notch filtering
    - Persistent filter states across chunks
"""

from typing import Optional

import numpy as np
from scipy.signal import (
    butter,
    iirnotch,
    sosfilt,
    sosfilt_zi,
    tf2sos,
)

from .config import EMGProcessingConfig


class StatefulEMGFilter:
    """
    Stateful real-time EMG filter.

    Signals are expected in the shape:

        (number_of_channels, number_of_samples)

    Filter state is maintained separately for each channel.
    """

    def __init__(
        self,
        sampling_rate_hz: float,
        channels: tuple[str, ...],
        config: Optional[EMGProcessingConfig] = None,
    ) -> None:

        if not channels:
            raise ValueError("At least one channel must be defined.")

        if len(set(channels)) != len(channels):
            raise ValueError("Channel names must be unique.")

        self.sampling_rate_hz = float(sampling_rate_hz)
        self.channels = tuple(channels)

        self.config = config or EMGProcessingConfig()

        self.config.validate(self.sampling_rate_hz)

        self._bandpass_sos = butter(
            self.config.bandpass_order,
            [
                self.config.bandpass_low_hz,
                self.config.bandpass_high_hz,
            ],
            btype="bandpass",
            fs=self.sampling_rate_hz,
            output="sos",
        )

        self._notch_sos = None

        if self.config.notch_enabled:

            b, a = iirnotch(
                self.config.notch_frequency_hz,
                self.config.notch_quality_factor,
                fs=self.sampling_rate_hz,
            )

            self._notch_sos = tf2sos(b, a)

        self._bandpass_state = None
        self._notch_state = None

        self._initialized = False

    def reset(self) -> None:
        """
        Reset all filter states.

        The filters will initialize again when the next
        data chunk is received.
        """

        self._bandpass_state = None
        self._notch_state = None

        self._initialized = False

    def _initialize_states(
        self,
        data: np.ndarray,
    ) -> None:
        """
        Initialize filter states using the first sample
        of each channel.
        """

        n_channels = data.shape[0]

        bandpass_zi = sosfilt_zi(
            self._bandpass_sos
        )

        self._bandpass_state = np.empty(
            (
                n_channels,
                bandpass_zi.shape[0],
                bandpass_zi.shape[1],
            ),
            dtype=np.float64,
        )

        for channel_index in range(n_channels):

            initial_value = data[channel_index, 0]

            self._bandpass_state[channel_index] = (
                bandpass_zi * initial_value
            )

        if self._notch_sos is not None:

            notch_zi = sosfilt_zi(
                self._notch_sos
            )

            self._notch_state = np.empty(
                (
                    n_channels,
                    notch_zi.shape[0],
                    notch_zi.shape[1],
                ),
                dtype=np.float64,
            )

            for channel_index in range(n_channels):

                initial_value = data[channel_index, 0]

                self._notch_state[channel_index] = (
                    notch_zi * initial_value
                )

        self._initialized = True

    def process(
        self,
        data: np.ndarray,
    ) -> np.ndarray:
        """
        Filter an EMG chunk.

        Parameters
        ----------
        data:
            Input array with shape:

                (channels, samples)

        Returns
        -------
        np.ndarray:
            Filtered signals with the same shape.
        """

        data = np.asarray(
            data,
            dtype=np.float64,
        )

        if data.ndim != 2:
            raise ValueError(
                "Input data must be a 2D array "
                "(channels, samples)."
            )

        if data.shape[0] != len(self.channels):
            raise ValueError(
                "Input channel count does not match "
                "configured channels."
            )

        if data.shape[1] == 0:
            raise ValueError(
                "Input chunk must contain samples."
            )

        if not np.all(np.isfinite(data)):
            raise ValueError(
                "Input data contains NaN or infinite values."
            )

        if not self._initialized:
            self._initialize_states(data)

        filtered = np.empty_like(data)

        for channel_index in range(
            len(self.channels)
        ):

            bandpass_output, bandpass_state = sosfilt(
                self._bandpass_sos,
                data[channel_index],
                zi=self._bandpass_state[channel_index],
            )

            self._bandpass_state[channel_index] = (
                bandpass_state
            )

            if self._notch_sos is not None:

                notch_output, notch_state = sosfilt(
                    self._notch_sos,
                    bandpass_output,
                    zi=self._notch_state[channel_index],
                )

                self._notch_state[channel_index] = (
                    notch_state
                )

                filtered[channel_index] = notch_output

            else:

                filtered[channel_index] = bandpass_output

        return filtered