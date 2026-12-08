
"""
Real-Time EMG Processing Configuration
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EMGProcessingConfig:
    """
    Configuration for real-time EMG signal processing.
    """

    # -------------------------------------------------
    # Bandpass filter
    # -------------------------------------------------

    bandpass_low_hz: float = 20.0

    bandpass_high_hz: float = 450.0

    bandpass_order: int = 4

    # -------------------------------------------------
    # Notch filter
    # -------------------------------------------------

    notch_frequency_hz: float = 50.0

    notch_quality_factor: float = 30.0

    notch_enabled: bool = True

    # -------------------------------------------------
    # RMS processing
    # -------------------------------------------------

    rms_window_ms: float = 50.0

    rms_enabled: bool = True

    # -------------------------------------------------
    # Rectification
    # -------------------------------------------------

    rectification_enabled: bool = True

    # -------------------------------------------------
    # Validation
    # -------------------------------------------------

    def validate(
        self,
        sampling_rate_hz: float,
    ) -> None:

        if sampling_rate_hz <= 0:

            raise ValueError(
                "Sampling rate must be positive."
            )

        nyquist = sampling_rate_hz / 2.0

        if not (
            0 < self.bandpass_low_hz
            < self.bandpass_high_hz
            < nyquist
        ):

            raise ValueError(
                "Bandpass frequencies must satisfy "
                "0 < low < high < Nyquist."
            )

        if self.bandpass_order <= 0:

            raise ValueError(
                "Bandpass order must be positive."
            )

        if self.notch_enabled:

            if not (
                0 < self.notch_frequency_hz
                < nyquist
            ):

                raise ValueError(
                    "Notch frequency must be below Nyquist."
                )

            if self.notch_quality_factor <= 0:

                raise ValueError(
                    "Notch quality factor must be positive."
                )

        if self.rms_window_ms <= 0:

            raise ValueError(
                "RMS window duration must be positive."
            )

    def rms_window_samples(
        self,
        sampling_rate_hz: float,
    ) -> int:

        return max(
            1,
            round(
                self.rms_window_ms
                * sampling_rate_hz
                / 1000.0
            ),
        )
