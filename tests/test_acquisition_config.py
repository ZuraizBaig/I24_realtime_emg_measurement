import pytest

from science_mode_4.dyscom.dyscom_init import DyscomInitParams
from science_mode_4.dyscom.dyscom_types import DyscomSignalType

from i24_realtime_emg_measurement.acquisition.models import I24Channel
from i24_realtime_emg_measurement.acquisition.config import (
    I24AcquisitionConfig,
    I24_SIGNAL_TYPES,
)


def names(signal_types):
    return tuple(signal.name for signal in signal_types)


def test_default_hardware_signal_configuration():
    config = I24AcquisitionConfig()
    expected = ("BI", "EMG_1", "EMG_2", "BREATHING")
    assert names(config.configured_signal_types) == expected
    assert names(config.init_params.signal_type) == expected


def test_default_buffer_size():
    assert I24AcquisitionConfig().buffer_size == 10_000


def test_default_enabled_channels():
    assert I24AcquisitionConfig().enabled_channels == (
        I24Channel.EMG1,
        I24Channel.EMG2,
    )


def test_emg1_only_omits_emg2_from_hardware_initialization():
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG1,))
    expected = ("BI", "EMG_1", "BREATHING")
    assert config.enabled_channels == (I24Channel.EMG1,)
    assert names(config.enabled_signal_types) == ("EMG_1",)
    assert names(config.configured_signal_types) == expected
    assert names(config.init_params.signal_type) == expected


def test_emg2_only_omits_emg1_from_hardware_initialization():
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG2,))
    expected = ("BI", "EMG_2", "BREATHING")
    assert config.enabled_channels == (I24Channel.EMG2,)
    assert names(config.enabled_signal_types) == ("EMG_2",)
    assert names(config.configured_signal_types) == expected
    assert names(config.init_params.signal_type) == expected


def test_string_channel_normalization():
    config = I24AcquisitionConfig(enabled_channels=("EMG2", "EMG1"))
    assert config.enabled_channels == (I24Channel.EMG1, I24Channel.EMG2)


def test_custom_initialization_parameters_retained():
    params = DyscomInitParams()
    config = I24AcquisitionConfig(init_params=params)
    assert config.init_params is params


def test_original_positional_init_params_argument_is_preserved():
    params = DyscomInitParams()
    config = I24AcquisitionConfig(4096, (I24Channel.EMG1,), params)
    assert config.buffer_size == 4096
    assert config.enabled_channels == (I24Channel.EMG1,)
    assert config.init_params is params


def test_custom_params_are_reconfigured_using_selected_channels():
    params = DyscomInitParams()
    params.signal_type = [DyscomSignalType.BI]
    config = I24AcquisitionConfig(
        enabled_channels=(I24Channel.EMG2,),
        init_params=params,
    )
    assert config.init_params is params
    assert names(params.signal_type) == ("BI", "EMG_2", "BREATHING")


def test_hardware_selection_can_disable_bi_and_breathing():
    config = I24AcquisitionConfig(
        enabled_channels=(I24Channel.EMG1,),
        include_bi=False,
        include_breathing=False,
    )
    assert names(config.configured_signal_types) == ("EMG_1",)
    assert names(config.init_params.signal_type) == ("EMG_1",)


def test_hardware_selection_can_keep_bi_but_disable_breathing():
    config = I24AcquisitionConfig(
        enabled_channels=(I24Channel.EMG2,),
        include_breathing=False,
    )
    assert names(config.configured_signal_types) == ("BI", "EMG_2")


def test_hardware_selection_can_keep_breathing_but_disable_bi():
    config = I24AcquisitionConfig(
        enabled_channels=(I24Channel.EMG1,),
        include_bi=False,
    )
    assert names(config.configured_signal_types) == ("EMG_1", "BREATHING")


def test_configuration_is_reapplied_before_initialization():
    config = I24AcquisitionConfig(enabled_channels=(I24Channel.EMG1,))
    config.enabled_channels = (I24Channel.EMG2,)
    config.apply_hardware_signal_configuration()
    assert names(config.init_params.signal_type) == (
        "BI", "EMG_2", "BREATHING"
    )


def test_invalid_buffer_size():
    with pytest.raises(ValueError):
        I24AcquisitionConfig(buffer_size=0)


@pytest.mark.parametrize("value", [(), None])
def test_empty_or_missing_enabled_channels(value):
    with pytest.raises(ValueError):
        I24AcquisitionConfig(enabled_channels=value)


def test_duplicate_enabled_channels():
    with pytest.raises(ValueError):
        I24AcquisitionConfig(
            enabled_channels=(I24Channel.EMG1, I24Channel.EMG1)
        )


def test_unsupported_channel():
    with pytest.raises(ValueError):
        I24AcquisitionConfig(enabled_channels=("EMG3",))


def test_initialization_parameters_type():
    with pytest.raises(TypeError):
        I24AcquisitionConfig(init_params=None)


@pytest.mark.parametrize("field,value", [("include_bi", 1), ("include_breathing", None)])
def test_optional_signal_flags_must_be_boolean(field, value):
    with pytest.raises(TypeError):
        I24AcquisitionConfig(**{field: value})
