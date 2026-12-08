import pytest

from science_mode_4.dyscom.dyscom_types import DyscomSignalType
from i24_realtime_emg_measurement.acquisition.models import I24Channel
from i24_realtime_emg_measurement.acquisition.channel import (
    PACKET_TO_CHANNEL, CHANNEL_TO_PACKET, build_packet_channel_mapping,
    get_channel, get_packet_index, is_emg_packet_index,
)


def test_fixed_experimental_packet_mapping():
    assert get_channel(0) is None
    assert get_channel(1) == I24Channel.EMG1
    assert get_channel(2) == I24Channel.EMG2
    assert get_channel(3) is None
    assert get_channel(4) is None


def test_emg1_only_does_not_compact_emg2_slot():
    signals = (DyscomSignalType.BI, DyscomSignalType.EMG_1, DyscomSignalType.BREATHING)
    assert build_packet_channel_mapping(signals) == {1: I24Channel.EMG1}
    assert get_packet_index(I24Channel.EMG1, signals) == 1
    with pytest.raises(ValueError):
        get_packet_index(I24Channel.EMG2, signals)


def test_emg2_only_remains_at_fixed_slot_two():
    signals = (DyscomSignalType.BI, DyscomSignalType.EMG_2, DyscomSignalType.BREATHING)
    assert build_packet_channel_mapping(signals) == {2: I24Channel.EMG2}
    assert get_packet_index(I24Channel.EMG2, signals) == 2


def test_disabling_auxiliary_signals_does_not_shift_emg_slots():
    signals = (DyscomSignalType.EMG_1, DyscomSignalType.EMG_2)
    assert build_packet_channel_mapping(signals) == {
        1: I24Channel.EMG1, 2: I24Channel.EMG2
    }


def test_compatibility_mapping_dictionaries():
    assert PACKET_TO_CHANNEL == {1: I24Channel.EMG1, 2: I24Channel.EMG2}
    assert CHANNEL_TO_PACKET == {I24Channel.EMG1: 1, I24Channel.EMG2: 2}


def test_invalid_packet_indices():
    assert get_channel(-1) is None
    assert get_channel(4) is None
    assert get_channel(True) is None
    assert get_channel(1.0) is None


def test_is_emg_packet_index_respects_config_but_not_compaction():
    emg2_only = (DyscomSignalType.BI, DyscomSignalType.EMG_2, DyscomSignalType.BREATHING)
    assert is_emg_packet_index(2, emg2_only)
    assert not is_emg_packet_index(1, emg2_only)
