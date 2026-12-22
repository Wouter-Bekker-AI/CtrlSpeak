from dataclasses import replace
import json
import pytest
from utils.ui_state import format_microphone_level,TranscriptionUiSession
from utils.ui_preferences import microphone_level_label,microphone_meter_self_test
from utils import config_paths

pytestmark=pytest.mark.core_headless


@pytest.mark.parametrize("value,expected",[(-90,0),(-60,0),(-45,25),(-30,50),(-20,67),(-18,70),(-6,90),(0,100),(10,100)])
def test_default_is_bounded_zero_to_one_hundred(value,expected):
    assert format_microphone_level(value)==f"{expected} / 100"


@pytest.mark.parametrize("value",[None,False,True,"invalid",float("nan"),float("inf"),float("-inf")])
def test_invalid_values_are_safe_quiet_readouts(value):
    assert format_microphone_level(value)=="0 / 100"
    assert format_microphone_level(value,show_dbfs=True)=="-60.0 dBFS"


def test_technical_readout_and_dynamic_switch_preserve_measured_snapshot():
    state=replace(TranscriptionUiSession().snapshot(),level_dbfs=-18,level_fraction=.7,level_label="-18.0 dBFS")
    assert microphone_level_label(state.level_dbfs)=="70 / 100"
    config_paths.settings["microphone_level_dbfs"]=True
    assert microphone_level_label(state.level_dbfs)=="-18.0 dBFS"
    config_paths.settings["microphone_level_dbfs"]=False
    assert microphone_level_label(state.level_dbfs)=="70 / 100"
    assert state.level_fraction==.7 and state.level_dbfs==-18 and state.level_label=="-18.0 dBFS"


@pytest.mark.parametrize("saved",[True,False])
def test_preference_survives_save_and_reload(saved):
    config_paths.settings["microphone_level_dbfs"]=saved
    assert config_paths.save_settings()
    config_paths.settings.clear()
    assert config_paths.load_settings()["microphone_level_dbfs"] is saved
    assert microphone_level_label(-30)==("-30.0 dBFS" if saved else "50 / 100")


@pytest.mark.parametrize("saved",[None,"true",1,[],{}])
def test_invalid_persisted_preference_falls_back_without_losing_other_fields(saved):
    path=config_paths.get_config_file_path()
    path.write_text(json.dumps({"settings_schema_version":4,"microphone_level_dbfs":saved,
                               "audio_cue_volume":37,"future_field":{"keep":True}}))
    loaded=config_paths.load_settings()
    assert loaded["microphone_level_dbfs"] is False
    assert loaded["audio_cue_volume"]==37 and loaded["future_field"]=={"keep":True}


def test_packaged_microphone_meter_formatters():
    assert microphone_meter_self_test() == {"ok": True, "default_scale": "0-100", "dbfs_optional": True}
