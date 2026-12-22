import pytest

from utils.config_paths import app_icon_path

pytestmark = pytest.mark.core_headless


def test_packaged_brand_microphone_has_transparency() -> None:
    path = app_icon_path()
    data = path.read_bytes()

    assert path.is_file()
    if path.suffix.lower() == ".png":
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert int.from_bytes(data[16:20], "big") == 128
        assert int.from_bytes(data[20:24], "big") == 128
        assert data[25] == 6  # PNG truecolour with alpha
    else:
        assert data.startswith(b"\x00\x00\x01\x00")
        assert int.from_bytes(data[12:14], "little") == 32
