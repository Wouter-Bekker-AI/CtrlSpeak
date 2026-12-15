"""Test the actual release-canary entry point and helper without any network."""
from pathlib import Path
import importlib.util
import json

import pytest
import requests


@pytest.mark.parametrize("paid, worker_offline", [(False, False), (False, True), (True, False)])
def test_release_canary_never_uses_a_paid_route_without_explicit_opt_in(monkeypatch, tmp_path, paid, worker_offline):
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("release_canary", root / "scripts/stt_canary.py")
    canary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canary)
    monkeypatch.setenv("CTRLSPEAK_CLIENT_TOKEN", "test-only")
    monkeypatch.setenv("CTRLSPEAK_GATEWAY_URL", "http://gateway.test")
    keypath = tmp_path / "test-only-key"
    if paid:
        keypath.write_text("fake-key", encoding="utf-8")
    # In free mode even reading the configured path would fail the test.
    monkeypatch.setenv("CTRLSPEAK_OPENAI_KEY_FILE", str(keypath))
    monkeypatch.setattr(canary.subprocess, "run", lambda cmd, **_: Path(cmd[-1]).write_bytes(b"OggSfixture"))
    observed = []

    def intercept(_session, method, url, **kwargs):
        assert method.lower() == "post" and url == "http://gateway.test/v1/transcribe"
        data, headers = kwargs["data"], kwargs["headers"]
        assert kwargs["allow_redirects"] is False
        assert "strategy" not in data  # A named provider has a chain of exactly one.
        provider = data["provider"]
        assert headers == ({"Authorization": "Bearer test-only", "X-CtrlSpeak-OpenAI-Key": "fake-key"}
                           if provider == "openai-gpt-transcribe" and paid else {"Authorization": "Bearer test-only"})
        observed.append(provider)
        resp = requests.Response()
        resp.status_code = 503 if worker_offline else 200
        resp._content = json.dumps({"id": "test-only", "text": "test", "language": "en",
                                    "s1_cleaned_text": None, "provider_used": provider}).encode()
        resp._content_consumed = True
        return resp

    monkeypatch.setattr(requests.Session, "request", intercept)
    gpu = "ubuntu-gpu-large-v3-turbo"
    if worker_offline:
        with pytest.raises(AssertionError, match="503"):
            canary.main([])
        assert observed == [gpu]
    else:
        canary.main(["--include-paid-openai"] if paid else [])
        expected = [gpu, gpu, "nova-tiny-whisper"]
        if paid:
            expected.extend(["openai-gpt-transcribe"] * 2)
        assert observed == expected + [gpu]  # Last request comes from the actual STT helper.
