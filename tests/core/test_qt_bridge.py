"""Contracts at the real Qt/QML boundary, without audio or network access."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QThread
from PySide6.QtWidgets import QApplication

from utils import config_paths
from utils import qt_bridge as module
from utils.transcription_backend import BackendConfig
from utils.ui_state import TranscriptionUiSession
from utils.update_manager import UpdateEvent

pytestmark = pytest.mark.core_headless


class Coordinator:
    def __init__(self):
        self.listeners = []
        self.checks = 0
        self.downloads = []
        self.cancelled = False

    def add_listener(self, listener):
        self.listeners.append(listener)

    def remove_listener(self, listener):
        self.listeners.remove(listener)

    def snapshot(self):
        return UpdateEvent(0, "idle", "Not checked")

    def check_async(self):
        self.checks += 1

    def download_async(self, **kwargs):
        self.downloads.append(kwargs)

    def cancel(self):
        self.cancelled = True


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def bridge(monkeypatch, qt_app):
    config = BackendConfig("api", "https://gateway.example", "gateway-secret", "disabled")
    monkeypatch.setattr(module, "get_backend_config", lambda: config)
    monkeypatch.setattr(module, "get_runtime_backend_config", lambda: config)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: "openai-secret")
    monkeypatch.setattr(module, "secure_storage_available", lambda: False)
    monkeypatch.setattr(module, "classify_runtime", lambda: "source_checkout")
    monkeypatch.setattr(module, "latest_completed_transfer", lambda: None)
    sysmod = SimpleNamespace(
        transcription_ui_session=TranscriptionUiSession(), get_dictation_status=lambda: {},
        has_failed_recording=lambda: False, failed_recording_status=lambda: "",
        can_retry_failed_recording=lambda: False, has_last_transcript=lambda: True,
        is_transcription_busy=lambda: False, client_enabled=False,
        get_input_device_preference=lambda: None,
        list_input_audio_devices=lambda: [("USB Microphone", "USB Microphone · host")],
        set_input_device_preference=lambda name: None,
        begin_update_handoff=lambda: True, end_update_handoff=lambda: None,
    )
    instance = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    yield instance
    instance.close()
    qt_app.processEvents()


def drain_until(predicate, app, timeout=2):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.005)
    assert predicate(), "Qt worker result did not arrive"


def test_state_is_public_copy_and_contains_no_credentials_or_transcript(bridge):
    state = bridge.state
    assert state["apiTokenPresent"] is True
    assert state["openaiKeyPresent"] is True
    assert "gateway-secret" not in repr(state)
    assert "openai-secret" not in repr(state)
    assert "apiToken" not in state and "openaiApiKey" not in state
    assert "lastText" not in state
    state["microphones"].append("changed externally")
    assert "changed externally" not in bridge.state["microphones"]


def test_stopped_client_idle_is_not_presented_as_ready(bridge):
    assert bridge.state["clientEnabled"] is False
    assert bridge.state["title"] == "Microphone shortcuts are off"
    assert "Start the client in System" in bridge.state["detail"]
    assert bridge.state["readinessLabel"] == "SHORTCUTS OFF"
    bridge.system.client_enabled = True
    bridge.poll()
    assert bridge.state["title"] == "Ready to dictate"
    assert bridge.state["readinessLabel"] == "READY"


def test_stopped_client_does_not_replace_error_or_held_text_status(bridge):
    bridge.system.transcription_ui_session.begin_recording()
    bridge.system.transcription_ui_session.fail("providers_exhausted")
    bridge.poll()
    assert bridge.state["phase"] == "error"
    assert bridge.state["title"] != "Microphone shortcuts are off"
    bridge.system.transcription_ui_session.reset()
    bridge.system.get_dictation_status = lambda: {"mode": "live", "active": False, "pending_count": 2}
    bridge.poll()
    assert bridge.state["pendingCount"] == 2
    assert bridge.state["title"] != "Microphone shortcuts are off"


def test_worker_result_is_queued_until_qt_event_delivery(bridge, qt_app):
    observed = []
    bridge.stateChanged.connect(lambda: observed.append(QThread.currentThread()))
    bridge.refreshMicrophones()
    assert bridge.state["microphones"] == [module.DEFAULT_MICROPHONE]
    drain_until(lambda: len(bridge.state["microphones"]) == 2, qt_app)
    assert all(thread == bridge.thread() for thread in observed)
    errors = []
    def illegal_write():
        try:
            bridge._publish(title="Unsafe")
        except RuntimeError as error:
            errors.append(str(error))
    thread = threading.Thread(target=illegal_write)
    thread.start()
    thread.join()
    assert errors and bridge.state["title"] != "Unsafe"


def test_stale_capability_result_cannot_repopulate_new_config(bridge):
    config = module.get_backend_config()
    bridge._generation["capabilities"] = 4
    bridge._invalidate_config()
    bridge._finish_job(("capabilities", 4, 0, (config, {"providers": []}, 2), False))
    assert bridge.state["providerProfiles"] == []
    assert "Settings changed" in bridge.state["capabilitiesStatus"]


def test_preferences_roll_back_on_save_failure(bridge, monkeypatch):
    config_paths.settings["reduced_motion"] = False
    monkeypatch.setattr(config_paths, "save_settings", lambda: False)
    bridge.savePreferences({"reducedMotion": True})
    assert config_paths.settings["reduced_motion"] is False
    assert bridge.state["reducedMotion"] is False
    assert "restored" in bridge.state["preferencesStatus"]


def test_shortcuts_delegate_runtime_validation_and_guide_changes(bridge):
    calls = []
    def configure(primary, secondary):
        calls.append((primary, secondary))
        config_paths.settings.update(dictation_primary_key=primary, dictation_secondary_key=secondary)
    bridge.system.configure_dictation_keys = configure
    bridge.savePreferences({"primaryKey": "F8", "secondaryKey": "F9"})
    assert calls == [("f8", "f9")]
    bridge.selectGuide("live")
    assert "F8" in bridge.state["guideLesson"]["shortcut"]
    assert bridge.state["guideLesson"]["mode"] == "live"


def test_enabling_live_requires_explicit_confirmation_and_windows(bridge, monkeypatch):
    monkeypatch.setattr(module.sys, "platform", "win32")
    monkeypatch.setattr(config_paths, "save_settings", lambda: True)
    bridge._read_preferences()
    requested = []
    bridge.requestAction.connect(requested.append)
    bridge.savePreferences({"liveEnabled": True})
    assert requested == ["confirm:enableLive"]
    assert config_paths.settings["dictation_live_enabled"] is False
    bridge.confirmAction("enableLive")
    assert config_paths.settings["dictation_live_enabled"] is True
    assert bridge.state["liveEnabled"] is True


def test_start_is_delegated_for_focus_delay_instead_of_capturing(bridge):
    requested = []
    bridge.requestAction.connect(requested.append)
    bridge.action("startHandsFree")
    bridge.action("startLive")
    assert requested == ["startHandsFree", "startLive"]


def test_backend_omitted_secrets_preserve_existing_and_errors_do_not_echo(bridge, monkeypatch):
    saved = []
    monkeypatch.setattr(module, "save_backend_config", lambda **fields: saved.append(fields) or module.get_backend_config())
    persisted = []
    monkeypatch.setattr(module, "persist_openai_api_key", lambda *args, **kwargs: persisted.append((args, kwargs)))
    bridge.saveBackend({"providerStrategy": "openai-only"})
    assert saved[0]["api_token"] == "gateway-secret"
    assert not persisted
    def fail(**kwargs):
        raise ValueError("raw exception contains gateway-secret and openai-secret")
    monkeypatch.setattr(module, "save_backend_config", fail)
    bridge.saveBackend({"apiToken": "replacement-secret"})
    assert "secret" not in bridge.state["preferencesStatus"]


def test_backend_unrelated_save_preserves_gpu_cleanup_and_formatting(bridge, monkeypatch):
    current = replace(module.get_backend_config(), gpu_cleanup_enabled=True, gpu_cleanup_preserve_formatting=True)
    monkeypatch.setattr(module, "get_backend_config", lambda: current)
    monkeypatch.setattr(module, "get_runtime_backend_config", lambda: current)
    saved = []
    monkeypatch.setattr(module, "save_backend_config", lambda **fields: saved.append(fields) or current)
    bridge.saveBackend({"providerStrategy": "ubuntu-gpu-only", "outputLanguages": ["en", "nl"]})
    assert saved[0]["gpu_cleanup_enabled"] is True
    assert saved[0]["gpu_cleanup_preserve_formatting"] is True
    assert saved[0]["allowed_output_languages"] == ["en", "nl"]
    assert saved[0]["provider_strategy"] == "ubuntu-gpu-only"
    bridge.saveBackend({"gpuCleanupEnabled": False, "gpuCleanupPreserveFormatting": False})
    assert saved[1]["gpu_cleanup_enabled"] is False
    assert saved[1]["gpu_cleanup_preserve_formatting"] is False


def test_microphone_preference_rolls_back_when_storage_fails(bridge, monkeypatch):
    bridge._microphones["USB"] = "USB input device"
    config_paths.settings["input_device"] = None
    monkeypatch.setattr(config_paths, "save_settings", lambda: False)
    bridge.savePreferences({"microphone": "USB"})
    assert config_paths.settings["input_device"] is None
    assert bridge.state["microphone"] == module.DEFAULT_MICROPHONE


def test_corrections_target_active_gateway_after_saving_new_backend(bridge, monkeypatch, qt_app):
    active = module.get_runtime_backend_config()
    saved = replace(active, api_url="https://saved-but-inactive.example", api_token="different-secret")
    monkeypatch.setattr(module, "get_backend_config", lambda: saved)
    requested = []
    class Client:
        def __init__(self, config, **kwargs):
            requested.append(config)
        def list_corrections(self):
            return []
    bridge._client_factory = Client
    bridge._read_backend()
    bridge.refreshCorrections()
    drain_until(lambda: not bridge.state["correctionsBusy"], qt_app)
    assert requested == [active]
    assert "gateway.example" in bridge.state["correctionsGatewayLabel"]
    assert "Saved backend changes" in bridge.state["correctionsGatewayLabel"]
    assert "different-secret" not in repr(bridge.state)


def test_confirmation_cannot_execute_after_backend_invalidation(bridge):
    accepted = []
    bridge._ask("test", "Confirm", "Message", lambda: accepted.append(True))
    bridge._invalidate_config()
    bridge.confirmAction("test")
    assert not accepted


def test_signed_update_is_observed_but_source_checkout_cannot_install(bridge):
    release = SimpleNamespace(version="0.9.1", notes="Release notes", release_url="https://github.com/example/release")
    bridge._apply_update(UpdateEvent(3, "available", "Verified", release=release))
    assert bridge.state["updateVersion"] == "0.9.1"
    assert bridge.state["updateCanDownload"] is False
    assert bridge.state["updateCanInstall"] is False
    bridge.action("downloadUpdate")
    assert not bridge._coordinator.downloads
    bridge._apply_update(UpdateEvent(2, "failed", "Old failure"))
    assert bridge.state["updateState"] == "available"


def test_verified_download_waits_for_confirmation_and_exact_generation(bridge):
    bridge._update_runtime = "packaged_user_writable"
    release = SimpleNamespace(version="0.9.1", notes="Release notes", release_url="https://github.com/example/release", transfer_description="Full application download", download_size=1024)
    bridge._apply_update(UpdateEvent(3, "available", "Verified", release=release))
    bridge.action("downloadUpdate")
    assert not bridge._coordinator.downloads
    bridge.confirmAction("downloadUpdate")
    assert bridge._coordinator.downloads == [{"installation_path": Path(module.sys.executable)}]
    bridge.action("downloadUpdate")
    bridge._apply_update(UpdateEvent(4, "checking", "Checking"))
    bridge.confirmAction("downloadUpdate")
    assert len(bridge._coordinator.downloads) == 1


def prepare_install_state(bridge):
    bridge._update_runtime = "packaged_user_writable"
    release = SimpleNamespace(version="0.9.1", notes="Release notes", release_url="https://github.com/example/release")
    transaction = SimpleNamespace(transaction_id="verified-test-transaction")
    bridge._apply_update(UpdateEvent(5, "ready_to_install", "Verified update ready", release=release, transaction=transaction))
    return transaction


def test_install_hashing_runs_in_worker_and_success_survives_epoch_changes(bridge, monkeypatch, qt_app):
    from utils import update_helper
    transaction = prepare_install_state(bridge)
    entered, finish = threading.Event(), threading.Event()
    threads, requests = [], []
    def handoff(received):
        assert received is transaction
        threads.append(threading.get_ident())
        entered.set()
        assert finish.wait(2)
        return 12345
    monkeypatch.setattr(update_helper, "prepare_update_handoff", handoff)
    bridge.requestAction.connect(requests.append)
    bridge.action("installUpdate")
    assert requests == ["confirm:installUpdate"]
    assert not entered.is_set()
    bridge.confirmAction("installUpdate")
    assert entered.wait(1)
    assert threads == [threads[0]] and threads[0] != threading.get_ident()
    assert bridge.state["updateBusy"] is True
    assert bridge.state["captureBusy"] is True
    assert bridge.state["updateCanInstall"] is False
    for action in ("installUpdate", "checkUpdates", "cancelUpdate", "startHandsFree"):
        bridge.action(action)
    assert requests == ["confirm:installUpdate"]
    assert bridge._coordinator.checks == 0 and bridge._coordinator.cancelled is False
    # Backend saves and later coordinator notifications cannot orphan a helper.
    bridge._invalidate_config()
    bridge._apply_update(UpdateEvent(6, "checking", "Another notification"))
    assert bridge.state["updateBusy"] is True
    finish.set()
    drain_until(lambda: requests[-1] == "updateShutdown", qt_app)
    assert requests.count("updateShutdown") == 1


def test_handoff_failure_restores_retry_without_exposing_raw_exception(bridge, monkeypatch, qt_app):
    from utils import update_helper
    prepare_install_state(bridge)
    def fail(_transaction):
        raise OSError("secret-token private exception details")
    monkeypatch.setattr(update_helper, "prepare_update_handoff", fail)
    gate_releases = []
    bridge.system.end_update_handoff = lambda: gate_releases.append(True)
    requests = []
    bridge.requestAction.connect(requests.append)
    bridge.action("installUpdate")
    bridge.confirmAction("installUpdate")
    drain_until(lambda: not bridge._update_handoff_pending, qt_app)
    assert bridge.state["updateCanInstall"] is True
    assert bridge.state["updateBusy"] is False
    assert "could not be prepared" in bridge.state["updateStatus"]
    assert "secret" not in bridge.state["updateStatus"]
    assert "updateShutdown" not in requests
    assert gate_releases == [True]


def test_install_respects_atomic_runtime_gate(bridge, monkeypatch):
    from utils import update_helper
    prepare_install_state(bridge)
    bridge.system.begin_update_handoff = lambda: False
    called = []
    monkeypatch.setattr(update_helper, "prepare_update_handoff", lambda _transaction: called.append(True))
    bridge.action("installUpdate")
    bridge.confirmAction("installUpdate")
    assert called == []
    assert bridge._update_handoff_pending is False
    assert "Finish or cancel" in bridge.state["preferencesStatus"]


def test_successful_handoff_is_not_dropped_after_bridge_close(bridge):
    requests = []
    bridge.requestAction.connect(requests.append)
    bridge._update_handoff_pending = True
    bridge.close()
    bridge._finish_job(("updateHandoff", 5, None, 12345, False))
    assert requests == ["updateShutdown"]


def test_close_detaches_update_listener_and_ignores_delayed_results(bridge):
    before = bridge.state
    bridge.close()
    assert bridge._coordinator.listeners == []
    bridge._apply_update(UpdateEvent(9, "failed", "late error"))
    bridge._finish_job(("microphones", 0, None, [("Late mic", "Late mic")], False))
    assert bridge.state == before


def test_offline_construction_and_refresh_never_start_io(bridge, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external I/O")
    bridge._offline = True
    bridge.system.list_input_audio_devices = forbidden
    bridge._client_factory = forbidden
    bridge.refreshMicrophones()
    bridge.refreshCapabilities()
    bridge.refreshCorrections()
    bridge.action("checkUpdates")
    bridge.refresh()
    assert bridge._coordinator.checks == 0


def test_offline_health_does_not_require_valid_user_backend(bridge, monkeypatch):
    def invalid_config():
        raise ValueError("user settings are not loaded")
    monkeypatch.setattr(module, "get_backend_config", invalid_config)
    config_paths.settings.clear()
    offline = module.AuroraBridge(system_module=bridge.system, coordinator=Coordinator(), start_timer=False, offline=True)
    try:
        assert offline.state["backend"] == "bundled"
        assert offline.state["apiTokenPresent"] is False
        assert offline.state["offlinePresentation"] is True
        assert offline.state["clientEnabled"] is True
        assert offline.state["title"] == "Ready to dictate"
        offline.savePreferences({"reducedMotion": True})
        assert config_paths.settings == {}
    finally:
        offline.close()


@pytest.fixture
def google(bridge, monkeypatch):
    from utils.voice_commands import Commands
    from utils import credential_store as store

    values = {store.OPENAI_CREDENTIAL_TARGET: "untouched"}
    vault = SimpleNamespace(read=values.get, write=values.__setitem__, delete=lambda k: values.pop(k, None))
    monkeypatch.setattr(store, "_get_backend", lambda: vault)
    bridge.system.commands = Commands(SimpleNamespace(settings={}), None)
    bridge._publish(commandsSupported=True)
    bridge._read_decision(activate=False)
    bridge.setCommands(True, False, False, "f8")
    return bridge, values, vault


def test_google_saved_key_and_cap_have_separate_lifetime_from_permissions(google):
    from utils import credential_store as store
    from utils.voice_commands import Commands
    b, values, _ = google
    key = "test-only-Google-key"
    assert b.configureDecision(key, 1, True, False)
    assert not b.state["decisionSaved"]
    assert store.load_decision() is None
    b.setCommands(False, False, False, "f8")
    b.setCommands(True, False, False, "f8")
    assert not b.state["commands"]["ai"]["connected"]
    assert not b.configureDecision("bad", 5, True, True)
    assert not b.configureDecision(key, 100, True, True)
    assert store.load_decision() is None
    assert b.configureDecision(key, 5, True, True)
    assert b.configureDecision("", 10, True, True)
    assert store.load_decision() == (key, 10)
    assert b.state["commands"]["ai"]["share"]
    b.setCommands(False, False, False, "f8")
    assert not b.system.commands.decision.enabled
    b.system.commands = Commands(SimpleNamespace(settings={}), None)
    b._read_decision(activate=False)
    assert b.state["decisionSaved"] and not b.system.commands.decision.enabled
    b.setCommands(True, False, False, "f8")
    ai = b.state["commands"]["ai"]
    assert ai["connected"] and ai["cap"] == 10 and not ai["share"]
    assert key not in repr(b.state)
    assert key not in repr(b.system.commands.snapshot())
    b.setCommands(False, False, False, "f8")
    b.forgetDecision()
    assert not b.state["decisionSaved"]
    assert values == {store.OPENAI_CREDENTIAL_TARGET: "untouched"}
    b.setCommands(True, False, False, "f8")
    assert not b.system.commands.decision.enabled


def test_google_storage_failures_do_not_silently_enable_or_leak(google, monkeypatch):
    from utils import credential_store as store
    b, values, vault = google
    key = "test-only-Google-key"

    def fail(*args):
        raise store.CredentialStorageError(key)

    with monkeypatch.context() as m:
        m.setattr(vault, "write", fail)
        assert not b.configureDecision(key, 5, True, True)
        assert not b.system.commands.decision.enabled and not b.state["decisionSaved"]
        assert key not in repr(b.state)
    assert b.configureDecision(key, 1, True, True)
    with monkeypatch.context() as m:
        m.setattr(vault, "delete", fail)
        b.forgetDecision()
        assert b.state["decisionVaultError"] and not b.system.commands.decision.enabled
        assert key not in repr(b.state)
    for invalid in (key, '{"key":123,"cap":1}', '{"key":"test-only-Google-key","cap":999}'):
        values[store.DECISION_CREDENTIAL_TARGET] = invalid
        b.retryDecision()
        assert b.state["decisionVaultError"] and key not in repr(b.state)
    b.forgetDecision()
    assert not b.state["decisionVaultError"]
    assert store.load_decision() is None


def test_google_rescan_requires_login_for_new_path(google, monkeypatch, qt_app):
    from utils import command_planner as planner
    b, _, _ = google
    path = "first/agy.exe"
    monkeypatch.setattr(planner, "executable", lambda: path)
    monkeypatch.setattr(planner, "login", lambda binary, interactive: binary)
    b.rescanGoogle()
    assert b.state["cliPath"] == path and not b.state["googleReady"]
    b.googleLogin(False)
    drain_until(lambda: b.state["googleReady"], qt_app)
    b.enablePlanner(True)
    assert b.state["commands"]["helium"]
    path = "second/agy.exe"
    b.googleLogin(False)
    assert not b.state["googleReady"] and not b.state["googleBusy"]
    assert not b.state["commands"]["helium"] and b.state["cliPath"] == path
    b.enablePlanner(True)
    assert not b.state["commands"]["helium"]


def test_previous_receipt_never_opens_the_live_download_journal(bridge, monkeypatch):
    monkeypatch.setattr(module, "latest_completed_transfer", lambda: {"transfer_mode": "delta", "download_bytes": 91})
    bridge._apply_update(UpdateEvent(1, "idle", "Idle"))
    old = bridge.state["updateTransfer"]
    assert "91 bytes" in old
    monkeypatch.setattr(module, "latest_completed_transfer", lambda: pytest.fail("opened the live journal"))
    for phase in ("downloading", "applying_patch", "falling_back", "verifying", "launching_updater"):
        bridge._apply_update(UpdateEvent(2, phase, phase))
        assert bridge.state["updateTransfer"] == old


def test_setup_google_installs_checks_login_and_reuses_session(google, monkeypatch, qt_app):
    from utils import command_planner as planner, antigravity_setup as setup
    b, _, _ = google
    path = ""
    calls = []
    def install(progress):
        nonlocal path
        calls.append("install")
        progress(1024)
        path = "installed/agy.exe"
        return path
    def login(binary, interactive):
        assert binary == path
        calls.append(interactive)
        if True not in calls:
            raise planner.LoginRequired("signed out")
        return binary
    monkeypatch.setattr(planner, "executable", lambda: path)
    monkeypatch.setattr(planner, "login", login)
    monkeypatch.setattr(setup, "install", install)
    b.setCommands(False, False, False, "f8")
    b.setupGoogle()
    b.setupGoogle()
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert calls == ["install", False, True]
    assert b.state["googleReady"] and b.state["cliPath"] == path
    assert not b.state["commands"]["helium"]
    b.setupGoogle()
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert calls == ["install", False, True, False]
    assert b.state["googleReady"]


def test_setup_google_recovers_after_failure_and_rejects_changed_path(google, monkeypatch, qt_app):
    from utils import command_planner as planner, antigravity_setup as setup
    b, _, _ = google
    path = ""
    def fail(progress):
        raise setup.SetupError("Download unavailable")
    monkeypatch.setattr(planner, "executable", lambda: path)
    monkeypatch.setattr(setup, "install", fail)
    b.setupGoogle()
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert not b.state["googleReady"] and b.state["googleStatus"] == "Download unavailable"
    path = "installed/agy.exe"
    def replace_path(binary, interactive):
        nonlocal path
        path = "other/agy.exe"
        return binary
    monkeypatch.setattr(planner, "login", replace_path)
    b.setupGoogle()
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert b.state["cliPath"] == path and not b.state["googleReady"]
    assert "location changed" in b.state["googleStatus"]


@pytest.fixture
def remembered(google, monkeypatch, qt_app):
    from utils import command_planner as planner
    b, _, _ = google
    calls = []
    monkeypatch.setattr(planner, "executable", lambda: "installed/agy.exe")
    def login(binary, interactive):
        calls.append((binary, interactive))
        return binary
    monkeypatch.setattr(planner, "login", login)
    b.rescanGoogle()
    b.googleLogin(False)
    drain_until(lambda: b.state["googleReady"], qt_app)
    b.enablePlanner(True)
    assert b.state["heliumSaved"] and b.state["commands"]["helium"]
    b.setCommands(False, False, False, "f8")
    assert b.state["heliumSaved"] and not b.state["commands"]["helium"]
    config_paths.load_settings()
    assert config_paths.settings["helium_cli_path"] == "installed/agy.exe"
    calls.clear()
    return b, calls


def test_remembered_helium_checks_status_and_disable_persists(remembered, qt_app):
    b, calls = remembered
    b.setCommands(True, False, False, "f8")
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert calls == [("installed/agy.exe", False)]
    assert b.state["commands"]["helium"]
    assert not any(b.state["commands"][key] for key in ("actions", "read", "vision", "tasks", "handsFree"))
    b.setCommands(False, False, False, "f8")
    b.enablePlanner(False)
    config_paths.load_settings()
    assert not config_paths.settings["helium_cli_path"] and not b.state["heliumSaved"]
    b.setCommands(True, False, False, "f8")
    assert not b.state["commands"]["helium"] and len(calls) == 1


@pytest.mark.parametrize("discovered", ["", "other/agy.exe"])
def test_helium_never_executes_a_missing_or_changed_installation(remembered, monkeypatch, discovered):
    from utils import command_planner as planner
    b, calls = remembered
    monkeypatch.setattr(planner, "executable", lambda: discovered)
    b.setCommands(True, False, False, "f8")
    assert not calls and not b.state["googleBusy"] and not b.state["commands"]["helium"]
    assert b.state["heliumSaved"] and b.state["cliPath"] == discovered


def test_expired_login_waits_for_user_setup_then_reconnects(remembered, monkeypatch, qt_app):
    from utils import command_planner as planner
    b, calls = remembered
    def signed_out(binary, interactive):
        calls.append(interactive)
        if not interactive:
            raise planner.LoginRequired("signed out")
        return binary
    monkeypatch.setattr(planner, "login", signed_out)
    b.setCommands(True, False, False, "f8")
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert calls == [False] and not b.state["commands"]["helium"]
    assert "signed out" in b.state["googleStatus"] and b.state["heliumSaved"]
    b.setupGoogle()
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert calls == [False, False, True] and b.state["commands"]["helium"]


def test_disable_while_checking_prevents_late_reenable(remembered, qt_app):
    b, calls = remembered
    b.setCommands(True, False, False, "f8")
    assert b.state["googleBusy"]
    b.enablePlanner(False)
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert not b.state["commands"]["helium"] and not b.state["heliumSaved"]


def test_helium_preference_write_failure_is_visible(remembered, monkeypatch):
    b, _ = remembered
    monkeypatch.setattr(config_paths, "save_settings", lambda: False)
    b.enablePlanner(False)
    assert b.state["heliumSaved"] and "Could not save" in b.state["googleStatus"]
    assert config_paths.settings["helium_cli_path"] == "installed/agy.exe"


def test_openai_task_provider_settings_slots_and_no_key_leak(google, monkeypatch):
    from utils import credential_store as store

    b, values, _ = google
    b.system.client_enabled = True
    b.system.commands.host = SimpleNamespace(
        settings=config_paths.settings,
        client_enabled=True,
        _transcription_state_lock=threading.RLock(),
        is_transcription_busy=lambda: False,
    )
    b.system.commands.desktop = SimpleNamespace(foreground=lambda: None)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)

    # STT OpenAI key alone MUST NOT silently enable paid Desktop Agent OpenAI!
    values[store.OPENAI_CREDENTIAL_TARGET] = "sk-stt-only-secret-0160"
    b.poll()
    assert b.state["openaiTasksReady"] is False

    # Saving dedicated openai_paid key + explicit Paid Opt-In enables openai_paid with zero key leak
    assert b.saveAgentRouteKey("openai_paid", "sk-synthetic-vault-secret-01514") is True
    assert b.setAgentPaidPolicy("openai_paid", True, False) is True
    b.setTaskProvider("openai")
    b.setTaskModel("gpt-6.2-sol")
    assert b.state["taskPace"] == "balanced"
    assert b.setTaskPace("precise")
    assert not b.setTaskPace("unsafe")
    b._read_preferences()
    assert b.state["taskPace"] == "precise"
    with monkeypatch.context() as temporarily_busy:
        temporarily_busy.setattr(b.system.commands, "busy", lambda: True)
        assert not b.setTaskPace("quick")
        assert b.state["taskPace"] == "precise"
    assert b.setTaskPace("quick") and b.state["taskPace"] == "quick"
    b.setAgentBarHotkey("alt+space")
    b.setAssistantAutoEnable(True)

    state = b.state
    assert state["taskProvider"] == "openai"
    assert state["taskModel"] == "gpt-6.2-sol"
    assert state["taskModels"] == ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
    assert state["openaiTasksReady"] is True
    assert state["agentBarHotkey"] == "alt+space"
    assert state["assistantAutoEnable"] is True
    assert "sk-synthetic-vault-secret-01514" not in repr(state)
    assert "sk-synthetic-vault-secret-01514" not in repr(b.system.commands.snapshot())

    # Persisted cleanly to settings.json
    reloaded = config_paths.load_settings()
    assert reloaded["task_provider"] == "openai"
    assert reloaded["task_model"] == "gpt-6.2-sol"
    assert reloaded["agent_bar_hotkey"] == "alt+space"
    assert reloaded["assistant_auto_enable"] is True

    # setDesktopTasks(True) succeeds for opted-in openai_paid when dedicated key is present
    b.setAssistant(True)
    b.setDesktopTasks(True)
    assert b.state["commands"]["tasks"] is True

    # Removing dedicated OpenAI Paid key blocks setDesktopTasks(True) even when STT key remains
    assert b.clearAgentRouteKey("openai_paid") is True
    b.setDesktopTasks(False)
    b.setDesktopTasks(True)
    assert b.state["commands"]["tasks"] is False
    assert b.state["openaiTasksReady"] is False

    # Hotkey collision with dictation key is rejected
    b._publish(primaryKeyId="f8", secondaryKeyId="ctrl_l")
    b.setAgentBarHotkey("f8")
    assert b.state["agentBarHotkey"] == "alt+space"
    assert "different" in b.state["commandError"].lower()


def test_run_agent_prompt_auto_arms_and_stop_agent_cancels(google, monkeypatch):
    from utils import credential_store as store

    b, values, _ = google
    values[store.AGENT_OPENAI_PAID_TARGET] = "sk-synthetic-vault-secret-01514"
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    b.system.client_enabled = True
    b.system.commands.host = SimpleNamespace(
        settings=config_paths.settings,
        client_enabled=True,
        _transcription_state_lock=threading.RLock(),
        is_transcription_busy=lambda: False,
    )
    b.system.commands.desktop = SimpleNamespace(foreground=lambda: None)
    assert b.setAgentPaidPolicy("openai_paid", True, False) is True
    b.setTaskProvider("openai")

    started_texts = []
    monkeypatch.setattr(b.system.commands, "run_text", lambda text: started_texts.append(text) or True)
    long_prompt = "Open Chrome and compare " + ("x" * 400)
    assert len(long_prompt) > 260
    assert b.runAgentPrompt(long_prompt) is True
    assert started_texts == [long_prompt]
    assert b.system.commands.assistant.enabled is True
    assert b.system.commands.assistant.tasks is True

    # Over 600 chars rejected
    assert b.runAgentPrompt("y" * 601) is False

    cancelled = []
    monkeypatch.setattr(b.system.commands, "cancel", lambda *a: cancelled.append(True) or True)
    b.stopAgent()
    assert cancelled == [True]


def test_bridge_continuity_state_and_clear_conversation_slot(google):
    b, _, _ = google
    c = b.system.commands
    c.record_conversation(
        goal="Which file?",
        kind="question",
        reply="Report_Q1.txt or Report_Q2.txt?",
    )
    b.poll()
    state = b.state
    assert state["awaitingReply"] is True
    assert state["pausedTask"] is False
    assert state["replyKind"] == "question"
    assert state["persistentCard"] is True
    assert state["hasConversation"] is True
    assert "Report_Q1.txt" not in repr(state)  # Raw conversation text stays out of public bridge state

    b.clearConversation()
    state = b.state
    assert state["awaitingReply"] is False
    assert state["replyKind"] == ""
    assert state["persistentCard"] is False
    assert state["hasConversation"] is False


def test_v01513_post_update_zero_click_boot_auto_arms_openai_and_tray_actions(bridge, monkeypatch):
    from utils import agent_routing, credential_store as store
    from utils.voice_commands import Commands

    values = {store.AGENT_OPENAI_PAID_TARGET: "sk-synthetic-post-update-key"}
    vault = SimpleNamespace(read=values.get, write=values.__setitem__, delete=lambda k: values.pop(k, None))
    monkeypatch.setattr(store, "_get_backend", lambda: vault)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    monkeypatch.setattr(module.sys, "platform", "win32")

    # Seed settings with explicit paid opt-in + assistant_auto_enable=True
    routing_cfg = agent_routing.default_agent_routing()
    routing_cfg["routes"]["openai_paid"]["paid_opt_in"] = True
    routing_cfg["routes"]["openai_paid"]["enabled"] = True
    with config_paths.settings_lock:
        config_paths.settings["task_provider"] = ""
        config_paths.settings["agent_routing"] = routing_cfg
        config_paths.settings["assistant_auto_enable"] = True
        config_paths.save_settings()

    sysmod = bridge.system
    sysmod.client_enabled = True
    sysmod.settings = config_paths.settings
    sysmod._transcription_state_lock = threading.RLock()
    sysmod.commands = Commands(sysmod, SimpleNamespace(foreground=lambda: None))

    booted = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    try:
        assert booted.state["assistantAutoEnable"] is True
        assert booted.state["commands"]["assistant"] is True
        assert booted.state["commands"]["tasks"] is True
        assert booted.state["effectiveTaskProvider"] == "openai"
        assert booted.state["commands"]["effectiveTaskProvider"] == "openai"
        assert "sk-synthetic-post-update-key" not in repr(booted.state)

        # Stopping assistant and calling openAgentBar / openCommands works seamlessly
        booted.setAssistant(False)
        assert booted.state["commands"]["assistant"] is False
        emitted = []
        booted.requestAction.connect(emitted.append)
        booted.action("openCommands")
        booted.action("openAgentBar")
        assert emitted == ["openCommands", "openAgentBar"]
        assert booted.state["commands"]["assistant"] is True
        assert booted.state["commands"]["tasks"] is True
    finally:
        booted.close()


def test_key_phrases_bridge_contract_crud_dry_run_and_validation(bridge, monkeypatch):
    with config_paths.settings_lock:
        config_paths.settings.update(config_paths.DEFAULT_SETTINGS)
        config_paths.settings["key_phrases"] = module.default_key_phrases()
    monkeypatch.setattr(config_paths, "save_settings", lambda: True)
    synced = []
    bridge.system.sync_passive_listener_from_settings = lambda **kw: synced.append(kw)
    bridge._read_preferences()
    bridge.poll()

    state = bridge.state
    assert state["keyPhrasesSupported"] is True
    assert state["keyPhrasesEnabled"] is True
    assert state["keyPhrasesInDictation"] is True
    assert state["keyPhrasesPausePlayback"] is False
    assert not bridge.saveKeyPhrasesConfig({"pausePlayback": 1})
    assert state["keyPhrasesRoute"] == "ubuntu-gpu-openai"
    assert state["keyPhrasesFeedback"] == "tick"
    assert state["keyPhrasesMatchMode"] == "balanced"
    assert state["keyPhrasesSensitivity"] == "balanced"
    assert state["keyPhrasesRuntimeState"] == "paused_client_off"
    assert len(state["keyPhrases"]) == 9
    assert len(state["keyPhraseActionChoices"]) == 6
    assert {c["id"] for c in state["keyPhraseActionChoices"]} >= {"action:scroll_up", "action:scroll_down", "action:agent_bar", "action:agent_listen"}

    # Navigation action emits openKeyPhrases
    emitted = []
    bridge.requestAction.connect(emitted.append)
    bridge.action("openKeyPhrases")
    assert emitted == ["openKeyPhrases"]

    # Inline validator blocks ctrl+alt+del, warns on win+l, accepts actions
    assert bridge.validateKeyPhraseTarget("ctrl+alt+del")["valid"] is False
    win_l = bridge.validateKeyPhraseTarget("win+l")
    assert win_l["valid"] is True and win_l["warning"]
    scroll_act = bridge.validateKeyPhraseTarget("action:scroll_down")
    assert scroll_act["valid"] is True and scroll_act["targetType"] == "action" and scroll_act["label"] == "Scroll down"

    # Live dry-run tester (zero injection)
    hit = bridge.dryRunKeyPhrase("Hey sky dive")
    assert hit["matched"] is True and hit["tier"] == "compound" and hit["target"] == "ctrl+shift+space"
    miss = bridge.dryRunKeyPhrase("Mistake")
    assert miss["matched"] is False
    long_miss = bridge.dryRunKeyPhrase("Hey skydive open chrome right now")
    assert long_miss["matched"] is False and long_miss["reason"] == "isolation_gate"

    # Config toggles + persistence + listener sync
    assert bridge.saveKeyPhrasesConfig({
        "enabled": True,
        "inDictation": False,
        "pausePlayback": True,
        "route": "private-lan-free",
        "feedback": "tick_toast",
        "matchMode": "strict",
        "sensitivity": "snappy",
    }) is True
    assert bridge.state["keyPhrasesEnabled"] is True
    assert bridge.state["keyPhrasesInDictation"] is False
    assert bridge.state["keyPhrasesPausePlayback"] is True
    assert bridge.state["keyPhrasesRoute"] == "private-lan-free"
    assert bridge.state["keyPhrasesFeedback"] == "tick_toast"
    assert bridge.state["keyPhrasesMatchMode"] == "strict"
    assert bridge.state["keyPhrasesSensitivity"] == "snappy"
    # Client is off in fixture, so runtime state reports paused_client_off
    assert bridge.state["keyPhrasesRuntimeState"] == "paused_client_off"
    assert synced

    # Strict mode rejects Tier-4 fuzzy in dry-run
    assert bridge.dryRunKeyPhrase("Hay skydive")["matched"] is False

    # CRUD: add, duplicate-reject, update, toggle, delete, reset
    assert bridge.saveKeyPhrase({"phrase": "Launch bar", "target": "action:agent_bar", "aliases": "Open bar, Show bar"}) is True
    added = next(r for r in bridge.state["keyPhrases"] if r["phrase"] == "Launch bar")
    assert added["aliases"] == ["Open bar", "Show bar"]
    assert added["targetLabel"] == "Open Agent Bar"

    # Duplicate phrase rejected
    assert bridge.saveKeyPhrase({"phrase": "launch bar", "target": "ctrl+b"}) is False
    assert bridge.state["keyPhrasesError"]

    # Update existing entry
    assert bridge.saveKeyPhrase({"id": added["id"], "phrase": "Launch bar", "target": "ctrl+alt+b", "aliases": "Bar"}) is True
    updated = next(r for r in bridge.state["keyPhrases"] if r["id"] == added["id"])
    assert updated["target"] == "ctrl+alt+b" and updated["targetLabel"] == "Ctrl + Alt + B"

    # Toggle & delete
    assert bridge.toggleKeyPhrase(added["id"], False) is True
    assert next(r for r in bridge.state["keyPhrases"] if r["id"] == added["id"])["enabled"] is False
    assert bridge.deleteKeyPhrase(added["id"]) is True
    assert all(r["id"] != added["id"] for r in bridge.state["keyPhrases"])

    # Reset restores all 9 starter presets
    assert bridge.deleteKeyPhrase("preset_escape") is True
    assert len(bridge.state["keyPhrases"]) == 8
    assert bridge.resetKeyPhrases() is True
    assert len(bridge.state["keyPhrases"]) == 9

    # Convenience setKeyPhrasesEnabled toggle for TrayPanel
    assert bridge.setKeyPhrasesEnabled(False) is True
    assert bridge.state["keyPhrasesEnabled"] is False
    assert bridge.state["keyPhrasesRuntimeState"] == "off"

    # Clear recent events resets counters
    bridge.clearKeyPhraseEvents()
    assert bridge.state["keyPhrasesDiscardedCount"] == 0
    assert bridge.state["keyPhrasesRecentEvents"] == []


def test_default_auto_enable_arms_only_when_engine_ready_and_ctrl_space_arms_tasks(bridge, monkeypatch):
    from utils import credential_store as store
    from utils.dictation_integration import DesktopDictationController
    from utils.voice_commands import Commands

    vault_values = {}
    vault = SimpleNamespace(read=vault_values.get, write=vault_values.__setitem__, delete=lambda k: vault_values.pop(k, None))
    monkeypatch.setattr(store, "_get_backend", lambda: vault)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    monkeypatch.setattr(module.sys, "platform", "win32")

    with config_paths.settings_lock:
        config_paths.settings["task_provider"] = ""
        config_paths.settings["assistant_auto_enable"] = True
        config_paths.settings["agent_bar_hotkey"] = "ctrl+space"

    sysmod = bridge.system
    sysmod.client_enabled = True
    sysmod.settings = config_paths.settings
    sysmod._transcription_state_lock = threading.RLock()
    sysmod.commands = Commands(sysmod, SimpleNamespace(foreground=lambda: None))

    # 1. With NO OpenAI key and no Gemini/Helium, boot stays cleanly idle (does not pop up dock)
    booted = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    try:
        assert booted.state["assistantAutoEnable"] is True
        assert booted.state["commands"]["assistant"] is False

        # 2. Saving an STT-only OpenAI key MUST NOT silently arm paid OpenAI tasks!
        vault_values[store.OPENAI_CREDENTIAL_TARGET] = "sk-stt-only-should-not-arm"
        assert sysmod.commands.effective_agent_route(force=True) == ""

        # 3. Once a free agent key (gemini_free) is saved, Ctrl+Space hotkey immediately arms Assistant + Tasks
        vault_values[store.AGENT_GEMINI_FREE_TARGET] = "AIza-synthetic-ctrl-space-key"
        sysmod.commands.invalidate_route_key_cache()
        assert not sysmod.commands.effective_agent_route(force=True)
        store.set_gemini_free_confirmation(vault_values[store.AGENT_GEMINI_FREE_TARGET], True)
        controller = DesktopDictationController(sysmod)
        controller.host.logger = config_paths.get_logger()
        controller._changed = lambda: None
        assert controller._trigger_agent_bar_toggle() is True
        assert sysmod.commands.enabled is True
        assert sysmod.commands.assistant.enabled is True
        assert sysmod.commands.assistant.tasks is True
        assert sysmod.commands.agent_bar_toggle_seq == 1
    finally:
        booted.close()


def test_helium_can_be_saved_while_commands_are_off_without_arming(google, monkeypatch, qt_app):
    from utils import command_planner as planner
    b, _, _ = google
    path = "installed/agy.exe"
    calls = []
    monkeypatch.setattr(planner, "executable", lambda: path)
    monkeypatch.setattr(planner, "login", lambda binary, interactive: calls.append((binary, interactive)) or binary)
    b.setCommands(False, False, False, "f8")
    b.rescanGoogle()
    b.googleLogin(False)
    drain_until(lambda: b.state["googleReady"], qt_app)
    b.enablePlanner(True)
    config_paths.load_settings()
    assert config_paths.settings["helium_cli_path"] == path
    assert b.state["heliumSaved"] and not b.state["commands"]["helium"]
    assert not any(b.state["commands"][k] for k in ("enabled", "actions", "read", "tasks", "handsFree"))
    b.setCommands(True, False, False, "f8")
    drain_until(lambda: not b.state["googleBusy"], qt_app)
    assert b.state["commands"]["helium"] and calls == [(path, False)] * 2
    b.setCommands(False, False, False, "f8")
    b.enablePlanner(False)
    path = "other/agy.exe"
    b.enablePlanner(True)
    assert not b.state["heliumSaved"] and not b.state["commands"]["enabled"]


def test_followup_preference_is_opt_in_and_persists_without_opening_mic(google, monkeypatch):
    b, _, _ = google
    c = b.system.commands
    assert not b.state["assistantVoiceFollowups"]
    b.setAssistantVoiceFollowups(True)
    assert b.state["assistantVoiceFollowups"] is True
    assert config_paths.load_settings()["assistant_voice_followups"] is True
    assert not c.assistant.live and c.request is None
    c.followup_until, c.assistant.live = 15, True
    b.setAssistantVoiceFollowups(False)
    assert not c.assistant.live and not c.followup_until
    assert config_paths.load_settings()["assistant_voice_followups"] is False
    monkeypatch.setattr(config_paths, "save_settings", lambda: False)
    b.setAssistantVoiceFollowups(True)
    assert not b.state["assistantVoiceFollowups"]
    assert "save" in b.state["commandError"]


def test_spoken_replies_preference_is_local_opt_in_and_reversible(google, monkeypatch):
    b, _, _ = google
    assert not b.state["assistantSpeakReplies"]
    b.setAssistantSpeakReplies(True)
    assert b.state["assistantSpeakReplies"]
    assert config_paths.load_settings()["assistant_speak_replies"] is True
    assert not b.system.commands.speaker.active
    b.setAssistantSpeakReplies(False)
    assert not b.state["assistantSpeakReplies"]
    assert not config_paths.load_settings()["assistant_speak_replies"]
    monkeypatch.setattr(config_paths, "save_settings", lambda: False)
    b.setAssistantSpeakReplies(True)
    assert not b.state["assistantSpeakReplies"] and "save" in b.state["commandError"]


def test_timing_clipboard_copy_is_explicit_and_never_uses_history(google, monkeypatch):
    from PySide6.QtGui import QGuiApplication
    from utils.task_trace import RunTrace

    b, _, _ = google
    c = b.system.commands
    c.configure(True, True, True, "f8")
    clipboard = []
    class Clipboard:
        def setText(self, value):
            clipboard.append(value)

        def text(self):
            return clipboard[-1]

    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(Clipboard))
    c.history.append({"result": "private history"})
    assert not b.copyTaskReport() and clipboard == []
    c._last_task_report = RunTrace("openai", "guide").report(result="guide", total_ms=800)
    with monkeypatch.context() as active:
        active.setattr(c, "busy", lambda: True)
        assert not b.copyTaskReport() and not b.clearCommandActivity() and not clipboard
    assert b.copyTaskReport()
    assert clipboard == [c.task_report()] and "private history" not in clipboard[0]
    assert b.clearCommandActivity() and not c.history
    assert not b.copyTaskReport() and len(clipboard) == 1


def test_v0160_agent_routing_bridge_slots_state_contract_and_isolation(google, monkeypatch, tmp_path):
    import json
    from utils import credential_store as store, route_health

    b, values, _ = google
    c = b.system.commands
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "bridge-spend.sqlite3"),
    )

    # 1. Initial agentRouting state exposes all 5 routes with paid disabled by default
    ar = b.state["agentRouting"]
    assert ar["mode"] == "auto"
    assert [r["id"] for r in ar["routes"]] == [
        "openai_sub", "antigravity_sub", "gemini_free", "gemini_paid", "openai_paid"
    ]
    by_id = {r["id"]: r for r in ar["routes"]}
    assert by_id["gemini_paid"]["paidOptIn"] is False and by_id["gemini_paid"]["enabled"] is False
    assert by_id["openai_paid"]["paidOptIn"] is False and by_id["openai_paid"]["enabled"] is False

    # 2. Cannot enable or pin paid route before explicit Paid Opt-In
    assert b.setAgentRouteEnabled("openai_paid", True) is False
    assert b.setAgentRoutingMode("pinned", "openai_paid") is False

    # 3. Reorder, model selection, Paid Opt-In, and Budget limits persist cleanly
    assert b.moveAgentRoute("gemini_free", "up") is True
    assert [r["id"] for r in b.state["agentRouting"]["routes"]][:3] == ["openai_sub", "gemini_free", "antigravity_sub"]
    assert b.setAgentRouteModel("gemini_free", "gemini-3.5-flash") is True
    assert b.setAgentPaidPolicy("openai_paid", True, True) is True
    assert b.setAgentRouteBudget("openai_paid", 20.0, "2027-06-30", 10.0) is True
    assert b.setAgentRouteBudget("openai_paid", 20.0, "invalid-date", 10.0) is False

    # 4. Separate credentials + prefix validation + copy from STT + import legacy Gemini (never leaked in state!)
    values[store.OPENAI_CREDENTIAL_TARGET] = "sk-stt-secret-key"
    values[store.DECISION_CREDENTIAL_TARGET] = json.dumps({"key": "AIza-legacy-secret", "cap": 5})
    assert b.saveAgentRouteKey("gemini_free", "sk-wrong-prefix") is False
    assert b.saveAgentRouteKey("openai_paid", "AIza-wrong-prefix") is False
    assert b.copySttOpenAIKeyToAgent() is True
    assert b.importLegacyGeminiKeyToAgent("gemini_free") is True
    assert b.saveAgentRouteKey("gemini_paid", "AIza-separate-paid-key") is True
    state_repr = repr(b.state)
    for secret in ("sk-stt-secret-key", "AIza-legacy-secret", "AIza-separate-paid-key"):
        assert secret not in state_repr
    assert values[store.AGENT_OPENAI_PAID_TARGET] == "sk-stt-secret-key"
    assert values[store.AGENT_GEMINI_FREE_TARGET] == "AIza-legacy-secret"
    assert values[store.AGENT_GEMINI_PAID_TARGET] == "AIza-separate-paid-key"

    # 5. Pinning, Agent Bar quick switcher, cooldown reset, spend reset, and fallback banner dismissal
    assert b.setAgentRoutingMode("pinned", "openai_paid") is True
    assert b.state["agentRouting"]["mode"] == "pinned"
    assert b.state["agentRouting"]["pinnedRoute"] == "openai_paid"
    assert c.select_agent_route("auto", persist=True) is True
    b.poll()
    assert b.state["agentRouting"]["mode"] == "auto"

    c.route_health.record_error("openai_paid", route_health.ProviderError("openai_paid", "rate_limited", "Busy", retry_after_s=45.0))
    c.route_health.ledger.record_usage("openai_paid", "gpt-6.1-terra", 100_000, 10_000, c.agent_routing["routes"]["openai_paid"])
    c.set_fallback_notice("Switched from OpenAI Paid (Rate limited · 45s) → Gemini Free", "rate_limited")
    b.poll()
    ar2 = b.state["agentRouting"]
    assert ar2["fallbackNotice"].startswith("Switched from OpenAI Paid")
    paid_row = next(r for r in ar2["routes"] if r["id"] == "openai_paid")
    assert paid_row["status"] == "cooldown" and paid_row["calls"] == 1

    assert b.resetAgentRouteCooldown("openai_paid") is True
    assert b.resetAgentRouteSpend("openai_paid") is True
    b.dismissAgentFallbackNotice()
    ar3 = b.state["agentRouting"]
    assert ar3["fallbackNotice"] == ""
    paid_row3 = next(r for r in ar3["routes"] if r["id"] == "openai_paid")
    assert paid_row3["status"] == "ready" and paid_row3["calls"] == 0

    # 6. Clearing a key removes only that slot and preserves STT key
    assert b.clearAgentRouteKey("openai_paid") is True
    assert store.AGENT_OPENAI_PAID_TARGET not in values
    assert values[store.OPENAI_CREDENTIAL_TARGET] == "sk-stt-secret-key"


def test_v0161_bridge_refresh_if_stale_and_test_agent_route_billing_lock(google, monkeypatch, tmp_path):
    from utils import command_planner, credential_store as store, route_health, task_codex, task_gemini, task_openai

    b, values, _ = google
    values[store.AGENT_GEMINI_FREE_TARGET] = "AIza-free-secret"
    monkeypatch.setattr(task_codex, "executable", lambda: "")
    monkeypatch.setattr(command_planner, "executable", lambda: "")

    c = b.system.commands
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "v0161-spend.sqlite3"),
    )
    c.invalidate_route_key_cache()

    # 1. Paid route without Paid Opt-In refuses testAgentRoute locally with ZERO network call
    monkeypatch.setattr(task_openai, "test_connection", lambda *a, **kw: pytest.fail("must not call OpenAI API"))
    assert b.testAgentRoute("openai_paid") is False
    assert "Paid Opt-In" in b.state["commandError"]
    paid_row = next(r for r in b.state["agentRouting"]["routes"] if r["id"] == "openai_paid")
    assert paid_row["lastTestOk"] is False and "Paid Opt-In" in paid_row["lastTestLabel"]

    # 2. Zero-token testAgentRoute on gemini_free succeeds asynchronously & never exposes key
    probed = []
    b._agentProbed.connect(lambda: probed.append(True))
    monkeypatch.setattr(
        task_gemini, "test_connection",
        lambda key, model, route_id="gemini_free": (True, "Model listed · 95 ms", 95),
    )
    assert b.testAgentRoute("gemini_free") is True
    deadline = time.monotonic() + 4.0
    while not probed and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)
    b._on_agent_probed()
    gem_row = next(r for r in b.state["agentRouting"]["routes"] if r["id"] == "gemini_free")
    assert gem_row["testing"] is False
    assert gem_row["lastTestOk"] is True
    assert gem_row["lastTestLabel"] == "Model listed · 95 ms"
    assert gem_row["lastTestMs"] == 95
    assert "AIza-free-secret" not in repr(b.state)

    # 3. refreshAgentRoutesIfStale probes once and throttles duplicate calls inside 60s
    probe_count = []
    orig_refresh = c.refresh_route_probes

    def counted_refresh():
        probe_count.append(1)
        orig_refresh()

    monkeypatch.setattr(c, "refresh_route_probes", counted_refresh)
    b.refreshAgentRoutesIfStale()
    deadline = time.monotonic() + 4.0
    while c._cli_probe_in_flight and time.monotonic() < deadline:
        time.sleep(0.02)
    QCoreApplication.processEvents()
    assert len(probe_count) == 1
    b.refreshAgentRoutesIfStale()
    time.sleep(0.05)
    assert len(probe_count) == 1  # Throttled by 60s TTL!


def test_v0162_bridge_copy_diagnostic_report_and_dismiss_vision_notice(google, monkeypatch, tmp_path):
    import json
    from PySide6.QtGui import QGuiApplication
    from utils import credential_store as store, route_health
    from utils.task_trace import RunTrace

    b, values, _ = google
    values[store.AGENT_GEMINI_FREE_TARGET] = "AIza-super-secret-never-copy"
    c = b.system.commands
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "diag-spend.sqlite3"),
    )
    c.set_vision_notice("Using Antigravity (controls + OCR only) — no vision route is active.")
    trace = RunTrace("antigravity_sub", "run", model="gemini-helium-medium", vision_preferred=True)
    with trace.track("plan"):
        pass
    c._recent_runs.appendleft(trace.recent_entry(result="done", total_ms=1400))
    b.poll()
    assert "Antigravity" in b.state["agentRouting"]["visionNotice"]
    assert len(b.state["commands"]["recentRuns"]) == 1

    clipboard = []

    class FakeClipboard:
        def setText(self, text):
            clipboard.append(text)

        def text(self):
            return clipboard[-1] if clipboard else ""

    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(FakeClipboard))
    assert b.copyDiagnosticReport() is True
    assert len(clipboard) == 1
    assert "AIza-super-secret-never-copy" not in clipboard[0]
    parsed = json.loads(clipboard[0])
    assert parsed["appVersion"] and parsed["platform"]
    assert len(parsed["routingSummary"]["routes"]) == 5
    assert parsed["recentRuns"][0]["routeId"] == "antigravity_sub"
    assert parsed["recentRuns"][0]["model"] == "gemini-helium-medium"
    assert parsed["recentRuns"][0]["visionPreferred"] is True

    b.dismissVisionNotice()
    assert b.state["agentRouting"]["visionNotice"] == ""
    assert b.state["commands"]["visionNotice"] == ""


def test_v0163_bridge_exposes_route_telemetry_and_budget_alert_contract(google, tmp_path):
    from utils import route_health

    b, _values, _ = google
    required_keys = {
        "avgLatencyMs", "lastLatencyMs", "successRatePct", "recentSuccesses", "recentFailures",
        "budgetUsagePct", "budgetWarning", "promoDaysLeft", "promoExpiringSoon",
    }

    # 1. Offline preview contract includes all 9 keys with clean default values
    offline_ar = b._offline_agent_routing_state()
    assert len(offline_ar["routes"]) == 5
    for row in offline_ar["routes"]:
        assert required_keys <= set(row.keys())
        assert row["avgLatencyMs"] == 0
        assert row["lastLatencyMs"] == 0
        assert row["successRatePct"] == -1
        assert row["recentSuccesses"] == 0
        assert row["recentFailures"] == 0
        assert row["budgetUsagePct"] == 0
        assert row["budgetWarning"] is False
        assert row["promoDaysLeft"] == -1
        assert row["promoExpiringSoon"] is False

    # 2. Live bridge state mirrors live RouteHealthTracker telemetry and budget alerts
    c = b.system.commands
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "v0163-bridge-spend.sqlite3"),
    )
    c.route_health.record_success("gemini_free", latency_ms=920)
    b.poll()
    live_gem = next(r for r in b.state["agentRouting"]["routes"] if r["id"] == "gemini_free")
    assert required_keys <= set(live_gem.keys())
    assert live_gem["avgLatencyMs"] == 920
    assert live_gem["lastLatencyMs"] == 920
    assert live_gem["successRatePct"] == 100
    assert live_gem["recentSuccesses"] == 1
    assert live_gem["recentFailures"] == 0


def test_gemini_live_test_and_sharing_through_aurora_bridge(google, monkeypatch, tmp_path):
    import json
    from utils import credential_store as store, route_health, task_gemini

    b, values, _ = google
    c = b.system.commands
    c.route_health.ledger = route_health.SpendLedger(tmp_path / "guarded-spend.sqlite3")
    c.assistant.enabled = True
    key = "AIza-synthetic-first"
    requests = []
    started, finished, release = threading.Event(), threading.Event(), threading.Event()

    def post(secret, path, body, **options):
        requests.append((secret == key, path, json.loads(body)))
        started.set()
        assert release.wait(timeout=5)
        reply = {"candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 7, "totalTokenCount": 8}}
        return 200, json.dumps(reply).encode(), {}

    def row():
        return next(item for item in b.state["agentRouting"]["routes"] if item["id"] == "gemini_free")

    monkeypatch.setattr(task_gemini._POOL, "post", post)
    assert b.saveAgentRouteKey("gemini_free", key)
    assert row()["status"] == "tier_unconfirmed" and not row()["freeTierConfirmed"]
    assert not b.testGeminiGeneration("gemini_free")
    assert not b.testGeminiGeneration("gemini_paid")
    assert not b.testGeminiGeneration("openai_sub")
    assert not requests and not c.effective_agent_route()
    assert b.confirmGeminiFreeTier(True) and row()["freeTierConfirmed"]
    assert c.effective_agent_route() == "gemini_free"
    assert store.GEMINI_PLAN_TARGET in values and key not in repr(b.state)
    for mode in ("window", "desktop", "text"):
        assert b.setGeminiScope(mode)
        assert c.snapshot()["geminiScope"] == mode
    b._agentProbed.connect(finished.set)
    try:
        assert b.testGeminiGeneration("gemini_free")
        assert started.wait(timeout=3)
        assert not b.testGeminiGeneration("gemini_free")
        assert not b.confirmGeminiFreeTier(False)
    finally:
        release.set()
    deadline = time.monotonic() + 4
    while not finished.is_set() and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    assert finished.is_set()
    b._on_agent_probed()
    assert len(requests) == 1 and requests[0][0] and requests[0][1].endswith(":generateContent")
    assert requests[0][2]["contents"] == [{"role": "user", "parts": [{"text": "Reply with exactly OK."}]}]
    assert row()["lastTestOk"] and "Generated OK" in row()["lastTestLabel"]
    assert b.saveAgentRouteKey("gemini_free", "AIza-synthetic-next")
    assert not row()["freeTierConfirmed"] and not row()["lastTestLabel"]
    assert not b.testGeminiGeneration("gemini_free") and len(requests) == 1
    assert b.clearAgentRouteKey("gemini_free") and store.GEMINI_PLAN_TARGET not in values


def test_v0166_startup_auto_arms_tasks_and_listening_without_helium_race_or_stale_provider(bridge, monkeypatch):
    from utils import agent_routing, credential_store as store
    from utils.voice_commands import Commands

    monkeypatch.setattr(store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr(store, "load_decision", lambda: None)
    monkeypatch.setattr(store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    monkeypatch.setattr(module.sys, "platform", "win32")

    # Seed settings with Auto routing + stale legacy task_provider="helium" + saved Helium path
    routing_cfg = agent_routing.default_agent_routing()
    assert routing_cfg["mode"] == "auto"
    with config_paths.settings_lock:
        config_paths.settings["task_provider"] = "helium"
        config_paths.settings["helium_cli_path"] = "C:/Fake/agy.exe"
        config_paths.settings["agent_routing"] = routing_cfg
        config_paths.settings["assistant_auto_enable"] = True
        config_paths.settings["assistant_autonomous_tasks"] = True
        config_paths.settings["assistant_start_listening"] = True
        config_paths.save_settings()

    sysmod = bridge.system
    sysmod.client_enabled = True
    sysmod.settings = config_paths.settings
    sysmod._transcription_state_lock = threading.RLock()
    cmd = Commands(sysmod, SimpleNamespace(foreground=lambda: None))
    cmd.codex_binary = "codex.exe"
    cmd._codex_signed_in = True
    sysmod.commands = cmd

    booted = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    try:
        # 1. Auto mode MUST NOT replay stale legacy task_provider="helium" into pinned mode!
        assert booted.state["agentRouting"]["mode"] == "auto"
        assert booted.state["agentRouting"]["activeRoute"] == "openai_sub"
        # 2. Boot auto-armed Assistant + Autonomous tasks + continuous listening (handsFree) with ZERO clicks!
        assert booted.state["assistantAutoEnable"] is True
        assert booted.state["assistantAutonomousTasks"] is True
        assert booted.state["assistantStartListening"] is True
        assert booted.state["commands"]["assistant"] is True
        assert booted.state["commands"]["tasks"] is True
        assert booted.state["commands"]["handsFree"] is True

        # 3. Even while Helium reconnect probe runs (_start_google -> set_planner("") -> _on_job -> set_planner(binary)),
        #    assistant.tasks AND assistant.live MUST BOTH stay True!
        monkeypatch.setattr("utils.command_planner.executable", lambda: "C:/Fake/agy.exe")
        booted._publish(heliumSaved=True, googleBusy=True)
        booted.setDesktopTasks(True)
        assert cmd.assistant.tasks is True
        cmd.set_planner("")
        assert cmd.assistant.tasks is True and cmd.assistant.live is True
        booted._generation["google"] += 1
        booted._finish_job(("google", booted._generation["google"], None, ("C:/Fake/agy.exe", ""), None))
        assert cmd.planner == "C:/Fake/agy.exe"
        assert cmd.assistant.tasks is True and cmd.assistant.live is True
        assert booted.state["commands"]["tasks"] is True
        assert booted.state["commands"]["handsFree"] is True

        # 4. Persisting toggles updates settings.json and bridge state cleanly
        booted.setDesktopTasks(False)
        assert booted.state["assistantAutonomousTasks"] is False
        assert config_paths.load_settings()["assistant_autonomous_tasks"] is False
        assert cmd.assistant.tasks is False

        booted.setAssistantStartListening(False)
        assert booted.state["assistantStartListening"] is False
        assert config_paths.load_settings()["assistant_start_listening"] is False
        assert cmd.assistant.live is False

        booted.setAssistantStartListening(True)
        assert booted.state["assistantStartListening"] is True
        assert config_paths.load_settings()["assistant_start_listening"] is True
        assert cmd.assistant.live is True
    finally:
        booted.close()


def test_v0166_manual_set_assistant_clears_pending_auto_enable_during_helium_restore(google, monkeypatch):
    from utils import command_planner as planner

    b, _values, _ = google
    b.system.client_enabled = True
    c = b.system.commands
    fake_cli = "C:/Fake/agy.exe"
    monkeypatch.setattr(planner, "executable", lambda: fake_cli)
    b._saved_planner = fake_cli
    b._pending_auto_enable = True
    b._publish(heliumSaved=True, googleBusy=True, cliPath=fake_cli)
    c.codex_binary = ""
    c._codex_signed_in = False
    c._agy_signed_in = False
    c.planner = ""

    # User manually clicks Start Assistant while saved Helium is restoring:
    # _pending_auto_enable must be cleared so finishing Helium login never
    # retroactively flips autonomous tasks or hands-free listening ON.
    b.setAssistant(True)
    assert b._pending_auto_enable is False
    assert b.state["commands"]["assistant"] is True
    assert b.state["commands"]["tasks"] is False
    assert b.state["commands"]["handsFree"] is False

    b._generation["google"] += 1
    b._finish_job(("google", b._generation["google"], None, (fake_cli, ""), None))
    assert b.state["commands"]["helium"] is True
    assert b.state["commands"]["tasks"] is False
    assert b.state["commands"]["handsFree"] is False


def test_v0167_delayed_probe_auto_arms_tasks_approval_mode_gemini_scope_and_log_path(bridge, monkeypatch):
    from utils import credential_store as store
    from utils.voice_commands import Commands

    monkeypatch.setattr(store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr(store, "load_decision", lambda: None)
    monkeypatch.setattr(store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    monkeypatch.setattr(module.sys, "platform", "win32")

    with config_paths.settings_lock:
        config_paths.settings["assistant_auto_enable"] = True
        config_paths.settings["assistant_autonomous_tasks"] = True
        config_paths.settings["assistant_start_listening"] = True
        config_paths.settings["assistant_approval_mode"] = "dangerous"
        config_paths.settings["assistant_gemini_scope"] = "desktop"
        config_paths.save_settings()

    sysmod = bridge.system
    sysmod.client_enabled = True
    sysmod.settings = config_paths.settings
    sysmod._transcription_state_lock = threading.RLock()
    cmd = Commands(sysmod, SimpleNamespace(foreground=lambda: None))
    # Simulate startup BEFORE async CLI probe has discovered Codex
    cmd.codex_binary = ""
    cmd._codex_signed_in = False
    sysmod.commands = cmd

    booted = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    try:
        assert booted.state["assistantApprovalMode"] == "dangerous"
        assert booted.state["assistantGeminiScope"] == "desktop"
        assert booted.state["agentLogPath"].endswith("agent-runs.jsonl")

        # 1. Even if setAssistant(True) ran before probe finished (tasks=False initially),
        #    _on_agent_probed() discovering Codex AUTOMATICALLY arms tasks=True + live=True,
        #    while keeping Gemini vision OFF until a Gemini route/key is actually configured.
        booted.setAssistant(True)
        assert cmd.assistant.enabled is True
        assert cmd.assistant.tasks is False
        cmd.codex_binary = "codex.exe"
        cmd._codex_signed_in = True
        booted._on_agent_probed()
        assert cmd.assistant.tasks is True
        assert cmd.assistant.gemini_scope == "text"
        assert cmd.assistant.vision is False
        assert cmd.assistant.live is True

        # 1b. Once a Gemini key is configured, persisted "desktop" ("All screens") auto-applies!
        monkeypatch.setattr(store, "save_agent_api_key", lambda rid, k: None)
        monkeypatch.setattr(store, "has_agent_api_key", lambda rid: rid == "gemini_free")
        assert booted.saveAgentRouteKey("gemini_free", "AIza-test-key") is True
        assert cmd.assistant.gemini_scope == "desktop"
        assert cmd.assistant.vision is True

        # 2. Explicit user disable of Autonomous tasks is strictly respected (never re-armed by poll/probe!)
        booted.setDesktopTasks(False)
        assert cmd.assistant.tasks is False
        booted._on_agent_probed()
        booted.poll()
        assert cmd.assistant.tasks is False

        # 3. 3-option approval mode & Gemini scope ("all" alias -> "desktop") persist cleanly
        booted.setAssistantApprovalMode("none")
        assert booted.state["assistantApprovalMode"] == "none"
        assert cmd.approval_mode == "none"
        assert config_paths.load_settings()["assistant_approval_mode"] == "none"

        booted.setAssistantApprovalMode("always")
        assert booted.state["assistantApprovalMode"] == "always"
        assert cmd.approval_mode == "always"

        assert booted.setGeminiScope("window") is True
        assert booted.state["assistantGeminiScope"] == "window"
        assert booted.setGeminiScope("all") is True
        assert booted.state["assistantGeminiScope"] == "desktop"
        assert cmd.assistant.gemini_scope == "desktop"
    finally:
        booted.close()


def test_v0167_no_gemini_keys_keeps_vision_off_on_start_assistant(bridge, monkeypatch):
    """Regression for verify_google_windows.py step=='forgotten': no Gemini keys -> vision stays False."""
    from utils import credential_store as store
    from utils.voice_commands import Commands

    monkeypatch.setattr(store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr(store, "load_decision", lambda: None)
    monkeypatch.setattr(store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr(module, "get_session_openai_api_key", lambda: None)
    monkeypatch.setattr(module.sys, "platform", "win32")

    with config_paths.settings_lock:
        config_paths.settings["assistant_autonomous_tasks"] = True
        config_paths.settings["assistant_gemini_scope"] = "desktop"
        config_paths.save_settings()

    sysmod = bridge.system
    sysmod.client_enabled = True
    sysmod.settings = config_paths.settings
    sysmod._transcription_state_lock = threading.RLock()
    cmd = Commands(sysmod, SimpleNamespace(foreground=lambda: None))
    # Simulate Antigravity CLI signed in on disk while zero Gemini keys exist (forgotten step)
    cmd._agy_binary = "C:/Fake/agy.exe"
    cmd._agy_signed_in = True
    cmd.codex_binary = ""
    cmd._codex_signed_in = False
    sysmod.commands = cmd

    booted = module.AuroraBridge(system_module=sysmod, coordinator=Coordinator(), start_timer=False)
    try:
        booted.setAssistant(True)
        assert booted.state["commands"]["assistant"] is True
        assert booted.state["commands"]["vision"] is False
        assert booted.state["commands"]["geminiScope"] == "text"
    finally:
        booted.close()
