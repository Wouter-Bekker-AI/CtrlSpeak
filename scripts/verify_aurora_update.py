#!/usr/bin/env python3
"""Offline, disposable v0.8.8-source updater acceptance of a real Qt package.

This is deliberately NOT a production-signed installed-client update. The
released executable pins the production signing key. Only this test process
injects an ephemeral public key into the exact released updater source; the
copied released helper is verified but never run with the test signature.
All apparent GitHub URLs are served by LocalSession from explicitly mapped
files. No release is created, no private signing key is saved, and no existing
installation or profile is written. Run after building the Linux candidate.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


BASE_COMMIT = "dc06e10e5bd0b108e0e00e947bbcb61ac100ccc1"
BASE_VERSION = "0.8.8"
TARGET_VERSION = "0.9.0"
SOURCE_FILES = (
    "utils/version.py", "utils/languages.py",
    "utils/config_paths.py", "utils/delta_tools.py", "utils/binary_delta.py",
    "utils/update_manager.py", "utils/update_helper.py",
)


class LocalResponse:
    def __init__(self, url, path):
        self.url, self.path, self.status_code = url, path, 200
        self.headers = {"Content-Length": str(path.stat().st_size)}

    def iter_content(self, chunk_size):
        with self.path.open("rb") as stream:
            while chunk := stream.read(chunk_size):
                yield chunk

    def close(self):
        pass


class LocalSession:
    """Fail closed: a URL never leaves this process or opens a socket."""
    def __init__(self, files):
        self.files, self.calls, self.headers = files, [], {}

    def get(self, url, **kwargs):
        if url not in self.files or (kwargs.get("headers") or {}).get("Range"):
            raise AssertionError("Unexpected local-fixture transfer")
        self.calls.append(url)
        return LocalResponse(url, self.files[url])


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def verify(args):
    if not sys.platform.startswith("linux"):
        raise SystemExit("This disposable native verifier currently supports Linux only.")
    repository = Path(__file__).resolve().parents[1]
    supplied_candidate = args.candidate.resolve(strict=True)
    release_directory = args.base_release_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    # Refuse reuse: every mutable path belongs to a new test namespace.
    output.mkdir(parents=True, exist_ok=False)
    # Freeze the bytes before a developer's next build can replace dist/.
    candidate = output / "candidate-input"
    shutil.copy2(supplied_candidate, candidate)
    source = output / "released-source"
    for name in SOURCE_FILES:
        data = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:{name}"], cwd=repository)
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    # The release uses a namespace package. A test-only empty initializer keeps
    # resolution confined to this extraction, not other checkouts on sys.path.
    (source / "utils/__init__.py").write_text("# Isolated updater test namespace.\n", encoding="utf-8")
    tool = repository / ".codex-tools/xdelta3/linux/xdelta3"
    staged_tool = source / ".codex-tools/xdelta3/linux/xdelta3"
    staged_tool.parent.mkdir(parents=True)
    shutil.copy2(tool, staged_tool)

    # Isolate both the imported old source and all actual package subprocesses.
    for name in tuple(os.environ):
        if name.startswith("CTRLSPEAK_") or name in {"OPENAI_API_KEY", "OPENAI_KEY"}:
            os.environ.pop(name, None)
    os.environ.update(
        XDG_CONFIG_HOME=str(output / "profile"), APPDATA=str(output / "profile"),
        QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", DISPLAY="",
        CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:9",
        CTRLSPEAK_PROVIDER_STRATEGY="whisper-tiny-only",
        HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9",
        ALL_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1,localhost",
        http_proxy="http://127.0.0.1:9", https_proxy="http://127.0.0.1:9",
        all_proxy="http://127.0.0.1:9", no_proxy="127.0.0.1,localhost",
    )
    sys.path.insert(0, str(source))
    from utils import update_manager as manager, update_helper as helper, binary_delta, config_paths
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    assert manager.APP_VERSION == BASE_VERSION
    for module in (manager, helper, binary_delta, config_paths):
        assert Path(module.__file__).resolve().is_relative_to(source)
    # Prevent accidental network use by the source harness as well.
    import requests
    def reject_network(*_args, **_kwargs):
        raise AssertionError("Network is forbidden in the updater fixture")
    requests.sessions.Session.request = reject_network

    original_verify = manager.verify_signed_manifest
    _, base_asset, base_version, _ = original_verify(
        (release_directory / "update-manifest.json").read_bytes(),
        (release_directory / "update-manifest.sig").read_bytes(),
        platform_name="linux", architecture="x86_64",
    )
    assert str(base_version) == BASE_VERSION
    base = release_directory / base_asset.name
    manager.verify_file(base, base_asset)
    target_sha = manager.sha256_file(candidate)
    receipt = {
        "scope": "disposable exact released-source updater with ephemeral test signature and actual Qt package",
        "production_signed_installed_update": False,
        "network_transport": "in-process local files; no GitHub or localhost server requests",
        "base_commit": BASE_COMMIT, "base_version": BASE_VERSION,
        "base_sha256": base_asset.sha256, "base_production_signature_verified": True,
        "candidate_version": TARGET_VERSION, "candidate_sha256": target_sha,
        "candidate_size": candidate.stat().st_size,
        "candidate_input_copy": str(candidate),
        "source_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
    }
    print("Verified production-signed 0.8.8 base; preparing isolated full transfer."
          if args.full_only else "Verified production-signed 0.8.8 base; creating isolated native delta.", flush=True)
    patch_file = output / "TEST-ONLY-0.8.8-to-0.9.0.vcdiff"
    delta_entries = []
    full_url = f"{manager.GITHUB_RELEASE_ROOT}/releases/download/v{TARGET_VERSION}/CtrlSpeak-linux-x86_64"
    full = {"platform": "linux", "architecture": "x86_64", "variant": "standard",
            "name": "CtrlSpeak-linux-x86_64", "url": full_url,
            "size": candidate.stat().st_size, "sha256": target_sha}
    mapped_files = {full_url: candidate}
    if args.full_only:
        receipt.update(delta_roundtrip_verified=False,
                       delta_skip_reason="Explicit --full-only: cross-version delta not exercised")
    else:
        try:
            binary_delta.create_patch(base, candidate, patch_file)
            roundtrip = output / "roundtrip-candidate"
            binary_delta.apply_patch_file(base, patch_file, roundtrip, candidate.stat().st_size)
            assert manager.sha256_file(roundtrip) == target_sha
            roundtrip.unlink()
            receipt.update(delta_roundtrip_verified=True, delta_size=patch_file.stat().st_size,
                           delta_sha256=manager.sha256_file(patch_file))
            if patch_file.stat().st_size < candidate.stat().st_size * binary_delta.MAX_PATCH_RATIO:
                name = manager.delta_asset_name("linux", BASE_VERSION)
                url = f"{manager.GITHUB_RELEASE_ROOT}/releases/download/v{TARGET_VERSION}/{name}"
                delta_entries.append({"algorithm": binary_delta.ALGORITHM,
                    "base_version": BASE_VERSION, "base_size": base.stat().st_size,
                    "base_sha256": base_asset.sha256, "target_size": full["size"],
                    "target_sha256": target_sha, "minimum_updater_version": "0.8.2",
                    "platform": "linux", "architecture": "x86_64", "variant": "standard",
                    "name": name, "url": url, "size": patch_file.stat().st_size,
                    "sha256": receipt["delta_sha256"]})
                mapped_files[url] = patch_file
            else:
                receipt["delta_skip_reason"] = "Patch exceeds the existing 80 percent selection threshold"
        except binary_delta.PatchTooLarge:
            receipt.update(delta_roundtrip_verified=False, delta_skip_reason="Patch exceeds existing 128 MiB cap")

    signing_key = Ed25519PrivateKey.generate()
    public = base64.b64encode(signing_key.public_key().public_bytes_raw()).decode("ascii")
    payload = {"schema_version": 1, "product": "ctrlspeak", "channel": "stable",
               "version": TARGET_VERSION, "tag": f"v{TARGET_VERSION}",
               "published_at": manager.utc_now_iso(),
               "release_url": f"{manager.GITHUB_RELEASE_ROOT}/releases/tag/v{TARGET_VERSION}",
               "minimum_updater_version": "0.5.0", "assets": [full], "deltas": delta_entries}
    raw = manager.canonical_manifest_bytes(payload)
    signature = base64.b64encode(signing_key.sign(raw))
    try:
        original_verify(raw, signature, platform_name="linux", architecture="x86_64")
    except manager.UpdateError as exc:
        assert exc.code == "invalid_signature", exc.code
        receipt["production_key_rejected_test_signature"] = True
    else:
        raise AssertionError("The ephemeral fixture must never pass production trust")
    del signing_key

    def fixture_verify(*values, **options):
        return original_verify(*values, **{**options, "public_key_base64": public})

    manager.verify_signed_manifest = fixture_verify
    helper.verify_signed_manifest = fixture_verify
    manifest, asset, version, minimum = fixture_verify(raw, signature, platform_name="linux", architecture="x86_64")
    release = manager.VerifiedRelease(version, f"v{TARGET_VERSION}", "TEST ONLY Aurora fixture",
        "Local disposable verification; not a published release.", payload["published_at"],
        payload["release_url"], minimum, asset, raw, signature,
        deltas=manager.parse_deltas(manifest, asset))
    config = config_paths.get_config_dir()
    settings = dict(config_paths.DEFAULT_SETTINGS, transcription_backend="api",
                    api_url="http://127.0.0.1:9", mode="client", show_whats_new_on_update=False,
                    audio_cue_volume=17, reduced_motion=True, dictation_primary_key="ctrl_r")
    settings_path = config / "settings.json"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    preserved = config / "models/fixture-preserved.txt"
    preserved.parent.mkdir(parents=True, exist_ok=True)
    preserved.write_text("TEST ONLY user model marker", encoding="utf-8")
    installed = output / "disposable-install/CtrlSpeak"
    installed.parent.mkdir()
    shutil.copy2(base, installed)
    installed.chmod(0o755)
    processes = []
    logs = []

    def prepare():
        transaction = manager.create_transaction(release, installation_path=installed, source_version=BASE_VERSION)
        session = LocalSession(mapped_files)
        manager.download_release(release, transaction, session=session)
        journal = manager.read_transaction_journal(transaction)
        assert manager.sha256_file(installed) == base_asset.sha256
        assert manager.sha256_file(transaction.candidate_path) == target_sha
        with patch.object(sys, "frozen", True, create=True):
            helper.prepare_update_handoff(transaction, executable=installed, original_pid=2147483647,
                launch_process=lambda *_args, **_kwargs: SimpleNamespace(pid=2147483646))
        prepared = manager.read_transaction_journal(transaction)
        assert manager.sha256_file(Path(prepared["helper_path"])) == base_asset.sha256
        return transaction, journal, session

    def launch_actual(arguments, **options):
        assert arguments == [str(installed), "--post-update", transaction.transaction_id]
        log = (output / "candidate-startup.log").open("wb")
        logs.append(log)
        options.update(stdout=log, stderr=subprocess.STDOUT)
        process = subprocess.Popen(arguments, **options)
        processes.append(process)
        return process

    try:
        transaction, downloaded, session = prepare()
        print("Applying exact 0.8.8 source helper to disposable copy; launching real Qt candidate.", flush=True)
        result = helper.apply_update_transaction(str(transaction.journal_path),
            original_exit_timeout=0, health_timeout=60, health_grace=3,
            process_exists=lambda _pid: False, launch_process=launch_actual)
        journal = manager.read_transaction_journal(transaction)
        assert result == 0 and journal["state"] == "installed" and journal["health_confirmed"] is True
        assert manager.sha256_file(installed) == target_sha
        assert manager.sha256_file(Path(journal["backup_path"])) == base_asset.sha256
        health = json.loads(transaction.health_response_path.read_text())
        assert health["version"] == TARGET_VERSION and health["executable"] == str(installed)
        receipt.update(successful_install_sha256=target_sha, post_update_health=health,
                       transaction_id=transaction.transaction_id, transfer_mode=downloaded["transfer_mode"],
                       transfer_bytes=downloaded["transfer_bytes"], local_transfer_urls=session.calls,
                       helper_source_applied=True, backup_verified=True)
    finally:
        for process in processes:
            _stop(process)
        for log in logs:
            log.close()

    # The actual packaged health command checks bundled QML/assets and runtime.
    package_health_path = output / "package-health.json"
    completed = subprocess.run([str(installed), "--health-check-file", str(package_health_path)],
        capture_output=True, text=True, timeout=90)
    (output / "package-health.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    assert completed.returncode == 0, "Packaged health failed; inspect package-health.log"
    package_health = json.loads(package_health_path.read_text())
    assert package_health["version"] == TARGET_VERSION and package_health["frozen"] is True
    assert package_health["presentation"]["ok"] is True
    receipt["package_health"] = package_health
    after = json.loads(settings_path.read_text())
    assert after["audio_cue_volume"] == 17 and after["reduced_motion"] is True
    assert after["dictation_primary_key"] == "ctrl_r" and preserved.read_text() == "TEST ONLY user model marker"
    receipt["saved_preferences_and_model_marker_preserved"] = True

    # Exercise the same atomic rollback with a deliberately failed launch.
    shutil.copy2(base, installed)
    transaction, _, _ = prepare()
    def launch_failed(arguments, **options):
        assert arguments[0] == str(installed)
        # Do not start the old client (and its first-run/model paths) on rollback.
        code = "raise SystemExit(3)" if "--post-update" in arguments else "import time; time.sleep(10)"
        process = subprocess.Popen([sys.executable, "-c", code], **options)
        processes.append(process)
        return process
    try:
        result = helper.apply_update_transaction(str(transaction.journal_path),
            original_exit_timeout=0, health_timeout=2, health_grace=0,
            process_exists=lambda _pid: False, launch_process=launch_failed)
        assert result == 1 and manager.read_transaction_journal(transaction)["state"] == "rolled_back"
        assert manager.sha256_file(installed) == base_asset.sha256
        receipt["simulated_failed_start_restored_exact_base"] = True
        receipt["final_disposable_install_version"] = BASE_VERSION
        receipt["final_disposable_install_sha256"] = base_asset.sha256
    finally:
        for process in processes:
            _stop(process)
    assert manager.sha256_file(base) == base_asset.sha256
    assert manager.sha256_file(candidate) == target_sha
    receipt["input_artifacts_unchanged"] = True
    receipt["ok"] = True
    (output / "verification.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-release-dir", type=Path, required=True,
                        help="Read-only verified 0.8.8 assets and signed manifest directory")
    parser.add_argument("--candidate", type=Path, required=True, help="Built Linux 0.9.0 executable")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, nonexistent disposable QA directory")
    parser.add_argument("--full-only", action="store_true",
                        help="Verify the normal full-artifact update path; do not generate or exercise a cross-version delta")
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
