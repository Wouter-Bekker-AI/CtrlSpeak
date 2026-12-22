"""Only explicitly requested, platform-specific recovery may cross the version boundary."""
from dataclasses import replace
import subprocess
import sys

import pytest

from utils import restore_090 as restore, update_helper as helper, update_manager as manager

pytestmark = pytest.mark.core_headless


def test_restore_is_separate_from_normal_upgrade(tmp_path):
    target = restore.release()
    assert target.manifest_sha256 == "aa47755cfac595a54567eb452b1e5bd48bef618f5ad3fe6c103f763b56b52f6e"
    assert str(target.version) == "0.9.0"
    assert target.asset.platform == manager.normalize_platform()
    with pytest.raises(manager.UpdateError, match="downgrade_not_allowed"):
        manager.create_transaction(replace(target, restore_090=False), source_version="0.15.9", root=tmp_path)
    with pytest.raises(manager.UpdateError, match="restore_unavailable"):
        manager.UpdateCoordinator("0.12.0").restore_090_async()
    for source in (None, "0.9.0", "0.15.0"):
        with pytest.raises(manager.UpdateError, match="invalid_restore"):
            manager.create_transaction(target, source_version=source, root=tmp_path)
    altered = replace(target, asset=replace(target.asset, sha256="0" * 64))
    with pytest.raises(manager.UpdateError, match="invalid_restore"):
        manager.create_transaction(altered, source_version="0.15.9", root=tmp_path)
    assert not list(tmp_path.glob("*/transaction.json"))


def test_restore_checks_helper_intent_version_and_signature(tmp_path):
    release = restore.release()
    tx = manager.create_transaction(release, source_version="0.15.9", root=tmp_path)
    row = manager.read_transaction_journal(tx)
    helper._validate_transaction_identity(row, restoring=True)
    helper._verify_transaction_manifest(tx, row)
    with pytest.raises(manager.UpdateError, match="invalid_operation"):
        helper._validate_transaction_identity(row)
    for key, value in (("version", "0.8.8"), ("source_version", None), ("operation", "update"),
                       ("manifest_sha256", "0"*64), ("asset_sha256", "0"*64), ("architecture", "arm64")):
        with pytest.raises(manager.UpdateError):
            helper._validate_transaction_identity(dict(row, **{key: value}), restoring=True)
    tx.signature_path.write_bytes(b"invalid")
    with pytest.raises(manager.UpdateError):
        helper._verify_transaction_manifest(tx, row)


@pytest.mark.parametrize("upgrade", ["0.15.0", "0.15.1", "0.15.5", "0.15.6", "0.15.7", "0.15.8", "0.15.9"])
def test_corrupt_or_unrelated_backup_never_reaches_install(tmp_path, upgrade):
    import hashlib
    installed = tmp_path / "CtrlSpeak"
    target = restore.release()
    tx = manager.create_transaction(target, installation_path=installed, source_version="0.15.9", root=tmp_path)
    previous = manager.create_transaction(target, installation_path=installed, source_version="0.15.9", root=tmp_path)
    manager.update_transaction_journal(previous, operation="update", state="installed", health_confirmed=True,
                                       source_version="0.9.0", version=upgrade)
    backup = previous.directory / "previous-executable"
    asset = replace(target.asset, size=4, sha256=hashlib.sha256(b"good").hexdigest())
    backup.write_bytes(b"fake")
    assert not restore.stage_backup(tx, installed, asset, None)
    assert not tx.candidate_path.exists()
    backup.write_bytes(b"good")
    assert not restore.stage_backup(tx, tmp_path / "unrelated", asset, None)
    assert restore.stage_backup(tx, installed, asset, None)
    assert tx.candidate_path.read_bytes() == b"good"


def test_exit_probe_does_not_terminate_a_live_child():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert helper._process_exists(child.pid)
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=.15)
    finally:
        child.terminate()
        child.wait(timeout=8)
    assert not helper._process_exists(child.pid)
