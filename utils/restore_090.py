"""Explicit, one-release recovery option. Public signed metadata from v0.9.0."""
from __future__ import annotations

from utils import update_manager as updates

OPERATION = "restore_090"
SOURCE = "0.15.9"
TARGET = "0.9.0"

# Exact published files, including their final LF. No network or mutable
# update history determines the version, URL, platform, size or digest.
MANIFEST = b'{"assets":[{"architecture":"x86_64","name":"CtrlSpeak-windows-x86_64.exe","platform":"windows","sha256":"d8878bd097b5a8f5e839cdec9aba163a8e773e9f17a11a0317e91aa58331e787","size":248913568,"url":"https://github.com/Wouter-Bekker-AI/CtrlSpeak/releases/download/v0.9.0/CtrlSpeak-windows-x86_64.exe","variant":"standard"},{"architecture":"x86_64","name":"CtrlSpeak-linux-x86_64","platform":"linux","sha256":"a789d547a57196d52f3010570478018156c1fa80471f1e3f4464a92c3684764b","size":271129000,"url":"https://github.com/Wouter-Bekker-AI/CtrlSpeak/releases/download/v0.9.0/CtrlSpeak-linux-x86_64","variant":"standard"}],"channel":"stable","deltas":[],"deployment":{"revision":"2df38c4e62fdb1736f55e568840d1411b101ee0a","roles":{"gateway":"0.9.0","helper":"0.9.0","worker":"0.9.0"},"schema":1,"transport_protocol":1},"minimum_updater_version":"0.5.0","product":"ctrlspeak","published_at":"2026-12-15T21:59:25Z","release_url":"https://github.com/Wouter-Bekker-AI/CtrlSpeak/releases/tag/v0.9.0","schema_version":1,"tag":"v0.9.0","version":"0.9.0"}\n'
SIGNATURE = b'8ca+HEnz3ceBZ7XoRevE+G3iUj3IbFNUok3zjnGcSNJh5PCFYfPpmHFtocwSvbwqaC0Vlol76rlX0++m2qtOAQ==\n'


def release() -> updates.VerifiedRelease:
    manifest, asset, version, minimum = updates.verify_signed_manifest(MANIFEST, SIGNATURE)
    if (updates.APP_VERSION != SOURCE or str(version) != TARGET
            or updates.SemanticVersion.parse(SOURCE) < minimum):
        raise updates.UpdateError("restore_unavailable", "This build cannot restore CtrlSpeak 0.9.0.")
    return updates.VerifiedRelease(
        version=version, tag=manifest["tag"], title="CtrlSpeak 0.9.0",
        notes="Restored Aurora Glass 0.9.0. Settings, corrections and models are retained.",
        published_at=manifest["published_at"], release_url=manifest["release_url"],
        minimum_updater_version=minimum, asset=asset, manifest_bytes=MANIFEST,
        signature_bytes=SIGNATURE, restore_090=True,
    )


def validate(journal):
    target = release()
    if (journal.get("operation") != OPERATION or journal.get("source_version") != SOURCE
            or journal.get("version") != TARGET or journal.get("tag") != target.tag
            or journal.get("manifest_sha256") != target.manifest_sha256
            or journal.get("platform") != target.asset.platform
            or journal.get("architecture") != target.asset.architecture):
        raise updates.UpdateError("invalid_restore", "Only the signed CtrlSpeak 0.9.0 recovery is supported.")
    return target


def stage_backup(transaction, installed, asset, cancel_event):
    """Only use an exact signed match from this install's previous upgrade."""
    root = transaction.directory.parent.resolve()
    for index, child in enumerate(root.iterdir()):
        if index >= 512:
            break
        if cancel_event and cancel_event.is_set():
            raise updates.UpdateCancelled()
        if child.is_symlink() or not child.is_dir() or child.resolve().parent != root:
            continue
        try:
            previous = updates.resolve_transaction(child.name, root=root)
            if previous.journal_path.is_symlink() or previous.journal_path.stat().st_size > 65536:
                continue
            row = updates.read_transaction_journal(previous)
            if (row.get("product") != updates.PRODUCT_ID or row.get("state") != "installed"
                    or row.get("health_confirmed") is not True or row.get("source_version") != TARGET
                    or row.get("version") not in ("0.15.0", "0.15.1", "0.15.5", "0.15.6", "0.15.7", "0.15.8", SOURCE)
                    or row.get("installation_path") != str(installed)
                    or row.get("transaction_id") != child.name):
                continue
            backup = child / "previous-executable"
            if (backup.is_symlink() or not backup.is_file() or backup.resolve().parent != child
                    or backup.stat().st_size != asset.size):
                continue
            from utils.update_helper import _copy_verified
            _copy_verified(backup, transaction.candidate_path, asset.sha256, asset.size)
            return True
        except (OSError, ValueError, updates.UpdateError):
            continue  # Missing or invalid cache. Fall back to the pinned full asset.
    return False
