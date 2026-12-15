# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import sys
import time
import threading
import shutil
import json
import zipfile
import requests
import hashlib
import importlib
import re
import uuid
import wave
from datetime import datetime
from pathlib import Path
from queue import Empty
from typing import Optional, List, Set, Tuple, Any, TYPE_CHECKING

from multiprocessing import Process, Queue as MPQueue

import ctypes
try:  # pragma: no cover - optional dependency rarely installed
    import hf_xet  # type: ignore  # pylint: disable=unused-import
except ImportError:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_url

if TYPE_CHECKING:  # pragma: no cover - typing aid only
    import ctranslate2 as _ctranslate2_mod
    from faster_whisper import WhisperModel as WhisperModelType
else:  # pragma: no cover - runtime fallback for type hints
    _ctranslate2_mod = None  # type: ignore[assignment]
    WhisperModelType = Any  # type: ignore[misc,assignment]

from utils.system import (
    APP_VERSION,
    settings, settings_lock,
    notify, notify_error, format_exception_details,
    get_config_dir, save_settings,
    start_processing_feedback,
    play_model_ready_sound_once,
)
from utils.system import get_best_server, CLIENT_ONLY_BUILD
from utils.config_paths import app_icon_path, get_logger, asset_path, get_temp_dir
from utils.cuda_probe import automatic_runtime_install_supported, probe_cuda_driver
from utils.languages import choose_allowed_language


# ---------------- Env / defaults ----------------
# These are *defaults*. Active choices come from settings via getters below.
AVAILABLE_MODELS: tuple[str, ...] = ("small", "large-v3")
DEFAULT_MODEL_NAME = AVAILABLE_MODELS[0]
ENV_DEFAULT_MODEL = os.environ.get("CTRLSPEAK_MODEL", DEFAULT_MODEL_NAME)
ENV_DEVICE_PREF   = os.environ.get("CTRLSPEAK_DEVICE", "cpu").lower()
COMPUTE_TYPE_OVERRIDE = os.environ.get("CTRLSPEAK_COMPUTE_TYPE")
MODEL_REPO_OVERRIDE   = os.environ.get("CTRLSPEAK_MODEL_REPO")

# All model content stays under the platform CtrlSpeak config directory.
MODEL_ROOT_PATH = get_config_dir() / "models"
MODEL_TRACE_PATH = get_config_dir() / "logs" / "model_download_trace.log"

CUDA_TRACE_PATH = get_config_dir() / "logs" / "cuda_download_trace.log"

CUDA_RUNTIME_VERSION = "12.9.79"
CUDA_INSTALL_BASE = get_config_dir() / "cuda"
CUDA_DOWNLOAD_CACHE = CUDA_INSTALL_BASE / "downloads"

CUDA_DOWNLOAD_SPEC: dict[str, list[dict[str, str]]] = {
    "win_amd64": [
        {"package": "nvidia-cuda-runtime-cu12", "version": "12.9.79"},
        {"package": "nvidia-cublas-cu12", "version": "12.9.1.4"},
        {"package": "nvidia-cudnn-cu12", "version": "9.13.0.50"},
    ],
}

# CUDA search also checks the per-user CtrlSpeak config directory.
cuda_paths_initialized = False

_cuda_driver_probe: Optional[bool] = None
_ctranslate2_runtime = None
_whisper_model_class: Optional[type] = None


def _probe_cuda_driver() -> bool:
    return probe_cuda_driver()


def cuda_driver_available() -> bool:
    global _cuda_driver_probe
    if _cuda_driver_probe is None:
        _cuda_driver_probe = _probe_cuda_driver()
    return bool(_cuda_driver_probe)


def _preferred_cuda_root() -> Path:
    return CUDA_INSTALL_BASE / CUDA_RUNTIME_VERSION


def _iter_cuda_roots() -> list[Path]:
    roots: list[Path] = []
    preferred = _preferred_cuda_root()
    roots.append(preferred)
    legacy = CUDA_INSTALL_BASE
    if legacy not in roots:
        roots.append(legacy)
    return roots


logger = get_logger(__name__)

_trace_lock = threading.Lock()


def trace_model_download_step(current_step: str, expected_next: Optional[str] = None) -> None:
    """Append a human-readable trace entry for the model download workflow."""

    step = current_step.strip()
    next_step = (expected_next or "").strip()
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        with _trace_lock:
            try:
                MODEL_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                logger.exception("Failed to ensure trace log directory exists")
                return

            with MODEL_TRACE_PATH.open("a", encoding="utf-8") as handle:
                if next_step:
                    handle.write(f"{timestamp} | {step} | next: {next_step}\n")
                else:
                    handle.write(f"{timestamp} | {step}\n")
    except Exception:
        logger.exception("Failed to write model download trace entry")



def trace_cuda_download_step(current_step: str, expected_next: Optional[str] = None) -> None:
    """Log progress for the CUDA runtime download workflow."""

    step = current_step.strip()
    next_step = (expected_next or "").strip()
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        with _trace_lock:
            try:
                CUDA_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                logger.exception("Failed to ensure CUDA trace directory exists")
                return

            with CUDA_TRACE_PATH.open("a", encoding="utf-8") as handle:
                if next_step:
                    handle.write(f"{timestamp} | {step} | next: {next_step}\n")
                else:
                    handle.write(f"{timestamp} | {step}\n")
    except Exception:
        logger.exception("Failed to write CUDA download trace entry")


# ---------------- Settings-backed getters/setters ----------------
def get_device_preference() -> str:
    """Return the persisted compute device preference, defaulting to CPU."""

    valid = {"cpu", "cuda"}
    with settings_lock:
        pref = settings.get("device_preference")

    if isinstance(pref, str) and pref in valid:
        return pref

    env_pref = ENV_DEVICE_PREF if ENV_DEVICE_PREF in valid else None
    if env_pref:
        return env_pref

    with settings_lock:
        settings["device_preference"] = "cpu"
    save_settings()
    return "cpu"


def set_device_preference(pref: str) -> None:
    normalized = "cuda" if pref == "cuda" else "cpu"
    with settings_lock:
        settings["device_preference"] = normalized
    save_settings()


def _normalize_model_name(name: object) -> Optional[str]:
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    return cleaned or None


def get_current_model_name() -> str:
    """Reads the selected model, falling back to an installed/default option."""

    with settings_lock:
        stored_name = settings.get("model_name")

    preferred = _normalize_model_name(stored_name)
    env_preferred = _normalize_model_name(ENV_DEFAULT_MODEL)

    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    if env_preferred and env_preferred in AVAILABLE_MODELS and env_preferred not in candidates:
        candidates.append(env_preferred)
    for known in AVAILABLE_MODELS:
        if known not in candidates:
            candidates.append(known)

    for candidate in candidates:
        if _is_model_installed(candidate):
            if candidate != preferred:
                set_current_model_name(candidate)
            return candidate

    fallback = AVAILABLE_MODELS[0] if AVAILABLE_MODELS else DEFAULT_MODEL_NAME
    if preferred != fallback:
        set_current_model_name(fallback)
    return fallback


def set_current_model_name(name: str) -> None:
    """Persists selected model (call initialize_transcriber(force=True) to live-switch)."""
    with settings_lock:
        settings["model_name"] = name
    save_settings()


# ---------------- Model storage (per-user CtrlSpeak config/models) ----------------
def _legacy_model_store_path(model_short: str) -> Path:
    return MODEL_ROOT_PATH / model_short


def model_store_path_for(model_short: str) -> Path:
    return _model_activation_cache_path(model_short)


def model_files_present(model_path: Path) -> bool:
    if not model_path.exists():
        return False
    # faster-whisper weights are .bin files
    return any(model_path.rglob("*.bin"))


def _iter_model_candidate_paths(model_short: str):
    primary = model_store_path_for(model_short)
    seen: Set[Path] = set()
    if primary not in seen:
        seen.add(primary)
        yield primary
    legacy = _legacy_model_store_path(model_short)
    if legacy not in seen:
        seen.add(legacy)
        yield legacy


def _is_model_installed(model_short: str) -> bool:
    for candidate in _iter_model_candidate_paths(model_short):
        if model_files_present(candidate):
            return True
    return False


def _model_repo_id(model_short: str) -> str:
    if MODEL_REPO_OVERRIDE:
        return MODEL_REPO_OVERRIDE
    # Your builds use Systran/faster-whisper-<name>
    return f"Systran/faster-whisper-{model_short}"



def get_model_repo_id(model_short: str) -> str:
    """Expose the Hugging Face repo id used for the given Whisper model."""
    return _model_repo_id(model_short)


def _model_activation_cache_path(model_short: str) -> Path:
    repo_id = _model_repo_id(model_short)
    safe_repo = repo_id.replace("/", "--")
    return MODEL_ROOT_PATH / f"models--{safe_repo}"


# ---------------- CUDA lookup / readiness ----------------
def get_cuda_dll_dirs() -> list[Path]:
    paths = []
    # per-user runtime (preferred first)
    for root in _iter_cuda_roots():
        for sub in ("bin", "cuda_runtime/bin", "cublas/bin", "cudnn/bin"):
            paths.append(root / sub)
    # embedded bundle (if any, e.g., PyInstaller)
    bundle_base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    paths.append(bundle_base / "nvidia" / "cublas" / "bin")
    paths.append(bundle_base / "nvidia" / "cudnn" / "bin")
    # site-packages wheels (if present)
    paths.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin")
    paths.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin")
    return paths


def configure_cuda_paths() -> None:
    global cuda_paths_initialized
    if cuda_paths_initialized:
        return
    path_var = os.environ.get("PATH", "")
    for dll_dir in get_cuda_dll_dirs():
        if dll_dir.exists():
            dir_str = str(dll_dir)
            try:
                os.add_dll_directory(dir_str)
            except (AttributeError, FileNotFoundError, OSError) as exc:
                logger.warning("Unable to add CUDA DLL directory %s: %s", dir_str, exc)
            if dir_str not in path_var:
                path_var = dir_str + os.pathsep + path_var
    os.environ["PATH"] = path_var
    cuda_paths_initialized = True


def _import_ctranslate2():
    global _ctranslate2_runtime
    if _ctranslate2_runtime is None:
        configure_cuda_paths()
        import ctranslate2 as _ctranslate2_module  # noqa: WPS433 - intentional local import

        _ctranslate2_runtime = _ctranslate2_module
    return _ctranslate2_runtime


def _get_whisper_model_class():
    global _whisper_model_class
    if _whisper_model_class is None:
        configure_cuda_paths()
        from faster_whisper import WhisperModel as _WhisperModel  # noqa: WPS433 - intentional local import

        _whisper_model_class = _WhisperModel
    return _whisper_model_class


def cuda_runtime_ready(*, ignore_preference: bool = False, quiet: bool = False) -> bool:
    """Validate that CUDA DLLs can be loaded for GPU inference."""

    try:
        if not ignore_preference and get_device_preference() == "cpu":
            return False
    except Exception:
        if quiet:
            logger.debug("Failed to read device preference while checking CUDA readiness", exc_info=True)
        else:
            logger.exception("Failed to read device preference while checking CUDA readiness")
        # Fall back to attempting detection in case settings are not ready yet.

    configure_cuda_paths()

    try:
        ct2 = _import_ctranslate2()
        if ct2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        if quiet:
            logger.debug("CUDA device probe failed", exc_info=True)
        else:
            logger.exception("CUDA device probe failed")
        return False

    if sys.platform.startswith("win"):
        required_dlls = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]

        cudnn_ops: Optional[str] = None
        cudnn_core: Optional[str] = None
        for root in _iter_cuda_roots():
            bin_dir = root / "bin"
            if not bin_dir.exists():
                continue
            if cudnn_ops is None:
                matches = sorted(bin_dir.glob("cudnn_ops64_*.dll"), reverse=True)
                if matches:
                    cudnn_ops = matches[0].name
            if cudnn_core is None:
                matches = sorted(bin_dir.glob("cudnn64_*.dll"), reverse=True)
                if matches:
                    cudnn_core = matches[0].name
            if cudnn_ops and cudnn_core:
                break

        if not cudnn_ops:
            message = "Could not locate cudnn_ops64 DLL in staged CUDA runtime"
            if quiet:
                logger.debug(message)
            else:
                logger.warning(message)
            return False

        if cudnn_core:
            required_dlls.append(cudnn_core)
        required_dlls.append(cudnn_ops)

        for dll in required_dlls:
            try:
                ctypes.windll.LoadLibrary(dll)
            except OSError as exc:
                if quiet:
                    logger.debug("Failed to load CUDA DLL %s: %s", dll, exc)
                else:
                    logger.warning("Failed to load CUDA DLL %s: %s", dll, exc)
                return False

    return True



def _cuda_destination_root() -> Path:
    dest_root = _preferred_cuda_root()
    dest_root.mkdir(parents=True, exist_ok=True)
    return dest_root


def cuda_runtime_files_present() -> bool:
    """Return True when essential CUDA runtime files exist under the app data folder."""

    for root in _iter_cuda_roots():
        if not root.exists():
            continue

        if sys.platform.startswith("win"):
            required = (
                "cudart64_*.dll",
                "cublas64_*.dll",
                "cublasLt64_*.dll",
                "cudnn_ops64_*.dll",
            )
        else:
            required = (
                "libcudart.so*",
                "libcublas.so*",
                "libcublasLt.so*",
                "libcudnn*.so*",
            )

        missing = False
        for pattern in required:
            if not any(root.rglob(pattern)):
                missing = True
                break
        if not missing:
            return True
    return False


def _running_in_frozen_app() -> bool:
    """Return True when CtrlSpeak is executing from a frozen (PyInstaller) build."""

    return bool(getattr(sys, "frozen", False))


def _copy_from_nvidia_packages(dest_root: Path) -> bool:
    if _running_in_frozen_app():
        logger.debug("Skipping site-packages CUDA reuse inside frozen executable")
        return False

    staged = False
    prefixes = {Path(sys.prefix)}
    base_prefix = getattr(sys, "base_prefix", None)
    if base_prefix:
        prefixes.add(Path(base_prefix))

    for prefix in prefixes:
        package_root = prefix / "Lib" / "site-packages" / "nvidia"
        if not package_root.exists():
            continue

        for component in ("cuda_runtime", "cublas", "cudnn"):
            src = package_root / component
            if not src.exists():
                continue
            dest = dest_root / component
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
            staged = True

        runtime_bin = dest_root / "cuda_runtime" / "bin"
        dest_bin = dest_root / "bin"
        if runtime_bin.exists():
            if dest_bin.exists():
                shutil.rmtree(dest_bin)
            shutil.copytree(runtime_bin, dest_bin)
            staged = True

    return staged


def _collect_system_cuda_bin_dirs() -> list[Path]:
    candidates: list[Path] = []

    def _extend(path_value: str | os.PathLike[str] | None) -> None:
        if not path_value:
            return
        base = Path(path_value)
        if not base.exists():
            return
        for sub in ("bin", "lib", "lib64"):
            candidate = base / sub
            if candidate.exists():
                candidates.append(candidate)

    for key, value in os.environ.items():
        upper = key.upper()
        if upper.startswith("CUDA_PATH") or upper in {"CUDA_HOME", "CUDA_ROOT"}:
            _extend(value)

    for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
        base_val = os.environ.get(env_key)
        if not base_val:
            continue
        toolkit_root = Path(base_val) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if not toolkit_root.exists():
            continue
        for child in sorted(toolkit_root.iterdir()):
            if child.is_dir():
                _extend(child)

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _copy_from_system_cuda(dest_root: Path) -> bool:
    candidates = _collect_system_cuda_bin_dirs()
    if not candidates:
        return False

    dest_bin = dest_root / "bin"
    if dest_bin.exists():
        shutil.rmtree(dest_bin)
    dest_bin.mkdir(parents=True, exist_ok=True)

    staged = False
    patterns = (
        "cudart64_*.dll",
        "cublas64_*.dll",
        "cublasLt64_*.dll",
        "nvrtc64_*.dll",
        "nvblas64_*.dll",
        "libcudart.so*",
        "libcublas.so*",
        "libcublasLt.so*",
        "libnvrtc.so*",
    )
    for source_dir in candidates:
        for pattern in patterns:
            for file in source_dir.glob(pattern):
                try:
                    shutil.copy2(file, dest_bin / file.name)
                    staged = True
                except Exception:
                    logger.debug("Failed to copy CUDA file %s", file, exc_info=True)
    return staged



def stage_cuda_runtime_from_existing() -> bool:
    dest_root = _cuda_destination_root()

    if cuda_runtime_files_present() and _validate_cuda_runtime_install(dest_root):
        return True

    staged = False
    try:
        staged = _copy_from_nvidia_packages(dest_root) or staged
        if not staged:
            staged = _copy_from_system_cuda(dest_root)
    except Exception:
        logger.exception("Failed to reuse existing CUDA runtime files")
        return False

    if not staged:
        return False

    global cuda_paths_initialized
    cuda_paths_initialized = False
    if not _validate_cuda_runtime_install(dest_root):
        logger.debug("CUDA runtime validation failed after staging existing assets")
        return False

    return True


def ensure_cuda_runtime_from_existing() -> bool:
    if stage_cuda_runtime_from_existing():
        logger.info("Reused existing CUDA runtime assets for CtrlSpeak.")
        return True
    return False
def _resolve_cuda_wheel(package: str, version: str, platform_tag: str) -> dict[str, object]:
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    trace_cuda_download_step(f"resolve {package}", url)
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to resolve metadata for {package}: HTTP {response.status_code}")
    data = response.json()
    for entry in data.get("urls", []):
        filename = entry.get("filename") or ""
        if platform_tag in filename and filename.endswith(".whl"):
            return {
                "url": entry["url"],
                "filename": filename,
                "size": int(entry.get("size") or 0),
                "sha256": (entry.get("digests", {}) or {}).get("sha256"),
            }
    raise RuntimeError(f"No compatible wheel found for {package} ({platform_tag})")


def _extract_cuda_wheel(wheel_path: Path, dest_root: Path) -> None:
    trace_cuda_download_step(f"extract {wheel_path.name}", "unpack wheel")
    with zipfile.ZipFile(wheel_path, "r") as archive:
        for member in archive.infolist():
            name = member.filename
            if not name.startswith("nvidia/") or name.endswith("/"):
                continue
            relative = Path(*Path(name).parts[1:])
            target = dest_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _sync_cuda_bins(dest_root: Path) -> None:
    bin_root = dest_root / "bin"
    if bin_root.exists():
        shutil.rmtree(bin_root)
    bin_root.mkdir(parents=True, exist_ok=True)
    for sub in ("cuda_runtime/bin", "cublas/bin", "cudnn/bin"):
        candidate = dest_root / sub
        if not candidate.exists():
            continue
        for file in candidate.iterdir():
            if file.is_file():
                shutil.copy2(file, bin_root / file.name)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_integrity_ok(path: Path, size_hint: int, sha256: Optional[str]) -> bool:
    if not path.is_file():
        return False
    if size_hint > 0 and path.stat().st_size != size_hint:
        return False
    if sha256:
        try:
            return _hash_file(path) == sha256
        except Exception:
            logger.exception("Failed to hash %s while validating CUDA download", path)
            return False
    return True


def _validate_cuda_runtime_install(root: Path) -> bool:
    dll_dirs: list[Path] = []
    for sub in ("bin", "cuda_runtime/bin", "cublas/bin", "cudnn/bin"):
        candidate = root / sub
        if candidate.exists():
            dll_dirs.append(candidate)

    original_path = os.environ.get("PATH", "")
    handles: list[object] = []
    try:
        new_path_parts: list[str] = []
        for dll_dir in dll_dirs:
            try:
                handle = os.add_dll_directory(str(dll_dir))  # type: ignore[attr-defined]
            except (AttributeError, FileNotFoundError, OSError):
                handle = None
            else:
                handles.append(handle)
            new_path_parts.append(str(dll_dir))
        if new_path_parts:
            prefix = os.pathsep.join(new_path_parts)
            os.environ["PATH"] = prefix + (os.pathsep + original_path if original_path else "")

        sys.modules.pop("ctranslate2", None)
        ct2 = importlib.import_module("ctranslate2")
        if ct2.get_cuda_device_count() <= 0:
            logger.warning("CUDA validation failed: no CUDA devices reported after staging runtime")
            return False

        if sys.platform.startswith("win"):
            required_dlls = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]
            cudnn_ops: Optional[Path] = None
            cudnn_core: Optional[Path] = None

            for directory in dll_dirs:
                if cudnn_ops is None:
                    matches = sorted(directory.glob("cudnn_ops64_*.dll"), reverse=True)
                    if matches:
                        cudnn_ops = matches[0]
                if cudnn_core is None:
                    matches = sorted(directory.glob("cudnn64_*.dll"), reverse=True)
                    if matches:
                        cudnn_core = matches[0]
                if cudnn_ops and cudnn_core:
                    break

            if cudnn_ops is None:
                logger.warning("CUDA validation failed: cudnn_ops64 DLL not found in %s", root)
                return False
            required_paths: list[Path] = []
            for dll in required_dlls:
                found: Optional[Path] = None
                for directory in dll_dirs:
                    candidate = directory / dll
                    if candidate.exists():
                        found = candidate
                        break
                if found is None:
                    logger.warning("CUDA validation failed: required DLL %s missing in %s", dll, root)
                    return False
                required_paths.append(found)

            required_paths.append(cudnn_ops)
            if cudnn_core is not None:
                required_paths.append(cudnn_core)

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            for dll_path in required_paths:
                try:
                    handle = kernel32.LoadLibraryW(str(dll_path))
                except Exception as exc:
                    logger.warning("CUDA validation failed: unable to load %s (%s)", dll_path, exc)
                    return False
                else:
                    kernel32.FreeLibrary(handle)

        return True
    except Exception:
        logger.exception("Unexpected error while validating staged CUDA runtime")
        return False
    finally:
        os.environ["PATH"] = original_path
        for handle in handles:
            try:
                handle.close()  # type: ignore[union-attr]
            except Exception:
                logger.debug("Failed to close DLL directory handle", exc_info=True)


def _download_cuda_runtime(progress_queue: MPQueue | None = None) -> None:
    def _put(payload: Tuple[str, ...]) -> None:
        if progress_queue is None:
            return
        try:
            progress_queue.put_nowait(payload)
        except Exception:
            pass

    staging_root: Optional[Path] = None
    try:
        platform_tag = "win_amd64" if sys.platform.startswith("win") else None
        if not platform_tag or platform_tag not in CUDA_DOWNLOAD_SPEC:
            raise RuntimeError("CUDA runtime downloads are only supported on Windows (win_amd64).")

        packages = CUDA_DOWNLOAD_SPEC[platform_tag]
        final_root = _preferred_cuda_root()
        staging_root = final_root.parent / f"{final_root.name}.staging"
        backup_root = final_root.parent / f"{final_root.name}.backup"
        if staging_root.exists():
            shutil.rmtree(staging_root)
        staging_root.mkdir(parents=True, exist_ok=True)

        CUDA_DOWNLOAD_CACHE.mkdir(parents=True, exist_ok=True)

        metadata: list[dict[str, object]] = []
        total_known = 0
        for spec in packages:
            package = spec["package"]
            version = spec["version"]
            wheel_meta = _resolve_cuda_wheel(package, version, platform_tag)
            metadata.append({**wheel_meta, "package": package})
            size = int(wheel_meta.get("size") or 0)
            if size > 0:
                total_known += size

        downloaded = 0
        overall_total = total_known
        session = requests.Session()
        session.headers.setdefault("User-Agent", f"CtrlSpeak/{APP_VERSION}")

        try:
            for entry in metadata:
                package = entry["package"]
                filename = entry["filename"]
                url = entry["url"]
                size_hint = int(entry.get("size") or 0)
                sha256 = entry.get("sha256") or None

                dest_file = CUDA_DOWNLOAD_CACHE / filename
                part_file = dest_file.with_suffix(dest_file.suffix + ".part")
                if part_file.exists():
                    part_file.unlink()

                if _download_integrity_ok(dest_file, size_hint, sha256):
                    trace_cuda_download_step(f"reuse {package}", filename)
                    _put(("stage", f"Reusing cached {package}"))
                    if size_hint > 0:
                        downloaded += size_hint
                    elif dest_file.exists():
                        downloaded += dest_file.stat().st_size
                    if overall_total > 0:
                        _put(("progress", downloaded, overall_total))
                    else:
                        _put(("progress", downloaded, 0))
                else:
                    if dest_file.exists():
                        trace_cuda_download_step(f"discard {package}", "corrupt cache")
                        dest_file.unlink()

                    trace_cuda_download_step(f"downloading {package}", filename)
                    _put(("stage", f"Downloading {package}"))

                    with session.get(url, stream=True, timeout=(10, 90)) as response:
                        response.raise_for_status()
                        content_length = response.headers.get("Content-Length")
                        file_total = int(content_length) if content_length and content_length.isdigit() else size_hint
                        with open(part_file, "wb") as handle:
                            for chunk in response.iter_content(chunk_size=1 << 19):
                                if not chunk:
                                    continue
                                handle.write(chunk)
                                downloaded += len(chunk)
                                if overall_total > 0:
                                    _put(("progress", downloaded, overall_total))
                                elif file_total > 0:
                                    _put(("progress", downloaded, file_total))
                                else:
                                    _put(("progress", downloaded, 0))
                    part_file.replace(dest_file)

                    if not _download_integrity_ok(dest_file, size_hint, sha256):
                        raise RuntimeError(f"Downloaded file failed integrity check: {filename}")

                _put(("stage", f"Extracting {filename}"))
                try:
                    _extract_cuda_wheel(dest_file, staging_root)
                except Exception as exc:
                    logger.exception("Failed to extract %s", filename)
                    raise RuntimeError(f"Failed to extract {filename}: {exc}") from exc

        finally:
            session.close()

        _sync_cuda_bins(staging_root)
        trace_cuda_download_step("cuda download complete", "validating runtime")
        if not _validate_cuda_runtime_install(staging_root):
            raise RuntimeError("CUDA runtime validation failed after download")

        if backup_root.exists():
            shutil.rmtree(backup_root)
        if final_root.exists():
            final_root.rename(backup_root)
        staging_root.rename(final_root)
        shutil.rmtree(backup_root, ignore_errors=True)

        global cuda_paths_initialized
        cuda_paths_initialized = False
        _put(("done",))
    except Exception as exc:
        logger.exception("CUDA runtime download failed")
        trace_cuda_download_step("cuda download failed", str(exc))
        if progress_queue is not None:
            try:
                progress_queue.put_nowait(("error", f"CUDA download failed: {exc}"))
            except Exception:
                pass
        else:
            raise
    finally:
        if staging_root and staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)

def download_cuda_runtime_headless() -> bool:
    try:
        _download_cuda_runtime(progress_queue=None)
        return True
    except Exception:
        logger.exception("CUDA runtime download failed in headless mode")
        return False


def download_cuda_runtime_with_gui() -> bool:
    """Download Windows runtime components using the desktop's Qt owner."""
    status, error_message = _run_download_with_gui(
        "CUDA runtime files", _download_cuda_runtime,
    )
    if status != "success" and error_message:
        notify(error_message)
    return status == "success"


def install_cuda_runtime_with_progress(parent=None) -> bool:
    """Download or reuse CUDA runtime assets, optionally showing the GUI."""

    if not automatic_runtime_install_supported():
        logger.info(
            "Automatic CUDA runtime installation is unavailable on Linux; "
            "checking the system CTranslate2/CUDA runtime instead"
        )
        return cuda_runtime_ready(ignore_preference=True, quiet=True)

    if ensure_cuda_runtime_from_existing():
        return True

    if parent is None:
        return download_cuda_runtime_headless()

    return download_cuda_runtime_with_gui()


_FUN_FACT_ROTATION_MS = 6000
_DEFAULT_FUN_FACTS: List[str] = [
    "Hold your recording key to speak, then release it to insert the transcript.",
    "Whisper models stay in your CtrlSpeak data folder, separate from application updates.",
    "CPU and Whisper small remain the defaults; GPU acceleration is optional.",
    "You can change the microphone from the control centre.",
]
_setup_download_lock = threading.Lock()


def _load_fun_facts() -> List[str]:
    try:
        text = asset_path("fun_facts.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        return list(_DEFAULT_FUN_FACTS)
    except Exception:
        logger.exception("Failed to read setup tips; using defaults")
        return list(_DEFAULT_FUN_FACTS)
    return [line.strip() for line in text.splitlines() if line.strip()] or list(_DEFAULT_FUN_FACTS)


def _require_setup_application():
    """Reuse the one desktop QApplication; never start a GUI from a worker."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Setup dialogs must run on the main GUI thread")
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance()
    if application is None:
        from utils.gui import ensure_management_ui_thread
        ensure_management_ui_thread()
        application = QApplication.instance()
    if not isinstance(application, QApplication) or application.thread() != QThread.currentThread():
        raise RuntimeError("Setup dialogs require the desktop QApplication owner")
    return application


def _run_setup_on_gui(callback) -> bool:
    """Let a transcription worker request setup without owning a GUI loop."""
    if threading.current_thread() is threading.main_thread():
        return bool(callback())
    from utils.system import enqueue_management_task
    started = threading.Event()
    completed = threading.Event()
    expired = threading.Event()
    result = [False]

    def run():
        if expired.is_set():
            return
        started.set()
        try:
            result[0] = bool(callback())
        except Exception:
            logger.exception("Failed to complete requested Qt setup")
        finally:
            completed.set()

    enqueue_management_task(run)
    # Fail closed if the desktop has no event dispatcher. Once its modal setup
    # opens, the worker waits for the user's decision/download while Qt remains
    # responsive. The worker owns no GUI objects and does no event pumping.
    if not started.wait(5):
        expired.set()
        return False
    completed.wait()
    return result[0]


class WelcomeWindow:
    """Responsive Qt setup progress using the existing download process/queue.

    Qt imports are lazy so version, service and headless download paths do not
    need a display. The modal dialog shares QApplication's event dispatcher;
    it never creates a Tk root or quits the desktop application.
    """

    def __init__(self, model_name: str, progress_queue: MPQueue, process: Process):
        application = _require_setup_application()
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QDialog, QLabel, QProgressBar, QPushButton, QVBoxLayout

        self.model_name = model_name
        self._progress_label = (model_name or "Whisper model").strip()
        self.progress_queue = progress_queue
        self.process = process
        self.result: Optional[str] = None
        self.error_message: Optional[str] = None
        self._closing = False
        self._cancel_requested = False
        self._worker_exit_seen_at: Optional[float] = None
        self._fact_index = 0
        self._facts = _load_fun_facts()
        owner = self

        class SetupDialog(QDialog):
            def reject(self):
                owner.request_cancel()

            def closeEvent(self, event):
                owner.request_cancel()
                event.ignore()

        self.dialog = SetupDialog(application.activeWindow())
        self.dialog.setWindowTitle("CtrlSpeak Setup")
        self.dialog.setWindowIcon(QIcon(str(app_icon_path())))
        self.dialog.setWindowModality(Qt.ApplicationModal)
        self.dialog.setMinimumWidth(400)
        self.dialog.resize(540, 280)
        self.dialog.setStyleSheet(
            "QDialog { background: #f2f5ff; color: #172550; }"
            "QLabel { color: #172550; }"
            "QProgressBar { border: 1px solid #cad5f1; border-radius: 6px; "
            "background: white; min-height: 18px; text-align: center; }"
            "QProgressBar::chunk { background: #2466ed; border-radius: 5px; }"
            "QPushButton { padding: 9px 18px; background: white; color: #172550; "
            "border: 1px solid #9eafd5; border-radius: 8px; }"
            "QPushButton:focus { border: 2px solid #2466ed; }"
        )
        layout = QVBoxLayout(self.dialog)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(15)
        heading = QLabel(f"Preparing {self._progress_label}")
        heading.setTextFormat(Qt.PlainText)
        heading.setWordWrap(True)
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)
        self.status_label = QLabel("Starting download…")
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setAccessibleName("Download status")
        layout.addWidget(self.status_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setAccessibleName("Download progress")
        layout.addWidget(self.progress)
        self.tip_label = QLabel(self._facts[0])
        self.tip_label.setTextFormat(Qt.PlainText)
        self.tip_label.setWordWrap(True)
        self.tip_label.setStyleSheet("color: #4d5d80;")
        layout.addWidget(self.tip_label)
        self.cancel_button = QPushButton("Cancel download")
        self.cancel_button.clicked.connect(self.request_cancel)
        layout.addWidget(self.cancel_button, alignment=Qt.AlignRight)
        self._poll_timer = QTimer(self.dialog)
        self._poll_timer.setInterval(100)
        self._poll_timer.timeout.connect(self._poll_queue)
        self._tip_timer = QTimer(self.dialog)
        self._tip_timer.setInterval(_FUN_FACT_ROTATION_MS)
        self._tip_timer.timeout.connect(self._advance_tip)

    def _advance_tip(self) -> None:
        self._fact_index = (self._fact_index + 1) % len(self._facts)
        self.tip_label.setText(self._facts[self._fact_index])

    def request_cancel(self) -> None:
        if self._closing or self._cancel_requested:
            return
        self._cancel_requested = True
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling download…")
        if self.process.is_alive():
            try:
                self.process.terminate()
            except Exception:
                logger.exception("Failed to terminate setup download process")
        self.result = "cancelled"
        self._finalize()

    def _poll_queue(self) -> None:
        if self._closing:
            return
        # Bound work per tick so a fast download cannot starve Qt input/timers.
        queue_drained = False
        for _ in range(128):
            try:
                message = self.progress_queue.get_nowait()
            except Empty:
                queue_drained = True
                break
            except (EOFError, OSError):
                self.result = "error"
                self.error_message = "The download progress channel closed. Please try again."
                break
            if not message:
                continue
            kind = message[0]
            if kind == "stage":
                self.status_label.setText(str(message[1]))
            elif kind == "progress":
                try:
                    current, total = max(0, int(message[1])), max(0, int(message[2]))
                    current_mb = current / (1024 * 1024)
                    if total:
                        percent = max(0, min(99, int(current * 100 / total)))
                        self.progress.setRange(0, 100)
                        self.progress.setValue(percent)
                        self.status_label.setText(
                            f"Downloading {self._progress_label}: "
                            f"{current_mb:.1f} / {total / (1024 * 1024):.1f} MiB ({percent}%)"
                        )
                    else:
                        self.progress.setRange(0, 0)
                        self.status_label.setText(
                            f"Downloading {self._progress_label}: {current_mb:.1f} MiB"
                        )
                except (TypeError, ValueError, OverflowError):
                    logger.warning("Ignored invalid setup progress values")
            elif kind == "error":
                self.result = "error"
                self.error_message = f"CtrlSpeak could not download {self._progress_label}. See the log and try again."
            elif kind == "done":
                self.result = "success"
            elif kind == "cancelled":
                self.result = "cancelled"
            if self.result is not None:
                break
        if queue_drained:
            self._resolve_process_exit()
        if self.result is not None:
            self._finalize()

    def _resolve_process_exit(self) -> None:
        if self.result is not None or self.process.is_alive() or self.process.exitcode is None:
            return
        # The multiprocessing feeder can deliver the final message just after
        # process exit. Require its explicit terminal marker, not exit code 0:
        # download workers report caught failures through the queue.
        if self._worker_exit_seen_at is None:
            self._worker_exit_seen_at = time.monotonic()
            return
        if time.monotonic() - self._worker_exit_seen_at < 0.5:
            return
        self.result = "error"
        self.error_message = f"The download of {self._progress_label} stopped before completion. Please try again."

    def _finalize(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._poll_timer.stop()
        self._tip_timer.stop()
        self.dialog.accept()

    def run(self) -> Tuple[str, Optional[str]]:
        self._poll_timer.start()
        self._tip_timer.start()
        try:
            self.dialog.exec()
        finally:
            self._poll_timer.stop()
            self._tip_timer.stop()
            self.dialog.deleteLater()
        return self.result or "cancelled", self.error_message


def _run_download_with_gui(label: str, target, *worker_args) -> Tuple[str, Optional[str]]:
    """Run one existing downloader off-thread, with bounded process cleanup."""
    try:
        _require_setup_application()
    except Exception:
        logger.exception("Cannot show Qt setup download dialog")
        return "error", "Open CtrlSpeak on a desktop to download these files."
    if not _setup_download_lock.acquire(blocking=False):
        return "error", "Another setup download is already running."
    progress_queue = None
    process = None
    status, error = "error", "The download could not start. Please try again."
    try:
        progress_queue = MPQueue()
        process = Process(target=target, args=(*worker_args, progress_queue))
        process.daemon = True
        process.start()
        window = WelcomeWindow(label, progress_queue, process)
        status, error = window.run()
    except Exception:
        logger.exception("Qt setup download failed")
    finally:
        if process is not None and process.pid is not None:
            process.join(timeout=1.0)
            if process.is_alive():
                try:
                    process.terminate()
                    process.join(timeout=0.5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=0.5)
                except Exception:
                    logger.exception("Failed to stop setup download process")
                if process.is_alive():
                    status, error = "error", "The download has not stopped. Restart CtrlSpeak before trying again."
        if progress_queue is not None:
            try:
                progress_queue.cancel_join_thread()
                progress_queue.close()
            except Exception:
                logger.exception("Failed to close setup progress queue")
        _setup_download_lock.release()
    return status, error


def _model_download_worker(model_name: str, queue: MPQueue) -> None:
    def _put(payload: Tuple[str, ...]) -> None:
        try:
            queue.put_nowait(payload)
        except Exception:
            pass

    try:
        repo_id = _model_repo_id(model_name)
        trace_model_download_step(
            "download_model_with_gui.worker: prepared repo id",
            "announce stage and ensure directory",
        )
        _put(("stage", f"Preparing download from Hugging Face ({repo_id})"))
        store_path = model_store_path_for(model_name)
        store_path.mkdir(parents=True, exist_ok=True)

        api = HfApi()
        try:
            info = api.model_info(repo_id)
            siblings = info.siblings or []
            file_entries = [(s.rfilename, getattr(s, "size", None)) for s in siblings]
        except Exception:
            trace_model_download_step(
                "download_model_with_gui.worker: model_info failed",
                "fallback to known file list",
            )
            logger.exception("Failed to fetch model metadata; falling back to default file list")
            file_entries = [
                ("config.json", None),
                ("README.md", None),
                ("tokenizer.json", None),
                ("vocabulary.txt", None),
                ("model.bin", None),
            ]

        preferred_order = {
            "model.bin": -5,
            "tokenizer.json": -4,
            "vocabulary.txt": -3,
            "config.json": -2,
            "README.md": -1,
            ".gitattributes": 0,
        }
        file_entries = sorted(
            file_entries,
            key=lambda item: (preferred_order.get(Path(item[0]).name, 1), item[0]),
        )
        overall_total = 0
        downloaded = 0

        session = requests.Session()
        session.headers.setdefault("User-Agent", f"CtrlSpeak/{APP_VERSION}")
        CHUNK_SIZE = 1 << 18  # 256 KiB
        try:
            for index, (rel_path, _size_hint) in enumerate(file_entries, start=1):
                if not rel_path:
                    continue
                trace_model_download_step(
                    f"download_model_with_gui.worker: downloading {rel_path}",
                    "stream file contents",
                )
                _put(("stage", f"Downloading {rel_path} ({index}/{len(file_entries)})"))
                target_path = store_path / rel_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = target_path.with_suffix(target_path.suffix + ".part")
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass

                url = hf_hub_url(repo_id, filename=rel_path)
                with session.get(url, stream=True, timeout=(10, 90)) as response:
                    response.raise_for_status()
                    content_length = response.headers.get("Content-Length")
                    file_total = int(content_length) if content_length and content_length.isdigit() else 0
                    if file_total > 0:
                        overall_total += file_total
                    with open(temp_path, "wb") as handle:
                        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            downloaded += len(chunk)
                            if overall_total > 0:
                                _put(("progress", downloaded, overall_total))
                            else:
                                _put(("progress", downloaded, 0))
                temp_path.replace(target_path)
        finally:
            session.close()
    except Exception as exc:
        logger.exception("Model download failed")
        trace_model_download_step(
            "download_model_with_gui.worker: download flow raised exception",
            "report error to user",
        )
        _put(("error", f"Model download failed: {exc}"))
        return

    trace_model_download_step(
        "download_model_with_gui.worker: download complete",
        "signal stage completion",
    )
    _put(("stage", "Download complete. Verifying files..."))
    _put(("done",))


def _prompt_for_model_install(model_name: str, *, auto_accept: bool = False) -> bool:
    """Request user confirmation before downloading a Whisper model."""

    prompt = (
        f"CtrlSpeak needs to download the Whisper speech model '{model_name}' (~GBs). "
        "Do you want to start the download now?"
    )

    if auto_accept:
        logger.info("Auto-approving Whisper model download prompt for '%s'", model_name)
        trace_model_download_step(
            "_prompt_for_model_install: auto-accept triggered",
            "proceed to download",
        )
        return True

    try:
        application = _require_setup_application()
        from PySide6.QtWidgets import QMessageBox
        selected = QMessageBox.question(
            application.activeWindow(), "CtrlSpeak Setup", prompt,
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        accepted = selected == QMessageBox.Yes
    except Exception:
        # A missing GUI is not consent to a large download. Unattended callers
        # retain the explicit headless/auto-accept paths above.
        logger.exception("Failed to display Qt model installation prompt")
        return False
    trace_model_download_step(
        "_prompt_for_model_install: user selection processed", "return result",
    )
    return accepted




def download_model_with_gui(
    model_short: Optional[str] = None,
    *,
    block_during_download: bool = False,
) -> bool:
    """Keep the existing synchronous API while Qt services the setup dialog.

    Network/file work remains in a separate process. ``block_during_download``
    remains accepted for existing callers; setup is always modal and cancellable.
    """
    model_name = (model_short or get_current_model_name()).strip()
    trace_model_download_step("download_model_with_gui: start", "spawn worker process")
    status, error_message = _run_download_with_gui(
        f"Whisper model ({model_name})", _model_download_worker, model_name,
    )
    trace_model_download_step(f"download_model_with_gui: {status}", "return result")
    if status != "success" and error_message:
        notify(error_message)
    return status == "success"


# ---------------- Transcriber ----------------
model_lock = threading.Lock()
whisper_model: Optional[WhisperModelType] = None
warned_cuda_unavailable = False
_missing_model_notified: Set[str] = set()


def ensure_model_ready_for_local_server() -> bool:
    """Ensure a Whisper model is available and activated for local server mode."""

    trace_model_download_step(
        "ensure_model_ready_for_local_server: requested",
        "check in-memory model",
    )
    with model_lock:
        if whisper_model is not None:
            trace_model_download_step(
                "ensure_model_ready_for_local_server: model already loaded",
                "return True",
            )
            return True

    trace_model_download_step(
        "ensure_model_ready_for_local_server: loading from disk",
        "call _ensure_model_files",
    )
    return _ensure_model_files(interactive=True)


def _force_cpu_env() -> None:
    """
    Make absolutely sure CUDA paths/devices are ignored when we want CPU.
    Safe to call multiple times.
    """
    # Hide all CUDA devices from child libs
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Common ctranslate2 toggles (harmless if unknown):
    os.environ["CT2_FORCE_CPU"] = "1"
    os.environ["CT2_USE_CUDA"] = "0"


def unload_transcriber() -> None:
    """
    Explicitly unload the in-memory model so a different device/model can be loaded.
    Guarded by model_lock and followed by GC to release native memory.
    """
    global whisper_model
    with model_lock:
        if whisper_model is not None:
            try:
                del whisper_model
            except Exception:
                logger.exception("Failed to delete whisper model instance")
            whisper_model = None
    # Encourage fast cleanup for large model memory and CUDA contexts
    try:
        import gc
        gc.collect()
    except Exception:
        logger.exception("Garbage collection after unloading model failed")
    # tiny delay helps native libs tear down cleanly before re-init
    time.sleep(0.15)



def _ensure_model_files(interactive: bool = True) -> bool:
    """Ensure the selected model snapshot exists locally."""

    trace_model_download_step(
        "_ensure_model_files: entry",
        "determine installed path",
    )
    name = get_current_model_name()

    candidates = list(_iter_model_candidate_paths(name))
    installed_path = next((path for path in candidates if model_files_present(path)), None)

    with settings_lock:
        auto_install_complete = bool(settings.get("model_auto_install_complete"))

    if installed_path is not None:
        trace_model_download_step(
            "_ensure_model_files: files already installed",
            "update auto_install flag if needed",
        )
        if not auto_install_complete:
            with settings_lock:
                settings["model_auto_install_complete"] = True
            save_settings()
        return True

    if auto_install_complete:
        trace_model_download_step(
            "_ensure_model_files: auto-install flag reset",
            "prompt or auto-accept install",
        )
        with settings_lock:
            settings["model_auto_install_complete"] = False
        save_settings()
        auto_install_complete = False

    if not interactive:
        trace_model_download_step(
            "_ensure_model_files: non-interactive missing model",
            "notify user about missing model",
        )
        if name not in _missing_model_notified:
            notify(
                (
                    f"The Whisper model '{name}' is not installed. "
                    "Right-click the CtrlSpeak tray icon and choose 'Open control centre' "
                    "to download it."
                )
            )
            _missing_model_notified.add(name)
        return False

    auto_install = not auto_install_complete

    trace_model_download_step(
        "_ensure_model_files: prompting for install",
        "download model" if auto_install else "await user confirmation",
    )
    if not _prompt_for_model_install(name, auto_accept=auto_install):
        trace_model_download_step(
            "_ensure_model_files: user declined install",
            "notify cancellation",
        )
        if not auto_install:
            notify(
                "CtrlSpeak cannot transcribe without the Whisper model. You can install it next time you start the app."
            )
        return False

    block_download = whisper_model is None
    trace_model_download_step(
        "_ensure_model_files: initiating download",
        "wait for download to finish",
    )
    if not download_model_with_gui(
        name,
        block_during_download=block_download,
    ):
        trace_model_download_step(
            "_ensure_model_files: download returned failure",
            "notify user about failure",
        )
        notify("The Whisper model was not installed. Try again later or check your internet connection.")
        return False

    trace_model_download_step(
        "_ensure_model_files: verifying downloaded files",
        "mark install complete if files exist",
    )

    if model_files_present(model_store_path_for(name)):
        trace_model_download_step(
            "_ensure_model_files: verification succeeded",
            "set auto-install flag and return True",
        )
        with settings_lock:
            settings["model_auto_install_complete"] = True
        save_settings()
        return True

    trace_model_download_step(
        "_ensure_model_files: verification failed",
        "notify user about missing files",
    )
    notify("Model download completed, but the files were not found. Please try again.")
    return False


def ensure_initial_model_installation() -> bool:
    """Ensure the default Whisper model is installed so CtrlSpeak is immediately usable."""

    with settings_lock:
        auto_install_needed = not bool(settings.get("model_auto_install_complete"))

    if not auto_install_needed:
        trace_model_download_step(
            "ensure_initial_model_installation: already complete",
            "return True",
        )
        return True

    trace_model_download_step(
        "ensure_initial_model_installation: beginning auto install",
        "call _ensure_model_files",
    )
    set_current_model_name(DEFAULT_MODEL_NAME)
    return _ensure_model_files(interactive=True)


def resolve_device() -> str:
    if CLIENT_ONLY_BUILD:
        return "cpu"

    preference = get_device_preference()
    if preference == "cuda" and cuda_runtime_ready(quiet=True):
        return "cuda"

    return "cpu"


def resolve_compute_type(device: str) -> str:
    if COMPUTE_TYPE_OVERRIDE:
        return COMPUTE_TYPE_OVERRIDE
    if device == "cuda":
        return "float16"
    if device == "cpu":
        return "int8"
    return "int8_float16"


def initialize_transcriber(
    force: bool = False,
    allow_client: bool = False,
    preferred_device: Optional[str] = None,
    interactive: bool = True,
) -> Optional[WhisperModelType]:
    """Load the configured Whisper model into memory if it is not already active."""

    global whisper_model, warned_cuda_unavailable

    trace_model_download_step(
        "initialize_transcriber: entry",
        "check cached whisper model",
    )
    with model_lock:
        if whisper_model is not None and not force:
            trace_model_download_step(
                "initialize_transcriber: model already loaded",
                "return existing instance",
            )
            play_model_ready_sound_once()
            return whisper_model

        with settings_lock:
            mode = settings.get("mode")
        trace_model_download_step(
            "initialize_transcriber: mode resolved",
            "ensure local server if allowed",
        )
        if not allow_client and mode != "client_server":
            trace_model_download_step(
                "initialize_transcriber: not in server mode",
                "return None",
            )
            return None

        if not _ensure_model_files(interactive=interactive):
            trace_model_download_step(
                "initialize_transcriber: model files missing",
                "abort load",
            )
            return None

        device = preferred_device or resolve_device()
        trace_model_download_step(
            "initialize_transcriber: device resolved",
            "notify if cpu fallback needed",
        )
        if (
            device == "cpu"
            and get_device_preference() == "cuda"
            and not warned_cuda_unavailable
            and preferred_device is None
        ):
            logger.info("CUDA runtime not available; continuing on CPU.")
            warned_cuda_unavailable = True

        compute_type = resolve_compute_type(device)
        model_name = get_current_model_name()
        model_path = model_store_path_for(model_name)
        trace_model_download_step(
            "initialize_transcriber: starting WhisperModel load",
            "construct WhisperModel instance",
        )

        if device == "cpu":
            _force_cpu_env()

        model_cls = _get_whisper_model_class()

        try:
            whisper_model = model_cls(
                str(model_path),
                device=device,
                compute_type=compute_type,
            )
        except Exception:
            logger.exception("Failed to load Whisper model on %s", device)
            trace_model_download_step(
                "initialize_transcriber: WhisperModel raised exception",
                "attempt cpu fallback" if device != "cpu" else "notify failure",
            )
            if device != "cpu":
                try:
                    whisper_model = model_cls(
                        str(model_path),
                        device="cpu",
                        compute_type="int8",
                    )
                except Exception:
                    logger.exception("CPU fallback model load failed")
                    notify(
                        "Unable to initialize the transcription model. Please check your installation and try again."
                    )
                    whisper_model = None
                    return None
                else:
                    logger.info("CUDA runtime not available; using CPU fallback.")
                    warned_cuda_unavailable = True
                    trace_model_download_step(
                        "initialize_transcriber: cpu fallback succeeded",
                        "return fallback model",
                    )
                    play_model_ready_sound_once()
                    return whisper_model

            notify("Unable to initialize the transcription model. Please check your installation and try again.")
            whisper_model = None
            trace_model_download_step(
                "initialize_transcriber: load failed",
                "return None",
            )
            return None

        trace_model_download_step(
            "initialize_transcriber: load succeeded",
            "return whisper model",
        )
        play_model_ready_sound_once()
        return whisper_model

# ---------------- Transcription API ----------------
def collect_text_from_segments(segments) -> str:
    def _normalize_piece(text: str) -> str:
        cleaned = text.strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = re.sub(r"[\"'“”‘’]+$", "", cleaned)
        cleaned = re.sub(r"[\\s\\.,!?;:]+$", "", cleaned)
        return cleaned

    pieces = []
    for s in segments:
        t = s.text.strip()
        if t:
            pieces.append(t)
    while len(pieces) >= 2:
        if _normalize_piece(pieces[-1]) == _normalize_piece(pieces[-2]):
            pieces.pop()
            continue
        break
    return " ".join(pieces)


def _detect_spoken_language(model: Any, audio_path: Path) -> str | None:
    """Run faster-whisper's lightweight language detector before restricted decode."""
    try:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(audio_path))
        detected, _probability, _all_probabilities = model.detect_language(
            audio=audio,
            vad_filter=True,
        )
        return str(detected).strip().casefold() or None
    except Exception:
        logger.warning(
            "Language detection failed before restricted transcription; using the configured fallback",
            exc_info=True,
        )
        return None


def _split_wav_into_chunks(
    path: Path,
    max_seconds: float = 50.0,
    overlap_seconds: float = 5.0,
) -> List[Path]:
    try:
        with wave.open(str(path), "rb") as wf:
            nframes = wf.getnframes()
            framerate = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()

            if framerate <= 0:
                return [path]

            total_seconds = nframes / float(framerate)
            if total_seconds <= max_seconds * 1.05:
                return [path]

            chunk_frames = int(max_seconds * framerate)
            overlap_frames = int(overlap_seconds * framerate)
            step = max(chunk_frames - overlap_frames, chunk_frames)

            chunk_paths: List[Path] = []
            start = 0
            while start < nframes:
                wf.setpos(start)
                frames = wf.readframes(min(chunk_frames, nframes - start))
                if not frames:
                    break
                out_path = get_temp_dir() / f"recording-chunk-{uuid.uuid4().hex}.wav"
                with wave.open(str(out_path), "wb") as out_wf:
                    out_wf.setnchannels(channels)
                    out_wf.setsampwidth(sampwidth)
                    out_wf.setframerate(framerate)
                    out_wf.writeframes(frames)
                chunk_paths.append(out_path)
                start += step
            return chunk_paths or [path]
    except Exception:
        return [path]


def transcribe_local(file_path: str, play_feedback: bool = True, allow_client: bool = False, preferred_device: Optional[str] = None) -> Optional[str]:
    from utils.system import ServerInfo  # local import to avoid cycles
    from utils import system as _sysmod

    model = initialize_transcriber(allow_client=allow_client, preferred_device=preferred_device)
    if model is None:
        return None
    if play_feedback:
        start_processing_feedback()
    from utils.transcription_backend import get_runtime_backend_config

    allowed_languages = get_runtime_backend_config().allowed_output_languages
    source_path = Path(file_path)
    detected_language = None
    if len(allowed_languages) > 1:
        detected_language = _detect_spoken_language(model, source_path)
    selected_language = choose_allowed_language(allowed_languages, detected_language)
    decode_kwargs: dict[str, Any] = dict(
        beam_size=5,
        vad_filter=True,
        temperature=0.2,
        task="transcribe",
        condition_on_previous_text=False,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    )
    if selected_language:
        decode_kwargs["language"] = selected_language
    chunk_paths: List[Path] = []
    try:
        chunk_paths = _split_wav_into_chunks(source_path)
        text_parts: List[str] = []
        for chunk_path in chunk_paths:
            segments, info = model.transcribe(str(chunk_path), **decode_kwargs)
            reported_language = str(getattr(info, "language", "") or "").strip().casefold()
            if allowed_languages and reported_language not in allowed_languages:
                raise RuntimeError(
                    "Whisper returned a language outside the configured output-language allowlist"
                )
            chunk_text = collect_text_from_segments(segments)
            if chunk_text:
                text_parts.append(chunk_text)
        text = " ".join(text_parts).strip()
        if text:
            with settings_lock:
                port = int(settings.get("server_port", 65432))
            if allow_client and preferred_device == "cpu":
                server = ServerInfo(host="local-cpu", port=-1, last_seen=time.time())
            else:
                server = ServerInfo(host="local", port=port, last_seen=time.time())
            try:
                apply_last_connected = getattr(_sysmod, "_apply_last_connected", None)
                if callable(apply_last_connected):
                    apply_last_connected(server)
                else:
                    _sysmod.last_connected_server = server
                    _sysmod.schedule_management_refresh()
            except Exception:
                _sysmod.last_connected_server = server
                try:
                    _sysmod.schedule_management_refresh()
                except Exception:
                    pass
        return text or None
    except Exception as exc:
        notify_error("Transcription failed", format_exception_details(exc))
        return None
    finally:
        if chunk_paths:
            source_path = Path(file_path)
            for chunk_path in chunk_paths:
                if chunk_path != source_path and chunk_path.exists():
                    try:
                        chunk_path.unlink(missing_ok=True)
                    except Exception:
                        logger.exception("Failed to remove temp chunk %s", chunk_path)


def handle_missing_server(file_path: str, play_feedback: bool) -> Optional[str]:
    from utils.system import notify, start_server
    if CLIENT_ONLY_BUILD:
        notify("No CtrlSpeak server found. Using local CPU transcription.")
        return transcribe_local(file_path, play_feedback=play_feedback, allow_client=True, preferred_device="cpu")
    def request_local_server():
        application = _require_setup_application()
        from PySide6.QtWidgets import QMessageBox
        selected = QMessageBox.question(
            application.activeWindow(), "CtrlSpeak",
            "CtrlSpeak cannot reach a server on this network.\n\n"
            "Enable the server on this computer? Missing speech model files will be downloaded.",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        return selected == QMessageBox.Yes and _ensure_model_files(interactive=True)

    try:
        approved = _run_setup_on_gui(request_local_server)
    except Exception:
        logger.exception("Failed to prompt for enabling the local server")
        approved = False
    if not approved:
        notify("No CtrlSpeak server is available, and the recording was not transcribed.")
        return None
    with settings_lock:
        settings["mode"] = "client_server"
    save_settings()
    model = initialize_transcriber(force=True, interactive=False)
    if model is None:
        return None
    start_server()
    return transcribe_local(file_path, play_feedback=play_feedback)


def transcribe_remote(file_path: str, play_feedback: bool = True) -> Optional[str]:
    server = get_best_server()
    if server is None:
        return handle_missing_server(file_path, play_feedback=play_feedback)
    if play_feedback:
        start_processing_feedback()
    conn = None
    import http.client
    try:
        with open(file_path, "rb") as handle:
            data = handle.read()
        conn = http.client.HTTPConnection(server.host, server.port, timeout=180)
        headers = {"Content-Type": "audio/wav", "Content-Length": str(len(data))}
        conn.request("POST", "/transcribe", body=data, headers=headers)
        response = conn.getresponse(); payload = response.read()
        if response.status != 200:
            snippet = payload[:400].decode("utf-8", errors="replace")
            detail = f"Server {server.host}:{server.port} responded with HTTP {response.status} {response.reason}\n{snippet}"
            notify_error("Remote server error", detail)
            return None
        try:
            data_json = json.loads(payload.decode("utf-8"))
        except json.JSONDecodeError as exc:
            notify_error("Remote response parsing failed", format_exception_details(exc))
            return None
        return data_json.get("text")
    except Exception as exc:
        notify_error("Remote transcription failed", format_exception_details(exc))
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                logger.exception("Failed to close HTTP connection after remote transcription")


def _transcribe_bundled_audio(file_path: str, play_feedback: bool = True) -> Optional[str]:
    with settings_lock:
        mode = settings.get("mode")
    if mode == "client_server":
        return transcribe_local(file_path, play_feedback=play_feedback)
    elif mode == "client":
        return transcribe_remote(file_path, play_feedback=play_feedback)
    else:
        notify("CtrlSpeak mode is not configured. Restart the application.")
        return None


def transcribe_audio_result(file_path: str, play_feedback: bool = True):
    """Return text plus API audit metadata when available."""
    from utils.transcription_backend import get_runtime_backend_config, transcribe_selected

    config = get_runtime_backend_config()
    return transcribe_selected(
        Path(file_path),
        config=config,
        bundled_transcriber=lambda path: _transcribe_bundled_audio(str(path), play_feedback=play_feedback),
    )


def transcribe_audio(file_path: str, play_feedback: bool = True) -> Optional[str]:
    result = transcribe_audio_result(file_path, play_feedback=play_feedback)
    return result.text if result else None
