"""Local deploy helpers for the already-downloaded U1.6 weights.

This module is a local addition (not part of the official upstream layout).
It only stores default filesystem paths and LoRA file resolution so the
example CLI scripts and ``examples/serving/server.py`` can share them.

Override the directories with ``SENSENOVA_U1_MODEL_PATH`` / ``SENSENOVA_U1_LORA_PATH``.
Official ``--lora_path`` is a single ``.safetensors`` file. The path below is
the U1.6 LoRA *directory* (4-step, 8-step, and ComfyUI adapters). A directory
is therefore treated as a search root and is not auto-merged into the base
model unless a specific file or ``lora_name`` is given.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL_PATH = os.environ.get(
    "SENSENOVA_U1_MODEL_PATH",
    "/data/models/SenseNova-U1.6-8B-MoT",
)
DEFAULT_LORA_PATH = os.environ.get(
    "SENSENOVA_U1_LORA_PATH",
    "/data/models/SenseNova-U1.6-8B-MoT-LoRAs",
)

# Official Python (non-ComfyUI) adapters in SenseNova-U1.6-8B-MoT-LoRAs.
PREFERRED_LORA_FILES = (
    "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors",
    "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors",
)

_SKIP_LORA_VALUES = {"", "-", "none", "null", "None"}


def list_python_lora_files(lora_path: str | Path) -> list[Path]:
    """List usable Python LoRA adapters under ``lora_path``.

    ComfyUI-named files are omitted unless they are the only matches, because
    the official ``load_and_merge_lora_weight_from_safetensors`` path is the
    Python adapter format.
    """
    path = Path(lora_path).expanduser()
    if path.is_file() and path.suffix == ".safetensors":
        return [path]
    if not path.is_dir():
        return []
    files = sorted(p for p in path.glob("*.safetensors") if p.is_file())
    python_files = [p for p in files if "comfyui" not in p.name.lower()]
    return python_files or files


def select_lora_file(directory: str | Path, name: str) -> Path:
    """Resolve ``name`` to a single ``.safetensors`` file in ``directory``."""
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"LoRA directory not found: {directory}")

    direct = Path(name).expanduser()
    if direct.is_file():
        return direct
    candidate = directory / name
    if candidate.is_file():
        return candidate
    if not name.endswith(".safetensors"):
        candidate = directory / f"{name}.safetensors"
        if candidate.is_file():
            return candidate

    files = list(directory.glob("*.safetensors"))
    if "comfyui" not in name.lower():
        preferred = [p for p in files if "comfyui" not in p.name.lower()]
        files = preferred or files
    lowered = name.lower()
    matches = [p for p in files if lowered in p.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        available = ", ".join(p.name for p in list_python_lora_files(directory)) or "(none)"
        raise FileNotFoundError(f"No LoRA matching {name!r} in {directory}. Available: {available}")
    names = ", ".join(p.name for p in matches)
    raise FileNotFoundError(f"LoRA name {name!r} is ambiguous in {directory}: {names}")


def resolve_lora_weight_path(
    lora_path: str | None,
    lora_name: str | None = None,
    *,
    missing_default_ok: bool = True,
) -> str | None:
    """Return a single LoRA file path, or ``None`` to run the base model.

    A directory without ``lora_name`` is not auto-loaded: merging the wrong
    Turbo adapter (or every adapter) would change quality and step counts.
    """
    if lora_path is None or str(lora_path).strip() in _SKIP_LORA_VALUES:
        return None

    path = Path(lora_path).expanduser()
    if path.is_file():
        return str(path.resolve())
    if not path.exists():
        if missing_default_ok and str(path) == str(Path(DEFAULT_LORA_PATH).expanduser()):
            print(f"[lora] default path not found: {path}; continuing without LoRA.")
            return None
        raise FileNotFoundError(f"LoRA path not found: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"LoRA path is neither a file nor a directory: {path}")

    if lora_name and str(lora_name).strip() not in _SKIP_LORA_VALUES:
        return str(select_lora_file(path, lora_name).resolve())

    available = ", ".join(p.name for p in list_python_lora_files(path)) or "(none)"
    print(
        f"[lora] {path} is a LoRA directory and was not auto-merged. "
        f"Available Python adapters: {available}. "
        "Pass a .safetensors file to --lora_path, or --lora_name 8step / 4step on the server."
    )
    return None


def inferred_turbo_steps(lora_file: str | None) -> int | None:
    """Default ``num_steps`` when a 4-step or 8-step Turbo LoRA is loaded."""
    if not lora_file:
        return None
    name = Path(lora_file).name.lower()
    if "4step" in name or "4-step" in name:
        return 4
    if "8step" in name or "8-step" in name:
        return 8
    return None
