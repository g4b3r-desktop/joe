from __future__ import annotations

import os
import sys
from pathlib import Path


def get_project_root() -> Path:
    """Find the source checkout root, falling back to the installed package root."""
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    working_directory = Path.cwd()
    if (working_directory / "pyproject.toml").is_file():
        return working_directory
    return module_path.parents[2]


def is_packaged_application() -> bool:
    """Return whether Joe is running from a frozen/compiled distribution."""
    return (
        os.environ.get("JOE_PACKAGED", "").strip().lower() in {"1", "true", "yes"}
        or bool(getattr(sys, "frozen", False))
        or "__compiled__" in globals()
    )


def default_model_cache_directory(*, home: Path | None = None) -> Path:
    """Return the per-user Hugging Face cache used by packaged Joe builds."""
    home = (home or Path.home()).expanduser()
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_home = Path(xdg_cache_home).expanduser() if xdg_cache_home else home / ".cache"
    return cache_home / "joe-audio-studio" / "huggingface"


def configure_model_cache(
    project_root: str | Path | None = None,
    *,
    cache_directory: str | Path | None = None,
) -> Path:
    """Configure Hugging Face/Pocket TTS caches before importing model libraries.

    Development checkouts retain .models/huggingface. Packaged builds use a
    writable per-user XDG cache. JOE_MODEL_CACHE can override either default.
    """
    if project_root is not None and cache_directory is not None:
        raise ValueError("Informe project_root ou cache_directory, não ambos.")
    if cache_directory is not None:
        cache_root = Path(cache_directory).expanduser().resolve()
    else:
        override = os.environ.get("JOE_MODEL_CACHE", "").strip()
        if override:
            cache_root = Path(override).expanduser().resolve()
        elif is_packaged_application() and project_root is None:
            cache_root = default_model_cache_directory().resolve()
        else:
            root = (
                Path(project_root).expanduser().resolve()
                if project_root is not None
                else get_project_root()
            )
            cache_root = root / ".models" / "huggingface"

    hub_cache = cache_root / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_cache)
    return cache_root
