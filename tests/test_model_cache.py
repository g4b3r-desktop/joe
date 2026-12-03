from __future__ import annotations

import os

import pytest

from joe.model_cache import configure_model_cache


def test_configure_model_cache_uses_explicit_directory(tmp_path, monkeypatch):
    cache_root = tmp_path / ".models" / "huggingface"
    monkeypatch.setenv("HF_HOME", "/old/hf")
    monkeypatch.setenv("HF_HUB_CACHE", "/old/hub")
    configured = configure_model_cache(cache_directory=cache_root)
    assert configured == cache_root.resolve()
    assert (configured / "hub").is_dir()
    assert os.environ["HF_HOME"] == str(configured)
    assert os.environ["HF_HUB_CACHE"] == str(configured / "hub")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(configured / "hub")
    assert os.environ["TRANSFORMERS_CACHE"] == str(configured / "hub")


def test_configure_model_cache_rejects_two_locations(tmp_path):
    with pytest.raises(ValueError, match="project_root ou cache_directory"):
        configure_model_cache(tmp_path, cache_directory=tmp_path / "other")


def test_packaged_cache_uses_xdg_cache_home(tmp_path, monkeypatch):
    from joe import model_cache
    monkeypatch.setenv("JOE_PACKAGED", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("JOE_MODEL_CACHE", raising=False)
    configured = model_cache.configure_model_cache()
    assert configured == tmp_path / "xdg" / "joe-audio-studio" / "huggingface"
    assert (configured / "hub").is_dir()


def test_packaged_cache_falls_back_to_home_cache(tmp_path, monkeypatch):
    from joe import model_cache
    monkeypatch.setenv("JOE_PACKAGED", "true")
    monkeypatch.setattr(model_cache.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("JOE_MODEL_CACHE", raising=False)
    assert model_cache.configure_model_cache() == (
        tmp_path / ".cache" / "joe-audio-studio" / "huggingface"
    )


def test_model_cache_environment_override_wins(tmp_path, monkeypatch):
    from joe import model_cache
    override = tmp_path / "custom-models"
    monkeypatch.setenv("JOE_PACKAGED", "1")
    monkeypatch.setenv("JOE_MODEL_CACHE", str(override))
    assert model_cache.configure_model_cache() == override.resolve()


def test_explicit_project_root_keeps_development_cache_when_packaged(tmp_path, monkeypatch):
    monkeypatch.setenv("JOE_PACKAGED", "1")
    assert configure_model_cache(project_root=tmp_path) == (
        tmp_path / ".models" / "huggingface"
    )
