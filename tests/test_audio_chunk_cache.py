from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from joe.audio_chunk_cache import AudioChunkCache, build_audio_chunk_cache_context


def _write_wav(path, value: float = 0.1) -> None:
    sf.write(path, np.full(1600, value, dtype=np.float32), 16_000)


def test_cache_reuses_previous_wav_for_same_text_and_context(tmp_path):
    cache = AudioChunkCache(tmp_path / "cache")
    context = build_audio_chunk_cache_context(
        backend="local",
        language="portuguese",
        model_variant="portuguese_24l",
        voice_path=None,
        settings={"device": "cuda", "quantization": False},
    )
    first_key = cache.key_for("Olá, mundo.", context)
    second_key = cache.key_for("Olá, mundo.", context)
    generated = tmp_path / "generated.wav"
    reused = tmp_path / "reused.wav"
    _write_wav(generated)

    assert first_key == second_key
    assert cache.get(first_key, reused) is False
    assert cache.store(first_key, generated) is True
    # A fresh cache instance sees the same on-disk entry across workers/sessions.
    assert AudioChunkCache(tmp_path / "cache").get(second_key, reused) is True
    assert reused.read_bytes() == generated.read_bytes()


def test_cache_key_separates_text_voice_model_backend_and_settings(tmp_path):
    base = build_audio_chunk_cache_context(
        backend="local",
        language="portuguese",
        model_variant="portuguese_24l",
        voice_path=None,
        settings={"device": "cpu"},
    )
    voice_file = tmp_path / "voice.wav"
    voice_file.write_bytes(b"voice file identity")
    other_voice = build_audio_chunk_cache_context(
        backend="local",
        language="portuguese",
        model_variant="portuguese_24l",
        voice_path=voice_file,
        settings={"device": "cpu"},
    )
    other_model = build_audio_chunk_cache_context(
        backend="local",
        language="portuguese",
        model_variant="portuguese",
        voice_path=None,
        settings={"device": "cpu"},
    )
    other_backend = build_audio_chunk_cache_context(
        backend="colab",
        language="portuguese",
        model_variant="portuguese_24l",
        voice_path=None,
        settings={"device": "cpu"},
    )
    other_settings = build_audio_chunk_cache_context(
        backend="local",
        language="portuguese",
        model_variant="portuguese_24l",
        voice_path=None,
        settings={"device": "cuda"},
    )
    cache = AudioChunkCache(tmp_path / "cache")

    assert len({
        cache.key_for("mesmo texto", base),
        cache.key_for("texto diferente", base),
        cache.key_for("mesmo texto", other_voice),
        cache.key_for("mesmo texto", other_model),
        cache.key_for("mesmo texto", other_backend),
        cache.key_for("mesmo texto", other_settings),
    }) == 6


def test_cache_uses_the_trimmed_text_received_by_the_tts_model(tmp_path):
    cache = AudioChunkCache(tmp_path / "cache")
    context = {"language": "portuguese"}

    assert cache.key_for("  Olá  ", context) == cache.key_for("Olá", context)


def test_corrupted_cached_wav_is_ignored_and_removed(tmp_path):
    cache_directory = tmp_path / "cache"
    cache = AudioChunkCache(cache_directory)
    key = cache.key_for("Texto", {"language": "portuguese"})
    cached_file = cache_directory / f"{key}.wav"
    cached_file.parent.mkdir(parents=True)
    cached_file.write_bytes(b"not a wav")
    destination = tmp_path / "destination.wav"

    assert cache.get(key, destination) is False
    assert not cached_file.exists()
    assert not destination.exists()


def test_cache_evicts_oldest_entries_to_stay_within_size_limit(tmp_path):
    source_a = tmp_path / "a.wav"
    source_b = tmp_path / "b.wav"
    _write_wav(source_a, 0.1)
    _write_wav(source_b, 0.2)
    wav_size = source_a.stat().st_size
    cache_directory = tmp_path / "cache"
    cache = AudioChunkCache(cache_directory, max_bytes=wav_size)

    key_a = cache.key_for("first", {})
    key_b = cache.key_for("second", {})
    assert cache.store(key_a, source_a)
    first_entry = cache_directory / f"{key_a}.wav"
    os.utime(first_entry, ns=(1, 1))
    assert cache.store(key_b, source_b)

    assert not first_entry.exists()
    assert (cache_directory / f"{key_b}.wav").exists()



def test_truncated_wav_is_rejected_even_when_its_header_is_present(tmp_path):
    cache = AudioChunkCache(tmp_path / "cache")
    source = tmp_path / "valid.wav"
    _write_wav(source)
    key = cache.key_for("texto", {})
    assert cache.store(key, source)

    cached = tmp_path / "cache" / f"{key}.wav"
    cached.write_bytes(cached.read_bytes()[:-128])
    destination = tmp_path / "destination.wav"

    assert cache.get(key, destination) is False
    assert not cached.exists()
    assert not destination.exists()
