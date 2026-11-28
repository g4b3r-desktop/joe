from __future__ import annotations

from math import isfinite
from typing import Any

PLAYBACK_RATE_OPTIONS = (0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)

PLAYBACK_RATE_KEY = "player/playback_rate"
PLAYBACK_VOLUME_KEY = "player/volume"
SILENCE_THRESHOLD_KEY = "player/silence_threshold_db"
SILENCE_MINIMUM_KEY = "player/minimum_silence_seconds"
SILENCE_KEEP_KEY = "player/keep_silence_seconds"

DEFAULT_PLAYBACK_RATE = 1.0
DEFAULT_PLAYBACK_VOLUME = 1.0
DEFAULT_SILENCE_OPTIONS = {
    "threshold_db": -40.0,
    "minimum_silence_seconds": 0.5,
    "keep_silence_seconds": 0.15,
}


def _read_float(settings: Any, key: str, default: float) -> float:
    try:
        value = float(settings.value(key, default))
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return value if isfinite(value) else float(default)


def normalize_playback_rate(value: object) -> float:
    try:
        requested = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_PLAYBACK_RATE
    if not isfinite(requested):
        return DEFAULT_PLAYBACK_RATE
    return min(PLAYBACK_RATE_OPTIONS, key=lambda rate: abs(rate - requested))


def load_playback_rate(settings: Any) -> float:
    return normalize_playback_rate(
        _read_float(settings, PLAYBACK_RATE_KEY, DEFAULT_PLAYBACK_RATE)
    )


def load_playback_volume(settings: Any) -> float:
    value = _read_float(settings, PLAYBACK_VOLUME_KEY, DEFAULT_PLAYBACK_VOLUME)
    return min(1.0, max(0.0, value))


def load_silence_options(settings: Any) -> dict[str, float]:
    threshold = _read_float(
        settings, SILENCE_THRESHOLD_KEY, DEFAULT_SILENCE_OPTIONS["threshold_db"]
    )
    minimum = _read_float(
        settings, SILENCE_MINIMUM_KEY,
        DEFAULT_SILENCE_OPTIONS["minimum_silence_seconds"],
    )
    keep = _read_float(
        settings, SILENCE_KEEP_KEY,
        DEFAULT_SILENCE_OPTIONS["keep_silence_seconds"],
    )
    return {
        "threshold_db": min(-10.0, max(-80.0, threshold)),
        "minimum_silence_seconds": min(30.0, max(0.1, minimum)),
        "keep_silence_seconds": min(1.0, max(0.0, keep)),
    }


def save_playback_rate(settings: Any, player: Any, value: object) -> float:
    rate = normalize_playback_rate(value)
    settings.setValue(PLAYBACK_RATE_KEY, rate)
    player.setPlaybackRate(rate)
    return rate


def save_playback_volume(settings: Any, audio_output: Any, value: object) -> float:
    try:
        volume = float(value)
    except (TypeError, ValueError, OverflowError):
        volume = DEFAULT_PLAYBACK_VOLUME
    if not isfinite(volume):
        volume = DEFAULT_PLAYBACK_VOLUME
    volume = min(1.0, max(0.0, volume))
    settings.setValue(PLAYBACK_VOLUME_KEY, volume)
    audio_output.setVolume(volume)
    return volume


def save_silence_options(settings: Any, options: dict[str, float]) -> None:
    settings.setValue(SILENCE_THRESHOLD_KEY, float(options["threshold_db"]))
    settings.setValue(
        SILENCE_MINIMUM_KEY, float(options["minimum_silence_seconds"])
    )
    settings.setValue(SILENCE_KEEP_KEY, float(options["keep_silence_seconds"]))
