from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication

from joe.playback_preferences import (
    PLAYBACK_RATE_KEY,
    PLAYBACK_VOLUME_KEY,
    SILENCE_KEEP_KEY,
    SILENCE_MINIMUM_KEY,
    SILENCE_THRESHOLD_KEY,
)
from joe.ui.advanced_player import AdvancedAudioPlayer
from joe.ui.clipboard_audio_dialog import ClipboardAudioDialog


_APP = None


def _qapp():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


class _FakeAudioOutput(QObject):
    volumeChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self._volume = 1.0

    def setVolume(self, value: float) -> None:  # noqa: N802
        self._volume = float(value)
        self.volumeChanged.emit(self._volume)

    def volume(self) -> float:
        return self._volume


def _settings(path):
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    settings.clear()
    return settings


def test_advanced_player_persists_and_restores_global_playback_preferences(tmp_path):
    _qapp()
    settings = _settings(tmp_path / "playback.ini")
    settings.setValue(PLAYBACK_RATE_KEY, 1.5)
    settings.setValue(PLAYBACK_VOLUME_KEY, 0.42)
    settings.setValue(SILENCE_THRESHOLD_KEY, -32.0)
    settings.setValue(SILENCE_MINIMUM_KEY, 1.2)
    settings.setValue(SILENCE_KEEP_KEY, 0.25)
    settings.sync()

    player = QMediaPlayer()
    output = _FakeAudioOutput()
    widget = AdvancedAudioPlayer(player, output, settings=settings)

    assert player.playbackRate() == pytest.approx(1.5)
    assert output.volume() == pytest.approx(0.42)
    assert widget.speed_combo.currentData() == 1.5
    assert widget.volume_slider.value() == 42
    assert widget.threshold_spin.value() == -32
    assert widget.minimum_silence_spin.value() == 1.2
    assert widget.keep_silence_spin.value() == 0.25

    widget.speed_combo.setCurrentIndex(widget.speed_combo.findData(1.75))
    widget.volume_slider.setValue(63)
    widget.threshold_spin.setValue(-28)
    widget.minimum_silence_spin.setValue(0.8)
    widget.keep_silence_spin.setValue(0.3)
    settings.sync()

    assert player.playbackRate() == pytest.approx(1.75)
    assert output.volume() == pytest.approx(0.63)
    assert settings.value(PLAYBACK_RATE_KEY, type=float) == 1.75
    assert settings.value(PLAYBACK_VOLUME_KEY, type=float) == pytest.approx(0.63)
    assert settings.value(SILENCE_THRESHOLD_KEY, type=float) == -28
    assert settings.value(SILENCE_MINIMUM_KEY, type=float) == 0.8
    assert settings.value(SILENCE_KEEP_KEY, type=float) == 0.3

    widget.close()

    restored_player = QMediaPlayer()
    restored_output = _FakeAudioOutput()
    restored = AdvancedAudioPlayer(
        restored_player, restored_output, settings=settings
    )
    assert restored_player.playbackRate() == pytest.approx(1.75)
    assert restored_output.volume() == pytest.approx(0.63)
    assert restored.threshold_spin.value() == -28
    assert restored.minimum_silence_spin.value() == 0.8
    assert restored.keep_silence_spin.value() == 0.3
    restored.close()


def test_shortcut_uses_and_persists_the_same_global_playback_rate(tmp_path):
    _qapp()
    settings = _settings(tmp_path / "shortcut-playback.ini")
    settings.setValue(PLAYBACK_RATE_KEY, 1.75)
    settings.sync()
    player = QMediaPlayer()

    dialog = ClipboardAudioDialog(
        player, "", phrases=["Primeira frase."], settings=settings
    )

    assert dialog.speed_combo.currentData() == 1.75
    assert player.playbackRate() == pytest.approx(1.75)

    dialog.speed_combo.setCurrentIndex(dialog.speed_combo.findData(1.25))
    settings.sync()

    assert player.playbackRate() == pytest.approx(1.25)
    assert settings.value(PLAYBACK_RATE_KEY, type=float) == 1.25

    dialog.close()

    # Closing the shortcut must not reset the shared player to 1.0x.
    assert player.playbackRate() == pytest.approx(1.25)
