#!/usr/bin/env python3
"""Side-by-side Pocket TTS benchmark for normal generation vs WAV chunk reuse.

Run from the repository root:
    python scripts/benchmark_chunk_cache_gui.py

This is a standalone diagnostic. It does not modify Joe's application code,
settings, or persistent audio-chunk cache.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QObject, QRunnable, QSettings, QStandardPaths, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QUrl

from joe.audio_chunk_cache import AudioChunkCache, build_audio_chunk_cache_context
from joe.audio_chunks import merge_wav_files, split_text_into_chunks
from joe.pocket_tts_models import default_model_variant, is_model_variant_for_language
from joe.pronunciation_rules import load_pronunciation_rules
from joe.services.pocket_tts import PocketTTSService
from joe.text_normalization import normalize_text_for_tts
from joe.tts_profiles import build_generation_settings
from joe.ui.clipboard_audio_dialog import (
    DEFAULT_CLIPBOARD_DIALOG_APPEARANCE,
    _dialog_stylesheet,
    load_clipboard_dialog_appearance,
)


@dataclass(frozen=True)
class TTSConfig:
    language: str
    model_variant: str
    voice_path: str | None
    device: str
    cpu_threads: int
    quantize: bool
    use_cuda_rope_cache: bool
    sampler_decode_steps: int | None
    temperature: float | None
    eos_threshold: float | None
    frames_after_eos: int | None
    max_tokens: int | None
    teacher_force_previous_chunk: bool
    profile: str

    def cache_context(self) -> dict[str, object]:
        settings = build_generation_settings(
            device=self.device,
            cpu_threads=self.cpu_threads,
            quantization=self.quantize,
            profile=self.profile,
            remote=False,
            use_cuda_rope_cache=self.use_cuda_rope_cache,
        )
        settings.update(
            {
                "effective_quantization": self.quantize,
                "sampler_decode_steps": self.sampler_decode_steps,
                "temperature": self.temperature,
                "eos_threshold": self.eos_threshold,
                "frames_after_eos": self.frames_after_eos,
                "max_tokens": self.max_tokens,
                "teacher_force_previous_chunk": self.teacher_force_previous_chunk,
            }
        )
        return build_audio_chunk_cache_context(
            backend="local",
            language=self.language,
            model_variant=self.model_variant,
            voice_path=self.voice_path,
            settings=settings,
        )

    def generate(self, service: PocketTTSService, text: str, destination: Path) -> Path:
        return service.generate(
            text,
            self.language,
            destination,
            self.voice_path,
            self.model_variant,
            device_preference=self.device,
            cpu_threads=self.cpu_threads,
            quantize=self.quantize,
            use_cuda_rope_cache=self.use_cuda_rope_cache,
            sampler_decode_steps=self.sampler_decode_steps,
            temperature=self.temperature,
            eos_threshold=self.eos_threshold,
            frames_after_eos=self.frames_after_eos,
            max_tokens=self.max_tokens,
            teacher_force_previous_chunk=self.teacher_force_previous_chunk,
        )


def _read_bool(settings: QSettings, key: str, default: bool) -> bool:
    return settings.value(key, default, type=bool)


def load_tts_config(settings: QSettings) -> TTSConfig:
    """Read the same local TTS controls saved by Joe's settings screen."""
    language = str(settings.value("tts_language", "portuguese"))
    raw_variants = settings.value("tts_model_variants", "{}")
    try:
        variants = json.loads(str(raw_variants))
    except (TypeError, ValueError):
        variants = {}
    if not isinstance(variants, dict):
        variants = {}
    model_variant = str(
        variants.get(
            language,
            settings.value("tts_model_variant", default_model_variant(language)),
        )
    )
    if not is_model_variant_for_language(language, model_variant):
        model_variant = default_model_variant(language)

    device = str(settings.value("tts_device", "cpu"))
    if device not in {"cpu", "cuda"}:
        device = "cpu"
    quantize = _read_bool(
        settings,
        "tts_cuda_quantization" if device == "cuda" else "tts_quantization",
        False if device == "cuda" else True,
    )

    sampler = (
        int(settings.value("tts_sampler_value", 5, type=int))
        if _read_bool(settings, "tts_sampler_override", False)
        else None
    )
    temperature = (
        float(settings.value("tts_temperature_value", 0.7))
        if _read_bool(settings, "tts_temperature_override", False)
        else None
    )
    eos_threshold = (
        float(settings.value("tts_eos_threshold_value", -4.0))
        if _read_bool(settings, "tts_eos_threshold_override", False)
        else None
    )
    frames_value = int(settings.value("tts_frames_after_eos", 0, type=int))
    tokens_value = int(settings.value("tts_max_tokens", 0, type=int))

    voice = str(settings.value("voice_path", "") or "").strip() or None
    return TTSConfig(
        language=language,
        model_variant=model_variant,
        voice_path=voice,
        device=device,
        cpu_threads=max(1, settings.value("tts_cpu_threads", 2, type=int)),
        quantize=quantize,
        use_cuda_rope_cache=_read_bool(settings, "tts_cuda_rope_cache_enabled", False),
        sampler_decode_steps=sampler,
        temperature=temperature,
        eos_threshold=eos_threshold,
        frames_after_eos=frames_value or None,
        max_tokens=tokens_value or None,
        teacher_force_previous_chunk=_read_bool(
            settings, "tts_teacher_force_previous_chunk", False
        ),
        profile=str(settings.value("tts_performance_profile", "custom")),
    )


def prepare_speech_text(raw_text: str, language: str, settings: QSettings) -> str:
    """Apply Joe's saved number/date/acronym and pronunciation preferences."""
    raw_dictionary = settings.value("pronunciation_dictionary", "{}")
    try:
        dictionary = json.loads(str(raw_dictionary))
    except (TypeError, ValueError):
        dictionary = {}
    if not isinstance(dictionary, dict):
        dictionary = {}
    rules = load_pronunciation_rules(settings.value("pronunciation_rules_v1", "[]"))
    return normalize_text_for_tts(
        raw_text,
        language=language,
        pronunciation_dictionary=dictionary,
        apply_automatic=_read_bool(settings, "tts_normalization_enabled", True),
        pronunciation_rules=rules,
    )


class BenchmarkSignals(QObject):
    stage = Signal(str)
    phase_started = Signal(str)
    progress = Signal(str, int, int, str)
    phase_finished = Signal(str, float, object)
    finished = Signal(object)
    failed = Signal(str)


class ChunkCacheBenchmarkWorker(QRunnable):
    """Run warmed normal TTS first, then replay its WAVs through the test cache."""

    def __init__(
        self,
        chunks: list[str],
        config: TTSConfig,
        output_directory: Path,
    ) -> None:
        super().__init__()
        self.chunks = list(chunks)
        self.config = config
        self.output_directory = output_directory
        self.signals = BenchmarkSignals()

    def run(self) -> None:
        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            normal_dir = self.output_directory / "geracao-normal"
            cache_dir = self.output_directory / "com-reutilizacao"
            normal_dir.mkdir(parents=True, exist_ok=True)
            cache_dir.mkdir(parents=True, exist_ok=True)

            service = PocketTTSService()
            context = self.config.cache_context()
            keys = [
                AudioChunkCache.key_for(text, context)
                for text in self.chunks
            ]
            unique_first_index: dict[str, int] = {}
            for index, key in enumerate(keys):
                unique_first_index.setdefault(key, index)

            # Load the model and reference voice before either timed pass.
            self.signals.stage.emit(
                "Aquecendo o Pocket TTS e preparando a voz (fora da medição)…"
            )
            warmup_path = self.output_directory / "_warmup.wav"
            self.config.generate(service, self.chunks[0], warmup_path)
            warmup_path.unlink(missing_ok=True)

            # Baseline: exactly the same chunk list, with no cache reads or writes.
            self.signals.stage.emit("Geração normal: sintetizando todos os trechos…")
            self.signals.phase_started.emit("normal")
            normal_started = time.perf_counter()
            normal_paths: list[Path] = []
            for index, chunk_text in enumerate(self.chunks, start=1):
                path = normal_dir / f"trecho-{index:04d}.wav"
                self.config.generate(service, chunk_text, path)
                normal_paths.append(path)
                self.signals.progress.emit(
                    "normal", index, len(self.chunks),
                    f"Trecho {index}/{len(self.chunks)} sintetizado",
                )
            normal_final = merge_wav_files(
                normal_paths,
                normal_dir / "audio-completo.wav",
            )
            normal_elapsed = max(time.perf_counter() - normal_started, 0.000001)
            self.signals.phase_finished.emit(
                "normal",
                normal_elapsed,
                {
                    "generated": len(self.chunks),
                    "reused": 0,
                    "misses": 0,
                    "audio": str(normal_final),
                },
            )

            # Seed only the first occurrence of each exact chunk. This work is
            # deliberately outside both timers: it prepares the previous-batch cache.
            self.signals.stage.emit(
                "Preparando o cache temporário com os WAVs do lote anterior (fora da medição)…"
            )
            with tempfile.TemporaryDirectory(prefix="joe-cache-benchmark-") as temp_cache:
                cache = AudioChunkCache(temp_cache)
                seeded = 0
                for key, first_index in unique_first_index.items():
                    if cache.store(key, normal_paths[first_index]):
                        seeded += 1

                # Cached pass: replay the same text and settings. Any miss falls
                # back to TTS and is reported rather than silently ignored.
                self.signals.stage.emit("Com reutilização: verificando e copiando os WAVs…")
                self.signals.phase_started.emit("cache")
                cache_started = time.perf_counter()
                cache_paths: list[Path] = []
                hits = 0
                misses = 0
                generated_on_miss = 0
                for index, chunk_text in enumerate(self.chunks, start=1):
                    path = cache_dir / f"trecho-{index:04d}.wav"
                    if cache.get(keys[index - 1], path):
                        hits += 1
                        message = f"Trecho {index}/{len(self.chunks)} reutilizado do cache"
                    else:
                        misses += 1
                        generated_on_miss += 1
                        self.config.generate(service, chunk_text, path)
                        cache.store(keys[index - 1], path)
                        message = f"Trecho {index}/{len(self.chunks)} sintetizado (cache miss)"
                    cache_paths.append(path)
                    self.signals.progress.emit(
                        "cache", index, len(self.chunks), message
                    )

                cache_final = merge_wav_files(
                    cache_paths,
                    cache_dir / "audio-completo.wav",
                )
                cache_elapsed = max(time.perf_counter() - cache_started, 0.000001)
                self.signals.phase_finished.emit(
                    "cache",
                    cache_elapsed,
                    {
                        "generated": generated_on_miss,
                        "reused": hits,
                        "misses": misses,
                        "audio": str(cache_final),
                    },
                )

            saved_seconds = normal_elapsed - cache_elapsed
            speedup = normal_elapsed / cache_elapsed if cache_elapsed > 0 else 0.0
            reduction_percent = (
                saved_seconds / normal_elapsed * 100.0
                if normal_elapsed > 0
                else 0.0
            )
            report = {
                "created_at": datetime.now().astimezone().isoformat(),
                "backend": "Pocket TTS local",
                "settings": asdict(self.config),
                "text_chunks": self.chunks,
                "chunk_count": len(self.chunks),
                "unique_chunk_count": len(unique_first_index),
                "duplicate_chunk_count": len(self.chunks) - len(unique_first_index),
                "cache_entries_seeded": seeded,
                "normal": {
                    "elapsed_seconds": normal_elapsed,
                    "generated_chunks": len(self.chunks),
                    "audio": str(normal_final),
                },
                "cache": {
                    "elapsed_seconds": cache_elapsed,
                    "hits": hits,
                    "misses": misses,
                    "generated_on_miss": generated_on_miss,
                    "audio": str(cache_final),
                },
                "saved_seconds": saved_seconds,
                "speedup": speedup,
                "time_reduction_percent": reduction_percent,
            }
            report_path = self.output_directory / "resultado-benchmark.json"
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            report["report_path"] = str(report_path)
            self.signals.finished.emit(report)
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(
                f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
            )


class BenchmarkPanel(QFrame):
    def __init__(self, title: str, subtitle: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("benchmarkCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(9)

        heading = QLabel(title)
        heading.setObjectName("dialogTitle")
        layout.addWidget(heading)
        subheading = QLabel(subtitle)
        subheading.setObjectName("detailCaption")
        subheading.setWordWrap(True)
        layout.addWidget(subheading)

        self.elapsed = QLabel("—")
        self.elapsed.setObjectName("benchmarkElapsed")
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.elapsed)

        self.status = QLabel("Aguardando")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        layout.addWidget(self.progress)

        self.stats = QLabel("Gerados: —    Reutilizados: —")
        self.stats.setObjectName("detailValue")
        layout.addWidget(self.stats)

        layout.addStretch(1)
        self.open_button = QPushButton("Abrir WAV")
        self.open_button.setObjectName("projectButton")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_audio)
        layout.addWidget(self.open_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.audio_path: Path | None = None

    def reset(self) -> None:
        self.elapsed.setText("—")
        self.status.setText("Aguardando")
        self.progress.setValue(0)
        self.stats.setText("Gerados: —    Reutilizados: —")
        self.open_button.setEnabled(False)
        self.audio_path = None

    def set_running(self) -> None:
        self.elapsed.setText("0,00 s")
        self.status.setText("Iniciando…")
        self.progress.setValue(0)
        self.stats.setText("Gerados: 0    Reutilizados: 0")

    def set_progress(self, current: int, total: int, message: str) -> None:
        self.progress.setValue(round(current / max(1, total) * 100))
        self.status.setText(message)

    def set_finished(self, elapsed: float, stats: dict) -> None:
        self.elapsed.setText(f"{elapsed:.2f} s".replace(".", ","))
        self.status.setText("Concluído")
        self.progress.setValue(100)
        self.stats.setText(
            f"Gerados: {stats.get('generated', 0)}    "
            f"Reutilizados: {stats.get('reused', 0)}    "
            f"Falhas de cache: {stats.get('misses', 0)}"
        )
        self.audio_path = Path(str(stats.get("audio", "")))
        self.open_button.setEnabled(self.audio_path.is_file())

    def open_audio(self) -> None:
        if self.audio_path and self.audio_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.audio_path)))


class ChunkCacheBenchmarkWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.settings = QSettings("g4b3r-desktop", "JoeAudioStudio")
        self.config = load_tts_config(self.settings)
        self.appearance = load_clipboard_dialog_appearance(self.settings)
        self.worker: ChunkCacheBenchmarkWorker | None = None
        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(1)
        self.active_phase: str | None = None
        self.phase_started_at: float | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._refresh_live_timer)

        self.setWindowTitle("Joe — Benchmark de reutilização de áudio")
        self.setWindowFlags(Qt.WindowType.Window)
        self.setMinimumSize(820, 600)
        self.resize(1040, 760)
        self.setSizeGripEnabled(True)
        self.setStyleSheet(
            _dialog_stylesheet(self.appearance)
            + """
            QFrame#benchmarkCard {
                background: #111d2b;
                border: 1px solid #29394b;
                border-radius: 12px;
            }
            QLabel#benchmarkElapsed {
                color: #edf3fb;
                font-size:  thirtypx;
                font-size: 30px;
                font-weight: 800;
            }
            QTextEdit {
                background: #111d2b;
                color: #edf3fb;
                border: 1px solid #29394b;
                border-radius: 8px;
                padding: 9px;
                selection-background-color: #254a6d;
            }
            QProgressBar {
                background: #34485e;
                border: 0;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background: #368de0;
                border-radius: 4px;
            }
            QPushButton#runButton {
                background: #368de0;
                color: #ffffff;
                border: 0;
                border-radius: 8px;
                padding: 9px 18px;
                font-weight: 700;
                min-height: 36px;
            }
            QPushButton#runButton:hover { background: #4a9bec; }
            QPushButton#runButton:disabled {
                background: #254a6d;
                color: #91a4ba;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        header = QHBoxLayout()
        brand = QLabel("JOE")
        brand.setObjectName("brand")
        header.addWidget(brand, 0, Qt.AlignmentFlag.AlignTop)
        title_column = QVBoxLayout()
        title = QLabel("Comparação de geração de áudio")
        title.setObjectName("dialogTitle")
        title_column.addWidget(title)
        self.config_label = QLabel(self._config_summary())
        self.config_label.setObjectName("detailCaption")
        self.config_label.setWordWrap(True)
        title_column.addWidget(self.config_label)
        header.addLayout(title_column, 1)
        root.addLayout(header)

        instructions = QLabel(
            "Cole o mesmo texto usado nos lotes do Joe. A divisão em trechos é a mesma "
            "(até 280 caracteres). Os dois painéis executam o mesmo texto e as mesmas "
            "configurações, em sequência."
        )
        instructions.setObjectName("summary")
        instructions.setWordWrap(True)
        root.addWidget(instructions)

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText(
            "Cole aqui o texto do benchmark. Para testar duplicatas internas, "
            "repita um trecho completo que apareça como bloco independente após a divisão."
        )
        self.text_input.setMinimumHeight(115)
        root.addWidget(self.text_input)

        text_actions = QHBoxLayout()
        self.open_text_button = QPushButton("Abrir TXT…")
        self.open_text_button.setObjectName("saveButton")
        self.open_text_button.clicked.connect(self._open_text_file)
        text_actions.addWidget(self.open_text_button)
        self.chunk_summary = QLabel(
            "A reutilização exige trechos inteiros idênticos depois da divisão do texto."
        )
        self.chunk_summary.setObjectName("detailCaption")
        self.chunk_summary.setWordWrap(True)
        text_actions.addWidget(self.chunk_summary, 1)
        root.addLayout(text_actions)

        panels = QHBoxLayout()
        panels.setSpacing(12)
        self.normal_panel = BenchmarkPanel(
            "GERAÇÃO NORMAL",
            "Gera todos os trechos com o Pocket TTS, sem consultar o cache.",
        )
        self.cache_panel = BenchmarkPanel(
            "COM REUTILIZAÇÃO",
            "Reaproveita os WAVs correspondentes ao mesmo texto e às mesmas configurações.",
        )
        panels.addWidget(self.normal_panel, 1)
        panels.addWidget(self.cache_panel, 1)
        root.addLayout(panels, 1)

        self.global_status = QLabel(
            "Pronto. O aquecimento do modelo não entra na medição."
        )
        self.global_status.setObjectName("status")
        self.global_status.setWordWrap(True)
        root.addWidget(self.global_status)

        self.result_label = QLabel("")
        self.result_label.setObjectName("summary")
        self.result_label.setWordWrap(True)
        root.addWidget(self.result_label)

        footer = QHBoxLayout()
        self.output_button = QPushButton("Abrir pasta dos resultados")
        self.output_button.setObjectName("saveButton")
        self.output_button.setEnabled(False)
        self.output_button.clicked.connect(self._open_output_directory)
        footer.addWidget(self.output_button)
        footer.addStretch(1)
        self.run_button = QPushButton("Executar comparação")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self._start_benchmark)
        footer.addWidget(self.run_button)
        root.addLayout(footer)

    def _config_summary(self) -> str:
        device = self.config.device.upper()
        if self.config.device == "cuda":
            quantization = "INT8" if self.config.quantize else "FP32"
        else:
            quantization = "INT8" if self.config.quantize else "FP32"
        voice = "voz padrão" if not self.config.voice_path else Path(self.config.voice_path).name
        return (
            f"{self.config.language} · {self.config.model_variant} · "
            f"{device} {quantization} · {self.config.cpu_threads} thread(s) · {voice}"
        )

    def _open_text_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir texto do benchmark",
            str(Path.home()),
            "Arquivos de texto (*.txt);;Todos os arquivos (*)",
        )
        if not path:
            return
        try:
            self.text_input.setPlainText(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            QMessageBox.warning(self, "Não foi possível abrir o texto", str(exc))

    def _prepare_text_and_chunks(self) -> tuple[str, list[str]]:
        raw_text = self.text_input.toPlainText()
        if not raw_text.strip():
            raise ValueError("Cole ou abra um texto antes de iniciar o benchmark.")
        prepared = prepare_speech_text(raw_text, self.config.language, self.settings)
        chunks = split_text_into_chunks(prepared, max_chars=280)
        if not chunks:
            raise ValueError("O texto preparado para fala ficou vazio.")
        return prepared, chunks

    def _start_benchmark(self) -> None:
        try:
            prepared, chunks = self._prepare_text_and_chunks()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.information(self, "Texto inválido", str(exc))
            return

        context = self.config.cache_context()
        unique_keys = {
            AudioChunkCache.key_for(chunk, context)
            for chunk in chunks
        }
        duplicates = len(chunks) - len(unique_keys)
        self.chunk_summary.setText(
            f"{len(chunks)} trecho(s) · {len(unique_keys)} único(s) · "
            f"{duplicates} repetição(ões) exata(s) · {len(prepared)} caracteres falados"
        )
        self.normal_panel.reset()
        self.cache_panel.reset()
        self.normal_panel.set_running()
        self.cache_panel.set_running()
        self.result_label.clear()
        self.run_button.setEnabled(False)
        self.open_text_button.setEnabled(False)
        self.output_directory = self._make_output_directory()
        self.output_button.setEnabled(False)

        self.worker = ChunkCacheBenchmarkWorker(
            chunks,
            self.config,
            self.output_directory,
        )
        self.worker.signals.stage.connect(self.global_status.setText)
        self.worker.signals.phase_started.connect(self._phase_started)
        self.worker.signals.progress.connect(self._on_progress)
        self.worker.signals.phase_finished.connect(self._phase_finished)
        self.worker.signals.finished.connect(self._benchmark_finished)
        self.worker.signals.failed.connect(self._benchmark_failed)
        self.global_status.setText("Preparando o benchmark…")
        self.thread_pool.start(self.worker)

    @staticmethod
    def _make_output_directory() -> Path:
        documents = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        base = Path(documents) if documents else Path.home()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return base / "Joe-Benchmark-Cache" / timestamp

    def _phase_started(self, phase: str) -> None:
        self.active_phase = phase
        self.phase_started_at = time.perf_counter()
        self.timer.start()
        panel = self.normal_panel if phase == "normal" else self.cache_panel
        panel.set_running()

    def _refresh_live_timer(self) -> None:
        if self.active_phase is None or self.phase_started_at is None:
            return
        elapsed = time.perf_counter() - self.phase_started_at
        panel = self.normal_panel if self.active_phase == "normal" else self.cache_panel
        panel.elapsed.setText(f"{elapsed:.2f} s".replace(".", ","))

    def _on_progress(
        self, phase: str, current: int, total: int, message: str
    ) -> None:
        panel = self.normal_panel if phase == "normal" else self.cache_panel
        panel.set_progress(current, total, message)

    def _phase_finished(self, phase: str, elapsed: float, stats: object) -> None:
        if self.active_phase == phase:
            self.timer.stop()
            self.active_phase = None
            self.phase_started_at = None
        panel = self.normal_panel if phase == "normal" else self.cache_panel
        panel.set_finished(elapsed, dict(stats or {}))

    def _benchmark_finished(self, report: dict) -> None:
        self.timer.stop()
        self.active_phase = None
        self.phase_started_at = None
        self.worker = None
        self.run_button.setEnabled(True)
        self.open_text_button.setEnabled(True)
        self.output_button.setEnabled(True)

        normal = float(report["normal"]["elapsed_seconds"])
        cached = float(report["cache"]["elapsed_seconds"])
        saved = float(report["saved_seconds"])
        speedup = float(report["speedup"])
        reduction = float(report["time_reduction_percent"])
        hits = int(report["cache"]["hits"])
        total = int(report["chunk_count"])

        if saved >= 0:
            conclusion = (
                f"Reutilização: {speedup:.2f}× a velocidade · "
                f"{reduction:.1f}% menos tempo · {saved:.2f} s economizados."
            )
        else:
            conclusion = (
                f"Neste teste, a leitura do cache levou {abs(saved):.2f} s a mais "
                f"({abs(reduction):.1f}% mais tempo)."
            )
        self.result_label.setText(
            f"{conclusion} Cache: {hits}/{total} trechos reutilizados. "
            "O cache foi temporário e não alterou o cache persistente do Joe."
        )
        self.global_status.setText(
            f"Concluído. Relatório: {report.get('report_path', '')}"
        )

    def _benchmark_failed(self, message: str) -> None:
        self.timer.stop()
        self.active_phase = None
        self.phase_started_at = None
        self.worker = None
        self.run_button.setEnabled(True)
        self.open_text_button.setEnabled(True)
        self.global_status.setText("O benchmark foi interrompido por um erro.")
        QMessageBox.critical(self, "Falha no benchmark", message)

    def _open_output_directory(self) -> None:
        output = getattr(self, "output_directory", None)
        if output and output.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(output)))


def main() -> int:
    app = QApplication(sys.argv)
    app.setOrganizationName("g4b3r-desktop")
    app.setApplicationName("Joe Audio Studio")
    app.setFont(QFont("Noto Sans", 10))

    window = ChunkCacheBenchmarkWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
