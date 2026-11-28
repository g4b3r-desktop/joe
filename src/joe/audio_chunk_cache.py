from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping


CACHE_SCHEMA_VERSION = 1
DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024


def _file_identity(path: str | Path | None) -> dict[str, Any] | None:
    if path is None or not str(path).strip():
        return None
    candidate = Path(path).expanduser()
    try:
        resolved = str(candidate.resolve(strict=False))
        stat = candidate.stat()
    except OSError:
        return {"path": str(candidate), "missing": True}
    return {
        "path": resolved,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def build_audio_chunk_cache_context(
    *,
    backend: str,
    language: str,
    model_variant: str,
    voice_path: str | Path | None,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a stable cache namespace for equivalent TTS synthesis settings."""
    return {
        "backend": str(backend),
        "language": str(language),
        "model_variant": str(model_variant or language),
        "voice": _file_identity(voice_path),
        "settings": dict(settings or {}),
    }


class AudioChunkCache:
    """Persistent, content-addressed cache for short generated WAV chunks."""

    def __init__(
        self,
        directory: str | Path,
        *,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
    ) -> None:
        self.directory = Path(directory).expanduser()
        self.max_bytes = max(0, int(max_bytes))

    @staticmethod
    def key_for(text: str, context: Mapping[str, Any]) -> str:
        payload = json.dumps(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "context": dict(context),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        # Pocket TTS receives text.strip(); hash the exact text it synthesizes.
        return hashlib.sha256(payload + b"\0" + str(text).strip().encode("utf-8")).hexdigest()

    def get(self, key: str, destination: str | Path) -> bool:
        cached_path = self._entry_path(key)
        target = Path(destination).expanduser()
        if not cached_path.is_file():
            return False
        try:
            self._validate_wav(cached_path)
        except (OSError, RuntimeError, ValueError):
            try:
                cached_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        try:
            self._copy_atomically(cached_path, target)
            try:
                os.utime(cached_path, None)
            except OSError:
                pass
            return True
        except OSError:
            # A destination/write error must not destroy a valid cached entry.
            return False

    def store(self, key: str, source: str | Path) -> bool:
        source_path = Path(source).expanduser()
        try:
            self._validate_wav(source_path)
            if source_path.stat().st_size > self.max_bytes or self.max_bytes == 0:
                return False
            cached_path = self._entry_path(key)
            self._copy_atomically(source_path, cached_path)
            self._prune(keep=cached_path)
            return cached_path.is_file()
        except (OSError, RuntimeError, ValueError):
            return False

    def _entry_path(self, key: str) -> Path:
        value = str(key)
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("A chave do cache de áudio é inválida.")
        return self.directory / f"{value}.wav"

    @staticmethod
    def _validate_wav(path: Path) -> None:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError("O arquivo WAV do cache está vazio ou ausente.")
        try:
            file_size = path.stat().st_size
            with path.open("rb") as source:
                header = source.read(12)
            if len(header) < 12 or header[8:12] != b"WAVE":
                raise ValueError("O arquivo WAV do cache tem um cabeçalho inválido.")
            if header[:4] in {b"RIFF", b"RIFX"}:
                byte_order = "<" if header[:4] == b"RIFF" else ">"
                declared_size = struct.unpack(f"{byte_order}I", header[4:8])[0] + 8
                if file_size < declared_size:
                    raise ValueError("O arquivo WAV do cache está truncado.")

            import soundfile as sf

            with sf.SoundFile(str(path), mode="r") as audio_file:
                expected_frames = len(audio_file)
                if (
                    expected_frames <= 0
                    or audio_file.samplerate <= 0
                    or audio_file.channels <= 0
                ):
                    raise ValueError("O arquivo WAV do cache não contém áudio válido.")
                decoded_frames = 0
                while True:
                    block = audio_file.read(
                        65_536,
                        dtype="float32",
                        always_2d=True,
                    )
                    if block.size == 0:
                        break
                    decoded_frames += len(block)
                if decoded_frames != expected_frames:
                    raise ValueError("O arquivo WAV do cache está truncado.")
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ValueError) and "cache" in str(exc):
                raise
            raise ValueError("O arquivo WAV do cache não pôde ser decodificado integralmente.") from exc

    @staticmethod
    def _copy_atomically(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as target, source.open("rb") as original:
                shutil.copyfileobj(original, target, length=1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _prune(self, *, keep: Path) -> None:
        try:
            entries = [
                path for path in self.directory.glob("*.wav")
                if path.is_file()
            ]
            total_bytes = sum(path.stat().st_size for path in entries)
            if total_bytes <= self.max_bytes:
                return
            oldest_first = sorted(
                (path for path in entries if path != keep),
                key=lambda path: path.stat().st_mtime_ns,
            )
            for path in oldest_first:
                if total_bytes <= self.max_bytes:
                    break
                try:
                    size = path.stat().st_size
                    path.unlink(missing_ok=True)
                    total_bytes -= size
                except OSError:
                    continue
        except OSError:
            # Cache maintenance must never interrupt a successful TTS generation.
            return
