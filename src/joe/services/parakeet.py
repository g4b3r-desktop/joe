from __future__ import annotations

import logging
import platform
import sys
from pathlib import Path
from typing import Any

MODEL_ID = "moondream/parakeet-redux"
# Immutable Hugging Face revision containing the Transformers processor/model files.
TRANSFORMERS_MODEL_REVISION = "a049528989ebbc6097c6478551266f1e3d26d1b3"
logger = logging.getLogger(__name__)


def photon_cpu_supported() -> bool:
    """Photon's documented x86 fast path requires AVX-512 VNNI."""
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return True
    if machine not in {"x86_64", "amd64"}:
        return False
    try:
        flags = set()
        with open("/proc/cpuinfo", "r", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.lower().startswith("flags"):
                    flags.update(line.split(":", 1)[-1].strip().lower().split())
                    break
        return "avx512_vnni" in flags
    except OSError:
        return False


class ParakeetReduxService:
    """Parakeet Redux adapter: Photon when supported, Transformers otherwise."""

    def __init__(self) -> None:
        self._backend: str | None = None
        self._photon_context: Any = None
        self._speech: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._device = "cpu"
        self._loaded_preference: str | None = None
        self._backend_note = ""

    @property
    def backend_name(self) -> str:
        return self._backend or "não carregado"

    @property
    def backend_note(self) -> str:
        return self._backend_note

    def _load_photon(self, device_preference: str = "cpu") -> bool:
        """Load Photon on a supported CPU or explicitly selected CUDA GPU."""
        if device_preference == "cuda":
            try:
                import torch
            except ImportError:
                self._backend_note = "PyTorch não está disponível para verificar a CUDA."
                return False
            if not torch.cuda.is_available():
                self._backend_note = (
                    "CUDA foi solicitada, mas torch.cuda.is_available() é falso."
                )
                return False
            photon_device = "cuda"
        else:
            if not photon_cpu_supported():
                return False
            photon_device = (
                "mps"
                if sys.platform == "darwin" and platform.machine().lower() == "arm64"
                else "cpu"
            )

        context = None
        try:
            import moondream as md

            context = md.photon(MODEL_ID, device=photon_device)
            self._photon_context = context
            self._speech = context.__enter__()
            if photon_device == "cuda":
                try:
                    import torch

                    gpu_name = torch.cuda.get_device_name(0)
                except Exception:  # noqa: BLE001
                    gpu_name = "NVIDIA GPU"
                self._backend = f"Photon CUDA ({gpu_name})"
            else:
                self._backend = "Photon"
            self._backend_note = (
                "Photon fornece timestamps por segmento e por palavra."
            )
            self._device = photon_device
            return True
        except Exception as exc:  # noqa: BLE001
            self._backend_note = (
                f"Photon {photon_device.upper()} indisponível; usando Transformers "
                f"como alternativa ({type(exc).__name__}: {exc})."
            )
            if context is not None:
                try:
                    context.__exit__(None, None, None)
                except Exception as cleanup_error:  # noqa: BLE001
                    logger.warning(
                        "Falha ao fechar Photon após erro de carregamento: %s",
                        cleanup_error,
                    )
            self._photon_context = None
            self._speech = None
            return False

    def _load_transformers(self, prefer_cuda: bool = False) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "O backend compatível com esta CPU precisa do extra Transformers. "
                "Execute: python -m pip install -e '.[asr-fallback]'"
            ) from exc

        try:
            torch.set_num_threads(3)
        except RuntimeError:
            pass

        # The model repository provides custom Parakeet TDT code; trust_remote_code
        # is required by its documented reference implementation.
        self._processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            revision=TRANSFORMERS_MODEL_REVISION,
            trust_remote_code=True,
        )

        device = "cuda" if prefer_cuda and torch.cuda.is_available() else "cpu"
        if prefer_cuda and device == "cpu":
            self._backend_note = (
                "CUDA foi solicitada, mas torch.cuda.is_available() é falso; fallback para CPU."
            )
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=TRANSFORMERS_MODEL_REVISION,
                trust_remote_code=True,
                dtype=dtype,
            )
            model.to(device).eval()
        except Exception as exc:
            if device != "cuda":
                raise
            # A CUDA build may be installed on a machine with insufficient VRAM
            # or an incompatible driver. Retry on CPU instead of failing outright.
            try:
                del model
            except UnboundLocalError:
                pass
            torch.cuda.empty_cache()
            self._backend_note = f"CUDA indisponível ({exc}); fallback para CPU."
            model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=TRANSFORMERS_MODEL_REVISION,
                trust_remote_code=True,
                dtype=torch.float32,
            )
            model.to("cpu").eval()
            device = "cpu"

        self._model = model
        self._device = device
        self._backend = "Transformers CUDA (FP16)" if device == "cuda" else "Transformers CPU"
        if not self._backend_note:
            self._backend_note = (
                "Backend de referência. Pode usar mais RAM e ser mais lento que o Photon."
            )
        else:
            self._backend_note += " — modo de referência ativo."

    def _ensure_loaded(self, device_preference: str) -> None:
        if device_preference not in {"cpu", "cuda"}:
            raise ValueError("Dispositivo inválido. Escolha cpu ou cuda.")
        if self._backend is not None and self._loaded_preference != device_preference:
            self.close()
        if self._backend is not None:
            return
        try:
            import moondream  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Pacote Moondream ausente. Execute bash scripts/install-linux.sh."
            ) from exc

        # Photon supports CUDA too. Prefer it on either selected device because
        # the Transformers reference path does not expose segment timestamps.
        if self._load_photon(device_preference=device_preference):
            self._loaded_preference = device_preference
            return
        self._load_transformers(prefer_cuda=(device_preference == "cuda"))
        self._loaded_preference = device_preference

    @staticmethod
    def _read_audio_16khz(path: Path):
        from math import gcd

        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        samples = np.asarray(samples, dtype=np.float32)
        if sample_rate != 16_000:
            divisor = gcd(int(sample_rate), 16_000)
            samples = resample_poly(
                samples,
                16_000 // divisor,
                int(sample_rate) // divisor,
            ).astype(np.float32)
        return samples

    def transcribe(
        self,
        audio_path: str | Path,
        timestamps: bool = False,
        device_preference: str = "cpu",
    ) -> dict[str, Any]:
        source = Path(audio_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Arquivo de áudio não encontrado: {source}")

        self._ensure_loaded(device_preference)

        if self._backend and self._backend.startswith("Photon"):
            timestamp_note = ""
            options: dict[str, Any] = {}
            if timestamps:
                options["timestamps"] = "segment"
            try:
                result = self._speech.transcribe(audio=str(source), **options)
            except Exception as exc:  # noqa: BLE001
                if not timestamps:
                    raise
                # Preserve the good transcript if the optional timestamp path
                # fails in the installed Photon/runtime combination.
                logger.exception("Photon failed to return segment timestamps")
                result = self._speech.transcribe(audio=str(source))
                timestamp_note = (
                    " O Photon falhou ao calcular os tempos dos segmentos; "
                    "o texto foi recuperado sem sincronização. "
                    f"Detalhe: {type(exc).__name__}: {exc}"
                )
            if not isinstance(result, dict):
                raise RuntimeError("Photon retornou um formato de transcrição inválido.")
            segments = result.get("segments", [])
            if not isinstance(segments, list):
                segments = []
            return {
                "text": str(result.get("text", "")).strip(),
                "segments": segments,
                "backend": self.backend_name,
                "note": f"{self.backend_note}{timestamp_note}".strip(),
                "timestamps_supported": not bool(timestamp_note),
                "timestamps_requested": bool(timestamps),
            }

        waveform = self._read_audio_16khz(source)
        result = self._model.transcribe(waveform, self._processor)
        if isinstance(result, (list, tuple)):
            result = result[0] if result else ""
        if isinstance(result, dict):
            result = result.get("text", "")
        timestamp_note = (
            " Este backend Transformers transcreve o texto, mas não fornece "
            "timestamps de segmentos. Selecione NVIDIA GPU (CUDA) para tentar "
            "o Photon, que oferece tempos de segmento."
            if timestamps
            else ""
        )
        return {
            "text": str(result).strip(),
            "segments": [],
            "backend": self.backend_name,
            "note": f"{self.backend_note}{timestamp_note}".strip(),
            "timestamps_supported": False,
            "timestamps_requested": bool(timestamps),
        }

    def close(self) -> None:
        if self._photon_context is not None:
            try:
                self._photon_context.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha ao fechar o backend Photon: %s", exc)
        self._photon_context = None
        self._speech = None
        self._model = None
        self._processor = None
        self._backend = None
        self._device = "cpu"
        self._loaded_preference = None
        self._backend_note = ""
