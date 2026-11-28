from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from joe.services.parakeet import (
    TRANSFORMERS_MODEL_REVISION,
    ParakeetReduxService,
)


def test_transformers_backend_pins_processor_and_weights_to_same_revision(monkeypatch):
    torch = ModuleType("torch")
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.set_num_threads = Mock()
    torch.cuda = SimpleNamespace(is_available=lambda: False)

    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    load_model = Mock(return_value=model)
    load_processor = Mock(return_value=object())

    transformers = ModuleType("transformers")
    transformers.AutoModel = SimpleNamespace(from_pretrained=load_model)
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=load_processor)

    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    monkeypatch.setitem(__import__("sys").modules, "transformers", transformers)

    service = ParakeetReduxService()
    service._load_transformers(prefer_cuda=False)

    assert load_processor.call_args.kwargs == {
        "revision": TRANSFORMERS_MODEL_REVISION,
        "trust_remote_code": True,
    }
    assert load_model.call_args.kwargs == {
        "revision": TRANSFORMERS_MODEL_REVISION,
        "trust_remote_code": True,
        "dtype": torch.float32,
    }
    assert service.backend_name == "Transformers CPU"



def test_cuda_preference_uses_photon_even_when_cpu_does_not_support_it(monkeypatch):
    import sys

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda _index: "RTX 3060",
    )
    speech = Mock()
    context = Mock()
    context.__enter__ = Mock(return_value=speech)
    context.__exit__ = Mock(return_value=False)
    moondream = ModuleType("moondream")
    moondream.photon = Mock(return_value=context)

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "moondream", moondream)
    monkeypatch.setattr("joe.services.parakeet.photon_cpu_supported", lambda: False)

    service = ParakeetReduxService()
    service._ensure_loaded("cuda")

    moondream.photon.assert_called_once_with("moondream/parakeet-redux", device="cuda")
    assert service.backend_name == "Photon CUDA (RTX 3060)"
    assert service._speech is speech
    assert service._loaded_preference == "cuda"


def test_photon_timestamp_error_preserves_transcript_without_fake_segments(tmp_path):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"test audio")
    speech = Mock()
    speech.transcribe.side_effect = [
        RuntimeError("timestamp backend failed"),
        {"text": "A transcrição continua correta.", "segments": []},
    ]

    service = ParakeetReduxService()
    service._ensure_loaded = Mock()
    service._backend = "Photon CUDA (RTX 3060)"
    service._backend_note = "Photon fornece timestamps."
    service._speech = speech

    result = service.transcribe(audio, timestamps=True, device_preference="cuda")

    assert result["text"] == "A transcrição continua correta."
    assert result["segments"] == []
    assert result["timestamps_supported"] is False
    assert "falhou ao calcular os tempos" in result["note"]
    assert speech.transcribe.call_args_list[0].kwargs == {
        "audio": str(audio),
        "timestamps": "segment",
    }
    assert speech.transcribe.call_args_list[1].kwargs == {"audio": str(audio)}


def test_transformers_backend_explicitly_reports_missing_timestamps(tmp_path):
    import numpy as np

    audio = tmp_path / "input.wav"
    audio.write_bytes(b"test audio")
    model = Mock()
    model.transcribe.return_value = {"text": "Texto reconhecido corretamente."}

    service = ParakeetReduxService()
    service._ensure_loaded = Mock()
    service._backend = "Transformers CPU"
    service._backend_note = "Backend de referência."
    service._model = model
    service._processor = object()
    service._read_audio_16khz = Mock(return_value=np.zeros(160, dtype=np.float32))

    result = service.transcribe(audio, timestamps=True)

    assert result["text"] == "Texto reconhecido corretamente."
    assert result["segments"] == []
    assert result["timestamps_supported"] is False
    assert "não fornece timestamps de segmentos" in result["note"]



def test_photon_transcription_returns_segment_times(tmp_path):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"test audio")
    expected_segments = [
        {"start": 0.35, "end": 1.8, "text": "Primeira frase."},
        {"start": 2.0, "end": 3.25, "text": "Segunda frase."},
    ]
    speech = Mock()
    speech.transcribe.return_value = {
        "text": "Primeira frase. Segunda frase.",
        "segments": expected_segments,
    }

    service = ParakeetReduxService()
    service._ensure_loaded = Mock()
    service._backend = "Photon CUDA (RTX 3060)"
    service._backend_note = "Photon fornece timestamps."
    service._speech = speech

    result = service.transcribe(audio, timestamps=True, device_preference="cuda")

    speech.transcribe.assert_called_once_with(
        audio=str(audio),
        timestamps="segment",
    )
    assert result["text"] == "Primeira frase. Segunda frase."
    assert result["segments"] == expected_segments
    assert result["timestamps_supported"] is True
