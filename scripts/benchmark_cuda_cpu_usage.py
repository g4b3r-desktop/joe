#!/usr/bin/env python3
"""Compare CPU thread limits and concurrent CUDA TTS workers on identical text.

Run from the repository root:
    python scripts/benchmark_cuda_cpu_usage.py --input texto_longo.txt
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))


def _read_input(path_text: str) -> tuple[str, str]:
    if path_text == "-":
        raw = sys.stdin.read()
        label = "stdin"
    else:
        path = Path(path_text).expanduser()
        raw = path.read_text(encoding="utf-8-sig")
        label = path.name
    text = " ".join(raw.split())
    if not text:
        raise ValueError("O arquivo de texto está vazio.")
    return text, label


def _scenario_matrix(
    thread_values: list[int],
    worker_values: list[int],
    interop_values: list[int],
) -> list[tuple[int, int, int]]:
    """Return every intra-op, inter-op and worker combination in stable order."""
    return [
        (threads, interop_threads, workers)
        for workers in worker_values
        for interop_threads in interop_values
        for threads in thread_values
    ]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return float(ordered[position])


class _ResourceMonitor:
    """Sample process/system CPU, process RSS and NVIDIA utilization during synthesis."""

    def __init__(self, interval_seconds: float = 0.5) -> None:
        self.interval_seconds = max(0.25, float(interval_seconds))
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []
        self.gpu_samples: list[dict[str, float]] = []
        self.gpu_available: bool | None = None
        self._process = None

    def start(self) -> None:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError(
                "O benchmark precisa do psutil. Instale com: "
                ".venv/bin/pip install psutil"
            ) from exc
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        self.thread = threading.Thread(
            target=self._sample,
            name="joe-benchmark-resource-monitor",
            daemon=True,
        )
        self.thread.start()

    def _sample_gpu(self) -> None:
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            first_line = completed.stdout.strip().splitlines()[0]
            fields = [part.strip() for part in first_line.split(",")]
            if len(fields) < 2:
                raise ValueError("Resposta incompleta do nvidia-smi.")
            values = [float(fields[0]), float(fields[1])]
            self.gpu_samples.append(
                {"gpu_utilization_percent": values[0], "vram_used_mb": values[1]}
            )
            self.gpu_available = True
        except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
            self.gpu_available = False

    def _sample(self) -> None:
        import psutil

        next_gpu_sample = 0.0
        while not self.stop_event.wait(self.interval_seconds):
            try:
                self.samples.append(
                    {
                        "process_cpu_percent": float(self._process.cpu_percent(interval=None)),
                        "system_cpu_percent": float(psutil.cpu_percent(interval=None)),
                        "process_rss_mb": float(self._process.memory_info().rss) / (1024**2),
                    }
                )
            except Exception:  # noqa: BLE001
                pass
            now = time.monotonic()
            if now >= next_gpu_sample:
                self._sample_gpu()
                next_gpu_sample = now + 1.0

    def stop(self) -> dict[str, float | int | bool | None]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        process_cpu = [item["process_cpu_percent"] for item in self.samples]
        system_cpu = [item["system_cpu_percent"] for item in self.samples]
        process_rss = [item["process_rss_mb"] for item in self.samples]
        gpu_util = [item["gpu_utilization_percent"] for item in self.gpu_samples]
        vram_used = [item["vram_used_mb"] for item in self.gpu_samples]
        return {
            "sample_count": len(self.samples),
            "process_cpu_mean_percent": statistics.fmean(process_cpu) if process_cpu else 0.0,
            "process_cpu_p95_percent": _percentile(process_cpu, 0.95),
            "process_cpu_peak_percent": max(process_cpu, default=0.0),
            "system_cpu_mean_percent": statistics.fmean(system_cpu) if system_cpu else 0.0,
            "system_cpu_peak_percent": max(system_cpu, default=0.0),
            "process_rss_peak_mb": max(process_rss, default=0.0),
            "gpu_sample_count": len(self.gpu_samples),
            "gpu_utilization_mean_percent": statistics.fmean(gpu_util) if gpu_util else None,
            "gpu_utilization_peak_percent": max(gpu_util, default=0.0) if gpu_util else None,
            "vram_used_peak_mb": max(vram_used, default=0.0) if vram_used else None,
            "gpu_metrics_available": self.gpu_available,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compara threads intra-op/inter-op do PyTorch e workers paralelos em CUDA, "
            "medindo CPU do processo, CPU global, RAM, GPU, VRAM e velocidade."
        )
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Arquivo TXT longo; use '-' para receber o texto pela entrada padrão.",
    )
    parser.add_argument("--language", default="portuguese")
    parser.add_argument("--model-variant", default=None)
    parser.add_argument("--voice", default=None, help="WAV/áudio de referência opcional.")
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=None,
        help="Pasta HF_HOME; por padrão usa .models/huggingface do checkout.",
    )
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    parser.add_argument(
        "--interop-threads", type=int, nargs="+", default=[1, 4],
        help="Threads inter-op do PyTorch; cada cenário usa um processo novo.",
    )
    parser.add_argument("--workers", type=int, nargs="+", choices=[1, 2], default=[1, 2])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-chars-per-chunk", type=int, default=280)
    parser.add_argument("--quantize-cuda", action="store_true")
    parser.add_argument("--cuda-rope-cache", action="store_true")
    parser.add_argument("--sampler-decode-steps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--eos-threshold", type=float, default=None)
    parser.add_argument("--frames-after-eos", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)

    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-interop-threads", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-count", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def _load_hf_token_without_printing() -> None:
    if os.environ.get("HF_TOKEN", "").strip():
        return
    try:
        from huggingface_hub import get_token

        token = get_token()
    except (ImportError, OSError, RuntimeError):
        token = None
    if token:
        os.environ["HF_TOKEN"] = token


def _run_worker(args: argparse.Namespace, text: str) -> dict[str, object]:
    if (
        args.worker_threads is None
        or args.worker_interop_threads is None
        or args.worker_interop_threads < 1
        or args.worker_count not in (1, 2)
    ):
        raise ValueError("Configuração interna de threads/workers inválida.")
    if args.runs < 1 or args.warmups < 1:
        raise ValueError("Use pelo menos uma geração medida e um aquecimento.")

    _load_hf_token_without_printing()
    from joe.model_cache import configure_model_cache

    configure_model_cache(cache_directory=args.model_cache)

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch não está instalado no ambiente do Joe.") from exc

    # Set both pools before loading the model or starting any worker thread.
    # Inter-op is configured once per process, so each matrix case runs in a child.
    torch.set_num_threads(int(args.worker_threads))
    torch.set_num_interop_threads(int(args.worker_interop_threads))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível nesta instalação do PyTorch.")

    from joe.audio_chunks import merge_wav_files, split_text_into_chunks
    from joe.audio_performance import wav_duration_seconds
    from joe.pocket_tts_models import default_model_variant
    from joe.services.pocket_tts import PocketTTSService

    chunks = split_text_into_chunks(text, max_chars=args.max_chars_per_chunk)
    if len(chunks) < args.worker_count:
        raise ValueError(
            f"O texto gerou {len(chunks)} bloco(s), mas o cenário precisa de "
            f"{args.worker_count}. Use um texto maior ou reduza --max-chars-per-chunk."
        )

    model_variant = args.model_variant or default_model_variant(args.language)
    services = [PocketTTSService() for _ in range(args.worker_count)]
    common_options = {
        "device_preference": "cuda",
        "cpu_threads": int(args.worker_threads),
        "quantize": bool(args.quantize_cuda),
        "use_cuda_rope_cache": bool(args.cuda_rope_cache),
        "sampler_decode_steps": args.sampler_decode_steps,
        "temperature": args.temperature,
        "eos_threshold": args.eos_threshold,
        "frames_after_eos": args.frames_after_eos,
        "max_tokens": args.max_tokens,
    }

    try:
        # Warm every independent model/voice copy before collecting CPU/GPU samples.
        warmup_text = chunks[0]
        with tempfile.TemporaryDirectory(prefix="joe-cuda-cpu-warmup-") as warmup_root:
            for service_index, service in enumerate(services):
                for warmup_index in range(args.warmups):
                    warmup_path = Path(warmup_root) / f"worker_{service_index}_{warmup_index}.wav"
                    service.generate(
                        warmup_text,
                        args.language,
                        warmup_path,
                        args.voice,
                        model_variant,
                        **common_options,
                    )

        monitor = _ResourceMonitor()
        monitor.start()
        run_results: list[dict[str, float]] = []
        with tempfile.TemporaryDirectory(prefix="joe-cuda-cpu-measured-") as measured_root:
            with ThreadPoolExecutor(max_workers=args.worker_count) as executor:
                for run_index in range(args.runs):
                    run_directory = Path(measured_root) / f"run_{run_index + 1:02d}"
                    run_directory.mkdir(parents=True, exist_ok=True)
                    chunk_paths: list[Path | None] = [None] * len(chunks)
                    started = time.perf_counter()

                    for batch_start in range(0, len(chunks), args.worker_count):
                        batch = list(
                            enumerate(
                                chunks[batch_start:batch_start + args.worker_count],
                                start=batch_start,
                            )
                        )
                        futures = []
                        for slot, (chunk_index, chunk_text) in enumerate(batch):
                            destination = run_directory / f"part_{chunk_index + 1:03d}.wav"
                            service = services[slot]
                            futures.append(
                                (
                                    chunk_index,
                                    destination,
                                    executor.submit(
                                        service.generate,
                                        chunk_text,
                                        args.language,
                                        destination,
                                        args.voice,
                                        model_variant,
                                        **common_options,
                                    ),
                                )
                            )
                        for chunk_index, _destination, future in futures:
                            chunk_paths[chunk_index] = Path(future.result())

                    ordered_paths = [path for path in chunk_paths if path is not None]
                    merged = merge_wav_files(
                        ordered_paths,
                        run_directory / "merged.wav",
                    )
                    elapsed = max(time.perf_counter() - started, 0.000001)
                    audio_seconds = wav_duration_seconds(merged)
                    run_results.append(
                        {
                            "elapsed_seconds": elapsed,
                            "audio_duration_seconds": audio_seconds,
                            "realtime_speed": audio_seconds / elapsed if audio_seconds > 0 else 0.0,
                        }
                    )

        resource_metrics = monitor.stop()
        speeds = [item["realtime_speed"] for item in run_results]
        elapsed_values = [item["elapsed_seconds"] for item in run_results]
        audio_values = [item["audio_duration_seconds"] for item in run_results]
        return {
            "threads": int(args.worker_threads),
            "interop_threads": int(args.worker_interop_threads),
            "workers": int(args.worker_count),
            "model_variant": model_variant,
            "language": args.language,
            "quantize_cuda": bool(args.quantize_cuda),
            "cuda_rope_cache": bool(args.cuda_rope_cache),
            "torch_intraop_threads": int(torch.get_num_threads()),
            "torch_interop_threads": int(torch.get_num_interop_threads()),
            "chunk_count": len(chunks),
            "runs": run_results,
            "elapsed_median_seconds": statistics.median(elapsed_values),
            "audio_duration_median_seconds": statistics.median(audio_values),
            "speed_median_x": statistics.median(speeds),
            "speed_min_x": min(speeds),
            "speed_max_x": max(speeds),
            **resource_metrics,
        }
    finally:
        for service in services:
            service.close()


def _format_report(results: list[dict[str, object]], source_label: str) -> str:
    lines = [
        "# Benchmark CUDA — redução de uso da CPU",
        "",
        f"- Arquivo de entrada: {source_label}",
        "- Mesmo texto, idioma, modelo, voz e parâmetros em todos os cenários.",
        "- O tempo medido inclui síntese dos blocos e junção dos WAVs; carregamento e aquecimento ficam fora.",
        "- CPU do processo pode passar de 100%: 100% equivale a um núcleo lógico totalmente ocupado.",
        "- CPU global é a utilização do computador inteiro; VRAM é a memória total reportada pelo NVIDIA-SMI.",
        "",
        "| Intra-op | Inter-op | Workers | Velocidade mediana | CPU Joe média / pico | CPU global média | GPU média | RAM pico | VRAM pico |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        if result.get("error"):
            lines.append(
                f"| {result.get('threads', '—')} | {result.get('interop_threads', '—')} | "
                f"{result.get('workers', '—')} | FALHOU | — | — | — | — | — |"
            )
            lines.extend(["", f"Erro: {result['error']}", ""])
            continue
        gpu_mean = result.get("gpu_utilization_mean_percent")
        vram_peak = result.get("vram_used_peak_mb")
        lines.append(
            f"| {result['threads']} | {result['interop_threads']} | {result['workers']} | "
            f"{float(result['speed_median_x']):.2f}× | "
            f"{float(result['process_cpu_mean_percent']):.1f}% / "
            f"{float(result['process_cpu_peak_percent']):.1f}% | "
            f"{float(result['system_cpu_mean_percent']):.1f}% | "
            f"{'—' if gpu_mean is None else f'{float(gpu_mean):.1f}%'} | "
            f"{float(result['process_rss_peak_mb']):.0f} MB | "
            f"{'—' if vram_peak is None else f'{float(vram_peak):.0f} MB'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretação",
            "",
            "Compare primeiro a CPU média/pico do processo Joe e a velocidade mediana. "
            "A CPU global serve de contexto e pode incluir outros programas. A GPU é amostrada "
            "a cada segundo, portanto execuções muito curtas podem não ter amostras suficientes.",
            "",
            "O benchmark não altera as preferências salvas do Joe. Uma falha ao carregar a segunda "
            "instância (RAM/VRAM) é registrada como cenário indisponível, sem ser tratada como "
            "uma medição válida de desempenho.",
        ]
    )
    return "\n".join(lines) + "\n"


def _parent_main(args: argparse.Namespace) -> int:
    if args.runs < 3:
        raise ValueError("--runs deve ser pelo menos 3 para reduzir ruído.")
    if args.warmups < 1:
        raise ValueError("--warmups deve ser pelo menos 1.")
    if not args.threads or any(value < 1 or value > 128 for value in args.threads):
        raise ValueError("--threads aceita inteiros entre 1 e 128.")
    if not args.interop_threads or any(
        value < 1 or value > 128 for value in args.interop_threads
    ):
        raise ValueError("--interop-threads aceita inteiros entre 1 e 128.")
    if not args.workers or any(value not in (1, 2) for value in args.workers):
        raise ValueError("--workers aceita 1 e/ou 2.")
    if args.max_chars_per_chunk < 40:
        raise ValueError("--max-chars-per-chunk precisa ser pelo menos 40.")

    text, source_label = _read_input(args.input)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else REPOSITORY_ROOT / "reports" / f"cuda-cpu-usage-{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = _scenario_matrix(args.threads, args.workers, args.interop_threads)
    print(f"Texto: {source_label}")
    print(f"Cenários: {len(scenarios)} | execuções por cenário: {args.runs}")
    print("Cada cenário roda em um processo separado para isolar os pools de threads.")

    results: list[dict[str, object]] = []
    for index, (threads, interop_threads, workers) in enumerate(scenarios, start=1):
        print(
            f"[{index}/{len(scenarios)}] CUDA: intra-op={threads}, "
            f"inter-op={interop_threads}, workers={workers}…"
        )
        result_path = output_dir / f"scenario_{index:02d}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--input", "-",
            "--language", args.language,
            "--runs", str(args.runs),
            "--warmups", str(args.warmups),
            "--max-chars-per-chunk", str(args.max_chars_per_chunk),
            "--worker-mode",
            "--worker-threads", str(threads),
            "--worker-interop-threads", str(interop_threads),
            "--worker-count", str(workers),
            "--result-json", str(result_path),
        ]
        if args.model_variant:
            command.extend(["--model-variant", args.model_variant])
        if args.voice:
            command.extend(["--voice", args.voice])
        if args.model_cache:
            command.extend(["--model-cache", str(args.model_cache.expanduser())])
        if args.quantize_cuda:
            command.append("--quantize-cuda")
        if args.cuda_rope_cache:
            command.append("--cuda-rope-cache")
        for option, value in (
            ("--sampler-decode-steps", args.sampler_decode_steps),
            ("--temperature", args.temperature),
            ("--eos-threshold", args.eos_threshold),
            ("--frames-after-eos", args.frames_after_eos),
            ("--max-tokens", args.max_tokens),
        ):
            if value is not None:
                command.extend([option, str(value)])

        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["MKL_NUM_THREADS"] = str(threads)
        completed = subprocess.run(
            command,
            input=text,
            capture_output=True,
            text=True,
            check=False,
            env=environment,
        )
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                result = {"threads": threads, "workers": workers, "error": "JSON de resultado inválido."}
        else:
            detail = (completed.stderr or completed.stdout or "Falha sem detalhes retornados.").strip()
            result = {"threads": threads, "workers": workers, "error": detail[-2000:]}
        result.setdefault("interop_threads", interop_threads)
        if completed.returncode != 0 and not result.get("error"):
            result["error"] = f"Processo terminou com código {completed.returncode}."
        results.append(result)

    valid = [item for item in results if not item.get("error")]
    report = _format_report(results, source_label)
    (output_dir / "relatorio.md").write_text(report, encoding="utf-8")
    metadata = {
        "source_label": source_label,
        "runs_per_scenario": args.runs,
        "warmups_per_worker": args.warmups,
        "scenarios": results,
    }
    (output_dir / "resultados.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print()
    print(report)
    print(f"Relatórios salvos em: {output_dir}")
    return 0 if valid else 2


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.worker_mode:
        try:
            text = sys.stdin.read()
            result = _run_worker(args, text)
            if args.result_json is None:
                raise ValueError("Caminho interno do JSON de resultado não informado.")
            args.result_json.parent.mkdir(parents=True, exist_ok=True)
            args.result_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return 0
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            if args.result_json is not None:
                args.result_json.parent.mkdir(parents=True, exist_ok=True)
                args.result_json.write_text(
                    json.dumps({
                        "threads": args.worker_threads,
                        "interop_threads": args.worker_interop_threads,
                        "workers": args.worker_count,
                        "error": error,
                    }, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            print(error, file=sys.stderr)
            return 2
    try:
        return _parent_main(args)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
