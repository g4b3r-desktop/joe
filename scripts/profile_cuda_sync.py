#!/usr/bin/env python3
"""Capture a PyTorch CPU/CUDA trace for concurrent Pocket TTS generation.

This is a diagnostic pass, not a throughput benchmark. Profiling adds overhead.
Run from the repository root:
    python scripts/profile_cuda_sync.py --input TEST.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))


_SYNC_TOKENS = (
    "aten::item",
    "aten::_local_scalar_dense",
    "cudastreamsynchronize",
    "cudadevicesynchronize",
    "cudaeventsynchronize",
    "cudastreamwaitevent",
    "cudamemcpy",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gera um trace PyTorch CPU/CUDA para investigar sincronizações "
            "durante o Pocket TTS, sem alterar o algoritmo de geração."
        )
    )
    parser.add_argument("--input", "-i", required=True, help="Arquivo TXT de entrada.")
    parser.add_argument("--language", default="portuguese")
    parser.add_argument("--model-variant", default="portuguese_24l")
    parser.add_argument("--voice", default=None, help="WAV/áudio de referência opcional.")
    parser.add_argument("--model-cache", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=1, help="Threads intra-op.")
    parser.add_argument("--interop-threads", type=int, default=4)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--max-chars-per-chunk", type=int, default=280)
    parser.add_argument("--quantize-cuda", action="store_true")
    parser.add_argument("--cuda-rope-cache", action="store_true")
    parser.add_argument("--with-stack", action="store_true", help="Registra pilhas de operadores; aumenta overhead e tamanho do trace.")
    parser.add_argument("--record-shapes", action="store_true", help="Registra formatos de tensores; aumenta overhead e tamanho do trace.")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def _read_input(path_text: str) -> tuple[str, str]:
    path = Path(path_text).expanduser()
    raw = path.read_text(encoding="utf-8-sig")
    text = " ".join(raw.split())
    if not text:
        raise ValueError("O arquivo de texto está vazio.")
    return text, path.name


def _event_value(event, attribute: str) -> float:
    try:
        return float(getattr(event, attribute, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _event_row(event) -> dict[str, object]:
    device_time = getattr(event, "self_device_time_total", None)
    if device_time is None:
        device_time = getattr(event, "self_cuda_time_total", 0.0)
    try:
        device_time_ms = float(device_time or 0.0) / 1000.0
    except (TypeError, ValueError):
        device_time_ms = 0.0
    return {
        "name": str(getattr(event, "key", "unknown")),
        "calls": int(getattr(event, "count", 0) or 0),
        "cpu_total_ms": _event_value(event, "cpu_time_total") / 1000.0,
        "cpu_self_ms": _event_value(event, "self_cpu_time_total") / 1000.0,
        "device_self_ms": device_time_ms,
    }


def _summarize_events(events) -> dict[str, list[dict[str, object]]]:
    rows = [_event_row(event) for event in events]
    top_cpu = sorted(rows, key=lambda row: float(row["cpu_total_ms"]), reverse=True)[:30]
    sync_candidates = [
        row for row in rows
        if any(token in str(row["name"]).lower() for token in _SYNC_TOKENS)
    ]
    sync_candidates.sort(key=lambda row: float(row["cpu_total_ms"]), reverse=True)
    return {"top_cpu_ops": top_cpu, "sync_candidates": sync_candidates}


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


def _profile_worker(
    torch,
    service,
    worker_index: int,
    chunk: str,
    destination: Path,
    args: argparse.Namespace,
):
    with torch.profiler.record_function(f"joe.worker_{worker_index}.generate"):
        return service.generate(
            chunk,
            args.language,
            destination,
            args.voice,
            args.model_variant,
            device_preference="cuda",
            cpu_threads=args.threads,
            quantize=args.quantize_cuda,
            use_cuda_rope_cache=args.cuda_rope_cache,
        )


def _write_report(
    output_dir: Path,
    source_label: str,
    args: argparse.Namespace,
    chunks_profiled: int,
    summary: dict[str, list[dict[str, object]]],
    trace_path: Path,
) -> None:
    lines = [
        "# Perfil CUDA — Pocket TTS",
        "",
        f"- Entrada: {source_label}",
        f"- Modelo: {args.model_variant} ({args.language})",
        f"- Configuração: intra-op={args.threads}, inter-op={args.interop_threads}, workers={args.workers}",
        f"- Blocos perfilados em paralelo: {chunks_profiled}",
        "- O profiling acrescenta overhead; não use este tempo como benchmark de velocidade.",
        f"- Trace completo: {trace_path.name}",
        "",
        "## Candidatos a sincronização",
        "",
        "| Operação | Chamadas | CPU total (ms) | CPU próprio (ms) | Dispositivo próprio (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    if not summary["sync_candidates"]:
        lines.append("| Nenhum evento correspondente capturado | — | — | — | — |")
    for row in summary["sync_candidates"]:
        lines.append(
            f"| {row['name']} | {row['calls']} | {row['cpu_total_ms']:.3f} | "
            f"{row['cpu_self_ms']:.3f} | {row['device_self_ms']:.3f} |"
        )
    lines.extend([
        "",
        "## Maiores operações por tempo de CPU",
        "",
        "| Operação | Chamadas | CPU total (ms) | CPU próprio (ms) | Dispositivo próprio (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in summary["top_cpu_ops"]:
        lines.append(
            f"| {row['name']} | {row['calls']} | {row['cpu_total_ms']:.3f} | "
            f"{row['cpu_self_ms']:.3f} | {row['device_self_ms']:.3f} |"
        )
    lines.extend([
        "",
        "## Como interpretar",
        "",
        "- aten::item e aten::_local_scalar_dense são candidatos importantes porque convertem valores de tensor em escalares Python.",
        "- cudaStreamSynchronize, cudaEventSynchronize e cudaDeviceSynchronize indicam esperas explícitas no caminho CUDA.",
        "- cudaMemcpy* pode representar transferências legítimas; não é automaticamente um gargalo.",
        "- Abra o trace JSON em chrome://tracing ou no Perfetto para ver a linha do tempo CPU/GPU e os intervalos entre kernels.",
        "- Um evento ausente no resumo não prova que não houve sincronização: confirme a linha do tempo e a cobertura do profiler para os workers internos.",
        "- Não remova is_eos.item() com base apenas neste relatório. Uma alteração na parada por EOS precisa de teste independente de duração, conteúdo e qualidade do WAV.",
        "",
    ])
    (output_dir / "relatorio.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    if args.threads < 1 or args.interop_threads < 1:
        raise ValueError("Threads intra-op e inter-op precisam ser maiores que zero.")
    if args.warmups < 1:
        raise ValueError("--warmups precisa ser pelo menos 1.")
    if args.max_chars_per_chunk < 40:
        raise ValueError("--max-chars-per-chunk precisa ser pelo menos 40.")

    text, source_label = _read_input(args.input)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve() if args.output_dir
        else REPOSITORY_ROOT / "reports" / f"cuda-sync-profile-{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # These environment variables must be set before importing PyTorch.
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    _load_hf_token_without_printing()

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch não está instalado no ambiente do Joe.") from exc

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível nesta instalação do PyTorch.")

    from joe.audio_chunks import split_text_into_chunks
    from joe.model_cache import configure_model_cache
    from joe.services.pocket_tts import PocketTTSService

    configure_model_cache(cache_directory=args.model_cache)
    chunks = split_text_into_chunks(text, max_chars=args.max_chars_per_chunk)
    if len(chunks) < args.workers:
        raise ValueError(
            f"O texto gerou {len(chunks)} bloco(s), mas são necessários "
            f"{args.workers} para perfilar os workers simultaneamente."
        )

    services = [PocketTTSService() for _ in range(args.workers)]
    trace_path = output_dir / "pocket-tts-cuda-trace.json"
    try:
        # Warm each independent service before starting the profiler.
        with tempfile.TemporaryDirectory(prefix="joe-cuda-sync-warmup-") as warmup_root:
            for worker_index, service in enumerate(services):
                for warmup_index in range(args.warmups):
                    warmup_path = Path(warmup_root) / f"worker_{worker_index}_{warmup_index}.wav"
                    service.generate(
                        chunks[worker_index],
                        args.language,
                        warmup_path,
                        args.voice,
                        args.model_variant,
                        device_preference="cuda",
                        cpu_threads=args.threads,
                        quantize=args.quantize_cuda,
                        use_cuda_rope_cache=args.cuda_rope_cache,
                    )

        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with tempfile.TemporaryDirectory(prefix="joe-cuda-sync-profile-") as profile_root:
            destinations = [
                Path(profile_root) / f"worker_{index}.wav"
                for index in range(args.workers)
            ]
            with torch.profiler.profile(
                activities=activities,
                record_shapes=args.record_shapes,
                profile_memory=False,
                with_stack=args.with_stack,
            ) as profiler:
                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [
                        executor.submit(
                            _profile_worker,
                            torch,
                            services[index],
                            index,
                            chunks[index],
                            destinations[index],
                            args,
                        )
                        for index in range(args.workers)
                    ]
                    for future in futures:
                        future.result()

        profiler.export_chrome_trace(str(trace_path))
        summary = _summarize_events(profiler.key_averages())
        stack_report_path = None
        if args.with_stack:
            stack_report_path = output_dir / "operator-stacks.txt"
            stack_table = profiler.key_averages(group_by_stack_n=5).table(
                sort_by="self_cpu_time_total", row_limit=60
            )
            stack_report_path.write_text(stack_table + "\n", encoding="utf-8")
        _write_report(output_dir, source_label, args, args.workers, summary, trace_path)
        metadata = {
            "source_label": source_label,
            "model_variant": args.model_variant,
            "language": args.language,
            "threads": args.threads,
            "interop_threads": args.interop_threads,
            "workers": args.workers,
            "warmups_per_worker": args.warmups,
            "chunks_profiled": args.workers,
            "quantize_cuda": args.quantize_cuda,
            "cuda_rope_cache": args.cuda_rope_cache,
            "with_stack": args.with_stack,
            "record_shapes": args.record_shapes,
            **summary,
            "trace_file": trace_path.name,
            "operator_stacks_file": stack_report_path.name if stack_report_path else None,
        }
        (output_dir / "resultados.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        for service in services:
            service.close()

    print(f"Trace salvo em: {trace_path}")
    print(f"Relatório salvo em: {output_dir / 'relatorio.md'}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run(args)
        return 0
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Erro: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
