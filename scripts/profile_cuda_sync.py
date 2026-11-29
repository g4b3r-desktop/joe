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
    parser.add_argument(
        "--max-chars-per-chunk",
        type=int,
        default=40,
        help="Limite curto por bloco; aumente explicitamente para ampliar a janela.",
    )
    parser.add_argument(
        "--profile-mode",
        choices=("timeline", "stacks", "shapes", "combined"),
        default=None,
        help="Coleta: trace leve, pilhas, formatos ou pilhas+formatos.",
    )
    parser.add_argument(
        "--export-trace",
        action="store_true",
        help="Exporta Chrome JSON também nos modos stacks/shapes/combined.",
    )
    parser.add_argument("--quantize-cuda", action="store_true")
    parser.add_argument("--cuda-rope-cache", action="store_true")
    parser.add_argument(
        "--with-stack",
        action="store_true",
        help="Compatibilidade: habilita a coleta de pilhas.",
    )
    parser.add_argument(
        "--record-shapes",
        action="store_true",
        help="Compatibilidade: habilita a coleta de formatos.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def _resolve_profile_settings(args: argparse.Namespace) -> dict[str, object]:
    """Resolve collector settings while preserving the legacy boolean flags."""
    mode = args.profile_mode
    if mode is None:
        if args.with_stack and args.record_shapes:
            mode = "combined"
        elif args.with_stack:
            mode = "stacks"
        elif args.record_shapes:
            mode = "shapes"
        else:
            mode = "timeline"

    capture_stack = mode in ("stacks", "combined") or args.with_stack
    capture_shapes = mode in ("shapes", "combined") or args.record_shapes
    export_trace = mode == "timeline" or args.export_trace
    return {
        "mode": mode,
        "with_stack": capture_stack,
        "record_shapes": capture_shapes,
        "export_trace": export_trace,
    }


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
    trace_path: Path | None,
    profile_mode: str,
    stack_report_path: Path | None,
    shapes_report_path: Path | None,
) -> None:
    lines = [
        "# Perfil CUDA — Pocket TTS",
        "",
        f"- Entrada: {source_label}",
        f"- Modelo: {args.model_variant} ({args.language})",
        f"- Configuração: intra-op={args.threads}, inter-op={args.interop_threads}, workers={args.workers}",
        f"- Modo de profiling: {profile_mode}",
        f"- Limite por bloco perfilado: {args.max_chars_per_chunk} caracteres",
        f"- Blocos perfilados em paralelo: {chunks_profiled}",
        "- O profiling acrescenta overhead; não use este tempo como benchmark de velocidade.",
        f"- Trace completo: {trace_path.name if trace_path else 'não exportado neste modo'}",
    ]
    if stack_report_path:
        lines.append(f"- Pilhas: {stack_report_path.name}")
    if shapes_report_path:
        lines.append(f"- Formatos: {shapes_report_path.name}")
    lines.extend([
        "",
        "## Candidatos a sincronização",
        "",
        "| Operação | Chamadas | CPU total (ms) | CPU próprio (ms) | Dispositivo próprio (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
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
        "- aten::item e aten::_local_scalar_dense são candidatos a leituras escalares com possível sincronização.",
        "- cudaStreamSynchronize, cudaEventSynchronize e cudaDeviceSynchronize indicam esperas explícitas no caminho CUDA.",
        "- cudaMemcpy* pode representar transferências legítimas; não é automaticamente um gargalo.",
        "- O modo timeline exporta o trace curto; os modos stacks/shapes salvam tabelas sem gerar JSON de centenas de MB por padrão.",
        "- Use --export-trace nos modos stacks/shapes/combined somente quando precisar da linha do tempo completa daquela janela.",
        "- Não remova is_eos.item() com base apenas neste relatório. Valide duração, conteúdo e qualidade do WAV em um teste separado.",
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

    profile_settings = _resolve_profile_settings(args)
    profile_mode = str(profile_settings["mode"])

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
    trace_path = (
        output_dir / "pocket-tts-cuda-trace.json"
        if profile_settings["export_trace"]
        else None
    )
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
                record_shapes=bool(profile_settings["record_shapes"]),
                profile_memory=False,
                with_stack=bool(profile_settings["with_stack"]),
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

        if trace_path is not None:
            profiler.export_chrome_trace(str(trace_path))
        summary = _summarize_events(profiler.key_averages())
        stack_report_path = None
        if profile_settings["with_stack"]:
            stack_report_path = output_dir / "operator-stacks.txt"
            stack_table = profiler.key_averages(group_by_stack_n=5).table(
                sort_by="self_cpu_time_total", row_limit=60
            )
            stack_report_path.write_text(stack_table + "\n", encoding="utf-8")
        shapes_report_path = None
        if profile_settings["record_shapes"]:
            shapes_report_path = output_dir / "operator-shapes.txt"
            shapes_table = profiler.key_averages(group_by_input_shape=True).table(
                sort_by="self_cpu_time_total", row_limit=60
            )
            shapes_report_path.write_text(shapes_table + "\n", encoding="utf-8")
        _write_report(
            output_dir,
            source_label,
            args,
            args.workers,
            summary,
            trace_path,
            profile_mode,
            stack_report_path,
            shapes_report_path,
        )
        metadata = {
            "source_label": source_label,
            "model_variant": args.model_variant,
            "language": args.language,
            "threads": args.threads,
            "interop_threads": args.interop_threads,
            "workers": args.workers,
            "warmups_per_worker": args.warmups,
            "chunks_profiled": args.workers,
            "max_chars_per_chunk": args.max_chars_per_chunk,
            "profile_mode": profile_mode,
            "quantize_cuda": args.quantize_cuda,
            "cuda_rope_cache": args.cuda_rope_cache,
            "with_stack": bool(profile_settings["with_stack"]),
            "record_shapes": bool(profile_settings["record_shapes"]),
            **summary,
            "trace_file": trace_path.name if trace_path else None,
            "operator_stacks_file": stack_report_path.name if stack_report_path else None,
            "operator_shapes_file": shapes_report_path.name if shapes_report_path else None,
        }
        (output_dir / "resultados.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        for service in services:
            service.close()

    if trace_path:
        print(f"Trace salvo em: {trace_path}")
    if stack_report_path:
        print(f"Pilhas salvas em: {stack_report_path}")
    if shapes_report_path:
        print(f"Formatos salvos em: {shapes_report_path}")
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
