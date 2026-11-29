from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "benchmark_cuda_cpu_usage.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_cuda_cpu_usage", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cuda_cpu_usage_benchmark_script_compiles():
    source = SCRIPT.read_text(encoding="utf-8")
    compile(source, str(SCRIPT), "exec")


def test_scenario_matrix_covers_intra_interop_and_worker_combinations():
    module = _load_script()
    assert module._scenario_matrix([1, 2], [1, 2], [1, 4]) == [
        (1, 1, 1),
        (2, 1, 1),
        (1, 4, 1),
        (2, 4, 1),
        (1, 1, 2),
        (2, 1, 2),
        (1, 4, 2),
        (2, 4, 2),
    ]


def test_percentile_returns_high_sample_without_sorting_mutation():
    module = _load_script()
    values = [10.0, 30.0, 20.0]
    assert module._percentile(values, 0.95) == 30.0
    assert values == [10.0, 30.0, 20.0]


def test_parser_keeps_safe_default_sweep():
    module = _load_script()
    args = module._build_parser().parse_args(["--input", "texto.txt"])
    assert args.threads == [1, 2]
    assert args.interop_threads == [1, 4]
    assert args.workers == [1, 2]
    assert args.runs == 3
    assert args.warmups == 1
