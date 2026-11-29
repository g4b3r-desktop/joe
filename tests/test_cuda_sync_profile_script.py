from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "profile_cuda_sync.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("profile_cuda_sync", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cuda_sync_profile_script_compiles():
    source = SCRIPT.read_text(encoding="utf-8")
    compile(source, str(SCRIPT), "exec")


def test_parser_defaults_to_winning_cuda_thread_configuration():
    module = _load_script()
    args = module._build_parser().parse_args(["--input", "TEST.txt"])
    assert args.threads == 1
    assert args.interop_threads == 4
    assert args.workers == 2
    assert args.warmups == 2
    assert args.model_variant == "portuguese_24l"
    assert args.with_stack is False
    assert args.record_shapes is False


def test_parser_enables_optional_stack_and_shape_capture():
    module = _load_script()
    args = module._build_parser().parse_args([
        "--input", "TEST.txt", "--with-stack", "--record-shapes"
    ])
    assert args.with_stack is True
    assert args.record_shapes is True


def test_summary_extracts_item_and_cuda_synchronization_candidates():
    module = _load_script()
    events = [
        SimpleNamespace(
            key="aten::item",
            count=24,
            cpu_time_total=4800.0,
            self_cpu_time_total=1200.0,
            self_device_time_total=0.0,
        ),
        SimpleNamespace(
            key="cudaStreamSynchronize",
            count=12,
            cpu_time_total=9300.0,
            self_cpu_time_total=9000.0,
            self_device_time_total=0.0,
        ),
        SimpleNamespace(
            key="aten::linear",
            count=100,
            cpu_time_total=7000.0,
            self_cpu_time_total=5000.0,
            self_device_time_total=1100.0,
        ),
    ]

    summary = module._summarize_events(events)

    assert [row["name"] for row in summary["sync_candidates"]] == [
        "cudaStreamSynchronize",
        "aten::item",
    ]
    assert summary["sync_candidates"][1]["calls"] == 24
    assert summary["sync_candidates"][1]["cpu_total_ms"] == 4.8
    assert summary["top_cpu_ops"][0]["name"] == "cudaStreamSynchronize"


def test_summary_accepts_profiler_events_without_device_time_fields():
    module = _load_script()
    event = SimpleNamespace(
        key="aten::_local_scalar_dense",
        count=3,
        cpu_time_total=1500.0,
        self_cpu_time_total=900.0,
    )

    summary = module._summarize_events([event])

    assert len(summary["sync_candidates"]) == 1
    assert summary["sync_candidates"][0]["device_self_ms"] == 0.0
