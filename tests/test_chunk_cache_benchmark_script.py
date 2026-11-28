from pathlib import Path


def test_terminal_chunk_cache_benchmark_script_is_valid_python():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "benchmark_chunk_cache_gui.py"
    )
    source = script.read_text(encoding="utf-8")
    compile(source, str(script), "exec")
