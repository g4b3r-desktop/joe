from __future__ import annotations

import os
import subprocess
import sys
import textwrap


def test_parallel_scheduler_concurrency_and_fallback_in_isolated_process(tmp_path):
    script = textwrap.dedent(
        """
        import threading
        import tempfile
        from pathlib import Path

        from joe.parallel_generation import (
            ParallelChunkJob,
            is_memory_exhaustion_error,
            run_parallel_chunks,
        )

        root = Path(tempfile.mkdtemp(prefix="joe-parallel-tests-"))
        barrier = threading.Barrier(2, timeout=3)
        jobs = [
            ParallelChunkJob(4, "quarto", root / "part_4.wav"),
            ParallelChunkJob(1, "primeiro", root / "part_1.wav"),
        ]

        def make_generator(label):
            def generate(job):
                barrier.wait()
                job.destination.write_text(label, encoding="utf-8")
                return job.destination
            return generate

        results, fallback = run_parallel_chunks(
            jobs,
            [make_generator("worker-a"), make_generator("worker-b")],
            is_cancelled=lambda: False,
        )
        assert fallback is False
        assert results[4] == root / "part_4.wav"
        assert results[1] == root / "part_1.wav"
        assert (root / "part_4.wav").read_text(encoding="utf-8") == "worker-a"
        assert (root / "part_1.wav").read_text(encoding="utf-8") == "worker-b"

        jobs = [
            ParallelChunkJob(1, "um", root / "one.wav"),
            ParallelChunkJob(2, "dois", root / "two.wav"),
            ParallelChunkJob(3, "três", root / "three.wav"),
        ]
        primary_calls, secondary_calls, cleanup_calls = [], [], []

        def primary(job):
            primary_calls.append(job.index)
            job.destination.write_text(str(job.index), encoding="utf-8")
            return job.destination

        def secondary(job):
            secondary_calls.append(job.index)
            raise RuntimeError("CUDA out of memory")

        results, fallback = run_parallel_chunks(
            jobs,
            [primary, secondary],
            is_cancelled=lambda: False,
            cleanup_parallel=lambda: cleanup_calls.append("released"),
        )
        assert fallback is True
        assert results == {
            1: root / "one.wav",
            2: root / "two.wav",
            3: root / "three.wav",
        }
        assert primary_calls == [1, 2, 3]
        assert secondary_calls == [2]
        assert cleanup_calls == ["released"]

        jobs = [
            ParallelChunkJob(1, "um", root / "one-error.wav"),
            ParallelChunkJob(2, "dois", root / "two-error.wav"),
        ]
        def primary_ok(job):
            job.destination.write_text("ok", encoding="utf-8")
            return job.destination
        def decoder_failure(_job):
            raise RuntimeError("erro do decoder")
        try:
            run_parallel_chunks(
                jobs, [primary_ok, decoder_failure],
                is_cancelled=lambda: False,
            )
        except RuntimeError as exc:
            assert "erro do decoder" in str(exc)
        else:
            raise AssertionError("Non-memory failures must propagate")

        assert is_memory_exhaustion_error(MemoryError())
        assert is_memory_exhaustion_error(
            RuntimeError("DefaultCPUAllocator: can't allocate memory")
        )
        assert is_memory_exhaustion_error(RuntimeError("CUDA out of memory"))
        assert not is_memory_exhaustion_error(
            RuntimeError("unexpected decoder failure")
        )
        """
    )
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        item for item in (existing, "src") if item
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, (
        "Parallel scheduler subprocess failed.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
