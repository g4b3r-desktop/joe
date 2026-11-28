from __future__ import annotations

import threading

import pytest

from joe.parallel_generation import ParallelChunkJob, run_parallel_chunks


def test_parallel_chunks_run_concurrently_and_keep_original_indices(tmp_path):
    barrier = threading.Barrier(2, timeout=3)
    jobs = [
        ParallelChunkJob(4, "quarto", tmp_path / "part_4.wav"),
        ParallelChunkJob(1, "primeiro", tmp_path / "part_1.wav"),
    ]

    def make_generator(label):
        def generate(job):
            barrier.wait()
            job.destination.write_text(label, encoding="utf-8")
            return job.destination
        return generate

    results, fallback = run_parallel_chunks(
        jobs, [make_generator("worker-a"), make_generator("worker-b")],
        is_cancelled=lambda: False,
    )
    assert fallback is False
    assert results[4] == tmp_path / "part_4.wav"
    assert results[1] == tmp_path / "part_1.wav"
    assert (tmp_path / "part_4.wav").read_text(encoding="utf-8") == "worker-a"
    assert (tmp_path / "part_1.wav").read_text(encoding="utf-8") == "worker-b"


def test_parallel_chunks_fall_back_to_sequential_after_out_of_memory(tmp_path):
    jobs = [
        ParallelChunkJob(1, "um", tmp_path / "one.wav"),
        ParallelChunkJob(2, "dois", tmp_path / "two.wav"),
        ParallelChunkJob(3, "três", tmp_path / "three.wav"),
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
        jobs, [primary, secondary], is_cancelled=lambda: False,
        cleanup_parallel=lambda: cleanup_calls.append("released"),
    )
    assert fallback is True
    assert results == {
        1: tmp_path / "one.wav",
        2: tmp_path / "two.wav",
        3: tmp_path / "three.wav",
    }
    assert primary_calls == [1, 2, 3]
    assert secondary_calls == [2]
    assert cleanup_calls == ["released"]


def test_parallel_chunks_propagate_non_memory_errors(tmp_path):
    jobs = [
        ParallelChunkJob(1, "um", tmp_path / "one.wav"),
        ParallelChunkJob(2, "dois", tmp_path / "two.wav"),
    ]

    def primary(job):
        job.destination.write_text("ok", encoding="utf-8")
        return job.destination

    def secondary(_job):
        raise RuntimeError("erro do decoder")

    with pytest.raises(RuntimeError, match="erro do decoder"):
        run_parallel_chunks(jobs, [primary, secondary], is_cancelled=lambda: False)



def test_memory_exhaustion_detection_includes_builtin_and_cpu_allocator_errors():
    from joe.parallel_generation import is_memory_exhaustion_error

    assert is_memory_exhaustion_error(MemoryError())
    assert is_memory_exhaustion_error(
        RuntimeError("DefaultCPUAllocator: can't allocate memory")
    )
    assert is_memory_exhaustion_error(RuntimeError("CUDA out of memory"))
    assert not is_memory_exhaustion_error(RuntimeError("unexpected decoder failure"))
