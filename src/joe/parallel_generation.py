from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


@dataclass(frozen=True)
class ParallelChunkJob:
    index: int
    text: str
    destination: Path
    cache_key: str | None = None


def is_memory_exhaustion_error(error: BaseException) -> bool:
    """Recognize common PyTorch/CUDA/RAM allocation errors, including wrapped causes."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__.lower()
        message = str(current).lower()
        if (
            isinstance(current, MemoryError)
            or "outofmemory" in name
            or "out of memory" in message
            or "cannot allocate memory" in message
            or "can't allocate memory" in message
            or "not enough memory" in message
            or "std::bad_alloc" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def run_parallel_chunks(
    jobs: Sequence[ParallelChunkJob],
    generators: Sequence[Callable[[ParallelChunkJob], str | Path]],
    *,
    is_cancelled: Callable[[], bool],
    on_started: Callable[[ParallelChunkJob], None] | None = None,
    on_finished: Callable[[ParallelChunkJob, Path], None] | None = None,
    on_sequential_fallback: Callable[[], None] | None = None,
    cleanup_parallel: Callable[[], None] | None = None,
) -> tuple[dict[int, Path], bool]:
    """Run indexed chunks via independent generators, preserving original indices."""
    if not generators:
        raise ValueError("É necessário pelo menos um gerador de áudio.")

    results: dict[int, Path] = {}
    fallback_used = False
    cleanup_done = False

    def cleanup() -> None:
        nonlocal cleanup_done
        if not cleanup_done:
            if cleanup_parallel is not None:
                cleanup_parallel()
            cleanup_done = True

    def execute_one(job, generator):
        if is_cancelled():
            return Path()
        if on_started is not None:
            on_started(job)
        result = Path(generator(job))
        results[job.index] = result
        if on_finished is not None:
            on_finished(job, result)
        return result

    try:
        worker_count = min(len(generators), len(jobs))
        if worker_count <= 1:
            for job in jobs:
                if is_cancelled():
                    break
                execute_one(job, generators[0])
            return results, False

        position = 0
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="joe-tts-chunk") as executor:
            while position < len(jobs) and not is_cancelled():
                batch = list(jobs[position:position + worker_count])
                pending = {}
                for offset, job in enumerate(batch):
                    if is_cancelled():
                        break
                    if on_started is not None:
                        on_started(job)
                    pending[executor.submit(generators[offset], job)] = job

                failures = []
                for future in as_completed(pending):
                    job = pending[future]
                    try:
                        result = Path(future.result())
                    except BaseException as exc:  # noqa: BLE001
                        failures.append((job, exc))
                        continue
                    results[job.index] = result
                    if on_finished is not None:
                        on_finished(job, result)

                position += len(batch)
                if not failures:
                    continue

                non_memory_failures = [
                    (job, error) for job, error in failures
                    if not is_memory_exhaustion_error(error)
                ]
                if non_memory_failures:
                    raise non_memory_failures[0][1]
                if is_cancelled():
                    break

                fallback_used = True
                if on_sequential_fallback is not None:
                    on_sequential_fallback()
                cleanup()
                for job, _error in failures:
                    if is_cancelled():
                        break
                    execute_one(job, generators[0])
                for job in jobs[position:]:
                    if is_cancelled():
                        break
                    execute_one(job, generators[0])
                break

        return results, fallback_used
    finally:
        cleanup()
