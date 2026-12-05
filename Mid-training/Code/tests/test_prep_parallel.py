from __future__ import annotations

from concurrent.futures import Future
import os

import pytest

from midtraining_data.prep.config import PrepConfig
from midtraining_data.prep.parallel import _ordered_results


class RecordingExecutor:
    """All results finish immediately, but remain charged until consumed."""

    def __init__(self):
        self.tasks = []
        self.unconsumed = 0
        self.bytes = 0
        self.max_count = 0
        self.windows = []

    def submit(self, fn, payload):
        executor = self

        class Result(Future):
            def result(self):
                executor.unconsumed -= 1
                executor.bytes -= len(payload)
                return super().result()

        future = Result()
        future.set_result(payload)
        self.tasks.append(future)
        self.unconsumed += 1
        self.bytes += len(payload)
        self.max_count = max(self.max_count, self.unconsumed)
        self.windows.append((self.unconsumed, self.bytes))
        return future


@pytest.mark.parametrize("count,budget", [(3, 100), (8, 5), (1, 1)])
def test_bounded_ordered_results(count, budget):
    executor = RecordingExecutor()
    payloads = [b"first", b"second", b"x", b"y", b"large" * 100, b"last"]
    consumed = 0

    def inputs():
        nonlocal consumed
        for payload in payloads:
            consumed += 1
            yield payload

    results = _ordered_results(executor, inputs(), max_count=count, max_bytes=budget)
    for index, result in enumerate(results):
        assert result == payloads[index]
        assert consumed <= index + count + 1  # at most one lookahead
    assert executor.max_count <= count
    assert all(size <= budget or n == 1 for n, size in executor.windows)


def test_pending_work_cancelled_on_early_close():
    class Executor:
        def __init__(self):
            self.tasks = []

        def submit(self, fn, payload):
            f = Future()
            if not self.tasks:
                f.set_result(payload)
            self.tasks.append(f)
            return f

    executor = Executor()
    results = _ordered_results(executor, iter([b"a"] * 10), max_count=3, max_bytes=10)
    assert next(results) == b"a"
    results.close()
    assert len(executor.tasks) == 3
    assert all(f.cancelled() for f in executor.tasks[1:])


@pytest.mark.parametrize(
    "field", ["num_workers", "max_in_flight", "max_in_flight_bytes"]
)
def test_parallel_limits_must_be_positive(field):
    with pytest.raises(ValueError):
        PrepConfig.model_validate(
            {
                "output": "unused",
                field: 0,
                "sources": [{"name": "raw", "format": "raw_text", "paths": ["unused"]}],
            }
        )


def test_worker_environment_restored_on_error(tmp_path, monkeypatch):
    from midtraining_data.prep.parallel import document_builder

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    cfg = PrepConfig.model_validate(
        {
            "output": tmp_path,
            "num_workers": 2,
            "sources": [{"name": "raw", "format": "raw_text", "paths": ["unused"]}],
        }
    )
    with pytest.raises(RuntimeError, match="test"):
        with document_builder(cfg, None, ""):
            assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
            raise RuntimeError("test")
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"
    assert "RAYON_NUM_THREADS" not in os.environ


@pytest.mark.parametrize(
    "exception", [MemoryError("memory exhausted"), OSError("disk error")]
)
def test_system_errors_are_never_sample_rejections(monkeypatch, exception):
    from midtraining_data.prep import parallel
    from midtraining_data.prep.config import SourceConfig

    def broken(*args):
        raise exception

    monkeypatch.setattr(parallel, "build_document", broken)
    source = SourceConfig(name="raw", format="raw_text", paths=["unused"])
    with pytest.raises(type(exception)):
        parallel._build({"id": "x"}, None, {}, source, None, "")


def test_worker_crash_is_not_silently_skipped():
    from concurrent.futures.process import BrokenProcessPool

    class Executor:
        def submit(self, *args):
            future = Future()
            future.set_exception(BrokenProcessPool("worker died"))
            return future

    with pytest.raises(BrokenProcessPool):
        list(_ordered_results(Executor(), iter([b"a"]), max_count=1, max_bytes=10))
