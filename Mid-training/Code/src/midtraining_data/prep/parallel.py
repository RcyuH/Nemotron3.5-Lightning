"""Ordered, bounded CPU document preparation; packing stays in the parent."""

from __future__ import annotations

from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import logging
import multiprocessing
import os
import pickle

from .adapters import build_document
from .errors import InvalidRecord, SampleFailure, failure
from .masks import TokenDocument

logger = logging.getLogger(__name__)
_tokenizer = None
_template = None


def _initialize_worker(tokenizer_path: str, template: str):
    from transformers import AutoTokenizer

    global _tokenizer, _template
    _tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    _template = template


def _build(row, meta, location, source, tokenizer, template):
    for value in (row, meta):
        if isinstance(value, InvalidRecord):
            return failure(row, source, location, value.error_type, value.message)
    try:
        return build_document(row, meta, location, source, tokenizer, template)
    except (MemoryError, OSError):
        raise
    except Exception as exc:
        return failure(row, source, location, type(exc).__name__, str(exc))


def _worker(payload: bytes):
    row, meta, location, source = pickle.loads(payload)
    doc = _build(row, meta, location, source, _tokenizer, _template)
    if isinstance(doc, SampleFailure):
        return doc
    # Compact IPC/results waiting behind an earlier long document. Convert back
    # to the existing list contract only when the parent consumes this result.
    return doc.id, array("q", doc.input_ids), bytes(doc.token_mask), doc.provenance


def _ordered_results(executor, payloads, *, max_count: int, max_bytes: int):
    """Bound submitted-but-not-consumed work, including out-of-order results.

    Bytes measure serialized INPUT, not process RSS. One lookahead payload is
    retained. A record larger than max_bytes runs alone to avoid deadlock.
    """
    pending = deque()
    buffered_bytes = 0
    lookahead = None
    exhausted = False
    iterator = iter(payloads)
    try:
        while True:
            while not exhausted and len(pending) < max_count:
                if lookahead is None:
                    try:
                        lookahead = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                size = len(lookahead)
                if pending and buffered_bytes + size > max_bytes:
                    break
                pending.append((executor.submit(_worker, lookahead), size))
                buffered_bytes += size
                lookahead = None
            if not pending:
                break
            future, size = pending.popleft()
            result = future.result()
            buffered_bytes -= size
            yield result
            del result, future
    finally:
        for future, _ in pending:
            future.cancel()


class DocumentBuilder:
    def __init__(self, cfg, tokenizer, template, executor=None):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.template = template
        self.executor = executor

    def documents(self, rows, source):
        if self.executor is None:
            for row, meta, location in rows:
                yield _build(row, meta, location, source, self.tokenizer, self.template)
            return
        payloads = (
            pickle.dumps(
                (row, meta, location, source), protocol=pickle.HIGHEST_PROTOCOL
            )
            for row, meta, location in rows
        )
        results = _ordered_results(
            self.executor,
            payloads,
            max_count=self.cfg.max_in_flight or 2 * self.cfg.num_workers,
            max_bytes=self.cfg.max_in_flight_bytes,
        )
        try:
            for result in results:
                if isinstance(result, SampleFailure):
                    yield result
                else:
                    doc_id, ids, mask, provenance = result
                    yield TokenDocument(doc_id, ids.tolist(), list(mask), provenance)
        finally:
            results.close()


@contextmanager
def document_builder(cfg, tokenizer, template):
    if cfg.num_workers == 1:
        yield DocumentBuilder(cfg, tokenizer, template)
        return
    # spawn avoids inheriting a previously initialized Rust tokenizer thread pool.
    # Set before spawn (numpy/Arrow can import before the worker initializer).
    limits = {
        "TOKENIZERS_PARALLELISM": "false",
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    previous = {key: os.environ.get(key) for key in limits}
    os.environ.update(limits)
    logger.info(
        "Document workers=%d, max_in_flight=%d, input queue budget=%d bytes",
        cfg.num_workers,
        cfg.max_in_flight or 2 * cfg.num_workers,
        cfg.max_in_flight_bytes,
    )
    try:
        executor = ProcessPoolExecutor(
            max_workers=cfg.num_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(str(cfg.output / "tokenizer"), template),
        )
        try:
            yield DocumentBuilder(cfg, tokenizer, template, executor)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
