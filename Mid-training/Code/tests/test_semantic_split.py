from __future__ import annotations

import hashlib

from midtraining_data.analysis.semantic import (
    build_chunk_auxiliary,
    project_loss_spans,
    split_semantically,
)


class TinyTokenizer:
    is_fast = True

    def __call__(self, text, add_special_tokens=False, **kwargs):
        # One token per character makes boundary and budget assertions exact.
        output = {"input_ids": list(range(len(text)))}
        if kwargs.get("return_offsets_mapping"):
            output["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return output


def spans_for(text, entries):
    spans = []
    for start, end, kind in entries:
        spans.append(
            {"start": start, "end": end, "kind": kind, "loss": kind != "header"}
        )
    assert spans[-1]["end"] == len(text.encode())
    return spans


def sequential_spans(text, pieces):
    spans = []
    offset = 0
    for piece, kind in pieces:
        end = offset + len(piece.encode())
        spans.append(
            {"start": offset, "end": end, "kind": kind, "loss": kind != "header"}
        )
        offset = end
    assert offset == len(text.encode())
    return spans


def test_repository_splits_only_between_file_units():
    text = "META\nFILE a\nAAAA\nFILE b\nBBBB\n"
    spans = sequential_spans(
        text,
        [
            ("META\n", "section_header"),
            ("FILE a\n", "file_header"),
            ("AAAA\n", "file_content"),
            ("FILE b\n", "file_header"),
            ("BBBB\n", "file_content"),
        ],
    )
    chunks = split_semantically(text, "repo", "repository", spans, TinyTokenizer(), 20)
    assert [chunk.text for chunk in chunks] == [
        "META\nFILE a\nAAAA\n",
        "FILE b\nBBBB\n",
    ]
    assert all(chunk.tokens <= 20 for chunk in chunks)


def test_evolution_splits_between_commits():
    text = "META\nINITIAL\nC1\nDIFF1\nC2\nDIFF2\nFINAL\n"
    spans = sequential_spans(
        text,
        [
            ("META\n", "section_header"),
            ("INITIAL\n", "initial_state"),
            ("C1\n", "commit_header"),
            ("DIFF1\n", "diff"),
            ("C2\n", "commit_header"),
            ("DIFF2\n", "diff"),
            ("FINAL\n", "final_state"),
        ],
    )
    chunks = split_semantically(
        text, "hist", "diff_evolution", spans, TinyTokenizer(), 14
    )
    assert [chunk.text for chunk in chunks] == [
        "META\nINITIAL\n",
        "C1\nDIFF1\n",
        "C2\nDIFF2\n",
        "FINAL\n",
    ]


def test_projected_auxiliary_spans_and_hash():
    text = "header\nbody\n"
    spans = [
        {"start": 0, "end": 7, "loss": False, "kind": "header"},
        {"start": 7, "end": len(text.encode()), "loss": True, "kind": "body"},
    ]
    projected = project_loss_spans(spans, 7, len(text.encode()))
    assert projected == [{"start": 0, "end": 5, "loss": True, "kind": "body"}]
    chunk = split_semantically(text, "x", "repository", spans, TinyTokenizer(), 100)[0]
    aux = build_chunk_auxiliary(
        {"id": "x", "loss_spans": spans, "attributes": {}}, chunk, spans
    )
    assert aux["id"] == "x"
    assert aux["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
