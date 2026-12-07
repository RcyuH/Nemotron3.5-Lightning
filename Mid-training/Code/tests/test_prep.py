from __future__ import annotations

import ast
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast

from midtraining_data.prep.adapters import build_document, normalized_chat
from midtraining_data.prep.config import PrepConfig, SourceConfig, TokenizerConfig
from midtraining_data.prep.masks import (
    TokenDocument,
    checked_spans,
    split_raw_document,
    tokenize_text,
)
from midtraining_data.prep.packing import materialize, pack_buffer
from midtraining_data.prep.pipeline import prepare, template_text
from midtraining_data.prep.validation import inspect_pack, validate_prepared


@pytest.fixture
def tokenizer(tmp_path):
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["Xin chào Việt Nam 😀. Context answer tool result. def main(): return 42\n"],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<unk>", "<eos>", "<pad>", "<|im_start|>", "<|im_end|>"],
        ),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tok.save_pretrained(tmp_path / "tokenizer")
    return tok


def config(tmp_path, **kwargs):
    return PrepConfig(
        output=tmp_path / "prepared",
        tokenizer=TokenizerConfig(name=str(tmp_path / "tokenizer")),
        sources=[
            SourceConfig(
                name="raw", format="raw_text", paths=[str(tmp_path / "raw.jsonl")]
            )
        ],
        sequence_length=256,
        packing_buffer_tokens=512,
        packs_per_shard=2,
        row_group_size=1,
        **kwargs,
    )


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def test_unicode_byte_spans_and_whole_text_tokenization(tokenizer):
    text = "Context 😀\nXin chào Việt Nam"
    cut = len("Context 😀\n".encode())
    spans = [
        {"start": 0, "end": cut, "loss": False},
        {"start": cut, "end": len(text.encode()), "loss": True},
    ]
    ids, mask, _ = tokenize_text(tokenizer, text, spans)
    assert ids == tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.decode([t for t, m in zip(ids, mask) if m]) == "Xin chào Việt Nam"
    with pytest.raises(ValueError, match="boundaries"):
        checked_spans(
            "ế",
            [
                {"start": 0, "end": 1, "loss": False},
                {"start": 1, "end": 3, "loss": True},
            ],
        )


@pytest.mark.parametrize("num_offsets", [40, 68])
def test_mask_unsorted_unicode_offsets_against_character_oracle(num_offsets):
    text = "đỏ👩‍💻 Á.\n"
    policy = [True, True, False, False, False, True, False, True, False, True]
    assert len(policy) == len(text)
    byte_cursor = 0
    spans = []
    for char, loss in zip(text, policy):
        end = byte_cursor + len(char.encode())
        spans.append({"start": byte_cursor, "end": end, "loss": loss})
        byte_cursor = end
    offsets = [(a, b) for a in range(len(text) + 1) for b in range(a, len(text) + 1)]
    offsets = ([(1, 2), (1, 2)] + offsets[::-1])[:num_offsets]

    def tokenizer(*args, **kwargs):
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    _, mask, stats = tokenize_text(tokenizer, text, spans)
    assert mask == [int(a < b and all(policy[a:b])) for a, b in offsets]
    assert stats["boundary_masked_tokens"] == sum(
        len(set(policy[a:b])) > 1 for a, b in offsets
    )
    assert stats["zero_offset_tokens"] == sum(a == b for a, b in offsets)


def test_straddling_tokens_are_conservatively_masked():
    class MergedTokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": [10], "offset_mapping": [(0, 2)]}

    _, mask, stats = tokenize_text(
        MergedTokenizer(),
        "ab",
        [{"start": 0, "end": 1, "loss": False}, {"start": 1, "end": 2, "loss": True}],
    )
    assert mask == [0] and stats["boundary_masked_tokens"] == 1
    # Equal policies on adjacent spans must not discard a boundary-spanning token.
    assert tokenize_text(
        MergedTokenizer(),
        "ab",
        [{"start": 0, "end": 1, "loss": True}, {"start": 1, "end": 2, "loss": True}],
    )[1] == [1]


def trace():
    return [
        {"role": "system", "content": "Use tools carefully."},
        {"role": "user", "content": "Find a bug."},
        {
            "role": "assistant",
            "reasoning_content": "Inspect first.",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "SECRET_OBSERVATION_ONLY"},
        {"role": "assistant", "content": "Found it."},
        {"role": "user", "content": "Fix it now."},
        {
            "role": "assistant",
            "reasoning_content": "Keep the earlier context.",
            "content": "Fixed.",
        },
    ]


def test_complete_chat_mask_and_render_parity(tmp_path, tokenizer):
    cfg = config(tmp_path)
    src = SourceConfig(name="trace", format="messages", paths=["unused"])
    row = {
        "id": "trace1",
        "messages": trace(),
        "metadata": {"reference_patch": "DO_NOT_INCLUDE"},
    }
    doc = build_document(row, None, {}, src, tokenizer, template_text(cfg))
    all_text = tokenizer.decode(doc.input_ids)
    learned = tokenizer.decode([t for t, m in zip(doc.input_ids, doc.token_mask) if m])
    assert (
        "SECRET_OBSERVATION_ONLY" in all_text
        and "SECRET_OBSERVATION_ONLY" not in learned
    )
    assert "Find a bug" not in learned and "Use tools carefully" not in learned
    assert (
        "Inspect first." in learned and "Found it." in learned and "Fixed." in learned
    )
    assert "<tool_call>" in learned and "a.py" in learned
    assert "DO_NOT_INCLUDE" not in all_text
    msgs, tools = normalized_chat(row, src)
    template = template_text(cfg)
    uninstrumented = template.replace("{%- generation %}", "").replace(
        "{%- endgeneration %}", ""
    )
    original_ids = tokenizer.apply_chat_template(
        msgs,
        tools=tools,
        chat_template=uninstrumented,
        truncate_history_thinking=False,
        medium_effort=False,
        add_generation_prompt=False,
        enable_thinking=True,
        return_dict=True,
    )
    assert doc.input_ids == original_ids["input_ids"]


def test_huggingface_template_provenance_and_exact_patch(tmp_path):
    from midtraining_data.prep import pipeline

    root = Path(pipeline.__file__).parent / "templates"
    original = (root / "lightning35.upstream.jinja").read_bytes()
    patched = (root / "lightning35.jinja").read_bytes()
    provenance = json.loads((root / "lightning35.source.json").read_text())
    assert hashlib.sha256(original).hexdigest() == provenance["upstream_sha256"]
    assert hashlib.sha256(patched).hexdigest() == provenance["patched_sha256"]
    assert patched.count(b"{%- generation %}") == 1
    assert patched.count(b"{%- endgeneration %}") == 1
    assert (
        patched.replace(b"{%- generation %}", b"").replace(b"{%- endgeneration %}", b"")
        == original
    )
    assert template_text(config(tmp_path)) == patched.decode("utf-8")


def test_tool_validation(tmp_path):
    src = SourceConfig(name="traces", format="messages", paths=["unused"])
    msgs = trace()
    msgs[3].pop(
        "tool_call_id"
    )  # Published datasets may omit IDs for an unambiguous result.
    normalized_chat({"messages": msgs}, src)
    msgs[3]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="does not match"):
        normalized_chat({"messages": msgs}, src)
    with pytest.raises(ValueError, match="unfinished"):
        normalized_chat({"messages": trace()[:4]}, src)


def test_split_preserves_all_targets_once():
    original = TokenDocument("a", list(range(35)), [1] * 35)
    parts = list(split_raw_document(original, 16))
    assert [x for p in parts for x in p.input_ids[1:]] == original.input_ids[1:]
    assert parts[1].input_ids[0] == parts[0].input_ids[-1]


@pytest.mark.parametrize("alignment", [1, 2, 4, 8])
def test_pack_alignment_and_no_cross_document_targets(tmp_path, alignment):
    cfg = config(tmp_path, pad_to_multiple_of=alignment)
    docs = [
        TokenDocument("a", [10, 11, 12, 2], [0, 0, 1, 1]),
        TokenDocument("b", [20, 21, 22, 23, 2], [0, 1, 0, 1, 1]),
    ]
    row, meta = materialize(docs, cfg, eos_id=2)
    selected = []
    boundaries = row["seq_start_id"] + [len(row["input_ids"])]
    for start, end in zip(boundaries, boundaries[1:]):
        assert (end - start - 1) % alignment == 0
        assert row["loss_mask"][end - 1] == 0
        selected.extend(
            t
            for t, m in zip(
                row["input_ids"][start + 1 : end], row["loss_mask"][start : end - 1]
            )
            if m
        )
    assert selected == [12, 2, 21, 23, 2]
    assert meta["supervised_tokens"] == 5


def test_pack_deterministic_and_lossless(tmp_path):
    cfg = config(tmp_path)
    docs = [TokenDocument(str(i), list(range(i + 2)), [1] * (i + 2)) for i in range(30)]

    def result():
        return [
            [d.id for d in pack] for pack in pack_buffer(docs, cfg, random.Random(42))
        ]

    assert result() == result()
    assert sorted(x for pack in result() for x in pack) == sorted(d.id for d in docs)


@pytest.mark.parametrize("num_workers", [1, 2])
def test_pipeline_roundtrip_resume_and_corruption(tmp_path, tokenizer, num_workers):
    cfg = config(tmp_path, num_workers=num_workers, max_in_flight=3)
    write_jsonl(
        tmp_path / "raw.jsonl",
        [{"id": f"r{i}", "text": "Hello Việt Nam " * 20} for i in range(12)],
    )
    text = "Context 😀\nAnswer Việt Nam"
    root, aux = tmp_path / "final", tmp_path / "aux"
    write_jsonl(root / "part.jsonl", [{"id": "masked", "text": text}])
    write_jsonl(
        aux / "provenance/part.jsonl",
        [
            {
                "id": "masked",
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "loss_spans": [
                    {"start": 0, "end": len("Context 😀\n".encode()), "loss": False},
                    {
                        "start": len("Context 😀\n".encode()),
                        "end": len(text.encode()),
                        "loss": True,
                    },
                ],
            }
        ],
    )
    write_jsonl(tmp_path / "traces.jsonl", [{"id": "t", "messages": trace()}])
    write_jsonl(
        tmp_path / "logs.jsonl",
        [
            {
                "id": "l",
                "text": "log target",
                "loss_spans": [
                    {"start": 0, "end": 4, "loss": False},
                    {"start": 4, "end": 10, "loss": True},
                ],
            }
        ],
    )
    cfg.sources += [
        SourceConfig(
            name="masked",
            format="masked_text",
            paths=[str(root / "part.jsonl")],
            final_root=root,
            auxiliary_root=aux,
        ),
        SourceConfig(
            name="trace", format="messages", paths=[str(tmp_path / "traces.jsonl")]
        ),
        SourceConfig(
            name="logs",
            format="build_ci_logs",
            paths=[str(tmp_path / "logs.jsonl")],
            log_loss_policy="explicit_spans",
        ),
    ]
    cfg.sequence_length = 2048
    manifest = prepare(cfg)
    assert validate_prepared(cfg.output)["documents"] == 15
    preview = inspect_pack(cfg.output, "masked", max_tokens=100)
    assert preview["preview"][0]["target_preview"]
    assert prepare(cfg, resume=True) == manifest
    cfg.progress = "off"
    cfg.progress_interval_seconds = 0.1
    assert (
        prepare(cfg, resume=True) == manifest
    )  # Display settings do not change run identity.
    if num_workers > 1:
        serial = cfg.model_copy(
            update={"output": tmp_path / "serial", "num_workers": 1}
        )
        reference = prepare(serial)
        assert manifest["sources"] == reference["sources"]
        # Ordered token IDs, masks, packs and provenance are unchanged across workers.
        for src in cfg.sources:
            for path in (cfg.output / src.name).iterdir():
                if path.name != "receipt.json":
                    assert (
                        path.read_bytes()
                        == (serial.output / src.name / path.name).read_bytes()
                    )
    with pytest.raises(FileExistsError, match="already"):
        prepare(cfg)
    cfg.seed += 1
    with pytest.raises(ValueError, match="fingerprint"):
        prepare(cfg, resume=True)
    cfg.seed -= 1
    part = next((cfg.output / "raw").glob("*.parquet"))
    with part.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        validate_prepared(cfg.output)


@pytest.mark.parametrize("num_workers", [1, 2])
def test_oversize_error_drop_and_split(tmp_path, tokenizer, num_workers):
    write_jsonl(tmp_path / "raw.jsonl", [{"id": "big", "text": "raw input " * 300}])
    cfg = config(
        tmp_path,
        num_workers=num_workers,
        max_in_flight_bytes=1,
        sample_error_policy="raise",
    )
    cfg.sequence_length = 32
    with pytest.raises(ValueError, match="exceed capacity"):
        prepare(cfg)
    assert not (cfg.output / "raw").exists()
    cfg.output = tmp_path / "drop"
    cfg.sources[0].oversize = "drop"
    cfg.sources[0].allow_empty = True
    assert prepare(cfg)["sources"][0]["stats"]["dropped_oversize"] == 1
    assert validate_prepared(cfg.output)["documents"] == 0
    cfg.output = tmp_path / "split"
    cfg.sources[0].oversize = "split_raw"
    stats = prepare(cfg)["sources"][0]["stats"]
    assert stats["split_records"] == 1 and stats["output_documents"] > 1
    assert (
        validate_prepared(cfg.output)["supervised_tokens"] == stats["supervised_tokens"]
    )


@pytest.mark.parametrize("num_workers", [1, 2])
def test_bad_sidecar_fails_before_publishing(tmp_path, tokenizer, num_workers):
    cfg = config(tmp_path, num_workers=num_workers, sample_error_policy="raise")
    root, aux = tmp_path / "final", tmp_path / "aux"
    write_jsonl(root / "x.jsonl", [{"id": "a", "text": "text"}])
    write_jsonl(aux / "provenance/x.jsonl", [{"id": "a", "text_sha256": "bad"}])
    cfg.sources = [
        SourceConfig(
            name="masked",
            format="masked_text",
            paths=[str(root / "x.jsonl")],
            final_root=root,
            auxiliary_root=aux,
        )
    ]
    with pytest.raises(ValueError, match="checksum"):
        prepare(cfg)
    assert not (cfg.output / "masked").exists()
    assert not (cfg.output / ".prep.lock").exists()
    assert not list(cfg.output.glob(".*.staging-*"))


@pytest.mark.parametrize("num_workers", [1, 2])
def test_duplicate_ids_fail_and_output_lock_is_respected(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers, sample_error_policy="raise")
    write_jsonl(
        tmp_path / "raw.jsonl",
        [{"id": "same", "text": "one"}, {"id": "same", "text": "two"}],
    )
    with pytest.raises(ValueError, match="UNIQUE"):
        prepare(cfg)
    assert not (cfg.output / "raw").exists()
    lock = cfg.output / ".prep.lock"
    lock.write_text("someone-else")
    with pytest.raises(RuntimeError, match="locked"):
        prepare(cfg, resume=True)
    assert lock.read_text() == "someone-else"


@pytest.mark.parametrize("num_workers", [1, 2])
def test_pipeline_carries_packs_across_buffers_and_input_shards(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers, packing_buffer_documents=1)
    rows = [{"id": str(i), "text": "Context answer"} for i in range(200)]
    write_jsonl(tmp_path / "part-a.jsonl", rows[:100])
    write_jsonl(tmp_path / "part-b.jsonl", rows[100:])
    cfg.sources[0].paths = [str(tmp_path / "part-*.jsonl")]
    manifest = prepare(cfg)
    stats = manifest["sources"][0]["stats"]
    assert stats["accepted_records"] == stats["output_documents"] == 200
    assert stats["packs"] < 20  # Old flush-on-every-buffer produced 200 packs here.
    assert stats["packing_efficiency"] > 0.8
    assert stats["packing_emitted_pressure"] == 0
    assert stats["packing_emitted_tail"] <= 1
    assert stats["packing_rounds"] == 200
    assert validate_prepared(cfg.output)["documents"] == 200


def test_model_slot_budget_not_unshifted_storage_length(tmp_path):
    cfg = config(tmp_path)
    cfg.sequence_length = 16
    docs = [TokenDocument(str(i), list(range(9)), [1] * 9) for i in range(2)]
    packs = list(pack_buffer(docs, cfg, random.Random(1)))
    assert len(packs) == 1
    row, metadata = materialize(packs[0], cfg, eos_id=2)
    assert len(row["input_ids"]) == 18 and metadata["model_slots"] == 16


@pytest.mark.parametrize("num_workers", [1, 2])
def test_skip_bad_samples_and_preserve_good_records(
    tmp_path, tokenizer, num_workers, capsys
):
    cfg = config(tmp_path, num_workers=num_workers, progress="log")
    raw = tmp_path / "raw.jsonl"
    raw.write_bytes(
        b'{"id":"good1","text":"Hello"}\n'
        b"not json\n\n[]\n\xff\n"
        b'{"id":"bad-text","text":42}\n'
        b'{"id":"good1","text":"duplicate"}\n'
        + (json.dumps({"id": "big", "text": "x " * 1000}) + "\n").encode()
        + b'{"id":"good2","text":"world"}\n'
    )
    # Pilot inventory must count malformed lines without failing before prep.
    cfg.sources[0].max_records = 9
    manifest = prepare(cfg)
    stats = manifest["sources"][0]["stats"]
    assert stats["input_records"] == 9
    assert stats["accepted_records"] == 2
    assert stats["dropped_errors"] == 7
    assert stats["dropped_duplicate_ids"] == 1
    assert stats["dropped_oversize"] == 1
    assert validate_prepared(cfg.output)["documents"] == 2
    console = capsys.readouterr()
    assert console.out == ""
    assert (
        "9 samples" in console.err and "accepted=2 rejected=7 errors=7" in console.err
    )
    rejected = [
        json.loads(line)
        for line in (cfg.output / "raw/rejected.jsonl").read_text().splitlines()
    ]
    assert [r["row_index"] for r in rejected] == list(range(1, 8))
    assert all(r["error_type"] and r["error"] for r in rejected)
    assert prepare(cfg, resume=True) == manifest
    if num_workers == 2:
        serial = cfg.model_copy(
            update={"output": tmp_path / "serial", "num_workers": 1}
        )
        assert prepare(serial)["sources"] == manifest["sources"]
        for path in (cfg.output / "raw").iterdir():
            if path.name != "receipt.json":
                assert (
                    path.read_bytes()
                    == (serial.output / "raw" / path.name).read_bytes()
                )


@pytest.mark.parametrize("num_workers", [1, 2])
def test_skip_sidecar_and_chat_errors_without_shifting_rows(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers)
    root, aux = tmp_path / "final", tmp_path / "aux"
    rows = [{"id": str(i), "text": "Answer"} for i in range(6)]
    write_jsonl(root / "data.jsonl", rows)
    sidecars = [
        {
            "id": str(i),
            "text_sha256": hashlib.sha256(b"Answer").hexdigest(),
            "loss_spans": [{"start": 0, "end": 6, "loss": True}],
        }
        for i in range(6)
    ]
    sidecars[2]["text_sha256"] = "incorrect"
    sidecars[3]["loss_spans"][0]["end"] = 3
    path = aux / "provenance/data.jsonl"
    write_jsonl(path, sidecars[:5])  # missing last sidecar
    lines = path.read_text().splitlines()
    lines[1] = "broken JSON"
    path.write_text("\n".join(lines) + "\n")
    # A bad main-data row consumes its paired sidecar as well.
    write_jsonl(root / "extra.jsonl", [{"id": "extra", "text": "Answer"}])
    (root / "extra.jsonl").write_bytes(
        b"broken JSON\n" + (root / "extra.jsonl").read_bytes()
    )
    write_jsonl(
        aux / "provenance/extra.jsonl",
        [sidecars[0], dict(sidecars[0], id="extra"), sidecars[0]],
    )
    write_jsonl(
        tmp_path / "chat.jsonl",
        [
            {"id": "bad-chat", "messages": [{"role": "user", "content": "unfinished"}]},
            {
                "id": "ok-chat",
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ],
            },
        ],
    )
    write_jsonl(
        tmp_path / "ci.jsonl",
        [
            {"id": "bad-ci", "text": "log"},
            {
                "id": "ok-ci",
                "text": "log",
                "loss_spans": [{"start": 0, "end": 3, "loss": True}],
            },
        ],
    )
    cfg.sources = [
        SourceConfig(
            name="masked",
            format="masked_text",
            paths=[str(root / "*.jsonl")],
            final_root=root,
            auxiliary_root=aux,
        ),
        SourceConfig(
            name="chat", format="messages", paths=[str(tmp_path / "chat.jsonl")]
        ),
        SourceConfig(
            name="ci",
            format="build_ci_logs",
            paths=[str(tmp_path / "ci.jsonl")],
            log_loss_policy="explicit_spans",
        ),
    ]
    manifest = prepare(cfg)
    assert [s["stats"]["dropped_errors"] for s in manifest["sources"]] == [6, 1, 1]
    assert validate_prepared(cfg.output)["documents"] == 5
    entries = [
        json.loads(line)
        for p in (cfg.output / "masked").glob("*.provenance.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert sorted(d["id"] for p in entries for d in p["documents"]) == [
        "0",
        "4",
        "extra",
    ]


@pytest.mark.parametrize("num_workers", [1, 2])
def test_all_bad_source_does_not_stop_following_source(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers)
    write_jsonl(tmp_path / "raw.jsonl", [{"id": "broken", "text": None}])
    write_jsonl(tmp_path / "good.jsonl", [{"id": "ok", "text": "Hello"}])
    cfg.sources.append(
        SourceConfig(
            name="good", format="raw_text", paths=[str(tmp_path / "good.jsonl")]
        )
    )
    manifest = prepare(cfg)
    assert manifest["sources"][0]["stats"]["dropped_errors"] == 1
    assert validate_prepared(cfg.output)["documents"] == 1


@pytest.mark.parametrize("num_workers,max_records", [(1, None), (2, None), (1, 1)])
def test_missing_sidecar_shard_is_skipped_before_inventory(
    tmp_path, tokenizer, num_workers, max_records
):
    cfg = config(tmp_path, num_workers=num_workers)
    root, aux = tmp_path / "final", tmp_path / "aux"
    # The missing shard sorts first and must not consume the pilot row budget.
    write_jsonl(root / "a.jsonl", [{"id": "missing", "text": "Hello"}])
    write_jsonl(root / "b.jsonl", [{"id": "good", "text": "Hello"}])
    meta = {
        "id": "good",
        "text_sha256": hashlib.sha256(b"Hello").hexdigest(),
        "loss_spans": [{"start": 0, "end": 5, "loss": True}],
    }
    write_jsonl(aux / "provenance/b.jsonl", [meta])
    cfg.sources = [
        SourceConfig(
            name="masked",
            format="masked_text",
            paths=[str(root / "*.jsonl")],
            final_root=root,
            auxiliary_root=aux,
            max_records=max_records,
        )
    ]
    manifest = prepare(cfg)
    stats = manifest["sources"][0]["stats"]
    assert stats["skipped_missing_sidecar_shards"] == 1
    assert stats["input_records"] == stats["accepted_records"] == 1
    assert stats["dropped_errors"] == 0  # no invented sample count for an unread shard
    report = cfg.output / "masked/rejected_shards.jsonl"
    rejected = [json.loads(line) for line in report.read_text().splitlines()]
    assert len(rejected) == 1
    assert rejected[0]["path"] == str(root / "a.jsonl")
    assert rejected[0]["sidecar_path"] == str(aux / "provenance/a.jsonl")
    assert rejected[0]["reason"] == "missing_sidecar"
    run = json.loads((cfg.output / "run.json").read_text())
    assert run["inputs"][0]["skipped_shards"] == rejected
    assert {f["path"] for f in run["inputs"][0]["files"]} == {
        str(root / "b.jsonl"),
        str(aux / "provenance/b.jsonl"),
    }
    assert validate_prepared(cfg.output)["documents"] == 1
    assert prepare(cfg, resume=True) == manifest
    # Restoring a previously missing sidecar changes the effective input set.
    write_jsonl(aux / "provenance/a.jsonl", [dict(meta, id="missing")])
    with pytest.raises(ValueError, match="fingerprint"):
        prepare(cfg, resume=True)


def test_all_missing_sidecars_continue_and_strict_mode_fails(tmp_path, tokenizer):
    cfg = config(tmp_path)
    root, aux = tmp_path / "final", tmp_path / "aux"
    write_jsonl(root / "a.jsonl", [{"id": "missing", "text": "Hello"}])
    write_jsonl(tmp_path / "raw.jsonl", [{"id": "good", "text": "Hello"}])
    cfg.sources.insert(
        0,
        SourceConfig(
            name="masked",
            format="masked_text",
            paths=[str(root / "*.jsonl")],
            final_root=root,
            auxiliary_root=aux,
        ),
    )
    manifest = prepare(cfg)
    stats = manifest["sources"][0]["stats"]
    assert stats["input_records"] == stats["output_documents"] == 0
    assert stats["skipped_missing_sidecar_shards"] == 1
    assert validate_prepared(cfg.output)["documents"] == 1
    assert prepare(cfg, resume=True) == manifest
    cfg.output = tmp_path / "strict"
    cfg.sample_error_policy = "raise"
    with pytest.raises(FileNotFoundError):
        prepare(cfg)
    assert not (cfg.output / "run.json").exists()
    assert not (cfg.output / ".prep.lock").exists()


def test_missing_sidecar_filter_does_not_swallow_permission_errors(
    tmp_path, monkeypatch
):
    from midtraining_data.prep.pipeline import filter_missing_sidecars

    source = SourceConfig(
        name="masked",
        format="masked_text",
        paths=["unused"],
        final_root=tmp_path / "final",
        auxiliary_root=tmp_path / "aux",
    )

    def denied(self, *args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(PermissionError):
        filter_missing_sidecars(source, [tmp_path / "final/a.jsonl"], "skip")


@pytest.mark.parametrize("num_workers", [1, 2])
def test_build_ci_character_masks_roundtrip_and_error_skip(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers)
    text = "[00:01] Xin chào Việt Nam 😀\r\nBuild PASS"
    spans = [[0, 8], [text.index("😀"), text.index("😀") + 1]]
    rows = [
        {"id": "ci-good", "text": text, "masked_spans": spans},
        {"id": "ci-bad", "text": text, "masked_spans": [[0, len(text) + 1]]},
        {"id": "ci-missing", "text": text},
        {"id": "ci-all-masked", "text": text, "masked_spans": [[0, len(text)]]},
        {"id": "ci-no-mask", "text": "Build PASS", "masked_spans": []},
    ]
    write_jsonl(tmp_path / "ci.jsonl", rows)
    source = SourceConfig(
        name="ci",
        format="build_ci_logs",
        paths=[str(tmp_path / "ci.jsonl")],
        log_loss_policy="masked_spans",
    )
    cfg.sources = [source]
    doc = build_document(rows[0], None, {}, source, tokenizer, "unused")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    expected_mask = [
        int(b > a and not any(a < y and b > x for x, y in spans))
        for a, b in encoded["offset_mapping"]
    ]
    assert doc.input_ids == encoded["input_ids"] + [tokenizer.eos_token_id]
    assert doc.token_mask == expected_mask + [expected_mask[-1]]
    assert doc.provenance["masked_characters"] == 9
    full = build_document(rows[3], None, {}, source, tokenizer, "unused")
    assert not any(full.token_mask)  # EOS cannot create an artificial target.
    trailing = build_document(
        {"id": "tail", "text": text, "masked_spans": [[8, len(text)]]},
        None,
        {},
        source,
        tokenizer,
        "unused",
    )
    assert trailing.token_mask[-1] == 0
    manifest = prepare(cfg)
    stats = manifest["sources"][0]["stats"]
    assert stats["accepted_records"] == 2 and stats["dropped_errors"] == 2
    assert stats["dropped_no_targets"] == 1
    assert validate_prepared(cfg.output)["documents"] == 2
    assert prepare(cfg, resume=True) == manifest
    if num_workers == 2:
        serial = cfg.model_copy(
            update={"output": tmp_path / "serial", "num_workers": 1}
        )
        assert prepare(serial)["sources"] == manifest["sources"]
        for p in (cfg.output / "ci").iterdir():
            if p.name != "receipt.json":
                assert p.read_bytes() == (serial.output / "ci" / p.name).read_bytes()
    renamed = source.model_copy(
        update={"text_field": "log", "masked_spans_field": "ignore"}
    )
    mapped = build_document(
        {"id": "custom", "log": text, "ignore": spans},
        None,
        {},
        renamed,
        tokenizer,
        "unused",
    )
    assert mapped.input_ids == doc.input_ids and mapped.token_mask == doc.token_mask


@pytest.mark.parametrize("num_workers", [1, 2])
def test_multi_root_masked_source_shares_packs_ids_and_resume(
    tmp_path, tokenizer, num_workers
):
    cfg = config(tmp_path, num_workers=num_workers, packing_buffer_documents=1)
    text = "Context answer"
    pairs, paths = [], []
    for part in ("one", "two"):
        final, aux = tmp_path / part / "final", tmp_path / part / "aux"
        pairs.append({"final_root": final, "auxiliary_root": aux})
        paths.append(str(final / "**/*.jsonl"))
        rows = [{"id": part, "text": text}, {"id": "duplicate", "text": text}]
        write_jsonl(final / "issue_pr/nested/a.jsonl", rows)
        write_jsonl(
            aux / "provenance/issue_pr/nested/a.jsonl",
            [
                {
                    "id": row["id"],
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "loss_spans": [
                        {"start": 0, "end": 8, "loss": part == "one"},
                        {"start": 8, "end": len(text), "loss": True},
                    ],
                }
                for row in rows
            ],
        )
    # The second root has an unpaired shard: existing missing-sidecar skip still applies.
    write_jsonl(
        tmp_path / "two/final/issue_pr/z.jsonl", [{"id": "unpaired", "text": text}]
    )
    cfg.sources = [
        SourceConfig(
            name="combined", format="masked_text", paths=paths, root_pairs=pairs
        )
    ]
    manifest = prepare(cfg)
    assert len(manifest["sources"]) == 1
    stats = manifest["sources"][0]["stats"]
    assert stats["packs"] == 1
    assert stats["input_records"] == 4 and stats["accepted_records"] == 3
    assert stats["dropped_duplicate_ids"] == 1
    assert stats["skipped_missing_sidecar_shards"] == 1
    assert validate_prepared(cfg.output)["documents"] == 3
    meta = json.loads(
        next((cfg.output / "combined").glob("*.provenance.jsonl"))
        .read_text()
        .splitlines()[0]
    )
    documents = {doc["id"]: doc for doc in meta["documents"]}
    assert (
        documents["one"]["target_mask_sha256"] != documents["two"]["target_mask_sha256"]
    )
    assert (
        documents["one"]["provenance"]["path"] != documents["two"]["provenance"]["path"]
    )
    assert prepare(cfg, resume=True) == manifest
    # max_records is one source-wide limit, not per root.
    pilot = cfg.model_copy(deep=True)
    pilot.output = tmp_path / "pilot"
    pilot.sources[0].max_records = 1
    assert prepare(pilot)["sources"][0]["stats"]["input_records"] == 1
    if num_workers == 2:
        serial = cfg.model_copy(
            update={"output": tmp_path / "serial", "num_workers": 1}
        )
        assert prepare(serial)["sources"] == manifest["sources"]
        for path in (cfg.output / "combined").iterdir():
            if path.name != "receipt.json":
                assert (
                    path.read_bytes()
                    == (serial.output / "combined" / path.name).read_bytes()
                )
    cfg.sources[0].root_pairs[1].auxiliary_root = tmp_path / "different-aux"
    with pytest.raises(ValueError, match="fingerprint"):
        prepare(cfg, resume=True)


def test_log_policy_and_structured_oversize_are_explicit():
    with pytest.raises(ValueError, match="log_loss_policy"):
        SourceConfig(name="logs", format="build_ci_logs", paths=["unused"])
    with pytest.raises(ValueError, match="only valid for raw_text"):
        SourceConfig(
            name="traces", format="messages", paths=["unused"], oversize="split_raw"
        )


def test_real_tokenizer_chat_and_utf8(tmp_path):
    """Opt in with a local Base-tokenizer snapshot; never downloads in unit tests."""
    path = os.environ.get("MIDTRAINING_TEST_TOKENIZER")
    if not path:
        pytest.skip(
            "Set MIDTRAINING_TEST_TOKENIZER to run the real tokenizer integration test"
        )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    # Reuse assertions about all assistant turns, tool calls, and no reference leakage.
    test_complete_chat_mask_and_render_parity(tmp_path, tok)
    test_unicode_byte_spans_and_whole_text_tokenization(tok)
    cfg = config(tmp_path)
    src = SourceConfig(name="trace", format="messages", paths=["unused"])
    row = {
        "id": "vi",
        "messages": [
            {"role": "user", "content": "CONTEXT_ONLY 😀"},
            {"role": "assistant", "content": "Xin chào Việt Nam 😀"},
        ],
    }
    doc = build_document(row, None, {}, src, tok, template_text(cfg))
    learned = tok.decode([t for t, m in zip(doc.input_ids, doc.token_mask) if m])
    assert "Xin chào Việt Nam 😀" in learned and "CONTEXT_ONLY" not in learned


@pytest.mark.parametrize("pad_cu", [False, True])
def test_checked_in_bridge_collator_cpu_contract(tmp_path, pad_cu):
    """Execute actual checked-in pure-CPU collator methods, without CUDA imports.

    This is not a GPU/model test. Extracting methods avoids importing Bridge's
    distributed/model dependency graph on a CPU-only data-prep machine.
    """
    workspace = Path(__file__).resolve().parents[3]
    torch = pytest.importorskip("torch")
    bridge = workspace / "Megatron-Bridge/src/megatron/bridge/data"
    if not bridge.exists():
        pytest.skip("Adjacent Megatron-Bridge checkout is unavailable")
    methods = []
    selections = {
        "packing/gpt_sft.py": {"collate_fn", "_build_loss_mask", "_maybe_cast_to_list"},
        "datasets/gpt_sft.py": {"_collate_item"},
    }
    for path, names in selections.items():
        tree = ast.parse((bridge / path).read_text())
        methods.extend(
            n
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            for n in node.body
            if isinstance(n, ast.FunctionDef) and n.name in names
        )
    cls = ast.ClassDef(
        name="BridgeCollator", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    scope = {"np": np, "torch": torch}
    exec(compile(module, "<checked-in-bridge-collator>", "exec"), scope)
    collator = scope["BridgeCollator"]()
    cfg = config(tmp_path, pad_to_multiple_of=4)
    docs = [
        TokenDocument("a", [10, 11, 12, 2], [0, 0, 1, 1]),
        TokenDocument("b", [20, 21, 22, 23, 2], [0, 1, 0, 1, 1]),
    ]
    row, meta = materialize(docs, cfg, 2)
    collator.answer_only_loss = True
    collator.pad_to_max_length = True
    collator.max_seq_length = cfg.sequence_length
    collator._pad_seq_to_mult = cfg.alignment
    collator.pad_cu_seqlens = pad_cu
    collator.return_cu_seqlen = True
    collator.tokenizer = SimpleNamespace(eos_id=2)
    collator.pack_metadata = [
        {"max_samples_per_bin": 2, "dataset_max_seqlen": 4, "min_packed_seqlen": 8}
    ]
    batch = collator.collate_fn(
        [
            {
                "input_ids": row["input_ids"],
                "loss_mask": row["loss_mask"],
                "seq_boundaries": row["seq_start_id"] + [len(row["input_ids"])],
            }
        ]
    )
    learned = batch["labels"][batch["loss_mask"].bool()].tolist()
    assert learned == [12, 2, 21, 23, 2]
    assert batch["cu_seqlens_q"][0, :3].tolist() == [0, 3, 7]
    assert batch["cu_seqlens_q_padded"][0, :3].tolist() == [0, 4, 8]
    assert batch["padding_mask"][0, 3]
    assert batch["loss_mask"].sum().item() == meta["supervised_tokens"]
