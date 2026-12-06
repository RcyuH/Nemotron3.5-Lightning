from __future__ import annotations

import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from midtraining_data.analysis.samples import (
    SampleLengthCounter,
    TokenCounter,
    iter_samples,
    split_text_by_token_limit,
)


def make_tokenizer():
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["Xin chào Việt Nam 😀. def main(): return 42\n" * 20],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<unk>"],
        ),
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")


def test_split_is_lossless_and_bounded():
    tokenizer = make_tokenizer()
    text = ("Xin chào Việt Nam 😀. def main(): return 42\n" * 20).strip()
    chunks = split_text_by_token_limit(text, "sample", tokenizer, 23)
    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(chunk.tokens <= 23 for chunk in chunks)
    assert [chunk.id for chunk in chunks] == [
        f"sample::chunk-{i:05d}" for i in range(len(chunks))
    ]


def test_length_counter_streams_jsonl(tmp_path):
    path = tmp_path / "issue_pr" / "part.jsonl"
    path.parent.mkdir()
    path.write_text(
        "".join(
            json.dumps({"id": f"x{i}", "text": "one two three"}) + "\n"
            for i in range(2)
        ),
        encoding="utf-8",
    )
    records, summaries = SampleLengthCounter(
        TokenCounter(estimator="words"), threshold=2
    ).scan([path])
    assert [record.tokens for record in records] == [3, 3]
    assert summaries[path.resolve().as_posix()].over_threshold == 2


def test_invalid_rows_can_be_skipped(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        '{"id":"ok","text":"yes"}\nnot-json\n{"id":"bad"}\n',
        encoding="utf-8",
    )
    rows = list(iter_samples(path, on_error="skip"))
    assert rows == [(1, {"id": "ok", "text": "yes"})]


def test_pretty_printed_legacy_object_is_supported(tmp_path):
    path = tmp_path / "legacy.jsonl"
    path.write_text(
        json.dumps({"id": "legacy", "text": "hello"}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert list(iter_samples(path)) == [(1, {"id": "legacy", "text": "hello"})]
