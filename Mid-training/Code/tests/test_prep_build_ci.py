from __future__ import annotations

import copy

import pytest

from midtraining_data.prep.adapters import build_document
from midtraining_data.prep.build_ci import masked_char_spans
from midtraining_data.prep.config import SourceConfig
from midtraining_data.prep.masks import tokenize_text


@pytest.mark.parametrize(
    "text,masked,expected",
    [
        ("abc", [], [{"start": 0, "end": 3, "loss": True}]),
        ("abc", [[0, 3]], [{"start": 0, "end": 3, "loss": False}]),
        (
            "abc",
            [[1, 2]],
            [
                {"start": 0, "end": 1, "loss": True},
                {"start": 1, "end": 2, "loss": False},
                {"start": 2, "end": 3, "loss": True},
            ],
        ),
        ("", [], []),
        ("abc", [[0, 0], [3, 3]], [{"start": 0, "end": 3, "loss": True}]),
        (
            "Aế😀Z",
            [[1, 3]],
            [
                {"start": 0, "end": 1, "loss": True},
                {"start": 1, "end": 8, "loss": False},
                {"start": 8, "end": 9, "loss": True},
            ],
        ),
        (
            "a\r\nb",
            [[1, 3]],
            [
                {"start": 0, "end": 1, "loss": True},
                {"start": 1, "end": 3, "loss": False},
                {"start": 3, "end": 4, "loss": True},
            ],
        ),
    ],
)
def test_character_spans_to_byte_partition(text, masked, expected):
    original = copy.deepcopy(masked)
    spans, stats = masked_char_spans(text, masked)
    assert spans == expected
    assert stats["span_offset_unit"] == "unicode_code_points"
    assert masked == original


def test_union_of_unsorted_overlapping_and_adjacent_spans():
    spans, stats = masked_char_spans(
        "abcdefgh", [[4, 6], [1, 3], [2, 4], [1, 3], [8, 8]]
    )
    assert spans == [
        {"start": 0, "end": 1, "loss": True},
        {"start": 1, "end": 6, "loss": False},
        {"start": 6, "end": 8, "loss": True},
    ]
    assert stats["masked_characters"] == 5
    assert stats["masked_spans_input_count"] == 5
    assert stats["masked_spans_merged_count"] == 1


@pytest.mark.parametrize(
    "value",
    [
        None,
        "[]",
        {},
        [None],
        [[1]],
        [[0, 1, 2]],
        [[True, 1]],
        [[0, 1.0]],
        [["0", 1]],
        [[-1, 1]],
        [[2, 1]],
        [[0, 4]],
    ],
)
def test_malformed_spans_reject_sample(value):
    with pytest.raises(ValueError, match="masked_spans"):
        masked_char_spans("abc", value)


def test_boundary_token_is_masked_without_retokenizing():
    class Tokenizer:
        def __init__(self):
            self.calls = 0

        def __call__(self, text, **kwargs):
            self.calls += 1
            assert text == "abcd"
            return {"input_ids": [1, 2], "offset_mapping": [(0, 3), (3, 4)]}

    tokenizer = Tokenizer()
    spans, _ = masked_char_spans("abcd", [[1, 2]])
    ids, mask, stats = tokenize_text(tokenizer, "abcd", spans)
    assert ids == [1, 2] and mask == [0, 1]
    assert stats["boundary_masked_tokens"] == 1
    assert tokenizer.calls == 1


def test_zero_width_token_and_missing_field_are_not_supervised():
    class Tokenizer:
        eos_token_id = 9

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2], "offset_mapping": [(0, 0), (0, 1)]}

    source = SourceConfig(
        name="ci",
        format="build_ci_logs",
        paths=["unused"],
        log_loss_policy="masked_spans",
        append_eos=False,
    )
    doc = build_document(
        {"id": "ok", "text": "x", "masked_spans": []},
        None,
        {},
        source,
        Tokenizer(),
        "unused",
    )
    assert doc.token_mask == [0, 1]
    with pytest.raises(ValueError, match="masked_spans"):
        build_document(
            {"id": "bad", "text": "x"}, None, {}, source, Tokenizer(), "unused"
        )
