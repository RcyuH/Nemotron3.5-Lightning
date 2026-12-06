"""Exercise the standalone notebook's actual helper cell, not a duplicate implementation."""

import copy
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from midtraining_data.prep.config import PrepConfig, SourceConfig
from midtraining_data.prep.masks import TokenDocument
from midtraining_data.prep.packing import SCHEMA, materialize


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/inspect_packed_data.ipynb"


@pytest.fixture
def notebook():
    pytest.importorskip("IPython")
    nb = json.loads(NOTEBOOK.read_text())
    namespace = {}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"<notebook cell {i}>", "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
            if "EXPECTED_SCHEMA =" in source:
                exec(compile(source, "<notebook helpers>", "exec"), namespace)
    return namespace


class DisplayTokenizer:
    eos_token_id = 2
    pieces = {
        2: "<eos>",
        10: "CONTEXT",
        11: "<script>alert(1)</script>",
        12: "ANSWER",
        20: "SECOND",
        21: "HIDDEN",
        22: "TARGET",
    }

    def get_vocab(self):
        return {v: k for k, v in self.pieces.items()}

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)

    def convert_ids_to_tokens(self, token):
        return self.pieces[token]


@pytest.fixture
def packed(tmp_path):
    cfg = PrepConfig(
        output=tmp_path,
        sequence_length=32,
        pad_to_multiple_of=4,
        sources=[SourceConfig(name="raw", format="raw_text", paths=["unused"])],
    )
    documents = [
        TokenDocument("doc-a", [10, 11, 12, 2], [0, 0, 1, 1]),
        TokenDocument("doc-b", [20, 21, 22, 2], [0, 0, 1, 1]),
    ]
    row, meta = materialize(documents, cfg, 2)
    for shard, n in enumerate([2, 1]):
        path = tmp_path / f"part-{shard:06d}.parquet"
        pq.write_table(
            pa.Table.from_pylist([row] * n, schema=SCHEMA), path, row_group_size=1
        )
        path.with_suffix(".provenance.jsonl").write_text(
            "".join(
                json.dumps({**meta, "shard_row": i, "pack_index": 2 * shard + i}) + "\n"
                for i in range(n)
            )
        )
    return tmp_path, row, meta


def test_catalog_global_row_selection_and_random(notebook, packed):
    root, row, _ = packed
    catalog = notebook["PackCatalog"](root)
    assert catalog.total == 3 and not catalog.errors
    assert [catalog.load(i)["row_number"] for i in range(3)] == [0, 1, 0]
    assert catalog.load(2)["path"].name == "part-000001.parquet"
    assert catalog.load(1)["row"] == row
    expected, rng = random.Random(99), random.Random(99)
    assert [catalog.random_pack(rng)["index"] for _ in range(10)] == [
        expected.randrange(3) for _ in range(10)
    ]
    single = notebook["PackCatalog"](root / "part-000000.parquet")
    assert single.total == 2


def test_display_shifts_masks_per_document_and_escapes_html(notebook, packed):
    root, _, _ = packed
    selected = notebook["PackCatalog"](root).load(0)
    tokenizer = DisplayTokenizer()
    table = notebook["token_table"](selected, tokenizer, count=100)
    assert [r["stored_position"] for r in table if r["loss_ON_THIS_TOKEN"]] == [
        2,
        3,
        7,
        8,
    ]
    assert table[5]["context_only_first_token"] and table[5]["loss_ON_THIS_TOKEN"] == 0
    rendered = notebook["colored_pack_html"](selected, tokenizer, max_tokens=None)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert 'class="learn" title="target loss=1; stored tokens [2, 4)"' in rendered
    assert (
        'class="masked" title="FIRST TOKEN: context only; stored tokens [5, 6)"'
        in rendered
    )
    assert 'class="masked" title="PADDING; stored tokens [4, 5)"' in rendered
    page = notebook["colored_pack_html"](
        selected, tokenizer, start_token=7, max_tokens=2
    )
    assert "Document 0 |" not in page and "[7, 9)" in page


def test_checks_detect_corruption_and_missing_evidence(notebook, packed):
    root, _, _ = packed
    selected = notebook["PackCatalog"](root).load(0)
    context = {"sequence_length": 32, "alignment": 4}
    check = notebook["check_pack"]
    checks, docs = check(selected, DisplayTokenizer(), context)
    assert all(c["status"] == "PASS" for c in checks)
    assert len(docs) == 2
    bad = copy.deepcopy(selected)
    bad["row"]["loss_mask"][3] = 1  # predicts padding EOS
    failures = [
        c["check"]
        for c in check(bad, DisplayTokenizer(), context)[0]
        if c["status"] == "FAIL"
    ]
    assert "doc[0] padding + final mask=0" in failures
    bad = copy.deepcopy(selected)
    bad["row"]["input_ids"][2] = 10
    assert any(
        c["check"] == "doc[0] original token hash" and c["status"] == "FAIL"
        for c in check(bad, DisplayTokenizer(), context)[0]
    )
    bad = copy.deepcopy(selected)
    bad["row"]["seq_start_id"] = [0, 0]
    assert any(
        c["status"] == "FAIL" for c in check(bad, DisplayTokenizer(), context)[0]
    )
    with pytest.raises(ValueError):
        notebook["colored_pack_html"](bad, DisplayTokenizer())
    missing = copy.deepcopy(selected)
    missing["meta"] = None
    assert any(
        c["status"] == "SKIP" for c in check(missing, DisplayTokenizer(), context)[0]
    )


def test_audit_reports_errors_without_losing_good_packs(notebook, packed):
    root, _, _ = packed
    (root / "broken.parquet").write_text("not parquet")
    (root / "part-000001.provenance.jsonl").unlink()
    catalog = notebook["PackCatalog"](root)
    assert len(catalog.errors) == 1
    report = root / "audit.jsonl"
    summary, examples = notebook["audit_selection"](
        catalog,
        DisplayTokenizer(),
        all_rows=True,
        report_path=report,
        sequence_length=32,
        alignment=4,
    )
    assert summary == {
        "checked": 3,
        "failed": 0,
        "incomplete": 1,
        "passed": 2,
        "catalog_errors": 1,
    }
    assert len(examples) == 1 and len(report.read_text().splitlines()) == 3
    with pytest.raises(FileExistsError):
        notebook["audit_selection"](catalog, DisplayTokenizer(), report_path=report)
