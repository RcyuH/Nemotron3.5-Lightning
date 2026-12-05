from __future__ import annotations

from pathlib import Path

from midtraining_data.models import BuiltDocument
from midtraining_data.serialization import SegmentBuilder
from midtraining_data.storage import (
    RepositoryTransaction,
    StateStore,
    validate_output_tree,
)


def test_utf8_byte_spans_and_output_contract(tmp_path: Path) -> None:
    builder = SegmentBuilder()
    builder.section("VIETNAMESE")
    builder.add("Sửa lỗi tiếng Việt.\n", kind="prose", loss=True)
    text, spans = builder.build()
    assert spans[-1].end == len(text.encode("utf-8"))
    assert spans[-1].end - spans[-1].start == len(
        "Sửa lỗi tiếng Việt.\n".encode("utf-8")
    )

    document = BuiltDocument(
        id="issue_pr:test",
        text=text,
        subtype="issue_pr",
        source={"repository": "owner/repo"},
        spans=spans,
    )
    final_root = tmp_path / "final"
    auxiliary_root = tmp_path / "aux"
    transaction = RepositoryTransaction("owner/repo", final_root, auxiliary_root)
    transaction.add(document)
    summary = transaction.commit()
    assert summary["documents"] == 1
    report = validate_output_tree(final_root, auxiliary_root)
    assert report == {
        "valid": True,
        "records": 1,
        "counts": {"issue_pr": 1},
        "failures": [],
    }


def test_state_store_records_repository_separately_from_details(tmp_path: Path) -> None:
    states = StateStore(tmp_path / "state")
    states.update("owner/repo", "committed", documents=4, counts={"issue_pr": 2})
    value = states.read("owner/repo")
    assert value is not None
    assert value["repository"] == "owner/repo"
    assert value["status"] == "committed"
    assert value["details"]["documents"] == 4


def test_validation_rejects_duplicate_ids_even_when_content_matches(
    tmp_path: Path,
) -> None:
    document = BuiltDocument(
        id="issue_pr:duplicate",
        text="same text\n",
        subtype="issue_pr",
        source={"repository": "owner/one"},
        spans=[],
    )
    final_root = tmp_path / "final"
    auxiliary_root = tmp_path / "aux"
    for repository in ("owner/one", "owner/two"):
        transaction = RepositoryTransaction(repository, final_root, auxiliary_root)
        transaction.add(document)
        transaction.commit()

    report = validate_output_tree(final_root, auxiliary_root)
    assert report["valid"] is False
    assert report["records"] == 1
    assert report["failures"] == [
        "duplicate ID (identical content): issue_pr:duplicate"
    ]
