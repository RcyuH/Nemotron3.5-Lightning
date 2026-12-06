from __future__ import annotations

from dataclasses import replace

from conftest import git
from midtraining_data.builders import (
    build_code_evolution,
    build_issue_pr,
    build_multi_file_edit,
    build_repository_documents,
)
from midtraining_data.dependencies import build_dependency_graph
from midtraining_data.git import GitRepository
from midtraining_data.models import SourceRecord


def test_partial_clone_bulk_fetch_preserves_outputs(git_fixture, tmp_path, monkeypatch):
    git(git_fixture.path, "config", "uploadpack.allowFilter", "true")
    git(git_fixture.path, "config", "uploadpack.allowAnySHA1InWant", "true")
    partial = tmp_path / "partial"
    git(
        tmp_path,
        "clone",
        "--filter=blob:none",
        "--no-checkout",
        git_fixture.path.as_uri(),
        str(partial),
    )
    missing = git(
        partial,
        "rev-list",
        "--objects",
        "--no-object-names",
        "--missing=print",
        f"{git_fixture.base}^{{tree}}",
    )
    assert sum(line.startswith(b"?") for line in missing.splitlines()) >= 4

    optimized = GitRepository(partial)
    original_git = optimized.git
    fetches = []

    def tracked(args, **kwargs):
        if "fetch" in args:
            fetches.append(kwargs.get("input_bytes", b""))
        return original_git(args, **kwargs)

    monkeypatch.setattr(optimized, "git", tracked)
    baseline = GitRepository(git_fixture.path)
    expected = baseline.apply_patches(git_fixture.base, [git_fixture.patch])
    actual = optimized.apply_patches(git_fixture.base, [git_fixture.patch])
    assert actual == expected
    assert len(fetches) == 1
    assert len(fetches[0].splitlines()) >= 4
    optimized.ensure_tree_blobs(git_fixture.base)
    assert len(fetches) == 1  # No repeated network request for hydrated blobs.

    def documents(repo):
        app = repo.apply_patches(git_fixture.base, [git_fixture.patch])
        graph = build_dependency_graph(
            repo,
            git_fixture.base,
            max_file_bytes=100_000,
            supported_languages={"python"},
        )
        record = source_record(git_fixture)
        common = dict(
            serializer_version="test",
            max_file_bytes=100_000,
            max_estimated_tokens=100_000,
            exclude_secrets=True,
        )
        return [
            build_issue_pr(record, repo, app, graph, **common),
            build_multi_file_edit(record, app, graph, require_connected=True, **common),
            *build_repository_documents(
                record.repo,
                repo,
                git_fixture.base,
                graph,
                minimum_connected_fraction=0.2,
                **common,
            ),
            build_code_evolution(
                record.repo,
                "a.py",
                git_fixture.target,
                repo.file_history("a.py", git_fixture.target, 10),
                **common,
            ),
        ]

    assert documents(optimized) == documents(baseline)
    # Exercise the existing builder assertions against an actual partial clone.
    test_patch_graph_and_all_builders(replace(git_fixture, path=partial))


def source_record(fixture) -> SourceRecord:
    return SourceRecord(
        source_dataset="SWE-rebench-V2",
        source_revision="test-revision",
        source_path="fixture.parquet",
        row_index=0,
        instance_id="owner__repo-1",
        repo="owner/repo",
        base_commit=fixture.base,
        pull_number=1,
        created_at="2026-01-01 00:00:00",
        programming_language="python",
        license="MIT",
        patch=fixture.patch,
        test_patch="",
        problem_statement="Fix the connected computation.",
        pr_description="Update both modules consistently.",
        hints_text="",
        metadata={},
    )


def test_patch_graph_and_all_builders(git_fixture) -> None:
    repository = GitRepository(git_fixture.path)
    application = repository.apply_patches(git_fixture.base, [git_fixture.patch])
    assert {change.path for change in application.changes} == {"a.py", "b.py"}
    assert repository.read_blob(
        application.result_tree, "a.py"
    ) == repository.read_blob(git_fixture.target, "a.py")

    graph = build_dependency_graph(
        repository,
        git_fixture.base,
        max_file_bytes=100_000,
        supported_languages={"python"},
    )
    assert ("a.py", "b.py") in graph.graph.edges
    assert graph.connected_fraction == 1 / 3
    assert graph.paths_are_connected(["a.py", "b.py"])

    record = source_record(git_fixture)
    issue = build_issue_pr(
        record,
        repository,
        application,
        graph,
        serializer_version="test",
        max_file_bytes=100_000,
        max_estimated_tokens=100_000,
        exclude_secrets=True,
    )
    assert issue.final_record().keys() == {"id", "text"}
    assert "CODE CONTEXT BEFORE CHANGE" in issue.text
    assert "SUBMITTED CHANGES" in issue.text

    multi = build_multi_file_edit(
        record,
        application,
        graph,
        serializer_version="test",
        max_file_bytes=100_000,
        max_estimated_tokens=100_000,
        require_connected=True,
        exclude_secrets=True,
    )
    assert "ORIGINAL FILES" in multi.text
    assert "RESULTING FILES" in multi.text
    assert any(
        span.loss and span.kind == "result_file_changed_context" for span in multi.spans
    )

    repository_docs = build_repository_documents(
        record.repo,
        repository,
        git_fixture.base,
        graph,
        serializer_version="test",
        max_file_bytes=100_000,
        max_estimated_tokens=100_000,
        minimum_connected_fraction=0.2,
        exclude_secrets=True,
    )
    assert len(repository_docs) == 1
    assert repository_docs[0].attributes["files"][:2] == ["a.py", "b.py"]
    assert repository_docs[0].attributes["component_ranges"]

    steps = repository.file_history("a.py", git_fixture.target, 10)
    evolution = build_code_evolution(
        record.repo,
        "a.py",
        git_fixture.target,
        steps,
        serializer_version="test",
        max_file_bytes=100_000,
        max_estimated_tokens=100_000,
        exclude_secrets=True,
    )
    assert evolution.attributes["verification_level"] == "git_blob_chain"
    assert "update connected values" in evolution.text
    assert any(
        span.kind == "initial_state" and not span.loss for span in evolution.spans
    )
