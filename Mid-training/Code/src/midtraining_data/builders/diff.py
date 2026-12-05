from __future__ import annotations

from ..dependencies.graph import DependencyGraph
from ..filters import contains_secret, decode_text, eligible_code_path
from ..git.repository import HistoryStep
from ..models import BuiltDocument, FileChange, PatchApplication, SourceRecord
from ..serialization.segments import SegmentBuilder
from ..utils import estimate_tokens, stable_digest
from .common import BuildRejected


def build_multi_file_edit(
    record: SourceRecord,
    application: PatchApplication,
    graph: DependencyGraph,
    *,
    serializer_version: str,
    max_file_bytes: int,
    max_estimated_tokens: int,
    require_connected: bool,
    exclude_secrets: bool,
) -> BuiltDocument:
    changes = [
        change for change in application.changes if eligible_code_path(change.path)
    ]
    paths = [change.old_path or change.new_path or "" for change in changes]
    if len(changes) < 2:
        raise BuildRejected("diff_multi_file:fewer_than_two_code_files")
    if any(change.status == "added" for change in changes):
        raise BuildRejected("diff_multi_file:addition_graph_policy_not_supported")
    if require_connected and not graph.paths_are_connected(paths):
        raise BuildRejected("diff_multi_file:changed_files_not_connected")

    decoded: list[tuple[FileChange, str | None, str | None]] = []
    for change in changes:
        before = (
            decode_text(change.before or b"", max_bytes=max_file_bytes)
            if change.before is not None
            else None
        )
        after = (
            decode_text(change.after or b"", max_bytes=max_file_bytes)
            if change.after is not None
            else None
        )
        if change.before is not None and before is None:
            raise BuildRejected("diff_multi_file:non_text_before")
        if change.after is not None and after is None:
            raise BuildRejected("diff_multi_file:non_text_after")
        if exclude_secrets and any(
            contains_secret(value) for value in (before, after) if value
        ):
            raise BuildRejected("diff_multi_file:secret_detected")
        decoded.append((change, before, after))

    builder = SegmentBuilder()
    builder.section("MULTI-FILE EDIT")
    builder.add(
        f"Repository: {record.repo}\nBase revision: {record.base_commit}\n",
        kind="change_metadata",
        loss=False,
    )
    builder.section("ORIGINAL FILES")
    for change, before, _ in decoded:
        if before is not None:
            builder.file(
                change.old_path or change.path, before, loss=True, kind="original_file"
            )
    builder.section("DIFF")
    builder.add(application.patch_text, kind="diff", loss=True)
    builder.section("RESULTING FILES")
    for change, _, after in decoded:
        if after is not None:
            builder.line_scored_file(
                change.new_path or change.path, after, change.new_line_ranges
            )
    text, spans = builder.build()
    if estimate_tokens(text) > max_estimated_tokens:
        raise BuildRejected("diff_multi_file:document_over_budget")
    return BuiltDocument(
        id="diff_multi_file:"
        + stable_digest(
            record.task_key, record.base_commit, record.patch_hash, serializer_version
        ),
        text=text,
        subtype="diff_multi_file",
        source={
            "repository": record.repo,
            "instance_ids": [record.instance_id],
            "source_dataset": record.source_dataset,
            "source_revision": record.source_revision,
            "base_commit": record.base_commit,
            "pull_number": record.pull_number,
        },
        spans=spans,
        attributes={
            "verification_level": application.verification_level,
            "files": [change.path for change in changes],
        },
    )


def build_code_evolution(
    repository_name: str,
    path: str,
    end_commit: str,
    steps: list[HistoryStep],
    *,
    serializer_version: str,
    max_file_bytes: int,
    max_estimated_tokens: int,
    exclude_secrets: bool,
) -> BuiltDocument:
    if not steps or steps[0].before is None or steps[-1].after is None:
        raise BuildRejected("diff_evolution:incomplete_history")
    initial = decode_text(steps[0].before, max_bytes=max_file_bytes)
    final = decode_text(steps[-1].after, max_bytes=max_file_bytes)
    if initial is None or final is None:
        raise BuildRejected("diff_evolution:non_text_state")
    if exclude_secrets and (
        contains_secret(initial)
        or contains_secret(final)
        or any(
            contains_secret(step.diff) or contains_secret(step.message)
            for step in steps
        )
    ):
        raise BuildRejected("diff_evolution:secret_detected")

    builder = SegmentBuilder()
    builder.section("CODE EVOLUTION")
    builder.add(
        f"Repository: {repository_name}\nPath: {path}\nEnd revision: {end_commit}\n",
        kind="history_metadata",
        loss=False,
    )
    builder.section("INITIAL FILE STATE")
    builder.file(path, initial, loss=False, kind="initial_state")
    builder.section("COMMIT SEQUENCE")
    for index, step in enumerate(steps, start=1):
        builder.add(f"--- COMMIT {index} ---\n", kind="commit_header", loss=False)
        builder.add(step.message.rstrip() + "\n", kind="commit_message", loss=True)
        builder.add(step.diff, kind="diff", loss=True)
    builder.section("FINAL FILE STATE")
    builder.file(path, final, loss=True, kind="final_state")
    text, spans = builder.build()
    if estimate_tokens(text) > max_estimated_tokens:
        raise BuildRejected("diff_evolution:document_over_budget")
    return BuiltDocument(
        id="diff_evolution:"
        + stable_digest(
            repository_name.casefold(),
            path,
            steps[0].parent,
            steps[-1].commit,
            serializer_version,
        ),
        text=text,
        subtype="diff_evolution",
        source={
            "repository": repository_name,
            "path": path,
            "start_parent": steps[0].parent,
            "end_commit": steps[-1].commit,
            "commits": [step.commit for step in steps],
        },
        spans=spans,
        attributes={"verification_level": "git_blob_chain", "commit_count": len(steps)},
    )
