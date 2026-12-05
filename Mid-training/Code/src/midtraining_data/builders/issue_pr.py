from __future__ import annotations

from ..dependencies.graph import DependencyGraph
from ..filters import eligible_code_path
from ..git.repository import GitRepository
from ..language import detect_natural_language
from ..models import BuiltDocument, PatchApplication, SourceRecord
from ..serialization.segments import SegmentBuilder
from ..utils import estimate_tokens, stable_digest
from .common import BuildRejected, read_eligible_text, top_level_readme


def build_issue_pr(
    record: SourceRecord,
    repo: GitRepository,
    application: PatchApplication,
    graph: DependencyGraph,
    *,
    serializer_version: str,
    max_file_bytes: int,
    max_estimated_tokens: int,
    exclude_secrets: bool,
) -> BuiltDocument:
    changed_paths = [
        change.old_path for change in application.changes if change.old_path
    ]
    if not changed_paths:
        raise BuildRejected("issue_pr:no_changed_paths")
    context_paths: list[str] = []
    for path in changed_paths:
        if eligible_code_path(path) and path not in context_paths:
            context_paths.append(path)
        for neighbor in graph.neighbors(path):
            if neighbor not in context_paths:
                context_paths.append(neighbor)

    tree_paths = repo.tree_paths(record.base_commit)
    readme_path = top_level_readme(tree_paths)
    builder = SegmentBuilder()
    builder.section("REPOSITORY")
    builder.add(
        f"Repository: {record.repo}\nBase revision: {record.base_commit}\nDate: {record.created_at or 'unknown'}\n",
        kind="repository_metadata",
        loss=False,
    )
    builder.section("FILE TREE")
    builder.add("\n".join(tree_paths) + "\n", kind="file_tree", loss=False)

    if readme_path:
        readme = read_eligible_text(
            repo,
            record.base_commit,
            readme_path,
            max_file_bytes=max_file_bytes,
            exclude_secrets=exclude_secrets,
        )
        if readme:
            builder.section("README")
            builder.file(readme_path, readme, loss=True, kind="readme")

    builder.section("CODE CONTEXT BEFORE CHANGE")
    included_context = 0
    for path in context_paths:
        text = read_eligible_text(
            repo,
            record.base_commit,
            path,
            max_file_bytes=max_file_bytes,
            exclude_secrets=exclude_secrets,
        )
        if text is None:
            continue
        if (
            estimate_tokens(text) + included_context > max_estimated_tokens // 2
            and included_context
        ):
            break
        builder.file(path, text, loss=True)
        included_context += estimate_tokens(text)

    if record.problem_statement.strip():
        title = (
            "PROBLEM STATEMENT (UPSTREAM SYNTHETIC FOR PR DATASET)"
            if record.source_dataset.endswith("-PRs")
            else "ISSUE"
        )
        builder.section(title)
        builder.add(
            record.problem_statement.rstrip() + "\n",
            kind="problem_statement",
            loss=True,
        )
    if record.pr_description.strip():
        builder.section("PULL REQUEST DESCRIPTION")
        builder.add(
            record.pr_description.rstrip() + "\n", kind="pr_description", loss=True
        )
    if record.hints_text.strip():
        builder.section("DISCUSSION HINTS")
        builder.add(record.hints_text.rstrip() + "\n", kind="discussion", loss=True)

    builder.section("SUBMITTED CHANGES")
    builder.add(application.patch_text, kind="patch", loss=True)
    text, spans = builder.build()
    if estimate_tokens(text) > max_estimated_tokens:
        raise BuildRejected("issue_pr:document_over_budget")
    document_id = "issue_pr:" + stable_digest(
        record.task_key, record.base_commit, record.patch_hash, serializer_version
    )
    return BuiltDocument(
        id=document_id,
        text=text,
        subtype="issue_pr",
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
            "programming_language": record.programming_language,
            "natural_language": detect_natural_language(
                record.problem_statement, record.pr_description, record.hints_text
            ),
            "verification_level": application.verification_level,
            "context_files": context_paths,
        },
    )
