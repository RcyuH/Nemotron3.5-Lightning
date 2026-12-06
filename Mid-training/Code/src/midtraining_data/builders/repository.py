from __future__ import annotations

from ..dependencies.graph import DependencyGraph
from ..git.repository import GitRepository
from ..models import BuiltDocument
from ..serialization.segments import SegmentBuilder
from ..utils import estimate_tokens, stable_digest
from .common import BuildRejected, read_eligible_text, top_level_readme


def build_repository_documents(
    repository_name: str,
    repo: GitRepository,
    treeish: str,
    graph: DependencyGraph,
    *,
    serializer_version: str,
    max_file_bytes: int,
    max_estimated_tokens: int,
    minimum_connected_fraction: float,
    exclude_secrets: bool,
) -> list[BuiltDocument]:
    if graph.connected_fraction < minimum_connected_fraction:
        raise BuildRejected("repository:connected_fraction_below_threshold")
    all_paths = repo.tree_paths(treeish)
    readme_path = top_level_readme(all_paths)
    readme_text = (
        read_eligible_text(
            repo,
            treeish,
            readme_path,
            max_file_bytes=max_file_bytes,
            exclude_secrets=exclude_secrets,
        )
        if readme_path
        else None
    )
    components: list[tuple[int, list[tuple[str, str]]]] = []
    for component_index, paths in enumerate(graph.ordered_components()):
        files: list[tuple[str, str]] = []
        for path in paths:
            text = read_eligible_text(
                repo,
                treeish,
                path,
                max_file_bytes=max_file_bytes,
                exclude_secrets=exclude_secrets,
            )
            if text is not None:
                files.append((path, text))
        if files:
            components.append((component_index, files))
    if not components:
        raise BuildRejected("repository:no_eligible_files")

    chunks: list[list[tuple[int, str, str]]] = []
    current: list[tuple[int, str, str]] = []
    current_tokens = estimate_tokens(readme_text or "")
    chunk_components: list[list[int]] = []
    for component_index, files in components:
        component_tokens = sum(estimate_tokens(text) for _, text in files)
        if any(estimate_tokens(text) > max_estimated_tokens for _, text in files):
            raise BuildRejected("repository:file_over_document_budget")
        if current and current_tokens + component_tokens > max_estimated_tokens:
            chunks.append(current)
            chunk_components.append(sorted({item[0] for item in current}))
            current = []
            current_tokens = 0
        if component_tokens <= max_estimated_tokens:
            current.extend((component_index, path, text) for path, text in files)
            current_tokens += component_tokens
            continue
        # A single connected component is larger than the budget. Preserve
        # file boundaries as the explicit fallback and record that the
        # connected component had to be subdivided.
        for path, text in files:
            file_tokens = estimate_tokens(text)
            if current and current_tokens + file_tokens > max_estimated_tokens:
                chunks.append(current)
                chunk_components.append(sorted({item[0] for item in current}))
                current = []
                current_tokens = 0
            current.append((component_index, path, text))
            current_tokens += file_tokens
    if current:
        chunks.append(current)
        chunk_components.append(sorted({item[0] for item in current}))

    documents: list[BuiltDocument] = []
    for chunk_index, files in enumerate(chunks):
        builder = SegmentBuilder()
        builder.section("REPOSITORY")
        builder.add(
            f"Repository: {repository_name}\nRevision: {treeish}\nChunk: {chunk_index + 1}/{len(chunks)}\n",
            kind="repository_metadata",
            loss=False,
        )
        if chunk_index == 0 and readme_path and readme_text:
            builder.section("README")
            builder.file(readme_path, readme_text, loss=True, kind="readme")
        builder.section("DEPENDENCY-ORDERED FILES")
        for _, path, text_value in files:
            builder.file(path, text_value, loss=True)
        text, spans = builder.build()
        document_id = "repository:" + stable_digest(
            repository_name.casefold(), treeish, chunk_index, serializer_version
        )
        documents.append(
            BuiltDocument(
                id=document_id,
                text=text,
                subtype="repository",
                source={"repository": repository_name, "revision": treeish},
                spans=spans,
                attributes={
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                    "component_indices": chunk_components[chunk_index],
                    "component_ranges": [
                        {
                            "component_index": component_index,
                            "files": [
                                path_value
                                for item_component, path_value, _ in files
                                if item_component == component_index
                            ],
                        }
                        for component_index in chunk_components[chunk_index]
                    ],
                    "connected_fraction": graph.connected_fraction,
                    "files": [path for _, path, _ in files],
                    "parsed_files": graph.parsed_files,
                    "parse_failures": len(graph.parse_failures),
                },
            )
        )
    return documents
