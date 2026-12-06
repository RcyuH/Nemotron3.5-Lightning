from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import networkx as nx

from ..filters import decode_text, eligible_code_path, programming_language
from ..git.repository import GitRepository


JS_IMPORT_RE = re.compile(
    r"(?:\bfrom\s*|\bimport\s*\(|\brequire\s*\()\s*['\"](?P<module>[^'\"]+)['\"]"
)
JS_SIDE_EFFECT_RE = re.compile(r"\bimport\s*['\"](?P<module>[^'\"]+)['\"]")
GO_IMPORT_RE = re.compile(r"(?:^|\s)['\"](?P<module>[^'\"]+)['\"]", re.MULTILINE)
GO_MODULE_RE = re.compile(r"^module\s+(?P<module>\S+)\s*$", re.MULTILINE)


@dataclass(slots=True)
class DependencyGraph:
    graph: nx.DiGraph
    languages: dict[str, str]
    unresolved_references: int = 0
    parsed_files: int = 0
    parse_failures: list[str] = field(default_factory=list)

    @property
    def connected_fraction(self) -> float:
        if self.graph.number_of_nodes() == 0:
            return 0.0
        sources = sum(1 for node in self.graph if self.graph.out_degree(node) > 0)
        return sources / self.graph.number_of_nodes()

    def neighbors(self, path: str) -> list[str]:
        if path not in self.graph:
            return []
        values = set(self.graph.successors(path)) | set(self.graph.predecessors(path))
        return sorted(values)

    def paths_are_connected(self, paths: list[str]) -> bool:
        selected = [path for path in paths if path in self.graph]
        if len(selected) != len(set(paths)) or len(selected) < 2:
            return False
        return nx.is_connected(self.graph.subgraph(selected).to_undirected())

    def ordered_paths(self) -> list[str]:
        return [path for component in self.ordered_components() for path in component]

    def ordered_components(self) -> list[list[str]]:
        """Return dependency-connected components in deterministic DFS order."""
        undirected = self.graph.to_undirected()
        components = sorted(
            nx.connected_components(undirected),
            key=lambda nodes: (-len(nodes), min(nodes)),
        )
        output: list[list[str]] = []
        for nodes in components:
            root = min(nodes)
            seen: set[str] = set()

            component: list[str] = []

            def visit(node: str) -> None:
                if node in seen:
                    return
                seen.add(node)
                component.append(node)
                adjacent = set(self.graph.successors(node)) | set(
                    self.graph.predecessors(node)
                )
                for child in sorted(adjacent & nodes):
                    visit(child)

            visit(root)
            for node in sorted(nodes - seen):
                visit(node)
            output.append(component)
        return output


def _python_aliases(path: str) -> set[str]:
    pure = PurePosixPath(path)
    no_suffix = str(pure.with_suffix(""))
    aliases = {no_suffix.replace("/", ".")}
    if pure.name == "__init__.py":
        aliases.add(str(pure.parent).replace("/", "."))
    for prefix in ("src/", "lib/"):
        if no_suffix.startswith(prefix):
            aliases.add(no_suffix[len(prefix) :].replace("/", "."))
    return {alias.strip(".") for alias in aliases if alias.strip(".")}


def _python_imports(path: str, text: str) -> set[str]:
    # Some valid legacy files emit compile-time SyntaxWarning on newer Python
    # versions. They are input data, not pipeline diagnostics; real parse
    # failures still surface as SyntaxError and are recorded by the caller.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(text, filename=path)
    imports: set[str] = set()
    current = list(PurePosixPath(path).with_suffix("").parts[:-1])
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(current)
            if node.level:
                trim = max(0, node.level - 1)
                base = base[: len(base) - trim] if trim else base
            else:
                base = []
            module_parts = node.module.split(".") if node.module else []
            module = ".".join(base + module_parts)
            if module:
                imports.add(module)
            for alias in node.names:
                if alias.name != "*":
                    imports.add(".".join(base + module_parts + [alias.name]))
    return imports


def _resolve_python(reference: str, alias_to_path: dict[str, str]) -> str | None:
    candidate = reference
    while candidate:
        if candidate in alias_to_path:
            return alias_to_path[candidate]
        candidate = candidate.rsplit(".", 1)[0] if "." in candidate else ""
    return None


def _resolve_js(source: str, reference: str, paths: set[str]) -> str | None:
    if not reference.startswith("."):
        return None
    parent = PurePosixPath(source).parent
    base = parent.joinpath(reference)
    normalized_parts: list[str] = []
    for part in base.parts:
        if part == "..":
            if normalized_parts:
                normalized_parts.pop()
        elif part not in {".", ""}:
            normalized_parts.append(part)
    normalized = "/".join(normalized_parts)
    candidates = [normalized]
    candidates.extend(
        normalized + suffix for suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
    )
    candidates.extend(
        f"{normalized}/index{suffix}" for suffix in (".ts", ".tsx", ".js", ".jsx")
    )
    return next((candidate for candidate in candidates if candidate in paths), None)


def _go_module(repo: GitRepository, treeish: str) -> str | None:
    for path in repo.tree_paths(treeish):
        if path == "go.mod" or path.endswith("/go.mod"):
            data = repo.read_blob(treeish, path)
            if data is None:
                continue
            text = decode_text(data, max_bytes=1_000_000)
            if text and (match := GO_MODULE_RE.search(text)):
                return match.group("module")
    return None


def _resolve_go(reference: str, module: str | None, paths: set[str]) -> str | None:
    if not module or not reference.startswith(module):
        return None
    relative = reference[len(module) :].strip("/")
    prefix = f"{relative}/" if relative else ""
    candidates = sorted(
        path for path in paths if path.startswith(prefix) and path.endswith(".go")
    )
    return candidates[0] if candidates else None


def build_dependency_graph(
    repo: GitRepository,
    treeish: str,
    *,
    max_file_bytes: int,
    supported_languages: set[str] | None = None,
) -> DependencyGraph:
    paths = sorted(
        path for path in repo.tree_paths(treeish) if eligible_code_path(path)
    )
    if supported_languages is not None:
        paths = [
            path for path in paths if programming_language(path) in supported_languages
        ]
    graph = nx.DiGraph()
    languages = {path: programming_language(path) or "unknown" for path in paths}
    graph.add_nodes_from(paths)
    path_set = set(paths)
    python_aliases: dict[str, str] = {}
    for path in paths:
        if languages[path] == "python":
            for alias in _python_aliases(path):
                python_aliases.setdefault(alias, path)
    go_module = (
        _go_module(repo, treeish)
        if any(value == "go" for value in languages.values())
        else None
    )
    result = DependencyGraph(graph=graph, languages=languages)
    repo.prefetch_blobs(treeish, paths)

    for path in paths:
        data = repo.read_blob(treeish, path)
        if data is None:
            result.parse_failures.append(path)
            continue
        text = decode_text(data, max_bytes=max_file_bytes)
        if text is None:
            result.parse_failures.append(path)
            continue
        language = languages[path]
        references: set[str]
        try:
            if language == "python":
                references = _python_imports(path, text)
            elif language in {"javascript", "typescript"}:
                references = {
                    match.group("module") for match in JS_IMPORT_RE.finditer(text)
                }
                references.update(
                    match.group("module") for match in JS_SIDE_EFFECT_RE.finditer(text)
                )
            elif language == "go":
                references = {
                    match.group("module") for match in GO_IMPORT_RE.finditer(text)
                }
            else:
                continue
        except (SyntaxError, ValueError):
            result.parse_failures.append(path)
            continue
        result.parsed_files += 1
        for reference in sorted(references):
            if language == "python":
                target = _resolve_python(reference, python_aliases)
            elif language in {"javascript", "typescript"}:
                target = _resolve_js(path, reference, path_set)
            else:
                target = _resolve_go(reference, go_module, path_set)
            if target and target != path:
                graph.add_edge(path, target)
            elif target is None:
                result.unresolved_references += 1
    return result
