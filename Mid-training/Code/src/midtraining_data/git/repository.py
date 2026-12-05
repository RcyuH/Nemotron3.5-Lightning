from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..models import FileChange, PatchApplication
from .patch import parse_patch_ranges
from .runner import GitCommandError, run_git


@dataclass(slots=True, frozen=True)
class HistoryStep:
    commit: str
    parent: str
    message: str
    diff: str
    before: bytes | None
    after: bytes | None


class GitRepository:
    def __init__(self, path: Path, *, timeout: int = 300):
        self.path = path.resolve()
        self.timeout = timeout
        self._tree_entries: dict[str, dict[str, str]] = {}
        self._blob_cache: dict[tuple[str, str], bytes | None] = {}
        self._object_cache: dict[str, bytes] = {}
        self._missing_by_tree: dict[str, set[str]] = {}
        self._fetched_objects: set[str] = set()

    def ensure_tree_blobs(self, treeish: str, paths: list[str] | None = None) -> None:
        """Bulk fetch missing blobs without hydrating the entire commit history.

        --missing=print works on Apple Git 2.39 too, unlike newer no-lazy-fetch
        switches. Walk only the tree, then fetch explicit object IDs in chunks.
        Reading via cat-file --batch alone still triggers per-object lazy fetch.
        """
        if treeish not in self._missing_by_tree:
            output = self.git(
                [
                    "rev-list",
                    "--objects",
                    "--no-object-names",
                    "--missing=print",
                    f"{treeish}^{{tree}}",
                ]
            )
            self._missing_by_tree[treeish] = {
                line[1:].decode("ascii")
                for line in output.splitlines()
                if line.startswith(b"?")
            }
        missing = self._missing_by_tree[treeish] - self._fetched_objects
        if paths is not None:
            entries = self.tree_entries(treeish)
            missing &= {entries[path] for path in paths if path in entries}
        ordered = sorted(missing)
        for start in range(0, len(ordered), 256):
            batch = ordered[start : start + 256]
            self.git(
                [
                    "-c",
                    "fetch.negotiationAlgorithm=noop",
                    "fetch",
                    "--no-tags",
                    "--no-write-fetch-head",
                    "--recurse-submodules=no",
                    "--filter=blob:none",
                    "--stdin",
                    "origin",
                ],
                input_bytes=("\n".join(batch) + "\n").encode("ascii"),
            )
            self._fetched_objects.update(batch)

    def git(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        environment: dict[str, str] | None = None,
    ) -> bytes:
        return run_git(
            self.path,
            args,
            input_bytes=input_bytes,
            timeout=self.timeout,
            environment=environment,
        )

    def ensure_commit(self, commit: str) -> None:
        try:
            self.git(["cat-file", "-e", f"{commit}^{{commit}}"])
            return
        except GitCommandError:
            pass
        self.git(["fetch", "--no-tags", "origin", commit])
        self.git(["cat-file", "-e", f"{commit}^{{commit}}"])

    def tree_paths(self, treeish: str) -> list[str]:
        return sorted(self.tree_entries(treeish))

    def tree_entries(self, treeish: str) -> dict[str, str]:
        if treeish in self._tree_entries:
            return self._tree_entries[treeish]
        output = self.git(["ls-tree", "-r", "-z", treeish])
        entries: dict[str, str] = {}
        for raw in output.split(b"\0"):
            if not raw:
                continue
            metadata, raw_path = raw.split(b"\t", 1)
            _, object_type, object_id = metadata.split(b" ", 2)
            if object_type == b"blob":
                entries[raw_path.decode("utf-8")] = object_id.decode("ascii")
        self._tree_entries[treeish] = entries
        return entries

    def read_blob(self, treeish: str, path: str) -> bytes | None:
        key = (treeish, path)
        if key not in self._blob_cache:
            self.prefetch_blobs(treeish, [path])
        return self._blob_cache.get(key)

    def prefetch_blobs(self, treeish: str, paths: list[str]) -> None:
        entries = self.tree_entries(treeish)
        requested_by_object: dict[str, list[str]] = {}
        for path in paths:
            key = (treeish, path)
            if key in self._blob_cache:
                continue
            object_id = entries.get(path)
            if object_id is None:
                self._blob_cache[key] = None
            elif object_id in self._object_cache:
                self._blob_cache[key] = self._object_cache[object_id]
            else:
                requested_by_object.setdefault(object_id, []).append(path)
        if not requested_by_object:
            return
        self.ensure_tree_blobs(treeish, paths)
        requested = list(requested_by_object)
        payload = "".join(f"{object_id}\n" for object_id in requested).encode("ascii")
        output = self.git(["cat-file", "--batch"], input_bytes=payload)
        position = 0
        for expected_id in requested:
            newline = output.find(b"\n", position)
            if newline < 0:
                raise ValueError("Malformed git cat-file --batch output")
            header = output[position:newline].decode("ascii")
            position = newline + 1
            fields = header.split()
            if len(fields) != 3 or fields[0] != expected_id or fields[1] != "blob":
                raise ValueError(f"Unexpected git cat-file header: {header}")
            size = int(fields[2])
            data = output[position : position + size]
            position += size
            if output[position : position + 1] != b"\n":
                raise ValueError("Malformed git cat-file object delimiter")
            position += 1
            self._object_cache[expected_id] = data
            for path in requested_by_object[expected_id]:
                self._blob_cache[(treeish, path)] = data

    def object_id(self, treeish: str, path: str) -> str | None:
        return self.tree_entries(treeish).get(path)

    def commit_time(self, commit: str) -> str:
        return self.git(["show", "-s", "--format=%cI", commit]).decode().strip()

    def apply_patches(self, base_commit: str, patches: list[str]) -> PatchApplication:
        self.ensure_commit(base_commit)
        nonempty = [patch for patch in patches if patch.strip()]
        if not nonempty:
            raise ValueError("No non-empty patches to apply")
        # write-tree validates index object existence, including unchanged files.
        # Hydrate this snapshot on disk before apply/check/write-tree, not RAM.
        self.ensure_tree_blobs(base_commit)
        with tempfile.TemporaryDirectory(prefix="midtraining-index-") as directory:
            index_path = Path(directory) / "index"
            environment = {"GIT_INDEX_FILE": str(index_path)}
            self.git(["read-tree", base_commit], environment=environment)
            for patch in nonempty:
                encoded = patch.encode("utf-8")
                self.git(
                    ["apply", "--cached", "--check", "--binary", "-"],
                    input_bytes=encoded,
                    environment=environment,
                )
                self.git(
                    ["apply", "--cached", "--binary", "-"],
                    input_bytes=encoded,
                    environment=environment,
                )
            result_tree = (
                self.git(["write-tree"], environment=environment).decode().strip()
            )

        combined_diff = self.git(
            [
                "diff",
                "--binary",
                "--full-index",
                "--no-ext-diff",
                base_commit,
                result_tree,
            ]
        ).decode("utf-8", errors="strict")
        ranges = parse_patch_ranges(combined_diff)
        changes = self._changes_between(base_commit, result_tree, ranges)
        return PatchApplication(
            base_commit=base_commit,
            result_tree=result_tree,
            patch_text=combined_diff,
            changes=changes,
            verification_level="applies_to_base",
        )

    def _changes_between(
        self,
        before_tree: str,
        after_tree: str,
        ranges: dict[str, list[tuple[int, int]]] | None = None,
    ) -> list[FileChange]:
        raw = self.git(["diff", "--name-status", "-z", "-M", before_tree, after_tree])
        fields = [field.decode("utf-8") for field in raw.split(b"\0") if field]
        changes: list[FileChange] = []
        index = 0
        while index < len(fields):
            status_field = fields[index]
            index += 1
            code = status_field[0]
            if code in {"R", "C"}:
                old_path, new_path = fields[index], fields[index + 1]
                index += 2
                status = "renamed"
            else:
                old_path = new_path = fields[index]
                index += 1
                status = {"A": "added", "D": "deleted"}.get(code, "modified")
                if status == "added":
                    old_path = None
                elif status == "deleted":
                    new_path = None
            changes.append(
                FileChange(
                    old_path=old_path,
                    new_path=new_path,
                    status=status,  # type: ignore[arg-type]
                    before=self.read_blob(before_tree, old_path) if old_path else None,
                    after=self.read_blob(after_tree, new_path) if new_path else None,
                    new_line_ranges=tuple((ranges or {}).get(new_path or "", [])),
                )
            )
        return changes

    def file_history(
        self, path: str, end_commit: str, max_commits: int
    ) -> list[HistoryStep]:
        self.ensure_commit(end_commit)
        raw_commits = (
            self.git(
                [
                    "log",
                    "--first-parent",
                    f"--max-count={max_commits}",
                    "--format=%H",
                    end_commit,
                    "--",
                    path,
                ]
            )
            .decode()
            .splitlines()
        )
        commits = list(
            reversed([commit.strip() for commit in raw_commits if commit.strip()])
        )
        steps: list[HistoryStep] = []
        for commit in commits:
            try:
                parent = self.git(["rev-parse", f"{commit}^1"]).decode().strip()
            except GitCommandError:
                continue
            before = self.read_blob(parent, path)
            after = self.read_blob(commit, path)
            if before == after or after is None:
                continue
            diff_bytes = self.git(
                ["diff", "--binary", "--full-index", parent, commit, "--", path]
            )
            message = (
                self.git(["show", "-s", "--format=%B", commit])
                .decode("utf-8", errors="strict")
                .rstrip()
            )
            steps.append(
                HistoryStep(
                    commit=commit,
                    parent=parent,
                    message=message,
                    diff=diff_bytes.decode("utf-8", errors="strict"),
                    before=before,
                    after=after,
                )
            )
        if not steps:
            return []
        expected = steps[0].before
        for step in steps:
            if step.before != expected:
                raise ValueError(
                    f"Non-contiguous file history for {path} at {step.commit}"
                )
            expected = step.after
        self._verify_file_replay(path, steps)
        return steps

    def _verify_file_replay(self, path: str, steps: list[HistoryStep]) -> None:
        with tempfile.TemporaryDirectory(
            prefix="midtraining-history-index-"
        ) as directory:
            index_path = Path(directory) / "index"
            environment = {"GIT_INDEX_FILE": str(index_path)}
            self.git(["read-tree", steps[0].parent], environment=environment)
            for step in steps:
                encoded = step.diff.encode("utf-8")
                self.git(
                    ["apply", "--cached", "--check", "--binary", "-"],
                    input_bytes=encoded,
                    environment=environment,
                )
                self.git(
                    ["apply", "--cached", "--binary", "-"],
                    input_bytes=encoded,
                    environment=environment,
                )
                replayed = (
                    self.git(["rev-parse", f":{path}"], environment=environment)
                    .decode()
                    .strip()
                )
                target = (
                    self.git(["rev-parse", f"{step.commit}:{path}"]).decode().strip()
                )
                if replayed != target:
                    raise ValueError(
                        f"Byte replay mismatch for {path} at {step.commit}: {replayed} != {target}"
                    )


__all__ = ["GitCommandError", "GitRepository", "HistoryStep"]
