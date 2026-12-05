from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..builders import (
    build_code_evolution,
    build_issue_pr,
    build_multi_file_edit,
    build_repository_documents,
)
from ..builders.common import BuildRejected
from ..config import PipelineConfig
from ..dependencies import build_dependency_graph
from ..filters import eligible_code_path, permissive_license
from ..git import CloneManager, GitCommandError, GitRepository
from ..judge import OptionalLLMJudge
from ..metadata.index import MetadataIndex
from ..models import SourceRecord
from ..storage import RepositoryTransaction, StateStore
from ..utils import atomic_write_json, stable_digest


def load_exclusions(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip().casefold()
        if value:
            values.add(value)
    return values


def job_fingerprint(config: PipelineConfig, record_ids: list[str]) -> str:
    return stable_digest(
        json.dumps(config.model_dump(mode="json"), sort_keys=True),
        *record_ids,
        length=40,
    )


def cached_repository_summary(
    config: PipelineConfig, index: MetadataIndex, key: str
) -> dict[str, Any] | None:
    identities = index.record_identities_for_repo(key, config.limits.max_tasks_per_repo)
    if not identities:
        return None
    name = identities[0][0]
    state = StateStore(config.paths.state).read(name)
    if not state or state.get("status") not in {"cleaned", "skipped"}:
        return None
    details = state.get("details", {})
    if details.get("job_fingerprint") != job_fingerprint(
        config, [row[1] for row in identities]
    ):
        return None
    if any(
        not Path(output[field]).is_file()
        for output in details.get("outputs", [])
        for field in ("path", "sidecar_path")
    ):
        return None
    return {**details, "repository": name}


class PipelineRunner:
    def __init__(self, config: PipelineConfig, index_path: Path):
        self.config = config
        self.index = MetadataIndex(index_path)
        self.clones = CloneManager(
            config.paths.cloned_repo,
            timeout=config.limits.clone_timeout_seconds,
            min_free_disk_bytes=config.limits.min_free_disk_bytes,
            disk_budget_bytes=config.limits.disk_budget_bytes,
        )
        self.states = StateStore(config.paths.state)
        self.judge = OptionalLLMJudge(
            config.llm, config.paths.state / "llm_judge_cache"
        )
        self.rejections: Counter[str] = Counter()

    def run(
        self,
        *,
        force: bool = False,
        repository: str | None = None,
        write_report: bool = True,
    ) -> dict[str, Any]:
        exclusions = load_exclusions(self.config.quality.benchmark_exclusion_manifest)
        repositories = [
            repo for repo in self.index.repositories() if repo not in exclusions
        ]
        if repository is not None:
            requested = repository.casefold().removesuffix(".git").strip("/")
            repositories = [repo for repo in repositories if repo == requested]
            if not repositories:
                raise ValueError(
                    f"Repository is absent, conflicted, or excluded: {repository}"
                )
        if self.config.limits.max_repositories is not None:
            repositories = repositories[: self.config.limits.max_repositories]
        summaries: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        for repo_key in repositories:
            records = list(
                self.index.records_for_repo(
                    repo_key, self.config.limits.max_tasks_per_repo
                )
            )
            if not records:
                continue
            repository_name = records[0].repo
            fingerprint = job_fingerprint(
                self.config, [record.record_id for record in records]
            )
            state = self.states.read(repository_name)
            if (
                not force
                and state
                and state.get("status") in {"cleaned", "skipped"}
                and state.get("details", {}).get("job_fingerprint") == fingerprint
                and all(
                    Path(output[field]).is_file()
                    for output in state.get("details", {}).get("outputs", [])
                    for field in ("path", "sidecar_path")
                )
            ):
                summaries.append(state.get("details", {}))
                continue
            if self.config.quality.license_policy == "permissive":
                eligible = [
                    record for record in records if permissive_license(record.license)
                ]
                if not eligible:
                    self.rejections["task:license_not_allowlisted"] += len(records)
                    summary = {
                        "repository": repository_name,
                        "documents": 0,
                        "counts": {},
                        "outputs": [],
                        "skip_reason": "license_not_allowlisted",
                        "job_fingerprint": fingerprint,
                    }
                    self.states.update(
                        repository_name,
                        "skipped",
                        **{
                            key: value
                            for key, value in summary.items()
                            if key != "repository"
                        },
                    )
                    summaries.append(summary)
                    continue
                records = eligible
            try:
                summaries.append(
                    self._run_repository(repository_name, records, fingerprint)
                )
            except Exception as exc:
                failures.append(
                    {
                        "repository": repository_name,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:2000],
                    }
                )
                self.rejections[f"repository:{type(exc).__name__}"] += 1
        report = {
            "repositories_selected": len(repositories),
            "repositories_processed": len(summaries),
            "rejections": dict(self.rejections.most_common()),
            "failures": failures,
            "summaries": summaries,
        }
        if write_report:
            atomic_write_json(self.config.paths.reports / "latest-run.json", report)
        return report

    def _run_repository(
        self,
        repository_name: str,
        records: list[SourceRecord],
        job_fingerprint: str,
    ) -> dict[str, Any]:
        self.states.update(
            repository_name,
            "fetching",
            task_count=len(records),
            job_fingerprint=job_fingerprint,
        )
        cloned = False
        try:
            clone_path = self.clones.clone(repository_name)
            cloned = True
            repository = GitRepository(
                clone_path,
                timeout=self.config.limits.command_timeout_seconds,
            )
            self.states.update(
                repository_name, "extracting", clone_path=str(clone_path)
            )
            transaction = RepositoryTransaction(
                repository_name,
                self.config.paths.final_data,
                self.config.paths.auxiliary,
            )
            graph_cache: dict[str, Any] = {}
            successful_records: list[tuple[SourceRecord, Any, Any]] = []

            for record in records:
                self.clones.assert_budget(clone_path)
                if (
                    self.config.quality.license_policy == "permissive"
                    and not permissive_license(record.license)
                ):
                    self.rejections["task:license_not_allowlisted"] += 1
                    continue
                if (
                    len(record.patch.encode("utf-8"))
                    + len(record.test_patch.encode("utf-8"))
                    > self.config.limits.max_patch_bytes
                ):
                    self.rejections["task:patch_over_limit"] += 1
                    continue
                try:
                    application = repository.apply_patches(
                        record.base_commit, [record.patch, record.test_patch]
                    )
                    graph = graph_cache.get(record.base_commit)
                    if graph is None:
                        graph = build_dependency_graph(
                            repository,
                            record.base_commit,
                            max_file_bytes=self.config.limits.max_file_bytes,
                            supported_languages=set(
                                self.config.languages.programming_languages
                            ),
                        )
                        graph_cache[record.base_commit] = graph
                    successful_records.append((record, application, graph))
                except (GitCommandError, UnicodeDecodeError, ValueError) as exc:
                    self.rejections[f"task:{type(exc).__name__}"] += 1
                    continue

                try:
                    judge_result = self.judge.judge(
                        record,
                        [change.path for change in application.changes],
                    )
                except Exception as exc:
                    self.rejections[f"issue_pr:judge_{type(exc).__name__}"] += 1
                else:
                    try:
                        if judge_result["verdict"] not in {"clean", "not_judged"}:
                            raise BuildRejected(
                                f"issue_pr:judge_{judge_result['verdict']}"
                            )
                        issue_document = build_issue_pr(
                            record,
                            repository,
                            application,
                            graph,
                            serializer_version=self.config.serializer_version,
                            max_file_bytes=self.config.limits.max_file_bytes,
                            max_estimated_tokens=self.config.limits.estimated_document_tokens,
                            exclude_secrets=self.config.quality.exclude_secrets,
                        )
                        issue_document.attributes["judge"] = judge_result
                        transaction.add(issue_document)
                    except BuildRejected as exc:
                        self.rejections[exc.reason] += 1
                    except Exception as exc:
                        self.rejections[f"issue_pr:{type(exc).__name__}"] += 1

                try:
                    transaction.add(
                        build_multi_file_edit(
                            record,
                            application,
                            graph,
                            serializer_version=self.config.serializer_version,
                            max_file_bytes=self.config.limits.max_file_bytes,
                            max_estimated_tokens=self.config.limits.estimated_document_tokens,
                            require_connected=self.config.quality.require_connected_multi_file,
                            exclude_secrets=self.config.quality.exclude_secrets,
                        )
                    )
                except BuildRejected as exc:
                    self.rejections[exc.reason] += 1

            if successful_records:
                snapshot_record, _, snapshot_graph = successful_records[0]
                try:
                    for document in build_repository_documents(
                        repository_name,
                        repository,
                        snapshot_record.base_commit,
                        snapshot_graph,
                        serializer_version=self.config.serializer_version,
                        max_file_bytes=self.config.limits.max_file_bytes,
                        max_estimated_tokens=self.config.limits.estimated_document_tokens,
                        minimum_connected_fraction=self.config.quality.minimum_connected_fraction,
                        exclude_secrets=self.config.quality.exclude_secrets,
                    ):
                        transaction.add(document)
                except BuildRejected as exc:
                    self.rejections[exc.reason] += 1

                candidates: list[str] = []
                for _, application, _ in successful_records:
                    for change in application.changes:
                        path = change.old_path or change.new_path
                        if path and eligible_code_path(path) and path not in candidates:
                            candidates.append(path)
                for path in snapshot_graph.ordered_paths():
                    if path not in candidates:
                        candidates.append(path)
                for path in candidates[
                    : self.config.sampling.max_history_windows_per_repo
                ]:
                    try:
                        steps = repository.file_history(
                            path,
                            snapshot_record.base_commit,
                            self.config.sampling.max_commits_per_history,
                        )
                        if steps:
                            transaction.add(
                                build_code_evolution(
                                    repository_name,
                                    path,
                                    snapshot_record.base_commit,
                                    steps,
                                    serializer_version=self.config.serializer_version,
                                    max_file_bytes=self.config.limits.max_file_bytes,
                                    max_estimated_tokens=self.config.limits.estimated_document_tokens,
                                    exclude_secrets=self.config.quality.exclude_secrets,
                                )
                            )
                    except (
                        BuildRejected,
                        GitCommandError,
                        UnicodeDecodeError,
                        ValueError,
                    ) as exc:
                        if isinstance(exc, BuildRejected):
                            reason = exc.reason
                        elif isinstance(exc, ValueError):
                            reason = "diff_evolution:history_verification_failed"
                        else:
                            reason = f"diff_evolution:{type(exc).__name__}"
                        self.rejections[reason] += 1

            self.states.update(repository_name, "validating")
            summary = transaction.commit()
            summary["job_fingerprint"] = job_fingerprint
            state_summary = {
                key: value for key, value in summary.items() if key != "repository"
            }
            self.states.update(repository_name, "committed", **state_summary)
            self.clones.cleanup(repository_name)
            cloned = False
            self.states.update(repository_name, "cleaned", **state_summary)
            return summary
        except Exception as exc:
            self.states.update(
                repository_name,
                "failed",
                error_type=type(exc).__name__,
                error=str(exc)[:2000],
            )
            raise
        finally:
            if cloned:
                try:
                    self.clones.cleanup(repository_name)
                except Exception:
                    pass
