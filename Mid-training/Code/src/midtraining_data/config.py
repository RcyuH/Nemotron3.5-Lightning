from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceConfig(StrictModel):
    metadata_paths: list[Path] = Field(default_factory=list)
    revisions: dict[str, str] = Field(default_factory=dict)


class PathConfig(StrictModel):
    cloned_repo: Path
    final_data: Path
    auxiliary: Path
    state: Path
    staging: Path
    reports: Path


class LimitConfig(StrictModel):
    active_repositories: int = Field(default=1, ge=1)
    max_repositories: int | None = Field(default=None, ge=1)
    max_tasks_per_repo: int | None = Field(default=None, ge=1)
    max_file_bytes: int = Field(default=1_000_000, ge=1)
    max_patch_bytes: int = Field(default=5_000_000, ge=1)
    estimated_document_tokens: int = Field(default=256_000, ge=1024)
    clone_timeout_seconds: int = Field(default=1800, ge=1)
    command_timeout_seconds: int = Field(default=300, ge=1)
    disk_budget_bytes: int | None = Field(default=None, ge=1)
    min_free_disk_bytes: int | None = Field(default=None, ge=1)


class GitHubConfig(StrictModel):
    enrichment_mode: Literal["metadata_only", "github_enriched"] = "metadata_only"
    token_environment_variable: str = "GITHUB_TOKEN"


class LLMConfig(StrictModel):
    enabled: bool = False
    mode: Literal["judge_only"] = "judge_only"
    endpoint: str | None = None
    model: str | None = None
    api_key_environment_variable: str = "LLM_API_KEY"
    timeout_seconds: int = Field(default=120, ge=1)
    max_input_characters: int = Field(default=120_000, ge=1000)


class LanguageConfig(StrictModel):
    preferred_natural_languages: list[str] = Field(default_factory=lambda: ["en", "vi"])
    programming_languages: list[str] = Field(
        default_factory=lambda: ["python", "javascript", "typescript", "go"]
    )


class SamplingConfig(StrictModel):
    snapshots_per_repo: int = Field(default=1, ge=1)
    max_history_windows_per_repo: int = Field(default=8, ge=0)
    max_commits_per_history: int = Field(default=12, ge=1, le=59)
    history_cutoff: str | None = None


class QualityConfig(StrictModel):
    license_policy: Literal["permissive", "metadata_only"] = "permissive"
    benchmark_exclusion_manifest: Path | None = None
    minimum_connected_fraction: float = Field(default=0.20, ge=0.0, le=1.0)
    require_connected_multi_file: bool = True
    exclude_secrets: bool = True


class StatisticsConfig(StrictModel):
    count_words: bool = True
    count_utf8_bytes: bool = True
    tokenizer_calibration: bool = False
    tokenizer_name: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16"


class PipelineConfig(StrictModel):
    sources: SourceConfig
    paths: PathConfig
    limits: LimitConfig = Field(default_factory=LimitConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    languages: LanguageConfig = Field(default_factory=LanguageConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)
    serializer_version: str = "v1"

    @model_validator(mode="after")
    def validate_current_scope(self) -> "PipelineConfig":
        if self.llm.enabled and (not self.llm.endpoint or not self.llm.model):
            raise ValueError(
                "llm.endpoint and llm.model are required when llm.enabled=true"
            )
        if self.limits.active_repositories != 1:
            raise ValueError(
                "v0.1 processes one repository at a time to preserve disk guarantees"
            )
        if self.github.enrichment_mode != "metadata_only":
            raise ValueError(
                "github_enriched is not implemented in v0.1; use metadata_only"
            )
        if self.sampling.snapshots_per_repo != 1:
            raise ValueError("v0.1 supports exactly one repository snapshot per job")
        if self.sampling.history_cutoff is not None:
            raise ValueError("history_cutoff is not implemented in v0.1")
        return self


def _resolve_path(base: Path, value: Path | None) -> Path | None:
    if value is None or value.is_absolute():
        return value
    return (base / value).resolve()


def load_config(path: Path) -> PipelineConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = PipelineConfig.model_validate(raw)
    base = path.parent
    config.sources.metadata_paths = [
        _resolve_path(base, value)
        for value in config.sources.metadata_paths  # type: ignore[misc]
    ]
    for name in (
        "cloned_repo",
        "final_data",
        "auxiliary",
        "state",
        "staging",
        "reports",
    ):
        setattr(config.paths, name, _resolve_path(base, getattr(config.paths, name)))
    config.quality.benchmark_exclusion_manifest = _resolve_path(
        base, config.quality.benchmark_exclusion_manifest
    )
    return config
