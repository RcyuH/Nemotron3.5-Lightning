from __future__ import annotations

from pathlib import Path

from midtraining_data.config import LLMConfig
from midtraining_data.judge import OptionalLLMJudge
from midtraining_data.models import SourceRecord


def test_disabled_judge_performs_no_provider_call(tmp_path: Path) -> None:
    record = SourceRecord(
        source_dataset="test",
        source_revision="rev",
        source_path="x",
        row_index=0,
        instance_id="owner__repo-1",
        repo="owner/repo",
        base_commit="a" * 40,
        pull_number=1,
        created_at=None,
        programming_language="python",
        license="MIT",
        patch="diff --git a/a.py b/a.py\n",
        test_patch="",
        problem_statement="Fix it",
        pr_description="Fix it",
        hints_text="",
    )
    result = OptionalLLMJudge(LLMConfig(enabled=False), tmp_path).judge(
        record, ["a.py"]
    )
    assert result["verdict"] == "not_judged"
    assert list(tmp_path.iterdir()) == []
