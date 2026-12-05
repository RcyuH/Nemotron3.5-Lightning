from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from midtraining_data.config import LLMConfig, PipelineConfig
from midtraining_data.models import BuiltDocument
from midtraining_data.serialization import SegmentBuilder
from midtraining_data.storage import RepositoryTransaction, validate_output_tree
from midtraining_data.postjudge import DocumentJudge, run_postjudge
from midtraining_data.postjudge import vllm_config


def setup_corpus(root: Path):
    settings = PipelineConfig.model_validate(
        {
            "sources": {},
            "paths": {
                key: root / key
                for key in (
                    "cloned_repo",
                    "final_data",
                    "auxiliary",
                    "state",
                    "staging",
                    "reports",
                )
            },
        }
    )
    tx = RepositoryTransaction(
        "owner/repo", settings.paths.final_data, settings.paths.auxiliary
    )
    for name, content in [
        ("clean", "Sửa lỗi tiếng Việt"),
        ("bad", "Unrelated patch"),
        ("long", "x" * 2000),
    ]:
        builder = SegmentBuilder()
        builder.add(content, kind="problem_statement", loss=True)
        text, spans = builder.build()
        tx.add(
            BuiltDocument(
                id=f"issue_pr:{name}",
                text=text,
                subtype="issue_pr",
                source={},
                spans=spans,
            )
        )
    tx.commit()
    llm = LLMConfig(
        enabled=True,
        endpoint="https://judge.test/chat/completions",
        model="test",
        max_input_characters=1000,
    )
    return settings, llm


def response(verdict="clean"):
    return httpx.Response(
        200,
        request=httpx.Request("POST", "https://judge.test/chat/completions"),
        json={
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verdict": verdict,
                                "confidence": 0.9,
                                "reasoning": "reviewed",
                            }
                        )
                    }
                }
            ]
        },
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://localhost:8000/v1/",
        "http://localhost:8000/v1/chat/completions",
    ],
)
def test_vllm_url_and_no_implicit_auth(url, tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "do-not-send-to-local-server")
    config = vllm_config(url, "my-judge")

    def post(endpoint, **kwargs):
        assert endpoint == "http://localhost:8000/v1/chat/completions"
        assert kwargs["headers"] == {}
        assert kwargs["json"]["model"] == "my-judge"
        return response()

    monkeypatch.setattr(httpx, "post", post)
    result = DocumentJudge(config, tmp_path / "cache").judge(
        {"id": "x", "text": "document"}
    )
    assert result["verdict"] == "clean"


@pytest.mark.parametrize(
    "url",
    [
        "localhost:8000",
        "file:///tmp/server",
        "http://user:secret@localhost:8000",
        "http://localhost:8000?key=secret",
    ],
)
def test_invalid_vllm_url(url):
    with pytest.raises(ValueError, match="HTTP"):
        vllm_config(url, "judge")


def test_cli_vllm_options(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from midtraining_data.cli import app
    import midtraining_data.postjudge as module

    settings, _ = setup_corpus(tmp_path)
    config_path = tmp_path / "source.yaml"
    config_path.write_text(json.dumps(settings.model_dump(mode="json")))

    def run(settings, llm, output, **kwargs):
        assert llm.endpoint == "http://localhost:8000/v1/chat/completions"
        assert llm.model == "judge" and llm.api_key_environment_variable == ""
        assert llm.max_input_characters == 5000
        return {"status": "completed"}

    monkeypatch.setattr(module, "run_postjudge", run)
    result = CliRunner().invoke(
        app,
        [
            "judge-existing",
            "-c",
            str(config_path),
            "--output",
            str(tmp_path / "judged"),
            "--judge-url",
            "http://localhost:8000",
            "--model-name",
            "judge",
            "--max-input-characters",
            "5000",
        ],
    )
    assert result.exit_code == 0, result.output


def test_export_cache_and_oversize_preserve_original_and_spans(tmp_path, monkeypatch):
    settings, llm = setup_corpus(tmp_path)
    original = {
        p: p.read_bytes()
        for root in (settings.paths.final_data, settings.paths.auxiliary)
        for p in root.rglob("*.jsonl")
    }
    calls = []

    def post(url, **kwargs):
        payload = json.loads(kwargs["json"]["messages"][1]["content"])
        calls.append(payload)
        return response("partial_fix" if payload["id"].endswith("bad") else "clean")

    monkeypatch.setattr(httpx, "post", post)
    first = run_postjudge(settings, llm, tmp_path / "judged")
    assert len(calls) == 2
    assert first["counts"]["needs_review"] == 1
    export = Path(first["export"])
    assert validate_output_tree(export / "final_data", export / "auxiliary")["valid"]
    kept = json.loads((export / "final_data/issue_pr/part-judged.jsonl").read_text())
    assert kept == {"id": "issue_pr:clean", "text": "Sửa lỗi tiếng Việt"}
    sidecar = json.loads(
        (export / "auxiliary/provenance/issue_pr/part-judged.jsonl").read_text()
    )
    assert sidecar["loss_spans"] == [
        {
            "start": 0,
            "end": len(kept["text"].encode()),
            "kind": "problem_statement",
            "loss": True,
        }
    ]
    second = run_postjudge(settings, llm, tmp_path / "judged")
    assert second["counts"]["cache_hits"] == 3
    assert len(calls) == 2
    assert all(path.read_bytes() == content for path, content in original.items())


def test_cache_invalidates_on_text_and_model(tmp_path, monkeypatch):
    _, llm = setup_corpus(tmp_path)
    calls = []
    monkeypatch.setattr(
        httpx, "post", lambda *args, **kwargs: (calls.append(1) or response())
    )
    judge = DocumentJudge(llm, tmp_path / "cache")
    judge.judge({"id": "same", "text": "one"})
    judge.judge({"id": "same", "text": "two"})
    judge.judge({"id": "same", "text": "two"})
    DocumentJudge(llm.model_copy(update={"model": "other"}), tmp_path / "cache").judge(
        {"id": "same", "text": "two"}
    )
    assert len(calls) == 3


def test_errors_are_not_accepted_or_cached(tmp_path, monkeypatch):
    settings, llm = setup_corpus(tmp_path)
    monkeypatch.setattr(
        httpx, "post", lambda *args, **kwargs: response("invented_verdict")
    )
    result = run_postjudge(settings, llm, tmp_path / "judged")
    assert result["status"] == "completed_with_errors"
    assert result["counts"]["errors"] == 2
    assert result["validation"]["records"] == 0
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response())
    retry = run_postjudge(settings, llm, tmp_path / "judged")
    assert retry["counts"]["clean"] == 2
    assert retry["counts"]["cache_hits"] == 1


def test_dry_run_disabled_and_source_overlap(tmp_path):
    settings, _ = setup_corpus(tmp_path)
    output = tmp_path / "judged"
    result = run_postjudge(
        settings, LLMConfig(max_input_characters=1000), output, dry_run=True, limit=2
    )
    assert result["samples"] == 2 and result["provider_calls"] == 0
    assert not output.exists()
    with pytest.raises(ValueError, match="Enable"):
        run_postjudge(settings, LLMConfig(), output)
    with pytest.raises(ValueError, match="separate"):
        run_postjudge(settings, LLMConfig(), settings.paths.final_data / "filtered")


def test_checksum_mismatch_blocks_provider(tmp_path, monkeypatch):
    settings, llm = setup_corpus(tmp_path)
    path = next(settings.paths.final_data.rglob("*.jsonl"))
    path.write_text(path.read_text().replace("Unrelated patch", "Tampered patch"))

    def no_call(*args, **kwargs):
        pytest.fail("Provider must not see a checksum-mismatched sample")

    monkeypatch.setattr(httpx, "post", no_call)
    with pytest.raises(ValueError, match="checksum"):
        run_postjudge(settings, llm, tmp_path / "judged")
    assert not (tmp_path / "judged/latest.json").exists()
