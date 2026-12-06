from __future__ import annotations

import hashlib
import io

import pytest

from midtraining_data.prep.progress import PrepProgress
from midtraining_data.prep.pipeline import file_sha256, inventory


def test_auto_redirected_progress_is_plain_stderr(capsys):
    with PrepProgress("Hash raw", total=10, unit="bytes") as p:
        p.advance(10)
    out = capsys.readouterr()
    assert out.out == ""
    assert "Hash raw started" in out.err and "Hash raw done" in out.err
    assert "10/10 bytes (100.0%)" in out.err
    assert "\r" not in out.err and "\x1b" not in out.err


def test_periodic_updates_are_throttled_and_include_current_metrics(monkeypatch):
    from midtraining_data.prep import progress

    clock = [100.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: clock[0])
    stream = io.StringIO()
    values = {"accepted": 0}
    with PrepProgress(
        "Prep raw", mode="log", interval=10, stream=stream, metrics=lambda: values
    ) as p:
        clock[0] = 109
        p.advance()
        assert "running" not in stream.getvalue()
        clock[0] = 110
        values["accepted"] = 2
        p.advance()
        assert "running: 2 samples" in stream.getvalue()
        assert "accepted=2" in stream.getvalue()
    assert "eta=" not in stream.getvalue()


@pytest.mark.parametrize("mode", ["off", "log", "bar"])
def test_progress_closes_on_exception_and_does_not_swallow_it(mode):
    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="failed sample"):
        with PrepProgress("Test", mode=mode, stream=stream) as p:
            p.advance()
            raise RuntimeError("failed sample")
    if mode == "off":
        assert stream.getvalue() == ""
    else:
        assert "failed" in stream.getvalue()


def test_hash_counts_bytes_without_changing_digest(tmp_path, capsys):
    path = tmp_path / "large.jsonl"
    data = b"x" * (8 * 1024 * 1024 + 13)
    path.write_bytes(data)
    chunks = []
    expected = hashlib.sha256(data).hexdigest()
    assert file_sha256(path, on_chunk=chunks.append) == expected
    assert chunks == [8 * 1024 * 1024, 13]
    result = inventory([path], progress_mode="log", source="test")
    assert result[0]["sha256"] == expected
    output = capsys.readouterr()
    assert output.out == ""
    assert f"{len(data):,}/{len(data):,} bytes (100.0%)" in output.err
    assert "files=1/1" in output.err
