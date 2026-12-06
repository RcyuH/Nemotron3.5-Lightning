"""Download and normalize the three external SWE data families.

The output is ordinary metadata JSONL, so the existing clone/build pipeline can
produce issue/PR, repository, and diff documents without a second serializer.
All downloads are resumable at the file level and every source has an explicit
row limit; GH Archive is streamed and never downloaded as one giant file.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import threading
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import httpx
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


SWE_GYM = "SWE-Gym/SWE-Gym-Raw"
TRANSFORMERS_PR = "evalstate/transformers-pr"
PREEQUAL_BSON = (
    "https://raw.githubusercontent.com/snail-unamur/PReQual-dataset/main/"
    "dump/PReQual/pull_requests.bson"
)


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _write_rows(path: Path, rows: Iterable[dict[str, Any]], limit: int | None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            if limit is not None and count >= limit:
                break
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")
            count += 1
    return count


def download_swe_gym(output: Path, limit: int | None) -> int:
    """Stream SWE-Gym Raw through `datasets`, keeping no Arrow cache copy."""
    from datasets import load_dataset

    dataset = load_dataset(SWE_GYM, split="train", streaming=True)

    def rows() -> Iterable[dict[str, Any]]:
        for row in dataset:
            yield {
                "instance_id": _text(row.get("instance_id")),
                "repo": _text(row.get("repo")),
                "pull_number": row.get("pull_number"),
                "base_commit": _text(row.get("base_commit")),
                "patch": _text(row.get("patch")),
                "test_patch": _text(row.get("test_patch")),
                "problem_statement": _text(row.get("problem_statement")),
                "pr_description": "",
                "hints_text": _text(row.get("hints_text")),
                "created_at": _text(row.get("created_at")),
                "language": "Python",
                "license": "",
                "meta": {"source": SWE_GYM},
            }

    return _write_rows(output / "SWE-Gym-Raw" / "data.jsonl", rows(), limit)


def _download_transformers_files(raw: Path) -> dict[str, Path]:
    raw.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for name in ("pull_requests.parquet", "pr_diffs.parquet", "reviews.parquet", "comments.parquet"):
        files[name] = Path(
            hf_hub_download(
                TRANSFORMERS_PR,
                name,
                repo_type="dataset",
                local_dir=raw,
            )
        )
    return files


def download_transformers_pr(output: Path, raw: Path, limit: int | None) -> int:
    files = _download_transformers_files(raw)
    prs = pq.read_table(files["pull_requests.parquet"]).to_pylist()
    diffs = {
        (r.get("repo"), int(r.get("pull_request_number", 0))): r
        for r in pq.read_table(files["pr_diffs.parquet"]).to_pylist()
    }
    comments: dict[int, list[str]] = defaultdict(list)
    for row in pq.read_table(files["comments.parquet"]).to_pylist():
        if row.get("parent_kind") == "pull_request" and row.get("body"):
            comments[int(row["parent_number"])].append(_text(row["body"]))
    reviews: dict[int, list[str]] = defaultdict(list)
    for row in pq.read_table(files["reviews.parquet"]).to_pylist():
        if row.get("body"):
            reviews[int(row["pull_request_number"])].append(_text(row["body"]))

    def rows() -> Iterable[dict[str, Any]]:
        for row in prs:
            repo = _text(row.get("repo"))
            number = int(row.get("number") or 0)
            diff = diffs.get((repo, number), {}).get("diff", "")
            if not repo or not row.get("base_sha") or not _text(diff).strip():
                continue
            discussion = comments[number] + reviews[number]
            yield {
                "instance_id": f"transformers-pr-{number}",
                "repo": repo,
                "pull_number": number,
                "base_commit": _text(row.get("base_sha")),
                "patch": _text(diff),
                "test_patch": "",
                "problem_statement": _text(row.get("title")),
                "pr_description": _text(row.get("body")),
                "hints_text": "\n\n".join(discussion),
                "created_at": _text(row.get("created_at")),
                "language": "Python",
                "license": "",
                "meta": {"source": TRANSFORMERS_PR, "html_url": row.get("html_url")},
            }

    return _write_rows(output / "Transformers-PR" / "data.jsonl", rows(), limit)


def _github_client(token: str | None) -> httpx.Client:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "nemotron-midtraining"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(headers=headers, timeout=60, follow_redirects=True)


def _github_pr_row(client: httpx.Client, repo: str, number: int, source: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    response = client.get(f"https://api.github.com/repos/{repo}/pulls/{number}")
    if response.status_code != 200:
        return None
    value = response.json()
    base = ((value.get("base") or {}).get("sha") or "").strip()
    if not base:
        return None
    diff_response = client.get(f"https://github.com/{repo}/pull/{number}.diff", headers={"Accept": "text/plain"})
    if diff_response.status_code != 200 or not diff_response.text.strip():
        return None
    comments = _text(meta.get("comments"))
    reviews = _text(meta.get("reviews"))
    return {
        "instance_id": f"{source.lower().replace(' ', '-')}-{repo.replace('/', '__')}-{number}",
        "repo": repo,
        "pull_number": number,
        "base_commit": base,
        "patch": diff_response.text,
        "test_patch": "",
        "problem_statement": _text((value.get("title") or "")).strip(),
        "pr_description": _text(value.get("body")),
        "hints_text": "\n\n".join(x for x in (comments, reviews) if x),
        "created_at": _text(value.get("created_at")),
        "language": None,
        "license": "",
        "meta": {"source": source, "html_url": value.get("html_url")},
    }


def download_preequal(
    output: Path,
    raw: Path,
    limit: int | None,
    token: str | None,
    workers: int = 12,
) -> int:
    """Download the small BSON metadata dump; enrich only the requested PRs."""
    raw.mkdir(parents=True, exist_ok=True)
    bson_path = raw / "pull_requests.bson"
    if not bson_path.exists():
        with httpx.stream("GET", PREEQUAL_BSON, timeout=120, follow_redirects=True) as response:
            response.raise_for_status()
            with bson_path.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
    from bson import decode_file_iter

    client = _github_client(token)
    tree_response = client.get(
        "https://api.github.com/repos/snail-unamur/PReQual-dataset/git/trees/main?recursive=1"
    )
    tree_response.raise_for_status()
    base_commits: dict[tuple[str, int], str] = {}
    pattern = re.compile(
        r"^analysis/([^/]+)/([^/]+)/pr_(\d+)/merge_base_([0-9a-fA-F]{7,64})\.zip$"
    )
    for entry in tree_response.json().get("tree", []):
        match = pattern.match(_text(entry.get("path")))
        if match:
            base_commits[(f"{match.group(1)}/{match.group(2)}", int(match.group(3)))] = match.group(4).lower()

    # The BSON dump is only a few thousand records. Read it once, then fetch
    # public .diff endpoints concurrently; the old sequential implementation
    # made a full run take hours due to GitHub latency.
    candidates: list[tuple[dict[str, Any], str, int, str]] = []
    with bson_path.open("rb") as stream:
        for item in decode_file_iter(stream):
            meta = item.get("meta") or {}
            repo = f"{item.get('org', '')}/{item.get('repo', '')}".strip("/")
            number = int(meta.get("number") or 0)
            base = base_commits.get((repo, number))
            if repo and number and base:
                candidates.append((item, repo, number, base))
    if limit is not None:
        candidates = candidates[:limit]

    local = threading.local()

    def fetch(candidate: tuple[dict[str, Any], str, int, str]) -> dict[str, Any] | None:
        item, repo, number, base = candidate
        worker_client = getattr(local, "client", None)
        if worker_client is None:
            worker_client = _github_client(token)
            local.client = worker_client
        try:
            response = worker_client.get(
                f"https://github.com/{repo}/pull/{number}.diff",
                headers={"Accept": "text/plain"},
            )
        except httpx.HTTPError:
            return None
        if response.status_code != 200 or not response.text.strip():
            return None
        meta = item.get("meta") or {}
        discussion = "\n\n".join(
            _text(x.get("body")) for x in item.get("comments", []) if x.get("body")
        )
        reviews = "\n\n".join(
            _text(x.get("body")) for x in item.get("reviews", []) if x.get("body")
        )
        return {
            "instance_id": f"preequal-{repo.replace('/', '__')}-{number}",
            "repo": repo,
            "pull_number": number,
            "base_commit": base,
            "patch": response.text,
            "test_patch": "",
            "problem_statement": _text(meta.get("title")),
            "pr_description": _text(meta.get("body")),
            "hints_text": "\n\n".join(x for x in (discussion, reviews) if x),
            "created_at": _text(meta.get("created_at")),
            "language": None,
            "license": "",
            "meta": {"source": "PReQual"},
        }

    def rows() -> Iterable[dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(fetch, candidate) for candidate in candidates]
            for future in as_completed(futures):
                value = future.result()
                if value is not None:
                    yield value

    try:
        return _write_rows(output / "PReQual" / "data.jsonl", rows(), None)
    finally:
        client.close()


def download_gh_archive(output: Path, date: str, hour: int, limit: int | None, token: str | None) -> int:
    """Stream one GH Archive hour and enrich PullRequestEvent rows via GitHub."""
    url = f"https://data.gharchive.org/{date}-{hour:02d}.json.gz"
    client = _github_client(token)
    events = 0

    def rows() -> Iterable[dict[str, Any]]:
        nonlocal events
        with httpx.stream("GET", url, timeout=120, follow_redirects=True) as response:
            if response.status_code == 404:
                print(f"GH Archive hour is unavailable: {url}", file=sys.stderr)
                return
            response.raise_for_status()
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            buffer = b""
            for chunk in response.iter_raw():
                buffer += decompressor.decompress(chunk)
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    if limit is not None and events >= limit:
                        break
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") != "PullRequestEvent":
                        continue
                    payload = event.get("payload") or {}
                    if payload.get("action") not in {"opened", "closed"}:
                        continue
                    repo = _text((event.get("repo") or {}).get("name"))
                    number = int((payload.get("pull_request") or {}).get("number") or 0)
                    if not repo or not number:
                        continue
                    value = _github_pr_row(client, repo, number, "GH-Archive", {})
                    if value:
                        events += 1
                        yield value
                if limit is not None and events >= limit:
                    break

    try:
        return _write_rows(output / "GH-Archive" / f"{date}-{hour:02d}.jsonl", rows(), limit)
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--swe-gym-limit", type=int, default=100)
    parser.add_argument("--transformers-limit", type=int, default=100)
    parser.add_argument("--preequal-limit", type=int, default=25)
    parser.add_argument("--preequal-workers", type=int, default=12)
    parser.add_argument("--gh-date", help="YYYY-MM-DD; omit to skip GH Archive")
    parser.add_argument("--gh-hour", type=int, default=0)
    parser.add_argument("--gh-limit", type=int, default=10)
    parser.add_argument("--github-token", default=os.environ.get("GITHUB_TOKEN"))
    args = parser.parse_args()
    if args.gh_hour not in range(24):
        parser.error("--gh-hour must be between 0 and 23")
    # A non-positive limit means "all rows" for the bounded pilot flags.
    swe_limit = args.swe_gym_limit if args.swe_gym_limit > 0 else None
    transformers_limit = args.transformers_limit if args.transformers_limit > 0 else None
    preequal_limit = args.preequal_limit if args.preequal_limit > 0 else None
    summary: dict[str, Any] = {}
    summary["swe_gym_raw"] = download_swe_gym(args.output_dir, swe_limit)
    summary["transformers_pr"] = download_transformers_pr(args.output_dir, args.raw_dir / "transformers-pr", transformers_limit)
    summary["preequal"] = download_preequal(
        args.output_dir,
        args.raw_dir / "preequal",
        preequal_limit,
        args.github_token,
        workers=args.preequal_workers,
    )
    if args.gh_date:
        summary["gh_archive"] = download_gh_archive(args.output_dir, args.gh_date, args.gh_hour, args.gh_limit, args.github_token)
    else:
        summary["gh_archive"] = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / ".download-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
