from __future__ import annotations

import copy
import gzip
import hashlib
import json
from itertools import islice, zip_longest
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq

from .config import SourceConfig
from .build_ci import masked_char_spans
from .errors import InvalidRecord
from .masks import TokenDocument, append_eos, tokenize_text


class JsonLine(NamedTuple):
    path: Path
    data: bytes

    def decode(self, *, skip_errors: bool):
        try:
            if not self.data.strip():
                raise ValueError(f"Blank JSONL record in {self.path}")
            row = json.loads(self.data.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object in {self.path}")
            return row
        except (ValueError, UnicodeError) as exc:
            if not skip_errors:
                raise
            # Keep a slot for the bad line so paired sidecars stay in sync.
            return InvalidRecord(type(exc).__name__, str(exc)[:2000])


def records(path: Path, *, skip_errors: bool = False, defer_json: bool = False):
    if path.suffix in (".parquet", ".pq"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            for line in stream:
                record = JsonLine(path, line)
                yield record if defer_json else record.decode(skip_errors=skip_errors)


def sidecar_path(source: SourceConfig, path: Path) -> Path:
    if source.root_pairs is not None:
        path = path.resolve()
        matches = [
            pair
            for pair in source.root_pairs
            if path.is_relative_to(pair.final_root.expanduser().resolve())
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Source {source.name}: input {path} must match exactly one root_pairs final_root; "
                f"matched {len(matches)}"
            )
        pair = matches[0]
        return (
            pair.auxiliary_root.expanduser().resolve()
            / "provenance"
            / path.relative_to(pair.final_root.expanduser().resolve())
        )
    assert source.final_root is not None and source.auxiliary_root is not None
    return source.auxiliary_root / "provenance" / path.relative_to(source.final_root)


def input_rows(
    source: SourceConfig,
    paths: list[Path],
    *,
    skip_errors: bool = False,
    defer_json: bool = False,
):
    count = 0
    for path in paths:
        pairs = (
            zip_longest(
                records(path, skip_errors=skip_errors, defer_json=defer_json),
                records(
                    sidecar_path(source, path),
                    skip_errors=skip_errors,
                    defer_json=defer_json,
                ),
            )
            if source.format == "masked_text"
            else (
                (row, None)
                for row in records(path, skip_errors=skip_errors, defer_json=defer_json)
            )
        )
        if source.max_records is not None:
            pairs = islice(pairs, max(0, source.max_records - count))
        for row_index, (row, meta) in enumerate(pairs):
            if row is None or (source.format == "masked_text" and meta is None):
                message = f"Text/sidecar row count mismatch: {path}"
                if not skip_errors:
                    raise ValueError(message)
                if row is None:
                    row = InvalidRecord("ValueError", message)
                else:
                    meta = InvalidRecord("ValueError", message)
            count += 1
            yield row, meta, {"path": str(path), "row_index": row_index}
        if source.max_records is not None and count >= source.max_records:
            return


def normalized_chat(row: dict, source: SourceConfig) -> tuple[list[dict], list[dict]]:
    messages = copy.deepcopy(row.get(source.messages_field))
    tools = copy.deepcopy(row.get(source.tools_field) or [])
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    tools = [json.loads(t) if isinstance(t, str) else t for t in tools]
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("Tool definitions must be JSON objects")
        fn = tool.get("function", tool)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("A tool definition must have a function name")
    pending: dict[str, str] = {}
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") not in {
            "system",
            "user",
            "assistant",
            "tool",
        }:
            raise ValueError(
                "Only text system/user/assistant/tool messages are supported"
            )
        if msg["role"] == "system" and i != 0:
            raise ValueError("System instructions must be the first message")
        if msg.get("content") is not None and not isinstance(msg["content"], str):
            raise ValueError("Multimodal message content is unsupported")
        if msg.get("reasoning_content") is not None and not isinstance(
            msg["reasoning_content"], str
        ):
            raise ValueError("reasoning_content must be text")
        if msg["role"] != "tool" and pending:
            raise ValueError("Unanswered tool calls before the next non-tool turn")
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list) or (calls and msg["role"] != "assistant"):
            raise ValueError("tool_calls must be a list on an assistant message")
        for call_index, call in enumerate(calls):
            fn = call.get("function", call)
            if not isinstance(fn.get("name"), str):
                raise ValueError("Tool call missing function name")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("Tool-call arguments must decode to a JSON object")
            fn["arguments"] = args
            call_id = call.get("id") or f"__anonymous_{i}_{call_index}"
            if call_id in pending:
                raise ValueError("Duplicate outstanding tool call ID")
            pending[call_id] = fn["name"]
        if msg["role"] == "tool":
            call_id = msg.get("tool_call_id")
            if call_id:
                if call_id not in pending:
                    raise ValueError(
                        "Tool response ID does not match an outstanding call"
                    )
                del pending[call_id]
            elif len(pending) == 1:
                # Some published trace schemas omit response IDs. A single
                # outstanding call is unambiguous; do not invent IDs in the text.
                pending.pop(next(iter(pending)))
            else:
                matches = [k for k, v in pending.items() if v == msg.get("name")]
                if len(matches) != 1:
                    raise ValueError(
                        "Orphan or ambiguous tool response without tool_call_id"
                    )
                del pending[matches[0]]
    if pending or messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
        raise ValueError(
            "Trajectory must end with an assistant completion, not an unfinished tool interaction"
        )
    if not any(m["role"] == "user" for m in messages):
        raise ValueError("Trajectory must contain a user request")
    return messages, tools


def build_document(
    row: dict,
    meta: dict | None,
    location: dict,
    source: SourceConfig,
    tokenizer,
    chat_template: str,
) -> TokenDocument:
    doc_id = row.get(source.id_field)
    if doc_id is None:
        if source.format == "masked_text":
            raise ValueError("masked_text requires an explicit id")
        doc_id = hashlib.sha256(
            json.dumps(location, sort_keys=True).encode()
        ).hexdigest()[:24]
    if (
        not isinstance(doc_id, (str, int))
        or isinstance(doc_id, bool)
        or not str(doc_id)
    ):
        raise ValueError("Document id must be a nonempty string or integer")
    doc_id = str(doc_id)
    provenance = {
        "source_name": source.name,
        "format": source.format,
        "split": source.split,
        **location,
    }
    if source.format == "messages":
        messages, tools = normalized_chat(row, source)
        result = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            chat_template=chat_template,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
            truncate_history_thinking=False,
            medium_effort=False,
            enable_thinking=True,
        )
        ids = list(result["input_ids"])
        mask = list(result["assistant_masks"])
        if len(ids) != len(mask) or any(v not in (0, 1) for v in mask):
            raise ValueError("Invalid assistant mask from chat template")
        if not any(mask):
            raise ValueError("Chat template did not mark any assistant tokens")
        # Keep source identifiers/outcome, never splice reference_patch into training text.
        provenance.update(
            {
                "message_count": len(messages),
                "assistant_turns": sum(m["role"] == "assistant" for m in messages),
            }
        )
        provenance["trace_metadata"] = {
            k: row[k]
            for k in ("repo", "instance_id", "trajectory_id", "resolved", "license")
            if k in row
        }
    else:
        text = row.get(source.text_field)
        if not isinstance(text, str):
            raise ValueError("Text must be a string")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        spans = None
        if source.format == "masked_text":
            if meta["id"] != doc_id or meta.get("text_sha256") != digest:
                raise ValueError(
                    "Sidecar ID/checksum mismatch (rows must be in the same order)"
                )
            spans = meta.get("loss_spans")
            if spans is None:
                raise ValueError("Missing loss_spans")
            provenance.update(
                {
                    "source": meta.get("source", {}),
                    "attributes": meta.get("attributes", {}),
                    "subtype": meta.get("subtype"),
                    "span_policy": "existing_auxiliary_v1",
                }
            )
        elif source.format == "build_ci_logs":
            provenance["log_loss_policy"] = source.log_loss_policy
            if source.log_loss_policy == "masked_spans":
                spans, span_stats = masked_char_spans(
                    text, row.get(source.masked_spans_field)
                )
                provenance.update(span_stats)
                provenance["masked_spans_field"] = source.masked_spans_field
            elif source.log_loss_policy == "explicit_spans":
                spans = row.get("loss_spans")
                if spans is None:
                    raise ValueError(
                        "Build/CI explicit_spans requires inline loss_spans"
                    )
        ids, mask, stats = tokenize_text(tokenizer, text, spans)
        provenance.update({"text_sha256": digest, **stats})
    document = TokenDocument(doc_id, ids, mask, provenance)
    should_append = (
        source.append_eos
        if source.append_eos is not None
        else source.format != "messages"
    )
    if should_append and ids:
        # Do not turn an entirely masked source document into an EOS-only sample.
        append_eos(document, tokenizer.eos_token_id, supervise=bool(mask and mask[-1]))
    return document
