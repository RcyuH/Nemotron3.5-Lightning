"""Serializable record-level failures; infrastructure failures still propagate."""

from dataclasses import dataclass


@dataclass
class InvalidRecord:
    error_type: str
    message: str


@dataclass
class SampleFailure:
    record: dict


def failure(row, source, location, error_type, message, reason="sample_error"):
    doc_id = row.get(source.id_field) if isinstance(row, dict) else None
    if not isinstance(doc_id, (str, int)) or isinstance(doc_id, bool):
        doc_id = None
    return SampleFailure(
        {
            "id": str(doc_id) if doc_id is not None else None,
            "source_name": source.name,
            **location,
            "reason": reason,
            "error_type": error_type,
            "error": str(message)[:2000],
        }
    )
