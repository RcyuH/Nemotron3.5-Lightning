from __future__ import annotations

import re
from pathlib import PurePosixPath


CODE_EXTENSIONS = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cs": "csharp",
    ".php": "php",
    ".rb": "ruby",
    ".scala": "scala",
    ".lua": "lua",
    ".dart": "dart",
}

EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "vendor",
    "vendors",
    "third_party",
    "third-party",
    "dist",
    "build",
    "target",
    ".venv",
    "venv",
    "__pycache__",
}

LOCK_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "gemfile.lock",
    "composer.lock",
}

GENERATED_MARKERS = (
    "code generated",
    "generated file",
    "do not edit",
    "automatically generated",
    "auto-generated",
)

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b"),
)

PERMISSIVE_LICENSES = {
    "0bsd",
    "afl-3.0",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsl-1.0",
    "cc0-1.0",
    "ecl-2.0",
    "isc",
    "mit",
    "mit-0",
    "mpl-2.0",
    "ncsa",
    "postgresql",
    "unlicense",
    "zlib",
}


def programming_language(path: str) -> str | None:
    return CODE_EXTENSIONS.get(PurePosixPath(path).suffix.casefold())


def eligible_code_path(path: str) -> bool:
    pure = PurePosixPath(path)
    lowered_parts = {part.casefold() for part in pure.parts}
    return (
        programming_language(path) is not None
        and not (lowered_parts & EXCLUDED_DIRS)
        and pure.name.casefold() not in LOCK_FILES
    )


def decode_text(data: bytes, *, max_bytes: int) -> str | None:
    if len(data) > max_bytes or b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def looks_generated(path: str, text: str) -> bool:
    beginning = text[:2048].casefold()
    if any(marker in beginning for marker in GENERATED_MARKERS):
        return True
    suffix = PurePosixPath(path).suffix.casefold()
    if suffix in {".js", ".css"} and len(text) > 10_000:
        lines = text.splitlines()
        if lines and max(map(len, lines)) > 5_000:
            return True
    return False


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def permissive_license(value: str | None) -> bool:
    if not value:
        return False
    normalized = value.casefold().strip()
    return normalized in PERMISSIVE_LICENSES or any(
        part.strip() in PERMISSIVE_LICENSES
        for part in re.split(r"\s+(?:or|and)\s+", normalized)
    )
