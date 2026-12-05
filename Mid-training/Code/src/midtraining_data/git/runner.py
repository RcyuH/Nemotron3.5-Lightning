from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitCommandError(RuntimeError):
    def __init__(self, args: list[str], returncode: int, stderr: bytes):
        self.args_list = args
        self.returncode = returncode
        self.stderr_bytes = stderr
        message = stderr.decode("utf-8", errors="replace").strip()
        super().__init__(
            f"git command failed ({returncode}): {' '.join(args)}\n{message}"
        )


def run_git(
    repo: Path | None,
    args: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: int = 300,
    environment: dict[str, str] | None = None,
) -> bytes:
    command = ["git"]
    if repo is not None:
        command.extend(["-C", str(repo)])
    command.extend(args)
    env = os.environ.copy()
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "LC_ALL": "C",
        }
    )
    if environment:
        env.update(environment)
    completed = subprocess.run(
        command,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        env=env,
        check=False,
    )
    if completed.returncode:
        raise GitCommandError(command, completed.returncode, completed.stderr)
    return completed.stdout
