"""Parent-only progress: Rich on a terminal, periodic plain lines in log files."""

from __future__ import annotations

import sys
import time


class PrepProgress:
    def __init__(
        self,
        description,
        *,
        mode="auto",
        interval=10.0,
        total=None,
        unit="samples",
        metrics=None,
        stream=None,
    ):
        self.stream = sys.stderr if stream is None else stream
        self.mode = (
            ("bar" if self.stream.isatty() else "log") if mode == "auto" else mode
        )
        self.description, self.interval = description, interval
        self.total, self.unit, self.metrics = total, unit, metrics
        self.completed = 0
        self.started = self.last_emit = 0.0
        self.bar = None

    def __enter__(self):
        self.started = self.last_emit = time.monotonic()
        if self.mode == "bar":
            from rich.console import Console
            from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

            self.bar = Progress(
                TextColumn("{task.description}", markup=False),
                BarColumn(),
                TextColumn("{task.fields[status]}", markup=False),
                TimeElapsedColumn(),
                console=Console(file=self.stream, force_terminal=True, highlight=False),
                refresh_per_second=2,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self.task = self.bar.add_task(
                self.description, total=self.total, status=self._status()
            )
            self.bar.start()
        else:
            self._emit("started")
        return self

    def _status(self):
        elapsed = max(time.monotonic() - self.started, 0.0)
        text = f"{self.completed:,}"
        if self.total is not None:
            text += f"/{self.total:,}"
        text += f" {self.unit}"
        if self.total:
            text += f" ({100 * self.completed / self.total:.1f}%)"
        text += f" elapsed={elapsed:.1f}s rate={self.completed / max(elapsed, 1e-9):,.1f} {self.unit}/s"
        if self.total is not None and self.completed > 0:
            remaining = max(0, self.total - self.completed)
            text += f" eta={elapsed * remaining / self.completed:.1f}s"
        if self.metrics:
            text += " " + " ".join(f"{k}={v}" for k, v in self.metrics().items())
        return text

    def _emit(self, state):
        if self.mode == "log":
            print(
                f"[prep] {self.description} {state}: {self._status()}",
                file=self.stream,
                flush=True,
            )

    def advance(self, amount=1):
        self.completed += amount
        if self.mode == "off":
            return
        now = time.monotonic()
        # Throttle formatting/metrics work too, not just terminal writes.
        delay = 0.5 if self.mode == "bar" else self.interval
        if now - self.last_emit >= delay:
            self.last_emit = now
            if self.bar is not None:
                self.bar.update(
                    self.task, completed=self.completed, status=self._status()
                )
            else:
                self._emit("running")

    def __exit__(self, exc_type, exc, tb):
        state = "failed" if exc_type is not None else "done"
        if self.bar is not None:
            self.bar.update(
                self.task,
                completed=self.completed,
                description=f"{self.description} {state}",
                status=self._status(),
            )
            self.bar.stop()
        else:
            self._emit(state)
        return False
