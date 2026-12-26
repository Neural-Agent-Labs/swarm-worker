"""Live console dashboard for SWARM worker."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime

from worker_agent.console import safe_print

# ANSI color codes
R = "\033[0m"
B = "\033[1m"
D = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
WHITE = "\033[37m"
BCYAN = "\033[96m"
BGREEN = "\033[92m"
BYELLOW = "\033[93m"
BRED = "\033[91m"
BWHITE = "\033[97m"

BOX_TL = "╔"
BOX_TR = "╗"
BOX_BL = "╚"
BOX_BR = "╝"
BOX_H = "═"
BOX_V = "║"
BOX_ML = "╠"
BOX_MR = "╣"


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    earned: float
    timestamp: str
    success: bool = True
    error: str = ""


@dataclass
class WorkerDashboard:
    gpu_model: str
    vram_mb: int
    email: str
    loaded_model: str = ""
    balance: float = 0.0

    jobs_completed: int = 0
    jobs_failed: int = 0
    earned_session: float = 0.0
    current_job: str = ""
    # Why this worker is not asking for work, for the one person who can fix it.
    # Set from the poll loop's readiness check; empty means it is asking.
    not_ready_reason: str = ""
    not_ready_detail: str = ""
    recent_jobs: list[JobRecord] = field(default_factory=list)
    _start_time: float = field(default_factory=time.monotonic)

    @property
    def uptime_str(self) -> str:
        elapsed = int(time.monotonic() - self._start_time)
        h, remainder = divmod(elapsed, 3600)
        m, s = divmod(remainder, 60)
        if h > 0:
            return f"{h}h {m:02d}m"
        return f"{m}m {s:02d}s"

    def record_job(self, job_id: str, job_type: str, earned: float) -> None:
        self.jobs_completed += 1
        self.earned_session += earned
        ts = datetime.now().strftime("%H:%M:%S")
        self.recent_jobs.insert(0, JobRecord(job_id, job_type, earned, ts))
        if len(self.recent_jobs) > 20:
            self.recent_jobs = self.recent_jobs[:20]
        self.current_job = ""

    def record_failure(self, job_id: str, error: str) -> None:
        self.jobs_failed += 1
        ts = datetime.now().strftime("%H:%M:%S")
        self.recent_jobs.insert(0, JobRecord(job_id, "error", 0, ts, False, error))
        if len(self.recent_jobs) > 20:
            self.recent_jobs = self.recent_jobs[:20]
        self.current_job = ""

    def _strip_ansi(self, text: str) -> str:
        return re.sub(r"\033\[[0-9;]*m", "", text)

    def render(self, width: int = 78) -> str:
        """Render the full dashboard as a string."""
        w = width
        inner = w - 4

        lines: list[str] = []

        def box(text: str, color: str = CYAN) -> str:
            clean_len = len(self._strip_ansi(text))
            pad = max(0, inner - clean_len)
            return f"{color}{BOX_V}{R} {text}{' ' * pad} {color}{BOX_V}{R}"

        def top(color: str = CYAN) -> str:
            return f"{color}{BOX_TL}{BOX_H * (w - 2)}{BOX_TR}{R}"

        def bot(color: str = CYAN) -> str:
            return f"{color}{BOX_BL}{BOX_H * (w - 2)}{BOX_BR}{R}"

        def sep(color: str = CYAN) -> str:
            return f"{color}{BOX_ML}{BOX_H * (w - 2)}{BOX_MR}{R}"

        status_color = BGREEN
        status_text = "ONLINE"
        if self.current_job:
            status_color = BYELLOW
            status_text = "WORKING"
        if self.not_ready_reason:
            # A blocked worker used to show a green ONLINE while quietly asking
            # for nothing. The owner is the only person who can fix a full disk
            # or a card that fell off the bus, and the hub's /metrics is not
            # somewhere they will think to look -- this screen is.
            status_color = BYELLOW
            status_text = "NOT READY"

        lines.append(top())
        header = f"{B}SWARM Worker{R}"
        header_clean = len("SWARM Worker")
        status_part = f"{status_color}{B}{status_text}{R}"
        status_clean = len(status_text)
        gap = inner - header_clean - status_clean
        lines.append(f"{CYAN}{BOX_V}{R} {header}{' ' * gap}{status_part} {CYAN}{BOX_V}{R}")
        lines.append(sep())
        if self.not_ready_reason:
            lines.append(box(f"{BYELLOW}Not asking for work: {self.not_ready_reason}{R}"))
            if self.not_ready_detail:
                lines.append(box(f"{D}{self.not_ready_detail}{R}"))
            lines.append(sep())
        lines.append(box(f"GPU      {BWHITE}{self.gpu_model}{R}          VRAM {BWHITE}{self.vram_mb} MB{R}"))
        model_str = self.loaded_model or "auto"
        lines.append(box(f"Model    {BCYAN}{model_str}{R}         Uptime {BWHITE}{self.uptime_str}{R}"))
        lines.append(box(f"Account  {BWHITE}{self.email}{R}"))
        lines.append(sep())

        current = self.current_job or "idle"
        current_color = BYELLOW if self.current_job else D
        lines.append(box(
            f"Jobs: {BGREEN}{self.jobs_completed}{R} completed  "
            f"{BRED}{self.jobs_failed}{R} failed     "
            f"Current: {current_color}{current}{R}"
        ))
        lines.append(box(f"Earned this session: {BGREEN}{self.earned_session:.2f}{R} credits"))
        lines.append(sep())

        # Recent jobs (last 5)
        shown = self.recent_jobs[:5]
        if shown:
            for job in shown:
                if job.success:
                    earned_str = f"+{job.earned:.2f} credits" if job.earned > 0 else "completed"
                    lines.append(box(
                        f"{D}[{job.timestamp}]{R} Job {job.job_id[:8]}.. "
                        f"({job.job_type}) {BGREEN}{earned_str}{R}"
                    ))
                else:
                    lines.append(box(
                        f"{D}[{job.timestamp}]{R} Job {job.job_id[:8]}.. "
                        f"{BRED}FAILED: {job.error[:30]}{R}"
                    ))
        else:
            lines.append(box(f"{D}Waiting for jobs...{R}"))

        lines.append(sep())
        lines.append(box(f"{D}Press Ctrl+C to stop{R}"))
        lines.append(bot())

        return "\n".join(lines)

    def print_dashboard(self) -> None:
        """Clear screen and print dashboard.

        Through `safe_print`, because this is called from `run_worker` before
        the poll loop and an exception here takes the whole worker with it. On
        a console with a legacy code page the box characters are unencodable,
        so `print` raised `UnicodeEncodeError` and the machine sat registered,
        with its local API answering, never asking for a job. A dashboard
        nobody can draw is a cosmetic loss; a worker that does not poll is the
        product.
        """
        safe_print("\033[2J\033[H", end="")  # ANSI clear screen + cursor to top
        safe_print(self.render())
