"""Device monitor: logs `tegrastats` (GPU, CPU, temperatures, power) every second during a
session. A no-op on machines without tegrastats (laptop)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class Tegrastats:
    def __init__(self, log_path, interval_ms=1000):
        self.path = Path(log_path)
        self.interval = interval_ms
        self.proc = None

    def start(self):
        exe = shutil.which("tegrastats")
        if exe is None:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen([exe, "--interval", str(self.interval), "--logfile",
                                      str(self.path)])
        return True

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None
