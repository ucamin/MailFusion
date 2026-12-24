"""Tiny dependency-free progress bar. Prints a live line to stderr.

Usage:
    from progress import Progress
    bar = Progress(len(items), "Generating")
    for x in items:
        ...
        bar.set_postfix(ok=n_ok, fail=n_fail)
        bar.update()
    bar.close()

Shows: desc [####----] n/total  pct  rate/s  eta  key=val ...
Falls back to plain newline prints when stderr is not a terminal (e.g. piped to a log),
so log files stay readable.
"""
import sys
import time


class Progress:
    def __init__(self, total=None, desc="", every=1):
        self.total = total
        self.desc = desc
        self.every = max(1, every)
        self.n = 0
        self.start = time.time()
        self.postfix = ""
        self.tty = sys.stderr.isatty()

    def set_postfix(self, **kw):
        self.postfix = " ".join(f"{k}={v}" for k, v in kw.items())

    def update(self, k=1):
        self.n += k
        if self.n % self.every == 0 or self.n == self.total:
            self._render()

    def _render(self):
        el = time.time() - self.start
        rate = self.n / el if el > 0 else 0.0
        total = self.total
        pct = f"{100 * self.n / total:5.1f}%" if total else ""
        eta = ""
        if total and rate > 0:
            rem = (total - self.n) / rate
            eta = f" eta {int(rem // 60):d}m{int(rem % 60):02d}s"
        bar = ""
        if total:
            w = 20
            filled = int(w * self.n / total)
            bar = "[" + "#" * filled + "-" * (w - filled) + "] "
        line = (f"{self.desc} {bar}{self.n}/{total if total else '?'} {pct}"
                f" {rate:4.1f}/s{eta}  {self.postfix}")
        if self.tty:
            sys.stderr.write("\r" + line + "   ")
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()

    def close(self):
        self._render()
        if self.tty:
            sys.stderr.write("\n")
        sys.stderr.flush()
