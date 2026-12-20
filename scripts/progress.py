"""Terminal progress tracker: checklist of stages + live bar with elapsed/ETA/RAM."""
import sys, time, threading
import numpy as np


def ram():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"{(vm.total - vm.available) / 1e9:.1f}/{vm.total / 1e9:.1f}GB"
    except Exception:
        return "n/a"


def fmt(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class Progress:
    BAR = 24
    ICON = {"todo": "⬜", "run": "▶️ ", "done": "✅", "skip": "⏭️ "}

    def __init__(self, stages):
        """stages: list of (name, weight, is_seed)"""
        self.st = [dict(name=n, w=float(w), seed=bool(s), state="todo", t=None) for n, w, s in stages]
        self.total = sum(s["w"] for s in self.st)
        self.t0 = time.time()
        self.cur = None
        self.seed_times = []
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._beat, daemon=True)

    # ---------- stage control ----------
    def begin(self, name):
        with self.lock:
            self.cur = next(i for i, s in enumerate(self.st) if s["name"] == name)
            self.st[self.cur].update(state="run", t=time.time())
            self._checklist()

    def end(self, skipped=False):
        with self.lock:
            s = self.st[self.cur]
            if s["seed"] and not skipped:
                self.seed_times.append(time.time() - s["t"])
            s["state"] = "skip" if skipped else "done"
            self.cur = None

    def start(self):
        self._checklist()
        self._th.start()

    def stop(self):
        self._stop.set()
        with self.lock:
            self._clear()
            sys.stdout.write(self._line(final=True) + "\n")
            sys.stdout.flush()

    # ---------- computation ----------
    def _frac(self):
        done = sum(s["w"] for s in self.st if s["state"] in ("done", "skip"))
        if self.cur is not None:
            s = self.st[self.cur]
            if s["seed"] and self.seed_times:
                avg = float(np.mean(self.seed_times))
                done += s["w"] * min((time.time() - s["t"]) / avg, 0.97)
        return done / self.total

    def _eta(self):
        if not self.seed_times:
            return None
        avg = float(np.mean(self.seed_times))
        left = sum(1 for s in self.st if s["seed"] and s["state"] == "todo")
        cur_rest = 0.0
        if self.cur is not None and self.st[self.cur]["seed"]:
            cur_rest = max(avg - (time.time() - self.st[self.cur]["t"]), 0.03 * avg)
        return left * avg + cur_rest + 20

    def _line(self, final=False):
        f = 1.0 if final else self._frac()
        n = int(round(f * self.BAR))
        bar = "█" * n + "░" * (self.BAR - n)
        k = sum(1 for s in self.st if s["state"] in ("done", "skip"))
        name = "finished" if final else (self.st[self.cur]["name"] if self.cur is not None else "-")
        eta = "0" if final else (fmt(self._eta()) if self._eta() is not None else "after 1st seed")
        return (f"[{bar}] {f * 100:3.0f}% | {min(k + (0 if final else 1), len(self.st))}/{len(self.st)} {name}"
                f" | {fmt(time.time() - self.t0)} | ETA {eta} | RAM {ram()}")

    # ---------- output ----------
    def _clear(self):
        sys.stdout.write("\r" + " " * 118 + "\r")

    def log(self, msg):
        with self.lock:
            self._clear()
            print(msg, flush=True)

    def _checklist(self):
        self._clear()
        print("\n── progress " + "─" * 40)
        for i, s in enumerate(self.st, 1):
            extra = ""
            if s["state"] == "done" and s["t"]:
                extra = ""
            print(f"  {self.ICON[s['state']]} {i:>2}. {s['name']}")
        done = sum(1 for s in self.st if s["state"] in ("done", "skip"))
        print(f"  → {done}/{len(self.st)} stages done, {len(self.st) - done} remaining")
        print("─" * 52, flush=True)

    def _beat(self):
        while not self._stop.wait(2.0):
            with self.lock:
                sys.stdout.write("\r" + self._line())
                sys.stdout.flush()
