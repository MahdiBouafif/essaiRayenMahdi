import resource
import subprocess
import threading
import time


def _gpu_power_watts() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        return sum(float(x) for x in out.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _cpu_seconds() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + kids.ru_utime + kids.ru_stime


class EnergyMeter:

    def __init__(self, period_s: float = 1.0):
        self.period_s = period_s
        self.gpu_joules = 0.0
        self._stop = threading.Event()

    def _sample(self) -> None:
        last = time.time()
        while not self._stop.wait(self.period_s):
            watts = _gpu_power_watts()
            now = time.time()
            if watts is not None:
                self.gpu_joules += watts * (now - last)
            last = now

    def __enter__(self) -> "EnergyMeter":
        self.t0, self.cpu0 = time.time(), _cpu_seconds()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.wall_s = time.time() - self.t0
        self.cpu_s = _cpu_seconds() - self.cpu0

    def summary(self) -> dict[str, float]:
        return {"wall_minutes": self.wall_s / 60, "cpu_core_hours": self.cpu_s / 3600,
                "gpu_kwh": self.gpu_joules / 3.6e6}
