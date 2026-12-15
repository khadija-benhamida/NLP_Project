"""Cost logging (hardware, time, parameters) -> outputs/costs.csv. Required for the report."""
import csv
import platform
import time
from contextlib import contextmanager

from .utils import out_dir


def hardware():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def log_cost(system, phase, seconds, params="", notes=""):
    path = out_dir() / "costs.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["system", "phase", "seconds", "hardware", "params", "notes"])
        w.writerow([system, phase, round(seconds, 1), hardware(), params, notes])


@contextmanager
def timed(system, phase, params="", notes=""):
    """with timed('flan-t5-base', 'train', params='248M'): ..."""
    t0 = time.time()
    yield
    log_cost(system, phase, time.time() - t0, params, notes)
