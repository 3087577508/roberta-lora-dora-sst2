"""Check power and available RAM without temperature polling."""
from pathlib import Path
import time
import psutil

STOP = Path('results/STOP')
last = 0


def check(tag, force=False):
    global last
    if STOP.exists():
        raise RuntimeError(STOP.read_text())
    if not force and time.monotonic() - last < 4:
        return
    last = time.monotonic()
    ram = psutil.virtual_memory().available // 2**20
    battery = psutil.sensors_battery()
    ac = battery is None or battery.power_plugged
    if ram < 512 or not ac:
        message = f'Safety pause in {tag} with {ram} MiB free, AC {ac}'
        STOP.write_text(message)
        raise RuntimeError(message)
