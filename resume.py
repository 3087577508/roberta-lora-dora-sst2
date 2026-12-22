"""Resume a full grid after transient RAM pressure only."""
from pathlib import Path
import re
import subprocess
import sys
import time
import psutil

stop=Path('results/STOP')
for attempt in range(4):
    if stop.exists():
        cause=stop.read_text()
        if not re.fullmatch(r'Safety pause in [\w-]+ with \d+ MiB free, AC True',cause):
            sys.exit(cause)
        stable=0
        for _ in range(180):
            battery=psutil.sensors_battery()
            if battery and not battery.power_plugged:
                sys.exit('External power lost')
            free=psutil.virtual_memory().available//2**20
            stable=stable+1 if free>=1550 else 0
            if stable>=4:
                break
            time.sleep(5)
        else:
            sys.exit('Insufficient free memory after 15 minutes')
        if stop.read_text()!=cause:
            sys.exit('Stop condition changed')
        stop.rename(stop.with_name(f'ram-pause-{time.time_ns()}.txt'))
    result=subprocess.run([sys.executable,'-u','run.py','full'])
    if result.returncode==0 or not stop.exists():
        sys.exit(result.returncode)
sys.exit('Retry limit reached')
