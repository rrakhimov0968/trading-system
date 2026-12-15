"""Read-only measurement of the live loop's signal-to-submit delay.

The parser looks at log text only. It does not start, stop, or write to the
paper process.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def measure_submit_delay(log_dir: Path) -> dict:
    """Median seconds from 09:30 ET to the execution handler.

    A session counts when an iteration started within 15 minutes of the open,
    which drops days the process was started late.
    """
    events: Dict[str, List[tuple]] = {}
    for path in sorted(log_dir.glob("trading_system*.log*")):
        with path.open("r", errors="replace") as handle:
            for line in handle:
                if len(line) < 19 or line[4] != "-" or line[10] != " ":
                    continue
                try:
                    stamp = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    continue
                if stamp.hour < 9 or stamp.hour >= 16:
                    continue
                kind: Optional[str] = None
                if "Async Iteration" in line and "started" in line:
                    kind = "iter"
                elif "Current open positions" in line:
                    kind = "exec"
                elif "Signal approved for" in line and "qty=" in line:
                    kind = "appr"
                elif "Placing market order: sell" in line:
                    kind = "sell"
                if kind is None:
                    continue
                events.setdefault(stamp.date().isoformat(), []).append((stamp, kind))

    delays = []
    for day, rows in events.items():
        open_ts = datetime.strptime(day + " 09:30:00", "%Y-%m-%d %H:%M:%S")
        early = [stamp for stamp, kind in rows if kind == "iter" and 0 <= (stamp - open_ts).total_seconds() <= 15 * 60]
        if not early:
            continue
        exec_times = [stamp for stamp, kind in rows if kind == "exec" and stamp >= open_ts]
        if not exec_times:
            continue
        delays.append((min(exec_times) - open_ts).total_seconds())
    if not delays:
        return {"n": 0, "median": None}
    values = np.array(delays, dtype=np.float64)
    return {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "min": float(values.min()),
        "max": float(values.max()),
    }
