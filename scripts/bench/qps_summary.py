#!/usr/bin/env python3
"""Print one summary line per `vllm bench serve` result JSON given on argv."""

import json
import re
import sys
from pathlib import Path

results = []
for path in map(Path, sys.argv[1:]):
    # The sweep appends the load point after the engine and model labels.
    points = re.findall(r"(?:^|[-_])(qps|c)((?:[0-9]*\.)?[0-9]+)(?=[-_]|$)", path.stem)
    if not points:
        sys.exit(f"{path}: expected qps<rate> or c<concurrency> in the filename")
    label, val = points[-1]
    name = path.name.split("-", 1)[0]
    results.append((name, label, val, path))

for name, label, val, path in sorted(results, key=lambda row: (row[0], float(row[2]))):
    with path.open() as f:
        d = json.load(f)
    print(
        f"{name:>12} {label}={val:>4} dur={d['duration']:6.1f}s "
        f"completed={d['completed']} req/s={d['request_throughput']:.2f} "
        f"out_tok/s={d['output_throughput']:7.1f} "
        f"ttft p50={d['median_ttft_ms']:7.1f} p99={d['p99_ttft_ms']:8.1f} "
        f"tpot p50={d['median_tpot_ms']:6.2f} p99={d['p99_tpot_ms']:7.2f} "
        f"itl p99={d['p99_itl_ms']:7.2f}"
    )
