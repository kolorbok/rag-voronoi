#!/usr/bin/env python3
"""Repeat pipeline runs and write an inspectable CSV; no Python inference runtime.

Examples:
 python3 scripts/benchmark.py ./build/rag_ingest --sizes 100,1000,10000 --threads 1,4,8 --repeat 3
 python3 scripts/benchmark.py ./build-cuda/rag_ingest --backend cuda --sizes 200,500 --threads 4,8 --repeat 2
"""
import argparse
import csv
import json
import pathlib
import statistics
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("executable")
p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
p.add_argument("--sizes", default="100,1000,10000")
p.add_argument("--threads", default="1,4,8")
p.add_argument("--repeat", type=int, default=3)
p.add_argument("--clusters", type=int, default=16)
p.add_argument("--bootstrap", type=int, default=1024)
p.add_argument("--output", default="benchmark.csv")
a = p.parse_args()
exe = str(pathlib.Path(a.executable).resolve())
sizes = [int(x) for x in a.sizes.split(",")]
threads = [int(x) for x in a.threads.split(",")]
if not sizes or any(x <= 0 for x in sizes) or any(x <= 0 for x in threads) or a.repeat < 1:
    p.error("sizes, threads and repeat must be positive")

entries = []
for n in sizes:
    for workers in threads:
        for trial in range(a.repeat):
            with tempfile.TemporaryDirectory(prefix="ragbench_") as d:
                command = [exe, "--mode", "pipeline", "--backend", a.backend,
                           "--total-files", str(n), "--cpu-threads", str(workers),
                           "--router-threads", "2", "--kmeans-threads", "2",
                           "--bootstrap-rows", str(a.bootstrap), "--clusters", str(min(a.clusters, n * 5)),
                           "--store-text", "0", "--output", str(pathlib.Path(d) / "index.bin")]
                result = subprocess.run(command, text=True, capture_output=True, check=True)
                metrics = json.loads(result.stdout.strip())
                metrics.update({"trial": trial, "requested_workers": workers,
                                "requested_documents": n})
                entries.append(metrics)
            print(f"n={n:>7} workers={workers:>3} trial={trial} "
                  f"wall={metrics['wall_seconds']:.3f}s "
                  f"throughput={metrics['chunks_per_sec']:.0f} chunks/s")
keys = list(dict.fromkeys(key for entry in entries for key in entry))
with open(a.output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(entries)
print(f"\nSaved {len(entries)} runs to {a.output}")
for n in sizes:
    for workers in threads:
        times = [x["wall_seconds"] for x in entries
                 if x["requested_documents"] == n and x["requested_workers"] == workers]
        print(f"n={n} workers={workers}: median wall={statistics.median(times):.3f}s")
