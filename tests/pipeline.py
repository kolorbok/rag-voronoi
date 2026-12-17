"""End-to-end CPU/streaming/binary/abort tests, independent of CUDA.
Usage: python3 tests/pipeline.py /path/to/rag_ingest
"""
import json
import math
import pathlib
import subprocess
import sys
import tempfile

app = str(pathlib.Path(sys.argv[1]).resolve())

def run(*args, success=True, timeout=45):
    p = subprocess.run([app, *map(str, args)], text=True, capture_output=True, timeout=timeout)
    assert (p.returncode == 0) == success, (args, p.returncode, p.stdout, p.stderr)
    return p

def build(path, docs=25, **kwargs):
    opts = {"--total-files": docs, "--cpu-threads": 4, "--router-threads": 3,
            "--kmeans-threads": 2, "--clusters": min(8, docs * 5) if docs else 8, "--bootstrap-rows": 128,
            "--queue-capacity": 1, "--ready-capacity": 1, "--seed": 17,
            "--store-text": 1, "--output": path}
    opts.update({"--" + k.replace("_", "-"): v for k, v in kwargs.items()})
    flat = [x for pair in opts.items() for x in pair]
    return run("--mode", "pipeline", *flat)

with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    zero = root / "empty.bin"
    metrics = json.loads(build(zero, docs=0).stdout)
    assert metrics["vectors"] == 0 and not zero.exists()

    for docs in (1, 25, 26, 100, 257):
        path = root / f"vectors_{docs}.bin"
        report = json.loads(build(path, docs=docs).stdout)
        rows = docs * 5
        assert report["vectors"] == rows
        assert report["batches"] == math.ceil(rows / 128)
        assert abs(report["batch_fill"] - rows / (128 * math.ceil(rows / 128))) < 1e-6
        assert report["ingest_queue_peak"] <= 1 and report["ready_queue_peak"] <= 1
        assert report["bootstrap_rows"] >= min(128, rows)
        assert path.exists() and path.stat().st_size > rows * 1024 * 4
        query = run("--mode", "query", "--index", path,
                    "--query-row", 0, "--nprobe", min(8, rows),
                    "--top-k", 5, "--show-text", 1)
        hits = [line.split("\t", 1) for line in query.stdout.strip().splitlines()]
        assert hits and hits[0][0].split()[:3] == ["0", "0", "0"], hits[:1]
        assert abs(float(hits[0][0].split()[3]) - 1.0) < 1e-5
        assert hits[0][1].startswith("passage: ")
        assert len(hits) == min(5, rows)
        inspect = run("--mode", "inspect", "--index", path)
        cellrows = [int(line.split(",")[-1]) for line in inspect.stdout.strip().splitlines()[3:]]
        assert sum(cellrows) == rows, (docs, cellrows)

    # A fixed acquisition order yields byte-identical GPU-independent test indices.
    deterministic = []
    for i in range(2):
        path = root / f"repro_{i}.bin"
        build(path, docs=26, cpu_threads=1, router_threads=1, kmeans_threads=1)
        deterministic.append(path.read_bytes())
    assert deterministic[0] == deterministic[1], "deterministic build changed"

    index = root / "vectors_100.bin"
    original = index.read_bytes()
    assert original[:7] == b"RAGIDX2"
    # Corruption and truncation must be rejected; existing output must not change.
    corrupt = bytearray(original)
    corrupt[1000] ^= 0x0F
    for filename, data in {"tampered.bin": corrupt, "truncated.bin": original[:300],
                           "trailing.bin": original + b"junk"}.items():
        bad = root / filename
        bad.write_bytes(data)
        run("--mode", "inspect", "--index", bad, success=False)
    run("--mode", "pipeline", "--output", index, success=False)
    assert index.read_bytes() == original

    csv = run("--mode", "retrieval-benchmark", "--index", index, "--queries", 8,
              "--threads", 2).stdout
    rows = [line.split(",") for line in csv.strip().splitlines()]
    assert rows[0][:3] == ["nprobe", "queries", "recall"]
    assert float(rows[-1][2]) == 1.0, rows[-1]

    for fail in ("producer", "consumer", "router"):
        path = root / f"aborted_{fail}.bin"
        error = run("--mode", "pipeline", "--total-files", 100,
                    "--cpu-threads", 4, "--router-threads", 3,
                    "--kmeans-threads", 2, "--bootstrap-rows", 128,
                    "--queue-capacity", 1, "--ready-capacity", 1,
                    "--clusters", 8, "--inject-error", fail, "--output", path,
                    success=False)
        assert f"injected {fail} failure" in error.stderr, (fail, error.stderr)
        assert not path.exists() and not pathlib.Path(str(path) + ".tmp").exists()

print("PASS streaming pipeline, deterministic mapping, binary CRC, retrieval, fault propagation")

# A full bootstrap must be independent of producer arrival and router order.
# Keep K-Means serial here to isolate scheduling from FP reduction order.
with tempfile.TemporaryDirectory() as tmp:
    indexes = []
    for workers in (1, 4):
        path = pathlib.Path(tmp) / f"full-{workers}.bin"
        build(path, docs=105, cpu_threads=workers, router_threads=workers,
              kmeans_threads=1, bootstrap_rows=525)
        indexes.append(path.read_bytes())
    assert indexes[0] == indexes[1], "schedule-dependent full bootstrap"
print("PASS full bootstrap with 1 and 4 producers/routers")

if sys.platform.startswith("linux"):
    import resource
    import signal

    def restrict_output():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096,4096))

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / 'short.bin'
        proc = subprocess.run([app, '--mode', 'pipeline', '--total-files', '25',
                               '--cpu-threads','2','--output',str(path)],
                              capture_output=True, text=True, timeout=45,
                              preexec_fn=restrict_output)
        assert proc.returncode > 0 and not proc.stdout.strip(), proc
        assert 'iostream' in proc.stderr or 'write' in proc.stderr or 'filebuf' in proc.stderr, proc.stderr
        assert not list(path.parent.iterdir()), list(path.parent.iterdir())
    print('PASS file size limit: failed write leaves no index, temp file or lock')
