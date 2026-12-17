"""CLI regression checks. Usage: python3 tests/persistence.py /path/to/rag_ingest"""
import pathlib
import subprocess
import sys
import tempfile

executable = str(pathlib.Path(sys.argv[1]).resolve())

def run(*arguments, success=True):
    result = subprocess.run([executable, *arguments], text=True, capture_output=True, timeout=60)
    assert (result.returncode == 0) == success, (arguments, result.stdout, result.stderr)
    return result.stdout

with tempfile.TemporaryDirectory() as directory:
    root = pathlib.Path(directory)
    index = root / "index.txt"
    run("--mode", "cpu-ingest", "--total-files", "25", "--output", str(index))
    original = index.read_bytes()
    run("--mode", "inspect", "--index", str(index))
    run("--mode", "query", "--index", str(index), "--nprobe", "8")
    run("--mode", "cpu-ingest", "--output", str(index), success=False)
    assert index.read_bytes() == original
    for name, data in {
        "truncated": original[:100],
        "trailing": original + b"garbage",
        "version": original.replace(b"RAGFLAT 1", b"RAGFLAT 9", 1),
        "empty": b"",
    }.items():
        damaged = root / name
        damaged.write_bytes(data)
        run("--mode", "inspect", "--index", str(damaged), success=False)
    run("--mode", "inspect", "--index", str(root / "missing"), success=False)
    run("--mode", "cpu-ingest", "--output", str(root / "missing" / "index"), success=False)
    assert not (root / "missing").exists()
    query = root / "query.txt"
    query.write_text(" ".join(["0"] * 1024))
    run("--mode", "query", "--index", str(index), "--query-file", str(query), success=False)
    query.write_text(" ".join(["1"] * 1024))
    run("--mode", "query", "--index", str(index), "--query-file", str(query))
    query.write_text(" ".join(["1"] * 1025))
    run("--mode", "query", "--index", str(index), "--query-file", str(query), success=False)
print("PASS persistence, corruption rejection, output preservation and query input")
