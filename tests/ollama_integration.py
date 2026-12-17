"""Deterministic mocked HTTP Ollama integration: real files -> C++ MPSC -> ANN -> query."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading


def vector_for(text, dim=384):
    x = [0.0] * dim
    # Stable token-topic projection. Only a transport mock, not a semantic model.
    text = text.lower()
    x[0] = 8.0 if "alphaword" in text else 0.1
    x[1] = 8.0 if "betaword" in text else 0.1
    x[2] = 8.0 if "гамма" in text else 0.1
    x[3] = 1.0
    return x


class Handler(BaseHTTPRequestHandler):
    requests = []
    fail_dimension = False

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/chat":
            content = json.dumps({"message": {"content": "The answer is in source [1]."}}).encode()
        elif self.path == "/api/embed":
            assert payload["model"] == "all-minilm:l6-v2"
            assert payload["truncate"] is False
            texts = payload["input"]
            assert 1 <= len(texts) <= 16
            Handler.requests.append(len(texts))
            embeddings = [vector_for(text, 383 if Handler.fail_dimension else 384) for text in texts]
            content = json.dumps({"embeddings": embeddings}).encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, fmt, *args):
        pass


def run(exe, *args, success=True):
    result = subprocess.run([str(exe), *map(str, args)], capture_output=True,
                            text=True, timeout=60)
    if success != (result.returncode == 0):
        raise AssertionError(f"{args}\nstdout={result.stdout}\nstderr={result.stderr}")
    return result


def main():
    exe = Path(sys.argv[1])
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "documents"
            source.mkdir()
            (source / "one.md").write_text("# Alpha\n\n" + "alphaword " * 1800 + "конец", encoding="utf-8")
            (source / "two.txt").write_text("betaword " * 200 + " гамма " * 20, encoding="utf-8")
            (source / "ignored.json").write_text("not a supported document", encoding="utf-8")
            output = root / "corpus.bin"
            cmd = ("--mode", "pipeline", "--backend", "ollama", "--source", source,
                   "--output", output, "--cpu-threads", 3, "--router-threads", 2,
                   "--kmeans-threads", 2, "--queue-capacity", 1, "--ready-capacity", 1,
                   "--clusters", 4, "--bootstrap-rows", 129, "--chunk-chars", 100,
                   "--ollama-url", url, "--embedding-model", "all-minilm:l6-v2",
                   "--embedding-dim", 384, "--store-text", 1)
            report = json.loads(run(exe, *cmd).stdout)
            assert report["documents"] == 2, report
            assert report["embedding_dim"] == 384, report
            assert report["vectors"] > 128, report
            assert report["batches"] == (report["vectors"] + 127) // 128, report
            assert sum(Handler.requests) == report["vectors"], Handler.requests
            assert report["ollama_requests"] == len(Handler.requests)
            meta = json.loads(Path(str(output) + ".meta.json").read_text())
            assert meta["embedding_model"] == "all-minilm:l6-v2"
            assert meta["rows"] == report["vectors"]
            query = root / "q.vec"
            query.write_text(" ".join(map(str, vector_for("alphaword"))))
            found = run(exe, "--mode", "query", "--index", output, "--query-file", query,
                        "--nprobe", 4, "--top-k", 5, "--show-text", 1)
            assert "[one.md#" in found.stdout, found.stdout
            inspect = run(exe, "--mode", "inspect", "--index", output)
            assert str(report["vectors"]) in inspect.stdout
            # No partial output, leaked lock, or hanging producers on embedding failure.
            Handler.fail_dimension = True
            corrupt = root / "bad.bin"
            bad_cmd = list(cmd)
            bad_cmd[bad_cmd.index("--output") + 1] = corrupt
            failed = run(exe, *bad_cmd, success=False)
            assert "dimension mismatch" in failed.stderr, failed.stderr
            assert not corrupt.exists()
            assert not Path(str(corrupt) + ".lock").exists()
            Handler.fail_dimension = False
            wrapper = Path(__file__).resolve().parents[1] / "scripts" / "rag_ollama.py"
            indexed = root / "wrapper.bin"
            run(sys.executable, wrapper, "--exe", exe, "--ollama-url", url,
                "build", source, "--index", indexed, "--clusters", 4,
                "--chunk-chars", 100, "--bootstrap-rows", 129,
                "--queue-capacity", 1, "--ready-capacity", 1)
            asked = run(sys.executable, wrapper, "--exe", exe, "--ollama-url", url,
                "ask", "alphaword", "--index", indexed, "--nprobe", 4,
                "--chat-model", "gemma3:1b")
            assert "[one.md#" in asked.stdout and "source [1]" in asked.stdout, asked.stdout
            rejected = run(sys.executable, wrapper, "--exe", exe, "--ollama-url", url,
                "ask", "alphaword", "--index", indexed,
                "--embedding-model", "wrong-model", success=False)
            assert "Model mismatch" in rejected.stderr, rejected.stderr
            print(f"PASS integrated native Ollama path: {report['documents']} docs / {report['vectors']} chunks / "
                  f"{report['batches']} batches, index+metadata+retrieval, cancellation")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


if __name__ == "__main__":
    main()
