"""Interactive RAG shell using the unified C++ ingestion engine's vector index."""

import argparse
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("rag-minilm.bin"))
    parser.add_argument("--chat-model", default="gemma3:1b")
    parser.add_argument("--exe", type=Path, help="C++ rag_ingest executable")
    parser.add_argument("--ollama-url", help="Ollama server URL")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print("Enter a question. Enter /exit to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.casefold() == "/exit":
            return 0
        if not question:
            continue
        command = [sys.executable, str(SCRIPTS / "rag_ollama.py")]
        if args.exe:
            command += ["--exe", str(args.exe)]
        if args.ollama_url:
            command += ["--ollama-url", args.ollama_url]
        command += ["ask", question, "--index", str(args.index),
                    "--chat-model", args.chat_model, "--top-k", str(args.top_k)]
        result = subprocess.run(command)
        if result.returncode:
            print(f"Request failed: exit code {result.returncode}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
