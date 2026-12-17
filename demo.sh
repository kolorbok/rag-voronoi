#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
cpu() {
  if [[ ! -x build/rag_ingest || rag_ingest.cpp -nt build/rag_ingest ]]; then
    g++ -O2 -std=c++17 -pthread rag_ingest.cpp -o build/rag_ingest
  fi
}
case "${1:-offline}" in
 offline) cpu; shift || true; python3 demo/run.py "$@" ;;
 check) cpu; build/rag_ingest --mode self-test; python3 tests/persistence.py build/rag_ingest; python3 tests/pipeline.py build/rag_ingest; python3 demo/run.py ;;
 bench) cpu; temp=$(mktemp -d); trap 'rm -rf "$temp"' EXIT
 build/rag_ingest --mode pipeline --backend cpu --total-files 1000 --clusters 8 --output "$temp/test.bin" --seed 42
 build/rag_ingest --mode query --index "$temp/test.bin" --query-row 0 --nprobe 8 --top-k 3
 build/rag_ingest --mode retrieval-benchmark --index "$temp/test.bin" --queries 50 --threads 4 ;;
 live|chat) mode=$1; shift
 if [[ ! -x build-ollama/rag_ingest || rag_ingest.cpp -nt build-ollama/rag_ingest ]]; then
   cmake -S . -B build-ollama -DCMAKE_BUILD_TYPE=Release -DRAG_ENABLE_OLLAMA=ON
   cmake --build build-ollama -j 4
 fi
 if [[ $mode == chat ]]; then set -- --chat "$@"; fi
 python3 demo/run.py --live "$@" ;;
 *) echo 'Usage: bash demo.sh [offline|check|bench|live|chat]' >&2; exit 2;;
esac
