# Unified RAG ingestion — deployment, execution and validation

This version **merges the synthetic CPU/CUDA pipeline and document-grounded Ollama RAG** into a single C++17 `--mode pipeline` orchestrator.

## 1. Architecture

```text
          .txt/.md files                         synthetic documents
                |                                     |
       two-pass row manifest                   atomic file counter
                |                                     |
       N CPU native producers                  N CPU native producers
                |                                     |
                +------------------+------------------+
                                   |
                           bounded MPSC queue
                                   |
                        single embedding consumer
                                   |
             +---------------------+---------------------+
             |                     |                     |
        backend=cpu          backend=cuda         backend=ollama
       deterministic         LibTorch mock        real semantic model
       mock vectors         24×matmul GPU        Ollama HTTP /api/embed
                                                        |
                                           microbatches <= 16 by default
             +---------------------+---------------------+
                                   |
                         contiguous FP32 arena
                                   |
                     ready-batch bounded queue
                                   |
                  bootstrap / spherical K-Means++
                                   |
                      freeze Voronoi centers
                                   |
                   multi-threaded cell assignment
                                   |
                      IVF-Flat / optional HNSW
                                   |
                          RAGIDX2 + metadata
                                   |
          Ollama query embedding -> C++ nprobe -> top-k -> chat
```

**Important distinction:** with `--backend cuda`, LibTorch directly executes the **synthetic** Transformer on the GPU. With `--backend ollama`, the C++ consumer makes HTTP embedding requests to a separately running Ollama server; **Ollama** is responsible for GPU inference. CPU parsing, MPSC, arena, K-Means/MapReduce, Voronoi and indexing are shared. There is no Python handoff of passage embeddings, no intermediate 384-float-per-row text file, and no duplicate indexing implementation.

### Why two passes for documents?

A contiguous, fixed-capacity arena and deterministic row IDs require knowing the exact number of chunks. The first pass lists and counts chunks in sorted files, retaining only metadata; the second pass reads/parses concurrently and places results at precomputed row IDs. Files are checked for changes in size, timestamp and chunk count. The cost is an extra read; for very large corpora this should later be replaced with a segmented/mmap arena or an append-only staging phase.

Real documents generate **a variable number of chunks**, unlike the historical benchmark's five chunks per synthetic document. This is intentional and required for realistic source lengths.

## 2. Ubuntu 24.04 dependencies

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build python3 python3-venv \
    pkg-config libcurl4-openssl-dev libjson-c-dev
```

Install and start Ollama following its official Linux instructions, then pull the models:

```bash
ollama pull all-minilm:l6-v2
ollama pull gemma3:1b
ollama list
```

Ollama must be listening on `127.0.0.1:11434`; if installed as a system service check `systemctl status ollama`.

```bash
cmake -S . -B build-ollama -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DRAG_ENABLE_OLLAMA=ON
cmake --build build-ollama -j 4
ctest --test-dir build-ollama --output-on-failure
```

The `ollama_integration` CTest starts its **own deterministic HTTP stub**. It does not require the Ollama server, a model download or an NVIDIA GPU. A real model run must be checked separately.

## 3. Index real documents (single unified C++ pipeline)

```bash
mkdir -p documents
python3 - <<'PYDOC'
from pathlib import Path
Path('documents/example.md').write_text(
    'C++ workers prepare chunks. MapReduce trains centroids. ' * 120, encoding='utf-8'
)
PYDOC

./build-ollama/rag_ingest \
  --mode pipeline --backend ollama --source documents \
  --output rag-real.bin --embedding-model all-minilm:l6-v2 \
  --embedding-dim 384 --chunk-chars 400 --ollama-request-batch 8 \
  --cpu-threads 6 --router-threads 2 --kmeans-threads 2 \
  --queue-capacity 512 --ready-capacity 8 \
  --clusters 8 --bootstrap-rows 512 --store-text 1
```

The `--clusters` parameter **must be <= actual chunk count**. The repeated sample above produces more than eight chunks. For a very short single-line sample use `--clusters 1`. `--bootstrap-rows` is bounded by the actual corpus size and always at least the cluster count.

Alternatively use the Python *control-only* CLI; it invokes the same C++ pipeline:

```bash
python3 scripts/rag_ollama.py --exe ./build-ollama/rag_ingest \
  build documents --index rag-real.bin --clusters 8 \
  --cpu-threads 6 --ollama-request-batch 8
```

For your first test, choose a source with >= 8 chunks or set `--clusters 1`.

Outputs:

- `rag-real.bin`: binary vector index, passage texts, centroids, postings, checksum.
- `rag-real.bin.meta.json`: model, dimension, passage/query prefixes, chunk size and counts.
- Optional `rag-real.bin.hnsw/`: separate HNSW shards when compiled with hnswlib.

Keep the index and its sidecars together. The Python query client checks model compatibility against `.meta.json` rather than silently embedding queries with a different model.

## 4. Query with the real model

```bash
python3 scripts/rag_ollama.py --exe ./build-ollama/rag_ingest \
  ask 'How are centroids computed?' --index rag-real.bin --top-k 5 --nprobe 8

python3 scripts/rag_ollama.py --exe ./build-ollama/rag_ingest \
  ask 'How are centroids computed?' --index rag-real.bin \
  --top-k 5 --chat-model gemma3:1b
```

`nprobe` must be <= the index's number of cells; omitting it probes all cells. For MiniLM, both stored passage and query prefixes default to empty. Models such as E5 that need different instruction/query prefixes can use `--passage-prefix` and `--query-prefix` during build. The query client reads the query prefix from the index's metadata.

Inspect the index directly:

```bash
./build-ollama/rag_ingest --mode inspect --index rag-real.bin
./build-ollama/rag_ingest --mode retrieval-benchmark \
  --index rag-real.bin --queries 50 --threads 4
```

The C++ retrieval benchmark measures ANN consistency with exhaustive search **over the same stored embeddings**. It is not a semantic question-answering evaluation by itself.

## 5. Synthetic benchmarking on RTX 5060 Laptop 8GB

To build **both backends into the same executable**, activate a CUDA-enabled PyTorch/LibTorch installation and point CMake at its package config:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install a supported CUDA-enabled PyTorch build suitable for your driver/toolchain.
cmake -S . -B build-both -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRAG_ENABLE_CUDA=ON -DRAG_ENABLE_OLLAMA=ON \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-both -j 2
ctest --test-dir build-both --output-on-failure
```

```bash
# Synthetic 24-layer LibTorch GPU stress benchmark (NOT semantic RAG):
./build-both/rag_ingest --mode pipeline --backend cuda \
  --total-files 1000 --cpu-threads 6 --clusters 32 \
  --bootstrap-rows 1024 --output gpu-synthetic.bin

# True semantic RAG on Ollama, same orchestration and executable:
./build-both/rag_ingest --mode pipeline --backend ollama \
  --source documents --embedding-model all-minilm:l6-v2 \
  --embedding-dim 384 --ollama-request-batch 8 \
  --clusters 8 --output rag-real.bin
```

**Do not run the two commands concurrently** on the 8GB GPU: the LibTorch process and Ollama server contend for VRAM. Start `--ollama-request-batch 4` or 8 for larger embedding models, raise only after measuring VRAM and inference speed. Logical streaming batches remain 128 rows; the Ollama HTTP payload is split into configurable microbatches of 1–128.

## 6. Optional HNSW

`RAG_ENABLE_HNSW=ON` requires hnswlib headers. The HNSW space is now determined from the index dimension rather than hardcoded to 1024, allowing MiniLM's 384 dimensions. Each Voronoi cell has its own HNSW shard built after routing completes.

```bash
cmake -S . -B build-hnsw -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRAG_ENABLE_OLLAMA=ON -DRAG_ENABLE_HNSW=ON \
  -DRAG_HNSW_INCLUDE_DIR=/path/to/hnswlib
cmake --build build-hnsw -j 4
```

HNSW build/search has **not** been verified against a real hnswlib installation in this environment. Only the IVF-Flat backend is included in the fully tested path.

## 7. Measured verification, limitations

Validation in this workspace:

- CPU-only Release build: passes self-test, persistence and streaming pipeline tests.
- `RAG_ENABLE_OLLAMA=ON`: clean C++ compile + 4/4 CTest passed, including HTTP stub integration.
- Combined `RAG_ENABLE_CUDA=ON, RAG_ENABLE_OLLAMA=ON`: compiles and runs the same tests using CPU PyTorch 2.10 C++ API; no actual CUDA runtime available here.
- Real-document integration stub: >128 document chunks, bounded queues at capacity 1, two GPU-owner batches, Ollama microbatching, MapReduce/Voronoi/IVF-Flat, passage provenance, ANN query, metadata checks, chat stub, dimension error and graceful cancellation all PASS.

Not yet verified: actual MiniLM/Gemma model responses, GPU utilisation/performance on RTX 5060, hnswlib, ThreadSanitizer, real semantic accuracy and large-scale crash recovery. The synthetic and real models must **not** be compared as interchangeable embeddings.

Remaining engineering work for a production deployment: robust model-version pinning, incremental indexing and crash resume, bounded request payloads for arbitrary oversize tokens, index generation/versioning with atomic multi-file publication, proper tokenizer-aware chunk splitting, retry/backoff with idempotent Ollama requests, a persistent query service, and long-duration GPU profiling.
