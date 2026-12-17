# Unified streaming RAG engine (C++17)

**UPDATED:** the real-document Ollama path and the synthetic CPU/CUDA pipeline now use one C++ MPSC → embedding consumer → FP32 arena → bootstrap MapReduce K-Means → Voronoi → IVF/HNSW index orchestrator.

**Start here: [UNIFIED_DEPLOY.md](UNIFIED_DEPLOY.md)** for tested commands, backend differences and limitations.

The historical instructions below are retained for baseline and regression compatibility.

---

# Heterogeneous Streaming MapReduce RAG Ingestion Engine

**C++17 · bounded MPSC · LibTorch/CUDA · spherical k-means++ · Voronoi sharding · IVF-Flat / optional HNSW · binary persistence**

This repository contains a single-file C++17 ingestion engine (`rag_ingest.cpp`), CMake build configuration, CPU regression tests, and a benchmark driver. The code is based on the supplied project checkpoint, rather than a rewrite from scratch.

**Implemented CPU pipeline:** concurrent synthetic-document preparation → one embedding consumer (128-row fixed-size batches) → contiguous FP32 embedding arena → bootstrap spherical K-Means/MapReduce → **freeze** centroids → parallel Voronoi assignment / IVF-Flat postings while ingestion continues → Reduce/merge → checksummed binary index + optional passages → parallel top-k retrieval.

**Critical limitation:** both available embedding backends are *synthetic*. The CPU backend generates reproducible normalized numerical vectors derived from row ID and text hash. The CUDA backend executes a synthetic 24-layer, 1024-dimensional dense matrix workload using LibTorch, **not** pretrained multilingual E5 inference. The CUDA backend cannot be used to evaluate semantic retrieval quality, and an actual document loader/tokenizer/encoder still must be added for real-world RAG.

## Architecture

```mermaid
flowchart TD
  A[Atomic document scheduler] --> P1[CPU producer 0]
  A --> P2[CPU producer ...]
  A --> P3[CPU producer N]
  P1 --> Q[Bounded MPSC queue]
  P2 --> Q
  P3 --> Q
  Q --> G[One embedding consumer: batch 128]
  G --> E[Contiguous FP32 embedding arena]
  G --> R[Bounded queue: published row-ID batches]
  R --> W[Bootstrap: spherical k-means++ / MapReduce]
  W --> F[Freeze Voronoi centroids]
  F --> M[Parallel router workers: MAP]
  R --> M
  E --> M
  M --> D[REDUCE: IVF-Flat posting lists]
  D --> H{Optional: HNSW per cell}
  H --> O[Binary index + passage store + optional HNSW shards]
  O --> S[Query routing: nprobe cells]
  S --> T[Parallel local search + global top-k]
```

Training must finish before rows can be assigned to cells. During bootstrap, the bounded ready queue backpressures the embedding owner if centroid training takes longer than the queue capacity allows. Once centroids are frozen, producer, encoder, and routing stages overlap. Independent HNSW graphs are built in parallel **after** all postings are finalized; online HNSW mutation during GPU inference is not implemented.

### What is actually zero-copy?

A `Chunk` is **moved** through the in-process MPSC queue. After embedding, only row-ID batch descriptors are passed to the router. CPU routing reads the shared arena without making another embedding copy. **GPU D2H is not zero-copy:** LibTorch transfers to a CPU tensor, and rows are then `memcpy`'d into the final arena. No claim of PCIe zero-copy is made.

## Build — CPU, zero external runtime dependencies

```bash
# Direct g++ build
cd rag_project
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -pthread rag_ingest.cpp -o rag_ingest
./rag_ingest --mode self-test

# Recommended CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The CMake tests require Python 3 only to execute external CLI regression scripts. The executable itself does not invoke Python.

## Build — LibTorch/CUDA, NVIDIA RTX 5060

Install a **CUDA-enabled LibTorch distribution** compatible with your C++ compiler, installed CUDA runtime, NVIDIA driver and target GPU architecture. A CPU-only PyTorch/LibTorch package is insufficient to run the CUDA backend.

```bash
# Explicit standalone LibTorch directory:
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DRAG_ENABLE_CUDA=ON -DCMAKE_PREFIX_PATH="$HOME/libtorch"
cmake --build build-cuda -j2
ctest --test-dir build-cuda --output-on-failure

./build-cuda/rag_ingest --mode pipeline \
  --backend cuda --precision fp16 --gpu-input hash \
  --total-files 1000 --cpu-threads 6 --router-threads 2 \
  --kmeans-threads 2 --clusters 32 --bootstrap-rows 1024 \
  --output vectors-cuda.bin
```

For a Torch distribution installed in Python, you may derive the CMake prefix using `python3 -c 'import torch; print(torch.utils.cmake_prefix_path)'`, **provided that installation actually includes CUDA**. With a CPU-only package, the code can compile but `--backend cuda` correctly terminates with `CUDA backend requested, but CUDA is unavailable`.

The synthetic encoder uses `torch::InferenceMode`, a fixed `[128,512]` token tensor, 24 `[1024,1024]` dense projection matrices, FP16/BF16 computation, mean pooling, L2 normalization and synchronous D2H completion before publishing each row batch. The final batch is padded to 128, but only its valid rows are stored. `--gpu-input hash` derives pseudo-token IDs from each chunk's bytes; `--gpu-input random` generates token IDs directly in VRAM with `torch::randint`. Neither constitutes a trained language tokenizer. GPU numbers/VRAM utilization should be measured on target hardware with `nvidia-smi` / Nsight; do not infer hardware throughput from a CPU-only test.

## Optional HNSW

The default IVF-Flat backend is self-contained. To enable sharded HNSW, install the **header-only hnswlib** source separately and pass the directory that contains `hnswlib/hnswlib.h`:

```bash
cmake -S . -B build-hnsw -DCMAKE_BUILD_TYPE=Release \
  -DRAG_ENABLE_HNSW=ON -DRAG_HNSW_INCLUDE_DIR="$HOME/src/hnswlib"
cmake --build build-hnsw -j
./build-hnsw/rag_ingest --mode pipeline --index-backend hnsw \
  --total-files 1000 --clusters 32 --output vectors-hnsw.bin
./build-hnsw/rag_ingest --mode query --index vectors-hnsw.bin \
  --ann hnsw --nprobe 8 --ef-search 64 --top-k 10
```

HNSW stores independent graphs in `vectors-hnsw.bin.hnsw/cell_<id>.bin`. The main `.bin` remains an independent IVF-Flat source of truth; graph shards provide accelerated ANN lookup. Each nonempty cell has one build owner. HNSW dependencies were not available for a runnable build in the CPU verification environment; this adapter must additionally be exercised against a real hnswlib checkout.

## CLI quickstart

```bash
# Streaming pipeline with text persistence and a binary index
./build/rag_ingest --mode pipeline \
  --backend cpu --total-files 1000 --cpu-threads 4 \
  --router-threads 2 --kmeans-threads 2 \
  --queue-capacity 4096 --ready-capacity 16 \
  --clusters 32 --kmeans-iters 10 --kmeans-init kmeans++ \
  --bootstrap-rows 1024 --store-text 1 \
  --seed 42 --output corpus.bin

# Cell balance and query routing
./build/rag_ingest --mode inspect --index corpus.bin
./build/rag_ingest --mode query --index corpus.bin \
  --query-row 0 --nprobe 8 --top-k 10 --show-text 1

# Exact ground-truth comparison, nprobe/recall/latency/QPS CSV
./build/rag_ingest --mode retrieval-benchmark \
  --index corpus.bin --queries 100 --threads 4

# Legacy checkpoint modes still work
./build/rag_ingest --mode cpu-ingest --total-files 25 --output legacy.txt
./build/rag_ingest --mode cpu-streaming --output cpu-stream.txt
./build/rag_ingest --mode gpu-demo --output gpu-demo.txt --total-files 25  # CUDA build only
```

Every document creates exactly five chunks and retains `row_id = document_id * 5 + chunk_id`. Query output is `row_id document_id chunk_id cosine_score [optional passage]`. Input query vectors must be length 1024, finite, and nonzero; `--query-file path` accepts whitespace-delimited FP32 values. A query using a row from the index should retrieve itself at cosine ≈ 1.

The pipeline has `--verbose 1` lifecycle logs to `stderr` for CPU producers, the embedding consumer and router workers. JSON metrics are sent to `stdout`. With zero documents, no index is written.

## Binary index and reliability

The new `RAGIDX2` binary format contains a fixed header, the FP32 arena in row order, frozen centroids, posting lists (uint64 row IDs), optional UTF-8 passage strings, and a 64-bit FNV-1a checksum of the body. It is currently specified for little-endian hosts and embedding width 1024. This checksum detects *accidental* corruption, not malicious tampering. The index is written to `<output>.tmp` and renamed into place; outputs are never knowingly overwritten. `<output>.lock` is a directory lock to prevent concurrent writers. If a process is killed with SIGKILL, an abandoned `.lock` directory may require inspection and manual removal.

Loader checks version, expected minimum size, embedding/centroid norms, unique row coverage, missing data, trailing bytes and checksum. The legacy **text** `RAGFLAT 1` format remains readable; previous modes keep writing their legacy format. HNSW, if enabled, uses sidecar graphs. There is no transactional multi-file commit across the binary index and its HNSW sidecars, although errors attempt to remove the new `.bin` on failed graph saving.

The new binary format retains text, unlike the earlier checkpoint. A passage can therefore be retrieved alongside its document/chunk ID. This is not yet an external production document store, and there are no vector DB API endpoints.

## Throughput and performance methodology

The pipeline prints a JSON line with `documents`, `vectors`, `batches`, `batch_fill`, `embedding_seconds`, `ingestion_seconds`, `kmeans_seconds`, `routing_seconds`, `finalize_seconds`, `hnsw_build_seconds`, `save_seconds`, `wall_seconds`, throughput, total CPU time spent in parsing/queue waits, queue high-water marks, cell sizes and binary index byte count. Stage measurements may overlap and **must not be summed** to reconstruct wall time. CPU parse/queue times are accumulated **across** producer threads.

```bash
python3 scripts/benchmark.py ./build/rag_ingest \
  --backend cpu --sizes 100,1000,10000 --threads 1,4,8 \
  --repeat 3 --output cpu_scaling.csv

python3 scripts/benchmark.py ./build-cuda/rag_ingest \
  --backend cuda --sizes 100,1000 --threads 4,8 \
  --repeat 3 --output gpu_scaling.csv
```

For quantitative claims, compare the same dataset and encoder, repeat runs, separate warm-up from steady-state, and collect actual VRAM occupancy and GPU kernel utilization on the RTX 5060. The bootstrap sample is based on **first completed batches**, so the centroid training sample may differ between runs with multiple CPU producers; use one producer for bit-identical order or implement a deterministic representative sampling barrier. Recall benchmarks on synthetic vectors are algorithmic correctness tests and **not** semantic retrieval evaluations.

## Tests and failure injection

```bash
ctest --test-dir build --output-on-failure
python3 tests/pipeline.py ./build/rag_ingest
python3 tests/persistence.py ./build/rag_ingest

# Explicit fault propagation / cancellation (expects nonzero exit)
./build/rag_ingest --mode pipeline --total-files 100 \
  --clusters 8 --bootstrap-rows 128 --queue-capacity 1 \
  --ready-capacity 1 --inject-error router --output aborted.bin
```

The regression matrix covers empty and partial batches, small/bounded queues, 1/4 CPU producers, MapReduce and partition coverage, top-k full-probe vs brute force, output preservation, checksum corruption, deterministic single-producer builds, persistent passage retrieval and injected producer/consumer/router exceptions. ASan/UBSan CPU checks have passed; neither that nor compiling CUDA APIs with CPU-only LibTorch replaces a real CUDA/VRAM run. ThreadSanitizer and independent hnswlib tests are recommended next.

## Not yet implemented (do not overclaim)

- Actual document corpus loading, tokenization matching E5, checkpoint loading and semantic embeddings. The model is computationally synthetic, not a faithful 24-layer attention Transformer.
- Asynchronous D2H with pinned RAM/CUDA events or double buffering. CUDA transfer is complete before a batch is published.
- Concurrent *incremental HNSW graph insertion* during GPU ingestion (IVF-Flat postings do overlap; HNSW graphs are built afterwards).
- On-disk mmap index / WAL / recovery after hard kill, multi-process query server, semantic RAG generator, online corpus updates.
- Hardware-verified RTX 5060 CUDA and independent optional hnswlib build; these need your machine and toolchain.

For source-level design and acceptance mapping, see [architecture.md](architecture.md) and [CHANGELOG.md](CHANGELOG.md).
