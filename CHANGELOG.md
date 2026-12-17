# Checkpoint changes

## Updated version (C++17 streaming + persistence)

- Preserved original modes `self-test`, `cpu-ingest`, `cpu-streaming`, `cpu-demo`, `gpu-demo`, `inspect`, `query`, `retrieval-benchmark`.
- Added configurable `--mode pipeline` with explicit CPU/CUDA synthetic embedding backends.
- Fixed CPU producer cancellation: failed queue push now ends the entire producer instead of just the inner chunk loop.
- Added per-worker lifecycle logs (`--verbose 1`), stage throughput/timings, queue high-water marks.
- Added fixed-size GPU pseudo-token inputs, FP16/BF16 choice, hash/random input options; one consumer thread owns CUDA tensors.
- Added bounded GPU→router row-descriptor queue, bootstrap/freeze, parallel MapReduce Voronoi routing and posting-list Reduce; overlap occurs after freeze.
- Added k-means++ seeding in spherical K-Means, seeded random init alternative, faster argmax dot product, partial-sort top-k, single-thread parallel shortcut.
- Added optional independent per-cell hnswlib HNSW graphs, parallel build and disk sidecars; **not hardware-verified here**.
- Added versioned binary `RAGIDX2` persistence, FP32 vectors, centroids, posting lists, optional full passage strings, payload FNV64 checksum, bounds checks and atomic rename.
- Added output-directory locking for a single persistent index path, preserve-if-exists and verified corruption rejection.
- Added `--show-text` query output, optional `--ann hnsw` query backend.
- Added CMake tests, new end-to-end pipeline CLI tests, benchmark runner and technical documentation.

## Tested in the provided CPU execution environment

- `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -pthread` builds.
- CMake CPU Release builds; all three CTest groups pass.
- AddressSanitizer/UndefinedBehaviorSanitizer CPU self-tests and pipeline tests pass (`detect_leaks=0` due to container constraints).
- CMake `RAG_ENABLE_CUDA=ON` builds against the installed **CPU-only** LibTorch 2.10 C++ headers; all CTest groups pass, and CUDA inference is correctly rejected at runtime because CUDA hardware/runtime is unavailable.

## Remaining external verification

- Run CUDA-enabled LibTorch and real batch inference on the target RTX 5060, validate VRAM/throughput and half precision stability.
- Build against a real hnswlib checkout and benchmark HNSW recall, graph persistence and performance.
- Add genuine transformer tokenization/pretrained E5 checkpoint for real semantic indexing, if required by downstream RAG.
