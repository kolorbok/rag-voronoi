# Validation report — 20 November 2026

## Source / environment

The upgraded C++17 source was built and tested in the available Linux CPU environment, with GCC 14.2, CMake 3.31.6, and CPU-only PyTorch/LibTorch 2.10.0. No NVIDIA GPU, CUDA-enabled Torch distribution, or installed hnswlib headers were available in this environment.

## Verified tests

- Native `g++ -std=c++17 -O2 -pthread` build: successful.
- CMake Release CPU build: successful.
- CPU CTest suite: **3/3 passed** (`self_test`, legacy persistence, streaming/binary pipeline regression).
- `RAG_ENABLE_CUDA=ON` compile and link with the available CPU-only LibTorch C++ API: successful. Runtime correctly reports unavailable CUDA when selected.
- LibTorch-enabled pipeline regression executed separately: passed (9.48 seconds). Additional direct repetitions: passed.
- ASan + UBSan build: self-tests and pipeline regression passed (LSan disabled in this execution environment).
- Checksum corruption, malformed binary, trailing bytes, output overwrite prevention, full-probe IVF-Flat recall, deterministic single-worker mapping, and producer/consumer/router failure injection: passed.
- Real CUDA inference/VRAM and optional HNSW integration **have not been hardware tested**; do not claim them as verified.

## Stress CPU pipeline (one measured run)

- Simulated documents: **10,000**.
- Chunks/embeddings: **50,000**.
- Producers: **8**; router workers: **4**; k-means threads: **4**.
- Centroids: **32**; initial sample: **2,048** rows; batch size: **128**.
- Total wall time, including binary index save: **2.469 s**.
- End-to-end throughput: **20,249 chunks/s**.
- Batch fill: **99.904%**.
- Peak ingest queue: **32/32**; ready queue: **2/2**; observed backpressure.
- Binary index (without passages): **205,331,384 bytes** (~195.8 MiB).

These results measure the **CPU synthetic encoder** in the sandbox, not RTX 5060 performance or pretrained transformer semantics. The small-corpus repetitions in `validated_cpu_benchmark.csv` show that extra CPU producer threads do not consistently accelerate tiny inputs: overhead and scheduling variability dominate.

## To finish external acceptance

1. Compile against **CUDA-enabled LibTorch** on RTX 5060; execute full CUDA pipeline with 128×512×1024, FP16 and BF16; measure VRAM, GPU utilization, kernel time, D2H and end-to-end throughput.
2. Compile against an actual `hnswlib` source checkout; build/query/reload per-cell graph sidecars and compare IVF-Flat vs HNSW Recall@10 and p50/p95/p99 latencies.
3. For real semantic RAG, replace synthetic input and encoder with a production tokenizer + pretrained embedding model, and validate using human-labeled or established retrieval benchmarks.
