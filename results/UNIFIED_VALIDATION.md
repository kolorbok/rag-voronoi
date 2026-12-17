# Unified pipeline verification — executed in the assistant environment

The results below are from *executed tests*, not estimates and not RTX 5060 measurements.

## Build and regression tests

| Configuration | Build | Tests | Result |
| --- | --- | --- | --- |
| C++17 `RAG_ENABLE_OLLAMA=ON`, Release | GCC 14.2 / CMake + Ninja | `self_test`, `persistence_regression`, `pipeline_regression`, `ollama_integration` | **4/4 PASS** (final run ~5.3s) |
| `RAG_ENABLE_OLLAMA=ON`, ASan + UBSan | Debug, `-fsanitize=address,undefined` | Same four tests | **4/4 PASS** (~6.9s) |
| `RAG_ENABLE_CUDA=ON` + `RAG_ENABLE_OLLAMA=ON` | PyTorch 2.10.0+cpu C++ headers and libraries | Each of same four tests run independently | **4/4 PASS** (0.47s + 4.10s + 7.38s + 4.62s) |

## Ollama HTTP integration stub

The included deterministic HTTP stub is **not** a pretrained model. It validates transport and concurrency only.

- Source: a multi-paragraph Markdown file and a TXT file; unsupported JSON ignored.
- Number of real-document chunks: **202**; the real-doc parser is not artificially restricted to 5 chunks/document.
- Logical 128-row batches: **2**; HTTP payloads split into microbatches of at most 16.
- Queue capacities: both 1, exercising backpressure.
- Output embeddings: 384-dimensional FP32, normalized; Voronoi partition and IVF-Flat generated and persisted.
- Metadata: model ID, dimension, prefixes, chunk size and corpus cardinality persist beside binary index.
- Retrieval: query reaches C++ index and returns the original document/chunk provenance.
- Full wrapper: `rag_ollama.py build`, `ask`, and stub `/api/chat` exercised.
- Error path: wrong-dimension Ollama response fails and cancels all threads without leaving an index or lock file.

## Explicitly not verified

- Actual Ollama inference using `all-minilm:l6-v2` / Gemma 3 downloaded models.
- RTX 5060 CUDA kernel execution, GPU memory peaks or performance.
- HNSW against installed hnswlib.
- ThreadSanitizer, large real-world corpora, crash recovery, long-duration load and resilience to flaky network errors.

The presence of the compiled CUDA branch is not evidence that CUDA was executed. No measured model throughput is claimed.
