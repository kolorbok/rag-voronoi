# Engineering architecture and correctness invariants

## Components

| Component | Role | Threads / ownership |
| --- | --- | --- |
| Atomic scheduler | Pull each simulated document ID exactly once | `P` native producers |
| CPU parser | Format exactly five `passage: ` chunks, stable row IDs | Producer-local strings |
| Bounded MPSC | Transfer ownership of chunk strings | Mutex/CV, producer writes, consumer reads |
| Embedding owner | Aggregate fixed batches 128; CPU synthetic or CUDA dense-workload | One dedicated consumer thread |
| FP32 arena | `N_documents * 5 * 1024` floats; row-ID scatter | One writer per unique row; immutable after ready publication |
| Ready queue | Publish completed row-ID batches | Mutex/CV, bounded, blocks embedding owner on backpressure |
| Bootstrap trainer | Spherical K-Means on first completed rows; optional k-means++ init | Routing coordinator + MapReduce threads |
| Router workers | Map rows to their nearest fixed centroid | Private per-worker/per-cell vectors |
| Posting reducer | Merge private postings into sorted stable IVF-Flat lists | Per-cell parallel build |
| HNSW (optional) | Build one graph per nonempty Voronoi cell | Independent builders, no concurrent mutation of a graph |
| Search | Route `nprobe` closest centroids, local top-k, final Reduce | Parallel search threads |

## Synchronization and failure boundaries

`run()` maintains an atomic next-document counter, active producer count, a cancelable queue, a single shared exception pointer guarded by a mutex, and a verified `seen[row_id]` array held exclusively by the consumer. An error in any worker cancels the queue, wakes blocked producers/consumer, stops acquiring new work and joins all threads before rethrowing. Each producer closes the input queue only after the last active producer exits.

The streaming `pipeline_cli()` starts a router coordinator before ingestion. The embedding consumer copies every row to the final arena, then publishes a **row-ID batch** to the bounded ready queue; mutex unlock/lock creates the happens-before relationship. The router never reads a row before publication. Before freeze, the router collects a warm-up sample and trains global centroids; ready queue backpressure prevents unbounded buffering. After freeze, multiple router workers consume subsequent published batches and accumulate private per-cell postings. The coordinator routes warm-up rows as well, preventing sample loss. On error, cancellation propagates through both queues before joining the routing coordinator and producers.

The selected training sample is based on *arrival order* under concurrency, not deterministic random reservoir sampling. For publication-quality controlled benchmarks, use a fixed sample or snapshot. Once frozen, centers cannot change without reassigning all indexed rows.

## Mathematical definitions

Embedding dimension `d=1024`. All embeddings and centroids are L2 normalized; thus cosine similarity is the dot product and spherical K-Means uses the assignment

\[
  a_i = \operatorname*{argmax}_{k\in[0,K)} x_i^\top c_k.
\]

k-means++ uses the squared Euclidean distance of normalized vectors, `2-2 cos(x,c)`, as the sampling weight, with a deterministic seeded fallback for identical vectors. Map workers accumulate `(sum_{k}, count_{k})` independently; Reduce sums partials and normalizes global centroids. Empty clusters are deterministically reinitialized. Each K-Means iteration forms a barrier: no mapper sees centers being changed during an iteration.

The fixed centers form Voronoi cells `V_k = {x : x·c_k ≥ x·c_j for all j}`; equal-score ties go to the smaller `k`. Local IVF-Flat lists or optional HNSW graphs are independent search shards. Queries probe the `nprobe` best centers, compute local top-k and merge them into a global sorted top-k with score descending and row ID ascending tie-break.

**Full-probe guarantee:** `nprobe=K` with IVF-Flat retrieves exact global top-k (up to numerical precision). HNSW remains approximate even with full coarse probes and does not have this guarantee.

## Source and versioning

Single C++17 implementation file, standard-thread build by g++ or CMake, optional LibTorch CUDA and hnswlib headers. `RAGIDX2` binary persistence includes embedding rows, frozen centroid table, cell lists and optional text per row. Auto-loader preserves compatibility with legacy `RAGFLAT 1` checkpoint. Every row must occur in exactly one posting list; a query returns row IDs from this arena and deduces `document_id=row_id/5`, `chunk_id=row_id%5`.

A pipeline execution is *offline ingest for one corpus*: there is no continuous service/append-only update and no resume after process termination. For comparable CPU/GPU scaling, run the benchmark helper on equal corpora and encoder settings. Report compute vs transfer timings separately, verify NUMA/thermal impacts, and avoid using synthetic recall as evidence of semantic retrieval quality.
