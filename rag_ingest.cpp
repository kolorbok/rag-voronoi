/*
 * Heterogeneous Streaming MapReduce RAG Ingestion Engine (C++17)
 *
 * CPU build:
 *   g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -pthread \
 *       rag_ingest.cpp -o rag_ingest
 *   ./rag_ingest --mode self-test
 *
 * CMake CPU build:
 *   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build -j
 *   ctest --test-dir build --output-on-failure
 *
 * CUDA LibTorch build (LibTorch CUDA and compatible driver are required):
 *   cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
 *       -DRAG_ENABLE_CUDA=ON -DCMAKE_PREFIX_PATH=/path/to/libtorch
 *   cmake --build build-cuda -j2
 *
 * CMakeLists.txt needs find_package(Threads REQUIRED); find_package(Torch
 * REQUIRED) only when RAG_ENABLE_CUDA=ON; link Threads::Threads and
 * ${TORCH_LIBRARIES}; pass ${TORCH_CXX_FLAGS} to compiler; RAG_CUDA define.
 * Optional local HNSW needs hnswlib headers via RAG_ENABLE_HNSW.
 * The CPU executable has no dependencies beyond the C++17 standard library.
 *
 * IMPORTANT: GPU backend is a SYNTHETIC 24-layer matrix workload, NOT a
 * pretrained intfloat/multilingual-e5-large-instruct semantic encoder.
 */
#include <cstring>
#include <cctype>
#ifdef RAG_OLLAMA
#include <curl/curl.h>
#include <json-c/json.h>
#endif
#include <cstdint>
#include <limits>
#include <array>
#include <utility>
#include <cstdlib>
#include <memory>
#ifdef RAG_CUDA
#include <torch/torch.h>
#include <c10/core/InferenceMode.h>
#endif
#ifdef RAG_HNSW
#include <hnswlib/hnswlib.h>
#endif
#include <chrono>
#include <map>
#include <functional>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

struct Chunk {
    size_t document_id, chunk_id, row_id;
    std::string text;
    std::string source; // optional stable document/chunk provenance
};

template<class T> class ThreadSafeQueue {
    std::mutex mutex;
    std::condition_variable readable, writable;
    std::deque<T> items;
    size_t capacity;
    size_t high_water = 0;
    bool closed = false, cancelled = false;
public:
    explicit ThreadSafeQueue(size_t limit) : capacity(limit) {
        if (!limit) throw std::invalid_argument("queue capacity must be positive");
    }
    bool push(T&& item) {
        std::unique_lock<std::mutex> lock(mutex);
        writable.wait(lock, [&] { return cancelled || closed || items.size() < capacity; });
        if (cancelled || closed) return false;
        items.push_back(std::move(item));
        high_water = std::max(high_water, items.size());
        readable.notify_one();
        return true;
    }
    std::vector<T> pop_batch(size_t limit) {
        if (!limit) throw std::invalid_argument("batch size must be positive");
        std::unique_lock<std::mutex> lock(mutex);
        readable.wait(lock, [&] { return cancelled || closed || !items.empty(); });
        std::vector<T> result;
        if (cancelled) return result;
        while (!items.empty() && result.size() < limit) {
            result.push_back(std::move(items.front()));
            items.pop_front();
        }
        writable.notify_all();
        return result;
    }
    size_t peak_size() {
        std::lock_guard<std::mutex> lock(mutex);
        return high_water;
    }
    void close() {
        std::lock_guard<std::mutex> lock(mutex);
        closed = true;
        readable.notify_all();
        writable.notify_all();
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex);
        cancelled = true;
        readable.notify_all();
        writable.notify_all();
    }
};

struct IngestTelemetry {
    std::atomic<uint64_t> parse_ns{0}, enqueue_wait_ns{0};
    size_t peak_queue = 0;
};
void run(size_t documents, size_t producers, size_t capacity, int failure = 0,
         std::function<void(Chunk&&)> consume = {},
         std::function<void()> finish = {}, IngestTelemetry* telemetry = nullptr,
         bool verbose = false) {
    if (!producers || documents > SIZE_MAX / 5)
        throw std::invalid_argument("invalid dimensions");
    ThreadSafeQueue<Chunk> queue(capacity);
    std::atomic<size_t> next{0}, active{producers};
    std::mutex error_mutex;
    std::exception_ptr error;
    auto fail = [&] {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
        }
        queue.cancel();
    };
    std::vector<unsigned char> seen(documents * 5, 0);
    std::vector<std::thread> workers;
    std::thread consumer;
    std::mutex log_mutex;
    auto log = [&](const std::string& message) {
        if (!verbose) return;
        std::lock_guard<std::mutex> lock(log_mutex);
        std::cerr << message << '\n';
    };
    try {
        consumer = std::thread([&] {
            log("[EMBEDDING-CONSUMER] start");
            try {
                for (;;) {
                    auto batch = queue.pop_batch(128);
                    if (batch.empty()) break;
                    if (failure == 2) throw std::runtime_error("injected consumer failure");
                    for (auto& chunk : batch) {
                        if (chunk.row_id >= seen.size() || chunk.chunk_id >= 5 ||
                            chunk.row_id != chunk.document_id * 5 + chunk.chunk_id ||
                            chunk.text.compare(0, 9, "passage: ") != 0 ||
                            seen[chunk.row_id]++)
                            throw std::runtime_error("invalid chunk mapping");
                        if (consume) consume(std::move(chunk));
                    }
                }
                if (finish) finish();
            } catch (...) { fail(); }
            log("[EMBEDDING-CONSUMER] finished");
        });
        for (size_t p = 0; p < producers; ++p) {
            workers.emplace_back([&, p] {
                log("[CPU-PRODUCER " + std::to_string(p) + "] start");
                try {
                    for (;;) {
                        const size_t id = next.fetch_add(1);
                        if (id >= documents) break;
                        if (failure == 1 && id == 0)
                            throw std::runtime_error("injected producer failure");
                        const auto parse_start = std::chrono::steady_clock::now();
                        std::string document;
                        document.reserve(1400);
                        for (size_t word = 0; word < 50 + id % 100; ++word) {
                            document.append("word");
                            document.append(std::to_string((id + word) % 101));
                            document.push_back(' ');
                        }
                        // Zero-allocation per-token split: views are valid while
                        // this document is alive and chunks copy the relevant bytes.
                        std::vector<std::string_view> words;
                        words.reserve(150);
                        size_t offset = 0;
                        while (offset < document.size()) {
                            while (offset < document.size() && document[offset] == ' ') ++offset;
                            const size_t first = offset;
                            while (offset < document.size() && document[offset] != ' ') ++offset;
                            if (first < offset) words.emplace_back(document.data() + first, offset - first);
                        }
                        if (telemetry) telemetry->parse_ns.fetch_add(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - parse_start).count(),
                            std::memory_order_relaxed);
                        bool cancelled = false;
                        for (size_t c = 0; c < 5; ++c) {
                            std::string text = "passage: ";
                            text.reserve(document.size() / 5 + 32);
                            for (size_t w = c * words.size() / 5; w < (c + 1) * words.size() / 5; ++w) {
                                text.append(words[w].data(), words[w].size());
                                text.push_back(' ');
                            }
                            const auto enqueue_start = std::chrono::steady_clock::now();
                            bool pushed = queue.push(Chunk{id, c, id * 5 + c, std::move(text), {}});
                            if (telemetry) telemetry->enqueue_wait_ns.fetch_add(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - enqueue_start).count(),
                                std::memory_order_relaxed);
                            if (!pushed) { cancelled = true; break; }
                        }
                        if (cancelled) break;
                    }
                } catch (...) { fail(); }
                if (active.fetch_sub(1) == 1) queue.close();
                log("[CPU-PRODUCER " + std::to_string(p) + "] finished");
            });
        }
    } catch (...) { fail(); }
    for (auto& worker : workers) worker.join();
    if (consumer.joinable()) consumer.join();
    if (telemetry) telemetry->peak_queue = queue.peak_size();
    if (error) std::rethrow_exception(error);
    for (auto count : seen)
        if (count != 1) throw std::runtime_error("missing chunk");
}


// Unit-normalized vectors and coarse IVF-Flat index.
using Vector = std::vector<float>;
constexpr size_t minilm_dimensions = 384;
template<class A, class B>
double dot(const A& a, const B& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}
void normalize(Vector& vector) {
    double norm = std::sqrt(dot(vector, vector));
    if (!std::isfinite(norm) || norm == 0)
        throw std::invalid_argument("non-finite or zero vector");
    for (float& value : vector) value = static_cast<float>(value / norm);
}

template<class Function>
void parallel_blocks(size_t count, size_t threads, Function function) {
    if (!threads) throw std::invalid_argument("zero workers");
    threads = std::min(threads, std::max<size_t>(1, count));
    if (threads == 1) { function(0, 0, count); return; }
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::exception_ptr error;
    try {
        for (size_t t = 0; t < threads; ++t)
            workers.emplace_back([&, t] {
                try { function(t, count * t / threads, count * (t + 1) / threads); }
                catch (...) {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!error) error = std::current_exception();
                }
            });
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error) error = std::current_exception();
    }
    for (auto& worker : workers) worker.join();
    if (error) std::rethrow_exception(error);
}


class EmbeddingArena {
    Vector storage;
    size_t dimension = 1024;
public:
    struct Row {
        float* values;
        size_t width;
        float* begin() const { return values; }
        float* end() const { return values + width; }
        float& operator[](size_t i) const { return values[i]; }
        size_t size() const { return width; }
        operator Vector() const { return Vector(begin(), end()); }
    };
    EmbeddingArena() = default;
    static EmbeddingArena take(Vector values, size_t width) {
        if (!width || values.size() % width) throw std::invalid_argument("invalid arena shape");
        EmbeddingArena result;
        result.dimension = width;
        result.storage = std::move(values);
        return result;
    }
    EmbeddingArena(size_t rows, const Vector& prototype) { assign(rows, prototype); }
    EmbeddingArena(std::vector<Vector> input) {
        if (input.empty()) return;
        assign(input.size(), Vector(input.front().size()));
        for (size_t row = 0; row < input.size(); ++row) {
            if (input[row].size() != dimension) throw std::invalid_argument("dimension mismatch");
            std::copy(input[row].begin(), input[row].end(), (*this)[row].begin());
        }
    }
    void assign(size_t rows, const Vector& prototype) {
        if (prototype.empty() || rows > SIZE_MAX / sizeof(float) / prototype.size())
            throw std::invalid_argument("arena allocation overflow");
        dimension = prototype.size();
        storage.resize(rows * dimension);
        for (size_t row = 0; row < rows; ++row)
            std::copy(prototype.begin(), prototype.end(), storage.begin() + row * dimension);
    }
    size_t size() const { return storage.size() / dimension; }
    bool empty() const { return storage.empty(); }
    Row operator[](size_t row) { return {storage.data() + row * dimension, dimension}; }
    struct ConstRow {
        const float* values;
        size_t width;
        const float* begin() const { return values; }
        const float* end() const { return values + width; }
        const float& operator[](size_t i) const { return values[i]; }
        size_t size() const { return width; }
        operator Vector() const { return Vector(begin(), end()); }
    };
    ConstRow operator[](size_t row) const { return {storage.data() + row * dimension, dimension}; }
    Row front() { return (*this)[0]; }
    Vector front() const { return (*this)[0]; }
    bool operator!=(const EmbeddingArena& other) const {
        return dimension != other.dimension || storage != other.storage;
    }
};
struct FlatIndex {
    EmbeddingArena vectors;
    std::vector<Vector> centers;
    std::vector<std::vector<size_t>> cells;
    std::vector<std::string> texts; // optional row_id -> original passage
    template<class RowType>
    size_t nearest(const RowType& vector) const {
        size_t best = 0;
        double score = dot(vector, centers[0]);
        for (size_t k = 1; k < centers.size(); ++k) {
            const double current = dot(vector, centers[k]);
            if (current > score) { score = current; best = k; }
        }
        return best;
    }
    void build(EmbeddingArena input, size_t clusters, size_t threads,
               size_t iterations = 10, uint32_t seed = 42, bool kmeans_plus = true) {
        if (input.empty() || !clusters || clusters > input.size() || !threads || !iterations)
            throw std::invalid_argument("invalid training configuration");
        const size_t dim = input.front().size();
        if (!dim) throw std::invalid_argument("zero dimension");
        for (size_t row = 0; row < input.size(); ++row) {
            Vector vector = input[row];
            if (vector.size() != dim) throw std::invalid_argument("dimension mismatch");
            normalize(vector);
            std::copy(vector.begin(), vector.end(), input[row].begin());
        }
        vectors = std::move(input);
        std::vector<size_t> order(vectors.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);
        centers.clear();
        centers.reserve(clusters);
        if (!kmeans_plus) {
            for (size_t k = 0; k < clusters; ++k) centers.push_back(vectors[order[k]]);
        } else {
            // Spherical k-means++ seeding: squared Euclidean distance between
            // unit vectors is 2 - 2*cosine. Sampling is seeded/reproducible.
            std::vector<double> nearest_cost(vectors.size(), 4.0);
            std::vector<unsigned char> selected(vectors.size(), 0);
            centers.push_back(vectors[order[0]]);
            selected[order[0]] = 1;
            for (size_t k = 1; k < clusters; ++k) {
                double total = 0;
                for (size_t row = 0; row < vectors.size(); ++row) {
                    if (selected[row]) continue;
                    const double cost = std::max(0.0, 2.0 - 2.0 * dot(vectors[row], centers.back()));
                    nearest_cost[row] = std::min(nearest_cost[row], cost);
                    total += nearest_cost[row];
                }
                size_t pick = vectors.size();
                if (total > 1e-15) {
                    std::uniform_real_distribution<double> choose(0.0, total);
                    const double target = choose(rng);
                    double prefix = 0;
                    for (size_t row = 0; row < vectors.size(); ++row) {
                        if (selected[row]) continue;
                        prefix += nearest_cost[row];
                        if (prefix >= target) { pick = row; break; }
                    }
                }
                if (pick == vectors.size())
                    for (size_t row : order)
                        if (!selected[row]) { pick = row; break; }
                if (pick == vectors.size()) throw std::runtime_error("k-means++ seed exhausted");
                selected[pick] = 1;
                centers.push_back(vectors[pick]);
            }
        }
        for (size_t iteration = 0; iteration < iterations; ++iteration) {
            std::vector<std::vector<double>> sums(threads, std::vector<double>(clusters * dim));
            std::vector<std::vector<size_t>> counts(threads, std::vector<size_t>(clusters));
            parallel_blocks(vectors.size(), threads, [&](size_t t, size_t begin, size_t end) {
                for (size_t row = begin; row < end; ++row) {
                    size_t k = nearest(vectors[row]);
                    ++counts[t][k];
                    for (size_t d = 0; d < dim; ++d) sums[t][k * dim + d] += vectors[row][d];
                }
            });
            for (size_t k = 0; k < clusters; ++k) {
                size_t count = 0;
                Vector next(dim);
                for (size_t t = 0; t < threads; ++t) count += counts[t][k];
                for (size_t d = 0; d < dim; ++d) {
                    double sum = 0;
                    for (size_t t = 0; t < threads; ++t) sum += sums[t][k * dim + d];
                    next[d] = static_cast<float>(sum);
                }
                if (!count || dot(next, next) == 0) next = vectors[order[(k + iteration) % order.size()]];
                normalize(next);
                centers[k] = std::move(next);
            }
        }
        std::vector<size_t> assignments(vectors.size());
        parallel_blocks(vectors.size(), threads, [&](size_t, size_t begin, size_t end) {
            for (size_t row = begin; row < end; ++row) assignments[row] = nearest(vectors[row]);
        });
        std::vector<std::vector<std::vector<size_t>>> shards(
            threads, std::vector<std::vector<size_t>>(clusters));
        parallel_blocks(vectors.size(), threads, [&](size_t t, size_t begin, size_t end) {
            for (size_t row = begin; row < end; ++row) shards[t][assignments[row]].push_back(row);
        });
        std::vector<size_t> sizes(clusters), tasks(clusters);
        std::iota(tasks.begin(), tasks.end(), 0);
        for (size_t k = 0; k < clusters; ++k)
            for (size_t t = 0; t < threads; ++t) sizes[k] += shards[t][k].size();
        std::stable_sort(tasks.begin(), tasks.end(), [&](size_t a, size_t b) { return sizes[a] > sizes[b]; });
        cells.assign(clusters, {});
        std::atomic<size_t> next_cell{0};
        parallel_blocks(threads, threads, [&](size_t, size_t, size_t) {
            for (;;) {
                size_t task = next_cell.fetch_add(1);
                if (task >= tasks.size()) break;
                size_t k = tasks[task];
                cells[k].reserve(sizes[k]);
                for (size_t t = 0; t < threads; ++t)
                    cells[k].insert(cells[k].end(), shards[t][k].begin(), shards[t][k].end());
            }
        });
    }
    using Hit = std::pair<double, size_t>;
    static bool better(const Hit& a, const Hit& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }
    std::vector<Hit> search(Vector query, size_t top_k, size_t probes, size_t threads) const {
        if (centers.empty() || query.size() != centers.front().size() ||
            !probes || probes > centers.size() || !top_k)
            throw std::invalid_argument("invalid query");
        normalize(query);
        std::vector<Hit> routing;
        for (size_t k = 0; k < centers.size(); ++k) routing.emplace_back(dot(query, centers[k]), k);
        if (routing.size() > probes) {
            std::partial_sort(routing.begin(), routing.begin() + probes, routing.end(), better);
            routing.resize(probes);
        } else std::sort(routing.begin(), routing.end(), better);
        std::vector<std::vector<Hit>> partial(probes);
        parallel_blocks(probes, std::min(threads, probes), [&](size_t, size_t begin, size_t end) {
            for (size_t p = begin; p < end; ++p) {
                auto& hits = partial[p];
                for (size_t row : cells[routing[p].second]) hits.emplace_back(dot(query, vectors[row]), row);
                if (hits.size() > top_k) {
                    std::partial_sort(hits.begin(), hits.begin() + top_k, hits.end(), better);
                    hits.resize(top_k);
                } else std::sort(hits.begin(), hits.end(), better);
            }
        });
        std::vector<Hit> result;
        for (const auto& hits : partial) result.insert(result.end(), hits.begin(), hits.end());
        std::sort(result.begin(), result.end(), better);
        if (result.size() > top_k) result.resize(top_k);
        return result;
    }
};

void test_index() {
    std::mt19937 random(42);
    std::uniform_real_distribution<float> distribution(-1, 1);
    std::vector<Vector> corpus(125, Vector(1024));
    for (auto& vector : corpus)
        for (float& value : vector) value = distribution(random);
    FlatIndex index;
    index.build(corpus, 8, 4);
    size_t coverage = 0;
    for (const auto& cell : index.cells) coverage += cell.size();
    if (coverage != corpus.size()) throw std::runtime_error("coverage mismatch");
    for (size_t q = 0; q < 10; ++q) {
        Vector query = corpus[q];
        normalize(query);
        std::vector<FlatIndex::Hit> exact;
        for (size_t row = 0; row < index.vectors.size(); ++row)
            exact.emplace_back(dot(query, index.vectors[row]), row);
        std::sort(exact.begin(), exact.end(), FlatIndex::better);
        exact.resize(10);
        if (index.search(corpus[q], 10, 8, 4) != exact)
            throw std::runtime_error("IVF full-probe differs from exhaustive search");
    }
    index.build(std::vector<Vector>(20, Vector(1024, 1)), 8, 4);
    if (index.search(Vector(1024, 1), 10, 8, 4).front().second != 0)
        throw std::runtime_error("tie handling failed");
}

void save_index(const FlatIndex& index, const std::string& path) {
    const std::string temporary = path + ".tmp";
    if (std::filesystem::exists(path) || std::filesystem::exists(temporary))
        throw std::runtime_error("output or temporary file already exists");
    try {
        std::ofstream out(temporary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "RAGFLAT 1 " << index.vectors.size() << " "
            << index.centers.size() << " " << index.vectors.front().size() << "\n";
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (size_t row = 0; row < index.vectors.size(); ++row) {
            auto vector = index.vectors[row];
            for (float value : vector) out << value << " ";
            out << "\n";
        }
        for (const auto& center : index.centers) {
            for (float value : center) out << value << " ";
            out << "\n";
        }
        for (const auto& cell : index.cells) {
            out << cell.size();
            for (size_t row : cell) out << " " << row;
            out << "\n";
        }
        out.close();
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

// Compact binary persistence. Single self-contained file, deterministic row mapping,
// checksummed payload, write-to-temp + atomic rename within the same directory.
// The checksum detects accidental corruption (FNV-1a, NOT authentication).
namespace binary {
constexpr uint64_t fnv_basis = 14695981039346656037ULL;
constexpr uint64_t fnv_prime = 1099511628211ULL;
constexpr char magic[8] = {'R', 'A', 'G', 'I', 'D', 'X', '2', '\0'};
static_assert(sizeof(float) == 4 && sizeof(uint64_t) == 8, "unsupported type layout");

void require_little_endian() {
    const uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("binary index requires little-endian platform");
}
uint64_t checked_add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::runtime_error("index size overflow");
    return a + b;
}
uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::runtime_error("index size overflow");
    return a * b;
}
class Writer {
    std::ofstream& out;
    uint64_t checksum_ = fnv_basis;
public:
    explicit Writer(std::ofstream& o) : out(o) {}
    void payload(const void* ptr, size_t n) {
        const auto* data = static_cast<const unsigned char*>(ptr);
        for (size_t i = 0; i < n; ++i) checksum_ = (checksum_ ^ data[i]) * fnv_prime;
        out.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
    }
    void number(uint64_t n) { payload(&n, sizeof(n)); }
    uint64_t checksum() const { return checksum_; }
};
class Reader {
    std::ifstream& in;
    uint64_t checksum_ = fnv_basis;
public:
    explicit Reader(std::ifstream& i) : in(i) {}
    void payload(void* ptr, size_t n) {
        in.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(n));
        const auto* data = static_cast<const unsigned char*>(ptr);
        for (size_t i = 0; i < n; ++i) checksum_ = (checksum_ ^ data[i]) * fnv_prime;
    }
    uint64_t number() { uint64_t value; payload(&value, sizeof(value)); return value; }
    uint64_t checksum() const { return checksum_; }
};
}
void save_binary_index(const FlatIndex& index, const std::string& path) {
    using namespace binary;
    require_little_endian();
    const size_t rows = index.vectors.size();
    if (!rows || index.centers.empty() || index.cells.size() != index.centers.size() ||
        (!index.texts.empty() && index.texts.size() != rows))
        throw std::invalid_argument("invalid binary index shape");
    const size_t dim = index.vectors.front().size();
    if (dim != 1024 && dim != minilm_dimensions)
        throw std::invalid_argument("binary index requires dimension 1024 or 384");
    const std::string temporary = path + ".tmp";
    if (std::filesystem::exists(path) || std::filesystem::exists(temporary))
        throw std::runtime_error("output or temporary file already exists");
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(magic, sizeof(magic));
        const uint64_t header[] = {2, rows, index.centers.size(), dim, index.texts.size()};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        Writer writer(out);
        for (size_t row = 0; row < rows; ++row)
            writer.payload(index.vectors[row].begin(), dim * sizeof(float));
        for (const auto& center : index.centers) {
            if (center.size() != dim) throw std::runtime_error("bad centroid dimension");
            writer.payload(center.data(), dim * sizeof(float));
        }
        for (const auto& cell : index.cells) {
            writer.number(cell.size());
            for (size_t row : cell) {
                if (row >= rows) throw std::runtime_error("out-of-range cell row");
                writer.number(row);
            }
        }
        for (const auto& text : index.texts) {
            writer.number(text.size());
            if (!text.empty()) writer.payload(text.data(), text.size());
        }
        const uint64_t checksum = writer.checksum();
        out.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
        out.close();
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}
FlatIndex load_binary_index(const std::string& path) {
    using namespace binary;
    require_little_endian();
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open binary index: " + path);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    char identifier[8];
    in.read(identifier, sizeof(identifier));
    if (std::memcmp(identifier, magic, sizeof(magic)))
        throw std::runtime_error("incorrect binary index magic");
    uint64_t header[5];
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    const uint64_t version = header[0], rows = header[1], clusters = header[2];
    const uint64_t dim = header[3], text_count = header[4];
    if (version != 2 || !rows || !clusters || clusters > rows ||
        (dim != 1024 && dim != minilm_dimensions) ||
        (text_count && text_count != rows) || rows > SIZE_MAX / dim)
        throw std::runtime_error("invalid binary index header");
    const uint64_t file_size = std::filesystem::file_size(path);
    uint64_t minimum = checked_add(8 + sizeof(header) + 8, // magic, header, checksum
        checked_add(checked_mul(checked_add(rows, clusters), checked_mul(dim, sizeof(float))),
        checked_add(checked_mul(checked_add(clusters, rows), 8), checked_mul(text_count, 8))));
    if (file_size < minimum) throw std::runtime_error("truncated binary index body");
    FlatIndex index;
    index.vectors.assign(static_cast<size_t>(rows), Vector(static_cast<size_t>(dim)));
    index.centers.resize(static_cast<size_t>(clusters), Vector(static_cast<size_t>(dim)));
    Reader reader(in);
    for (size_t row = 0; row < rows; ++row) {
        reader.payload(index.vectors[row].begin(), dim * sizeof(float));
        double squared = dot(index.vectors[row], index.vectors[row]);
        if (!std::isfinite(squared) || std::abs(squared - 1) > .01)
            throw std::runtime_error("invalid binary embedding norm");
    }
    for (auto& center : index.centers) {
        reader.payload(center.data(), dim * sizeof(float));
        double squared = dot(center, center);
        if (!std::isfinite(squared) || std::abs(squared - 1) > .01)
            throw std::runtime_error("invalid binary centroid norm");
    }
    index.cells.resize(static_cast<size_t>(clusters));
    std::vector<unsigned char> seen(static_cast<size_t>(rows), 0);
    uint64_t total = 0;
    for (size_t k = 0; k < clusters; ++k) {
        uint64_t n = reader.number();
        if (n > rows - total) throw std::runtime_error("invalid binary cell size");
        total += n;
        index.cells[k].reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            uint64_t r = reader.number();
            if (r >= rows || seen[static_cast<size_t>(r)]++)
                throw std::runtime_error("duplicate/out-of-range binary row");
            index.cells[k].push_back(static_cast<size_t>(r));
        }
    }
    if (total != rows) throw std::runtime_error("incomplete binary index coverage");
    index.texts.resize(static_cast<size_t>(text_count));
    for (auto& text : index.texts) {
        uint64_t length = reader.number();
        const uint64_t position = static_cast<uint64_t>(in.tellg());
        if (length > 16 * 1024 * 1024 ||
            position > file_size || length > file_size - position - std::min<uint64_t>(8, file_size - position))
            throw std::runtime_error("invalid binary passage length");
        text.resize(static_cast<size_t>(length));
        if (length) reader.payload(&text[0], static_cast<size_t>(length));
    }
    uint64_t expected;
    in.read(reinterpret_cast<char*>(&expected), sizeof(expected));
    if (reader.checksum() != expected) throw std::runtime_error("binary index checksum mismatch");
    in.exceptions(std::ios::badbit);
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing binary index data");
    return index;
}

FlatIndex load_index(const std::string& path) {
    {
        std::ifstream header(path, std::ios::binary);
        if (!header) throw std::runtime_error("cannot open index: " + path);
        char identifier[8] = {};
        header.read(identifier, sizeof(identifier));
        if (header.gcount() == 8 &&
            std::memcmp(identifier, binary::magic, sizeof(identifier)) == 0)
            return load_binary_index(path);
    }

    std::ifstream in(path);
    if (!in.is_open()) throw std::runtime_error("cannot open index: " + path);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::string magic;
    size_t version, rows, clusters, dimension;
    in >> magic >> version >> rows >> clusters >> dimension;
    if (magic != "RAGFLAT" || version != 1 || !rows || !clusters ||
        clusters > rows || dimension != 1024 ||
        rows > std::filesystem::file_size(path) / dimension)
        throw std::runtime_error("invalid index header");
    FlatIndex index;
    index.vectors.assign(rows, Vector(dimension));
    index.centers.assign(clusters, Vector(dimension));
    auto read_vector = [&](auto vector) {
        for (float& value : vector) in >> value;
        Vector copy = vector;
        const double norm = dot(copy, copy);
        if (!std::isfinite(norm) || std::abs(norm - 1) > 0.001)
            throw std::runtime_error("invalid normalized vector");
    };
    for (size_t row = 0; row < rows; ++row) read_vector(index.vectors[row]);
    for (auto& center : index.centers) {
        for (float& value : center) in >> value;
        double norm = dot(center, center);
        if (!std::isfinite(norm) || std::abs(norm - 1) > 0.001)
            throw std::runtime_error("invalid center");
    }
    index.cells.resize(clusters);
    std::vector<bool> seen(rows);
    size_t total = 0;
    for (size_t k = 0; k < clusters; ++k) {
        size_t count;
        in >> count;
        if (count > rows - total) throw std::runtime_error("invalid cell size");
        total += count;
        for (size_t j = 0; j < count; ++j) {
            size_t row;
            in >> row;
            if (row >= rows || seen[row] || index.nearest(index.vectors[row]) != k)
                throw std::runtime_error("invalid assignment");
            seen[row] = true;
            index.cells[k].push_back(row);
        }
    }
    if (total != rows) throw std::runtime_error("incomplete index");
    in.exceptions(std::ios::badbit);
    in >> std::ws;
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing data");
    return index;
}




class BatchAccumulator {
    std::vector<size_t> pending;
    std::function<void(const std::vector<size_t>&)> publish;
public:
    explicit BatchAccumulator(std::function<void(const std::vector<size_t>&)> callback)
        : publish(std::move(callback)) { pending.reserve(128); }
    void push(size_t row) {
        pending.push_back(row);
        if (pending.size() == 128) flush();
    }
    void flush() {
        if (pending.empty()) return;
        publish(pending);
        pending.clear();
    }
};

void test_batches() {
    for (size_t documents : {0, 1, 25, 26, 1000}) {
        std::vector<size_t> lengths;
        std::vector<unsigned char> seen(documents * 5);
        BatchAccumulator accumulator([&](const std::vector<size_t>& rows) {
            lengths.push_back(rows.size());
            for (size_t row : rows) {
                if (row >= seen.size() || seen[row]++)
                    throw std::runtime_error("batch row duplicated or out of range");
            }
        });
        run(documents, 4, 1, 0,
            [&](const Chunk& chunk) { accumulator.push(chunk.row_id); },
            [&] { accumulator.flush(); });
        if (lengths.size() != (documents * 5 + 127) / 128)
            throw std::runtime_error("batch count mismatch");
        for (size_t i = 0; i + 1 < lengths.size(); ++i)
            if (lengths[i] != 128) throw std::runtime_error("premature partial batch");
        for (auto count : seen)
            if (count != 1) throw std::runtime_error("batch row missing");
    }
}
#ifdef RAG_CUDA
class SyntheticEncoder {
    std::vector<torch::Tensor> weights;
    torch::Tensor vocabulary;
public:
    SyntheticEncoder() {
        if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
        c10::InferenceMode guard;
        torch::manual_seed(42);
        auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat16);
        vocabulary = torch::randn({4096, 1024}, options);
        for (int layer = 0; layer < 24; ++layer)
            weights.push_back(torch::randn({1024, 1024}, options) / 32.0);
    }
    void encode(const std::vector<size_t>& rows, std::vector<float>& arena) {
        c10::InferenceMode guard;
        auto ids = torch::randint(4096, {128, 512},
            torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt64));
        auto hidden = vocabulary.index_select(0, ids.reshape({-1})).reshape({128, 512, 1024});
        for (const auto& weight : weights) hidden = torch::matmul(hidden, weight);
        auto pooled = hidden.to(torch::kFloat32).mean(1);
        auto norms = pooled.norm(2, 1, true);
        if (!torch::isfinite(pooled).all().item<bool>() || norms.min().item<float>() <= 0)
            throw std::runtime_error("invalid GPU vectors");
        auto result = (pooled / norms).to(torch::kCPU).contiguous();
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(arena.data() + rows[i] * 1024,
                        result.data_ptr<float>() + i * 1024, 1024 * sizeof(float));
    }
};
void gpu_demo(const std::string& output, size_t documents) {
    if (documents > SIZE_MAX / (5 * 1024 * sizeof(float)))
        throw std::invalid_argument("arena size overflow");
    std::vector<float> arena(documents * 5 * 1024);
    // Resources are local to the consumer thread and destroyed there on every exit.
    thread_local std::unique_ptr<SyntheticEncoder> encoder;
    BatchAccumulator accumulator([&](const std::vector<size_t>& rows) {
        if (!encoder) encoder = std::make_unique<SyntheticEncoder>();
        encoder->encode(rows, arena);
    });
    run(documents, 4, 1, 0,
        [&](const Chunk& chunk) { accumulator.push(chunk.row_id); },
        [&] { accumulator.flush(); encoder.reset(); });
    if (!documents) {
        std::cout << "GPU demo completed: empty corpus, zero batches\n";
        return;
    }
    auto corpus = EmbeddingArena::take(std::move(arena), 1024);
    FlatIndex index;
    index.build(std::move(corpus), std::min<size_t>(8, documents * 5), 4);
    save_index(index, output);
    std::cout << "GPU demo completed: " << documents * 5 << " valid rows\n";
}

#endif

size_t parse_count(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected unsigned integer");
    size_t consumed = 0;
    unsigned long long value = std::stoull(text, &consumed);
    if (value > SIZE_MAX) throw std::invalid_argument("integer overflow");
    return static_cast<size_t>(value);
}

int cpu_ingest(int argc, char** argv) {
    std::map<std::string, std::string> options{
        {"--total-files", "25"}, {"--cpu-threads", "4"},
        {"--queue-capacity", "4096"}, {"--clusters", "8"},
        {"--kmeans-iters", "10"}, {"--seed", "42"},
        {"--output", "index.txt"}
    };
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 == argc || !options.count(argv[i]))
            throw std::invalid_argument("unknown or incomplete option");
        options[argv[i]] = argv[i + 1];
    }
    size_t documents = parse_count(options.at("--total-files"));
    size_t threads = parse_count(options.at("--cpu-threads"));
    size_t capacity = parse_count(options.at("--queue-capacity"));
    size_t clusters = parse_count(options.at("--clusters"));
    size_t iterations = parse_count(options.at("--kmeans-iters"));
    size_t seed = parse_count(options.at("--seed"));
    if (!threads || !capacity || !clusters || !iterations ||
        documents > SIZE_MAX / (5 * 1024 * sizeof(float)) ||
        seed > UINT32_MAX || documents > UINT32_MAX / 5)
        throw std::invalid_argument("invalid configuration or allocation overflow");
    if (documents && clusters > documents * 5)
        throw std::invalid_argument("clusters exceed vector count");
    if (std::filesystem::exists(options.at("--output")))
        throw std::runtime_error("output already exists");
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    EmbeddingArena corpus(documents * 5, Vector(1024));
    run(documents, threads, capacity, 0, [&](const Chunk& chunk) {
        std::seed_seq sequence{static_cast<uint32_t>(seed), static_cast<uint32_t>(chunk.row_id)};
        std::mt19937 random(sequence);
        std::uniform_real_distribution<float> distribution(-1, 1);
        for (float& value : corpus[chunk.row_id]) value = distribution(random);
    });
    auto ingested = Clock::now();
    double training = 0;
    if (documents) {
        FlatIndex index;
        index.build(std::move(corpus), clusters, threads, iterations);
        auto trained = Clock::now();
        training = std::chrono::duration<double>(trained - ingested).count();
        save_index(index, options.at("--output"));
        auto restored = load_index(options.at("--output"));
        if (restored.vectors != index.vectors || restored.centers != index.centers ||
            restored.cells != index.cells)
            throw std::runtime_error("roundtrip mismatch");
    }
    std::cout << std::setprecision(9)
              << "{\"backend\":\"cpu-test\",\"documents\":" << documents
              << ",\"vectors\":" << documents * 5
              << ",\"ingestion_seconds\":" << std::chrono::duration<double>(ingested - start).count()
              << ",\"training_partition_seconds\":" << training
              << ",\"wall_seconds\":" << std::chrono::duration<double>(Clock::now() - start).count()
              << "}\n";
    return 0;
}



int streaming_cpu(const std::string& output) {
    constexpr size_t documents = 100;
    constexpr size_t bootstrap_rows = 128;
    EmbeddingArena arena(documents * 5, Vector(1024));
    auto generate = [&](size_t row) {
        std::mt19937 random(static_cast<unsigned>(row));
        std::uniform_real_distribution<float> distribution(-1, 1);
        Vector vector(1024);
        for (auto& value : vector) value = distribution(random);
        normalize(vector);
        std::copy(vector.begin(), vector.end(), arena[row].begin());
    };
    for (size_t row = 0; row < bootstrap_rows; ++row) generate(row);
    EmbeddingArena bootstrap(bootstrap_rows, Vector(1024));
    for (size_t row = 0; row < bootstrap_rows; ++row)
        std::copy(arena[row].begin(), arena[row].end(), bootstrap[row].begin());
    FlatIndex index;
    index.build(std::move(bootstrap), 8, 4);
    // Freeze centers before publishing any remaining rows.
    index.cells.assign(8, {});
    ThreadSafeQueue<size_t> ready(16);
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto cancel = [&] {
        std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure) failure = std::current_exception();
        ready.cancel();
    };
    std::thread router([&] {
        try {
            for (;;) {
                auto rows = ready.pop_batch(128);
                if (rows.empty()) break;
                for (size_t row : rows) index.cells[index.nearest(arena[row])].push_back(row);
            }
        } catch (...) { cancel(); }
    });
    try {
        for (size_t row = 0; row < bootstrap_rows; ++row)
            if (!ready.push(size_t(row))) throw std::runtime_error("routing cancelled");
        run(documents, 4, 1, 0, [&](const Chunk& chunk) {
            if (chunk.row_id < bootstrap_rows) return;
            generate(chunk.row_id);
            if (!ready.push(size_t(chunk.row_id))) throw std::runtime_error("routing cancelled");
        });
        ready.close();
    } catch (...) { cancel(); }
    router.join();
    if (failure) std::rethrow_exception(failure);
    index.vectors = std::move(arena);
    std::vector<unsigned char> seen(documents * 5);
    for (auto& cell : index.cells) {
        std::sort(cell.begin(), cell.end());
        for (size_t row : cell)
            if (row >= seen.size() || seen[row]++) throw std::runtime_error("streaming duplicate");
    }
    for (auto value : seen)
        if (value != 1) throw std::runtime_error("streaming missing row");
    save_index(index, output);
    auto restored = load_index(output);
    if (restored.cells != index.cells) throw std::runtime_error("streaming reload mismatch");
    std::cout << "PASS CPU streaming: bootstrap 128, total 500, frozen 8 centers\n";
    return 0;
}

using SearchFunction = std::function<std::vector<FlatIndex::Hit>(Vector, size_t, size_t, size_t)>;
#ifdef RAG_HNSW
SearchFunction make_hnsw_searcher(const FlatIndex&, const std::string&, size_t, size_t);
#endif

int retrieval_cli(int argc, char** argv) {
    const bool benchmark = std::string(argv[2]) == "retrieval-benchmark";
    std::map<std::string, std::string> options{
        {"--index", ""}, {"--query-file", ""}, {"--query-row", "0"},
        {"--top-k", "10"}, {"--nprobe", "1"}, {"--threads", "4"}, {"--queries", "100"},
        {"--ann", "flat"}, {"--ef-search", "64"}, {"--show-text", "0"}
    };
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc || !options.count(argv[i]))
            throw std::invalid_argument("unknown or incomplete retrieval option");
        options[argv[i]] = argv[i + 1];
    }
    auto index = load_index(options.at("--index"));
    if (std::string(argv[2]) == "inspect") {
        size_t minimum = index.vectors.size(), maximum = 0, empty = 0;
        for (const auto& cell : index.cells) {
            minimum = std::min(minimum, cell.size());
            maximum = std::max(maximum, cell.size());
            empty += cell.empty();
        }
        double average = double(index.vectors.size()) / index.cells.size();
        std::cout << "rows,cells,min,avg,max,empty,imbalance\n"
                  << index.vectors.size() << "," << index.cells.size() << ","
                  << minimum << "," << average << "," << maximum << ","
                  << empty << "," << maximum / average << "\n";
        std::cout << "cell_id,rows\n";
        for (size_t k = 0; k < index.cells.size(); ++k)
            std::cout << k << "," << index.cells[k].size() << "\n";
        return 0;
    }
    size_t top = parse_count(options.at("--top-k"));
    size_t probes = parse_count(options.at("--nprobe"));
    size_t threads = parse_count(options.at("--threads"));
    size_t row = parse_count(options.at("--query-row"));
    size_t queries = parse_count(options.at("--queries"));
    size_t ef = parse_count(options.at("--ef-search"));
    bool show_text = options.at("--show-text") == "1";
    if (options.at("--show-text") != "0" && options.at("--show-text") != "1")
        throw std::invalid_argument("show-text must be 0 or 1");
    if (!top || !threads || !probes || probes > index.centers.size() || !queries ||
        row >= index.vectors.size() || !ef)
        throw std::invalid_argument("invalid retrieval configuration");
    SearchFunction search = [&](Vector q, size_t k, size_t p, size_t t) {
        return index.search(std::move(q), k, p, t);
    };
    if (options.at("--ann") == "hnsw") {
#ifdef RAG_HNSW
        if (index.vectors.front().size() != 1024)
            throw std::invalid_argument("HNSW requires the 1024-dimensional index");
        search = make_hnsw_searcher(index, options.at("--index"), threads, ef);
#else
        throw std::runtime_error("HNSW not compiled; enable RAG_ENABLE_HNSW");
#endif
    } else if (options.at("--ann") != "flat") {
        throw std::invalid_argument("ann must be flat or hnsw");
    }
    if (!benchmark) {
        Vector query = index.vectors[row];
        if (!options.at("--query-file").empty()) {
            std::ifstream input(options.at("--query-file"));
            for (float& value : query)
                if (!(input >> value) || !std::isfinite(value))
                    throw std::runtime_error("query requires " + std::to_string(query.size()) +
                                             " finite numbers");
            input >> std::ws;
            if (!input.eof()) throw std::runtime_error("extra query data");
        }
        for (const auto& hit : search(query, top, probes, threads)) {
            std::cout << hit.second << " ";
            if (query.size() == minilm_dimensions)
                std::cout << "- - ";
            else
                std::cout << hit.second / 5 << " " << hit.second % 5 << " ";
            std::cout << std::setprecision(9) << hit.first;
            if (show_text && !index.texts.empty()) {
                std::string clean = index.texts[hit.second];
                for (char& ch : clean) if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                std::cout << "\t" << clean;
            }
            std::cout << "\n";
        }
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    std::mt19937 random(2026);
    std::uniform_real_distribution<float> distribution(-1, 1);
    std::vector<Vector> inputs(queries, Vector(index.vectors.front().size()));
    for (auto& query : inputs) {
        for (auto& value : query) value = distribution(random);
        normalize(query);
    }
    std::vector<std::vector<size_t>> reference;
    for (const auto& query : inputs) {
        std::vector<FlatIndex::Hit> hits;
        for (size_t r = 0; r < index.vectors.size(); ++r)
            hits.emplace_back(dot(query, index.vectors[r]), r);
        std::sort(hits.begin(), hits.end(), FlatIndex::better);
        std::vector<size_t> ids;
        for (size_t j = 0; j < std::min(top, hits.size()); ++j) ids.push_back(hits[j].second);
        reference.push_back(std::move(ids));
    }
    std::vector<size_t> probe_values;
    for (size_t p = 1; p <= std::min<size_t>(32, index.centers.size()); p *= 2) probe_values.push_back(p);
    if (probe_values.back() != index.centers.size()) probe_values.push_back(index.centers.size());
    std::cout << "nprobe,queries,recall,p50_ms,p95_ms,p99_ms,qps\n";
    for (size_t p : probe_values) {
        search(inputs.front(), top, p, threads);
        std::vector<double> latencies;
        size_t matched = 0, expected = 0;
        for (size_t q = 0; q < queries; ++q) {
            auto start = Clock::now();
            auto hits = search(inputs[q], top, p, threads);
            latencies.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            for (const auto& hit : hits)
                matched += std::find(reference[q].begin(), reference[q].end(), hit.second) != reference[q].end();
            expected += reference[q].size();
        }
        double seconds = std::accumulate(latencies.begin(), latencies.end(), 0.0) / 1000;
        std::sort(latencies.begin(), latencies.end());
        auto percentile = [&](double fraction) {
            return latencies[static_cast<size_t>(std::ceil(fraction * queries)) - 1];
        };
        if (options.at("--ann") == "flat" && p == index.centers.size() && matched != expected)
            throw std::runtime_error("full-probe recall mismatch");
        std::cout << p << "," << queries << "," << double(matched) / expected << ","
                  << percentile(.5) << "," << percentile(.95) << "," << percentile(.99)
                  << "," << queries / seconds << "\n";
    }
    return 0;
}


// -----------------------------------------------------------------------------
// Real-document source: two-pass manifest for stable contiguous row offsets.
// First pass computes sizes without retaining entire corpus in RAM. The second
// pass is parallel, validates that the source has not changed, and enqueues the
// actual chunks into the SAME MPSC/GPU-owner/MapReduce pipeline.
// -----------------------------------------------------------------------------
struct DocumentPlan {
    std::filesystem::path path;
    std::string label;
    size_t first_row = 0;
    size_t chunks = 0;
    uintmax_t file_size = 0;
    std::filesystem::file_time_type modification_time;
};

std::string read_document(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open document: " + path.string());
    std::string data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad()) throw std::runtime_error("cannot read document: " + path.string());
    return data;
}

std::vector<std::string> split_document(const std::string& data, size_t max_chars) {
    if (!max_chars) throw std::invalid_argument("chunk size must be positive");
    // Split only on ASCII whitespace: never split a UTF-8 code point.
    std::vector<std::string> result;
    std::string current;
    current.reserve(max_chars + 64);
    size_t i = 0;
    while (i < data.size()) {
        while (i < data.size() && std::isspace(static_cast<unsigned char>(data[i]))) ++i;
        size_t first = i;
        while (i < data.size() && !std::isspace(static_cast<unsigned char>(data[i]))) ++i;
        if (first == i) continue;
        size_t bytes = i - first;
        if (!current.empty() && current.size() + 1 + bytes > max_chars) {
            result.push_back(std::move(current));
            current.clear();
            current.reserve(max_chars + 64);
        }
        if (!current.empty()) current.push_back(' ');
        current.append(data, first, bytes);
        // A single oversized UTF-8 token is kept intact.
        if (current.size() >= max_chars) {
            result.push_back(std::move(current));
            current.clear();
            current.reserve(max_chars + 64);
        }
    }
    if (!current.empty()) result.push_back(std::move(current));
    return result;
}

struct DocumentManifest {
    std::vector<DocumentPlan> documents;
    size_t rows = 0;
};

DocumentManifest make_document_manifest(const std::string& source, size_t chunk_chars) {
    namespace fs = std::filesystem;
    fs::path root(source);
    if (!fs::exists(root)) throw std::runtime_error("source not found: " + source);
    std::vector<fs::path> paths;
    auto supported = [](const fs::path& file) {
        auto extension = file.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) { return std::tolower(ch); });
        return extension == ".md" || extension == ".txt";
    };
    if (fs::is_regular_file(root)) {
        if (!supported(root)) throw std::invalid_argument("source must be .md or .txt");
        paths.push_back(root);
    } else if (fs::is_directory(root)) {
        for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied), end;
             it != end; ++it) {
            if (it->is_directory() && it->path().filename() == ".git") {
                it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file() && supported(it->path())) paths.push_back(it->path());
        }
    } else throw std::invalid_argument("source must be a document or directory");
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) throw std::runtime_error("no .txt/.md documents found");
    DocumentManifest manifest;
    manifest.documents.reserve(paths.size());
    fs::path relative_root = fs::is_regular_file(root) ? root.parent_path() : root;
    for (const auto& file : paths) {
        auto chunks = split_document(read_document(file), chunk_chars);
        if (chunks.empty()) continue;
        if (manifest.rows > SIZE_MAX - chunks.size() || manifest.rows + chunks.size() > UINT32_MAX)
            throw std::invalid_argument("corpus row count overflow");
        manifest.documents.push_back({file, fs::relative(file, relative_root).generic_string(),
                                      manifest.rows, chunks.size(), fs::file_size(file), fs::last_write_time(file)});
        manifest.rows += chunks.size();
    }
    if (!manifest.rows) throw std::runtime_error("all documents are empty");
    return manifest;
}

void ingest_documents(const DocumentManifest& manifest, size_t producers, size_t capacity,
                      size_t chunk_chars, std::function<void(Chunk&&)> consume,
                      std::function<void()> finish, IngestTelemetry* telemetry, bool verbose) {
    if (!producers) throw std::invalid_argument("CPU workers must be positive");
    ThreadSafeQueue<Chunk> queue(capacity);
    std::atomic<size_t> next{0}, active{producers};
    std::mutex error_mutex, log_mutex;
    std::exception_ptr error;
    auto fail = [&]() {
        { std::lock_guard<std::mutex> lock(error_mutex); if (!error) error = std::current_exception(); }
        queue.cancel();
    };
    auto log = [&](const std::string& message) {
        if (!verbose) return;
        std::lock_guard<std::mutex> lock(log_mutex);
        std::cerr << message << '\n';
    };
    std::vector<unsigned char> seen(manifest.rows, 0);
    std::thread consumer;
    std::vector<std::thread> workers;
    try {
        consumer = std::thread([&] {
            log("[EMBEDDING-CONSUMER] start (real documents)");
            try {
                for (;;) {
                    auto batch = queue.pop_batch(128);
                    if (batch.empty()) break;
                    for (auto& chunk : batch) {
                        if (chunk.row_id >= seen.size() || seen[chunk.row_id]++)
                            throw std::runtime_error("duplicate or out-of-range document row");
                        consume(std::move(chunk));
                    }
                }
                finish();
            } catch (...) { fail(); }
            log("[EMBEDDING-CONSUMER] finished");
        });
        for (size_t t = 0; t < producers; ++t) {
            workers.emplace_back([&, t] {
                log("[CPU-PRODUCER " + std::to_string(t) + "] start (real documents)");
                try {
                    for (;;) {
                        size_t id = next.fetch_add(1);
                        if (id >= manifest.documents.size()) break;
                        const auto& doc = manifest.documents[id];
                        auto start = std::chrono::steady_clock::now();
                        auto chunks = split_document(read_document(doc.path), chunk_chars);
                        if (chunks.size() != doc.chunks ||
                            std::filesystem::file_size(doc.path) != doc.file_size ||
                            std::filesystem::last_write_time(doc.path) != doc.modification_time)
                            throw std::runtime_error("document changed since manifest: " + doc.path.string());
                        if (telemetry) telemetry->parse_ns.fetch_add(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
                        bool cancelled = false;
                        for (size_t c = 0; c < chunks.size(); ++c) {
                            Chunk item{id, c, doc.first_row + c, std::move(chunks[c]),
                                       "[" + doc.label + "#" + std::to_string(c + 1) + "] "};
                            start = std::chrono::steady_clock::now();
                            bool pushed = queue.push(std::move(item));
                            if (telemetry) telemetry->enqueue_wait_ns.fetch_add(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
                            if (!pushed) { cancelled = true; break; }
                        }
                        if (cancelled) break;
                    }
                } catch (...) { fail(); }
                if (active.fetch_sub(1) == 1) queue.close();
                log("[CPU-PRODUCER " + std::to_string(t) + "] finished");
            });
        }
    } catch (...) { fail(); }
    for (auto& worker : workers) worker.join();
    if (consumer.joinable()) consumer.join();
    if (telemetry) telemetry->peak_queue = queue.peak_size();
    if (error) std::rethrow_exception(error);
    for (unsigned char count : seen)
        if (count != 1) throw std::runtime_error("document ingestion lost a chunk");
}

#ifdef RAG_OLLAMA
class OllamaEncoder {
    CURL* curl_ = nullptr;
    curl_slist* headers_ = nullptr;
    std::string url_, model_, prefix_;
    size_t dimensions_, request_batch_, requests_ = 0;
    long timeout_seconds_;
    static size_t receive(char* data, size_t size, size_t count, void* context) {
        auto* output = static_cast<std::string*>(context);
        const size_t bytes = size * count;
        if (bytes > 64 * 1024 * 1024 || output->size() > 64 * 1024 * 1024 - bytes) return 0;
        output->append(data, bytes);
        return bytes;
    }
public:
    OllamaEncoder(std::string url, std::string model, size_t dimensions, std::string prefix,
                  long timeout, size_t request_batch)
        : url_(std::move(url)), model_(std::move(model)), prefix_(std::move(prefix)),
          dimensions_(dimensions), request_batch_(request_batch), timeout_seconds_(timeout) {
        if (!dimensions_ || !timeout_seconds_ || !request_batch_ || request_batch_ > 128) throw std::invalid_argument("invalid Ollama encoder configuration");
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
            throw std::runtime_error("libcurl initialization failed");
        curl_ = curl_easy_init();
        if (!curl_) throw std::runtime_error("curl_easy_init failed");
        headers_ = curl_slist_append(nullptr, "Content-Type: application/json");
        if (!headers_) throw std::bad_alloc();
    }
    OllamaEncoder(const OllamaEncoder&) = delete;
    OllamaEncoder& operator=(const OllamaEncoder&) = delete;
    ~OllamaEncoder() {
        if (headers_) curl_slist_free_all(headers_);
        if (curl_) curl_easy_cleanup(curl_);
        curl_global_cleanup();
    }
    size_t requests() const { return requests_; }
    void encode(const std::vector<Chunk>& batch, EmbeddingArena& arena) {
        if (batch.empty() || batch.size() > 128)
            throw std::invalid_argument("invalid Ollama batch size");
        for (size_t start = 0; start < batch.size(); start += request_batch_) {
        const size_t count = std::min(request_batch_, batch.size() - start);
        std::unique_ptr<json_object, decltype(&json_object_put)> payload(
            json_object_new_object(), &json_object_put);
        json_object_object_add(payload.get(), "model", json_object_new_string(model_.c_str()));
        json_object_object_add(payload.get(), "truncate", json_object_new_boolean(0));
        json_object* inputs = json_object_new_array();
        for (size_t r = start; r < start + count; ++r) {
            const std::string input = prefix_ + batch[r].text;
            json_object_array_add(inputs, json_object_new_string_len(input.data(), static_cast<int>(input.size())));
        }
        json_object_object_add(payload.get(), "input", inputs);
        const std::string encoded = json_object_to_json_string_ext(payload.get(), JSON_C_TO_STRING_PLAIN);
        std::string output;
        char curl_error[CURL_ERROR_SIZE] = {};
        curl_easy_reset(curl_);
        curl_easy_setopt(curl_, CURLOPT_URL, (url_ + "/api/embed").c_str());
        curl_easy_setopt(curl_, CURLOPT_POST, 1L);
        curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, headers_);
        curl_easy_setopt(curl_, CURLOPT_POSTFIELDS, encoded.data());
        curl_easy_setopt(curl_, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(encoded.size()));
        curl_easy_setopt(curl_, CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(curl_, CURLOPT_TIMEOUT, timeout_seconds_);
        curl_easy_setopt(curl_, CURLOPT_ERRORBUFFER, curl_error);
        curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, &OllamaEncoder::receive);
        curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &output);
        curl_easy_setopt(curl_, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl_, CURLOPT_NOPROXY, "*");
        auto code = curl_easy_perform(curl_);
        ++requests_;
        if (code != CURLE_OK) throw std::runtime_error(
            "Ollama embedding request failed: " + std::string(curl_error[0] ? curl_error : curl_easy_strerror(code)));
        long status = 0;
        curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &status);
        if (status != 200)
            throw std::runtime_error("Ollama embedding HTTP " + std::to_string(status) + ": " + output.substr(0, 512));
        std::unique_ptr<json_object, decltype(&json_object_put)> response(
            json_tokener_parse(output.c_str()), &json_object_put);
        json_object* embeddings = nullptr;
        if (!response || !json_object_object_get_ex(response.get(), "embeddings", &embeddings) ||
            !json_object_is_type(embeddings, json_type_array) ||
            json_object_array_length(embeddings) != count)
            throw std::runtime_error("Ollama returned incorrect embedding batch shape");
        for (size_t r = 0; r < count; ++r) {
            json_object* vector = json_object_array_get_idx(embeddings, r);
            if (!vector || !json_object_is_type(vector, json_type_array) ||
                json_object_array_length(vector) != dimensions_)
                throw std::runtime_error("embedding dimension mismatch: expected " + std::to_string(dimensions_));
            Vector values(dimensions_);
            for (size_t d = 0; d < dimensions_; ++d) {
                auto* cell = json_object_array_get_idx(vector, d);
                if (!cell || (!json_object_is_type(cell, json_type_double) &&
                              !json_object_is_type(cell, json_type_int)))
                    throw std::runtime_error("non-numeric Ollama embedding element");
                double value = json_object_get_double(cell);
                if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                    throw std::runtime_error("non-finite Ollama embedding element");
                values[d] = static_cast<float>(value);
            }
            normalize(values);
            auto dest = arena[batch[start + r].row_id];
            std::memcpy(dest.begin(), values.data(), dimensions_ * sizeof(float));
        }
        } // microbatch
    }
};
#endif

// -----------------------------------------------------------------------------
// Streaming pipeline: producer threads -> one embedding owner -> ready batches
// -> bootstrap/freeze -> concurrent Map(voronoi assignment) -> Reduce(cells).
// Thread-safe publication of batch descriptors orders GPU D2H and routing reads.
// -----------------------------------------------------------------------------
using SteadyClock = std::chrono::steady_clock;
using Tick = SteadyClock::time_point;
double seconds_between(Tick start, Tick end) {
    return std::chrono::duration<double>(end - start).count();
}
uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
uint64_t text_hash(const std::string& text) {
    uint64_t x = 14695981039346656037ULL;
    for (unsigned char c : text) x = (x ^ c) * 1099511628211ULL;
    return x;
}

class SyntheticCpuEncoder {
    uint32_t seed_;
public:
    explicit SyntheticCpuEncoder(uint32_t seed) : seed_(seed) {}
    void encode(const std::vector<Chunk>& batch, EmbeddingArena& arena) const {
        for (const auto& chunk : batch) {
            uint64_t state = mix64(text_hash(chunk.text) ^ chunk.row_id ^ seed_);
            auto row = arena[chunk.row_id];
            double squared = 0;
            for (size_t i = 0; i < row.size(); ++i) {
                state = mix64(state);
                // Fixed value-to-float mapping, no allocator and no global RNG state.
                float value = static_cast<float>((state >> 40) * (2.0 / 16777216.0) - 1.0);
                row[i] = value;
                squared += double(value) * value;
            }
            double scale = 1.0 / std::sqrt(squared);
            for (float& value : row) value = static_cast<float>(value * scale);
        }
    }
};

#ifdef RAG_CUDA
// Fixed-shape [128,512] token input; an incomplete tail is padded to 128.
// hash-input avoids batch-order-dependent GPU RNG; random-input is explicitly
// available to stress CUDA torch::randint without host->device token transfer.
class StreamingCudaEncoder {
    torch::Tensor vocabulary_;
    std::vector<torch::Tensor> weights_;
    uint32_t seed_;
    bool random_tokens_;
public:
    StreamingCudaEncoder(uint32_t seed, const std::string& precision, bool random_tokens)
        : seed_(seed), random_tokens_(random_tokens) {
        if (!torch::cuda::is_available())
            throw std::runtime_error("CUDA backend requested, but CUDA is unavailable");
        torch::InferenceMode guard;
        torch::manual_seed(seed_);
        auto dtype = precision == "bf16" ? torch::kBFloat16 : torch::kFloat16;
        auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA);
        vocabulary_ = torch::randn({4096, 1024}, opts) * 0.02;
        weights_.reserve(24);
        for (int l = 0; l < 24; ++l)
            weights_.push_back(torch::randn({1024, 1024}, opts) / 32.0);
    }
    void encode(const std::vector<Chunk>& batch, EmbeddingArena& arena) {
        if (batch.empty() || batch.size() > 128)
            throw std::invalid_argument("invalid CUDA batch size");
        torch::InferenceMode guard;
        torch::Tensor ids;
        if (random_tokens_) {
            ids = torch::randint(4096, {128, 512},
                torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        } else {
            std::vector<int64_t> host(128 * 512);
            for (size_t r = 0; r < batch.size(); ++r) {
                uint64_t state = mix64(text_hash(batch[r].text) ^ seed_);
                for (size_t t = 0; t < 512; ++t) {
                    state = mix64(state + t);
                    host[r * 512 + t] = static_cast<int64_t>(state % 4096);
                }
            }
            ids = torch::from_blob(host.data(), {128, 512},
                torch::TensorOptions().dtype(torch::kInt64)).to(torch::kCUDA);
        }
        auto hidden = vocabulary_.index_select(0, ids.reshape({-1})).reshape({128, 512, 1024});
        for (const auto& weight : weights_)
            hidden = hidden + torch::gelu(torch::matmul(hidden, weight)) * 0.1;
        auto pooled = hidden.to(torch::kFloat32).mean(1);
        auto result = (pooled / pooled.norm(2, 1, true).clamp_min(1e-12)).to(torch::kCPU).contiguous();
        const auto* vectors = result.data_ptr<float>(); // blocking D2H completed
        for (size_t r = 0; r < batch.size(); ++r) {
            auto dest = arena[batch[r].row_id];
            std::memcpy(dest.begin(), vectors + r * 1024, 1024 * sizeof(float));
            const double norm = dot(dest, dest);
            if (!std::isfinite(norm) || std::abs(norm - 1) > .01)
                throw std::runtime_error("GPU returned a nonfinite or nonnormalized embedding");
        }
    }
};
#endif

struct PipelineOptions {
    size_t documents = 1000;
    size_t producers = std::max<size_t>(1, std::thread::hardware_concurrency() > 3
                                          ? std::thread::hardware_concurrency() - 3 : 1);
    size_t router_threads = 2;
    size_t kmeans_threads = 2;
    size_t queue_capacity = 4096;
    size_t ready_capacity = 16;
    size_t clusters = 16;
    size_t iters = 10;
    size_t bootstrap = 1024;
    std::string kmeans_init = "kmeans++";
    uint32_t seed = 42;
    std::string backend = "cpu";
    std::string precision = "fp16";
    std::string gpu_input = "hash";
    std::string index_backend = "flat";
    std::string output = "rag-index.bin";
    std::string source;
    std::string ollama_url = "http://127.0.0.1:11434";
    std::string embedding_model = "all-minilm:l6-v2";
    std::string passage_prefix;
    size_t embedding_dim = 384;
    size_t chunk_chars = 400;
    size_t ollama_timeout = 300;
    size_t ollama_request_batch = 16;
    std::string query_prefix;
    bool store_text = true;
    bool verbose = false;
    int inject_failure = 0;
};

PipelineOptions parse_pipeline(int argc, char** argv) {
    PipelineOptions c;
    std::map<std::string, std::string> options;
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc || options.count(argv[i]))
            throw std::invalid_argument("incomplete or duplicate pipeline argument");
        options[argv[i]] = argv[i + 1];
    }
    auto number = [&](const char* key, size_t& target) {
        auto it = options.find(key);
        if (it != options.end()) { target = parse_count(it->second); options.erase(it); }
    };
    number("--total-files", c.documents);
    number("--cpu-threads", c.producers);
    number("--router-threads", c.router_threads);
    number("--kmeans-threads", c.kmeans_threads);
    number("--queue-capacity", c.queue_capacity);
    number("--ready-capacity", c.ready_capacity);
    number("--clusters", c.clusters);
    number("--kmeans-iters", c.iters);
    number("--bootstrap-rows", c.bootstrap);
    number("--embedding-dim", c.embedding_dim);
    number("--chunk-chars", c.chunk_chars);
    number("--ollama-timeout", c.ollama_timeout);
    number("--ollama-request-batch", c.ollama_request_batch);
    size_t seed = c.seed;
    number("--seed", seed);
    if (seed > UINT32_MAX) throw std::invalid_argument("seed exceeds uint32_t");
    c.seed = static_cast<uint32_t>(seed);
    auto option = [&](const char* key, std::string& target) {
        auto it = options.find(key);
        if (it != options.end()) { target = std::move(it->second); options.erase(it); }
    };
    option("--backend", c.backend);
    option("--precision", c.precision);
    option("--kmeans-init", c.kmeans_init);
    option("--gpu-input", c.gpu_input);
    option("--index-backend", c.index_backend);
    option("--output", c.output);
    option("--source", c.source);
    option("--ollama-url", c.ollama_url);
    option("--embedding-model", c.embedding_model);
    option("--passage-prefix", c.passage_prefix);
    option("--query-prefix", c.query_prefix);
    std::string store_text = "1", verbose = "0", inject = "none";
    option("--store-text", store_text);
    option("--verbose", verbose);
    option("--inject-error", inject);
    if (!options.empty()) throw std::invalid_argument("unknown pipeline option: " + options.begin()->first);
    if ((store_text != "0" && store_text != "1") ||
        (verbose != "0" && verbose != "1"))
        throw std::invalid_argument("--store-text / --verbose must be 0 or 1");
    c.store_text = store_text == "1";
    c.verbose = verbose == "1";
    if (inject == "producer") c.inject_failure = 1;
    else if (inject == "consumer") c.inject_failure = 2;
    else if (inject == "router") c.inject_failure = 3;
    else if (inject != "none") throw std::invalid_argument("invalid --inject-error");
    if (c.backend != "cpu" && c.backend != "cuda" && c.backend != "ollama")
        throw std::invalid_argument("backend must be cpu, cuda or ollama");
#ifndef RAG_OLLAMA
    if (c.backend == "ollama") throw std::runtime_error("Ollama backend not compiled: enable RAG_ENABLE_OLLAMA");
#endif
    if (c.backend == "ollama" && c.source.empty())
        throw std::invalid_argument("Ollama backend requires --source path");
    if (!c.source.empty() && c.backend != "ollama")
        throw std::invalid_argument("real documents require --backend ollama");
    if (!c.embedding_dim || !c.chunk_chars || !c.ollama_timeout || !c.ollama_request_batch ||
        c.ollama_request_batch > 128 || c.embedding_dim > 8192 || c.chunk_chars > 1'000'000)
        throw std::invalid_argument("invalid real-document options");
    if (c.backend == "ollama" && (c.ollama_url.empty() || c.embedding_model.empty()))
        throw std::invalid_argument("missing Ollama URL/model");
    while (!c.ollama_url.empty() && c.ollama_url.back() == '/') c.ollama_url.pop_back();
    if (c.index_backend != "flat" && c.index_backend != "hnsw")
        throw std::invalid_argument("index backend must be flat or hnsw");
    if (c.kmeans_init != "kmeans++" && c.kmeans_init != "random")
        throw std::invalid_argument("kmeans init must be kmeans++ or random");
    if (c.precision != "fp16" && c.precision != "bf16")
        throw std::invalid_argument("precision must be fp16 or bf16");
    if (c.gpu_input != "hash" && c.gpu_input != "random")
        throw std::invalid_argument("gpu input must be hash or random");
#ifndef RAG_CUDA
    if (c.backend == "cuda") throw std::runtime_error("CUDA not compiled: enable RAG_ENABLE_CUDA");
#endif
#ifndef RAG_HNSW
    if (c.index_backend == "hnsw") throw std::runtime_error("HNSW not compiled: enable RAG_ENABLE_HNSW");
#endif
    if (!c.producers || !c.router_threads || !c.kmeans_threads || !c.queue_capacity ||
        !c.ready_capacity || !c.clusters || !c.iters || !c.bootstrap ||
        c.documents > SIZE_MAX / (5 * 1024 * sizeof(float)) ||
        c.documents > UINT32_MAX / 5)
        throw std::invalid_argument("invalid pipeline configuration / arena allocation overflow");
    if (c.documents && c.clusters > c.documents * 5)
        throw std::invalid_argument("clusters exceed embeddings");
    if (std::filesystem::exists(c.output) || std::filesystem::exists(c.output + ".tmp") ||
        std::filesystem::exists(c.output + ".hnsw") || std::filesystem::exists(c.output + ".meta.json"))
        throw std::runtime_error("output already exists");
    return c;
}

struct RoutingResult {
    std::vector<Vector> centers;
    std::vector<std::vector<size_t>> cells;
    size_t bootstrap_rows = 0;
    size_t mapped = 0;
    double training_seconds = 0;
    double routing_seconds = 0;
};

// Called exclusively by the routing coordinator thread. The coordinator first
// consumes a bootstrap subset, freezes centers, then starts dedicated workers.
// Each worker owns private posting lists; the only shared state is the immutable
// arena/centroids and the bounded queue of ready embedding batches.
RoutingResult route_stream(EmbeddingArena& arena, ThreadSafeQueue<std::vector<size_t>>& ready,
                           const PipelineOptions& c) {
    RoutingResult result;
    const size_t expected = arena.size();
    std::vector<std::vector<size_t>> warm_batches;
    const size_t desired = std::min(expected, std::max(c.bootstrap, c.clusters));
    while (result.bootstrap_rows < desired) {
        auto batches = ready.pop_batch(1);
        if (batches.empty()) throw std::runtime_error("embedding stream ended before bootstrap");
        result.bootstrap_rows += batches.front().size();
        warm_batches.push_back(std::move(batches.front()));
    }
    // With a full bootstrap every row has been published. Canonicalize the
    // training order so producer scheduling cannot change K-Means++ sampling.
    const Tick train_start = SteadyClock::now();
    EmbeddingArena training(result.bootstrap_rows, Vector(arena.front().size()));
    size_t pos = 0;
    for (const auto& batch : warm_batches)
        for (size_t row : batch) {
            const size_t source = result.bootstrap_rows == expected ? pos : row;
            std::copy(arena[source].begin(), arena[source].end(), training[pos].begin());
            ++pos;
        }
    FlatIndex learned;
    learned.build(std::move(training), c.clusters, c.kmeans_threads, c.iters, c.seed,
                  c.kmeans_init == "kmeans++");
    result.centers = std::move(learned.centers);
    result.training_seconds = seconds_between(train_start, SteadyClock::now());
    if (c.inject_failure == 3) throw std::runtime_error("injected router failure");

    const Tick route_start = SteadyClock::now();
    const size_t threads = c.router_threads;
    std::vector<std::vector<std::vector<size_t>>> partial(
        threads, std::vector<std::vector<size_t>>(c.clusters));
    std::atomic<size_t> routed{0};
    std::mutex error_mutex, router_log_mutex;
    std::exception_ptr error;
    auto route_batch = [&](size_t t, const std::vector<size_t>& batch) {
        for (size_t row : batch) {
            size_t nearest = 0;
            double best = dot(arena[row], result.centers[0]);
            for (size_t k = 1; k < c.clusters; ++k) {
                double score = dot(arena[row], result.centers[k]);
                if (score > best) { best = score; nearest = k; }
            }
            partial[t][nearest].push_back(row);
            routed.fetch_add(1, std::memory_order_relaxed);
        }
    };
    auto worker = [&](size_t t) {
        try {
            if (c.verbose) {
                std::lock_guard<std::mutex> lock(router_log_mutex);
                std::cerr << "[ROUTER " << t << "] start\n";
            }
            // Each bootstrap batch has one owner, even in offline runs.
            for (size_t i = t; i < warm_batches.size(); i += threads)
                route_batch(t, warm_batches[i]);
            for (;;) {
                auto batches = ready.pop_batch(4);
                if (batches.empty()) break;
                for (const auto& batch : batches) route_batch(t, batch);
            }
            if (c.verbose) {
                std::lock_guard<std::mutex> lock(router_log_mutex);
                std::cerr << "[ROUTER " << t << "] finished\n";
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
            }
            ready.cancel();
        }
    };
    std::vector<std::thread> workers;
    try {
        for (size_t t = 1; t < threads; ++t) workers.emplace_back(worker, t);
        worker(0);
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
        }
        ready.cancel();
    }
    for (auto& thread : workers) thread.join();
    if (error) std::rethrow_exception(error);
    result.mapped = routed.load();
    if (result.mapped != expected)
        throw std::runtime_error("Voronoi routing lost embeddings");
    result.cells.resize(c.clusters);
    std::atomic<size_t> next_cell{0};
    parallel_blocks(std::min(threads, c.clusters), std::min(threads, c.clusters),
        [&](size_t, size_t, size_t) {
            for (;;) {
                size_t k = next_cell.fetch_add(1);
                if (k >= c.clusters) break;
                size_t total = 0;
                for (size_t t = 0; t < threads; ++t) total += partial[t][k].size();
                auto& dest = result.cells[k];
                dest.reserve(total);
                for (size_t t = 0; t < threads; ++t)
                    dest.insert(dest.end(), partial[t][k].begin(), partial[t][k].end());
                std::sort(dest.begin(), dest.end()); // deterministic serialization
            }
        });
    result.routing_seconds = seconds_between(route_start, SteadyClock::now());
    return result;
}

void verify_partition(const FlatIndex& index, size_t threads) {
    if (index.cells.size() != index.centers.size() || index.vectors.empty())
        throw std::runtime_error("invalid final index");
    std::vector<unsigned char> seen(index.vectors.size(), 0);
    for (size_t k = 0; k < index.cells.size(); ++k)
        for (size_t row : index.cells[k]) {
            if (row >= seen.size() || seen[row]++)
                throw std::runtime_error("duplicate/out-of-range final row");
        }
    for (unsigned char x : seen)
        if (x != 1) throw std::runtime_error("missing final row");
    // Validate vector norms in addition to coverage.
    parallel_blocks(index.vectors.size(), threads, [&](size_t, size_t first, size_t last) {
        for (size_t row = first; row < last; ++row) {
            auto vector = index.vectors[row];
            double norm = dot(vector, vector);
            if (!std::isfinite(norm) || std::abs(norm - 1) > .01)
                throw std::runtime_error("non-normalized final embedding");
        }
    });
}

#ifdef RAG_HNSW
// Independent HNSW graph per Voronoi cell; no concurrent mutation of a graph.
// hnswlib is header-only and optional. Flat vectors are the portable source of
// truth, while .hnsw/cell_*.bin contains optimized retriever graph snapshots.
struct HnswRegistry {
    std::unique_ptr<hnswlib::InnerProductSpace> space;
    std::vector<std::unique_ptr<hnswlib::HierarchicalNSW<float>>> shards;

    void build(const FlatIndex& index, size_t threads, uint32_t seed = 42) {
        space = std::make_unique<hnswlib::InnerProductSpace>(index.vectors.front().size());
        shards.resize(index.cells.size());
        std::atomic<size_t> next{0};
        parallel_blocks(std::min(threads, shards.size()), std::min(threads, shards.size()),
            [&](size_t, size_t, size_t) {
                for (;;) {
                    size_t k = next.fetch_add(1);
                    if (k >= shards.size()) break;
                    const auto& rows = index.cells[k];
                    if (rows.empty()) continue;
                    auto h = std::make_unique<hnswlib::HierarchicalNSW<float>>(
                        space.get(), rows.size(), 16, 200, seed + static_cast<uint32_t>(k));
                    for (size_t row : rows) h->addPoint(index.vectors[row].begin(), row);
                    h->setEf(64);
                    shards[k] = std::move(h);
                }
            });
    }
    void save(const std::string& path, size_t threads) const {
        namespace fs = std::filesystem;
        const std::string folder = path + ".hnsw";
        const std::string temporary = folder + ".tmp";
        if (fs::exists(folder) || fs::exists(temporary))
            throw std::runtime_error("HNSW directory already exists");
        fs::create_directory(temporary);
        try {
            std::atomic<size_t> next{0};
            parallel_blocks(std::min(threads, shards.size()), std::min(threads, shards.size()),
                [&](size_t, size_t, size_t) {
                    for (;;) {
                        size_t k = next.fetch_add(1);
                        if (k >= shards.size()) break;
                        if (shards[k]) shards[k]->saveIndex(
                            temporary + "/cell_" + std::to_string(k) + ".bin");
                    }
                });
            fs::rename(temporary, folder);
        } catch (...) {
            std::error_code ignored;
            fs::remove_all(temporary, ignored);
            throw;
        }
    }
    void load(const FlatIndex& index, const std::string& path, size_t threads,
              size_t ef_search = 64) {
        space = std::make_unique<hnswlib::InnerProductSpace>(index.vectors.front().size());
        shards.resize(index.cells.size());
        std::atomic<size_t> next{0};
        parallel_blocks(std::min(threads, shards.size()), std::min(threads, shards.size()),
            [&](size_t, size_t, size_t) {
                for (;;) {
                    size_t k = next.fetch_add(1);
                    if (k >= shards.size()) break;
                    if (index.cells[k].empty()) continue;
                    auto filename = path + ".hnsw/cell_" + std::to_string(k) + ".bin";
                    if (!std::filesystem::exists(filename))
                        throw std::runtime_error("HNSW graph missing: " + filename);
                    shards[k] = std::make_unique<hnswlib::HierarchicalNSW<float>>(space.get(), filename);
                    if (shards[k]->getCurrentElementCount() != index.cells[k].size())
                        throw std::runtime_error("HNSW graph row count mismatch");
                    shards[k]->setEf(ef_search);
                }
            });
    }
    std::vector<FlatIndex::Hit> search(const FlatIndex& index, Vector query,
                                       size_t top_k, size_t probes, size_t threads) const {
        if (!top_k || !probes || probes > index.centers.size() || query.size() != index.vectors.front().size())
            throw std::invalid_argument("invalid HNSW query");
        normalize(query);
        std::vector<FlatIndex::Hit> route;
        for (size_t k = 0; k < index.centers.size(); ++k)
            route.emplace_back(dot(query, index.centers[k]), k);
        if (route.size() > probes) {
            std::partial_sort(route.begin(), route.begin() + probes, route.end(), FlatIndex::better);
            route.resize(probes);
        } else std::sort(route.begin(), route.end(), FlatIndex::better);
        std::vector<std::vector<FlatIndex::Hit>> partial(probes);
        parallel_blocks(probes, std::min(threads, probes), [&](size_t, size_t first, size_t last) {
            for (size_t p = first; p < last; ++p) {
                auto* graph = shards[route[p].second].get();
                if (!graph) continue;
                auto heap = graph->searchKnn(query.data(), top_k);
                while (!heap.empty()) {
                    partial[p].emplace_back(1.0 - heap.top().first, heap.top().second);
                    heap.pop();
                }
            }
        });
        std::vector<FlatIndex::Hit> combined;
        for (const auto& hits : partial) combined.insert(combined.end(), hits.begin(), hits.end());
        if (combined.size() > top_k) {
            std::partial_sort(combined.begin(), combined.begin() + top_k, combined.end(), FlatIndex::better);
            combined.resize(top_k);
        } else std::sort(combined.begin(), combined.end(), FlatIndex::better);
        return combined;
    }
};
SearchFunction make_hnsw_searcher(const FlatIndex& index, const std::string& path,
                                   size_t threads, size_t ef) {
    auto registry = std::make_shared<HnswRegistry>();
    registry->load(index, path, threads, ef);
    return [registry, &index](Vector q, size_t k, size_t p, size_t t) {
        return registry->search(index, std::move(q), k, p, t);
    };
}
#endif

// Prevent concurrent pipeline processes from publishing to the same index path.
// The lock is a POSIX-atomic mkdir; stale locks after SIGKILL require removal.
class OutputReservation {
    std::string lock_path;
public:
    explicit OutputReservation(const std::string& output) : lock_path(output + ".lock") {
        if (!std::filesystem::create_directory(lock_path))
            throw std::runtime_error("output path is locked: " + lock_path);
    }
    ~OutputReservation() {
        std::error_code ignored;
        std::filesystem::remove(lock_path, ignored);
    }
    OutputReservation(const OutputReservation&) = delete;
    OutputReservation& operator=(const OutputReservation&) = delete;
};

int index_passages_cli(const std::string& input, const std::string& output, size_t clusters) {
    std::ifstream file(input);
    if (!file) throw std::runtime_error("cannot open embedded passages: " + input);
    OutputReservation reservation(output);
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".tmp") ||
        std::filesystem::exists(output + ".hnsw"))
        throw std::runtime_error("output already exists");

    FlatIndex index;
    Vector storage;
    Vector values(minilm_dimensions);
    std::string vector_line, passage;
    // A line of FP32 values followed by one UTF-8 source and passage line.
    while (std::getline(file, vector_line)) {
        std::istringstream row(vector_line);
        for (float& value : values) {
            if (!(row >> value) || !std::isfinite(value))
                throw std::runtime_error("passage vector requires 384 finite numbers");
        }
        row >> std::ws;
        if (!row.eof()) throw std::runtime_error("extra passage vector data");
        if (!std::getline(file, passage) || passage.empty())
            throw std::runtime_error("missing text after passage vector");
        storage.insert(storage.end(), values.begin(), values.end());
        index.texts.push_back(std::move(passage));
    }
    if (file.bad()) throw std::runtime_error("error reading embedded passages");
    if (index.texts.empty() || !clusters)
        throw std::invalid_argument("index-passages needs passages and a positive cluster count");
    clusters = std::min(clusters, index.texts.size());
    const size_t workers = std::max<size_t>(1, std::min<size_t>(4, std::thread::hardware_concurrency()));
    index.build(EmbeddingArena::take(std::move(storage), minilm_dimensions), clusters, workers);
    save_binary_index(index, output);
    std::cout << "Indexed " << index.texts.size() << " passages in " << clusters << " cells\n";
    return 0;
}

int pipeline_cli(int argc, char** argv) {
    const PipelineOptions c = parse_pipeline(argc, argv);
    using namespace std;
    const Tick start = SteadyClock::now();
    const bool real = !c.source.empty();
    DocumentManifest manifest;
    if (real) manifest = make_document_manifest(c.source, c.chunk_chars);
    const size_t docs = real ? manifest.documents.size() : c.documents;
    const size_t rows = real ? manifest.rows : c.documents * 5;
    const size_t dimension = real ? c.embedding_dim : 1024;
    if (rows && c.clusters > rows) throw std::invalid_argument("clusters exceed corpus size");
    if (!rows) {
        cout << "{\"backend\":\"" << c.backend
             << "\",\"documents\":0,\"vectors\":0,\"batches\":0,\"wall_seconds\":0}\n";
        return 0;
    }
    OutputReservation lock(c.output);
    if (filesystem::exists(c.output) || filesystem::exists(c.output + ".tmp") ||
        filesystem::exists(c.output + ".hnsw") || filesystem::exists(c.output + ".meta.json"))
        throw runtime_error("output already exists");
    EmbeddingArena arena(rows, Vector(dimension));
    vector<string> texts;
    if (c.store_text) texts.resize(rows);
    ThreadSafeQueue<vector<size_t>> ready(c.ready_capacity);
    RoutingResult routed;
    exception_ptr router_error;
    thread coordinator([&] {
        try { routed = route_stream(arena, ready, c); }
        catch (...) { router_error = current_exception(); ready.cancel(); }
    });
    double encode_seconds = 0.0;
    size_t batches = 0, encoded_rows = 0;
    vector<Chunk> pending;
    pending.reserve(128);
    IngestTelemetry telemetry;
#ifdef RAG_OLLAMA
    std::unique_ptr<OllamaEncoder> ollama_encoder;
    if (c.backend == "ollama") ollama_encoder = std::make_unique<OllamaEncoder>(
        c.ollama_url, c.embedding_model, c.embedding_dim, c.passage_prefix,
        static_cast<long>(c.ollama_timeout), c.ollama_request_batch);
#endif
    auto publish = [&]() {
        if (pending.empty()) return;
        Tick t0 = SteadyClock::now();
        if (c.backend == "cpu") {
            SyntheticCpuEncoder encoder(c.seed);
            encoder.encode(pending, arena);
        } else if (c.backend == "ollama") {
#ifdef RAG_OLLAMA
            ollama_encoder->encode(pending, arena);
#endif
        } else {
#ifdef RAG_CUDA
            static thread_local unique_ptr<StreamingCudaEncoder> encoder;
            if (!encoder) encoder = make_unique<StreamingCudaEncoder>(
                c.seed, c.precision, c.gpu_input == "random");
            encoder->encode(pending, arena);
#endif
        }
        encode_seconds += seconds_between(t0, SteadyClock::now());
        vector<size_t> ids;
        ids.reserve(pending.size());
        for (auto& chunk : pending) {
            ids.push_back(chunk.row_id);
            if (c.store_text) texts[chunk.row_id] = chunk.source + std::move(chunk.text);
        }
        encoded_rows += ids.size();
        ++batches;
        if (!ready.push(move(ids))) throw runtime_error("routing stage cancelled");
        pending.clear();
    };
    exception_ptr ingestion_error;
    try {
        auto receive = [&](Chunk&& chunk) {
            pending.push_back(move(chunk));
            if (pending.size() == 128) publish();
        };
        if (real) {
            ingest_documents(manifest, c.producers, c.queue_capacity, c.chunk_chars,
                             receive, [&] { publish(); }, &telemetry, c.verbose);
        } else {
            run(c.documents, c.producers, c.queue_capacity,
                c.inject_failure == 3 ? 0 : c.inject_failure,
                receive, [&] { publish(); }, &telemetry, c.verbose);
        }
        ready.close();
    } catch (...) {
        ingestion_error = current_exception();
        ready.cancel();
    }
    const Tick ingested = SteadyClock::now();
    coordinator.join();
    if (ingestion_error) {
        try { rethrow_exception(ingestion_error); }
        catch (const runtime_error& e) {
            if (router_error && string(e.what()) == "routing stage cancelled")
                rethrow_exception(router_error);
            throw;
        }
    }
    if (router_error) rethrow_exception(router_error);
    if (encoded_rows != rows || routed.mapped != rows ||
        batches != (rows + 127) / 128)
        throw runtime_error("pipeline cardinality mismatch");
    FlatIndex index;
    index.vectors = move(arena);
    index.centers = move(routed.centers);
    index.cells = move(routed.cells);
    index.texts = move(texts);
    verify_partition(index, c.router_threads);
    const Tick indexed = SteadyClock::now();
#ifdef RAG_HNSW
    unique_ptr<HnswRegistry> hnsw;
    if (c.index_backend == "hnsw") {
        hnsw = make_unique<HnswRegistry>();
        hnsw->build(index, c.router_threads, c.seed);
    }
#endif
    const Tick built = SteadyClock::now();
    save_binary_index(index, c.output);
#ifdef RAG_HNSW
    if (hnsw) {
        try { hnsw->save(c.output, c.router_threads); }
        catch (...) { std::error_code ignored; std::filesystem::remove(c.output, ignored); throw; }
    }
#endif
#ifdef RAG_OLLAMA
    if (real) {
        std::unique_ptr<json_object, decltype(&json_object_put)> meta(
            json_object_new_object(), &json_object_put);
        json_object_object_add(meta.get(), "schema_version", json_object_new_int(1));
        json_object_object_add(meta.get(), "embedding_model", json_object_new_string(c.embedding_model.c_str()));
        json_object_object_add(meta.get(), "embedding_dim", json_object_new_int64(static_cast<int64_t>(dimension)));
        json_object_object_add(meta.get(), "passage_prefix", json_object_new_string(c.passage_prefix.c_str()));
        json_object_object_add(meta.get(), "query_prefix", json_object_new_string(c.query_prefix.c_str()));
        json_object_object_add(meta.get(), "documents", json_object_new_int64(static_cast<int64_t>(docs)));
        json_object_object_add(meta.get(), "rows", json_object_new_int64(static_cast<int64_t>(rows)));
        json_object_object_add(meta.get(), "chunk_chars", json_object_new_int64(static_cast<int64_t>(c.chunk_chars)));
        const std::string temp_path = c.output + ".meta.json.tmp";
        try {
            { std::ofstream meta_file(temp_path, std::ios::binary);
              if (!meta_file) throw std::runtime_error("cannot create index metadata");
              meta_file << json_object_to_json_string_ext(meta.get(), JSON_C_TO_STRING_PRETTY) << '\n';
              if (!meta_file) throw std::runtime_error("cannot write index metadata"); }
            std::filesystem::rename(temp_path, c.output + ".meta.json");
        } catch (...) {
            std::error_code ignore;
            std::filesystem::remove(temp_path, ignore);
            std::filesystem::remove(c.output, ignore);
            std::filesystem::remove_all(c.output + ".hnsw", ignore);
            throw;
        }
    }
#endif
    const Tick finished = SteadyClock::now();
    size_t max_cell = 0, min_cell = rows, empty_cells = 0;
    for (const auto& cell : index.cells) {
        max_cell = max(max_cell, cell.size());
        min_cell = min(min_cell, cell.size());
        empty_cells += cell.empty();
    }
    const double wall = seconds_between(start, finished);
    cout << setprecision(7)
         << "{\"mode\":\"pipeline\",\"backend\":\"" << c.backend
         << "\",\"index_backend\":\"" << c.index_backend
         << "\",\"documents\":" << docs
         << ",\"vectors\":" << rows
         << ",\"embedding_dim\":" << dimension
         << ",\"batches\":" << batches
         << ",\"batch_fill\":" << double(encoded_rows) / (batches * 128)
         << ",\"cpu_workers\":" << c.producers
         << ",\"router_workers\":" << c.router_threads
         << ",\"bootstrap_rows\":" << routed.bootstrap_rows
         << ",\"embedding_seconds\":" << encode_seconds
#ifdef RAG_OLLAMA
         << ",\"ollama_requests\":" << (ollama_encoder ? ollama_encoder->requests() : 0)
#endif
         << ",\"ingestion_seconds\":" << seconds_between(start, ingested)
         << ",\"kmeans_seconds\":" << routed.training_seconds
         << ",\"routing_seconds\":" << routed.routing_seconds
         << ",\"finalize_seconds\":" << seconds_between(ingested, indexed)
         << ",\"hnsw_build_seconds\":" << seconds_between(indexed, built)
         << ",\"save_seconds\":" << seconds_between(built, finished)
         << ",\"wall_seconds\":" << wall
         << ",\"documents_per_sec\":" << docs / max(wall, 1e-9)
         << ",\"chunks_per_sec\":" << rows / max(wall, 1e-9)
         << ",\"producer_parse_cpu_seconds\":" << telemetry.parse_ns.load() * 1e-9
         << ",\"producer_enqueue_wait_cpu_seconds\":" << telemetry.enqueue_wait_ns.load() * 1e-9
         << ",\"ingest_queue_peak\":" << telemetry.peak_queue
         << ",\"ready_queue_peak\":" << ready.peak_size()
         << ",\"min_cell\":" << min_cell
         << ",\"max_cell\":" << max_cell
         << ",\"empty_cells\":" << empty_cells
         << ",\"index_bytes\":" << filesystem::file_size(c.output)
         << "}\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
            std::cout << "RAG ingestion engine (C++17)\n"
                << "  --mode pipeline --total-files 1000 --backend cpu|cuda --output index.bin\n"
                << "    --cpu-threads N --router-threads N --kmeans-threads N\n"
                << "    --queue-capacity N --ready-capacity N --clusters K --kmeans-iters N\n"
                << "    --kmeans-init kmeans++|random\n"
                << "    --bootstrap-rows N --seed N --store-text 0|1 --verbose 0|1\n"
                << "    --index-backend flat|hnsw --gpu-input hash|random --precision fp16|bf16\n"
                << "  --mode pipeline --source documents/ --backend ollama --output real.bin\n"
                << "    --embedding-model all-minilm:l6-v2 --embedding-dim 384 --chunk-chars 400\n"
                << "    --ollama-url http://127.0.0.1:11434 --ollama-timeout 300 --ollama-request-batch 16\n"
                << "    --passage-prefix TEXT --query-prefix TEXT (empty by default for MiniLM)\n"
                << "  --mode index-passages --input passages.txt --output corpus.bin --clusters K\n"
                << "  --mode query --index index.bin (--query-row N | --query-file path) --nprobe K --top-k N\n"
                << "    --ann flat|hnsw --ef-search N --show-text 0|1\n"
                << "  --mode inspect|retrieval-benchmark --index index.bin\n"
                << "  --mode self-test\n";
            return 0;
        }
        if (argc >= 3 && std::string(argv[1]) == "--mode" && std::string(argv[2]) == "pipeline")
            return pipeline_cli(argc, argv);
        if (argc >= 3 && std::string(argv[1]) == "--mode" && std::string(argv[2]) == "index-passages") {
            if (argc != 9 || std::string_view(argv[3]) != "--input" ||
                std::string_view(argv[5]) != "--output" || std::string_view(argv[7]) != "--clusters")
                throw std::invalid_argument("expected --input PATH --output PATH --clusters K");
            return index_passages_cli(argv[4], argv[6], parse_count(argv[8]));
        }
        if (argc == 5 && std::string(argv[1]) == "--mode" &&
            std::string(argv[2]) == "cpu-streaming" && std::string(argv[3]) == "--output")
            return streaming_cpu(argv[4]);
        if (argc >= 3 && std::string(argv[1]) == "--mode" &&
            (std::string(argv[2]) == "query" || std::string(argv[2]) == "retrieval-benchmark" || std::string(argv[2]) == "inspect"))
            return retrieval_cli(argc, argv);
        if ((argc == 5 || argc == 7) && std::string(argv[1]) == "--mode" &&
            std::string(argv[2]) == "gpu-demo" && std::string(argv[3]) == "--output") {
#ifdef RAG_CUDA
            size_t documents = 25;
            if (argc == 7) {
                if (std::string(argv[5]) != "--total-files")
                    throw std::invalid_argument("expected --total-files");
                documents = parse_count(argv[6]);
            }
            gpu_demo(argv[4], documents);
            return 0;
#else
            throw std::runtime_error("Build with -DRAG_ENABLE_CUDA=ON and CUDA LibTorch");
#endif
        }
        if (argc >= 3 && std::string(argv[1]) == "--mode" && std::string(argv[2]) == "cpu-ingest")
            return cpu_ingest(argc, argv);
        if (argc == 5 && std::string(argv[1]) == "--mode" &&
            std::string(argv[2]) == "cpu-demo" && std::string(argv[3]) == "--output") {
            std::vector<Vector> corpus(125, Vector(1024));
            run(25, 4, 1, 0, [&](const Chunk& chunk) {
                std::mt19937 random(static_cast<unsigned>(chunk.row_id));
                std::uniform_real_distribution<float> distribution(-1, 1);
                for (float& value : corpus[chunk.row_id]) value = distribution(random);
            });
            FlatIndex index;
            index.build(std::move(corpus), 8, 4);
            save_index(index, argv[4]);
            auto restored = load_index(argv[4]);
            if (restored.search(index.vectors[0], 10, 8, 4) !=
                index.search(index.vectors[0], 10, 8, 4))
                throw std::runtime_error("reload search mismatch");
            std::cout << "PASS CPU demo: 25 documents, 125 vectors, reload verified\n";
            return 0;
        }

        if (argc != 3 || std::string(argv[1]) != "--mode" ||
            std::string(argv[2]) != "self-test")
            throw std::invalid_argument("This milestone supports --mode self-test only");
        test_batches();
        std::cout << "PASS batch accumulation with capacity 1\n";
        test_index();
        std::cout << "PASS IVF-Flat full-probe, coverage, empty clusters and ties\n";
        size_t cases = 0;
        for (size_t n : {0, 1, 25, 1000})
            for (size_t p : {1, 4})
                for (size_t capacity : {1, 4096}) {
                    run(n, p, capacity);
                    ++cases;
                }
        for (int failure : {1, 2}) {
            bool caught = false;
            try { run(1000, 4, 1, failure); }
            catch (const std::runtime_error& e) {
                caught = std::string(e.what()).find("injected") == 0;
            }
            if (!caught) throw std::runtime_error("fault propagation failed");
            ++cases;
        }
        std::cout << "PASS " << cases << " CPU ingestion cases\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
