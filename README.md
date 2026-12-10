# VectorDB | HNSW Optimization & Local RAG

A C++17 vector search engine extending Hierarchical Navigable Small World
(HNSW) indexing with diversity-aware neighbor selection, configurable vector
dimensions, and tunable search parameters.

## Key Contributions

- Implemented the neighbor-selection heuristic from Algorithm 4 of the HNSW
  research paper for graph construction and edge pruning.
- Added configurable vector dimensionality through compile-time flags.
- Exposed efSearch through the REST API with input validation.
- Benchmarked simple and heuristic HNSW on Gaussian and clustered datasets.
- Evaluated recall-latency trade-offs across six efSearch values and two
  independent dataset seeds.

## Experimental Results

### 384-dimensional clustered vectors

Configuration:
- 20,000 indexed vectors per seed
- 32 synthetic clusters
- 200 held-out queries per seed
- Cosine distance
- M = 16, M0 = 32, efConstruction = 200
- Dataset seeds: 42 and 43

| efSearch | Baseline Recall@10 | Heuristic Recall@10 | Heuristic Mean Latency |
|----------|-------------------|---------------------|------------------------|
| 16 | 67.50% | 82.35% | 0.562 ms |
| 32 | 71.78% | 94.58% | 0.791 ms |
| 50 | 73.33% | 98.43% | 0.890 ms |
| 64 | 73.88% | 99.05% | 0.958 ms |
| 128 | 74.85% | 99.975% | 1.272 ms |
| 256 | 75.08% | 100.00% | 1.698 ms |

Results are averaged across both dataset seeds.

At efSearch = 64, heuristic neighbor selection improved mean Recall@10
by approximately 25.18 percentage points while maintaining sub-millisecond
mean server-side search latency.

### Recall-Latency Analysis

![Recall vs efSearch](figures/recall-vs-ef.png)

![Recall-Latency Trade-off](figures/recall-latency.png)

Both graphs report mean results across dataset seeds 42 and 43.
Raw benchmark logs are available in the [results](results/) directory.

### 16-dimensional clustered vectors

At 20,000 vectors, mean Recall@10 improved from 75.7% to a reported
100% across two dataset seeds.

On unclustered Gaussian vectors, both variants achieved approximately
99.7-99.8% Recall@10 at 20,000 vectors.

## System Architecture

```text
Client / Web UI
       |
    REST API
       |
    VectorDB
       |
       +-- Brute-force search
       +-- KD-Tree search
       +-- HNSW search
              |
              +-- Simple neighbor selection
              +-- Heuristic neighbor selection
```

The inherited local RAG pipeline uses Ollama for document embedding,
HNSW for semantic retrieval, and Llama 3.2 for answer generation.

## Build and Run

Requirements:
- C++17 compiler
- MSYS2 UCRT64 on Windows
- Python 3.8+
- Ollama (optional, for document retrieval and local RAG)

### Standard 16D demo

Run in MSYS2 UCRT64:

```bash
g++ -std=c++17 -O2 -pthread main.cpp -o vector-db.exe -lws2_32
./vector-db.exe
```

Open http://127.0.0.1:8080 in your browser.

### 384D baseline build

```bash
g++ -std=c++17 -O2 -pthread -DVECTOR_DB_DIMS=384 main.cpp -o vector-db-384-baseline.exe -lws2_32
./vector-db-384-baseline.exe
```

### 384D heuristic build

```bash
g++ -std=c++17 -O2 -pthread -DVECTOR_DB_DIMS=384 -DHNSW_USE_HEURISTIC main.cpp -o vector-db-384-heuristic.exe -lws2_32
./vector-db-384-heuristic.exe
```

Run one server at a time. Restart it before each benchmark.

## Reproduce Experiments

Run in PowerShell while the appropriate server is running:

```powershell
py -u benchmark_clustered.py
```

For the efSearch sweep, use a fresh 384D server:

```powershell
py -u benchmark_ef.py
```

Independent dataset validation:

```powershell
py -u benchmark_ef_seed43.py
```

Restart the server between every experiment.

## REST API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | /search | Nearest-neighbor retrieval |
| POST | /insert | Insert a vector |
| DELETE | /delete/:id | Remove a vector |
| GET | /stats | Database statistics |
| GET | /items | List vectors |
| GET | /benchmark | Compare search algorithms |
| GET | /hnsw-info | Inspect graph structure |

The /search endpoint accepts an optional ef parameter from 1 to 10000.
The default value is 50.

## Limitations

- All reported optimization results use synthetic datasets.
- Latencies measure server-side search and exclude HTTP overhead.
- Index construction time, peak memory and concurrent throughput remain
  unmeasured.
- The engine stores data in memory.
- Benchmark results depend on hardware and dataset distribution.
- Real embedding retrieval and end-to-end RAG quality require separate
  evaluation.

## References and Attribution

This project extends the existing implementation at:
https://github.com/bhavyam3hta/vector-search-engine

The original repository provides the C++ search engine, REST API,
browser interface and local RAG pipeline.

My contributions include heuristic neighbor selection, configurable
dimensions, efSearch tuning, and reproducible comparative experiments.

Research reference:

Malkov, Y. A. and Yashunin, D. A.
"Efficient and Robust Approximate Nearest Neighbor Search Using
Hierarchical Navigable Small World Graphs."
https://arxiv.org/abs/1603.09320

The upstream README identifies its license as MIT.

