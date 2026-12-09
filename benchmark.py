"""
Benchmark: HNSW vs brute-force on the VectorDB server.

Measures, for each dataset size:
  - recall@K : fraction of HNSW's top-K that also appear in brute-force's top-K
               (brute force is exact, so it is the ground truth)
  - speedup  : mean brute-force query time / mean HNSW query time

How to run:
  1. Compile and start the server:   g++ -std=c++17 -O2 main.cpp -o db && ./db
     (on Windows add -lws2_32)
  2. In another terminal:            python benchmark.py
  3. Restart the server before re-running, so old inserted vectors are cleared.

Notes for your resume / interview:
  - Queries are generated separately from the indexed vectors (held-out),
    so a query can never "find itself".
  - Times are the server's own search time in microseconds (latencyUs),
    so HTTP overhead is not included.
  - The demo database in this project uses 16-dimension vectors, so this
    benchmark uses 16-dim random vectors. Report the dimension honestly.
"""
import json
import platform
import random
import statistics
import time
import urllib.request

# ---------------- settings you can change ----------------
BASE = "http://localhost:8080"
SIZES = [500, 2000, 5000, 10000, 20000]   # dataset sizes to test (must be increasing)
QUERIES = 200               # number of held-out queries per size
WARMUP = 10                 # queries ignored before timing starts
K = 10                      # top-K for recall@K
METRIC = "cosine"           # cosine | euclidean | manhattan
DIMS = 16                   # must match DIMS in main.cpp
SEED = 42                   # fixed seed so results are repeatable
# ----------------------------------------------------------

rng = random.Random(SEED)


def rand_vec():
    return [round(rng.gauss(0, 1), 4) for _ in range(DIMS)]


def http_get(url):
    return json.loads(urllib.request.urlopen(url).read())


def insert(i):
    body = json.dumps({"metadata": f"bench{i}", "category": "bench",
                       "embedding": rand_vec()}).encode()
    req = urllib.request.Request(f"{BASE}/insert", body,
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req).read()


def search(q, algo):
    qs = ",".join(map(str, q))
    return http_get(f"{BASE}/search?v={qs}&k={K}&metric={METRIC}&algo={algo}")


def run_size(n):
    current = http_get(f"{BASE}/stats")["count"]
    for i in range(n - current):
        insert(current + i)

    queries = [rand_vec() for _ in range(WARMUP + QUERIES)]
    recalls, bf_times, hn_times = [], [], []

    for idx, q in enumerate(queries):
        bf = search(q, "bruteforce")
        hn = search(q, "hnsw")
        if idx < WARMUP:
            continue
        truth = {r["id"] for r in bf["results"]}
        found = {r["id"] for r in hn["results"]}
        recalls.append(len(truth & found) / K)
        bf_times.append(bf["latencyUs"])
        hn_times.append(hn["latencyUs"])

    mean_bf = statistics.mean(bf_times)
    mean_hn = statistics.mean(hn_times)
    print(f"n={n:<6} recall@{K}={statistics.mean(recalls):.3f}  "
          f"brute={mean_bf:7.1f}us  hnsw={mean_hn:7.1f}us  "
          f"speedup={mean_bf / mean_hn:.2f}x")


if __name__ == "__main__":
    print(f"metric={METRIC} dims={DIMS} queries={QUERIES} seed={SEED}")
    print(f"machine: {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    start = time.time()
    for size in SIZES:
        run_size(size)
    print(f"total time: {time.time() - start:.0f}s")
