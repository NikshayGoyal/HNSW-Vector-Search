import random
import statistics
import benchmark as b

b.BASE = "http://127.0.0.1:8080"
stats = b.http_get(f"{b.BASE}/stats")

if stats["count"] != 0 or stats["dims"] != 384:
    raise SystemExit("Restart the 384D server first.")

b.DIMS = 384
rng = random.Random(43)
centers = [[rng.gauss(0, 1) for _ in range(b.DIMS)] for _ in range(32)]

def clustered_vector():
    center = rng.choice(centers)
    return [round(rng.gauss(v, 0.35), 4) for v in center]

b.rand_vec = clustered_vector

print("Building index with 20000 vectors...", flush=True)

for i in range(20000):
    b.insert(i)
    if (i + 1) % 5000 == 0:
        print(f"Indexed {i + 1}/20000", flush=True)

assert b.http_get(f"{b.BASE}/stats")["count"] == 20000

queries = [clustered_vector() for _ in range(210)]
truth = [
    {r["id"] for r in b.search(q, "bruteforce")["results"]}
    for q in queries
]

for ef in [16, 32, 50, 64, 128, 256]:
    recalls, times = [], []

    for i, q in enumerate(queries):
        qs = ",".join(map(str, q))
        result = b.http_get(
            f"{b.BASE}/search?v={qs}&k=10&metric=cosine&algo=hnsw&ef={ef}"
        )

        if i >= 10:
            found = {r["id"] for r in result["results"]}
            recalls.append(len(found & truth[i]) / 10)
            times.append(result["latencyUs"])

    print(f"efSearch={ef:<3} recall@10={statistics.mean(recalls):.4f} "
          f"mean_latency={statistics.mean(times):.1f}us", flush=True)

