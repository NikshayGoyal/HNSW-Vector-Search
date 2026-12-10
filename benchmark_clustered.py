import random

import benchmark as b


def main():
    b.BASE = "http://127.0.0.1:8080"
    stats = b.http_get(f"{b.BASE}/stats")
    b.DIMS = stats["dims"]
    expected_count = 20 if b.DIMS == 16 else 0
    if stats["count"] != expected_count:
        raise SystemExit(f"Expected {expected_count} starter vectors, found {stats['count']}. Restart the server first.")

    rng = random.Random(b.SEED)
    centers = [[rng.gauss(0, 1) for _ in range(b.DIMS)] for _ in range(32)]

    def clustered_vector():
        center = rng.choice(centers)
        return [round(rng.gauss(value, 0.35), 4) for value in center]

    b.rand_vec = clustered_vector
    print(f"clusters=32 noise_sd=0.35 dims={b.DIMS} seed={b.SEED} queries={b.QUERIES}")
    for size in b.SIZES:
        b.run_size(size)


if __name__ == "__main__":
    main()
