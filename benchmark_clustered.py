import random

import benchmark as b


def main():
    b.BASE = "http://127.0.0.1:8080"
    count = b.http_get(f"{b.BASE}/stats")["count"]
    if count != 20:
        raise SystemExit(f"Expected 20 starter vectors, found {count}. Restart the server first.")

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
