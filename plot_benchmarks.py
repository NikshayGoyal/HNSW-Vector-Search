from pathlib import Path
import re
import matplotlib.pyplot as plt

results = Path("results")
output = Path("figures")
output.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 11})

for variant, color in [("baseline", "#64748b"), ("heuristic", "#2563eb")]:
    runs = []

    for suffix in ["", "-seed43"]:
        path = results / f"ef-search-384-{variant}{suffix}.txt"
        data = re.findall(
            r"efSearch=(\d+)\s+recall@10=([\d.]+)\s+mean_latency=([\d.]+)us",
            path.read_text(encoding="utf-16")
            if path.read_bytes().startswith(b"\xff\xfe")
            else path.read_text(encoding="utf-8-sig")
        )
        runs.append([(int(e), float(r), float(t)) for e,r,t in data])

    assert len(runs[0]) == len(runs[1]) == 6

    ef = [a[0] for a in runs[0]]
    recall = [(a[1]+b[1])*50 for a,b in zip(*runs)]
    latency = [(a[2]+b[2])/2000 for a,b in zip(*runs)]

    plt.figure(1, figsize=(8, 5))
    plt.plot(ef, recall, "o-", color=color, label=variant.title(), linewidth=2)

    plt.figure(2, figsize=(8, 5))
    plt.plot(latency, recall, "o-", color=color, label=variant.title(), linewidth=2)

for number, xlabel, title, filename in [
    (1, "efSearch", "HNSW Recall vs efSearch", "recall-vs-ef.png"),
    (2, "Mean Search Latency (ms)", "HNSW Recall-Latency Trade-off", "recall-latency.png")
]:
    plt.figure(number)
    plt.xlabel(xlabel)
    plt.ylabel("Recall@10 (%)")
    plt.title(title + "\n20K vectors | 384D | Two dataset seeds")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / filename, dpi=220)
    plt.close()

print("Both benchmark graphs generated successfully.")
