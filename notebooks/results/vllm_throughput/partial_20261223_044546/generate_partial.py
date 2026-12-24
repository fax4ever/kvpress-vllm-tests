"""Generate analysis outputs from partial throughput benchmark results.

Reads JSON and log files from completed runs in ../20261223_044546/ and
produces summary.csv and throughput.png. Only runs that have both a JSON
and a log file with a final throughput line are included.

KV cache usage charts are omitted: under concurrent load vLLM fills freed
slots with new requests, so peak savings are always near zero regardless
of compression. Notebook 16 (single-request latency) measures per-request
memory savings; this notebook measures the throughput gained from that
freed capacity.
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

source = Path(__file__).resolve().parent.parent / "20261223_044546"
output_dir = Path(__file__).resolve().parent
workload = ["input_tokens", "output_tokens"]

# --- Load all completed runs ---
rows = []
for json_path in sorted(source.glob("*.json")):
    log_path = json_path.with_suffix(".log")
    if not log_path.exists():
        continue

    data = json.loads(json_path.read_text())
    sizes, config = json_path.stem.split("_", 1)
    input_len, output_len = sizes.split("x")
    name, ratio = config.rsplit("_", 1)

    rate = re.search(r"([0-9.]+) output tokens/s", log_path.read_text())
    if not rate:
        continue

    rows.append({
        "input_tokens": int(input_len),
        "output_tokens": int(output_len),
        "algorithm": name,
        "ratio": float(ratio),
        "requests_s": data["requests_per_second"],
        "total_tokens_s": data["tokens_per_second"],
        "output_tokens_s": float(rate[1]),
    })

results = pd.DataFrame(rows)

# Throughput change relative to no_press baseline per workload
baseline = results[results.algorithm == "no_press"].set_index(workload)
baseline_join = results[workload].join(baseline, on=workload, validate="many_to_one")
results["throughput_change_pct"] = 100 * (
    results.output_tokens_s / baseline_join.output_tokens_s - 1
)
results.to_csv(output_dir / "summary.csv", index=False)
print(results.round(3).to_string(index=False))

# --- Throughput chart ---
compressed = results[results.algorithm != "no_press"].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, name in zip(axes, ["full_replacement", "filtering"]):
    subset = compressed[compressed.algorithm == name]
    for (inp, out), group in subset.groupby(workload):
        group = group.sort_values("ratio")
        label = f"{inp:,} / {out:,}"
        ax.plot(group.ratio, group.throughput_change_pct, "o-", label=label)
        for row in group.itertuples():
            ax.annotate(f"{row.throughput_change_pct:+.0f}%",
                        (row.ratio, row.throughput_change_pct),
                        xytext=(3, 6), textcoords="offset points", fontsize=8)
    ax.set_title(name.replace("_", " ").capitalize())
    ax.set_xlabel("Compression ratio")
    ax.axhline(0, color="gray", lw=0.7)
    ax.margins(0.15)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Output throughput change (%)")
axes[1].legend(title="Input / output tokens", bbox_to_anchor=(1, 1))
fig.tight_layout()
fig.savefig(output_dir / "throughput.png", dpi=160)
print(f"\nSaved: {output_dir / 'summary.csv'}")
print(f"Saved: {output_dir / 'throughput.png'}")
