"""Aggregate raw experiment rows into mean and sample standard-deviation CSVs."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    groups = defaultdict(list)
    with open(args.input, newline="") as stream:
        for row in csv.DictReader(stream):
            groups[(row["policy"], row["pool_blocks"], row["pool_fraction_unique_blocks"])].append(row)
    fields = ["policy", "pool_blocks", "pool_fraction_unique_blocks", "repeats", "ttft_mean_ms_mean", "ttft_mean_ms_std", "ttft_p50_ms_mean", "ttft_p95_ms_mean", "mean_prefix_blocks_hit_mean", "mean_prefix_blocks_hit_std", "mean_prefill_tokens_skipped_mean", "mean_prefill_tokens_skipped_std", "timing_source"]
    with open(args.output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for (policy, blocks, fraction), rows in sorted(groups.items(), key=lambda item: (int(item[0][1]), item[0][0])):
            mean = lambda name: statistics.fmean(float(row[name]) for row in rows)
            std = lambda name: statistics.stdev(float(row[name]) for row in rows) if len(rows) > 1 else 0.0
            writer.writerow({"policy": policy, "pool_blocks": blocks, "pool_fraction_unique_blocks": fraction, "repeats": len(rows), "ttft_mean_ms_mean": mean("ttft_mean_ms"), "ttft_mean_ms_std": std("ttft_mean_ms"), "ttft_p50_ms_mean": mean("ttft_p50_ms"), "ttft_p95_ms_mean": mean("ttft_p95_ms"), "mean_prefix_blocks_hit_mean": mean("mean_prefix_blocks_hit"), "mean_prefix_blocks_hit_std": std("mean_prefix_blocks_hit"), "mean_prefill_tokens_skipped_mean": mean("mean_prefill_tokens_skipped"), "mean_prefill_tokens_skipped_std": std("mean_prefill_tokens_skipped"), "timing_source": rows[0]["timing_source"]})


if __name__ == "__main__":
    main()
