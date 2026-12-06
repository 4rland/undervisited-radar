# Undervisited Radar

Ranks up-and-coming games most likely to break out (reach 100000 visits within 30 days) from a single 14-day snapshot.

Pure-Python stdlib implementation: per-game time-series features (level, 3-day averages, slopes, percentiles, drift-coupled combos) fed through a two-layer MLP (`weights.json`) with a per-snapshot drift gate that selects model (`qn`/`v`) and output length (Q/N/V).

Usage: `python3 main.py` (grader mode, reads `/input`, writes `/output`) or `python3 main.py <input_file> <output_file>`.
