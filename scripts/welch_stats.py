"""Mean, SD and Welch t-tests of the test mAP@50 values reported in Table 4 (results/test_map50_per_seed.csv)."""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

rows = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results" / "test_map50_per_seed.csv")))
d = {}
for r in rows:
    d.setdefault(r["model"], []).append(float(r["test_map50_percent"]))
for k, v in d.items():
    print(f"{k:22s} {np.mean(v):.1f} +- {np.std(v, ddof=1):.1f}   per seed {v}")
ref = d["PhenoLite-ECA"]
six = d["YOLOv5s"] + d["YOLOv5s (second set)"]
d["YOLOv5s, six runs"] = six
print("\nWelch t-test against PhenoLite-ECA")
for k in ("YOLOv5s", "Depth-matched", "YOLOv8s", "YOLOv5s, six runs", "YOLO26s"):
    t = stats.ttest_ind(ref, d[k], equal_var=False)
    print(f"  vs {k:20s} p = {t.pvalue:.2f}")

print("\nWelch t-test of YOLO26n (reported in the text of Section 3.1) against PhenoLite-ECA and YOLOv5s")
for k in ("PhenoLite-ECA", "YOLOv5s"):
    t = stats.ttest_ind(d["YOLO26n"], d[k], equal_var=False)
    print(f"  YOLO26n vs {k:14s} p = {t.pvalue:.2f}")

print("\nWelch t-test of YOLO26s against the other models")
for k in ("YOLOv5s", "YOLOv8s"):
    t = stats.ttest_ind(d["YOLO26s"], d[k], equal_var=False)
    print(f"  YOLO26s vs {k:10s} p = {t.pvalue:.3f}")
