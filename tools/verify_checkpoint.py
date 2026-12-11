"""Evaluate a trained PhenoLite-ECA checkpoint with the modules of this repository and compare with the logged values.

Run in Colab after patching a YOLOv5 clone (scripts/patch_yolov5.py):

    python tools/verify_checkpoint.py --yolov5 /content/yolov5 --seed 0 \
        --weights /content/drive/MyDrive/<runs>/full_gated_s0/weights/best.pt --data /content/dataset/data_fixed.yaml

Reference values (docs/expected_results_full_gated.csv):
    validation split (290 images), from the training log:  seed 0: mAP@50 93.1, mAP@50-95 55.5; seed 1: 93.8, 56.7; seed 2: 94.5, 56.1
    test split (144 images), Table 4:                       seed 0: mAP@50 89.4; seed 1: 92.3; seed 2: 91.8
The validation split is the more direct check: the training run itself scored best.pt on it with the original code.
"""
import argparse
import os
import re
import subprocess
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ROW = re.compile(r"^\s*all\s+(\d+)\s+(\d+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s*$")
EXPECT = {  # seed -> (valid mAP50, valid mAP50-95, test mAP50), in %
    0: (93.1, 55.5, 89.4),
    1: (93.8, 56.7, 92.3),
    2: (94.5, 56.1, 91.8),
}


def run_val(yolov5, weights, data, task):
    cmd = [sys.executable, "val.py", "--weights", weights, "--data", data, "--task", task, "--img", "640", "--batch", "32"]
    out = subprocess.run(cmd, cwd=yolov5, capture_output=True, text=True)
    text = ANSI.sub("", out.stdout + out.stderr)
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            return [float(m.group(i)) * 100 for i in (3, 4, 5, 6)]  # P, R, mAP50, mAP50-95
    raise RuntimeError(f"no 'all' row for task {task}:\n{text[-1500:]}")


def show_alphas(yolov5, weights):
    sys.path.insert(0, yolov5)
    from models.experimental import attempt_load

    m = attempt_load(weights, device="cpu", fuse=False)
    for i, mod in enumerate(m.model):
        if hasattr(mod, "alpha"):
            print(f"layer {i:2d} {type(mod).__name__:16s} alpha = {float(mod.alpha):+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolov5", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--tol", type=float, default=0.3, help="allowed difference in mAP@50 (percentage points)")
    a = ap.parse_args()
    ev50, ev5095, et50 = EXPECT[a.seed]
    show_alphas(a.yolov5, a.weights)
    ok = True
    for task, e50, e5095 in (("val", ev50, ev5095), ("test", et50, None)):
        p, r, m50, m5095 = run_val(a.yolov5, a.weights, a.data, task)
        good = abs(m50 - e50) <= a.tol
        ok &= good
        extra = f", mAP@50-95 {m5095:.1f} (log {e5095:.1f})" if e5095 else ""
        print(f"{task:5s} mAP@50 {m50:.1f} (expected {e50:.1f}){extra}   {'OK' if good else 'DIFFERENT'}")
    print("\nReproduced." if ok else "\nNot reproduced: the weights or the evaluation setup differ from the training run (the module structure itself is checked by tools/compare_graph.py).")
    sys.exit(0 if ok else 1)
