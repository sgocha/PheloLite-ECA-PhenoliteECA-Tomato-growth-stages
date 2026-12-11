"""Count images and boxes per class and split of a YOLO-format dataset (Table 1 of the paper).

Usage:  python scripts/count_dataset.py /path/to/dataset  [class names in order, default: flowering fruiting vegetative]
Expects  <root>/{train,valid,test}/{images,labels}.  Images without a label file or with an empty one count as background.
"""
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
names = sys.argv[2:] or ["flowering", "fruiting", "vegetative"]
IMG = {".jpg", ".jpeg", ".png", ".bmp"}
tot_i, tot_b = Counter(), Counter()
print(f"{'split':8s} {'images':>7s} {'background':>10s} " + " ".join(f"{n[:10]:>16s}" for n in names))
for split in ("train", "valid", "test"):
    imgs = [p for p in (root / split / "images").glob("*") if p.suffix.lower() in IMG]
    ci, cb, bg = Counter(), Counter(), 0
    for p in imgs:
        lab = root / split / "labels" / (p.stem + ".txt")
        cls = [int(float(l.split()[0])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        if not cls:
            bg += 1
        for c in set(cls):
            ci[c] += 1
        for c in cls:
            cb[c] += 1
    tot_i.update(ci), tot_b.update(cb)
    print(f"{split:8s} {len(imgs):7d} {bg:10d} " + " ".join(f"{ci[i]:7d} ({cb[i]:5d})" for i in range(len(names))))
print(f"{'total':8s} {'':7s} {'':10s} " + " ".join(f"{tot_i[i]:7d} ({tot_b[i]:5d})" for i in range(len(names))) + "   (images (boxes))")
