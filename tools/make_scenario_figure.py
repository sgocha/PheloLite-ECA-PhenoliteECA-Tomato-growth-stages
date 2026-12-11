"""Figure of representative images by growth stage and scene condition (Reviewer 1, comment 3).

Usage:
  python tools/make_scenario_figure.py scenario_figure.json scenario_figure.png [--boxes]

The JSON file is a grid chosen by hand, one image per cell, for example (see docs/scenario_figure_example.json):
  {"rows": ["vegetative", "flowering", "fruiting"],
   "cols": ["bright light", "dim light", "occlusion"],
   "images": {"vegetative": {"bright light": "/path/a.jpg", "dim light": "/path/b.jpg", "occlusion": "/path/c.jpg"}, ...}}
With --boxes the ground-truth boxes are drawn from the YOLO label file found by replacing "images" with "labels" in the path.
Images are shown at their stored aspect ratio (640 x 640 stretched images are shown as stored); no file names are printed.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

COL = {"flowering": "#d62728", "fruiting": "#e377c2", "vegetative": "#ff7f0e"}
ORDER = ["flowering", "fruiting", "vegetative"]


def main(cfg_path, out, boxes=False):
    cfg = json.load(open(cfg_path))
    rows, cols = cfg["rows"], cfg["cols"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.0 * len(cols), 3.0 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ax = axes[i][j]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            p = cfg["images"].get(r, {}).get(c)
            if not p:
                ax.axis("off"); continue
            im = Image.open(p).convert("RGB"); ax.imshow(im)
            if boxes:
                lp = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
                if lp.exists():
                    W, H = im.size
                    for l in lp.read_text().splitlines():
                        k, x, y, w, h = l.split()[:5]; k = int(float(k)); x, y, w, h = (float(v) for v in (x, y, w, h))
                        ax.add_patch(Rectangle(((x - w / 2) * W, (y - h / 2) * H), w * W, h * H, fill=False, lw=1.8, ec=COL[ORDER[k]]))
            if i == 0: ax.set_title(c, fontsize=11)
            if j == 0: ax.set_ylabel(r, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], "--boxes" in sys.argv)
