"""Count source images by split, class and image source (own or public), for Table 1 / Table 2 of the paper.

Usage
-----
1. See how the file names group:
     python tools/count_by_source.py /path/to/dataset --list-patterns
   prints the most common file-name patterns (digits replaced by #) with the number of source images in each, so that the
   pattern of the public images (or of the own images) can be recognised.
2. Count with a regular expression that matches the file name (without extension and without the Roboflow suffix) of the
   OWN images, for example the camera's name pattern:
     python tools/count_by_source.py /path/to/dataset --own-regex "^IMG_\\d+"
   or give a CSV with the columns  name,source  (name = source-image name, source = own | public):
     python tools/count_by_source.py /path/to/dataset --sources-csv sources.csv

Expects <root>/{train,valid,test}/{images,labels}. Augmented copies made by Roboflow (".rf.<hash>") are collapsed to their
source image, so that "source images" are counted once; the number of images after augmentation is also printed.
Writes counts_by_source.csv next to the dataset (or --out).
"""
import argparse, csv, re
from collections import Counter, defaultdict
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".bmp"}
NAMES = ["flowering", "fruiting", "vegetative"]


def base_name(stem):
    """Name of the source image: drop Roboflow's '_jpg.rf.<hash>' / '.rf.<hash>' suffix."""
    s = re.split(r"\.rf\.", stem)[0]
    s = re.sub(r"_(jpg|jpeg|png|JPG|JPEG|PNG)$", "", s)
    return s


def pattern(name):
    return re.sub(r"\d+", "#", name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--list-patterns", action="store_true")
    ap.add_argument("--own-regex", default=None, help="regex matching the source-image name of OWN images")
    ap.add_argument("--sources-csv", default=None, help="CSV with columns name,source (own|public)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []   # (split, base, class, n_aug_copies, n_boxes)
    for split in ("train", "valid", "test"):
        per = defaultdict(lambda: [0, Counter()])    # base -> [copies, class->boxes]
        for p in sorted((root / split / "images").glob("*")):
            if p.suffix.lower() not in IMG:
                continue
            lab = root / split / "labels" / (p.stem + ".txt")
            cls = [int(float(l.split()[0])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            b = base_name(p.stem)
            per[b][0] += 1
            per[b][1].update(cls)
        for b, (copies, cb) in per.items():
            c = max(cb, key=cb.get) if cb else -1       # one class per image (precedence rule)
            rows.append((split, b, c, copies, sum(cb.values())))
    if a.list_patterns:
        pc = Counter(pattern(b) for _, b, *_ in rows)
        print("most common name patterns (digits -> #), number of source images:")
        for pat, n in pc.most_common(40):
            print(f"{n:6d}  {pat}")
        return
    if a.sources_csv:
        smap = {r["name"]: r["source"].strip().lower() for r in csv.DictReader(open(a.sources_csv))}
        src = lambda b: smap.get(b, "unknown")
    elif a.own_regex:
        rx = re.compile(a.own_regex)
        src = lambda b: "own" if rx.search(b) else "public"
    else:
        raise SystemExit("give --own-regex or --sources-csv (or use --list-patterns first)")
    tab = Counter(); aug = Counter(); boxes = Counter()
    for split, b, c, copies, nb in rows:
        k = (split, src(b), c)
        tab[k] += 1; aug[k] += copies; boxes[k] += nb
    out = Path(a.out) if a.out else root / "counts_by_source.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "source", "class", "source_images", "images_after_augmentation", "boxes"])
        for k in sorted(tab):
            cname = NAMES[k[2]] if k[2] >= 0 else "background"
            w.writerow([k[0], k[1], cname, tab[k], aug[k], boxes[k]])
    sources = sorted({k[1] for k in tab})
    print(f"{'split':8s} {'class':11s} " + " ".join(f"{s:>9s}" for s in sources) + "   (source images)")
    for split in ("train", "valid", "test", "all"):
        for c in [0, 1, 2, -1]:
            vals = [sum(v for k, v in tab.items() if (split == "all" or k[0] == split) and k[1] == s and k[2] == c) for s in sources]
            if any(vals):
                print(f"{split:8s} {(NAMES[c] if c >= 0 else 'background'):11s} " + " ".join(f"{v:9d}" for v in vals))
    print("\ntotal source images per source:", {s: sum(v for k, v in tab.items() if k[1] == s) for s in sources})
    print("written:", out)


if __name__ == "__main__":
    main()
