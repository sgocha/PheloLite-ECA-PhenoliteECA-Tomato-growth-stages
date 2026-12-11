# ======================================================================================================
# CELL B  -  YOLOv5s and PhenoLite-ECA: export the raw P-R / P-confidence curves (test split, seeds 0-2)
# Run in the Colab session that has the YOLOv5 repository WITH the PhenoLite modules (scripts/patch_yolov5.py), from its folder:
#   %cd /content/yolov5
# ======================================================================================================
import os, sys, glob, yaml, shutil, numpy as np
sys.path.insert(0, os.getcwd())
import val as yv5                                   # YOLOv5's val.py
import utils.metrics as M

DATA_YAML = '/content/data.yaml'                    # YOLOv5 data yaml with a test: entry (as in the training log)
SEEDS     = (0, 1, 2)
SEARCH    = '/content/drive/MyDrive'                # run folders are searched below this folder
RUNS      = {'YOLOv5s': 'v5s_stock_s{seed}', 'PhenoLite-ECA': 'full_gated_s{seed}'}
EXPECT    = {'YOLOv5s': (91.1, 92.3, 92.0), 'PhenoLite-ECA': (89.4, 92.3, 91.8)}   # test mAP@50 in Table 4, per seed
OVERRIDE  = {}      # if the search finds several/zero checkpoints: {('YOLOv5s', 0): '/content/drive/.../best.pt', ...}
OUT       = '/content/curves'                       # npz files + curves.zip are written here
os.makedirs(OUT, exist_ok=True)

# --- capture the raw curve arrays that val.py would only draw ---------------------------------------
cap = {}
def _pr(px, py, ap, save_dir=None, names=(), *a, **k):
    cap['px'] = np.asarray(px); cap['pr'] = np.stack(py, 0); cap['ap50'] = np.asarray(ap)[:, 0]
def _mc(px, py, save_dir=None, names=(), xlabel='Confidence', ylabel='Metric', *a, **k):
    if ylabel == 'Precision': cap['p'] = np.asarray(py)
M.plot_pr_curve, M.plot_mc_curve = _pr, _mc

d = yaml.safe_load(open(DATA_YAML)); names = d['names']
names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
print('class names (label ids 0,1,2):', names)

def find_best(tag, seed):
    if (tag, seed) in OVERRIDE: return OVERRIDE[(tag, seed)]
    pat = RUNS[tag].format(seed=seed)
    hits = sorted(glob.glob(f'{SEARCH}/**/{pat}/weights/best.pt', recursive=True))
    if len(hits) != 1:
        raise SystemExit(f'{tag} seed {seed}: found {len(hits)} checkpoints {hits}. Put the right path in OVERRIDE[({tag!r}, {seed})].')
    return hits[0]

for tag in RUNS:
    for s in SEEDS:
        w = find_best(tag, s); cap.clear()
        res = yv5.run(data=DATA_YAML, weights=w, batch_size=32, imgsz=640, task='test', plots=True,
                      project='/content/curve_tmp', name=f'{tag}_s{s}', exist_ok=True, verbose=False, save_json=False)
        assert {'px', 'pr', 'p'} <= set(cap), 'curves not captured: is this the YOLOv5 repo whose val.py you used for testing?'
        map50 = res[0][2] * 100
        ok = abs(map50 - EXPECT[tag][s]) < 0.15
        print(f'{tag} seed {s}: test mAP@50 = {map50:.2f}   table = {EXPECT[tag][s]}   {"OK" if ok else "<<< MISMATCH: wrong checkpoint?"}   {w}')
        np.savez(f'{OUT}/curves_{tag}_s{s}.npz', px=cap['px'], pr=cap['pr'], p=cap['p'], ap50=cap['ap50'],
                 names=np.array(names), tag=tag, seed=s)

shutil.make_archive('/content/curves_yolov5_family', 'zip', OUT)
from google.colab import files; files.download('/content/curves_yolov5_family.zip')
