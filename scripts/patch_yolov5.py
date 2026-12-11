"""Register the PhenoLite-ECA blocks in a YOLOv5 clone.

Usage:  python scripts/patch_yolov5.py /path/to/yolov5

Copies models/phenolite_modules.py and models/configs/*.yaml into the clone and edits models/yolo.py (idempotent):
  * adds the three classes to the models.common import list,
  * adds them to the sets of modules that parse_model() treats like C3,
  * makes the classes importable as models.common.<Class>: the trained checkpoints were pickled with the classes in
    models/common.py (the training log lists them as models.common.C3_PhenoLite etc.), so torch.load() looks for them there.
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CLASSES = "C3_PhenoLite, C3_ECA, C3_PhenoLiteECA"
ALL = "ECA, PhenoLiteBranch, C3_PhenoLite, C3_ECA, C3_PhenoLiteECA"
ALIAS = f"\n# --- PhenoLite-ECA: classes live in models/phenolite_modules.py; alias them here so that checkpoints pickled as models.common.* load\nfrom models.phenolite_modules import {ALL}  # noqa: E402,F401\n"


def main(yolo_dir):
    yolo = Path(yolo_dir)
    assert (yolo / "models" / "yolo.py").exists(), f"{yolo} is not a YOLOv5 clone"
    shutil.copy(HERE / "models" / "phenolite_modules.py", yolo / "models" / "phenolite_modules.py")
    for f in (HERE / "models" / "configs").glob("*.yaml"):
        shutil.copy(f, yolo / "models" / f.name)
    (yolo / "models" / "ablation").mkdir(exist_ok=True)
    for f in (HERE / "models" / "configs" / "ablation").glob("*.yaml"):
        shutil.copy(f, yolo / "models" / "ablation" / f.name)
    c = yolo / "models" / "common.py"
    cs = c.read_text()
    if "phenolite_modules" not in cs:
        c.write_text(cs.rstrip("\n") + "\n" + ALIAS)
    p = yolo / "models" / "yolo.py"
    s = p.read_text()
    if "C3_PhenoLite" not in s:
        # the classes are importable from models.common (alias added above), so add them to its import list
        s, n_imp = re.subn(r"^(    C3x,\n)", "\\1    C3_PhenoLite,\n    C3_ECA,\n    C3_PhenoLiteECA,\n", s, count=1, flags=re.M)
        s, n_set = re.subn(r"\bC3x\b(\s*,?\s*)\}", rf"C3x, {CLASSES}\1}}", s)
        assert n_imp == 1 and n_set >= 1, f"unexpected yolo.py layout (import={n_imp}, sets={n_set}); edit by hand"
        p.write_text(s)
    print("patched", p, "| occurrences of C3_PhenoLite:", p.read_text().count("C3_PhenoLite"), "| alias in common.py:", "phenolite_modules" in c.read_text())


if __name__ == "__main__":
    main(sys.argv[1])
