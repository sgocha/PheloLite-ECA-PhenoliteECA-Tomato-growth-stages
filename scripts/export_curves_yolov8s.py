# ======================================================================================================
# CELL A  -  plain YOLOv8s: export the raw P-R / P-confidence curves (test split, seeds 0-2)
# Run in the Colab session where the dataset cell has run (DATA = '/content/dataset/data_fixed.yaml').
# ======================================================================================================
import os, shutil, numpy as np
from ultralytics import YOLO

DATA = '/content/dataset/data_fixed.yaml'; assert os.path.exists(DATA), 'run the dataset cell first'
RUNS = '/content/drive/MyDrive/Frontier-Model/YOLOv8s-PhenoLite-ECA'            # folder with v8s_stock_s0..s2
EXPECT = (91.62, 92.27, 91.39)                                                    # test mAP@50 per seed (results/yolov8s_stock_test_per_seed.csv)
OUT = '/content/curves_v8s'; os.makedirs(OUT, exist_ok=True)

for s in (0, 1, 2):
    r = YOLO(f'{RUNS}/v8s_stock_s{s}/weights/best.pt').val(data=DATA, split='test', imgsz=640, batch=32,
                                                           plots=False, verbose=False)
    b = r.box; order = np.argsort(b.ap_class_index)          # rows in class-id order: 0 flowering, 1 fruiting, 2 vegetative
    names = [r.names[int(i)] for i in b.ap_class_index[order]]
    np.savez(f'{OUT}/curves_YOLOv8s_s{s}.npz', px=np.asarray(b.px), pr=np.asarray(b.prec_values)[order],
             p=np.asarray(b.p_curve)[order], ap50=np.asarray(b.ap50)[order], names=np.array(names), tag='YOLOv8s', seed=s)
    ok = abs(b.map50 * 100 - EXPECT[s]) < 0.05
    print(f'YOLOv8s seed {s}: test mAP@50 = {b.map50*100:.2f}   expected {EXPECT[s]}   {"OK" if ok else "<<< MISMATCH"}', names)

shutil.make_archive('/content/curves_yolov8s', 'zip', OUT)
from google.colab import files; files.download('/content/curves_yolov8s.zip')
