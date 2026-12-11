# PhenoLite-ECA: tomato growth-stage detection with a lightweight YOLOv5s variant

Code for *Phenology-Aware YOLOv5 Framework for Tomato Growth Stage Detection in Resource-Constrained Greenhouse
Environments under Environmental Variability* (S. Gocha, S. Nobukawa).

The repository contains the three modules (C3_PhenoLite, C3_ECA, C3_PhenoLiteECA), the model files, the Colab notebooks used
for training and evaluation, and the small scripts that produce the tables and curves. Images and trained weights are not included
(see "Data and weights").

## Contents

| Path | What it is |
|---|---|
| `models/phenolite_modules.py` | The three C3 variants and the ECA / PhenoLite building blocks (PyTorch) |
| `models/configs/phenolite_eca.yaml` | Proposed model: PhenoLite at P3, ECA at P4, PhenoLiteECA at P5; repeats n = 4, 4, 2 |
| `models/configs/depth_matched.yaml` | Same file with plain C3 blocks everywhere (the depth-matched baseline) |
| `scripts/patch_yolov5.py` | Copies the modules and configs into a YOLOv5 clone and registers the classes in `models/yolo.py` |
| `scripts/count_dataset.py` | Images and boxes per class and split (Table 1) |
| `scripts/welch_stats.py` | Mean, SD and Welch t-tests of the test mAP@50 per seed (`results/test_map50_per_seed.csv`) |
| `scripts/export_curves_*.py` | Export the precision-recall and precision-confidence curves used in Figure 3 (seed 0) |
| `tools/compare_graph.py` | Rebuilds the model, traces it like YOLOv5 and compares every operator with the graph logged by the training run (`docs/reference_graph_full_gated.pb`) |
| `tools/verify_checkpoint.py` | Evaluates a trained `best.pt` with these modules on the validation and test split and compares with the logged values |
| `tests/test_modules.py` | Parameter counts, identity at initialisation, gradient into alpha, state-dict keys |
| `notebooks/00_PhenoLite-ECA_3seeds_Colab.ipynb` | PhenoLite-ECA: 3 seeds, test evaluation, comparison with the runs of 12 Nov (reconstructed from the training logs, see below) |
| `notebooks/01_YOLOv5s_3seeds_Colab.ipynb` | YOLOv5s baseline: 3 seeds, test evaluation, mean and SD |
| `notebooks/02_ablation_modules_3seeds_Colab.ipynb` | Module ablation, 3 seeds per configuration (Table 7) |
| `notebooks/03_YOLOv8s_control_Colab.ipynb` | YOLOv8s runs. Only the unmodified YOLOv8s control is reported in the paper |
| `notebooks/04_YOLO26s_3seeds_Colab.ipynb` | YOLO26 (Ultralytics 8.4.226): 3 seeds, test evaluation. Only YOLO26s is reported; the YOLO26n runs are not used |
| `notebooks/05_DepthMatched_3seeds_Colab.ipynb` | Depth-matched baseline (plain C3 blocks): 3 seeds, test evaluation with per-class AP |
| `results/` | Per-seed test results: `test_map50_per_seed.csv` (Table 4), `depth_matched_test_metrics.csv`, `yolov8s_stock_test_per_seed.csv`, `YOLO26_individual_test_results.csv` |
| `docs/model_summary_PhenoLite-ECA.txt` | Layer table printed by the YOLOv5 training script |
| `docs/reference_graph_full_gated.pb` | Model graph logged by YOLOv5 in the run `full_gated_s0` (same for seeds 1 and 2) |
| `docs/expected_results_full_gated.csv` | Validation (training log) and test (Table 4) values of the three runs, used by `tools/verify_checkpoint.py` |

## Quick start

```bash
git clone https://github.com/ultralytics/yolov5 && cd yolov5      # the paper used v7.0-570-gcb2f17fd
pip install -r requirements.txt
python /path/to/phenolite-eca/scripts/patch_yolov5.py .
python train.py --cfg models/phenolite_eca.yaml --weights yolov5s.pt --data data.yaml \
       --hyp data/hyps/hyp.scratch-low.yaml --img 640 --batch 32 --epochs 50 --seed 0
```

`notebooks/00_PhenoLite-ECA_3seeds_Colab.ipynb` does this for the three seeds and evaluates them.

`data.yaml` lists `train/images`, `valid/images`, `test/images` and the classes `0: flowering, 1: fruiting, 2: vegetative`.
Only layers whose shapes match `yolov5s.pt` are initialised from it; the other layers start from random weights.
Training settings used for every model: 50 epochs, batch size 32, image size 640, seeds 0, 1 and 2, best checkpoint by validation
fitness, one evaluation on the test split (144 images).

## What was checked

Building `phenolite_eca.yaml` with this code reproduces the training log: 6,664,852 parameters before fusing, 6,655,988 after fusing, about
14.2 GFLOPs (fused, 640 x 640), and 75,905 / 296,453 / 1,188,358 parameters in layers 4, 6 and 8 (plain C3 blocks have 74,496 / 296,448 /
1,182,720). The modules therefore add 1,409 + 5 + 5,638 = 7,052 parameters. `scripts/welch_stats.py` reproduces the p-values of Section 3
(PhenoLite-ECA against YOLOv5s, depth-matched, YOLOv8s and the six YOLOv5s runs: 0.56, 0.34, 0.58, 0.46; YOLO26s against PhenoLite-ECA
and YOLOv5s: 0.07, 0.01). YOLO26s against YOLOv8s gives p = 0.0054 from the unrounded per-seed values in `results/`. The depth-matched notebook
gives 89.9 +- 1.4 % test mAP@50 (per seed 90.4, 88.3, 90.9) and the YOLO26s results file gives 94.1 +- 0.5 %, both as in Table 4.

## Where the module code comes from, and how it was checked

The original training notebook of the three PhenoLite-ECA runs (`full_gated_s0-2`, 12 Nov 2026) was not kept. `models/phenolite_modules.py` was therefore
rebuilt from the model graph that YOLOv5 writes to TensorBoard at the start of every run (`events.out.tfevents.*` in the run folders; the seed-0 graph is
`docs/reference_graph_full_gated.pb`). For layers 4, 6 and 8 the graph gives the module names, the order of the operations and their constants. With Z the output of the
ordinary C3 block:

| Layer | Class | Forward pass | Added parameters |
|---|---|---|---|
| 4 (P3) | `C3_PhenoLite` | `Y = Z + alpha * f(Z)`, `f = SiLU(BN(DWConv3x3(Z)))` | 1,409 (dw 9C, BN 2C, alpha) |
| 6 (P4) | `C3_ECA` | `Y = Z * sigmoid(Conv1d_5(GAP(Z)))` (no alpha, no residual) | 5 |
| 8 (P5) | `C3_PhenoLiteECA` | `Y = Z + alpha * ECA(f(Z))` (Eq. 10 of the paper) | 5,638 (dw 9C, BN 2C, alpha, 5) |

`alpha` is a parameter of the block (`model.4.alpha`, `model.8.alpha`), the branch is `spatial` (`dw`, `bn`), the attention is `eca` (`pool`, `conv`). Constants
from the graph: depthwise convolution 3 x 3, padding 1, groups = C, no bias; ECA convolution kernel 5, padding 2, no bias; BN eps 1e-3, momentum 0.03.

Checks that were run:

* `tools/compare_graph.py`: all 25 layers of the rebuilt model are identical to the logged graph (operator, constants, parameter paths and inputs, recursively), for
  the graphs of seeds 0, 1 and 2. Changing the model in any of several ways (ECA after the residual at P5, a residual ECA at P4, ECA applied to Z instead of
  f(Z), an extra gate) makes the affected layers differ.
* Parameters 6,664,852 / 6,655,988 (fused) and 14.2 GFLOPs as in the log; `Transferred 306/329 items from yolov5s.pt` as in the log; `tests/test_modules.py` passes.
* Checkpoints pickled with the classes in `models.common` (as in the training run) load after `scripts/patch_yolov5.py`.

What the graph cannot show: weight values, the initial value of alpha (0, as in the paper) and the accuracy. The last one is checked on a trained checkpoint with

```bash
python tools/verify_checkpoint.py --yolov5 /content/yolov5 --seed 0 \
    --weights <full_gated_s0/weights/best.pt> --data <data_fixed.yaml>
```

which expects mAP@50 of 93.1 % on the validation split (from the training log) and 89.4 % on the test split (Table 4) for seed 0.

Consequences for the statements in the paper: PhenoLite (P3) and PhenoLiteECA (P5) are exact identities at initialisation (alpha = 0); the ECA block at P4 is not, because
the sigmoid gate rescales the features from the first step.

## Not included

* Exploratory models that are not in the paper (PhenoGhost, PhenoLite-MCE, PhenoLite5, PhenoMorph and others).
* The original training notebook of the three PhenoLite-ECA seeds (runs `full_gated_s0-2`): not kept. `notebooks/00_PhenoLite-ECA_3seeds_Colab.ipynb` is rebuilt from the
  run logs and the logged graph; the weights themselves are not included.
* Notebook 02 (ablation, Table 7) defines its own module version (`models/pheno_eca.py`: `PhenoAttn`, `C3_Pheno`, `C3_PhenoECA` with the ECA after the residual) and uses
  the "thesis" recipe, so it is not the code of `models/phenolite_modules.py`.

## Training differences between the compared models

* YOLOv5s, the depth-matched baseline and PhenoLite-ECA: YOLOv5s framework defaults (`hyp.scratch-low.yaml`, SGD), 50 epochs, batch 32, image size 640,
  seeds 0, 1, 2, initialised from `yolov5s.pt`. Notebooks 01, 05 print `Tesla T4`, CUDA 13.0, Python 3.13.16, PyTorch 2.14.1.
* YOLOv8s control (notebook 03): Ultralytics defaults with `patience=15` and `optimizer='auto'`; the notebook's remark that its recipe equals the YOLO26s recipe does not hold
  (YOLO26s uses the reduced augmentation set below).
* YOLO26s (notebook 04): Ultralytics 8.4.226 with `patience=15`, `multi_scale=0.25` and a reduced augmentation set (`mosaic=0.6`, `mixup=0.05`,
  `scale=0.35`, `translate=0.06`, `degrees=2`, `hsv_s=0.5`, `hsv_v=0.35`), `optimizer='auto'`. The log of these runs printed `NVIDIA A100-SXM4-80GB`.
  The setting differs from the YOLOv5s-family runs, so the YOLO26s numbers are not from an identical recipe.

## Data and weights

The Bhutanese greenhouse images are not public at present. The public fruiting images come from the Tomato Maturity Detection and Quality
Grading Dataset (Khatun et al., 2023, CC BY 4.0, https://doi.org/10.17632/s42kpg8h37.1). Dataset composition (images and boxes per class and
split) is in Table 1 of the paper; `scripts/count_dataset.py` reproduces it from the label files. Trained weights are available from the corresponding
author on request.

## Licence

The modules patch YOLOv5 (Ultralytics, AGPL-3.0), so this repository is released under the GNU AGPL-3.0 (file `LICENSE`).

## Citation

Add the final reference once the article is published.
