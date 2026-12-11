#!/usr/bin/env python3
"""Latency, throughput and peak-memory benchmark for the models of the paper.

Models (default): YOLOv5s, PhenoLite-ECA (proposed), YOLOv8s, YOLO26s.
Optional: the depth-matched baseline (plain C3 everywhere).

What is measured (all at 640x640 input, FP32 unless --half is given):
  * latency of one forward pass at batch size 1  (median, mean, SD, p95, in ms)
  * throughput at batch sizes 1, 8 and 32 (images per second, from the median batch time)
  * peak memory: GPU = torch.cuda.max_memory_allocated; CPU = peak resident set size of
    the worker process (each model runs in its own process so values do not mix)
  * optionally forward + non-maximum suppression on real images (--images DIR)
Every model is fused (Conv+BN) before timing, as for the parameter and GFLOP counts in the paper.

Same protocol for every model: random 640x640 input, 30 warm-up passes, 200 timed passes
(GPU: CUDA events with synchronisation; CPU: perf_counter), no_grad, eval mode.

Usage (patched YOLOv5 clone in ./yolov5, Ultralytics installed with `pip install ultralytics`):

  python tools/benchmark_latency.py \\
      --yolov5-repo ./yolov5 \\
      --model "YOLOv5s=v5:/path/YOLOv5s_s0/weights/best.pt" \\
      --model "PhenoLite-ECA=v5:/path/full_gated_s0/weights/best.pt" \\
      --model "YOLOv8s=ul:/path/yolov8s_s0/weights/best.pt" \\
      --model "YOLO26s=ul:/path/yolo26s_s0/weights/best.pt" \\
      --devices cuda cpu --out bench_t4

Weights are optional for speed: speed does not depend on the trained values. Without a weights
file use a model definition instead (random weights):
      v5cfg:models/yolov5s.yaml   v5cfg:models/phenolite_eca.yaml   ul:yolov8s.yaml   ul:yolo26s.yaml

On a Raspberry Pi (no CUDA, PyTorch is heavy) export once on any machine and time ONNX Runtime:
      --backend onnx --devices cpu            (needs: pip install onnx onnxruntime)

Outputs: <out>.csv (one row per model x device x batch), <out>.json (environment + raw
summary) and <out>_table.tex (a LaTeX table for the paper).
"""
import argparse, json, os, platform, resource, statistics, subprocess, sys, tempfile, time
from pathlib import Path

IMG = 640


# ----------------------------------------------------------------------------- model loading
def load_model(kind, ref, yolov5_repo):
    """Return a fused, eval-mode FP32 torch module that maps (B,3,640,640) -> raw predictions."""
    import torch
    if kind in ("v5", "v5cfg"):
        sys.path.insert(0, str(Path(yolov5_repo).resolve()))
        os.chdir(Path(yolov5_repo).resolve())
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        if kind == "v5":
            ck = torch.load(ref, map_location="cpu", weights_only=False)
            m = (ck.get("ema") or ck["model"]).float()
        else:
            from models.yolo import Model
            m = Model(ref, ch=3, nc=3)
        m = m.fuse().eval() if hasattr(m, "fuse") else m.eval()
        return m, ("v5",)
    if kind == "ul":
        from ultralytics import YOLO
        y = YOLO(ref)
        m = y.model.float()
        try:
            m = m.fuse()
        except Exception:
            pass
        return m.eval(), ("ul", y)
    raise SystemExit(f"unknown model kind {kind!r}")


def nms(kind_info, out):
    """Post-processing used only with --images (forward + NMS)."""
    import torch
    if kind_info[0] == "v5":
        from utils.general import non_max_suppression
        return non_max_suppression(out[0] if isinstance(out, (list, tuple)) else out, 0.25, 0.45)
    try:
        from ultralytics.utils.nms import non_max_suppression as ul_nms   # Ultralytics >= 8.4
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression as ul_nms   # older versions
    o = out[0] if isinstance(out, (list, tuple)) else out
    if isinstance(o, dict):          # one2many/one2one dict (training-style output)
        o = o.get("one2one", next(iter(o.values())))
    if o.ndim == 3 and o.shape[-1] == 6:   # end-to-end head (YOLO26): already NMS-free
        return o
    return ul_nms(o, 0.25, 0.45)


# ----------------------------------------------------------------------------- worker
def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 / 1024 if sys.platform == "darwin" else r / 1024


def worker(a):
    import numpy as np, torch
    kind, ref = a.spec.split(":", 1)
    dev = a.device
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    model, info = load_model(kind, ref, a.yolov5_repo)
    res = []
    base_rss = rss_mb()
    batches = [int(b) for b in a.batches.split(",")]

    if a.backend == "onnx":
        import onnxruntime as ort
        onnx_path = Path(tempfile.mkdtemp()) / "m.onnx"
        kw = dict(opset_version=12, input_names=["images"], output_names=["out"],
                  dynamic_axes={"images": {0: "b"}})
        try:
            torch.onnx.export(model, torch.zeros(1, 3, IMG, IMG), str(onnx_path), dynamo=False, **kw)
        except TypeError:                                   # older torch has no dynamo argument
            torch.onnx.export(model, torch.zeros(1, 3, IMG, IMG), str(onnx_path), **kw)
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        run = lambda x: sess.run(None, {"images": x.numpy()})
        make = lambda b: torch.rand(b, 3, IMG, IMG)
        sync = lambda: None
        timer = time.perf_counter
        cuda = False
    else:
        cuda = dev == "cuda"
        model = model.to(dev)
        if a.half and cuda:
            model = model.half()
        dt = torch.half if (a.half and cuda) else torch.float32
        make = lambda b: torch.rand(b, 3, IMG, IMG, device=dev, dtype=dt)
        run = lambda x: model(x)
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        timer = time.perf_counter
        if cuda:
            torch.cuda.reset_peak_memory_stats()

    def bench(b):
        if cuda and a.backend == "torch":
            torch.cuda.reset_peak_memory_stats()            # peak memory of this batch size only
        x = make(b)
        with torch.no_grad():
            for _ in range(a.warmup):
                run(x)
            sync()
            ts = []
            for _ in range(a.iters):
                if cuda and a.backend == "torch":
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); run(x); e.record(); torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))              # ms
                else:
                    t0 = timer(); run(x); sync(); ts.append((timer() - t0) * 1000)
        ts.sort()
        med = statistics.median(ts)
        peak_b = torch.cuda.max_memory_allocated() / 2 ** 20 if (cuda and a.backend == "torch") else None
        return dict(batch=b, median_ms=med, mean_ms=statistics.fmean(ts),
                    sd_ms=statistics.pstdev(ts), p95_ms=ts[int(0.95 * (len(ts) - 1))],
                    ms_per_image=med / b, throughput_img_s=1000.0 * b / med, gpu_peak_mem_mb=peak_b)

    for b in batches:
        try:
            r = bench(b)
        except RuntimeError as ex:                          # e.g. out of memory at large batch
            r = dict(batch=b, error=str(ex)[:80])
        res.append(r)

    # forward + NMS on real images (batch 1)
    if a.images and a.backend == "torch":
        import cv2
        files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: a.n_images]
        xs = []
        for p in files:
            im = cv2.resize(cv2.imread(str(p)), (IMG, IMG))[:, :, ::-1].transpose(2, 0, 1).copy()
            xs.append(torch.from_numpy(im).float().div(255).unsqueeze(0).to(dev))
        if a.half and cuda:
            xs = [x.half() for x in xs]
        with torch.no_grad():
            for x in xs[:10]:
                nms(info, model(x))
            sync(); ts = []
            for x in xs:
                t0 = timer(); nms(info, model(x)); sync(); ts.append((timer() - t0) * 1000)
        res.append(dict(batch=1, with_nms=True, n_images=len(ts), median_ms=statistics.median(ts),
                        mean_ms=statistics.fmean(ts), sd_ms=statistics.pstdev(ts)))

    peak = None
    if cuda and a.backend == "torch":
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
    out = dict(model=a.name, device=("cpu" if a.backend == "onnx" else dev), backend=a.backend,
               threads=a.threads, half=bool(a.half and cuda), results=res,
               gpu_peak_mem_mb=peak, cpu_peak_rss_mb=rss_mb(), cpu_rss_before_mb=base_rss,
               params_M=sum(p.numel() for p in model.parameters()) / 1e6 if a.backend == "torch" else None)
    print("RESULT_JSON " + json.dumps(out))


# ----------------------------------------------------------------------------- driver
def environment():
    import torch
    env = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
               cpu=platform.processor() or "", cores=os.cpu_count())
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith(("model name", "Model", "Hardware")):
                env["cpu"] = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda"] = torch.version.cuda
    try:
        import ultralytics; env["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import onnxruntime; env["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    return env


def driver(a):
    import csv
    specs = [m.split("=", 1) for m in a.model]
    if a.with_depth_matched:
        specs.append(["Depth-matched", a.with_depth_matched])
    env = environment()
    print("Environment:", json.dumps(env, indent=1))
    runs = []
    devices = ["cpu"] if a.backend == "onnx" else a.devices
    for dev in devices:
        if dev == "cuda" and "gpu" not in env:
            print("!! no CUDA device, skipping cuda"); continue
        thread_list = a.cpu_threads if dev == "cpu" else [a.threads]
        for th in thread_list:
            for name, spec in specs:
                cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--name", name, "--spec", spec,
                       "--device", dev, "--threads", str(th), "--batches", a.batches,
                       "--warmup", str(a.warmup), "--iters", str(a.iters), "--backend", a.backend,
                       "--yolov5-repo", a.yolov5_repo]
                if a.half: cmd.append("--half")
                if a.images: cmd += ["--images", a.images, "--n-images", str(a.n_images)]
                print(f"\n>>> {name} | {dev} | threads={th}", flush=True)
                p = subprocess.run(cmd, capture_output=True, text=True)
                line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
                if line is None:
                    print("   FAILED:", (p.stderr or p.stdout)[-600:]); continue
                r = json.loads(line[len("RESULT_JSON "):]); runs.append(r)
                b1 = next((x for x in r["results"] if x.get("batch") == 1 and not x.get("with_nms")), {})
                print(f"   batch-1 latency {b1.get('median_ms', float('nan')):.2f} ms  "
                      f"mem {(b1.get('gpu_peak_mem_mb') or r['gpu_peak_mem_mb'] or r['cpu_peak_rss_mb']):.0f} MB")

    out = Path(a.out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "device", "backend", "threads", "half", "batch", "with_nms", "median_ms", "mean_ms",
                    "sd_ms", "p95_ms", "ms_per_image", "throughput_img_s", "gpu_peak_mem_mb", "cpu_peak_rss_mb"])
        for r in runs:
            for x in r["results"]:
                w.writerow([r["model"], r["device"], r["backend"], r["threads"], r["half"], x.get("batch"),
                            x.get("with_nms", False), *(round(x.get(k, float("nan")), 3) for k in
                            ("median_ms", "mean_ms", "sd_ms", "p95_ms", "ms_per_image", "throughput_img_s")),
                            x.get("gpu_peak_mem_mb", r["gpu_peak_mem_mb"]), round(r["cpu_peak_rss_mb"], 1)])
    json.dump(dict(environment=env, args=vars(a), runs=runs), open(out.with_suffix(".json"), "w"), indent=1)

    # LaTeX table: batch-1 latency (median +- SD), throughput at the largest batch, peak memory
    names = [n for n, _ in specs]
    cols = []
    for dev in devices:
        for th in (a.cpu_threads if dev == "cpu" else [a.threads]):
            cols.append((dev, th))
    lines = ["\\begin{tabular}{l" + "rr" * len(cols) + "}", "\\hline"]
    head = "Model"
    for dev, th in cols:
        lab = (f"GPU" if dev == "cuda" else f"CPU, {th} thr.")
        head += f" & \\multicolumn{{2}}{{c}}{{{lab}}}"
    lines += [head + " \\\\", " & " + " & ".join(["Latency (ms)", "Mem. (MB)"] * len(cols)) + " \\\\", "\\hline"]
    for n in names:
        row = n
        for dev, th in cols:
            r = next((x for x in runs if x["model"] == n and x["device"] == dev and x["threads"] == th), None)
            if r is None:
                row += " & -- & --"; continue
            b1 = next(x for x in r["results"] if x.get("batch") == 1 and not x.get("with_nms"))
            mem = (b1.get("gpu_peak_mem_mb") or r["gpu_peak_mem_mb"]) if dev == "cuda" else r["cpu_peak_rss_mb"]
            row += f" & {b1['median_ms']:.1f} $\\pm$ {b1['sd_ms']:.1f} & {mem:.0f}"
        lines.append(row + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    Path(str(out) + "_table.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}.csv, {out}.json, {out}_table.tex")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help='"Name=kind:path" (kinds: v5, v5cfg, ul)')
    ap.add_argument("--with-depth-matched", default=None, metavar="KIND:PATH", help="add the depth-matched baseline")
    ap.add_argument("--yolov5-repo", default="./yolov5", help="patched YOLOv5 clone (for kinds v5/v5cfg)")
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (GPU runs use it for the host)")
    ap.add_argument("--cpu-threads", type=int, nargs="+", default=[1, 4], help="CPU thread counts to test")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--half", action="store_true", help="FP16 on GPU (default FP32)")
    ap.add_argument("--images", default=None, help="folder of real images: also time forward + NMS (batch 1)")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--out", default="bench")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--name", help=argparse.SUPPRESS)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cpu", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    else:
        if not a.model:
            ap.error("give at least one --model")
        driver(a)


if __name__ == "__main__":
    main()
