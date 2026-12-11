"""Compare the model built from models/phenolite_modules.py with the graph logged by the original training run.

YOLOv5 writes the traced model graph to the TensorBoard event file at the start of training
(events.out.tfevents.* in the run folder, e.g. full_gated_s0/). This script
  1. builds PhenoLite-ECA from models/configs/phenolite_eca.yaml (in a patched YOLOv5 clone),
  2. traces it exactly as YOLOv5 does (torch.jit.trace in train mode, 640x640 input) and logs the graph,
  3. reads both graphs and compares every node (operator, constants, parameter paths) together with its inputs,
     recursively, so a different order of operations, a missing residual or a different constant gives a different hash.

    pip install tensorboard
    python scripts/patch_yolov5.py /path/to/yolov5
    python tools/compare_graph.py --yolov5 /path/to/yolov5 --events docs/reference_graph_full_gated.pb
    # or against an event file directly:  --events full_gated_s0/events.out.tfevents.*

Prints, per layer, whether the graph of the built model equals the logged graph, and exits with status 1 if any layer differs.
The graph contains structure and constants, not weight values; it cannot show the initial value of alpha.
"""
import argparse
import hashlib
import re
import sys
import tempfile
from collections import defaultdict


def read_graph(events_path):
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    from tensorboard.compat.proto.graph_pb2 import GraphDef

    if events_path.endswith(".pb"):  # a bare GraphDef, e.g. docs/reference_graph_full_gated.pb
        g = GraphDef()
        g.ParseFromString(open(events_path, "rb").read())
        return g
    for ev in EventFileLoader(events_path).Load():
        if ev.HasField("graph_def"):
            g = GraphDef()
            g.ParseFromString(ev.graph_def)
            return g
    raise SystemExit(f"no graph_def in {events_path}")


def layer_hashes(g):
    """{layer 'Class[index]': set of recursive node hashes}, ignoring torch-version specific temporary names."""
    nodes = {n.name: n for n in g.node}
    memo = {}

    def attr(n):
        a = n.attr.get("attr")
        return re.sub(r"\s+", " ", a.s.decode()) if a is not None else ""

    def key(name):
        name = name.split(":")[0]
        if name in memo:
            return memo[name]
        n = nodes.get(name)
        if n is None:
            h = name
        elif n.op == "prim::GetAttr":
            h = "attr:" + name.rsplit("/", 1)[0]  # parameter path, e.g. .../C3_PhenoLiteECA[8]/alpha
        elif n.op == "prim::Constant":
            h = "const:" + attr(n)
        else:
            h = hashlib.sha1((n.op + "(" + ",".join(key(i) for i in n.input) + ")").encode()).hexdigest()[:16]
        memo[name] = h
        return h

    out = defaultdict(set)
    for n in g.node:
        m = re.match(r"DetectionModel/([A-Za-z0-9_]+\[\d+\])/", n.name)
        if m and n.op not in ("prim::Constant", "prim::GetAttr", "prim::ListConstruct"):
            out[m.group(1)].add(n.op + ":" + key(n.name))
    return out


def trace_graph(yolov5, cfg, imgsz):
    import torch
    from torch.utils.tensorboard import SummaryWriter

    sys.path.insert(0, yolov5)
    from models.yolo import Model

    torch.backends.cudnn.deterministic = True  # set by YOLOv5's init_seeds() in train.py; recorded as a constant in the graph
    model = Model(cfg, ch=3, nc=3)
    model.train()
    im = torch.zeros(1, 3, imgsz, imgsz)
    d = tempfile.mkdtemp()
    w = SummaryWriter(d)
    w.add_graph(torch.jit.trace(model, im, strict=False), [])
    w.close()
    import glob

    return read_graph(glob.glob(d + "/events.out.tfevents.*")[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolov5", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--cfg", default="models/phenolite_eca.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    ref = layer_hashes(read_graph(a.events))
    new = layer_hashes(trace_graph(a.yolov5, a.cfg, a.imgsz))
    bad = 0
    for layer in sorted(ref, key=lambda s: int(re.search(r"\[(\d+)\]", s).group(1))):
        same = ref[layer] == new.get(layer, set())
        bad += not same
        print(f"{layer:24s} nodes logged {len(ref[layer]):4d} | built {len(new.get(layer, ())):4d} | {'identical' if same else 'DIFFERENT'}")
    print("\nAll layers identical." if not bad else f"\n{bad} layer(s) differ.")
    sys.exit(1 if bad else 0)
