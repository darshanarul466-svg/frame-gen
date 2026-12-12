"""Exports the four graphs (lite by default; pass std) to ONNX opset 17 and lists the ops each uses."""
import sys, os, torch, onnx, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from count_cost import build
import torch.nn.functional as F
enc, flow, sr, syn = [m.eval() for m in build(sys.argv[1] if len(sys.argv) > 1 else "lite")]
h, w, H, W = 720, 1280, 1080, 1920
rgbd = torch.rand(1, 4, h, w); f4, f8 = enc(rgbd)
mv8, mv4 = torch.zeros(1, 3, h // 8, w // 8), torch.zeros(1, 3, h // 4, w // 4)
flows, conf = flow(f4, f8, f4, f8, mv8, mv4)
hr = torch.rand(1, 3, H, W)
names = {"encoder": ["rgbd"], "flow": ["f4_0", "f8_0", "f4_1", "f8_1", "mv8", "mv4"],
         "sr": ["rgb720", "depth720", "hist1080_warped", "conf", "jitter"],
         "synth": ["hr0", "hr1", "f4_0", "f4_1", "flows", "conf", "t"]}
jobs = {"encoder": (enc, (rgbd,)), "flow": (flow, (f4, f8, f4, f8, mv8, mv4)),
        "sr": (sr, (rgbd[:, :3], rgbd[:, 3:], hr, F.interpolate(conf, size=(h, w)), torch.zeros(1, 2))),
        "synth": (syn, (hr, hr, f4, f4, flows, conf, torch.full((1, 1, 1, 1), 0.5)))}
out = sys.argv[2] if len(sys.argv) > 2 else "onnx"
os.makedirs(out, exist_ok=True)
for name, (m, a) in jobs.items():
    p = f"{out}/{name}.onnx"
    torch.onnx.export(m, a, p, input_names=names[name], opset_version=17, dynamo=False)
    g = onnx.load(p); onnx.checker.check_model(g)
    ops = collections.Counter(n.op_type for n in g.graph.node)
    print(name, os.path.getsize(p)//1024, "KB", dict(sorted(ops.items())))
