"""Counts parameters, FLOPs and memory traffic per graph and estimates ms on the 860M.
Usage: python3 count_cost.py [lite|std]"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, __import__("os").path.dirname(__file__))
from fgsr_model import FGSR

PEAK_FP16 = 8 * 512 * 2.9e9      # 8 CUs x 512 FP16 FLOP/clk x 2.9 GHz (spec-sheet boost)
EFF = float(__import__("os").environ.get("FG_EFF", "0.25"))  # achieved fraction of FP16 peak; 0.1 ~ measured DirectML FP32 SPAN on this iGPU
BW = float(__import__("os").environ.get("FG_BW", "60")) * 1e9  # GB/s left for the model while the game renders
OP_OVERHEAD = 15e-6               # assumed per-kernel dispatch cost

def profile(model, args):
    stats = {"flops": 0, "bytes": 0, "ops": 0}
    def hook(m, i, o):
        x = i[0]; out = o
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
            stats["flops"] += 2 * k * out.numel()
            stats["bytes"] += 2 * (x.numel() + out.numel()) + 2 * m.weight.numel()
            stats["ops"] += 1
        elif isinstance(m, (nn.PixelShuffle,)):
            stats["bytes"] += 2 * 2 * out.numel(); stats["ops"] += 1
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.PixelShuffle))]
    # account grid_sample / interpolate traffic by wrapping
    orig_gs, orig_int = F.grid_sample, F.interpolate
    def gs(img, grid, **k):
        o = orig_gs(img, grid, **k); stats["bytes"] += 2 * (2 * o.numel() + grid.numel()); stats["ops"] += 1; return o
    def it(x, **k):
        o = orig_int(x, **k); stats["bytes"] += 2 * (x.numel() + o.numel()); stats["ops"] += 1; return o
    F.grid_sample, F.interpolate = gs, it
    import fgsr_model as fm; fm.F.grid_sample, fm.F.interpolate = gs, it
    with torch.no_grad(): model(*args)
    F.grid_sample, F.interpolate = orig_gs, orig_int; fm.F.grid_sample, fm.F.interpolate = orig_gs, orig_int
    for h in hs: h.remove()
    params = sum(p.numel() for p in model.parameters())
    t_c = stats["flops"] / (PEAK_FP16 * EFF); t_m = stats["bytes"] / BW; t_o = stats["ops"] * OP_OVERHEAD
    return params, stats["flops"], stats["bytes"], (max(t_c, t_m) + t_o) * 1e3

def build(cfg):
    m = FGSR(cfg)
    return m.enc, m.flow, m.sr, m.synth

if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "std"
    enc, flow, sr, syn = build(cfg)
    fe4, fe8 = enc.e4b[0].out_channels, enc.e8[0].out_channels
    H, W, h, w = 1080, 1920, 720, 1280
    rgbd = torch.rand(1, 4, h, w)
    f4, f8 = enc(rgbd)
    rows = []
    rows.append(("encoder (per real frame)",) + profile(enc, (rgbd,)))
    mv8 = torch.zeros(1, 3, h // 8, w // 8); mv4 = torch.zeros(1, 3, h // 4, w // 4)
    rows.append(("flow (per real pair)",) + profile(flow, (f4, f8, f4, f8, mv8, mv4)))
    flows, conf = flow(f4, f8, f4, f8, mv8, mv4)
    rows.append(("sr 720p->1080p (per real frame)",) + profile(sr, (rgbd[:, :3], rgbd[:, 3:], torch.rand(1, 3, H, W), F.interpolate(conf, size=(h, w)), torch.zeros(1, 2))))
    hr = torch.rand(1, 3, H, W)
    rows.append(("synth (per generated frame)",) + profile(syn, (hr, hr, f4, f4, flows, conf, torch.full((1, 1, 1, 1), 0.5))))
    print(f"config={cfg}  peak FP16={PEAK_FP16/1e12:.1f} TFLOPS, eff={EFF}, bw={BW/1e9:.0f} GB/s")
    print(f"{'graph':34s} {'params':>9s} {'GFLOP':>7s} {'MB moved':>9s} {'est ms':>7s}")
    for n, p, fl, by, ms in rows:
        print(f"{n:34s} {p:9,d} {fl/1e9:7.2f} {by/1e6:9.1f} {ms:7.2f}")
    real = rows[0][4] + rows[1][4] + rows[2][4]; gen = rows[3][4]
    print(f"per real frame: {real:.2f} ms; per generated frame: {gen:.2f} ms")
    print(f"2x from 60 fps: {real+gen:.2f} ms of each 16.7 ms; 4x from 30 fps: {real+3*gen:.2f} ms of each 33.3 ms")
    print("total params:", sum(r[1] for r in rows))
