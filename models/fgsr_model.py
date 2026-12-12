"""FGSR-860: joint 2x frame generation and detail upscaling for the Radeon 860M.

Four small graphs, so each runs only when it is needed:
  encoder : once per real frame (720p colour + depth in), features at 1/4 and 1/8
  flow    : once per pair of real frames, flow both ways at 1/4 plus a confidence map
  sr      : once per real frame, 720p -> 1080p using the reprojected 1080p history
  synth   : once per generated frame at time t, at 1080p from the two upscaled real frames

Conventions (used by training, export and the run-time hook alike):
  * colour is RGB in [0, 1], before the HUD.
  * depth is device-style reverse depth in [0, 1]: 1 at the near plane, 0 far away.
    From metric depth z: d = near / max(z, near) with near = 0.1 m (see depth_to_device()).
  * motion vectors (mv) are per pixel of the CURRENT frame and point to where that pixel was in the
    PREVIOUS real frame, in pixels of the low-resolution (720p) grid. This is what engines hand to
    DLSS / FSR / XeSS. A third channel is a flag: 1 where the game gave vectors, 0 where it did not.
  * flows: F01 lives on frame 0's grid and points into frame 1; F10 lives on frame 1's grid and points
    into frame 0 (so F10 is the learned version of the engine mv). Both are in pixels of the grid they are on.
  * jitter is the sub-pixel offset of each 720p pixel's sample from the pixel centre (x right, y down the image),
    in 720p pixels, range [-0.5, 0.5] (see jittered_lr() in kaggle/fg_common.py).
  * t is a (B, 1, 1, 1) tensor, so an exported synth graph can make 3x or 4x frames by changing t.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NEAR = 0.1


def depth_to_device(z_metric, near=NEAR):
    return near / z_metric.clamp_min(near)


def conv(i, o, s=1, act=True):
    m = [nn.Conv2d(i, o, 3, s, 1)]
    if act:
        m.append(nn.LeakyReLU(0.1))
    return nn.Sequential(*m)


def backwarp(img, flow):
    """Samples img at (x + flow_x, y + flow_y). flow is in pixels of img's grid, same height and width."""
    b, _, h, w = img.shape
    ys = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack((gx, gy), -1)[None]
    f = torch.cat((flow[:, 0:1] * (2.0 / max(w - 1, 1)), flow[:, 1:2] * (2.0 / max(h - 1, 1))), 1).permute(0, 2, 3, 1)
    return F.grid_sample(img, base + f, mode="bilinear", padding_mode="border", align_corners=True)


def resize_flow(flow, size):
    """Resizes a flow field and rescales its vectors to the new grid."""
    h, w = flow.shape[-2:]
    out = F.interpolate(flow, size=size, mode="bilinear", align_corners=False)
    return torch.cat((out[:, 0:1] * (size[1] / w), out[:, 1:2] * (size[0] / h)), 1)


class Encoder(nn.Module):           # in: RGB + device depth at 720p
    def __init__(s, c=(16, 32, 48)):
        super().__init__()
        s.e2 = conv(4, c[0], 2)
        s.e4a = conv(c[0], c[1], 2)
        s.e4b = conv(c[1], c[1])
        s.e8 = conv(c[1], c[2], 2)

    def forward(s, rgbd):
        f2 = s.e2(rgbd)
        f4 = s.e4b(s.e4a(f2))
        f8 = s.e8(f4)
        return f4, f8


class Flow(nn.Module):              # flow both ways (F01, F10) at 1/4 of the 720p grid
    def __init__(s, c8=64, c4=32, fe=(32, 48), n8=3, n4=2):
        super().__init__()
        s.h8 = nn.Sequential(conv(2 * fe[1] + 3, c8), *[conv(c8, c8) for _ in range(n8)], conv(c8, 4, act=False))
        s.h4 = nn.Sequential(conv(2 * fe[0] + 4 + 3, c4), *[conv(c4, c4) for _ in range(n4)], conv(c4, 5, act=False))

    def forward(s, f4_0, f8_0, f4_1, f8_1, mv8, mv4):
        # mv8 / mv4: engine motion vectors resized to 1/8 and 1/4 (2 channels, in that grid's pixels) + flag
        fl8 = s.h8(torch.cat((f8_0, f8_1, mv8), 1))
        fl = F.interpolate(fl8, size=f4_0.shape[-2:], mode="bilinear", align_corners=False) * 2
        w0 = backwarp(f4_0, fl[:, 2:4])     # frame 0 features moved onto frame 1's grid (uses F10)
        w1 = backwarp(f4_1, fl[:, 0:2])     # frame 1 features moved onto frame 0's grid (uses F01)
        d = s.h4(torch.cat((w0, w1, fl, mv4), 1))
        return fl + d[:, :4], torch.sigmoid(d[:, 4:5])   # (F01, F10), confidence that F10 is right


class SR(nn.Module):                # 720p colour + reprojected 1080p history -> 1080p
    def __init__(s, c2=16, c4=32, nb=2):
        super().__init__()
        s.inp = conv(12 + 3 + 1 + 1 + 2, c2)       # history (unshuffled), colour, depth, confidence, jitter
        s.down = conv(c2, c4, 2)
        s.body = nn.Sequential(*[conv(c4, c4) for _ in range(nb)])
        s.up = nn.Sequential(nn.Conv2d(c4, c2 * 4, 1), nn.PixelShuffle(2))
        s.mid = conv(c2, c2)
        s.out = nn.Sequential(nn.Conv2d(c2, 16, 3, 1, 1), nn.PixelShuffle(2))  # 3 RGB residual + 1 history weight
        nn.init.zeros_(s.out[0].weight)   # starts as a 50/50 mix of history and bilinear, with no residual
        nn.init.zeros_(s.out[0].bias)

    def forward(s, rgb720, depth720, hist1080_warped, conf, jitter):
        # conf: 1 where the history is trustworthy (any size, resized here); jitter: (B, 2) in 720p pixels
        h, w = hist1080_warped.shape[-2:]
        hh, hw = h // 2, w // 2
        lr = F.interpolate(rgb720, size=(hh, hw), mode="bilinear", align_corners=False)
        dp = F.interpolate(depth720, size=(hh, hw), mode="bilinear", align_corners=False)
        cf = F.interpolate(conf, size=(hh, hw), mode="bilinear", align_corners=False)
        jt = jitter[:, :, None, None].expand(-1, -1, hh, hw).to(lr.dtype)
        x = s.inp(torch.cat((F.pixel_unshuffle(hist1080_warped, 2), lr, dp, cf, jt), 1))
        y = s.up(s.body(s.down(x))) + x
        o = s.out(s.mid(y))
        base = F.interpolate(rgb720, size=(h, w), mode="bilinear", align_corners=False)
        a = torch.sigmoid(o[:, 3:4])
        return a * hist1080_warped + (1 - a) * base + o[:, :3]


class Synth(nn.Module):             # one generated frame at time t, at 1080p
    def __init__(s, c=32, n=2, fe=32):
        super().__init__()
        s.net = nn.Sequential(conv(2 * fe + 4 + 1 + 1, c), *[conv(c, c) for _ in range(n)], nn.Conv2d(c, 4, 3, 1, 1))
        nn.init.zeros_(s.net[-1].weight)   # starts as a 50/50 blend of the two warped frames, with no residual
        nn.init.zeros_(s.net[-1].bias)

    def forward(s, hr0, hr1, f4_0, f4_1, flows, conf, t):
        # t: (B, 1, 1, 1) tensor in (0, 1)
        F01, F10 = flows[:, 0:2], flows[:, 2:4]
        Ft0 = -(1 - t) * t * F01 + t * t * F10          # Super SloMo linear-motion approximation
        Ft1 = (1 - t) * (1 - t) * F01 - t * (1 - t) * F10
        g0 = backwarp(f4_0, Ft0)
        g1 = backwarp(f4_1, Ft1)
        tt = torch.ones_like(conf) * t
        o = s.net(torch.cat((g0, g1, Ft0, Ft1, conf, tt), 1))   # at 1/4 of the 720p grid
        H, W = hr0.shape[-2:]
        W0 = backwarp(hr0, resize_flow(Ft0, (H, W)))
        W1 = backwarp(hr1, resize_flow(Ft1, (H, W)))
        up = lambda z: F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)
        m = torch.sigmoid(up(o[:, 0:1]))
        return m * W0 + (1 - m) * W1 + up(o[:, 1:4])


SIZES = {
    "std": dict(enc=(16, 32, 48), flow=(64, 32, (32, 48), 3, 2), sr=(16, 32, 2), synth=(32, 2, 32)),
    "lite": dict(enc=(16, 24, 32), flow=(48, 24, (24, 32), 2, 1), sr=(12, 24, 1), synth=(24, 1, 24)),
}


class FGSR(nn.Module):
    """All four graphs plus the glue the run-time hook does between them, for training."""

    def __init__(s, size="std"):
        super().__init__()
        c = SIZES[size]
        s.size = size
        s.enc = Encoder(c["enc"])
        s.flow = Flow(*c["flow"])
        s.sr = SR(*c["sr"])
        s.synth = Synth(*c["synth"])

    @staticmethod
    def mv_pyramid(mv, flag, f4, f8):
        """Engine mv on the 720p grid (B,2,h,w) + flag (B,1,1,1) -> inputs at 1/4 and 1/8."""
        m4 = resize_flow(mv, f4.shape[-2:])
        m8 = resize_flow(mv, f8.shape[-2:])
        fl4 = flag.expand(-1, 1, *f4.shape[-2:]).to(m4.dtype)
        fl8 = flag.expand(-1, 1, *f8.shape[-2:]).to(m8.dtype)
        return torch.cat((m8 * fl8, fl8), 1), torch.cat((m4 * fl4, fl4), 1)

    def forward_sequence(s, lr, depth, mv, mv_flag, jitter, hr_size, mids=True, t=0.5, sr_on=True):
        """Runs a clip the way the game hook would.

        lr: (B, K, 3, h, w) jittered 720p-like frames; depth: (B, K, 1, h, w); mv: (B, K, 2, h, w), mv[:, k] goes
        from frame k to frame k-1 (mv[:, 0] unused); mv_flag: (B, K); jitter: (B, K, 2); hr_size: (H, W).
        Returns dict with hr (B, K, 3, H, W) upscaled real frames, mid (B, K-1, 3, H, W) generated frames
        between k-1 and k, flows (B, K-1, 4, h/4, w/4) and conf (B, K-1, 1, h/4, w/4).
        """
        B, K = lr.shape[:2]
        H, W = hr_size
        feats = [s.enc(torch.cat((lr[:, k], depth[:, k]), 1)) for k in range(K)]
        outs, mid, flows, confs = [], [], [], []
        for k in range(K):
            f4, f8 = feats[k]
            if k == 0:
                hist = F.interpolate(lr[:, 0], size=(H, W), mode="bilinear", align_corners=False)
                conf_h = torch.zeros_like(f4[:, :1])
            else:
                p4, p8 = feats[k - 1]
                m8, m4 = s.mv_pyramid(mv[:, k], mv_flag[:, k].view(B, 1, 1, 1), f4, f8)
                fl, cf = s.flow(p4, p8, f4, f8, m8, m4)
                flows.append(fl)
                confs.append(cf)
                prev = outs[-1] if sr_on else F.interpolate(lr[:, k - 1], size=(H, W), mode="bilinear", align_corners=False)
                hist = backwarp(prev, resize_flow(fl[:, 2:4], (H, W)))
                conf_h = cf
            if sr_on:
                out = s.sr(lr[:, k], depth[:, k], hist, conf_h, jitter[:, k])
            else:
                out = F.interpolate(lr[:, k], size=(H, W), mode="bilinear", align_corners=False)
            outs.append(out)
            if k > 0 and mids:
                tt = torch.full((B, 1, 1, 1), t, device=lr.device, dtype=lr.dtype)
                mid.append(s.synth(outs[k - 1], out, feats[k - 1][0], f4, flows[-1], confs[-1], tt))
        res = {"hr": torch.stack(outs, 1)}
        if flows:
            res["flows"] = torch.stack(flows, 1)
            res["conf"] = torch.stack(confs, 1)
        if mid:
            res["mid"] = torch.stack(mid, 1)
        return res

    def synth_from_gt(s, lr, depth, mv, mv_flag, hr_gt, t=0.5):
        """Stage 2: flow + synth trained on ground-truth 1080p frames as the two real frames."""
        B, K = lr.shape[:2]
        feats = [s.enc(torch.cat((lr[:, k], depth[:, k]), 1)) for k in range(K)]
        mid, flows = [], []
        for k in range(1, K):
            p4, p8 = feats[k - 1]
            f4, f8 = feats[k]
            m8, m4 = s.mv_pyramid(mv[:, k], mv_flag[:, k].view(B, 1, 1, 1), f4, f8)
            fl, cf = s.flow(p4, p8, f4, f8, m8, m4)
            flows.append(fl)
            tt = torch.full((B, 1, 1, 1), t, device=lr.device, dtype=lr.dtype)
            mid.append(s.synth(hr_gt[:, k - 1], hr_gt[:, k], p4, f4, fl, cf, tt))
        return {"mid": torch.stack(mid, 1), "flows": torch.stack(flows, 1)}


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for size in ("std", "lite"):
        m = FGSR(size)
        parts = {n: count_params(getattr(m, n)) for n in ("enc", "flow", "sr", "synth")}
        print(size, parts, "total", count_params(m))
