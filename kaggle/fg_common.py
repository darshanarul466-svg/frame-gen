"""Shared helpers for the frame-generation Kaggle notebooks.

Notebook order: 01_setup_download -> 02_label_with_teacher -> 03_train.
Everything lands in WORK (default /kaggle/working). Set FG_SMOKE=1 to run the
whole pipeline on tiny synthetic clips and tiny stand-in models (used for local
testing; no downloads, runs on CPU).
"""
from __future__ import annotations

import csv
import glob
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("FG_SMOKE", "0") == "1"
ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path(os.environ.get("FG_WORK", "/kaggle/working" if ON_KAGGLE else "./fg_work")).resolve()
INPUT_ROOT = Path(os.environ.get("FG_INPUT", "/kaggle/input"))
DATA = WORK / "fg_data"          # triplets + index.csv
MODELS = WORK / "models"         # Practical-RIFE and EMA-VFI checkouts + weights
LABELS = WORK / "labels"         # labels.csv, clip_labels.csv, teacher frames
RUNS = WORK / "runs"             # checkpoints, history, exports
EVENTS = WORK / "events"         # JSONL feed for the fg-sim viewer

STUDENT_REPO = "https://github.com/hzwer/Practical-RIFE"
TEACHER_REPO = "https://github.com/MCG-NJU/EMA-VFI"
RIFE_425_LITE_GDRIVE_ID = "1zlKblGuKNatulJNFf5jdB-emp9AqGK05"   # Practical-RIFE README, v4.25.lite
RIFE_425_GDRIVE_ID = "1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg"        # v4.25
EMAVFI_CKPT_GDRIVE_FOLDER = "16jUa3HkQ85Z5lb5gce1yoaWkP-rdCd0o"  # EMA-VFI README, ckpt folder
NVIDIA_DATASET = "nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes"

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def ensure_dirs():
    for d in (WORK, DATA, MODELS, LABELS, RUNS, EVENTS):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def devices():
    n = torch.cuda.device_count()
    return [torch.device(f"cuda:{i}") for i in range(n)] or [torch.device("cpu")]


def sh(cmd, cwd=None):
    """Run a shell command and stream its output (pip, git and gdown show their own progress bars)."""
    print("$", cmd)
    p = subprocess.run(cmd, shell=True, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")


def hf_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:  # Kaggle: Add-ons > Secrets > HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def log_event(kind, **v):
    """Append one event for the fg-sim viewer (same shape gfs-viz reads: t, kind, other fields)."""
    EVENTS.mkdir(parents=True, exist_ok=True)
    rec = {"t": round(time.time(), 3), "kind": kind}
    for k, x in v.items():
        if isinstance(x, (np.floating, np.integer)):
            x = x.item()
        if isinstance(x, float) and not math.isfinite(x):
            x = None
        rec[k] = x
    with open(EVENTS / "events.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Finding things the user attached as Kaggle inputs
# ---------------------------------------------------------------------------

def find_inputs(root: Path = INPUT_ROOT):
    """Look through attached inputs for weights, an existing index, videos, triplets and image sequences."""
    found = {"rife_flownet": None, "emavfi_ckpt": None, "index_csv": None, "labels_csv": None,
             "last_ckpt": None, "videos": [], "triplet_dirs": [], "sequence_dirs": []}
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if p.is_file():
            name, suf = p.name.lower(), p.suffix.lower()
            if name == "flownet.pkl" and found["rife_flownet"] is None:
                found["rife_flownet"] = p
            elif re.fullmatch(r"ours(_t)?\.pkl", name) and (found["emavfi_ckpt"] is None or name == "ours.pkl"):
                found["emavfi_ckpt"] = p
            elif name == "index.csv" and p.parent.name == "fg_data":
                found["index_csv"] = p
            elif name == "labels.csv" and p.parent.name == "labels":
                found["labels_csv"] = p
            elif name == "last.pt" and found["last_ckpt"] is None:
                found["last_ckpt"] = p
            elif suf in VIDEO_EXT:
                found["videos"].append(p)
        elif p.is_dir():
            names = {c.name.lower() for c in p.iterdir() if c.is_file()} if p.is_dir() else set()
            if {"im1.png", "im2.png", "im3.png"} <= names:
                found["triplet_dirs"].append(p)
            elif sum(Path(n).suffix in IMAGE_EXT for n in names) >= 3 and "fg_data" not in p.parts:
                found["sequence_dirs"].append(p)
    return found


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def gdown_file(file_id, out):
    import gdown
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(out), quiet=False)  # quiet=False shows a progress bar
    return out


def gdown_folder(folder_id, out):
    import gdown
    Path(out).mkdir(parents=True, exist_ok=True)
    gdown.download_folder(id=folder_id, output=str(out), quiet=False)
    return Path(out)


def install_student(flownet_from_input=None, lite=True):
    """Clone Practical-RIFE and put the v4.25 (lite) model files in train_log/."""
    repo = MODELS / "Practical-RIFE"
    if not repo.exists():
        sh(f"git clone --depth 1 --progress {STUDENT_REPO} '{repo}'")
    tl = repo / "train_log"
    tl.mkdir(exist_ok=True)
    if (tl / "flownet.pkl").exists() and (tl / "RIFE_HDv3.py").exists():
        print("student already installed:", tl)
        return repo
    src_dir = None
    if flownet_from_input is not None and (Path(flownet_from_input).parent / "RIFE_HDv3.py").exists():
        src_dir = Path(flownet_from_input).parent
        print("using student weights attached as input:", src_dir)
    else:
        z = gdown_file(RIFE_425_LITE_GDRIVE_ID if lite else RIFE_425_GDRIVE_ID, MODELS / "rife_model.zip")
        unz = MODELS / "rife_unzip"
        shutil.unpack_archive(str(z), str(unz))
        hits = list(unz.rglob("flownet.pkl"))
        if not hits:
            raise FileNotFoundError("flownet.pkl not found in the downloaded RIFE zip")
        src_dir = hits[0].parent
    for f in src_dir.iterdir():
        if f.is_file() and (f.suffix == ".py" or f.name == "flownet.pkl"):
            shutil.copy2(f, tl / f.name)
    print("student installed:", sorted(x.name for x in tl.iterdir()))
    return repo


def install_teacher(ckpt_from_input=None):
    """Clone EMA-VFI and put its checkpoint in EMA-VFI/ckpt/ours.pkl."""
    repo = MODELS / "EMA-VFI"
    if not repo.exists():
        sh(f"git clone --depth 1 --progress {TEACHER_REPO} '{repo}'")
    ck = repo / "ckpt"
    ck.mkdir(exist_ok=True)
    if (ck / "ours.pkl").exists():
        print("teacher already installed:", ck / "ours.pkl")
        return repo
    if ckpt_from_input is not None:
        shutil.copy2(ckpt_from_input, ck / Path(ckpt_from_input).name)
        print("using teacher checkpoint attached as input:", ckpt_from_input)
    else:
        gdown_folder(EMAVFI_CKPT_GDRIVE_FOLDER, ck)
        for p in ck.rglob("*.pkl"):  # gdown may nest the folder
            if p.parent != ck:
                shutil.move(str(p), ck / p.name)
    if not (ck / "ours.pkl").exists():
        raise FileNotFoundError(f"ours.pkl missing in {ck}; attach EMA-VFI's ckpt as a Kaggle input instead")
    return repo


class _CountingReader(io.RawIOBase):
    """Wraps a stream and moves a tqdm bar as bytes are read."""

    def __init__(self, raw, bar):
        self.raw, self.bar = raw, bar

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        n = len(data)
        b[:n] = data
        self.bar.update(n)
        return n


def list_dataset_shards(repo_id=NVIDIA_DATASET):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo_id, repo_type="dataset", token=hf_token())
    return sorted(f for f in files if f.endswith((".tar", ".tar.gz", ".tgz")))


def stream_videos_from_shard(shard, max_videos, tmp_dir, repo_id=NVIDIA_DATASET,
                             skip_words=("depth", "seg", "normal", "mask", "flow", "albedo")):
    """Stream one tar shard over HTTP (no full download; shards are huge) and yield RGB videos one at a time."""
    import requests
    from huggingface_hub import hf_hub_url
    from tqdm.auto import tqdm
    url = hf_hub_url(repo_id, shard, repo_type="dataset")
    tok = hf_token()
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        r.raw.decode_content = True
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"stream {Path(shard).name}") as bar:
            reader = io.BufferedReader(_CountingReader(r.raw, bar), buffer_size=1 << 20)
            n = 0
            with tarfile.open(fileobj=reader, mode="r|*") as tf:
                for m in tf:
                    low = m.name.lower()
                    if not m.isfile() or Path(low).suffix not in VIDEO_EXT or any(w in low for w in skip_words):
                        continue
                    out = tmp_dir / f"{n:05d}{Path(low).suffix}"
                    with tf.extractfile(m) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    yield m.name, out
                    n += 1
                    if n >= max_videos:
                        return


# ---------------------------------------------------------------------------
# Building the triplet dataset
# ---------------------------------------------------------------------------

INDEX_FIELDS = ["triplet_id", "clip_id", "gap", "f0", "f1", "f2"]


class TripletWriter:
    """Writes 3-frame crops (frame t-g, t, t+g) as JPEGs and appends rows to fg_data/index.csv."""

    def __init__(self, root=DATA, crop=256, short_side=720, quality=95):
        self.root, self.crop, self.short, self.q = Path(root), crop, short_side, quality
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.csv"
        self.done_clips = set()
        self.count = 0
        if self.index.exists():
            with open(self.index) as f:
                for row in csv.DictReader(f):
                    self.done_clips.add(row["clip_id"])
                    self.count += 1
        else:
            with open(self.index, "w", newline="") as f:
                csv.writer(f).writerow(INDEX_FIELDS)

    def _resize(self, im):
        h, w = im.shape[:2]
        s = self.short / min(h, w)
        if s < 1:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return im

    def add_frames(self, clip_id, frames, per_clip=40, gaps=(1, 2), rng=None):
        """frames: list of HxWx3 BGR uint8. Saves up to per_clip random triplets."""
        rng = rng or random.Random(zlib.crc32(clip_id.encode()))
        if clip_id in self.done_clips or len(frames) < 3:
            return 0
        frames = [self._resize(f) for f in frames]
        h, w = frames[0].shape[:2]
        c = min(self.crop, h, w)
        rows, out_dir = [], self.root / "triplets" / clip_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in range(per_clip):
            g = rng.choice([x for x in gaps if 2 * x < len(frames)] or [1])
            t = rng.randrange(g, len(frames) - g)
            y, x = rng.randrange(0, h - c + 1), rng.randrange(0, w - c + 1)
            tid = f"{clip_id}_{k:03d}"
            paths = []
            for j, fi in enumerate((t - g, t, t + g)):
                p = out_dir / f"{tid}_{j}.jpg"
                cv2.imwrite(str(p), frames[fi][y:y + c, x:x + c], [cv2.IMWRITE_JPEG_QUALITY, self.q])
                paths.append(str(p.relative_to(self.root)))
            rows.append([tid, clip_id, g, *paths])
        with open(self.index, "a", newline="") as f:
            csv.writer(f).writerows(rows)
        self.done_clips.add(clip_id)
        self.count += len(rows)
        return len(rows)


def read_video(path, max_frames=240, step=1):
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(fr)
        i += 1
    cap.release()
    return frames


def read_sequence(dir_path, max_frames=240):
    files = sorted(p for p in Path(dir_path).iterdir() if p.suffix.lower() in IMAGE_EXT)[:max_frames]
    return [cv2.imread(str(p)) for p in files]


def clip_id_for(path):
    p = Path(str(path))
    s = re.sub(r"[^A-Za-z0-9]+", "_", f"{p.parent.name}_{p.stem}").strip("_")
    return s[-60:] or "clip"


def make_smoke_videos(out_dir, n=6, frames=24, size=(160, 120)):
    """Tiny synthetic clips: moving shapes on a gradient, for local tests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for v in range(n):
        rng = np.random.default_rng(v)
        p = out_dir / f"clip{v}.avi"
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
        vx, vy = rng.integers(1, 5, 2)
        for t in range(frames):
            im = np.tile(np.linspace(30, 200, size[0], dtype=np.uint8)[None, :, None], (size[1], 1, 3))
            im[..., v % 3] = 90
            cx, cy = (20 + vx * t) % size[0], (20 + vy * t) % size[1]
            cv2.circle(im, (int(cx), int(cy)), 14, (255, 255, 255), -1)
            cv2.rectangle(im, (int(size[0] - cx), 30), (int(size[0] - cx) + 20, 60), (0, 0, 255), -1)
            wr.write(im)
        wr.release()
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def load_rgb(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def to_tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0


class TripletDataset(torch.utils.data.Dataset):
    """Returns (I0, I1 ground truth, I2, teacher prediction or I1, distillation weight)."""

    def __init__(self, rows, data_root=DATA, label_root=LABELS, crop=None, augment=False):
        self.rows, self.data_root, self.label_root = rows, Path(data_root), Path(label_root)
        self.crop, self.augment = crop, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ims = [load_rgb(self.data_root / r[k]) for k in ("f0", "f1", "f2")]
        tp = r.get("teacher_path") or ""
        has_t = bool(tp) and (self.label_root / tp).exists()
        ims.append(load_rgb(self.label_root / tp) if has_t else ims[1])
        if self.crop:
            h, w = ims[0].shape[:2]
            c = min(self.crop, h, w)
            y, x = random.randrange(0, h - c + 1), random.randrange(0, w - c + 1)
            ims = [im[y:y + c, x:x + c] for im in ims]
        if self.augment:
            if random.random() < 0.5:
                ims = [im[:, ::-1] for im in ims]
            if random.random() < 0.5:
                ims = [im[::-1] for im in ims]
            if random.random() < 0.5:  # time reversal: the middle frame stays the same
                ims = [ims[2], ims[1], ims[0], ims[3]]
        t = [to_tensor(im) for im in ims]
        wd = float(r.get("distill_weight", 1.0 if has_t else 0.0) or 0.0) if has_t else 0.0
        return t[0], t[1], t[2], t[3], torch.tensor(wd)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def split_by_clip(rows, val_frac=0.1, seed=0):
    """Train/validation split by clip, so crops of one clip never land on both sides."""
    clips = sorted({r["clip_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(clips)
    n_val = max(1, round(len(clips) * val_frac)) if len(clips) > 1 else 0
    val_clips = set(clips[:n_val])
    tr = [r for r in rows if r["clip_id"] not in val_clips]
    va = [r for r in rows if r["clip_id"] in val_clips]
    return tr, va


# ---------------------------------------------------------------------------
# Metrics ("accuracy" for frame interpolation = PSNR, SSIM and LPIPS)
# ---------------------------------------------------------------------------

def psnr(a, b):
    mse = F.mse_loss(a.clamp(0, 1), b.clamp(0, 1), reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10)))


def _gauss(win=11, sigma=1.5, ch=3, device="cpu"):
    x = torch.arange(win, dtype=torch.float32, device=device) - win // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(ch, 1, win, win).contiguous()


def ssim(a, b):
    a, b = a.float().clamp(0, 1), b.float().clamp(0, 1)
    w = _gauss(ch=a.shape[1], device=a.device)
    pad, C1, C2 = 5, 0.01 ** 2, 0.03 ** 2
    mu_a = F.conv2d(a, w, padding=pad, groups=a.shape[1])
    mu_b = F.conv2d(b, w, padding=pad, groups=a.shape[1])
    s_aa = F.conv2d(a * a, w, padding=pad, groups=a.shape[1]) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, padding=pad, groups=a.shape[1]) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=pad, groups=a.shape[1]) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return m.flatten(1).mean(1)


class Perceptual(nn.Module):
    """LPIPS (AlexNet). Falls back to a gradient-difference proxy if the weights can't load (offline tests)."""

    def __init__(self, device):
        super().__init__()
        self.real = False
        if not SMOKE:
            try:
                import lpips
                self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                for p in self.net.parameters():
                    p.requires_grad_(False)
                self.real = True
            except Exception as e:  # pragma: no cover
                print("LPIPS unavailable, using a proxy:", e)
        if not self.real:
            print("LPIPS: using a proxy (smoke test or offline); numbers are not real LPIPS")

    def forward(self, a, b):
        if self.real:
            return self.net(a.float() * 2 - 1, b.float() * 2 - 1).flatten(1).mean(1)
        ga = (a[..., 1:, :] - a[..., :-1, :]).abs().mean((1, 2, 3))
        gb = (b[..., 1:, :] - b[..., :-1, :]).abs().mean((1, 2, 3))
        return (a - b).abs().mean((1, 2, 3)) + (ga - gb).abs()


def laplacian_l1(a, b, levels=4):
    loss = 0.0
    for _ in range(levels):
        da, db = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        la = a - F.interpolate(da, size=a.shape[-2:], mode="bilinear", align_corners=False)
        lb = b - F.interpolate(db, size=b.shape[-2:], mode="bilinear", align_corners=False)
        loss = loss + (la - lb).abs().mean()
        a, b = da, db
    return loss + (a - b).abs().mean()


# Simple image statistics used as labels
def luma(im_rgb_u8):
    return im_rgb_u8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def image_stats(i0, i1, i2):
    i0, i1, i2 = (np.ascontiguousarray(x) for x in (i0, i1, i2))
    y0, y1, y2 = luma(i0), luma(i1), luma(i2)
    return {
        "brightness": float(y1.mean() / 255),
        "contrast": float(y1.std() / 255),                                  # RMS contrast
        "sharpness": float(cv2.Laplacian(y1, cv2.CV_32F).var() / 255 ** 2),  # variance of Laplacian
        "motion": float(np.abs(y2 - y0).mean() / 255),                      # mean |I2 - I0|
        "saturation": float(cv2.cvtColor(i1, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255),
    }


# ---------------------------------------------------------------------------
# Student (Practical-RIFE IFNet) with LoRA
# ---------------------------------------------------------------------------

def pad_to(x, m):
    h, w = x.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x, (h, w)


class TinyIFNet(nn.Module):
    """Stand-in with Practical-RIFE's IFNet call shape, for smoke tests only."""

    def __init__(self, c=16):
        super().__init__()
        self.conv0 = nn.Sequential(nn.Conv2d(6, c, 3, 2, 1), nn.LeakyReLU(0.2))
        self.block = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2), nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2))
        self.lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x, timestep=0.5, scale_list=(4, 2, 1), training=False, fastmode=True, ensemble=False):
        img0, img1 = x[:, :3], x[:, 3:6]
        o = self.lastconv(self.block(self.conv0(x)))
        flow, mask = o[:, :4] * 2, torch.sigmoid(o[:, 4:5])
        w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        merged = w0 * mask + w1 * (1 - mask)
        return [flow], mask, [merged]


def warp(img, flow):
    b, _, h, w = img.shape
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, h, device=img.device), torch.linspace(-1, 1, w, device=img.device), indexing="ij")
    grid = torch.stack((gx, gy), -1)[None].expand(b, -1, -1, -1)
    fl = torch.stack((flow[:, 0] / ((w - 1) / 2), flow[:, 1] / ((h - 1) / 2)), -1)
    return F.grid_sample(img, (grid + fl).to(img.dtype), mode="bilinear", padding_mode="border", align_corners=True)


def _rife_scale_list(model_cls):
    """Read the scale list Practical-RIFE's own inference() uses (it differs between versions)."""
    try:
        src = inspect.getsource(model_cls.inference)
        m = re.search(r"scale_list\s*=\s*\[([^\]]*)\]", src)
        if m:
            scale = 1.0
            return [float(eval(t, {"scale": scale})) for t in m.group(1).split(",") if t.strip()]
    except Exception as e:
        print("could not read scale_list:", e)
    return [16.0, 8.0, 4.0, 2.0, 1.0]


def load_student(repo=None):
    """Returns (ifnet nn.Module on CPU, scale_list). Uses Practical-RIFE's own loader."""
    if SMOKE:
        torch.manual_seed(0)
        return TinyIFNet(), [4.0, 2.0, 1.0]
    repo = Path(repo or MODELS / "Practical-RIFE")
    cwd = os.getcwd()
    sys.path.insert(0, str(repo))
    try:
        os.chdir(repo)
        from train_log.RIFE_HDv3 import Model
        m = Model()
        m.load_model(str(repo / "train_log"), -1)
        net = m.flownet.float().cpu()
        return net, _rife_scale_list(Model)
    finally:
        os.chdir(cwd)


class Student(nn.Module):
    """Wraps IFNet so forward(I0, I2) -> middle frame. Pads to a multiple of 64."""

    def __init__(self, ifnet, scale_list, multiple=64):
        super().__init__()
        self.ifnet, self.scale_list, self.multiple = ifnet, list(scale_list), multiple

    def forward(self, i0, i2, timestep=0.5):
        x, (h, w) = pad_to(torch.cat((i0, i2), 1), self.multiple)
        out = self.ifnet(x, timestep, self.scale_list)
        merged = out[2] if isinstance(out, (tuple, list)) and len(out) >= 3 else out
        if isinstance(merged, (list, tuple)):
            merged = merged[-1]
        return merged[..., :h, :w].clamp(0, 1)


class LoRAConv2d(nn.Module):
    """Low-rank update on a frozen Conv2d; merge() folds it back so the export has no extra layers."""

    def __init__(self, base: nn.Conv2d, r=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.down = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation, bias=False)
        self.up = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        for p in base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale

    @torch.no_grad()
    def merged(self):
        r = self.down.out_channels
        delta = (self.up.weight.view(-1, r) @ self.down.weight.view(r, -1)).view_as(self.base.weight)
        conv = nn.Conv2d(self.base.in_channels, self.base.out_channels, self.base.kernel_size, self.base.stride,
                         self.base.padding, self.base.dilation, bias=self.base.bias is not None).to(self.base.weight.device)
        conv.weight.copy_(self.base.weight + delta * self.scale)
        if self.base.bias is not None:
            conv.bias.copy_(self.base.bias)
        return conv


def add_lora(model: nn.Module, r=8, alpha=8, min_in_channels=16):
    """Freeze everything, then put LoRA on every plain Conv2d (groups=1) except ones that read raw images."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.Conv2d and child.groups == 1 and child.in_channels >= min_in_channels:
                setattr(mod, cname, LoRAConv2d(child, r, alpha))
                n += 1
    print(f"LoRA added to {n} conv layers")
    return n


def merge_lora(model: nn.Module):
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, LoRAConv2d):
                setattr(mod, cname, child.merged())
    return model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def count_params(params):
    return sum(p.numel() for p in params)


# ---------------------------------------------------------------------------
# Teacher (EMA-VFI)
# ---------------------------------------------------------------------------

class TinyTeacher(nn.Module):
    """Stand-in teacher for smoke tests: a fixed blend, slightly better than the untrained student."""

    def forward(self, i0, i2, timestep=0.5):
        return (i0 + i2) / 2


class Teacher(nn.Module):
    """EMA-VFI wrapped as forward(I0, I2) -> middle frame. Pads to a multiple of 32 like its demo."""

    def __init__(self, device, repo=None, variant="ours"):
        super().__init__()
        if SMOKE:
            self.net, self.multiple = TinyTeacher(), 1
            return
        repo = Path(repo or MODELS / "EMA-VFI")
        cwd = os.getcwd()
        sys.path.insert(0, str(repo))
        try:
            os.chdir(repo)
            import config as cfg
            from Trainer import Model
            if variant.startswith("ours_small"):
                cfg.MODEL_CONFIG["MODEL_ARCH"] = cfg.init_model_config(F=16, depth=[2, 2, 2, 2, 2])
            else:
                cfg.MODEL_CONFIG["MODEL_ARCH"] = cfg.init_model_config(F=32, depth=[2, 2, 2, 4, 4])
            cfg.MODEL_CONFIG["LOGNAME"] = variant
            m = Model(-1)
            m.load_model()
            self.net = m.net
        finally:
            os.chdir(cwd)
        self.multiple = 32
        self.net.to(device).eval()

    @torch.no_grad()
    def forward(self, i0, i2, timestep=0.5):
        if isinstance(self.net, TinyTeacher):
            return self.net(i0, i2)
        x, (h, w) = pad_to(torch.cat((i0, i2), 1), self.multiple)
        out = self.net(x, timestep=timestep)
        pred = out[-1] if isinstance(out, (tuple, list)) else out
        return pred[..., :h, :w].clamp(0, 1)


# ---------------------------------------------------------------------------
# Fit status: the over/underfitting indicator
# ---------------------------------------------------------------------------

def fit_status(hist, teacher_ceiling=None, patience=3, gap_warn_db=1.0, under_db=1.5):
    """hist: list of dicts with train_psnr, val_psnr. Returns (label, explanation)."""
    h = [x for x in hist if x.get("phase") != "baseline"]
    if len(h) < 2:
        return "WARMING UP", "Need two epochs before judging the fit."
    best_i = max(range(len(h)), key=lambda i: h[i]["val_psnr"])
    since = len(h) - 1 - best_i
    last = h[-1]
    gap = last["train_psnr"] - last["val_psnr"]
    train_up = last["train_psnr"] > h[best_i]["train_psnr"] + 0.1
    if since >= patience and train_up:
        return "OVERFITTING", (f"Training PSNR keeps rising but validation hasn't improved for {since} epochs "
                               f"(gap {gap:.2f} dB). Stop here and use best.pt, or add data or augmentation.")
    if gap > gap_warn_db:
        return "STARTING TO OVERFIT", f"Training is {gap:.2f} dB above validation. Watch the next epochs."
    if teacher_ceiling is not None and teacher_ceiling - last["val_psnr"] > under_db and since >= patience:
        return "UNDERFITTING", (f"Train and validation are close but {teacher_ceiling - last['val_psnr']:.2f} dB below "
                                f"the teacher and not improving. Train longer, raise the learning rate or LoRA rank, "
                                f"or try a full fine-tune.")
    if since >= patience:
        return "PLATEAU", f"No validation gain for {since} epochs; early stopping is close."
    return "GOOD FIT", f"Train and validation are moving together (gap {gap:.2f} dB)."
