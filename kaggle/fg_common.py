"""Shared helpers for the FGSR-860 Kaggle notebooks (frame generation + detail upscaling).

Notebook order: 01_setup_download -> 02_label_with_teacher -> 03_train.
Everything lands in WORK (default /kaggle/working). Set FG_SMOKE=1 to run the whole pipeline on tiny
synthetic clips with tiny settings (used for local testing; no downloads, runs on CPU).

Data, per training sequence (7 frames at 30 fps; real frames 0, 2, 4, 6; ground-truth generated frames 1, 3, 5):
  fg_data/seq/<id>.npz  hr (7, H, W, 3) uint8 at 720p scale, depth (7, H, W) float16 device depth (1 near, 0 far),
                        mv_cam_bwd / mv_cam_fwd (3, 2, H/2, W/2) float16 camera-only motion between real frames,
                        cam_ok, depth_ok
  labels/<id>.npz       mv_bwd / mv_fwd (3, 2, H/2, W/2) engine-like motion vectors (written by notebook 2),
                        flow (3, 4, H/4, W/4) teacher flow F01, F10 between real frames, valid (3, 2, H/4, W/4)
Vectors are stored in pixels of the grid they are stored on, so resize_flow() can move them to any grid.
mv_bwd[j] lives on real frame j+1 and points into real frame j (what an engine gives), mv_fwd[j] the other way.
"""
from __future__ import annotations

import csv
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

from fgsr_model import FGSR, backwarp, resize_flow, depth_to_device, count_params, NEAR  # noqa: F401

SMOKE = os.environ.get("FG_SMOKE", "0") == "1"
ON_KAGGLE = Path("/kaggle/working").exists()
try:
    import importlib.util as _ilu
    ON_COLAB = not ON_KAGGLE and _ilu.find_spec("google.colab") is not None
except (ImportError, ValueError):
    ON_COLAB = False
if ON_KAGGLE:
    _default_work = "/kaggle/working"
elif ON_COLAB:   # the notebooks mount Google Drive first, so checkpoints outlive a cut Colab session
    _default_work = "/content/drive/MyDrive/frame-gen" if Path("/content/drive/MyDrive").exists() else "/content/fg_work"
else:
    _default_work = "./fg_work"
WORK = Path(os.environ.get("FG_WORK", _default_work)).resolve()
# Attached inputs: Kaggle's input folder, or WORK/inputs elsewhere (on Colab, put Unreal renders and QRISP there)
INPUT_ROOT = Path(os.environ.get("FG_INPUT", "/kaggle/input" if ON_KAGGLE else str(WORK / "inputs")))
DATA = WORK / "fg_data"          # seq/*.npz + index.csv + clips.csv
SEQ = DATA / "seq"
LABELS = WORK / "labels"         # labels/*.npz + labels.csv
RUNS = WORK / "runs"             # checkpoints, history, exports
EVENTS = WORK / "events"         # JSONL feed (same line shape gfs-viz reads)
TMP = WORK / "tmp"

NVIDIA_DATASET = "nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes"
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

SEQ_LEN = 7                      # frames per training sequence
REAL = (0, 2, 4, 6)              # real frames the model sees
MIDS = (1, 3, 5)                 # frames it has to generate
SCALE = 1.5                      # 720p -> 1080p, the same ratio as the training crops (288 -> 192)
HR_CROP = 144 if SMOKE else 288  # high-resolution crop; a multiple of 48 so LR / 8 and HR / 4 are whole
LR_CROP = int(HR_CROP / SCALE)


def ensure_dirs():
    for d in (WORK, DATA, SEQ, LABELS, RUNS, EVENTS, TMP):
        d.mkdir(parents=True, exist_ok=True)


def use_local_copy(dst="/content/fg_local"):
    """Colab: copies the sequences and labels from Google Drive to the machine's own disk once per session, because
    reading thousands of small files through Drive is slow. Checkpoints still go to Drive."""
    global SEQ, LABELS
    dst = Path(dst)
    for name, src in (("seq", SEQ), ("labels", LABELS)):
        out = dst / name
        have = len(list(out.glob("*.npz"))) if out.exists() else 0
        want = len(list(Path(src).glob("*.npz")))
        if have != want:
            shutil.copytree(src, out, dirs_exist_ok=True)
        print(f"local copy of {name}: {want} files in {out}")
    SEQ, LABELS = dst / "seq", dst / "labels"


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def hf_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:  # Kaggle: Add-ons > Secrets > HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    try:  # Colab: the key icon > Secrets > HF_TOKEN, with notebook access on
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def log_event(kind, **v):
    """Appends one JSON line (t, kind, fields). gfs-viz skips kinds it doesn't know, so it can read this file."""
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


def append_csv(path, row, fields):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# Attached Kaggle inputs
# ---------------------------------------------------------------------------

def find_inputs(root: Path = INPUT_ROOT):
    """Looks through attached inputs for an earlier run's outputs, your Unreal renders, QRISP and local shards."""
    found = {"index_csv": None, "labels_csv": None, "last_ckpt": None, "unreal_dirs": [], "qrisp_root": None,
             "local_tars": []}
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if p.is_file():
            name = p.name.lower()
            if name == "index.csv" and p.parent.name == "fg_data":
                found["index_csv"] = p
            elif name == "labels.csv" and p.parent.name == "labels":
                found["labels_csv"] = p
            elif name == "last.pt" and found["last_ckpt"] is None:
                found["last_ckpt"] = p
            elif name == "fgsr_unreal.json":
                found["unreal_dirs"].append(p.parent)
            elif name.endswith(".tar"):
                found["local_tars"].append(p)
        elif p.is_dir() and "qrisp" in p.name.lower() and found["qrisp_root"] is None:
            found["qrisp_root"] = p
    found["local_tars"].sort()
    return found


def adopt_input_dir(src, dst):
    """Copies an attached earlier output (read-only on Kaggle) into the work dir so it can be extended."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve() or dst.exists() and any(p.is_file() for p in dst.rglob("*")):
        return       # (ensure_dirs() leaves empty folders such as fg_data/seq; those don't count as data)
    shutil.copytree(src, dst, dirs_exist_ok=True)


# ---------------------------------------------------------------------------
# Streaming the NVIDIA dataset: one sample = video + depth + depth json + camera json, grouped by UUID
# ---------------------------------------------------------------------------

class _CountingReader(io.RawIOBase):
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
    return sorted(f for f in files if f.endswith(".tar"))


def _role(name):
    """Returns (uuid, role) for a tar member, or (None, None) for files we don't need."""
    low = name.lower()
    stem = Path(low).name.split(".")[0]
    uid = re.sub(r"_(depth|camera|cam|meta)$", "", stem)
    ext = Path(low).suffix
    if ext in VIDEO_EXT:
        return uid, ("depth" if "depth" in low else "video")
    if ext == ".npy" and "depth" in low:        # smoke-test stand-in for the depth video
        return uid, "depth"
    if ext == ".json" and "depth" in low:
        return uid, "depth_json"
    if ext == ".json" and ("camera" in low or "/cam" in low):
        return uid, "camera"
    return None, None


NEEDED = ("video", "depth", "depth_json", "camera")


def stream_samples(fileobj, tmp_dir, max_samples, buffer_gb=8.0, label="tar"):
    """Reads a tar as a stream and yields one dict per sample: {"uuid", "complete", "names", role: path}.

    Members of one sample can be far apart in the tar, so parts wait on disk until the sample is complete.
    If waiting parts pass buffer_gb, the oldest sample that has its video is yielded without the missing
    parts (complete=False; it is then used as RGB only). Each sample's files are deleted after its yield."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pending, order, n = {}, [], 0
    released = set()        # samples already yielded: parts of them that turn up later are skipped
    held = 0

    def release(uid):
        nonlocal held
        s = pending.pop(uid)
        order.remove(uid)
        released.add(uid)
        held -= sum(Path(s[r]).stat().st_size for r in NEEDED if r in s)
        s["complete"] = all(r in s for r in NEEDED)
        return s

    try:
        with tarfile.open(fileobj=fileobj, mode="r|*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                uid, role = _role(m.name)
                if uid is None or uid in released:
                    continue
                if uid not in pending:
                    pending[uid] = {"uuid": uid, "names": {}}
                    order.append(uid)
                d = tmp_dir / uid
                d.mkdir(exist_ok=True)
                out = d / (role + Path(m.name).suffix.lower())
                if role in pending[uid]:                 # a second file for the same role replaces the first
                    held -= Path(pending[uid][role]).stat().st_size
                with tf.extractfile(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                pending[uid][role] = out
                pending[uid]["names"][role] = m.name
                held += out.stat().st_size
                ready = [u for u in order if all(r in pending[u] for r in NEEDED)]
                if not ready and held > buffer_gb * 1e9:
                    old = next((u for u in order if "video" in pending[u]), None)
                    if old is not None:
                        print(f"[{label}] waiting files passed {buffer_gb} GB; using {old} without its depth/camera")
                        ready = [old]
                for u in ready:
                    s = release(u)
                    try:
                        yield s
                    finally:
                        shutil.rmtree(tmp_dir / u, ignore_errors=True)
                    n += 1
                    if n >= max_samples:
                        return
        for u in list(order):
            if "video" in pending[u] and n < max_samples:
                s = release(u)
                try:
                    yield s
                finally:
                    shutil.rmtree(tmp_dir / u, ignore_errors=True)
                n += 1
    finally:                 # also runs when the caller stops early: no waiting parts are left on disk
        for u in list(pending) + list(released):
            shutil.rmtree(tmp_dir / u, ignore_errors=True)


def stream_shard(shard, max_samples, tmp_dir, repo_id=NVIDIA_DATASET, buffer_gb=8.0):
    """Streams one ~210 GB shard over HTTP (never downloaded whole) and yields samples."""
    import requests
    from huggingface_hub import hf_hub_url
    from tqdm.auto import tqdm
    url = hf_hub_url(repo_id, shard, repo_type="dataset")
    tok = hf_token()
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        r.raw.decode_content = True
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"stream {Path(shard).name}") as bar:
            reader = io.BufferedReader(_CountingReader(r.raw, bar), buffer_size=1 << 20)
            yield from stream_samples(reader, tmp_dir, max_samples, buffer_gb, label=Path(shard).name)


def stream_local_tar(path, max_samples, tmp_dir, buffer_gb=8.0):
    with open(path, "rb") as f:
        yield from stream_samples(io.BufferedReader(f, 1 << 20), tmp_dir, max_samples, buffer_gb, label=Path(path).name)


# ---------------------------------------------------------------------------
# Reading one sample: video frames, metric depth, camera
# ---------------------------------------------------------------------------

def ffprobe(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out).get("streams", [])
    except Exception as e:
        return [{"error": str(e)}]


def _describe(obj, depth=0, max_depth=3):
    """Short outline of a JSON value, for the probe cell."""
    pad = "  " * depth
    if isinstance(obj, dict):
        lines = []
        for k, v in list(obj.items())[:25]:
            if isinstance(v, (dict, list)) and depth < max_depth:
                lines.append(f"{pad}{k}: {type(v).__name__}({len(v)})")
                lines.extend(_describe(v, depth + 1, max_depth))
            else:
                lines.append(f"{pad}{k}: {str(v)[:80]}")
        return lines
    if isinstance(obj, list):
        if not obj:
            return [f"{pad}[]"]
        if isinstance(obj[0], (dict, list)) and depth < max_depth:
            return [f"{pad}[0]: {type(obj[0]).__name__}"] + _describe(obj[0], depth + 1, max_depth)
        return [f"{pad}{str(obj[:4])[:100]}{' ...' if len(obj) > 4 else ''}"]
    return [f"{pad}{str(obj)[:80]}"]


def probe_sample(s):
    """Prints what the real files look like, so the parsers below can be checked against them."""
    print("uuid:", s["uuid"], "| complete:", s["complete"])
    for role, name in s["names"].items():
        print(f"  {role:10s} <- {name} ({Path(s[role]).stat().st_size / 1e6:.1f} MB)")
    if "depth_json" in s:
        meta = json.loads(Path(s["depth_json"]).read_text())
        print("depth json:", json.dumps(meta)[:600])
        print("depth scaling guessed from it:", _depth_scale(meta))
    if "camera" in s:
        cam = json.loads(Path(s["camera"]).read_text())
        print("camera json outline:\n" + "\n".join(_describe(cam)))
        K, E, hint = parse_camera(cam)
        print("camera parse:", "failed: " + hint if K is None else f"K {K.shape}, E {E.shape}, key hint '{hint}'")
    for role in ("video", "depth"):
        if role in s and Path(s[role]).suffix != ".npy":
            keep = ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames")
            print(f"ffprobe {role}:", [{k: x.get(k) for k in keep} for x in ffprobe(s[role])])


def iter_video(path, max_frames):
    """Yields RGB uint8 frames in order."""
    cap = cv2.VideoCapture(str(path))
    n = 0
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        n += 1
    cap.release()


def _depth_scale(meta):
    """From the depth json, returns (kind, a, b) so metres = a + b * raw. Guesses from common key names;
    check the probe cell's output against the dataset card and fix this if it guesses wrong."""
    flat = {}

    def walk(o, pre=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{pre}{k}.".lower())
        elif isinstance(o, list) and len(o) == 2 and all(isinstance(x, (int, float)) for x in o):
            flat[pre + "0"], flat[pre + "1"] = float(o[0]), float(o[1])
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            flat[pre.rstrip(".")] = float(o)
        elif isinstance(o, str):
            flat[pre.rstrip(".")] = o.lower()

    walk(meta)

    def get(*names):
        for k, v in flat.items():
            if isinstance(v, float) and any(k.endswith(n) for n in names):
                return v
        return None

    dtype = next((v for k, v in flat.items() if isinstance(v, str) and ("dtype" in k or "format" in k)), "")
    if "float" in dtype:
        return "float", 0.0, 1.0
    scale = get("depth_scale", "scale", "units_per_meter")
    if scale:
        return "scaled", 0.0, (1.0 / scale if scale > 1 else scale)
    lo = get("min_depth", "depth_min", "range.0", "near", "min")
    hi = get("max_depth", "depth_max", "range.1", "far", "max")
    if lo is not None and hi is not None and hi > lo:
        return "range", lo, (hi - lo) / 65535.0
    return "mm", 0.0, 0.001     # last guess: 16-bit millimetres


def iter_depth(path, meta, max_frames):
    """Yields metric depth frames (float32 metres). The video holds 16-bit or float grey; the json says how to scale."""
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
        for k in range(min(max_frames, len(arr))):
            yield np.asarray(arr[k], np.float32)
        return
    st = next((x for x in ffprobe(path) if x.get("codec_type") == "video"), None)
    if not st:
        return
    w, h, pf = int(st["width"]), int(st["height"]), st.get("pix_fmt", "gray16le")
    if "f32" in pf or "grayf" in pf:
        out_fmt, dt, a, b = "grayf32le", np.float32, 0.0, 1.0
    else:
        out_fmt, dt = "gray16le", np.uint16
        _, a, b = _depth_scale(meta)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", out_fmt, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = w * h * np.dtype(dt).itemsize
    try:
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            z = a + b * np.frombuffer(buf, dt).reshape(h, w).astype(np.float32)
            yield np.nan_to_num(z, nan=1e4, posinf=1e4, neginf=0.0)    # missing / sky -> far; device depth ~0
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def _as_mats(v, rows, cols):
    """Returns v as (N, rows, cols) if its shape fits, else None."""
    try:
        a = np.asarray(v, np.float64)
    except Exception:
        return None
    if a.dtype == object:
        return None
    if a.shape[-2:] == (rows, cols):
        return a.reshape(-1, rows, cols)
    if a.shape[-1:] == (rows * cols,):
        return a.reshape(-1, rows, cols)
    return None


def parse_camera(cam):
    """Finds per-frame intrinsics K (N, 3, 3) and extrinsics E (N, 4, 4) in the camera json, by shape and key name.
    Returns (K, E, hint) or (None, None, why). hint is 'c2w', 'w2c' or '' from the key names."""
    Ks, Es = [], []

    def add(v, key):
        lk = key.lower()
        if any(w in lk for w in ("intr", "k_matrix", "camera_matrix")) or lk.split(".")[-1] == "k":
            m = _as_mats(v, 3, 3)
            if m is not None:
                Ks.append((key, m))
            return
        m = _as_mats(v, 4, 4)
        if m is None:
            m = _as_mats(v, 3, 4)
            if m is not None:
                m = np.concatenate([m, np.tile([[[0, 0, 0, 1.0]]], (len(m), 1, 1))], 1)
        if m is not None:
            Es.append((key, m))

    def walk(o, key=""):
        if isinstance(o, dict):
            low = {k.lower(): v for k, v in o.items()}
            if all(k in low for k in ("fx", "fy", "cx", "cy")):
                try:
                    fx, fy, cx, cy = (np.asarray(low[k], np.float64).reshape(-1) for k in ("fx", "fy", "cx", "cy"))
                    K = np.zeros((len(fx), 3, 3))
                    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = fx, fy, cx, cy, 1
                    Ks.append((key, K))
                except Exception:
                    pass
            for k, v in o.items():
                walk(v, f"{key}.{k}" if key else k)
        elif isinstance(o, list) and o:
            if isinstance(o[0], dict):          # list of per-frame dicts: gather each key across frames
                walk({k: [x.get(k) if isinstance(x, dict) else None for x in o] for k in o[0]}, key)
                return
            add(o, key)

    walk(cam)
    Es = [(k, m) for k, m in Es if np.allclose(m[:, 3], [0, 0, 0, 1], atol=1e-4)]
    if not Es:
        return None, None, "no 4x4 or 3x4 per-frame matrices found"
    if not Ks:
        return None, None, "no intrinsics found"
    ekey, E = max(Es, key=lambda x: len(x[1]))
    _, K = max(Ks, key=lambda x: len(x[1]))
    lk = ekey.lower()
    if any(w in lk for w in ("w2c", "world_to_cam", "world2cam", "view", "extrinsic")):
        hint = "w2c"
    elif any(w in lk for w in ("c2w", "cam_to_world", "camera_to_world", "cam2world", "pose", "transform")):
        hint = "c2w"
    else:
        hint = ""
    return K, E, hint


_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def candidate_conventions(hint):
    """Four ways to read E: as camera-to-world or world-to-camera, with OpenCV or OpenGL camera axes."""
    c = [("c2w", "cv"), ("c2w", "gl"), ("w2c", "cv"), ("w2c", "gl")]
    return c[2:] + c[:2] if hint == "w2c" else c


def c2w_cv(E, conv):
    kind, axes = conv
    M = E if kind == "c2w" else np.linalg.inv(E)
    return M @ _GL if axes == "gl" else M


def reproject_mv(depth_k, K, C2W_k, C2W_j, x0=0, y0=0):
    """Camera-only motion of every pixel of frame k into frame j, from metric z-depth and OpenCV-axis poses.
    depth_k: (h, w) metres; K is for the full frame this crop (x0, y0) comes from.
    Returns (2, h, w) pixels and a mask of points in front of both cameras."""
    h, w = depth_k.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = (xs + x0).reshape(-1), (ys + y0).reshape(-1)
    z = depth_k.astype(np.float64).reshape(-1)
    Xc = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)], 0) * z[None]
    Xw = C2W_k[:3, :3] @ Xc + C2W_k[:3, 3:4]
    W2C_j = np.linalg.inv(C2W_j)
    Xj = W2C_j[:3, :3] @ Xw + W2C_j[:3, 3:4]
    zj = Xj[2]
    pj = K @ Xj
    with np.errstate(divide="ignore", invalid="ignore"):
        mv = np.stack([pj[0] / zj - u, pj[1] / zj - v], 0)
    ok = (z > 1e-4) & (zj > 1e-4) & np.isfinite(mv).all(0)
    mv[:, ~ok] = 0
    return mv.reshape(2, h, w).astype(np.float32), ok.reshape(h, w)


def _warp_np(img, mv):
    """Samples img at x + mv (mv on img's grid in pixels). img (h, w, c) float32."""
    h, w = img.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs + mv[0], ys + mv[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pick_convention(frames, depths, K, E, hint, pairs, scale_k):
    """Chooses how to read the extrinsics: whichever candidate best predicts frame k from frame j by warping.
    Returns (conv, report). conv is 'static' if the camera never moves, None if no candidate beats no motion."""
    n = min(len(E), len(frames))
    if max(np.abs(E[i] - E[0]).max() for i in range(n)) < 1e-6:
        return "static", "extrinsics don't change: static camera"
    Ks = K.copy()
    Ks[:, :2] *= scale_k
    errs = {c: 0.0 for c in candidate_conventions(hint)}
    zero = 0.0
    for k, j in pairs:
        fk, fj = frames[k].astype(np.float32) / 255, frames[j].astype(np.float32) / 255
        zero += np.abs(fk - fj).mean()
        for c in errs:
            mv, ok = reproject_mv(depths[k], Ks[min(k, len(Ks) - 1)], c2w_cv(E[k], c), c2w_cv(E[j], c))
            pred = _warp_np(fj, mv)
            errs[c] += np.abs(fk - pred)[ok].mean() if ok.mean() > 0.3 else 1.0
    best = min(errs, key=errs.get)
    rep = ", ".join(f"{a}/{b} {v / len(pairs):.4f}" for (a, b), v in errs.items()) + f"; no motion {zero / len(pairs):.4f}"
    return (best if errs[best] < 0.9 * zero else None), rep


# ---------------------------------------------------------------------------
# Cutting a clip into training sequences
# ---------------------------------------------------------------------------

INDEX_FIELDS = ["seq_id", "clip_id", "source", "start", "x0", "y0", "cam_ok", "depth_ok"]
CLIP_FIELDS = ["clip_id", "source", "frames", "complete", "cam", "cam_report", "depth_kind", "depth_median_m", "seqs"]


def _half(mv):
    """(2, H, W) pixels on the HR grid -> (2, H/2, W/2) in pixels of the half grid."""
    t = torch.from_numpy(np.ascontiguousarray(mv))[None]
    return resize_flow(t, (mv.shape[1] // 2, mv.shape[2] // 2))[0].numpy()


class SequenceWriter:
    """Cuts SEQ_LEN-frame sequences from a clip at 720p scale and saves one .npz per sequence (resumable)."""

    def __init__(self, root=DATA, seq_per_clip=10, max_frames=600, frame_step=1, seed=0):
        self.root = Path(root)
        (self.root / "seq").mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.csv"
        self.clips_csv = self.root / "clips.csv"
        self.seq_per_clip, self.max_frames, self.step = seq_per_clip, max_frames, frame_step
        self.rng = random.Random(seed)
        self.done = {r["clip_id"] for r in read_csv(self.clips_csv)} if self.clips_csv.exists() else set()
        self.count = len(read_csv(self.index)) if self.index.exists() else 0

    def add_sample(self, s, source="nvidia"):
        clip_id = s["uuid"][:36]
        if clip_id in self.done:
            return 0
        span = (SEQ_LEN - 1) * self.step + 1
        th = 240 if SMOKE else 720
        frames, H0, W0 = [], None, None
        for f in iter_video(s["video"], self.max_frames):    # resized as decoded, so full-size frames never pile up
            if H0 is None:
                H0, W0 = f.shape[:2]
                sc = th / H0
                tw = int(round(W0 * sc))
            frames.append(f if sc == 1 else cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA))
        if len(frames) < span + 2:
            return 0
        depth_ok, depths, dkind, dmed = False, None, "none", float("nan")
        if s.get("depth") is not None and s.get("depth_json") is not None:
            try:
                meta = json.loads(Path(s["depth_json"]).read_text())
                dkind = "npy" if Path(s["depth"]).suffix == ".npy" else _depth_scale(meta)[0]
                depths = [cv2.resize(d, (tw, th), interpolation=cv2.INTER_NEAREST)
                          for d in iter_depth(s["depth"], meta, len(frames))]
                dmed = float(np.median(depths[0])) if depths else float("nan")
                depth_ok = len(depths) >= len(frames) * 0.9 and 0.05 < dmed < 200   # indoor/outdoor scenes, metres
                if not depth_ok:
                    print(f"  {clip_id}: depth looks wrong (median {dmed:.3g} m, read as '{dkind}'); using RGB only")
            except Exception as e:
                print(f"  {clip_id}: couldn't read depth ({e}); using RGB only")
        n = min(len(frames), len(depths)) if depth_ok else len(frames)
        cam, rep, K, E = None, "no camera json", None, None
        if depth_ok and s.get("camera") is not None:
            try:
                K, E, hint = parse_camera(json.loads(Path(s["camera"]).read_text()))
                if K is None:
                    rep = hint
                elif len(E) < max(span, 0.9 * n):            # not one pose per frame: don't trust it, keep the frames
                    rep = f"only {len(E)} extrinsics for {n} frames"
                else:
                    if K[0, 0, 2] < 2:                       # normalised intrinsics
                        K = K.copy()
                        K[:, 0] *= W0
                        K[:, 1] *= H0
                    n_cam = min(n, len(E))
                    g = 2 * self.step
                    cand = list(range(g, n_cam, max(1, (n_cam - g) // 8)))
                    picks = sorted(cand, key=lambda k: -np.abs(frames[k][::8, ::8].astype(np.int16)
                                                               - frames[k - g][::8, ::8]).mean())[:3]
                    small = [cv2.resize(f, (tw // 2, th // 2), interpolation=cv2.INTER_AREA) for f in frames[:n_cam]]
                    sd = [cv2.resize(d, (tw // 2, th // 2), interpolation=cv2.INTER_NEAREST) for d in depths[:n_cam]]
                    cam, rep = pick_convention(small, sd, K, E, hint, [(k, k - g) for k in picks], sc / 2)
                    if cam is not None:
                        n = n_cam
            except Exception as e:
                rep = f"camera parse failed: {e}"
        if n < span:
            return 0
        gap = max(1, (n - span) // max(1, self.seq_per_clip))
        starts = list(range(0, n - span + 1, gap))[: self.seq_per_clip]
        Ks = None
        if cam not in (None, "static"):
            Ks = K.copy()
            Ks[:, :2] *= sc
        made = 0
        for st in starts:
            idx = [st + i * self.step for i in range(SEQ_LEN)]
            y0 = self.rng.randrange(0, th - HR_CROP + 1)
            x0 = self.rng.randrange(0, tw - HR_CROP + 1)

            def crop(im):
                return im[y0:y0 + HR_CROP, x0:x0 + HR_CROP]

            rec = {"hr": np.stack([crop(frames[i]) for i in idx]), "cam_ok": np.int8(0), "depth_ok": np.int8(depth_ok)}
            if depth_ok:
                dm = np.stack([crop(depths[i]) for i in idx])
                rec["depth"] = depth_to_device(torch.from_numpy(dm)).numpy().astype(np.float16)
            else:
                rec["depth"] = np.zeros((SEQ_LEN, HR_CROP, HR_CROP), np.float16)
            if cam is not None:
                bwd, fwd = [], []
                for a, b in zip(REAL[:-1], REAL[1:]):
                    ia, ib = idx[a], idx[b]
                    if cam == "static":
                        mb = mf = np.zeros((2, HR_CROP, HR_CROP), np.float32)
                    else:
                        mb, _ = reproject_mv(crop(depths[ib]), Ks[min(ib, len(Ks) - 1)], c2w_cv(E[ib], cam),
                                             c2w_cv(E[ia], cam), x0, y0)
                        mf, _ = reproject_mv(crop(depths[ia]), Ks[min(ia, len(Ks) - 1)], c2w_cv(E[ia], cam),
                                             c2w_cv(E[ib], cam), x0, y0)
                    bwd.append(_half(mb))
                    fwd.append(_half(mf))
                rec["mv_cam_bwd"] = np.stack(bwd).astype(np.float16)
                rec["mv_cam_fwd"] = np.stack(fwd).astype(np.float16)
                rec["cam_ok"] = np.int8(1)
            sid = f"{clip_id}_{st:05d}"
            np.savez_compressed(self.root / "seq" / f"{sid}.npz", **rec)
            append_csv(self.index, {"seq_id": sid, "clip_id": clip_id, "source": source, "start": st, "x0": x0,
                                    "y0": y0, "cam_ok": int(rec["cam_ok"]), "depth_ok": int(depth_ok)}, INDEX_FIELDS)
            made += 1
        self.count += made
        self.done.add(clip_id)
        cam_txt = cam if isinstance(cam, str) else ("/".join(cam) if cam else "none")
        append_csv(self.clips_csv, {"clip_id": clip_id, "source": source, "frames": len(frames),
                                    "complete": int(bool(s.get("complete"))), "cam": cam_txt, "cam_report": rep,
                                    "depth_kind": dkind, "depth_median_m": round(dmed, 3) if math.isfinite(dmed) else "",
                                    "seqs": made}, CLIP_FIELDS)
        log_event("clip", clip=clip_id, seqs=made, cam=cam_txt, depth_ok=bool(depth_ok))
        return made


# ---------------------------------------------------------------------------
# Smoke-test data: a textured plane seen by a sideways-moving camera, plus a moving square
# ---------------------------------------------------------------------------

def make_smoke_shard(out_tar, n=4, frames=40, size=(240, 320), seed=0):
    rng = np.random.default_rng(seed)
    H, W = size
    tmp = Path(out_tar).parent / "smoke_parts"
    tmp.mkdir(parents=True, exist_ok=True)
    fx = 300.0
    with tarfile.open(out_tar, "w") as tf:
        for c in range(n):
            uid = f"{c:08d}-0000-4000-8000-{c:012d}"
            tex = cv2.resize(rng.integers(0, 255, (60, 90, 3), dtype=np.uint8), (W * 3, H * 3), interpolation=cv2.INTER_CUBIC)
            tex = cv2.GaussianBlur(tex, (0, 0), 1.5)
            Z = 4.0 + c
            vid = tmp / f"{uid}.mp4"
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            exts, depth = [], np.full((frames, H, W), Z, np.float32)
            for k in range(frames):
                tx = 0.02 * k * (c + 1)
                x = int(round(W + fx * tx / Z))          # camera moves right, the scene moves left
                img = tex[H:2 * H, x:x + W].copy()
                sx = 20 + 3 * k
                img[60:100, sx:sx + 40] = (255, 40, 40)
                depth[k, 60:100, sx:sx + 40] = Z - 1
                vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                E = np.eye(4)
                E[0, 3] = tx
                exts.append(E.tolist())
            vw.release()
            dep = tmp / f"{uid}_depth.npy"
            np.save(dep, depth)
            cam = {"frames": [{"intrinsics": [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], "cam_to_world": e} for e in exts]}
            tf.add(vid, arcname=f"video/{uid}.mp4")
            for name, obj in ((f"meta/{uid}_camera.json", cam), (f"meta/{uid}.json", {"scene": "smoke"})):
                b = json.dumps(obj).encode()
                ti = tarfile.TarInfo(name)
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
            tf.add(dep, arcname=f"depth/{uid}_depth.npy")           # after the camera json: tests the waiting buffer
            b = json.dumps({"dtype": "float32", "units": "m"}).encode()
            ti = tarfile.TarInfo(f"depth/{uid}_depth.json")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
    shutil.rmtree(tmp, ignore_errors=True)
    return Path(out_tar)


def make_smoke_unreal(root, seqs=2, frames=8, hr=(240, 360)):
    """A fake Unreal export in the layout the notebooks' README describes, for the smoke test."""
    rng = np.random.default_rng(1)
    root = Path(root)
    H, W = hr
    h, w = int(H / SCALE), int(W / SCALE)
    for s in range(seqs):
        d = root / f"seq_{s:03d}"
        for sub in ("hr", "lr", "aux"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        tex = cv2.resize(rng.integers(0, 255, (40, 60, 3), dtype=np.uint8), (W * 2, H), interpolation=cv2.INTER_CUBIC)
        rows = []
        for k in range(frames):
            img = tex[:, 6 * k:6 * k + W]
            cv2.imwrite(str(d / "hr" / f"{k:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rows.append((k, halton(k + 1, 2) - 0.5, halton(k + 1, 3) - 0.5))
            lr = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(d / "lr" / f"{k:04d}.png"), cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
            mv = np.zeros((2, h, w), np.float32)
            mv[0] = 6 / SCALE if k else 0         # content moved left by 6 HR px, so the previous spot is 6 HR px to the right
            np.savez_compressed(d / "aux" / f"{k:04d}.npz", depth=np.full((h, w), 0.2, np.float32), mv=mv)
        with open(d / "jitter.csv", "w") as f:
            f.write("frame,jx,jy\n" + "".join(f"{k},{a:.4f},{b:.4f}\n" for k, a, b in rows))
    (root / "fgsr_unreal.json").write_text(json.dumps({"scale": SCALE, "depth": "device", "mv": "lr_pixels_to_previous"}))
    return root


# ---------------------------------------------------------------------------
# Teacher flow (notebook 2): RAFT from torchvision
# ---------------------------------------------------------------------------

def load_raft(dev):
    from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights
    if SMOKE:
        return raft_small(weights=None).to(dev).eval(), 3
    return raft_large(weights=Raft_Large_Weights.DEFAULT, progress=True).to(dev).eval(), 12


@torch.no_grad()
def raft_flow(model, iters, a, b):
    """a, b: (B, 3, H, W) in [0, 1]. Returns flow from a's grid into b, in pixels."""
    return model(a * 2 - 1, b * 2 - 1, num_flow_updates=iters)[-1]


def fb_valid(fab, fba, alpha=0.01, beta=0.5):
    """Forward-backward check: 1 where going a->b and then b->a lands close to the start (not occluded)."""
    back = backwarp(fba, fab)
    diff = (fab + back).pow(2).sum(1, keepdim=True)
    mag = fab.pow(2).sum(1, keepdim=True) + back.pow(2).sum(1, keepdim=True)
    return (diff < alpha * mag + beta).float()


@torch.no_grad()
def label_sequence(raft, iters, rec, dev, agree_px=1.0):
    """Teacher flow between real frames, and engine-like motion vectors: camera vectors where they agree with
    RAFT to within agree_px (static scenery), RAFT elsewhere (moving people, or no camera data)."""
    hr = torch.from_numpy(rec["hr"]).permute(0, 3, 1, 2).float().div(255).to(dev)
    a, b = hr[list(REAL[:-1])], hr[list(REAL[1:])]
    f_ab = raft_flow(raft, iters, a, b)      # on real frame j, into j+1  (F01)
    f_ba = raft_flow(raft, iters, b, a)      # on real frame j+1, into j  (F10)
    v_ab, v_ba = fb_valid(f_ab, f_ba), fb_valid(f_ba, f_ab)
    H = hr.shape[-1]
    out, agree = {}, []
    for name, raft_f, cam_key in (("mv_bwd", f_ba, "mv_cam_bwd"), ("mv_fwd", f_ab, "mv_cam_fwd")):
        mv = raft_f
        if int(rec["cam_ok"]) and cam_key in rec:
            cam = resize_flow(torch.from_numpy(rec[cam_key].astype(np.float32)).to(dev), (H, H))
            ok = ((cam - raft_f).norm(dim=1, keepdim=True) < agree_px).float()
            mv = ok * cam + (1 - ok) * raft_f
            agree.append(ok.mean().item())
        out[name] = resize_flow(mv, (H // 2, H // 2)).cpu().numpy().astype(np.float16)
    q = (H // 4, H // 4)
    out["flow"] = torch.cat((resize_flow(f_ab, q), resize_flow(f_ba, q)), 1).cpu().numpy().astype(np.float16)
    out["valid"] = torch.cat((F.interpolate(v_ab, size=q, mode="area"), F.interpolate(v_ba, size=q, mode="area")), 1) \
        .gt(0.5).cpu().numpy().astype(np.uint8)
    stats = {"motion_px": round(f_ba.norm(dim=1).mean().item(), 3), "fb_valid": round(float(out["valid"].mean()), 4),
             "cam_agree": round(float(np.mean(agree)), 4) if agree else ""}
    return out, stats


# ---------------------------------------------------------------------------
# Training data: LR made on the fly with jitter, plus augmentations
# ---------------------------------------------------------------------------

def halton(i, base):
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def jittered_lr(hr, jitter, scale=SCALE):
    """Nearest sampling of a (K, C, H, W) HR tensor onto the LR grid, shifted by a sub-pixel jitter per frame
    (in LR pixels): like a game rendering at the lower resolution with TAA jitter, so aliased and not blurred."""
    K, C, H, W = hr.shape
    h, w = int(round(H / scale)), int(round(W / scale))
    ys, xs = torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32)
    out = []
    for k in range(K):
        sy = ((ys + 0.5 + jitter[k, 1]) * scale - 0.5).round().clamp(0, H - 1).long()
        sx = ((xs + 0.5 + jitter[k, 0]) * scale - 0.5).round().clamp(0, W - 1).long()
        out.append(hr[k][:, sy][:, :, sx])
    return torch.stack(out)


def _flip_vec(v, axis):
    v = v.flip(-1 if axis == "x" else -2).clone()
    v[:, 0 if axis == "x" else 1] *= -1
    return v


def _rot90_vec(v):
    """torch.rot90(k=1) of the grid (counter-clockwise on screen) with the vectors turned the same way."""
    v = torch.rot90(v, 1, (-2, -1))
    x, y = v[:, 0].clone(), v[:, 1].clone()
    v = v.clone()
    v[:, 0], v[:, 1] = y, -x
    return v


class SeqDataset(torch.utils.data.Dataset):
    """Synthetic sequences (NVIDIA SDG) with teacher labels, as model inputs and targets."""

    def __init__(self, rows, train=True, aug=None):
        self.rows, self.train = rows, train
        self.aug = dict(flip=True, rot=True, reverse=True, color=0.1, noise=(0.01, 0.02), mv_noise=0.5,
                        mv_drop=0.1, depth_drop=0.15)
        if aug:
            self.aug.update(aug)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = random.Random() if self.train else random.Random(zlib.crc32(r["seq_id"].encode()))
        s = np.load(SEQ / f"{r['seq_id']}.npz")
        lab = np.load(LABELS / f"{r['seq_id']}.npz")
        hr = torch.from_numpy(s["hr"]).permute(0, 3, 1, 2).float() / 255
        depth = torch.from_numpy(s["depth"].astype(np.float32))[:, None]
        mv_b = torch.from_numpy(lab["mv_bwd"].astype(np.float32))
        mv_f = torch.from_numpy(lab["mv_fwd"].astype(np.float32))
        flow = torch.from_numpy(lab["flow"].astype(np.float32))
        valid = torch.from_numpy(lab["valid"].astype(np.float32))
        depth_ok = bool(s["depth_ok"])
        A = self.aug if self.train else {}
        if A.get("reverse") and rng.random() < 0.5:          # play backwards: swap the vector directions
            hr, depth = hr.flip(0), depth.flip(0)
            mv_b, mv_f = mv_f.flip(0), mv_b.flip(0)
            flow = torch.cat((flow[:, 2:4], flow[:, 0:2]), 1).flip(0)
            valid = valid[:, [1, 0]].flip(0)
        vecs = [mv_b, mv_f, flow[:, 0:2], flow[:, 2:4]]
        if A.get("flip") and rng.random() < 0.5:
            hr, depth, valid = hr.flip(-1), depth.flip(-1), valid.flip(-1)
            vecs = [_flip_vec(v, "x") for v in vecs]
        if A.get("flip") and rng.random() < 0.5:
            hr, depth, valid = hr.flip(-2), depth.flip(-2), valid.flip(-2)
            vecs = [_flip_vec(v, "y") for v in vecs]
        if A.get("rot") and rng.random() < 0.5:
            hr, depth, valid = (torch.rot90(x, 1, (-2, -1)) for x in (hr, depth, valid))
            vecs = [_rot90_vec(v) for v in vecs]
        mv_b, mv_f = vecs[0], vecs[1]
        flow = torch.cat((vecs[2], vecs[3]), 1)
        if A.get("color"):
            c = A["color"]
            tint = torch.tensor([1 + rng.uniform(-c / 2, c / 2) for _ in range(3)]).view(1, 3, 1, 1)
            hr = (hr * (1 + rng.uniform(-c, c)) * tint).clamp(0, 1)
        start = rng.randrange(1, 10000) if self.train else 1
        jitter = torch.tensor([[halton(start + k, 2) - 0.5, halton(start + k, 3) - 0.5] for k in range(SEQ_LEN)])
        real = list(REAL)
        lr = jittered_lr(hr[real], jitter[real])
        ld = jittered_lr(depth[real], jitter[real])
        if A.get("noise"):
            lr = (lr + torch.randn_like(lr) * rng.uniform(*A["noise"])).clamp(0, 1)
        h = lr.shape[-1]
        mv_lr = torch.zeros(len(real), 2, h, h)
        mv_lr[1:] = resize_flow(mv_b, (h, h))
        flag = torch.ones(len(real))
        flag[0] = 0
        if A.get("mv_noise"):
            mv_lr[1:] += (torch.rand(len(real) - 1, 2, 1, 1) * 2 - 1) * A["mv_noise"]
        if A.get("mv_drop") and rng.random() < A["mv_drop"]:
            flag[:] = 0
            mv_lr.zero_()
        if not depth_ok or (A.get("depth_drop") and rng.random() < A["depth_drop"]):
            ld = torch.zeros_like(ld)
        return {"lr": lr, "depth": ld, "mv": mv_lr, "mv_flag": flag, "jitter": jitter[real],
                "hr_real": hr[real], "hr_mid": hr[list(MIDS)], "flow": flow, "flow_valid": valid,
                "flow_ok": torch.tensor(1.0), "src": r["seq_id"]}


class UnrealSeqDataset(torch.utils.data.Dataset):
    """Your own Unreal renders, for fine-tuning. One folder per shot with hr/0000.png... (1080p), lr/0000.png...
    (the real jittered 720p render), aux/0000.npz (depth: device depth at 720p; mv: (2, h, w) 720p pixels pointing
    to the previous rendered frame) and jitter.csv (frame, jx, jy in 720p pixels). The root holds fgsr_unreal.json.
    Engines give only backward vectors, so there's no time reversal here, and no teacher flow."""

    def __init__(self, roots, train=True, hr_crop=HR_CROP):
        self.items = []
        for root in roots:
            for d in sorted(p for p in Path(root).iterdir() if (p / "hr").is_dir()):
                n = len(list((d / "hr").glob("*.png")))
                for st in range(0, n - SEQ_LEN + 1, SEQ_LEN):
                    self.items.append((d, st))
        self.train, self.hr_crop = train, hr_crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d, st = self.items[i]
        rng = random.Random() if self.train else random.Random(i)
        jit = {int(r["frame"]): (float(r["jx"]), float(r["jy"])) for r in read_csv(d / "jitter.csv")}

        def rd(p):
            return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        idx = list(range(st, st + SEQ_LEN))
        hr_full = [rd(d / "hr" / f"{k:04d}.png") for k in idx]
        H, W = hr_full[0].shape[:2]
        c, lc = self.hr_crop, int(self.hr_crop / SCALE)
        ly = rng.randrange(0, int(H / SCALE) - lc + 1) // 2 * 2     # even LR offsets land on whole HR pixels at 1.5x
        lx = rng.randrange(0, int(W / SCALE) - lc + 1) // 2 * 2
        y0, x0 = int(ly * SCALE), int(lx * SCALE)
        hr = torch.stack([torch.from_numpy(f[y0:y0 + c, x0:x0 + c].copy()) for f in hr_full]).permute(0, 3, 1, 2).float() / 255
        real = list(REAL)

        def aux(k):
            a = np.load(d / "aux" / f"{k:04d}.npz")
            return (torch.from_numpy(a["depth"][ly:ly + lc, lx:lx + lc].astype(np.float32))[None],
                    torch.from_numpy(a["mv"][:, ly:ly + lc, lx:lx + lc].astype(np.float32)))

        lr = [torch.from_numpy(rd(d / "lr" / f"{idx[k]:04d}.png")[ly:ly + lc, lx:lx + lc].copy()).permute(2, 0, 1).float() / 255
              for k in real]
        depth = [aux(idx[k])[0] for k in real]
        # engine vectors go one rendered frame back; real frames are 2 apart, so chain two steps
        mv2 = [torch.zeros(2, lc, lc)]
        for j in range(1, len(real)):
            k = idx[real[j]]
            m1, m0 = aux(k)[1][None], aux(k - 1)[1][None]
            mv2.append((m1 + backwarp(m0, m1))[0])
        q = lc // 4
        return {"lr": torch.stack(lr), "depth": torch.stack(depth), "mv": torch.stack(mv2),
                "mv_flag": torch.tensor([0.0] + [1.0] * (len(real) - 1)),
                "jitter": torch.tensor([jit.get(idx[k], (0.0, 0.0)) for k in real], dtype=torch.float32),
                "hr_real": hr[real], "hr_mid": hr[list(MIDS)],
                "flow": torch.zeros(len(real) - 1, 4, q, q), "flow_valid": torch.zeros(len(real) - 1, 2, q, q),
                "flow_ok": torch.tensor(0.0), "src": f"{d.name}_{st}"}


def split_by_clip(rows, val_frac=0.1, seed=0):
    """Train/validation split by clip, so sequences of one clip never land on both sides."""
    clips = sorted({r["clip_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(clips)
    n_val = max(1, round(len(clips) * val_frac)) if len(clips) > 1 else 0
    val = set(clips[:n_val])
    return [r for r in rows if r["clip_id"] not in val], [r for r in rows if r["clip_id"] in val]


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------

def charb(a, b, mask=None, eps=1e-3):
    e = torch.sqrt((a - b) ** 2 + eps * eps)
    if mask is None:
        return e.mean()
    m = mask.expand_as(e)
    return (e * m).sum() / m.sum().clamp_min(1)


def laplacian_l1(a, b, levels=3):
    loss = 0.0
    for _ in range(levels):
        da, db = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        la = a - F.interpolate(da, size=a.shape[-2:], mode="bilinear", align_corners=False)
        lb = b - F.interpolate(db, size=b.shape[-2:], mode="bilinear", align_corners=False)
        loss = loss + (la - lb).abs().mean()
        a, b = da, db
    return loss


def psnr(a, b):
    mse = F.mse_loss(a.float().clamp(0, 1), b.float().clamp(0, 1), reduction="none").flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(win=11, sigma=1.5, ch=3, device="cpu"):
    x = torch.arange(win, dtype=torch.float32, device=device) - win // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(ch, 1, win, win).contiguous()


def ssim(a, b):
    a, b = a.float().clamp(0, 1), b.float().clamp(0, 1)
    g = a.shape[1]
    w = _gauss(ch=g, device=a.device)
    pad, C1, C2 = 5, 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = F.conv2d(a, w, padding=pad, groups=g), F.conv2d(b, w, padding=pad, groups=g)
    s_aa = F.conv2d(a * a, w, padding=pad, groups=g) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, padding=pad, groups=g) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=pad, groups=g) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return m.flatten(1).mean(1)


class Perceptual(nn.Module):
    """LPIPS (AlexNet). Falls back to a gradient-difference proxy if lpips can't load (smoke test, offline)."""

    def __init__(self, dev):
        super().__init__()
        self.real = False
        if not SMOKE:
            try:
                import lpips
                self.net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
                for p in self.net.parameters():
                    p.requires_grad_(False)
                self.real = True
            except Exception as e:  # pragma: no cover
                print("LPIPS unavailable, using a proxy:", e)

    def forward(self, a, b):
        if self.real:
            return self.net(a.float() * 2 - 1, b.float() * 2 - 1).flatten(1).mean(1)
        ga = (a[..., 1:, :] - a[..., :-1, :]).abs().mean((1, 2, 3))
        gb = (b[..., 1:, :] - b[..., :-1, :]).abs().mean((1, 2, 3))
        return (a - b).abs().mean((1, 2, 3)) + (ga - gb).abs()


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _flat(x):
    return x.flatten(0, 1)


def run_stage(model, b, stage):
    """Runs one batch the way a training stage needs. Returns predictions."""
    H = b["hr_real"].shape[-1]
    if stage == "S1":                       # upscaler only; history moved by the given motion vectors
        B, K = b["lr"].shape[:2]
        outs = []
        for k in range(K):
            if k == 0:
                hist = F.interpolate(b["lr"][:, 0], size=(H, H), mode="bilinear", align_corners=False)
                conf = torch.zeros_like(b["depth"][:, 0])
            else:
                flag = b["mv_flag"][:, k].view(B, 1, 1, 1)
                hist = backwarp(outs[-1], resize_flow(b["mv"][:, k] * flag, (H, H)))
                conf = flag.expand_as(b["depth"][:, k])
            outs.append(model.sr(b["lr"][:, k], b["depth"][:, k], hist, conf, b["jitter"][:, k]))
        return {"hr": torch.stack(outs, 1)}
    if stage == "S2":                       # flow + generation, from the true real frames
        return model.synth_from_gt(b["lr"], b["depth"], b["mv"], b["mv_flag"], b["hr_real"])
    return model.forward_sequence(b["lr"], b["depth"], b["mv"], b["mv_flag"], b["jitter"], (H, H))


def compute_loss(pred, b, w, perc=None):
    """w: weights (lap, flow, temporal, lpips). Returns (total, parts as floats)."""
    parts, total = {}, 0.0
    H = b["hr_real"].shape[-1]
    if "hr" in pred:
        parts["real"] = charb(pred["hr"], b["hr_real"]) + w["lap"] * laplacian_l1(_flat(pred["hr"]), _flat(b["hr_real"]))
        total = total + parts["real"]
    if "mid" in pred:
        parts["mid"] = charb(pred["mid"], b["hr_mid"]) + w["lap"] * laplacian_l1(_flat(pred["mid"]), _flat(b["hr_mid"]))
        total = total + parts["mid"]
    ok = b["flow_ok"].view(-1, 1, 1, 1, 1)
    if "flows" in pred and w.get("flow", 0) > 0 and ok.sum() > 0:
        q = pred["flows"].shape[-2:]
        J = b["flow"].shape[1]
        tf = torch.stack([torch.cat((resize_flow(b["flow"][:, j, 0:2], q), resize_flow(b["flow"][:, j, 2:4], q)), 1)
                          for j in range(J)], 1)
        vm = F.interpolate(_flat(b["flow_valid"]), size=q, mode="nearest").view(-1, J, 2, *q) * ok
        m = torch.cat((vm[:, :, 0:1].expand(-1, -1, 2, -1, -1), vm[:, :, 1:2].expand(-1, -1, 2, -1, -1)), 2)
        parts["flow"] = charb(pred["flows"], tf, m) * w["flow"]
        total = total + parts["flow"]
    if "hr" in pred and w.get("temporal", 0) > 0 and pred["hr"].shape[1] > 1 and ok.sum() > 0:
        K = pred["hr"].shape[1]
        f10 = torch.stack([resize_flow(b["flow"][:, j, 2:4], (H, H)) for j in range(K - 1)], 1)
        occ = torch.stack([F.interpolate(b["flow_valid"][:, j, 1:2], size=(H, H), mode="nearest")
                           for j in range(K - 1)], 1) * ok
        wp = backwarp(_flat(pred["hr"][:, :-1]), _flat(f10)).view_as(pred["hr"][:, 1:])
        wg = backwarp(_flat(b["hr_real"][:, :-1]), _flat(f10)).view_as(b["hr_real"][:, 1:])
        parts["temporal"] = charb(pred["hr"][:, 1:] - wp, b["hr_real"][:, 1:] - wg, occ) * w["temporal"]
        total = total + parts["temporal"]
    if perc is not None and w.get("lpips", 0) > 0:
        lp = 0.0
        if "hr" in pred:
            lp = lp + perc(_flat(pred["hr"]), _flat(b["hr_real"])).mean()
        if "mid" in pred:
            lp = lp + perc(_flat(pred["mid"]), _flat(b["hr_mid"])).mean()
        parts["lpips"] = lp * w["lpips"]
        total = total + parts["lpips"]
    return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in parts.items()}


@torch.no_grad()
def baselines(b):
    """Bilinear upscaling for real frames, and a 50/50 blend of the true neighbours for generated frames."""
    H = b["hr_real"].shape[-1]
    up = F.interpolate(_flat(b["lr"]), size=(H, H), mode="bilinear", align_corners=False)
    blend = 0.5 * (b["hr_real"][:, :-1] + b["hr_real"][:, 1:])
    return psnr(up, _flat(b["hr_real"])).mean().item(), psnr(_flat(blend), _flat(b["hr_mid"])).mean().item()


def fit_status(hist, patience=3, gap_warn_db=1.0):
    """Judges the fit from this stage's epochs. Each row needs train_psnr, val_psnr, train_loss, val_loss and base
    (the simple baseline's PSNR: bilinear upscaling or a 50/50 blend). PSNR is the "accuracy" here: dB, higher is
    better. Returns (label, explanation)."""
    if len(hist) < 2:
        return "WARMING UP", "Need two epochs in this stage before judging the fit."
    best_i = max(range(len(hist)), key=lambda i: hist[i]["val_psnr"])
    since = len(hist) - 1 - best_i
    last, prev = hist[-1], hist[-2]
    gap = last["train_psnr"] - last["val_psnr"]
    base = last.get("base", float("nan"))
    nan = float("nan")
    vl = [r.get("val_loss", nan) for r in hist]
    tl = [r.get("train_loss", nan) for r in hist]
    vl_up = len(hist) >= 3 and vl[-1] > vl[-2] > vl[-3]       # False if any is nan
    tl_down = len(hist) >= 3 and tl[-1] < tl[-3]
    if (since >= patience and last["train_psnr"] > hist[best_i]["train_psnr"] + 0.1) or (vl_up and tl_down and since >= 2):
        return "OVERFITTING", (f"Training keeps getting better but validation hasn't improved for {since} epochs "
                               f"(train {gap:+.2f} dB above validation). The best checkpoint is kept and the stage "
                               "ends; more clips or stronger augmentation would help.")
    if math.isfinite(base) and last["val_psnr"] < base and last["train_psnr"] < base + 0.5:
        return "UNDERFITTING", (f"Train ({last['train_psnr']:.2f} dB) and validation ({last['val_psnr']:.2f} dB) are both "
                                f"still at or below the simple baseline ({base:.2f} dB). Normal in the first epochs; if "
                                "it lasts, train longer, raise LR or use SIZE = \"std\".")
    if gap > gap_warn_db:
        return "STARTING TO OVERFIT", f"Training is {gap:.2f} dB above validation. Watch the next epochs."
    if since >= patience:
        return "PLATEAU", f"No validation gain for {since} epochs; this stage ends early."
    trend = "improving" if last["val_psnr"] >= prev["val_psnr"] else "dipped this epoch"
    return "GOOD FIT", f"Train and validation move together (gap {gap:+.2f} dB); validation {trend}."


# ---------------------------------------------------------------------------
# Test-only data (QRISP): research use only, never trained on
# ---------------------------------------------------------------------------

def find_frame_dirs(root, min_frames=SEQ_LEN):
    """Guesses the layout: any folder holding at least SEQ_LEN images whose names sort as frames."""
    dirs = sorted({p.parent for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXT})
    return [d for d in dirs if sum(p.suffix.lower() in IMAGE_EXT for p in d.iterdir()) >= min_frames]


@torch.no_grad()
def eval_frame_dir(model, d, dev, max_seqs=4):
    """RGB-only test on a folder of frames: no depth and no motion vectors (flag 0), the hardest case."""
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXT)
    res = []
    for st in list(range(0, len(files) - SEQ_LEN + 1, SEQ_LEN))[:max_seqs]:
        fr = [cv2.cvtColor(cv2.imread(str(files[st + k])), cv2.COLOR_BGR2RGB) for k in range(SEQ_LEN)]
        c = min(fr[0].shape[:2]) // 48 * 48
        hr = torch.stack([torch.from_numpy(f[:c, :c].copy()) for f in fr]).permute(0, 3, 1, 2).float() / 255
        jitter = torch.tensor([[halton(k + 1, 2) - 0.5, halton(k + 1, 3) - 0.5] for k in range(SEQ_LEN)])
        real = list(REAL)
        lr = jittered_lr(hr[real], jitter[real])[None].to(dev)
        n, h = lr.shape[1], lr.shape[-1]
        r = model.forward_sequence(lr, torch.zeros(1, n, 1, h, h, device=dev), torch.zeros(1, n, 2, h, h, device=dev),
                                   torch.zeros(1, n, device=dev), jitter[real][None].to(dev), (c, c))
        res.append({"dir": str(d), "start": st, "psnr_real": psnr(r["hr"][0].cpu(), hr[real]).mean().item(),
                    "psnr_mid": psnr(r["mid"][0].cpu(), hr[list(MIDS)]).mean().item()})
    return res


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_onnx(model, out_dir, lr_hw=(720, 1280), hr_hw=(1080, 1920)):
    """Exports the four graphs at the shipping resolution (opset 17), as the run-time hook calls them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = model.float().cpu().eval()
    h, w = lr_hw
    H, W = hr_hw
    rgbd = torch.rand(1, 4, h, w)
    with torch.no_grad():
        f4, f8 = m.enc(rgbd)
        mv8, mv4 = torch.zeros(1, 3, h // 8, w // 8), torch.zeros(1, 3, h // 4, w // 4)
        flows, conf = m.flow(f4, f8, f4, f8, mv8, mv4)
    hr = torch.rand(1, 3, H, W)
    jobs = {
        "encoder": (m.enc, (rgbd,), ["rgbd"], ["f4", "f8"]),
        "flow": (m.flow, (f4, f8, f4, f8, mv8, mv4), ["f4_0", "f8_0", "f4_1", "f8_1", "mv8", "mv4"], ["flows", "conf"]),
        "sr": (m.sr, (rgbd[:, :3], rgbd[:, 3:], hr, F.interpolate(conf, size=(h, w)), torch.zeros(1, 2)),
               ["rgb720", "depth720", "hist1080_warped", "conf", "jitter"], ["out1080"]),
        "synth": (m.synth, (hr, hr, f4, f4, flows, conf, torch.full((1, 1, 1, 1), 0.5)),
                  ["hr0", "hr1", "f4_0", "f4_1", "flows", "conf", "t"], ["mid1080"]),
    }
    paths = {}
    for name, (mod, args, ins, outs) in jobs.items():
        p = out_dir / f"{name}.onnx"
        kw = dict(input_names=ins, output_names=outs, opset_version=17)
        try:
            torch.onnx.export(mod, args, str(p), dynamo=False, **kw)
        except TypeError:  # older torch without the dynamo switch
            torch.onnx.export(mod, args, str(p), **kw)
        paths[name] = p
    return paths
