"""Builds the three Kaggle notebooks (kaggle/) and their Colab versions (colab/) from the cell sources below.

Each notebook writes models/fgsr_model.py and kaggle/fg_common.py into hidden cells (%%writefile), so a notebook
runs on its own without attaching the repo. The Colab versions differ only where Colab differs: they mount Google
Drive and keep everything in MyDrive/frame-gen, so a cut session loses nothing (see COLAB_TEXT below).
Edit those two files or the cells here, then run:
    python kaggle/make_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
MODEL = (HERE.parent / "models" / "fgsr_model.py").read_text()
COMMON = (HERE / "fg_common.py").read_text()


def nb(cells, target="kaggle", gpu=True):
    n = nbf.v4.new_notebook()
    n.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
    if target == "kaggle":
        n.metadata["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    else:
        n.metadata["colab"] = {"provenance": []}
        if gpu:
            n.metadata["accelerator"] = "GPU"
            n.metadata["colab"]["gpuType"] = "T4"
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        if kind == "md":
            out.append(nbf.v4.new_markdown_cell(src))
        else:
            c = nbf.v4.new_code_cell(src)
            if kind == "hidden":
                c.metadata = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
            out.append(c)
    n.cells = out
    return n


COLAB_MOUNT = [
    ("code", """
# Keep everything in Google Drive, so a cut Colab session loses nothing
import os, importlib.util
if importlib.util.find_spec("google.colab") and os.environ.get("FG_SMOKE") != "1":
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ.setdefault("FG_WORK", "/content/drive/MyDrive/frame-gen")
    print("working folder:", os.environ["FG_WORK"])
"""),
]

HELPERS = [
    ("md", "Model and helper code shared by all three notebooks (written from `models/fgsr_model.py` and "
           "`kaggle/fg_common.py` in the repo; no need to read it)."),
    ("hidden", "%%writefile fgsr_model.py\n" + MODEL),
    ("hidden", "%%writefile fg_common.py\n" + COMMON),
    ("code", """
import os, sys, time, json, random, shutil, math
from pathlib import Path
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import importlib, fgsr_model, fg_common as fg
importlib.reload(fgsr_model); importlib.reload(fg)
fg.ensure_dirs()
print("work dir:", fg.WORK, "| smoke test:", fg.SMOKE, "| GPUs:",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "none")
"""),
]

# ---------------------------------------------------------------------------
NB1 = [
    ("md", """
# 1. Setup and data

Builds the training sequences for FGSR-860 (frame generation + detail upscaling, under 1M parameters).

**Source:** NVIDIA's PhysicalAI digital-human scenes on Hugging Face (`nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes`,
OpenMDW 1.1). Every clip has 1080p video at 30 fps, lossless metric depth and the camera for every frame. The shards are
about 210 GB each, so this notebook streams them and keeps only what it needs.

**What it saves**, in `/kaggle/working/fg_data`:
- one `.npz` per sequence: 7 frames at 30 fps, a 288 x 288 crop at 720p scale, device-style depth, and camera-only
  motion vectors between the real frames (frames 0, 2, 4, 6; the model has to generate 1, 3 and 5);
- `index.csv` (one row per sequence) and `clips.csv` (one row per clip: did depth and camera parse, which camera
  convention fitted).

**Run the probe cell first.** The depth and camera file formats aren't documented in enough detail to be sure of the
parser, so the probe prints the first sample's files, its camera json outline and what the parser made of them.
If `clips.csv` shows `cam = none` or `depth_kind` looks wrong for most clips, fix `parse_camera` or `_depth_scale` in
`fg_common.py` before the long run. Clips where they fail are still used, with RAFT-only motion vectors.

**Your Unreal renders** (for fine-tuning in notebook 3) and **QRISP** (test only) are attached as inputs; this notebook
just checks it can find them. The layout is in `kaggle/README.md`.

**Kaggle settings:** Accelerator *GPU T4 x2*, Internet *on*. If the dataset asks you to accept its terms, accept them on
its Hugging Face page and add your token under *Add-ons > Secrets* as `HF_TOKEN`. To keep the output, use
*Save Version > Save & Run All*, then attach this notebook's output to notebook 2.
"""),
    ("code", """
# Settings
MAX_CLIPS = 300        # clips to use; 300 x 10 sequences is about 3,000 sequences, roughly 4 to 5 GB
SEQ_PER_CLIP = 10      # sequences cut from each clip, spread over its first MAX_FRAMES frames
MAX_FRAMES = 600       # frames read from each clip (20 s at 30 fps)
FRAME_STEP = 1         # 1 = consecutive 30 fps frames, so real frames are 15 fps apart (harder than 2x from 45 fps)
SHARDS_TO_TRY = 3      # shards to stream, in order, until MAX_CLIPS is reached (each is about 210 GB for 200 clips)
BUFFER_GB = 8          # disk for parts of a clip that arrive before the rest of it
"""),
    ("code", """
import os
if os.environ.get("FG_SMOKE") != "1":
    !pip install -q huggingface_hub
"""),
    *HELPERS,
    ("code", """
found = fg.find_inputs()
for k, v in found.items():
    print(f"  {k:12s}", (f"{len(v)} found" if isinstance(v, list) else (v or "-")))

if fg.SMOKE:      # a tiny fake shard and a fake Unreal export, so the whole notebook runs on a CPU
    found["local_tars"] = [fg.make_smoke_shard(fg.WORK / "smoke_shard.tar")]
    found["unreal_dirs"] = [fg.make_smoke_unreal(fg.WORK / "smoke_unreal")]

def sample_source(max_samples):
    \"\"\"Attached .tar shards first (if you uploaded some), then streaming from Hugging Face.\"\"\"
    n = 0
    for t in found["local_tars"]:
        for s in fg.stream_local_tar(t, max_samples - n, fg.TMP, BUFFER_GB):
            yield s; n += 1
        if n >= max_samples: return
    if fg.SMOKE: return
    shards = fg.list_dataset_shards()
    print(len(shards), "shards in the dataset")
    for sh in shards[:SHARDS_TO_TRY]:
        for s in fg.stream_shard(sh, max_samples - n, fg.TMP, buffer_gb=BUFFER_GB):
            yield s; n += 1
        if n >= max_samples: return
"""),
    ("md", """
## Probe: what the real files look like

Reads the first sample and prints its file names, the depth json, the camera json outline, what the parser made of them,
and the video formats. It also cuts that clip, so nothing is wasted.
"""),
    ("code", """
writer = fg.SequenceWriter(seq_per_clip=SEQ_PER_CLIP, max_frames=MAX_FRAMES, frame_step=FRAME_STEP)
print("already done:", writer.count, "sequences from", len(writer.done), "clips")
if found["index_csv"] and writer.count == 0:
    fg.adopt_input_dir(found["index_csv"].parent, fg.DATA)
    writer = fg.SequenceWriter(seq_per_clip=SEQ_PER_CLIP, max_frames=MAX_FRAMES, frame_step=FRAME_STEP)
    print("continuing from the attached fg_data:", writer.count, "sequences")
src = sample_source(MAX_CLIPS)
first = next(src, None)
if first is None:
    print("No samples. Check Internet is on and HF_TOKEN is set if the dataset asks for it.")
else:
    fg.probe_sample(first)
    print("sequences from this clip:", writer.add_sample(first))
    print(fg.read_csv(fg.DATA / "clips.csv")[-1])
"""),
    ("md", """
## Build the dataset

Resumable: clips already in `clips.csv` are skipped. Kaggle keeps about 20 GB of output, and 3,000 sequences take
about 4 to 5 GB.
"""),
    ("code", """
from tqdm.auto import tqdm
bar = tqdm(total=MAX_CLIPS, initial=len(writer.done), desc="clips")
t0 = time.time()
for s in src:
    if len(writer.done) >= MAX_CLIPS:
        break
    try:
        writer.add_sample(s)
    except Exception as e:
        print("skipped", s["uuid"], "-", str(e)[:200])
    bar.update(1)
bar.close()
src.close()          # stops the download and deletes any parts still waiting on disk
print(f"{writer.count} sequences from {len(writer.done)} clips in {(time.time() - t0) / 60:.1f} min")
"""),
    ("code", """
import pandas as pd
clips = pd.read_csv(fg.DATA / "clips.csv")
idx = pd.read_csv(fg.DATA / "index.csv")
print("clips:", len(clips), "| sequences:", len(idx))
print("camera convention found:\\n", clips.cam.value_counts().to_string())
print("depth read as:\\n", clips.depth_kind.value_counts().to_string())
print("sequences with camera vectors:", int(idx.cam_ok.sum()), "| with depth:", int(idx.depth_ok.sum()))
size = sum(p.stat().st_size for p in fg.SEQ.glob("*.npz")) / 1e9
print(f"on disk: {size:.2f} GB")
display(clips.head(10))
"""),
    ("md", "## Unreal renders and QRISP (only checked here)"),
    ("code", """
if found["unreal_dirs"]:
    ud = fg.UnrealSeqDataset(found["unreal_dirs"], train=False)
    print("Unreal sequences:", len(ud))
    if len(ud):
        b = ud[0]
        print({k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)})
else:
    print("No Unreal renders attached (look for fgsr_unreal.json). Notebook 3 skips fine-tuning stage S4.")
print("QRISP:", found["qrisp_root"] or "not attached (test only, research use only)")
"""),
    ("md", "## Quick check: the model runs on one sequence"),
    ("code", """
m = fg.FGSR("std")
print({n: fg.count_params(getattr(m, n)) for n in ("enc", "flow", "sr", "synth")}, "total", fg.count_params(m))
r = idx.iloc[0]
s = np.load(fg.SEQ / f"{r.seq_id}.npz")
hr = torch.from_numpy(s["hr"]).permute(0, 3, 1, 2).float()[list(fg.REAL)] / 255
jit = torch.zeros(len(fg.REAL), 2)
lr = fg.jittered_lr(hr, jit)
h = lr.shape[-1]
with torch.no_grad():
    out = m.forward_sequence(lr[None], torch.zeros(1, 4, 1, h, h), torch.zeros(1, 4, 2, h, h), torch.zeros(1, 4), jit[None],
                             hr.shape[-2:])
print({k: tuple(v.shape) for k, v in out.items()})
fg.log_event("phase", name="data_ready", sequences=int(len(idx)), clips=int(len(clips)))
"""),
]

# ---------------------------------------------------------------------------
NB2 = [
    ("md", """
# 2. Teacher labels (RAFT)

For every sequence, RAFT (torchvision's `raft_large`, BSD-3 code; check the weights' training-data terms before any
commercial use) works out the motion between neighbouring real frames, both ways. From that the notebook saves:

- **teacher flow** F01 and F10 at 1/4 resolution, with a forward-backward check that marks occluded pixels, so the
  model's flow head can be distilled and the temporal loss can skip occlusions;
- **engine-like motion vectors** at 1/2 resolution: the camera-only vectors from notebook 1 wherever they agree with RAFT
  to within `AGREE_PX`, and RAFT elsewhere. Camera-only vectors are wrong on the moving people; a game's vectors aren't,
  so this mix is closer to what the model will get from a game.

Attach notebook 1's output. Resumable: sequences already in `labels/labels.csv` are skipped.
"""),
    ("code", """
# Settings
AGREE_PX = 1.0     # camera vectors are kept where they're within this many pixels of RAFT
BATCH_SEQS = 1     # sequences per RAFT call (each is 3 pairs both ways)
"""),
    *HELPERS,
    ("code", """
found = fg.find_inputs()
if not (fg.DATA / "index.csv").exists():
    if found["index_csv"] is None:
        raise SystemExit("Attach notebook 1's output (it has fg_data/index.csv).")
    fg.adopt_input_dir(found["index_csv"].parent, fg.DATA)
if found["labels_csv"] and not (fg.LABELS / "labels.csv").exists():
    fg.adopt_input_dir(found["labels_csv"].parent, fg.LABELS)
rows = fg.read_csv(fg.DATA / "index.csv")
done = {r["seq_id"] for r in fg.read_csv(fg.LABELS / "labels.csv")} if (fg.LABELS / "labels.csv").exists() else set()
todo = [r for r in rows if r["seq_id"] not in done]
print(len(rows), "sequences,", len(done), "already labelled,", len(todo), "to go")
"""),
    ("code", """
from tqdm.auto import tqdm
dev = fg.device()
raft, iters = fg.load_raft(dev)
FIELDS = ["seq_id", "clip_id", "motion_px", "fb_valid", "cam_agree", "cam_ok", "depth_ok"]
for r in tqdm(todo, desc="RAFT labels"):
    rec = dict(np.load(fg.SEQ / f"{r['seq_id']}.npz"))
    out, st = fg.label_sequence(raft, iters, rec, dev, AGREE_PX)
    np.savez_compressed(fg.LABELS / f"{r['seq_id']}.npz", **out)
    fg.append_csv(fg.LABELS / "labels.csv", {**r, **st}, FIELDS)
print("done")
"""),
    ("md", "## What the labels say"),
    ("code", """
import pandas as pd
lab = pd.read_csv(fg.LABELS / "labels.csv")
lab["difficulty"] = pd.cut(lab.motion_px, [-1, 2, 6, 15, 1e9], labels=["still", "small", "medium", "large"])
print(lab.difficulty.value_counts().sort_index().to_string())
print(f"mean motion {lab.motion_px.mean():.2f} px | not occluded {lab.fb_valid.mean():.1%}")
if lab.cam_agree.notna().any():
    print(f"camera vectors agree with RAFT on {lab.cam_agree.mean():.1%} of pixels (low on people is expected)")
lab.to_csv(fg.LABELS / "labels.csv", index=False)
fg.log_event("phase", name="labels_ready", sequences=int(len(lab)), mean_motion=float(lab.motion_px.mean()))
display(lab.head())
"""),
]

# ---------------------------------------------------------------------------
NB3 = [
    ("md", """
# 3. Train FGSR-860

Trains the four small graphs (encoder, flow, upscaler, generator) in stages, then exports them to ONNX for the 860M.

| Stage | Trains | On | Losses |
|---|---|---|---|
| S1 | upscaler only; history moved by the given motion vectors | synthetic | Charbonnier + Laplacian, temporal |
| S2 | encoder, flow, generator; true real frames as its inputs | synthetic | Charbonnier + Laplacian on generated frames, flow distillation from RAFT |
| S3 | everything together, run over the sequence like the game hook | synthetic | all of the above; LPIPS in the last third |
| S4 | everything, lower learning rate | your Unreal renders (only if attached) | as S3 without RAFT terms |

Low-resolution frames are made on the fly by nearest sampling with Halton jitter (aliased like a game, not blurred).
Augmentation: flips and 90 degree turns (vectors turned too), playing backwards (synthetic only), colour and exposure,
1 to 2% noise, motion-vector noise, 10% of sequences with no motion vectors, depth dropped 15% of the time.
The split is by clip (10% of clips held out for validation).

**What you see each epoch:** one line per epoch with the training and validation loss, training and validation PSNR,
validation SSIM, the simple baseline, and a verdict on the fit, plus a plot of all of it. There is no "accuracy" for
images; PSNR (dB, higher is better) plays that part and SSIM (0 to 1, higher is better) checks structure. The baselines
are bilinear upscaling for real frames and a 50/50 blend of the true neighbours for generated frames: the model is
only useful once validation is above them. The verdict reads:
- **UNDERFITTING**: train and validation both at or below the baseline. Normal for the first epochs.
- **GOOD FIT**: train and validation rise together.
- **STARTING TO OVERFIT**: train is more than 1 dB above validation.
- **OVERFITTING**: train keeps improving while validation stalls or its loss rises; the stage stops and keeps its best weights.
- **PLATEAU**: no validation gain for 3 epochs; the stage stops.
LPIPS (lower is better) is added at the end.

**Kaggle:** attach notebooks 1 and 2's outputs. Checkpoints every epoch and every `CKPT_EVERY_MIN` minutes; it stops
before the 12-hour limit and resumes from `runs/last.pt` (attach this notebook's output and run again).

"""),
    ("code", """
# Settings
import os
SIZE = "std"              # "std" (311k parameters) or "lite" (139k)
BATCH = 8                 # fits one T4 (16 GB); lower it if you run out of GPU memory
WORKERS = min(4, os.cpu_count() or 2)   # data-loading processes
LR = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = {"S1": 6, "S2": 8, "S3": 12, "S4": 4}
LOSS_W = {"lap": 0.5, "flow": 0.05, "temporal": 0.5, "lpips": 0.05}
TIME_BUDGET_H = 11.3      # stop and save before Kaggle's 12-hour limit
CKPT_EVERY_MIN = 15       # also save mid-epoch this often, so a cut session loses at most this much
USE_QRISP_TEST = False    # QRISP is research use only: test with it, never train on it
QRISP_RESEARCH_USE_OK = False   # set True only if your use of QRISP is research use
"""),
    ("code", """
import os
if os.environ.get("FG_SMOKE") != "1":
    !pip install -q lpips
"""),
    *HELPERS,
    ("code", """
found = fg.find_inputs()
for need, key, dst in (("notebook 1", "index_csv", fg.DATA), ("notebook 2", "labels_csv", fg.LABELS)):
    if not any(dst.glob("*.csv")):
        if found[key] is None:
            raise SystemExit(f"Attach {need}'s output.")
        fg.adopt_input_dir(found[key].parent, dst)
labelled = {r["seq_id"] for r in fg.read_csv(fg.LABELS / "labels.csv")}
rows = [r for r in fg.read_csv(fg.DATA / "index.csv") if r["seq_id"] in labelled]
tr_rows, va_rows = fg.split_by_clip(rows, val_frac=0.1)
print(f"{len(rows)} labelled sequences: {len(tr_rows)} train, {len(va_rows)} validation "
      f"({len({r['clip_id'] for r in va_rows})} clips held out)")
dev = fg.device()
pin = dev.type == "cuda"
mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=sh, num_workers=WORKERS,
                                                pin_memory=pin, drop_last=sh, persistent_workers=WORKERS > 0)
dl_tr, dl_va = mk(fg.SeqDataset(tr_rows, train=True), True), mk(fg.SeqDataset(va_rows, train=False), False)
unreal = fg.UnrealSeqDataset(found["unreal_dirs"]) if found["unreal_dirs"] else None
if fg.SMOKE and unreal is None:
    unreal = fg.UnrealSeqDataset([fg.make_smoke_unreal(fg.WORK / "smoke_unreal")])
dl_un = mk(unreal, True) if unreal is not None and len(unreal) >= BATCH else None
print("Unreal fine-tuning:", f"{len(unreal)} sequences" if dl_un else "skipped (none attached)")
"""),
    ("md", "## Model, checkpoints, scoring and the live plot"),
    ("code", """
import itertools, pandas as pd, matplotlib.pyplot as plt
from IPython.display import clear_output
fg.seed_everything(0)
model = fg.FGSR(SIZE).to(dev)
perc = fg.Perceptual(dev)
print("parameters:", fg.count_params(model))
CKPT_LAST, CKPT_BEST = fg.RUNS / "last.pt", fg.RUNS / "best.pt"
STAGES = ["S1", "S2", "S3"] + (["S4"] if dl_un else [])
TRAINS = {"S1": ["sr"], "S2": ["enc", "flow", "synth"], "S3": ["enc", "flow", "sr", "synth"], "S4": ["enc", "flow", "sr", "synth"]}
state = {"stage_i": 0, "epoch": 0, "history": [], "best": {}, "done": False, "partial": None}
if not CKPT_LAST.exists() and found["last_ckpt"]:
    shutil.copy(found["last_ckpt"], CKPT_LAST)
    for p in found["last_ckpt"].parent.glob("*"):
        if p.is_file() and not (fg.RUNS / p.name).exists():
            shutil.copy(p, fg.RUNS / p.name)
opt = sched = None
scaler = torch.amp.GradScaler("cuda", enabled=pin)

def new_opt(stage):
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for n in TRAINS[stage] for p in getattr(model, n).parameters()]
    for p in params:
        p.requires_grad_(True)
    lr = LR * (0.25 if stage == "S4" else 1.0)
    o = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS[stage] * max(1, len(dl_un if stage == "S4" else dl_tr))
    return o, torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=steps, pct_start=0.1)

def save(path):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "state": state, "size": SIZE}, path)

if CKPT_LAST.exists():
    ck = torch.load(CKPT_LAST, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); state = ck["state"]
    if state["stage_i"] >= len(STAGES):      # e.g. the Unreal renders were attached last time but not now
        state["done"] = True
    if not state["done"]:
        opt, sched = new_opt(STAGES[state["stage_i"]])
        try:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        except Exception as e:
            print("optimizer state not restored:", e)
    print(f"resumed at stage {STAGES[min(state['stage_i'], len(STAGES) - 1)]}, epoch {state['epoch']}")

def main_psnr(stage, pr, pm):
    return pr if stage == "S1" else (pm if stage == "S2" else 0.5 * (pr + pm))

def stage_w(stage, epoch):
    \"\"\"Loss weights for a stage: no LPIPS in S1 and S2, and only in the last third of S3.\"\"\"
    w = dict(LOSS_W)
    if stage in ("S1", "S2") or (stage == "S3" and epoch < EPOCHS["S3"] * 2 // 3):
        w["lpips"] = 0
    return w

def base_for(stage, br, bm):
    return main_psnr(stage, br, bm)

@torch.no_grad()
def evaluate(dl, stage, w=None, full=False, max_batches=None):
    \"\"\"Validation: loss (same weights as training), PSNR, SSIM and the baselines. full adds LPIPS.\"\"\"
    model.eval()
    agg = {k: [] for k in ("loss", "psnr_real", "psnr_mid", "base_real", "base_mid", "ssim_real", "ssim_mid", "lpips_mid")}
    for i, b in enumerate(dl):
        if max_batches and i >= max_batches:
            break
        b = fg.to_dev(b, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=pin):
            p = fg.run_stage(model, b, stage)
            if w is not None:
                agg["loss"].append(float(fg.compute_loss(p, b, w, perc if w.get("lpips", 0) > 0 else None)[0]))
        br, bm = fg.baselines(b)
        agg["base_real"].append(br); agg["base_mid"].append(bm)
        if "hr" in p:
            pr, tr = fg._flat(p["hr"]).float(), fg._flat(b["hr_real"])
            agg["psnr_real"].append(fg.psnr(pr, tr).mean().item())
            agg["ssim_real"].append(fg.ssim(pr, tr).mean().item())
        if "mid" in p:
            pm, tm = fg._flat(p["mid"]).float(), fg._flat(b["hr_mid"])
            agg["psnr_mid"].append(fg.psnr(pm, tm).mean().item())
            agg["ssim_mid"].append(fg.ssim(pm, tm).mean().item())
            if full:
                agg["lpips_mid"].append(perc(pm, tm.float()).mean().item())
    model.train()
    return {k: (float(np.mean(v)) if v else float("nan")) for k, v in agg.items()}

def live_plot(stage):
    clear_output(wait=True)
    h = pd.DataFrame(state["history"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for st, g in h.groupby("stage", sort=False):
        l = ax[0].plot(g.step, g.train_loss, "--", label=f"{st} train")[0]
        ax[0].plot(g.step, g.val_loss, "-", color=l.get_color(), label=f"{st} val")
        l = ax[1].plot(g.step, g.train_psnr, "--", label=f"{st} train")[0]
        ax[1].plot(g.step, g.val_psnr, "-", color=l.get_color(), label=f"{st} val")
        ax[1].plot(g.step, g.base, ":", color=l.get_color(), label=f"{st} baseline")
    ax[0].set_title("loss per epoch (lower is better)"); ax[0].set_yscale("log")
    ax[1].set_title("PSNR per epoch, dB (higher is better)")
    ax[2].plot(h.step, h.val_ssim_real, label="upscaled real frames"); ax[2].plot(h.step, h.val_ssim_mid, label="generated frames")
    ax[2].set_title("validation SSIM (higher is better)")
    for a in ax:
        a.set_xlabel("epoch (all stages)"); a.legend(fontsize=7)
    plt.tight_layout(); plt.show()
    for r in state["history"]:
        print(r.get("summary", ""))
    rows = [r for r in state["history"] if r["stage"] == stage]
    label, why = fg.fit_status(rows)
    print(f"\\n[{stage}] {label}: {why}")
"""),
    ("md", "## Training"),
    ("code", """
t_start = time.time()
out_of_time = lambda: (time.time() - t_start) / 3600 > TIME_BUDGET_H
last_save = time.time()
model.train()
while not state["done"] and not out_of_time():
    if state["stage_i"] >= len(STAGES):
        state["done"] = True
        break
    stage = STAGES[state["stage_i"]]
    if opt is None:
        opt, sched = new_opt(stage)
    loader = dl_un if stage == "S4" else dl_tr
    w = stage_w(stage, state["epoch"])
    part = state.get("partial") or {"steps": 0, "tr_psnr": [], "loss": 0.0, "parts": {}, "secs": 0.0}
    t_ep = time.time()
    if part["steps"]:
        print(f"{stage} epoch {state['epoch'] + 1}: resuming after {part['steps']} of {len(loader)} batches")
    cut_short = False
    for b in itertools.islice(loader, max(0, len(loader) - part["steps"])):
        b = fg.to_dev(b, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=pin):
            p = fg.run_stage(model, b, stage)
            loss, parts = fg.compute_loss(p, b, w, perc)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            pr = fg.psnr(fg._flat(p["hr"]), fg._flat(b["hr_real"])).mean().item() if "hr" in p else float("nan")
            pm = fg.psnr(fg._flat(p["mid"]), fg._flat(b["hr_mid"])).mean().item() if "mid" in p else float("nan")
        part["tr_psnr"].append(main_psnr(stage, pr, pm))
        part["loss"] += float(loss.detach())
        for k, v in parts.items():
            part["parts"][k] = part["parts"].get(k, 0) + v
        part["steps"] += 1
        if (time.time() - last_save) / 60 > CKPT_EVERY_MIN:       # mid-epoch checkpoint
            part["secs"] += time.time() - t_ep; t_ep = time.time()
            state["partial"] = part; save(CKPT_LAST); last_save = time.time()
            print(f"  checkpoint: {stage} epoch {state['epoch'] + 1}, batch {part['steps']}/{len(loader)}")
        if out_of_time():
            cut_short = True
            break
    if cut_short:                     # out of time mid-epoch: keep the partial epoch and stop
        part["secs"] += time.time() - t_ep
        state["partial"] = part; save(CKPT_LAST)
        break
    n = max(part["steps"], 1)
    v = evaluate(dl_va, stage, w)
    row = {"stage": stage, "epoch": state["epoch"] + 1, "step": len(state["history"]),
           "train_loss": part["loss"] / n, "val_loss": v["loss"],
           "train_psnr": float(np.nanmean(part["tr_psnr"])), "val_psnr": main_psnr(stage, v["psnr_real"], v["psnr_mid"]),
           "base": base_for(stage, v["base_real"], v["base_mid"]),
           "val_psnr_real": v["psnr_real"], "val_psnr_mid": v["psnr_mid"], "base_real": v["base_real"], "base_mid": v["base_mid"],
           "val_ssim_real": v["ssim_real"], "val_ssim_mid": v["ssim_mid"],
           "lr": sched.get_last_lr()[0], "minutes": (part["secs"] + time.time() - t_ep) / 60,
           **{f"loss_{k}": s / n for k, s in part["parts"].items()}}
    label, _ = fg.fit_status([r for r in state["history"] if r["stage"] == stage] + [row])
    ssim_v = np.nanmean([row["val_ssim_real"], row["val_ssim_mid"]])
    row["fit"] = label
    row["summary"] = (f"{stage} epoch {row['epoch']}/{EPOCHS[stage]} | loss train {row['train_loss']:.4f} val {row['val_loss']:.4f}"
                      f" | PSNR train {row['train_psnr']:.2f} val {row['val_psnr']:.2f} dB (baseline {row['base']:.2f})"
                      f" | SSIM val {ssim_v:.3f} | {row['minutes']:.1f} min | {label}")
    state["history"].append(row)
    state["partial"] = None
    fg.log_event("epoch", **{k: x for k, x in row.items() if k != "summary"})
    if row["val_psnr"] > state["best"].get(stage, -1e9):
        state["best"][stage] = row["val_psnr"]
        torch.save({"model": model.state_dict(), "stage": stage, "row": row, "size": SIZE}, CKPT_BEST)
        torch.save({"model": model.state_dict(), "stage": stage, "row": row, "size": SIZE}, fg.RUNS / f"best_{stage}.pt")
    state["epoch"] += 1
    if state["epoch"] >= EPOCHS[stage] or label in ("OVERFITTING", "PLATEAU"):
        if (fg.RUNS / f"best_{stage}.pt").exists():      # carry the stage's best weights forward, not its last
            model.load_state_dict(torch.load(fg.RUNS / f"best_{stage}.pt", map_location=dev, weights_only=False)["model"])
        fg.log_event("phase", name=f"{stage}_done", best=state["best"].get(stage))
        state["stage_i"] += 1; state["epoch"] = 0
        if state["stage_i"] < len(STAGES):
            opt, sched = new_opt(STAGES[state["stage_i"]])
        else:
            state["done"] = True
    save(CKPT_LAST); last_save = time.time()
    pd.DataFrame(state["history"]).drop(columns=["summary"], errors="ignore").to_csv(fg.RUNS / "history.csv", index=False)
    live_plot(stage)
print("finished" if state["done"] else "out of time; attach this output and run again to continue")
"""),
    ("md", "## Full validation and the QRISP test (research use only)"),
    ("code", """
final = evaluate(dl_va, "S3", stage_w("S3", EPOCHS["S3"]), full=True)
print({k: round(v, 4) for k, v in final.items()})
fg.log_event("final", **final)
if USE_QRISP_TEST and QRISP_RESEARCH_USE_OK and found["qrisp_root"]:
    model.eval()
    res = []
    for d in fg.find_frame_dirs(found["qrisp_root"])[:20]:
        res += fg.eval_frame_dir(model, d, dev)
    if res:
        q = pd.DataFrame(res); q.to_csv(fg.RUNS / "qrisp_test.csv", index=False)
        print(f"QRISP (RGB only, no depth or motion vectors): real {q.psnr_real.mean():.2f} dB, generated {q.psnr_mid.mean():.2f} dB")
    else:
        print("QRISP attached but no frame folders found; the loader guesses the layout, so check find_frame_dirs")
else:
    print("QRISP test off (USE_QRISP_TEST and QRISP_RESEARCH_USE_OK both need to be True, and QRISP attached).")
"""),
    ("md", "## Export to ONNX (opset 17) at 720p in, 1080p out"),
    ("code", """
if state["done"]:
    best = torch.load(CKPT_BEST, map_location="cpu", weights_only=False)
    exp = fg.FGSR(SIZE); exp.load_state_dict(best["model"])
    paths = fg.export_onnx(exp, fg.RUNS / "export") if not fg.SMOKE else fg.export_onnx(exp, fg.RUNS / "export", (96, 160), (144, 240))
    torch.save(exp.state_dict(), fg.RUNS / "export" / f"fgsr_{SIZE}.pt")
    for k, p in paths.items():
        print(f"{k:8s} {p.stat().st_size / 1024:7.0f} KB  {p}")
    fg.log_event("phase", name="exported", size=SIZE, params=fg.count_params(exp))
else:
    print("Not finished yet. Attach this output and run again to continue.")
"""),
]


# What changes in the Colab versions: (old text, new text), each must be found exactly once in that notebook
COLAB_TEXT = {
    "01": [
        ("**What it saves**, in `/kaggle/working/fg_data`:",
         "**What it saves**, in your Google Drive at `MyDrive/frame-gen/fg_data`:"),
        ("are attached as inputs; this notebook\njust checks it can find them. The layout is in `kaggle/README.md`.",
         "are read from `MyDrive/frame-gen/inputs`; this\nnotebook just checks it can find them. The layout is in `colab/README.md`."),
        ("""**Kaggle settings:** Accelerator *GPU T4 x2*, Internet *on*. If the dataset asks you to accept its terms, accept them on
its Hugging Face page and add your token under *Add-ons > Secrets* as `HF_TOKEN`. To keep the output, use
*Save Version > Save & Run All*, then attach this notebook's output to notebook 2.""",
         """**Colab settings:** this notebook needs no GPU, so keep a CPU runtime (*Runtime > Change runtime type > CPU*) and save
your GPU time for notebooks 2 and 3. Click *Run all*; the first cell asks to connect Google Drive, and everything is
saved in `MyDrive/frame-gen`. If the dataset asks you to accept its terms, accept them on its Hugging Face page and add
your token in Colab's *Secrets* (the key icon on the left) as `HF_TOKEN`, with notebook access on. If Colab ends the
session, click *Run all* again: clips already done are skipped."""),
        ("Resumable: clips already in `clips.csv` are skipped. Kaggle keeps about 20 GB of output, and 3,000 sequences take\nabout 4 to 5 GB.",
         "Resumable: clips already in `clips.csv` are skipped. 3,000 sequences take about 4 to 5 GB of your Drive (the free\n15 GB is enough)."),
        ("No Unreal renders attached (look for fgsr_unreal.json).", "No Unreal renders in MyDrive/frame-gen/inputs (look for fgsr_unreal.json)."),
        ('"not attached (test only, research use only)"', '"not in MyDrive/frame-gen/inputs (test only, research use only)"'),
    ],
    "02": [
        ("Attach notebook 1's output. Resumable: sequences already in `labels/labels.csv` are skipped.",
         "Uses notebook 1's data in your Google Drive (`MyDrive/frame-gen`). Needs a GPU: *Runtime > Change runtime type >\nT4 GPU*, then *Run all*. Resumable: sequences already in `labels/labels.csv` are skipped, so if Colab ends the session,\nclick *Run all* again."),
        ('raise SystemExit("Attach notebook 1\'s output (it has fg_data/index.csv).")',
         'raise SystemExit("Run notebook 1 first: there is no fg_data/index.csv in MyDrive/frame-gen yet.")'),
    ],
    "03": [
        ("""**Kaggle:** attach notebooks 1 and 2's outputs. Checkpoints every epoch and every `CKPT_EVERY_MIN` minutes; it stops
before the 12-hour limit and resumes from `runs/last.pt` (attach this notebook's output and run again).""",
         """**Colab (one T4):** *Runtime > Change runtime type > T4 GPU*, then *Run all*. Everything lives in your Google Drive under
`MyDrive/frame-gen`, where notebooks 1 and 2 left the data; the data is copied to the Colab machine once per session
for speed. A checkpoint goes to Drive after every epoch and every `CKPT_EVERY_MIN` minutes, mid-epoch too, so if Colab
ends the session, click *Run all* again and it carries on where it stopped. Expect several sessions."""),
        ("TIME_BUDGET_H = 11.3      # stop and save before Kaggle's 12-hour limit",
         "TIME_BUDGET_H = 11.5      # stop and save before Colab's 12-hour limit (it may end sooner; checkpoints cover that)"),
        ('raise SystemExit(f"Attach {need}\'s output.")', 'raise SystemExit(f"Run {need} first: its data isn\'t in MyDrive/frame-gen yet.")'),
        ("tr_rows, va_rows = fg.split_by_clip(rows, val_frac=0.1)\n",
         "tr_rows, va_rows = fg.split_by_clip(rows, val_frac=0.1)\nif not fg.SMOKE:\n    fg.use_local_copy()      # reading thousands of small files from Drive is slow\n"),
        ('"out of time; attach this output and run again to continue"', '"stopped before the time limit; click Run all again to continue"'),
        ('print("Not finished yet. Attach this output and run again to continue.")', 'print("Not finished yet. Click Run all again to continue.")'),
        ("Unreal renders (only if attached)", "Unreal renders (only if in `MyDrive/frame-gen/inputs`)"),
    ],
}


def colab_cells(cells, key):
    out = list(COLAB_MOUNT) + [(k, s) for k, s in cells]
    for old, new in COLAB_TEXT[key]:
        hits = [i for i, (k, s) in enumerate(out) if old in s]
        assert len(hits) == 1, f"colab {key}: expected one cell with {old[:60]!r}, found {len(hits)}"
        k, s = out[hits[0]]
        assert s.count(old) == 1, f"colab {key}: {old[:60]!r} appears twice in one cell"
        out[hits[0]] = (k, s.replace(old, new))
    return out


if __name__ == "__main__":
    colab_dir = HERE.parent / "colab"
    colab_dir.mkdir(exist_ok=True)
    for name, cells, gpu in (("01_setup_download.ipynb", NB1, False), ("02_label_with_teacher.ipynb", NB2, True),
                             ("03_train.ipynb", NB3, True)):
        nbf.write(nb(cells), HERE / name)
        nbf.write(nb(colab_cells(cells, name[:2]), "colab", gpu), colab_dir / name)
        print("wrote", HERE / name, "and", colab_dir / name)
