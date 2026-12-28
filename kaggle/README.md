# Kaggle notebooks

Run them in order on Kaggle with **GPU T4 x2** and **Internet on**. Each notebook carries its own copy of
`models/fgsr_model.py` and `kaggle/fg_common.py` in hidden cells, so you can upload a notebook on its own
(File > Import Notebook). Outputs go to `/kaggle/working`; use *Save Version > Save & Run All* to keep them, then attach
that output to the next notebook.

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_setup_download.ipynb` | Streams NVIDIA's PhysicalAI digital-human scenes (video, metric depth, camera per frame), prints a probe of the first sample's files, and cuts each clip into 7-frame sequences at 720p scale with depth and camera-only motion vectors. Also checks for your Unreal renders and QRISP. | `fg_data/seq/*.npz`, `fg_data/index.csv`, `fg_data/clips.csv` |
| `02_label_with_teacher.ipynb` | RAFT works out the flow between real frames both ways. Saves the teacher flow with an occlusion mask, and engine-like motion vectors (camera vectors where they agree with RAFT, RAFT on moving people). Resumable. | `labels/*.npz`, `labels/labels.csv` |
| `03_train.ipynb` | Splits by clip, trains stages S1 to S3 on the synthetic data and S4 on your Unreal renders if attached, with live plots against bilinear and blend baselines and a fit status. Prints one line per epoch (train and validation loss, PSNR, SSIM, baseline, fit verdict). Checkpoints every epoch and every 15 minutes, stops before the 12-hour limit and resumes from `runs/last.pt`, mid-epoch too. Optional QRISP test. Exports four ONNX graphs. | `runs/last.pt`, `runs/best.pt`, `runs/history.csv`, `runs/export/*.onnx`, `events/events.jsonl` |

**Check the probe first.** The dataset card doesn't spell out the camera json or how depth is scaled in its 16-bit
video, so `fg_common.py` guesses from key names and shapes, and picks the camera convention per clip by which one best
predicts the next frame. Notebook 1's probe cell prints what it found, and `clips.csv` says, per clip, which convention
fitted and what depth it read. If most clips show `cam = none` or a strange `depth_median_m`, fix `parse_camera` or
`_depth_scale` before the long run. Clips where they fail are still used, with RAFT-only vectors and no depth.

**Accuracy** here means PSNR (dB, higher is better), SSIM (higher is better) and LPIPS (lower is better), for the upscaled
real frames and the generated frames separately. Each epoch, notebook 3 compares training and validation and labels the
fit: UNDERFITTING (both at or below the bilinear or blend baseline), GOOD FIT, STARTING TO OVERFIT (train over 1 dB
above validation), OVERFITTING (validation stalls or its loss rises while training improves; the stage stops and keeps
its best weights) or PLATEAU (no validation gain for 3 epochs; the stage stops).

**Colab (one T4) instead of Kaggle:** open the notebooks in Colab, pick *Runtime > Change runtime type > T4 GPU* and run
all. The first cell mounts Google Drive and keeps everything in `MyDrive/frame-gen`, so notebooks 1, 2 and 3 share
their data without attaching anything; put Unreal renders and QRISP in `MyDrive/frame-gen/inputs`. Notebook 3 copies
the data to the Colab machine once per session and saves a checkpoint to Drive every 15 minutes, so when Colab cuts the
session, run all again and it carries on. Training takes several sessions on one T4.

**Secrets:** if the NVIDIA dataset asks you to accept its terms, do that on its Hugging Face page and add your token in
Kaggle under *Add-ons > Secrets* as `HF_TOKEN`. Nothing else needs a key.

## Your Unreal renders (fine-tuning, stage S4)

Attach a Kaggle dataset laid out like this; the notebooks find it by `fgsr_unreal.json`:

```
fgsr_unreal.json            {"scale": 1.5, "depth": "device", "mv": "lr_pixels_to_previous"}
shot_000/
  hr/0000.png ...           1080p frames, rendered without upscaling (the target)
  lr/0000.png ...           the same frames rendered at 720p with TAA-style sub-pixel jitter
  aux/0000.npz ...          depth: (720, 1280) device depth, 1 near and 0 far; mv: (2, 720, 1280) float, in 720p
                            pixels, per pixel of this frame, pointing to where it was in the previous frame
  jitter.csv                frame,jx,jy (jitter in 720p pixels, -0.5 to 0.5: where each 720p pixel's sample
                            sits relative to the pixel centre, x to the right and y down the image)
shot_001/ ...
```

Frames must be consecutive at the game's frame rate. There's no time reversal for these, since only backward vectors exist.

## QRISP (test only)

QRISP is research use only, so it's never trained on. To test with it, attach it (any folder with `qrisp` in its name)
and set `USE_QRISP_TEST = True` and `QRISP_RESEARCH_USE_OK = True` in notebook 3. The loader guesses the layout (any
folder of at least 7 frame images) and runs the model with colour only, no depth or motion vectors.

## Changing the code

Edit `models/fgsr_model.py` or `kaggle/fg_common.py`, then run `python kaggle/make_notebooks.py` to rebuild the
notebooks. `python kaggle/run_smoke.py /tmp/fg_smoke` runs all three on fake data on a CPU in under a minute
(needs torch, torchvision, opencv, nbclient, pandas and matplotlib).

**fg-sim:** `events/events.jsonl` uses the line format the gfs-viz viewer reads (`t`, `kind`, then fields).
