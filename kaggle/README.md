# Kaggle notebooks

Run them in order on Kaggle with **GPU T4 x2** and **Internet on**. Each notebook carries its own copy of
`fg_common.py`, so you can upload a notebook on its own (File > Import Notebook). Outputs go to
`/kaggle/working`; use *Save Version > Save & Run All* to keep them, then attach that output to the next notebook.

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_setup_download.ipynb` | Downloads the student (Practical-RIFE 4.25 lite) and the teacher (EMA-VFI) with progress bars. Uses data you attached; otherwise streams clips from NVIDIA's PhysicalAI digital-human scenes. Cuts 3-frame crops. Checks both models run. | `fg_data/index.csv`, `fg_data/triplets/`, `models/` |
| `02_label_with_teacher.ipynb` | Before training, the teacher labels every crop once: contrast, brightness, sharpness, saturation, motion, the teacher's PSNR and SSIM, a difficulty bucket, a distillation weight, and the teacher's predicted frame. Resumable. | `labels/labels.csv` (one row per crop), `labels/clip_labels.csv` (one row per clip), `labels/teacher/*.png` |
| `03_train.ipynb` | Splits by clip into training and validation, scores the untrained student, distils (LoRA), then a reward fine-tune. Live plots of training vs validation PSNR, SSIM and LPIPS with the teacher as the ceiling, and a fit status (good fit, overfitting, underfitting). Checkpoints every epoch, stops before the 12-hour limit and resumes from `last.pt`. Exports a drop-in `flownet.pkl` and an ONNX file. | `runs/last.pt`, `runs/best.pt`, `runs/history.csv`, `runs/export/`, `events/events.jsonl` |

**Accuracy** for frame interpolation means PSNR (dB, higher is better), SSIM (higher is better) and LPIPS
(lower is better); there's no classification accuracy here.

**Secrets:** if the NVIDIA dataset asks you to accept its terms, do that on its Hugging Face page and add your
token in Kaggle under *Add-ons > Secrets* as `HF_TOKEN`. Nothing else needs a key.

**fg-sim:** `events/events.jsonl` uses the same line format the gfs-viz viewer reads (`t`, `kind`, then fields),
one `epoch` event per epoch plus `phase` and `ckpt` events.

**Local smoke test** (tiny synthetic clips and tiny stand-in models, CPU, no downloads):
`FG_SMOKE=1 FG_WORK=/tmp/fg jupyter nbconvert --to notebook --execute 01_setup_download.ipynb` and the same for 02 and 03.

`fg_common.py` is the source for the helper cell in every notebook. If you edit it, paste it into that cell too.
