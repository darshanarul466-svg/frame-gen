# Colab notebooks

The same three notebooks as `kaggle/`, changed to run on Google Colab's free tier (one T4 GPU) and to save everything
in your Google Drive, so nothing is lost when Colab ends a session. Open a notebook in Colab (*File > Open notebook >
GitHub*, then this repo), pick the runtime below and click *Run all*. The first cell asks to connect Google Drive.

| Notebook | Runtime | Does | Saves in `MyDrive/frame-gen` |
|---|---|---|---|
| `01_setup_download.ipynb` | CPU (no GPU needed) | Streams the NVIDIA digital-human scenes from Hugging Face, prints the probe, cuts 7-frame training sequences with depth and camera motion vectors. | `fg_data/` (about 4 to 5 GB for 3,000 sequences) |
| `02_label_with_teacher.ipynb` | T4 GPU | RAFT teacher flow and engine-like motion vectors for every sequence. | `labels/` |
| `03_train.ipynb` | T4 GPU | Trains stages S1 to S4, then exports four ONNX graphs. | `runs/` (checkpoints, `history.csv`, `export/*.onnx`), `events/` |

**If Colab ends the session:** click *Run all* again. Notebook 1 skips clips it already did, notebook 2 skips labelled
sequences, and notebook 3 saves a checkpoint to Drive after every epoch and every 15 minutes (`CKPT_EVERY_MIN`), so it
carries on mid-epoch from the last one. Training takes several sessions on one T4.

**What you see while training:** one line per epoch with training and validation loss, training and validation PSNR,
validation SSIM, the simple baseline (bilinear upscaling or a 50/50 blend of neighbours) and a verdict on the fit, plus
a live plot. PSNR (dB, higher is better) is the "accuracy" for images. The verdict is UNDERFITTING (both at or below the
baseline, normal early on), GOOD FIT, STARTING TO OVERFIT (training over 1 dB above validation), OVERFITTING
(validation stalls or its loss rises while training improves) or PLATEAU (no validation gain for 3 epochs). On
OVERFITTING or PLATEAU the stage stops early.

**Best model:** chosen on validation, never on training. Each stage keeps its best weights in `runs/best_S1.pt` and so
on, the next stage starts from them, and `runs/best.pt` holds the best weights of the last stage, which is what gets
exported.

**Your Unreal renders and QRISP:** put them in `MyDrive/frame-gen/inputs`, in the layout described in
`kaggle/README.md`. QRISP is research use only and is used for testing, never for training.

**Hugging Face token:** only if the dataset asks you to accept its terms. Accept them on its Hugging Face page, then add
the token in Colab's *Secrets* (the key icon on the left) as `HF_TOKEN`, with notebook access on.

**Changing the code:** edit `models/fgsr_model.py`, `kaggle/fg_common.py` or the cells in `kaggle/make_notebooks.py`,
then run `python kaggle/make_notebooks.py`; it writes both the Kaggle and the Colab notebooks.
