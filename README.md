# Frame generation

Real-time multi frame generation and a small neural realism pass for integrated GPUs, targeting a laptop with an AMD Radeon 860M. Models are fine-tuned and distilled from open models on Kaggle (2x T4), and a Rust app on a small Linux box watches and simulates the training live.

Status: design stage. No training code yet.

## What it does

- **Multi frame generation, 2x to 4x:** motion is worked out once per pair of real frames, then in-between frames are warped and blended. Game motion vectors are used where available. A fine-tuned and distilled RIFE 4.25 lite is the learned option if it fits the frame budget.
- **Realism pass:** a shader relight and colour grade, a small U-Net that adds a residual for soft shadows and tone, and a face model that takes the light direction as input and corrects skin and lighting without changing face shape.
- **One model later:** the two jobs start as separate models that share input buffers, then merge into one shared-encoder model with two heads once each works alone.

## Targets

| Item | Target |
|---|---|
| Runtime GPU | AMD Radeon 860M (8 RDNA 3.5 CUs, shared memory) |
| Internal resolution | 720p, upscaled to 1080p |
| Precision | FP16, exported to ONNX |
| Frame generation | 4x from 30 fps or 2x from 60 fps, on a 120 Hz screen |
| Training | Kaggle free tier, 2x T4, about 30 GB RAM, 12 h sessions |
| Monitor and simulator | Intel i3 9th gen, 4 GB RAM, UHD 630, Arch Linux |

All timings in the design are estimates until measured on the laptop.

## Training plan

0. Timing run (15 minutes) to correct every estimate.
1. Baselines: RIFE 4.25, RIFE 4.25 lite and plain warp-and-blend.
2. Data prep: stream the NVIDIA PhysicalAI digital-human scenes and cut triplets at 256 x 256.
3. Teacher labels from EMA-VFI.
4. LoRA or low-learning-rate full fine-tune of RIFE 4.25 lite.
5. Distillation from the teacher frames and flow.
6. Reward fine-tune with a differentiable quality score (TOPIQ) as a loss, anchored to stage 5.
7. Face model: train about 10M parameters, distil to about 3M.
8. Realism model on paired renders from an Unreal project.

Every stage is kept only if it beats the stage before it on held-out game footage without breaking Vimeo-90K, SNU-FILM and X4K1000FPS results.

## Rust: live training monitor and simulator

`rust/` holds the Rust code that runs on the Arch box alongside each Kaggle run.

- `rust/gfs-viz/` is an existing egui viewer from an earlier project. It tails JSON-lines event files written by a Kaggle job (synced through a private Hugging Face dataset), draws them live, and replays finished runs. It is the starting point for **fg-sim**, which will reuse its file tailing, replay clock and 4 GB build setup.
- **fg-sim (planned):** a live view of losses, quality curves, LoRA layer changes and thumbnails of input, teacher and student frames; a small CPU proxy trainer for smoke-testing the loss code; and a wgpu warp-and-blend preview with a modelled 860M frame budget.

Build on a 4 GB machine:

```bash
cd rust/gfs-viz
cargo build --release -j 2
```

Use `-j 1` if the build runs out of memory.

## Layout

```
README.md
kaggle/
  README.md                     how to run the notebooks on Kaggle
  fg_common.py                  shared helpers (data, metrics, models, LoRA, fit check)
  01_setup_download.ipynb       downloads student, teacher and data with progress bars
  02_label_with_teacher.ipynb   teacher labels every crop before training (labels.csv)
  03_train.ipynb                train/val split, distillation, reward fine-tune, live plots
rust/gfs-viz/                   existing live and replay viewer (starting point for fg-sim)
```

Planned: `models/` export scripts, `rust/fg-sim/`.

## Open questions

- Will any of this be sold? If yes, non-commercial datasets (FFHQ, Vimeo-90K, X4K1000FPS) drop out of training.
- Own Unreal project with motion vectors and normals, or closed games through ReShade?
- Laptop operating system, which decides the runtime (Windows ML, or a Vulkan path such as ncnn on Linux).
- Input delay target and how to keep it low at a 30 fps base.

## Licences of upstream work

Practical-RIFE and IFRNet are MIT. EMA-VFI and VFIMamba are Apache 2.0. The NVIDIA PhysicalAI datasets are under OpenMDW 1.1. FFHQ is CC BY-NC-SA 4.0. Check each upstream licence before shipping anything.
