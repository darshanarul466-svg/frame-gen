# Frame generation

Real-time 2x frame generation and detail upscaling (720p to 1080p) for a laptop with an AMD Radeon 860M, as one small neural model of about 0.3M weights. Trained on Kaggle (2x T4) or Colab (one T4); a Rust app on a separate old Linux box watches the training live.

Status: design done; model code written and exporting to ONNX; the three Kaggle notebooks run end to end on fake data on a CPU. Not trained yet, and the dataset's depth and camera parsers haven't been run on the real files yet (the first notebook prints a probe to check them). Full design: *Frame gen and detail upscaling model for the Radeon 860M* (Claude Doc).

## What it does

- **Detail upscaling, 720p to 1080p:** the game renders at 720p with sub-pixel jitter. The model warps its previous 1080p output with the game's motion vectors and blends in each new frame, so detail comes from real samples gathered over frames, not invented texture. It's told each frame's jitter. No GAN loss.
- **Frame generation, 2x:** flow between two real frames is worked out once per pair, starting from the game's motion vectors plus a learned correction and a confidence map. A light per-frame graph then warps and blends the two 1080p frames to the middle. The time of the generated frame is an input, so 3x or 4x is the same graph run again with another time.
- **HUD kept out:** frames are taken before the HUD where possible and the HUD is drawn on top afterwards.
- **Realism pass (later):** the shader relight, small U-Net and face model from the earlier plan come after the core model works.

## Model

`models/fgsr_model.py` holds the four graphs and a wrapper that runs a whole clip the way the game hook will.

| Graph | Runs | Weights (standard) | Weights (lite) |
|---|---|---|---|
| Encoder (colour + depth) | per real frame | 28,352 | 16,224 |
| Flow | per pair of real frames | 210,601 | 90,489 |
| Detail upscaler | per real frame | 32,640 | 14,140 |
| Frame synthesiser | per generated frame | 39,844 | 17,764 |
| Total | | 311,437 | 138,617 |

All four graphs export to ONNX opset 17 (`models/export_onnx.py`) with Conv, LeakyRelu, GridSample, Resize, DepthToSpace and Sigmoid, plus simple element-wise and shape ops; no custom ops. `models/count_cost.py` estimates the cost on the 860M.

Conventions: depth goes in as device-style reverse depth (1 near, 0 far); motion vectors are per pixel of the current frame, pointing to the previous frame, in 720p pixels, as engines hand them to DLSS, FSR and XeSS.

## Targets

| Item | Target |
|---|---|
| Laptop | AMD Ryzen AI 7 350, Radeon 860M (8 RDNA 3.5 CUs), about 30 GB LPDDR5X, Windows 11 |
| Runtime | 860M GPU only. The 50 TOPS NPU stays off the per-frame path: its per-call cost and hand-offs add more time than it saves. |
| Internal resolution | 720p, upscaled to 1080p |
| Precision | FP16, INT8 only if needed |
| Frame generation | 2x from a 40 to 45 fps base (about 80 to 90 fps out) |
| Estimated cost | about 8 to 14 ms per pair of output frames for lite, 12 to 26 ms for standard |
| Runtime path | ONNX Runtime through Windows ML to prototype, HLSL compute shaders to ship, game inputs through an OptiScaler fork |
| Training | Kaggle free tier, 2x T4, about 30 GB RAM, 12 h sessions |
| Monitor | separate Intel i3 9th gen, 4 GB RAM, Arch Linux box |

All timings are estimates until measured on the laptop.

## Training plan

Data: a subset of NVIDIA's PhysicalAI digital-human scenes for pretraining (1080p video with lossless metric depth and the camera for every frame; motion vectors come from depth and camera pose, with RAFT filling in where people move), then renders from our own Unreal Engine 5 project with real jitter, motion vectors and depth for fine-tuning. QRISP is used for testing only, as it's research use only. How to run it is in `kaggle/README.md`.

0. Timing run on the laptop for both sizes (15 minutes).
1. S1: pretrain the detail upscaler on the given motion vectors.
2. S2: pretrain encoder, flow and synthesiser, with RAFT as the flow teacher.
3. S3: joint recurrent training of all four graphs over 4 real frames and 3 generated ones.
4. S4: fine-tune on the Unreal renders.
5. INT8 quantisation-aware training, only if stage 0 says FP16 is too slow.

Losses: Charbonnier, Laplacian pyramid, flow distillation masked by a forward-backward check, a temporal stability loss against shimmer, a small LPIPS term late. Augmentation: flips and turns with the vectors turned too, time reversal (synthetic data only), colour and exposure jitter, light noise, motion vector noise and dropout, depth dropout, and Halton jitter for the low-resolution frames. Train and validation are split by clip.

## Rust: live training monitor and simulator

`rust/` holds the Rust code that runs on the Arch box alongside each Kaggle run. The Arch box is a separate old PC used only for monitoring; the model runs on the laptop.

- `rust/gfs-viz/` is an existing egui viewer from an earlier project. It tails JSON-lines event files, draws them live and replays finished runs. It has no frame-generation view yet. It's the starting point for **fg-sim**, which will reuse its file tailing, replay clock and 4 GB build setup.
- The notebooks already write `events/events.jsonl` in the line format gfs-viz reads (`t`, `kind`, then fields): `clip`, `epoch`, `phase` and `final` events.
- **fg-sim (planned):** a live view of the losses and PSNR curves per stage against the baselines, thumbnails of input, prediction and ground truth, and a wgpu warp-and-blend preview with a modelled 860M frame budget.

Build on a 4 GB machine:

```bash
cd rust/gfs-viz
cargo build --release -j 2
```

Use `-j 1` if the build runs out of memory.

## Layout

```
README.md
models/
  fgsr_model.py                 the four graphs, the clip wrapper, conventions
  count_cost.py                 parameters, FLOPs, memory traffic and estimated ms on the 860M
  export_onnx.py                ONNX export (opset 17) of the four graphs
kaggle/
  README.md                     how to run the notebooks on Kaggle, and the Unreal folder layout
  fg_common.py                  shared helpers: dataset streaming, depth and camera parsing, labels, training
  make_notebooks.py             builds the Kaggle and Colab notebooks from the two .py files above
  run_smoke.py                  runs all three notebooks on fake data on a CPU
  01_setup_download.ipynb       streams the NVIDIA dataset and cuts 7-frame sequences
  02_label_with_teacher.ipynb   RAFT teacher flow and engine-like motion vectors for every sequence
  03_train.ipynb                stages S1 to S4, per-epoch train and validation metrics with a fit verdict, checkpoints, QRISP test, ONNX export
colab/
  README.md                     how to run them on Google Colab (one T4), saving everything to Google Drive
  01, 02, 03 .ipynb             the same three notebooks for Colab (written by kaggle/make_notebooks.py)
rust/gfs-viz/                   existing live and replay viewer (starting point for fg-sim)
```

Planned: `rust/fg-sim/`.

## Open questions

- Will any of this be sold? If yes, non-commercial data (QRISP, FFHQ, Vimeo-90K, X4K1000FPS) stays out of training, and the RAFT weights' training data needs checking.
- Which games first: our own Unreal project, or DirectX games without anti-cheat through OptiScaler?
- Input delay target, and how much Anti-Lag recovers.

## Licences of upstream work

The NVIDIA PhysicalAI datasets are under OpenMDW 1.1. RAFT's code in torchvision is BSD-3; its pretrained weights were trained on FlyingChairs, FlyingThings, Sintel, KITTI and HD1K, some of which have their own terms. LPIPS is BSD-2. QRISP is research use only. FFHQ is CC BY-NC-SA 4.0. Check each upstream licence before shipping anything.
