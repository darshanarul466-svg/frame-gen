# gfs-viz

Live and replay visualizer for **Gradient-Free Surgery on Sparse and Dense Minds**.
It watches the event logs written by the Kaggle GPU worker and the orchestrator on your PC, and draws:

- **Opus (lead)** at the top, linked to each **Haiku editor** it has assigned.
- **35 columns, one per Gemma 4 E2B layer**, each showing the 64 most active MLP neurons from the latest probe
  (brighter and larger = more active). Carved layers (20, 24, 28, 32 in arm M) also show a 4x4 grid of the
  16 experts, coloured by how often the router picks each one.
- **Edits as they happen**: when an editor submits a candidate, particles fly from that editor to the neurons
  its delta changes most. A column outline turns **amber** while a candidate on that layer is being judged,
  **green** when an edit there is accepted, and flashes **red** when the judge reverts it.
- Right panel: arm, round, last good version, spend so far, a score chart (judge scores only),
  one line per editor (hypothesis, layer and expert, practice checks, best practice result, submissions,
  acceptances), the version lineage, and a log of every verdict with the judge's reason.

It never talks to Kaggle, Hugging Face or Anthropic. It only reads `.jsonl` files on disk, so it cannot
change a run. The queue sync on your PC (`queue_sync.py`) brings the worker's events down into
`gfs_queue/viz/`, and the orchestrator writes its own into `gfs_state/viz.jsonl`.

## Build on Arch Linux

Tested here: `cargo build --release` and `cargo test` (6 tests) on Linux with Rust 1.97, and the window
rendered under a virtual X screen with software OpenGL. It has not been run on your PC yet.

```bash
sudo pacman -S --needed rustup base-devel mesa libxkbcommon libx11 libxcursor libxrandr libxi wayland
rustup default stable
cd gfs-viz
cargo build --release -j 2      # -j 2 keeps the build inside 4 GB of RAM; first build takes a while
```

The binary is `target/release/gfs-viz` (about 20 MB). At run time it uses about 150 MB of RAM.
On an i3 9th gen with Intel UHD 630 it uses the GPU through Mesa's OpenGL driver; it also works on
X11 or Wayland.

If the build runs out of memory, use `cargo build --release -j 1`, or close the browser while it builds.

## Run

```bash
# live: follow the files as they grow (default paths shown)
./target/release/gfs-viz gfs_state gfs_queue/viz

# replay a finished run from the start, with play, pause, speed and a time slider
./target/release/gfs-viz --replay gfs_state gfs_queue/viz

# try it without a run: write a demo log, or stream one in live
python3 tools/make_demo.py demo/events.jsonl && ./target/release/gfs-viz --replay demo/events.jsonl
python3 tools/make_demo.py /tmp/live.jsonl --live & ./target/release/gfs-viz /tmp/live.jsonl
```

Each PATH can be a `.jsonl` file or a folder; folders are searched up to 3 levels deep for `*.jsonl`.
`--max-particles N` caps the flying particles (default 20000); lower it if the PC struggles.

## Event format

One JSON object per line. Every line has `t` (unix seconds) and `kind`. Unknown kinds and bad lines
are skipped and counted, so either side can add fields without breaking the viewer.

| kind | fields |
|---|---|
| `probe` | `version`, `arm`, `layers: [{layer, top: [[neuron, activation], ...]}]`, `experts: [{layer, counts}]`, `carved: [layer, ...]` |
| `round` | `round`, `status` (start or done), `arm`, `cost_usd` (cumulative spend for the run) |
| `assign` | `editor`, `hypothesis_id`, `hypothesis`, `layer`, `expert` (or null) |
| `practice` | `editor`, `delta` (net practice problems gained), `check` (check number) |
| `submit` | `editor` |
| `edit` | `candidate`, `editor`, `control` (true for random controls), `tensors: [{name, layer, expert, norm, rel, top: [[neuron, change], ...]}]` |
| `judge` | `candidate`, `accepted`, `reason`, `version_after`, `control`, `would_accept` (controls only) |
| `version` | `version`, `parent`, `edit`, `control` |
| `revert` | `from`, `to`, `reason`, `layers`, `candidates` |
| `score` | `version`, `set`, `value`, `run_id` |

Random controls are drawn in grey and can never move "last good": that is the judge's rule, and the viewer
follows it too.

## How this differs from the design doc

The design doc sketched a custom wgpu renderer fetching events over the network. This version draws with
egui's painter on its default OpenGL backend and reads local files instead. That keeps it small enough to
build and run comfortably on a 4 GB machine, and it means the viewer has no network access at all.

## Layout

```
Cargo.toml
src/main.rs     app, live and replay clock, command line
src/feed.rs     tails .jsonl files, reading only complete lines
src/state.rs    turns events into what is on screen (same events in the same order give the same picture)
src/view.rs     drawing: layers, experts, editors, particles, side panel, controls
tools/make_demo.py   writes a demo event log
```
