"""Runs the three notebooks end to end on tiny fake data on a CPU (FG_SMOKE=1), with small settings.
Usage: python kaggle/run_smoke.py /tmp/fg_smoke [kaggle|colab]"""
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

src = Path(__file__).resolve().parent.parent / (sys.argv[2] if len(sys.argv) > 2 else "kaggle")
run = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fg_smoke")
run.mkdir(parents=True, exist_ok=True)
os.environ.update(FG_SMOKE="1", FG_WORK=str(run / "work"), FG_INPUT=str(run / "input"))
patch = {
    "MAX_CLIPS = 300": "MAX_CLIPS = 4", "SEQ_PER_CLIP = 10": "SEQ_PER_CLIP = 3", "MAX_FRAMES = 600": "MAX_FRAMES = 40",
    "BATCH = 8 ": "BATCH = 2 ", "WORKERS = min(4, os.cpu_count() or 2)": "WORKERS = 0",
    'EPOCHS = {"S1": 6, "S2": 8, "S3": 12, "S4": 4}': 'EPOCHS = {"S1": 2, "S2": 2, "S3": 3, "S4": 1}',
}
for name in ("01_setup_download.ipynb", "02_label_with_teacher.ipynb", "03_train.ipynb"):
    nb = nbformat.read(src / name, 4)
    for c in nb.cells:
        if c.cell_type == "code":
            for a, b in patch.items():
                c.source = c.source.replace(a, b)
    t = time.time()
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(run)}}).execute()
    nbformat.write(nb, run / name)
    outs = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                outs.append(o["text"])
            elif "image/png" in o.get("data", {}):
                outs.append("[plot]")
            elif "text/plain" in o.get("data", {}):
                outs.append(o["data"]["text/plain"][:300])
    text = re.sub(r"\r[^\n]*", "", "\n".join(outs))
    print(f"=== {name} ran in {time.time() - t:.0f}s ===\n" + text[-2500:])
