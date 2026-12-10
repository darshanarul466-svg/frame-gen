#!/usr/bin/env python3
"""Write a fake event log so gfs-viz can be tried without a Kaggle run.
usage: python3 tools/make_demo.py demo/events.jsonl            (whole file, for --replay)
       python3 tools/make_demo.py demo/events.jsonl --live     (appends slowly, for live mode)"""
import json, random, sys, time

out, live = sys.argv[1], "--live" in sys.argv
rng = random.Random(7)
t0 = time.time() if live else 1_700_000_000.0
carved = [20, 24, 28, 32]
lines = []

def emit(dt, kind, **v):
    global t0
    t0 += dt
    lines.append(json.dumps({"t": round(t0, 3), "kind": kind, **v}))

def probe(version):
    layers = [{"layer": L, "top": [[rng.randrange(12288 if L >= 15 else 6144), round(rng.uniform(0.2, 4.0), 3)]
                                    for _ in range(64)]} for L in range(35)]
    experts = [{"layer": L, "counts": [rng.randrange(50, 400) for _ in range(14)]} for L in carved]
    emit(0.5, "probe", version=version, arm="M", layers=layers, experts=experts, carved=carved)

probe("v0")
emit(0.5, "score", version="v0", set="humaneval_plus", value=0.31, run_id="base")
version, n_cand = "v0", 0
for rnd in range(1, 4):
    emit(1.0, "round", round=rnd, status="start", arm="M", cost_usd=round(4.2 * (rnd - 1), 2))
    eds = [f"e{i}" for i in range(1, 9)]
    for e in eds:
        L = rng.choice(carved + [12, 22, 30, 17])
        emit(0.2, "assign", editor=e, hypothesis_id=f"h{rnd}-{e}", hypothesis=rng.choice(
            ["off-by-one in range bounds", "drops empty-list case", "string vs int return", "wrong sort key"]),
            layer=L, expert=rng.randrange(14) if L in carved else None)
    for k in range(4):
        for e in eds:
            emit(0.15, "practice", editor=e, delta=rng.randint(-2, 3), check=k + 1)
    subs = rng.sample(eds, 4)
    for e in subs:
        n_cand += 1
        c = f"c{n_cand}"
        L = rng.choice(carved)
        emit(0.3, "submit", editor=e)
        emit(0.1, "edit", candidate=c, editor=e, control=False, tensors=[{"name": f"layer.{L}.down_proj", "layer": L,
             "expert": rng.randrange(14), "norm": 0.4, "rel": 0.03, "top": [[rng.randrange(12288), rng.uniform(0.01, 0.2)] for _ in range(24)]}])
        acc = rng.random() < 0.4
        nv = f"v{n_cand}" if acc else None
        emit(2.0, "judge", candidate=c, accepted=acc, reason="selection net +5, p=0.04" if acc else "screen net +1, below threshold",
             version_after=nv or version)
        if acc:
            emit(0.1, "version", version=nv, parent=version, edit=c, control=False)
            version = nv
    n_cand += 1
    emit(0.3, "edit", candidate=f"r{n_cand}", editor="random", control=True,
         tensors=[{"name": "layer.24.down_proj", "layer": 24, "norm": 0.4, "rel": 0.03, "top": [[5, 0.1]]}])
    emit(1.0, "judge", candidate=f"r{n_cand}", accepted=False, control=True, reason="control: would_accept=false",
         version_after=version)
    if rnd == 2 and version != "v0":
        emit(1.0, "revert", **{"from": version, "to": "v0", "reason": "merge test: stack lost 3 problems", "layers": [24], "candidates": []})
        version = "v0"
    probe(version)
    emit(0.5, "score", version=version, set="humaneval_plus", value=round(0.31 + 0.01 * rnd, 3), run_id=f"r{rnd}")
    emit(0.2, "round", round=rnd, status="done", arm="M", cost_usd=round(4.2 * rnd, 2))

if live:
    with open(out, "a") as f:
        start = json.loads(lines[0])["t"]
        for ln in lines:
            f.write(ln + "\n"); f.flush(); time.sleep(0.25)
else:
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} events to {out}")
