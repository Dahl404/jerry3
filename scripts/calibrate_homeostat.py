#!/usr/bin/env python3
"""Calibrate the affect homeostat baseline (docs/ARCHITECTURE.md §4).

Runs a small set of neutral prompts through `jerry3 agent` with the emotion
probe on and the homeostat off, reads the per-tick probe log
(`--emotion-log <jsonl>`), computes per-state mean / std of the 24 emotion
scores, and writes assets/emotions/homeostat.json (calibration + control).

Usage:
  python3 scripts/calibrate_homeostat.py [--n 64] [--out <path>]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JERRY3 = os.path.join(REPO, "jerry3")
MODEL = os.path.expanduser("~/models/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf")
PROMPTS = os.path.join(REPO, "scripts", "calibration_prompts.txt")
EMO_CLEAN = os.path.join(REPO, "assets", "emotions", "centered07")
EMO_RAW = os.path.join(REPO, "assets", "emotions")
OUT_DEFAULT = os.path.join(REPO, "assets", "emotions", "homeostat.json")
WORK = os.path.join(REPO, "tmpwork", "homeostat-calib")

DEFAULT_CONTROL = {
    "band_k": 2.0,
    "spike_k": 3.0,
    "restore_k": 1.0,
    "ema_beta": 0.10,
    "spike_hold": 8,
    "update_every": 4,
    "amp_max": 0.05,
    "max_active": 8,
    "stride": 1,
}


def load_states():
    for d in (EMO_CLEAN, EMO_RAW):
        p = os.path.join(d, "index.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
            return doc["states"], doc.get("probe_band", {})
    raise SystemExit("no emotion index.json found")


def read_prompts():
    out = []
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def parse_log(path, n_states):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            sc = rec.get("scores")
            if not isinstance(sc, list) or len(sc) != n_states:
                continue
            rows.append([float(x) for x in sc])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="tokens per prompt")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    states, band = load_states()
    n = len(states)
    prompts = read_prompts()
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(JERRY3):
        raise SystemExit(f"missing binary: {JERRY3}")
    if not os.path.exists(MODEL):
        raise SystemExit(f"missing model: {MODEL}")

    all_rows = []
    for i, prompt in enumerate(prompts):
        log = os.path.join(WORK, f"run_{i}.jsonl")
        if os.path.exists(log):
            os.remove(log)
        cmd = [JERRY3, "agent", "-m", MODEL, "-p", prompt, "-n", str(args.n),
               "--emotion", "--homeostat", "off", "--emotion-log", log,
               "--session-dir", os.path.join(WORK, "sessions")]
        print(f"[calib] prompt {i + 1}/{len(prompts)}: {prompt!r}", flush=True)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"timeout running jerry3 on prompt {i}: {prompt!r}")
        if p.returncode != 0:
            print(p.stdout[-2000:], file=sys.stderr)
            print(p.stderr[-2000:], file=sys.stderr)
            raise SystemExit(f"jerry3 agent failed (rc={p.returncode}) on prompt {i}")
        rows = parse_log(log, n)
        print(f"[calib]   {len(rows)} probe ticks in {time.time() - t0:.1f}s", flush=True)
        all_rows.extend(rows)

    if len(all_rows) < 10:
        raise SystemExit(f"too few probe ticks collected: {len(all_rows)}")

    mean = {}
    std = {}
    for k, st in enumerate(states):
        vals = [r[k] for r in all_rows]
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)
        sd = math.sqrt(var)
        if sd < 1e-4:
            sd = 1e-4
        mean[st] = round(m, 6)
        std[st] = round(sd, 6)

    control = dict(DEFAULT_CONTROL)
    if os.path.exists(args.out):
        try:
            with open(args.out, encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old.get("control"), dict):
                control.update(old["control"])
        except Exception:
            pass

    doc = {
        "version": 1,
        "basis": "centered07",
        "band": {"first": band.get("first", 7), "last": band.get("last", 25)},
        "calibration": {
            "prompts": len(prompts),
            "tokens": len(all_rows),
            "source": "scripts/calibrate_homeostat.py",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mean": mean,
            "std": std,
        },
        "control": control,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    os.replace(tmp, args.out)
    print(f"[calib] wrote {os.path.relpath(args.out, REPO)}: "
          f"{len(all_rows)} ticks over {len(prompts)} prompts, {n} states")
    for st in states:
        print(f"  {st:12s} mean {mean[st]:+.4f}  std {std[st]:.4f}")


if __name__ == "__main__":
    main()
