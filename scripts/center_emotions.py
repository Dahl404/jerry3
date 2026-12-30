#!/usr/bin/env python3
"""W12 Phase A post-processing (docs/ARCHITECTURE.md step 6, optional): alpha=0.7 centering.

Subtracts alpha * mean_d across the 24 state directions per layer and
re-normalises each row to unit RMS; writes assets/emotions/centered07/<state>.bin
(QMAPVEC1, same layout as the raw files: a/b copied from the raw file, diff =
unitRMS(d - alpha*mean_d)). Raw files in assets/emotions/ stay untouched; the
emotions index gets a "centered07" pointer block.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecfmt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMO_DIR = os.path.join(REPO, "assets", "emotions")
OUT_DIR = os.path.join(EMO_DIR, "centered07")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.7)
    args = ap.parse_args()

    with open(os.path.join(EMO_DIR, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    states = index["states"]
    n_layers = index["dims"]["n_layers"]
    n_embd = index["dims"]["n_embd"]

    raw = {}
    for state in states:
        nl, ne, rows = vecfmt.read_qmapvec1_diff(os.path.join(EMO_DIR, state + ".bin"))
        if (nl, ne) != (n_layers, n_embd):
            raise SystemExit(f"{state}.bin: shape {nl}x{ne} != {n_layers}x{n_embd}")
        raw[state] = rows

    mean_dir = {}
    for layer in range(n_layers):
        acc = [0.0] * n_embd
        for state in states:
            row = raw[state][layer]
            for i in range(n_embd):
                acc[i] += row[i]
        inv = 1.0 / len(states)
        mean_dir[layer] = [v * inv for v in acc]

    os.makedirs(OUT_DIR, exist_ok=True)
    files = []
    for state in states:
        d_rows = {}
        for layer in range(n_layers):
            d = raw[state][layer]
            m = mean_dir[layer]
            d_rows[layer] = vecfmt.unit_rms(
                [d[i] - args.alpha * m[i] for i in range(n_embd)])
        out_path = os.path.join(OUT_DIR, state + ".bin")
        vecfmt.write_qmapvec1(out_path, raw[state], raw[state], d_rows, n_layers, n_embd)
        files.append({"state": state, "file": state + ".bin",
                      "sha256": sha256_file(out_path),
                      "size": os.path.getsize(out_path)})
        print(f"centered {state}: {files[-1]['size']} B sha256={files[-1]['sha256'][:16]}…")

    cindex = {
        "format": "QMAPVEC1",
        "kind": "emotions-centered",
        "alpha": args.alpha,
        "model": index["model"],
        "states": states,
        "dims": index["dims"],
        "probe_band": index["probe_band"],
        "note": "diff = unitRMS(d_raw - alpha*mean_d across states per layer); a/b rows "
                "are copies of the raw file's a/b (provenance only, not centered)",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }
    cidx_path = os.path.join(OUT_DIR, "index.json")
    with open(cidx_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cindex, f, indent=2)
        f.write("\n")
    os.replace(cidx_path + ".tmp", cidx_path)

    index["centered07"] = {"alpha": args.alpha, "dir": "centered07",
                           "index": "centered07/index.json", "n_states": len(states)}
    idx_path = os.path.join(EMO_DIR, "index.json")
    with open(idx_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
        f.write("\n")
    os.replace(idx_path + ".tmp", idx_path)
    print(f"wrote {os.path.relpath(cidx_path, REPO)} ({len(files)} states)")


if __name__ == "__main__":
    main()
