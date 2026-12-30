#!/usr/bin/env python3
"""W12 Phase A validation: probe-sentence readout quality.

For every state in assets/emotions/index.json, take its 1st and 3rd probe sentence,
capture each alone (`jerry3 --capture -p <sentence> --capture-layers 0:27`, fresh
memory), form delta[il] = h[il] - mean_neutral[il], and score every state:

    score[e] = mean over il in probe band (7..25) of cos(delta[il], d_e[il])

where d_e is the state's QMAPVEC1 diff (unit-RMS per layer). Reports top-1 accuracy
(self state ranks first), the self score and rank per probe, and mean off-diagonal
cosine of the state directions. Also reports the centered alpha=0.7 variant
(d_cent = unitRMS(d - 0.7 * mean_d across the 24 states per layer)) for comparison.

Captures are cached in tmpwork/emotions/validate/ (resumable).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecfmt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMO_DIR = os.path.join(REPO, "assets", "emotions")
WORK_DIR = os.path.join(REPO, "tmpwork", "emotions")
VAL_DIR = os.path.join(WORK_DIR, "validate")
MODEL = os.path.expanduser("~/models/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf")
JERRY3 = os.path.join(REPO, "jerry3")
N_LAYERS, N_EMBD = 28, 2048
BAND = (7, 25)


def read_sentences(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def cos(a, b):
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def score_probe(delta_rows, dirs, band=BAND):
    """score[e] = mean_il cos(delta[il], d_e[il]) over the band -> {state: score}."""
    scores = {}
    for state, rows in dirs.items():
        s = 0.0
        for layer in range(band[0], band[1] + 1):
            s += cos(delta_rows[layer], rows[layer])
        scores[state] = s / (band[1] - band[0] + 1)
    return scores


def capture_sentence(tag, sentence, force=False):
    os.makedirs(VAL_DIR, exist_ok=True)
    cap = os.path.join(VAL_DIR, tag + ".cap")
    if os.path.exists(cap) and not force:
        return cap
    cmd = [JERRY3, "-m", MODEL, "--capture", cap,
           "--capture-layers", f"0:{N_LAYERS - 1}", "-p", sentence]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit(f"capture failed for {tag} (rc={res.returncode})")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=os.path.join(WORK_DIR, "validate.json"))
    args = ap.parse_args()

    with open(os.path.join(EMO_DIR, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    states = index["states"]

    _, _, neutral_rows = vecfmt.read_capture(os.path.join(WORK_DIR, "captures", "neutral.cap"))

    raw_dirs = {}
    for state in states:
        nl, ne, rows = vecfmt.read_qmapvec1_diff(os.path.join(EMO_DIR, state + ".bin"))
        if (nl, ne) != (N_LAYERS, N_EMBD):
            raise SystemExit(f"{state}.bin: bad shape {nl}x{ne}")
        raw_dirs[state] = rows

    # alpha=0.7 centering across the 24 states (docs/ARCHITECTURE.md step 6), for comparison.
    mean_dir = {}
    for layer in range(N_LAYERS):
        acc = [0.0] * N_EMBD
        for state in states:
            row = raw_dirs[state][layer]
            for i in range(N_EMBD):
                acc[i] += row[i]
        inv = 1.0 / len(states)
        mean_dir[layer] = [v * inv for v in acc]
    cent_dirs = {}
    for state in states:
        cent_dirs[state] = {}
        for layer in range(N_LAYERS):
            d = raw_dirs[state][layer]
            m = mean_dir[layer]
            cent_dirs[state][layer] = vecfmt.unit_rms(
                [d[i] - 0.7 * m[i] for i in range(N_EMBD)])

    # Off-diagonal cosine of the directions in the band (separation sanity).
    def pair_cos(dirs):
        cs = []
        for i, a in enumerate(states):
            for b in states[i + 1:]:
                s = 0.0
                for layer in range(BAND[0], BAND[1] + 1):
                    s += cos(dirs[a][layer], dirs[b][layer])
                cs.append(s / (BAND[1] - BAND[0] + 1))
        return min(cs), sum(cs) / len(cs), max(cs)

    probes = []
    t0 = time.time()
    for state in states:
        sents = read_sentences(os.path.join(EMO_DIR, state + ".txt"))
        for k in (0, 2):
            sent = sents[k]
            cap = capture_sentence(f"{state}_{k}", sent, args.force)
            _, _, rows = vecfmt.read_capture(cap)
            delta = {layer: vecfmt.row_diff(rows[layer], neutral_rows[layer])
                     for layer in range(N_LAYERS)}
            sc_raw = score_probe(delta, raw_dirs)
            sc_cent = score_probe(delta, cent_dirs)
            rank_raw = 1 + sum(1 for v in sc_raw.values() if v > sc_raw[state])
            rank_cent = 1 + sum(1 for v in sc_cent.values() if v > sc_cent[state])
            top_raw = max(sc_raw, key=sc_raw.get)
            top_cent = max(sc_cent, key=sc_cent.get)
            probes.append({
                "state": state, "k": k, "sentence": sent,
                "raw_self_score": round(sc_raw[state], 4),
                "raw_top1": top_raw, "raw_rank": rank_raw,
                "cent_self_score": round(sc_cent[state], 4),
                "cent_top1": top_cent, "cent_rank": rank_cent,
                "raw_top3": sorted(sc_raw.items(), key=lambda kv: -kv[1])[:3],
            })
            print(f"{state:11s} k={k} raw: rank={rank_raw:2d} self={sc_raw[state]:+.3f} "
                  f"top1={top_raw:11s} | cent: rank={rank_cent:2d} "
                  f"self={sc_cent[state]:+.3f} top1={top_cent}", flush=True)

    n = len(probes)
    acc_raw = sum(1 for p in probes if p["raw_top1"] == p["state"]) / n
    acc_cent = sum(1 for p in probes if p["cent_top1"] == p["state"]) / n
    top3_raw = sum(1 for p in probes if p["raw_rank"] <= 3) / n
    top3_cent = sum(1 for p in probes if p["cent_rank"] <= 3) / n
    mean_self_raw = sum(p["raw_self_score"] for p in probes) / n
    mean_self_cent = sum(p["cent_self_score"] for p in probes) / n
    mean_rank_raw = sum(p["raw_rank"] for p in probes) / n
    mean_rank_cent = sum(p["cent_rank"] for p in probes) / n

    pr = pair_cos(raw_dirs)
    pc = pair_cos(cent_dirs)
    summary = {
        "n_probes": n, "n_states": len(states), "probe_band": list(BAND),
        "raw": {
            "top1_accuracy": round(acc_raw, 4),
            "top3_accuracy": round(top3_raw, 4),
            "mean_self_score": round(mean_self_raw, 4),
            "mean_rank": round(mean_rank_raw, 2),
            "pairwise_cos_min_mean_max": [round(x, 4) for x in pr],
        },
        "centered07": {
            "top1_accuracy": round(acc_cent, 4),
            "top3_accuracy": round(top3_cent, 4),
            "mean_self_score": round(mean_self_cent, 4),
            "mean_rank": round(mean_rank_cent, 2),
            "pairwise_cos_min_mean_max": [round(x, 4) for x in pc],
        },
        "elapsed_s": round(time.time() - t0, 1),
        "probes": probes,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("\n===== emotion probe validation =====")
    print(f"probes: {n} ({len(states)} states x 2 sentences), band {BAND[0]}:{BAND[1]}")
    print(f"RAW       top1={acc_raw * 100:.1f}%  top3={top3_raw * 100:.1f}%  "
          f"mean_self={mean_self_raw:+.4f}  mean_rank={mean_rank_raw:.2f}  "
          f"pair_cos min/mean/max={pr[0]:+.3f}/{pr[1]:+.3f}/{pr[2]:+.3f}")
    print(f"CENTERED  top1={acc_cent * 100:.1f}%  top3={top3_cent * 100:.1f}%  "
          f"mean_self={mean_self_cent:+.4f}  mean_rank={mean_rank_cent:.2f}  "
          f"pair_cos min/mean/max={pc[0]:+.3f}/{pc[1]:+.3f}/{pc[2]:+.3f}")
    print(f"summary -> {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
