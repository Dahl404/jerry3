#!/usr/bin/env python3
"""W12 Phase A: build the 24 emotion state vectors for MiniCPM5.

For each state e in the Jerry-3 default set (docs/ARCHITECTURE.md):
  1. capture assets/emotions/<state>.txt prompts (wordless probes, one per line,
     '#' comments skipped) with `jerry3 --capture --capture-layers 0:27`
     (prompt-only eval, fresh memory per sentence, last-token residual, all layers);
  2. capture neutral.txt once;
  3. mean_e - mean_neutral per layer, normalised to unit RMS per layer;
  4. write assets/emotions/<state>.bin (QMAPVEC1: a=mean_e, b=mean_neutral, diff);
  5. write assets/emotions/index.json (states, dims, band, sha256, probe files).

Resumable: existing working captures are reused unless --force is given.
Captures live in tmpwork/emotions/ (working files, not shipped).
"""
import argparse
import array
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecfmt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMO_DIR = os.path.join(REPO, "assets", "emotions")
WORK_DIR = os.path.join(REPO, "tmpwork", "emotions")
MODEL = os.path.expanduser("~/models/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf")
MODEL_SHA256_PREFIX = "eaf2ebe86871055a"   # assets/emotions/index.json
JERRY3 = os.path.join(REPO, "jerry3")

N_LAYERS = 28
N_EMBD = 2048
CAP_LO, CAP_HI = 0, 27                    # all layers stored (docs/ARCHITECTURE.md)
PROBE_BAND = (7, 25)                      # floor(0.25*L) .. floor(0.90*L)

# Jerry-3 default emotion set (docs/ARCHITECTURE.md), sorted for a stable list.
STATES = sorted([
    "thinking", "focused", "curious", "scheming", "eureka", "confused", "surprised",
    "calm", "content", "pleased", "excited", "amused", "proud", "grateful", "hopeful",
    "bored", "tired", "grumpy", "upset", "worried", "embarrassed", "apologetic",
    "skeptical", "relieved",
])


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def read_sentences(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_prompts(name, sentences, force=False):
    """Capture a prompt set with jerry3 --capture; reuse existing .cap unless force."""
    os.makedirs(os.path.join(WORK_DIR, "prompts"), exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "captures"), exist_ok=True)
    prompt_path = os.path.join(WORK_DIR, "prompts", name + ".txt")
    cap_path = os.path.join(WORK_DIR, "captures", name + ".cap")
    with open(prompt_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    if os.path.exists(cap_path) and not force:
        log(f"capture {name}: reuse {os.path.relpath(cap_path, REPO)} ({len(sentences)} prompts)")
        return cap_path
    t0 = time.time()
    cmd = [JERRY3, "-m", MODEL, "--capture", cap_path,
           "--capture-layers", f"{CAP_LO}:{CAP_HI}",
           "--capture-prompts", prompt_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit(f"capture failed for {name} (rc={res.returncode})")
    wrote = [l for l in res.stderr.splitlines() if "capture: wrote" in l]
    log(f"capture {name}: {len(sentences)} prompts in {time.time() - t0:.1f}s | "
        f"{wrote[-1].strip() if wrote else '?'}")
    return cap_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-capture even if .cap exists")
    ap.add_argument("--skip-index", action="store_true")
    args = ap.parse_args()

    os.makedirs(EMO_DIR, exist_ok=True)
    missing = [s for s in STATES if not os.path.exists(os.path.join(EMO_DIR, s + ".txt"))]
    if missing:
        raise SystemExit(f"missing probe files: {missing}")

    t_start = time.time()
    neutral_sents = read_sentences(os.path.join(EMO_DIR, "neutral.txt"))
    log(f"neutral: {len(neutral_sents)} sentences")
    neutral_cap = capture_prompts("neutral", neutral_sents, args.force)
    nl, ne, neutral_rows = vecfmt.read_capture(neutral_cap)
    if (nl, ne) != (N_LAYERS, N_EMBD):
        raise SystemExit(f"neutral capture shape {nl}x{ne} != {N_LAYERS}x{N_EMBD}")

    files = []
    for idx, state in enumerate(STATES, 1):
        sents = read_sentences(os.path.join(EMO_DIR, state + ".txt"))
        cap = capture_prompts(state, sents, args.force)
        n_l, n_e, rows = vecfmt.read_capture(cap)
        if (n_l, n_e) != (N_LAYERS, N_EMBD) or sorted(rows) != list(range(N_LAYERS)):
            raise SystemExit(f"{state}: unexpected capture shape/layers")
        a_rows, b_rows, d_rows = {}, {}, {}
        for layer in range(N_LAYERS):
            a_rows[layer] = rows[layer]
            b_rows[layer] = neutral_rows[layer]
            d_rows[layer] = vecfmt.unit_rms(vecfmt.row_diff(rows[layer], neutral_rows[layer]))
        out_path = os.path.join(EMO_DIR, state + ".bin")
        vecfmt.write_qmapvec1(out_path, a_rows, b_rows, d_rows, N_LAYERS, N_EMBD)
        probe_path = os.path.join(EMO_DIR, state + ".txt")
        files.append({
            "state": state,
            "file": state + ".bin",
            "sha256": sha256_file(out_path),
            "size": os.path.getsize(out_path),
            "source_probe_file": state + ".txt",
            "source_probe_sha256": sha256_file(probe_path),
            "n_probe_sentences": len(sents),
            "n_stored": N_LAYERS,
            "n_embd": N_EMBD,
        })
        log(f"built {state}: {os.path.basename(out_path)} "
            f"{files[-1]['size']} B sha256={files[-1]['sha256'][:16]}…")

    elapsed = time.time() - t_start
    if not args.skip_index:
        index = {
            "format": "QMAPVEC1",
            "kind": "emotions",
            "model": {
                "name": "MiniCPM5-15B-A2.5B-Q3_gud-LCO",
                "arch": "minicpm5_moe",
                "n_layer": N_LAYERS,
                "n_embd": N_EMBD,
                "gguf_sha256_prefix": MODEL_SHA256_PREFIX,
            },
            "states": STATES,
            "n_states": len(STATES),
            "dims": {"n_layers": N_LAYERS, "n_embd": N_EMBD, "layers_captured": [CAP_LO, CAP_HI]},
            "probe_band": {"first": PROBE_BAND[0], "last": PROBE_BAND[1],
                           "convention": "pre_block_rms_norm"},
            "capture": {
                "method": "last_token",
                "framing": "raw probe sentence + model BOS (add_special), no chat template, "
                           "fresh memory per sentence",
                "contrast": "unitRMS(mean_state - mean_neutral) per layer",
                "neutral_file": "neutral.txt",
                "neutral_sentences": len(neutral_sents),
                "alpha_centered": None,
                "axis_clean": False,
            },
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": files,
        }
        idx_path = os.path.join(EMO_DIR, "index.json")
        tmp = idx_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
            f.write("\n")
        os.replace(tmp, idx_path)
        log(f"wrote {os.path.relpath(idx_path, REPO)} ({len(files)} states)")
    log(f"done in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
