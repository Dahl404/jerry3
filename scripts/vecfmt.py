#!/usr/bin/env python3
"""Jerry-3 vector container helpers (W12): JR3CAP1 capture reader, QMAPVEC1 and
JR3ROL1 writers, unit-RMS row normalisation.

Formats (see docs/ARCHITECTURE.md):
  JR3CAP1 : magic[8] "JR3CAP1\\0", u32 n_layer, u32 n_embd, u32 n_cap,
            u32 layers[n_cap], f32 means[n_cap][n_embd]
  QMAPVEC1: magic[8] "QMAPVEC1", u32 n_layers, u32 n_embd, then a, b, diff
            f32[L][D] row-major (emotion state file)
  JR3ROL1 : magic[8] "JR3ROL1\\0", u32 n_stored, u32 n_embd, u32 first_layer,
            u32 flags (bit0 = unit-RMS rows), f32 diff[n_stored][n_embd]
"""
import array
import os
import struct
import sys

CAP_MAGIC = b"JR3CAP1\x00"
QMAP_MAGIC = b"QMAPVEC1"
ROL_MAGIC = b"JR3ROL1\x00"
ROL_FLAG_UNIT_RMS = 1


def read_capture(path):
    """Read a JR3CAP1 capture file -> (n_layer, n_embd, {layer: [f32; n_embd]})."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != CAP_MAGIC:
            raise ValueError(f"{path}: bad JR3CAP1 magic {magic!r}")
        n_layer, n_embd, n_cap = struct.unpack("<III", f.read(12))
        layers = struct.unpack(f"<{n_cap}I", f.read(4 * n_cap))
        rows = {}
        for layer in layers:
            buf = array.array("f")
            buf.fromfile(f, n_embd)
            if sys.byteorder != "little":
                buf.byteswap()
            rows[layer] = buf
        extra = f.read(1)
        if extra:
            raise ValueError(f"{path}: trailing bytes after JR3CAP1 data")
    return n_layer, n_embd, rows


def read_qmapvec1_diff(path):
    """Read a QMAPVEC1 state-vector file -> (n_layers, n_embd, diff {layer: row})."""
    with open(path, "rb") as f:
        if f.read(8) != QMAP_MAGIC:
            raise ValueError(f"{path}: bad QMAPVEC1 magic")
        n_layers, n_embd = struct.unpack("<II", f.read(8))
        f.seek(2 * n_layers * n_embd * 4, os.SEEK_CUR)   # skip a_mean, b_mean
        rows = {}
        for layer in range(n_layers):
            buf = array.array("f")
            buf.fromfile(f, n_embd)
            if sys.byteorder != "little":
                buf.byteswap()
            rows[layer] = buf
        if f.read(1):
            raise ValueError(f"{path}: trailing bytes after QMAPVEC1 diff")
    return n_layers, n_embd, rows


def row_diff(a, b):
    """Per-element a - b for two float sequences -> array('f')."""
    return array.array("f", (x - y for x, y in zip(a, b)))


def unit_rms(d):
    """Return d scaled to unit RMS (sqrt(mean(v^2)) == 1); zero row stays zero."""
    n = len(d)
    if n == 0:
        return array.array("f")
    ms = sum(float(v) * float(v) for v in d) / n
    rms = ms ** 0.5
    if rms <= 1e-9:
        return array.array("f", [0.0] * n)
    inv = 1.0 / rms
    out = array.array("f", (float(v) * inv for v in d))
    return out


def mean_rows(rows_list, n_embd):
    """Mean of a list of row arrays -> array('f') of length n_embd."""
    inv = 1.0 / len(rows_list)
    out = array.array("f", [0.0] * n_embd)
    for r in rows_list:
        for i in range(n_embd):
            out[i] += float(r[i]) * inv
    return out


def _write_le(f, arr):
    if sys.byteorder != "little":
        arr = array.array("f", arr)
        arr.byteswap()
    arr.tofile(f)


def atomic_write(path, write_fn):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write_fn(f)
    os.replace(tmp, path)


def write_qmapvec1(path, a_rows, b_rows, d_rows, n_layers, n_embd):
    """Write QMAPVEC1: a/b/diff each n_layers x n_embd f32 row-major.
    a_rows/b_rows/d_rows are {layer: array('f')} covering 0..n_layers-1."""
    def emit(f):
        f.write(QMAP_MAGIC)
        f.write(struct.pack("<II", n_layers, n_embd))
        for mat in (a_rows, b_rows, d_rows):
            for layer in range(n_layers):
                row = mat[layer]
                if len(row) != n_embd:
                    raise ValueError(f"layer {layer}: row len {len(row)} != {n_embd}")
                _write_le(f, row)
    atomic_write(path, emit)


def write_jr3rol1(path, d_rows, first_layer, n_stored, n_embd):
    """Write JR3ROL1: band layers first_layer..first_layer+n_stored-1, unit-RMS rows."""
    def emit(f):
        f.write(ROL_MAGIC)
        f.write(struct.pack("<IIII", n_stored, n_embd, first_layer, ROL_FLAG_UNIT_RMS))
        for k in range(n_stored):
            _write_le(f, d_rows[first_layer + k])
    atomic_write(path, emit)
