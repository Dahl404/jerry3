#!/usr/bin/env python3
"""
Compile custom Hexagon v79 HVX kernels with Termux clang + ld.lld,
inject in-place into the 19,812-byte sort256_top_k_hvx region (0x1584f0..0x15d254)
of libggml-htp-v79.so.orig (replacing sort256_top_k_hvx with a fast HVX top-k
and using the freed ~19 KB of executable .text for custom matmul/MoE kernels),
patch the PC-relative function pointer loads, and recompute the SWIV CRC32 section.
"""

import os
import struct
import subprocess
import sys
import zlib

# Paths are resolved from this file: <repo>/scripts/htp-custom/patch_htp.py.
# The library directory defaults to <repo>/npu-libs and can be overridden with
# JERRY3_NPU_LIBS_DIR (same variable scripts/fetch-npu-libs.sh honours).
DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(DIR))
LIBS = os.environ.get("JERRY3_NPU_LIBS_DIR") or os.path.join(REPO, "npu-libs")
ORIG_SO = os.path.join(LIBS, "libggml-htp-v79.so.orig")
OUT_SO = os.path.join(LIBS, "libggml-htp-v79.so")

# Code cave selection.  Two different .text regions can host the injected code:
#   CAVE=sort256 (default): the 19,812-byte sort256_top_k_hvx body.  Entry 0x1584f0
#       gets a 4-byte `jump` trampoline into the blob (so the fast top-k replaces
#       the original), leaving ~19.8 KB of room for all kernels.
#   CAVE=sort128: the 8,296-byte sort128_top_k_hvx body (NOT used by MiniCPM5: its
#       160-way router top-k goes through sort256).  Leaves sort256_top_k_hvx
#       untouched => bit-exact TOP_K, only the matmul hooks change.  Fits the
#       reduced kernel set (compile with -DOMIT_TOPK -DOMIT_MV2D).
CAVE = os.environ.get("CAVE", "sort256")
if CAVE == "sort128":
    SORT256_VADDR = 0x1584F0   # (unused, kept for readability)
    CAVE_ENTRY    = 0x156480   # sort128_top_k_hvx entry
    INJECT_VADDR  = 0x156500  # 128-byte aligned (HVX vector constant alignment!)
    INJECT_LIMIT  = 0x1584E8
    ENTRY_SYM     = "custom_hvx_mm_id_tiled"
else:
    SORT256_VADDR = 0x1584F0
    CAVE_ENTRY    = 0x1584F0
    INJECT_VADDR  = 0x158500  # 32-byte aligned for Hexagon loop0 alignment
    INJECT_LIMIT  = 0x15D254
    ENTRY_SYM     = "custom_sort256_top_k_hvx"
MAX_SIZE = INJECT_LIMIT - INJECT_VADDR

# Known symbols in libggml-htp-v79.so.orig
SYMS = {
    "orig_hvx_mm_id_tiled":    0x00092630,
    "orig_hvx_mv_id_tiled":    0x00092C60,
    "orig_hvx_mv_id_nx_tiled": 0x00094230,
    "orig_hvx_mm_nx_2d_tiled": 0x00095100,
    "orig_hvx_mv_2d_tiled":    0x00082DB0,
    "orig_store_row_f16_none":  0x000836D0,
    "orig_store_row_f32_none":  0x00083818,
    "orig_store_row_f16_scale": 0x000834B0,
    "orig_store_row_f32_scale": 0x00083540,
    "orig_argsort_ramp_lut":    0x0019CE00,
}

# Hook sites: (packet_vaddr, reg_name, end_of_packet, expected_orig_bytes, target_sym, flag_name)
ALL_HOOKS = [
    # 1. In hvx_mm_matmul_id:
    #    92310: 0c 40 00 00   immext(#0x300)
    #    92314: 14 50 49 6a   r20 = add(pc,##0x320) -> 0x92630 (hvx_mm_id_tiled)
    (0x00092310, "r20", False, bytes.fromhex("0c4000001450496a"), "custom_hvx_mm_id_tiled", "mm_id"),

    # 2. In hvx_mm_matmul_id_nx:
    #    93654: 2f 40 00 00   immext(#0xbc0)
    #    93658: 0e 4e 49 6a   r14 = add(pc,##0xbdc) -> 0x94230 (hvx_mv_id_nx_tiled)
    (0x00093654, "r14", False, bytes.fromhex("2f4000000e4e496a"), "custom_hvx_mv_id_nx_tiled", "mv_id_nx"),

    # 3. In hvx_mm_matmul_nx:
    #    95084: 01 40 00 00   immext(#0x40)
    #    95088: 01 5e 49 6a   r1 = add(pc,##0x7c) -> 0x95100 (hvx_mm_nx_2d_tiled)
    (0x00095084, "r1",  False, bytes.fromhex("01400000015e496a"), "custom_hvx_mm_nx_2d_tiled", "mm_nx"),

    # 4. In hvx_mm_matmul:
    #    7fbb8: c7 40 00 00   immext(#0x31c0)
    #    7fbbc: 03 dc 49 6a   r3 = add(pc,##0x31f8) } -> 0x82db0 (hvx_mv_2d_tiled), standalone packet!
    (0x0007FBB8, "r3",  True,  bytes.fromhex("c740000003dc496a"), "custom_hvx_mv_2d_tiled", "mv_2d"),
]


def run(cmd):
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def assemble_add_pc(reg, delta, end_of_packet):
    """Assemble `{ reg = add(pc, ##delta); ... }` using clang -target hexagon."""
    if end_of_packet:
        src = f".text\n{{\n  {reg} = add(pc, ##{delta})\n}}\n"
        expect_len = 8
        expect_p1 = 3
    else:
        src = f".text\n{{\n  {reg} = add(pc, ##{delta})\n  nop\n}}\n"
        expect_len = 12
        expect_p1 = 1

    s_path = f"{DIR}/_patch_tmp.s"
    o_path = f"{DIR}/_patch_tmp.o"
    b_path = f"{DIR}/_patch_tmp.bin"
    with open(s_path, "w") as f:
        f.write(src)
    subprocess.run(
        ["clang", "-target", "hexagon", "-mv79", "-c", s_path, "-o", o_path],
        check=True,
    )
    subprocess.run(
        ["llvm-objcopy", "-O", "binary", "-j", ".text", o_path, b_path],
        check=True,
    )
    with open(b_path, "rb") as f:
        raw = f.read()
    assert len(raw) == expect_len, f"Expected {expect_len} bytes, got {len(raw)}"
    w0, w1 = struct.unpack("<II", raw[:8])
    assert ((w0 >> 14) & 3) == 1, f"w0 parse bits unexpected: {w0:#x}"
    assert ((w1 >> 14) & 3) == expect_p1, f"w1 parse bits unexpected: {w1:#x} (want {expect_p1})"
    return raw[:8]


def assemble_jump(delta):
    """Assemble standalone `{ jump .+delta }` (4 bytes) using clang -target hexagon."""
    src = f".text\n{{\n  jump . + {delta}\n}}\n"
    s_path = f"{DIR}/_patch_tmp.s"
    o_path = f"{DIR}/_patch_tmp.o"
    b_path = f"{DIR}/_patch_tmp.bin"
    with open(s_path, "w") as f:
        f.write(src)
    subprocess.run(["clang", "-target", "hexagon", "-mv79", "-c", s_path, "-o", o_path], check=True)
    subprocess.run(["llvm-objcopy", "-O", "binary", "-j", ".text", o_path, b_path], check=True)
    with open(b_path, "rb") as f:
        raw = f.read()
    assert len(raw) == 4, f"Expected 4 bytes for jump, got {len(raw)}"
    return raw


def compile_kernel(c_file):
    obj_file = f"{DIR}/custom_kernel.o"
    elf_file = f"{DIR}/custom_kernel.elf"
    bin_file = f"{DIR}/custom_kernel.bin"
    ld_file = f"{DIR}/custom_kernel.ld"

    with open(ld_file, "w") as f:
        f.write(f"""
SECTIONS {{
  . = {INJECT_VADDR:#x};
  .text : {{
    *(.text.entry)
    *(.text*)
    *(.rodata*)
  }}
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) *(.hexagon.attributes) }}
}}
""")

    compile_cmd = [
        "clang",
        "-target", "hexagon",
        "-mv79",
        "-mhvx=v79",
        "-mhvx-length=128B",
        "-O2",
        "-fno-unroll-loops",
        "-fPIC",
        "-fvisibility=hidden",
        "-ffreestanding",
        "-nostdlib",
        "-fno-stack-protector",
        "-fno-jump-tables",
        "-Wall", "-Wextra",
        *[f"-D{d}" for d in os.environ.get("EXTRA_DEFS", "").split() if d],
        "-c", c_file,
        "-o", obj_file,
    ]
    subprocess.run(compile_cmd, check=True)

    link_cmd = [
        "ld.lld",
        "-T", ld_file,
        "--gc-sections",
        "-e", ENTRY_SYM,
        "-o", elf_file,
        obj_file,
    ]
    for name, addr in SYMS.items():
        link_cmd.extend(["--defsym", f"{name}={addr:#x}"])

    subprocess.run(link_cmd, check=True)

    nm_out = run(["llvm-nm", "-S", "--numeric-sort", elf_file])
    sym_addrs = {}
    sym_sizes = {}
    for line in nm_out.splitlines():
        parts = line.strip().split()
        if len(parts) == 4:
            sym_addrs[parts[3]] = int(parts[0], 16)
            sym_sizes[parts[3]] = int(parts[1], 16)
        elif len(parts) == 3:
            sym_addrs[parts[2]] = int(parts[0], 16)

    assert ENTRY_SYM in sym_addrs

    sec_out = run(["llvm-readelf", "-S", elf_file])
    for bad in [".got", ".plt", ".data", ".bss", ".rela"]:
        if f" {bad} " in sec_out:
            raise RuntimeError(f"Unexpected section {bad} in custom_kernel.elf!\n{sec_out}")

    subprocess.run(
        ["llvm-objcopy", "-O", "binary", "-j", ".text", elf_file, bin_file],
        check=True,
    )
    with open(bin_file, "rb") as f:
        blob = f.read()

    print(f"Compiled custom kernel: {len(blob)} bytes (limit {MAX_SIZE} bytes, free {MAX_SIZE - len(blob)} bytes)")
    for k in [
        "custom_sort256_top_k_hvx",
        "custom_hvx_mm_id_tiled",
        "custom_hvx_mv_id_nx_tiled",
        "custom_hvx_mm_nx_2d_tiled",
        "custom_hvx_mv_2d_tiled",
        "run_moe_tiled_stream",
        "run_moe_id_batched_stream",
    ]:
        if k in sym_addrs:
            print(f"  {k:28s} = {sym_addrs[k]:#x} ({sym_sizes.get(k, 0)} bytes)")

    if len(blob) > MAX_SIZE:
        raise RuntimeError(f"Kernel too large: {len(blob)} > {MAX_SIZE}")
    return blob, sym_addrs


def compute_swiv_crc(data, phdrs):
    crc = 0
    for p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_flags, p_align in phdrs:
        if p_type != 1:  # PT_LOAD
            continue
        crc = zlib.crc32(data[p_offset:p_offset + p_filesz], crc)
        zero_sz = p_memsz - p_filesz
        if zero_sz > 0:
            crc = zlib.crc32(b"\x00" * zero_sz, crc)
    return crc & 0xFFFFFFFF


def patch_elf(blob, sym_addrs, enabled_flags=None):
    with open(ORIG_SO, "rb") as f:
        data = bytearray(f.read())

    e_phoff, e_shoff = struct.unpack_from("<II", data, 28)
    e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from("<HHHH", data, 42)
    assert e_phnum == 3 and e_phentsize == 32

    phdrs = [list(struct.unpack_from("<8I", data, e_phoff + i * 32)) for i in range(e_phnum)]

    swiv_shdr = struct.unpack_from("<10I", data, e_shoff + (e_shnum - 1) * e_shentsize)
    swiv_type, swiv_off, swiv_sz = swiv_shdr[1], swiv_shdr[4], swiv_shdr[5]
    assert swiv_type == 0xD3574956 and swiv_sz == 16, f"Unexpected SWIV shdr: {swiv_shdr}"
    assert data[swiv_off:swiv_off + 4] == b"SWIV"

    calc_orig_crc = compute_swiv_crc(data, phdrs)
    swiv_words = struct.unpack_from("<4sIII", data, swiv_off)
    crc_word_idx = None
    for idx in (1, 2, 3):
        if swiv_words[idx] == calc_orig_crc:
            crc_word_idx = idx
            break
    assert crc_word_idx is not None, "Could not match SWIV CRC field in ORIG_SO!"
    print(f"Verified ORIG SWIV CRC at SWIV+{crc_word_idx * 4} == {calc_orig_crc:#x}")

    # 1. Verify sort256_top_k_hvx region is inside LOAD #0 and overwrite in place
    assert phdrs[0][0] == 1 and phdrs[0][1] == 0 and phdrs[0][2] == 0
    assert INJECT_LIMIT <= phdrs[0][4]
    # NOTE: we reuse the 19,796-byte sort256_top_k_hvx body as the injected code cave.
    # The original sort256_top_k_hvx entry (0x1584f0) is therefore ALWAYS redirected
    # into our blob. Set SKIP_TOPK=1 in the environment to test the matmul hooks
    # WITHOUT any top-k change (the sort entry then just cannot be used, so the
    # cave must not be written; we instead abort).
    # Zero the cave body, write a 4-byte jump trampoline at the cave entry, copy blob.
    data[CAVE_ENTRY:INJECT_LIMIT] = b"\x00" * (INJECT_LIMIT - CAVE_ENTRY)
    cave_target = sym_addrs[ENTRY_SYM]
    tramp_bytes = assemble_jump(cave_target - CAVE_ENTRY)
    data[CAVE_ENTRY:CAVE_ENTRY + 4] = tramp_bytes
    data[INJECT_VADDR:INJECT_VADDR + len(blob)] = blob
    print(f"Cave {CAVE}: trampoline at {CAVE_ENTRY:#x}: jump {cave_target:#x} (bytes={tramp_bytes.hex()})")
    print(f"Injected {len(blob)} bytes at {INJECT_VADDR:#x}..{INJECT_VADDR + len(blob):#x}")

    # 2. Patch hook sites
    for vaddr, reg, end_of_packet, expected, sym_name, flag in ALL_HOOKS:
        if enabled_flags is not None and flag not in enabled_flags:
            print(f"Skipping hook {flag} ({sym_name})")
            continue
        actual = bytes(data[vaddr:vaddr + 8])
        assert actual == expected, f"Hook mismatch at {vaddr:#x}: got {actual.hex()}, expected {expected.hex()}"
        target = sym_addrs[sym_name]
        delta = target - vaddr
        patched_bytes = assemble_add_pc(reg, delta, end_of_packet)
        print(f"Hook [{flag:8s}] {vaddr:#x}: {reg} = add(pc, ##{delta:#x}) -> {target:#x} ({sym_name}), eop={end_of_packet}, bytes={patched_bytes.hex()}")
        data[vaddr:vaddr + 8] = patched_bytes

    # 3. Recompute SWIV CRC32
    new_crc = compute_swiv_crc(data, phdrs)
    struct.pack_into("<I", data, swiv_off + crc_word_idx * 4, new_crc)
    print(f"Updated SWIV CRC: {calc_orig_crc:#x} -> {new_crc:#x}")

    with open(OUT_SO, "wb") as f:
        f.write(data)
    os.chmod(OUT_SO, 0o755)
    print(f"Wrote patched DSP library: {OUT_SO}")


if __name__ == "__main__":
    args = sys.argv[1:]
    c_file = f"{DIR}/custom_moe_down.c"
    enabled = None
    for a in args:
        if a.endswith(".c"):
            c_file = a
        elif a.startswith("--only="):
            enabled = set(x for x in a.split("=", 1)[1].split(",") if x)
    blob, sym_addrs = compile_kernel(c_file)
    patch_elf(blob, sym_addrs, enabled_flags=enabled)
