"""Plan/extract the `talker.*` tensors out of a unified `qwen3omni` GGUF using HTTP range reads.

step 1 (--plan):  parse the header, print talker tensor inventory, byte ranges and merged spans.
step 2 (--fetch): download only the merged spans (needed bytes), keep them on disk.
step 3 (--build): assemble a standalone `qwen3omnitalker` GGUF from the downloaded spans.

Only the talker tensors are touched; the thinker / vision / audio / code2wav sections are ignored.
"""
import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
ALIGN = 32


def read_header(path):
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", magic
    ver, = struct.unpack("<I", f.read(4))
    n_tensor, n_kv = struct.unpack("<QQ", f.read(16))

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et == 8:
                for _ in range(n):
                    rstr()
                return f"<str[{n}]>"
            f.seek(SZ[et] * n, 1)
            return f"<arr t={et} n={n}>"
        return struct.unpack("<" + T[t], f.read(SZ[t]))[0]

    kv = {}
    for _ in range(n_kv):
        k = rstr()
        t, = struct.unpack("<I", f.read(4))
        kv[k] = rval(t)

    tensors = []
    for _ in range(n_tensor):
        name = rstr()
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        tensors.append({"name": name, "dims": list(dims), "type": tt, "offset": off})

    header_end = f.tell()
    f.close()
    return kv, tensors, header_end


# ggml type -> (block elements, bytes per block)
BLK = {
    0: (1, 4), 1: (1, 2), 2: (1, 18), 3: (1, 20), 6: (1, 22), 7: (1, 24), 8: (32, 34),
    9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
    24: (1, 1), 25: (1, 2), 26: (1, 4), 28: (1, 8), 29: (256, 56), 30: (256, 34),
    34: (256, 54), 35: (256, 66),
}


def nbytes(dims, tt):
    n = 1
    for d in dims:
        n *= d
    blk, sz = BLK[tt]
    assert n % blk == 0, (dims, tt)
    return n // blk * sz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, help="local file containing at least the GGUF header")
    ap.add_argument("--url", help="HF resolve URL of the full GGUF")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--fetch", help="directory to store downloaded spans")
    ap.add_argument("--build", help="output talker GGUF path")
    args = ap.parse_args()

    kv, tensors, header_end = read_header(args.head)
    data_start = (header_end + ALIGN - 1) // ALIGN * ALIGN
    align = int(kv.get("general.alignment", ALIGN))

    talker = [t for t in tensors if t["name"].startswith("talker.")]
    for t in talker:
        t["nbytes"] = nbytes(t["dims"], t["type"])
        t["abs"] = data_start + t["offset"]

    total = sum(t["nbytes"] for t in talker)
    print(f"layers seen: {sum(1 for t in talker if t['name'].endswith('attn_q.weight'))}")
    print(f"talker tensors: {len(talker)}   payload: {total / 2**30:.2f} GiB")
    from collections import Counter
    print("types:", Counter(t["type"] for t in talker))

    # merge into spans
    talker.sort(key=lambda t: t["abs"])
    spans = []
    GAP = 2 * 2**20
    for t in talker:
        s, e = t["abs"], t["abs"] + t["nbytes"]
        if spans and s - spans[-1][1] <= GAP:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    span_bytes = sum(e - s for s, e in spans)
    print(f"merged spans: {len(spans)}   download: {span_bytes / 2**30:.2f} GiB")
    for i, (s, e) in enumerate(spans):
        print(f"  span {i}: {s} .. {e-1}  ({(e-s)/2**20:.1f} MiB)")

    if args.plan:
        print("\nfirst/last talker tensors:")
        for t in talker[:6] + talker[-6:]:
            print(f"  {t['name']:60s} {t['dims']} t={t['type']} @{t['abs']} {t['nbytes']/2**20:.1f} MiB")

    if args.fetch:
        out = Path(args.fetch)
        out.mkdir(parents=True, exist_ok=True)
        jobs = []
        for i, (s, e) in enumerate(spans):
            dst = out / f"span_{i:02d}.bin"
            if dst.exists() and dst.stat().st_size == e - s:
                print(f"span {i}: cached")
                continue
            jobs.append((i, s, e, dst))
        for i, s, e, dst in jobs:
            print(f"fetching span {i}: {(e-s)/2**20:.1f} MiB ...", flush=True)
            cmd = ["curl.exe", "-L", "-s", "--retry", "3", "-r", f"{s}-{e-1}", "-o", str(dst), args.url]
            r = subprocess.run(cmd)
            if r.returncode != 0 or not dst.exists() or dst.stat().st_size != e - s:
                raise SystemExit(f"span {i} failed (exit {r.returncode})")

    if args.build:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
        import gguf
        from gguf.constants import GGMLQuantizationType as QT

        n_layer = sum(1 for t in talker if t["name"].endswith("attn_q.weight"))
        n_embd = next(t for t in talker if t["name"].endswith("token_embd.weight"))["dims"][0]
        n_vocab = next(t for t in talker if t["name"].endswith("token_embd.weight"))["dims"][1]
        q = next(t for t in talker if t["name"].endswith("blk.0.attn_q.weight"))
        n_head = 16
        head_dim = 128
        k = next(t for t in talker if t["name"].endswith("blk.0.attn_k.weight"))
        n_head_kv = k["dims"][1] // head_dim
        gi = next(t for t in talker if t["name"].endswith("blk.0.ffn_gate_inp.weight"))
        n_expert = gi["dims"][1]
        ex = next(t for t in talker if t["name"].endswith("blk.0.ffn_gate_exps.weight"))
        n_ff_exp = ex["dims"][1]
        sh = next(t for t in talker if t["name"].endswith("blk.0.ffn_gate_shexp.weight"))
        n_ff_shexp = sh["dims"][1]

        fw = gguf.GGUFWriter(str(args.build), "qwen3omnitalker")
        fw.add_context_length(32768)
        fw.add_embedding_length(n_embd)
        fw.add_block_count(n_layer)
        fw.add_feed_forward_length(n_ff_shexp)
        fw.add_head_count(n_head)
        fw.add_head_count_kv(n_head_kv)
        fw.add_key_length(head_dim)
        fw.add_value_length(head_dim)
        fw.add_layer_norm_rms_eps(1e-6)
        fw.add_rope_freq_base(1e6)
        fw.add_expert_count(n_expert)
        fw.add_expert_used_count(6)
        fw.add_expert_feed_forward_length(n_ff_exp)
        fw.add_expert_shared_feed_forward_length(n_ff_shexp)
        fw.add_vocab_size(n_vocab)

        names = [f"<|codec_{i}|>" for i in range(n_vocab)]
        for nm, idx in (("codec_bos_token_id", 2149), ("codec_eos_token_id", 2150),
                        ("codec_pad_token_id", 2148), ("codec_nothink_token_id", 2155),
                        ("codec_think_bos_token_id", 2156), ("codec_think_eos_token_id", 2157)):
            if idx < n_vocab:
                names[idx] = f"<|{nm[:-len('_token_id')]}|>"
        fw.add_tokenizer_model("none")
        fw.add_token_list([t.encode() for t in names])
        fw.add_token_types([gguf.TokenType.CONTROL] * n_vocab)
        fw.add_eos_token_id(2150)
        fw.add_add_bos_token(False)
        fw.add_add_eos_token(False)

        print(f"building: layers={n_layer} embd={n_embd} heads={n_head}/{n_head_kv} hd={head_dim} "
              f"experts={n_expert} ff_exp={n_ff_exp} shexp={n_ff_shexp} vocab={n_vocab}")

        for t in talker:
            # locate the span that holds this tensor
            hit = [(s, e) for s, e in spans if s <= t["abs"] and t["abs"] + t["nbytes"] <= e]
            assert hit, t["name"]
            s, e = hit[0]
            span_file = Path(args.fetch) / f"span_{spans.index([s, e]):02d}.bin"
            with open(span_file, "rb") as f:
                f.seek(t["abs"] - s)
                raw = f.read(t["nbytes"])
            arr = np.frombuffer(raw, dtype=np.uint8)
            name = t["name"][len("talker."):]
            # add_tensor() takes the BYTE shape in HF order (writer reverses it on write); the last
            # dim is expressed in bytes for raw quantized tensors and converted back internally.
            blk, sz = BLK[t["type"]]
            hf_shape = list(reversed(t["dims"]))
            byte_shape = hf_shape[:-1] + [hf_shape[-1] // blk * sz]
            fw.add_tensor(name, arr, raw_dtype=QT(t["type"]), raw_shape=byte_shape)

        fw.write_header_to_file()
        fw.write_kv_data_to_file()
        fw.write_tensors_to_file()
        fw.close()
        print(f"wrote {args.build}  ({Path(args.build).stat().st_size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
