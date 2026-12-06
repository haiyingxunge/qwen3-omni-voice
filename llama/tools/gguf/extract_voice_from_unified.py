"""Extract the voice half (MTP + Code2Wav) plus the talker text front-end from the unified
`qwen3omni` GGUF into a standalone gen-audio mmproj, using HTTP range reads.

Selection:
  a.gen.code.*          MTP code predictor (5 layers)
  a.gen.wav.*           Code2Wav vocoder (DAC blocks + SWA transformer)
  text_projection.*     talker text front-end MLP (2048 -> 1024)
  codec_special_embd.*  rows for the Omni codec special tokens

Written with general.architecture=clip and the clip.gen.audio.* hparams copied verbatim, i.e. a
"gen-audio only" mmproj (no vision / no input audio encoder).
"""
import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BLK = {0: (1, 4), 1: (1, 2), 2: (1, 18), 3: (1, 20), 6: (1, 22), 7: (1, 24), 8: (32, 34),
       9: (32, 36), 30: (256, 34)}
ALIGN = 32
PREFIXES = ("a.gen.", "text_projection.", "codec_special")


def read_header(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, = struct.unpack("<I", f.read(4))
    n_tensor, n_kv = struct.unpack("<QQ", f.read(16))

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    kv = []
    for _ in range(n_kv):
        k = rstr()
        t, = struct.unpack("<I", f.read(4))
        if t == 8:
            v = rstr()
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            items = []
            if et == 8:
                for _ in range(n):
                    items.append(rstr())
            else:
                raw = f.read(SZ[et] * n)
                items = list(struct.unpack("<" + T[et] * n, raw))
            v = (et, items)
        else:
            v = struct.unpack("<" + T[t], f.read(SZ[t]))[0]
        kv.append((k, t, v))

    tensors = []
    for _ in range(n_tensor):
        name = rstr()
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        tensors.append({"name": name, "dims": list(dims), "type": tt, "offset": off})

    end = f.tell()
    f.close()
    return kv, tensors, (end + ALIGN - 1) // ALIGN * ALIGN


def nbytes(dims, tt):
    n = 1
    for d in dims:
        n *= d
    blk, sz = BLK[tt]
    return n // blk * sz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--url")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--fetch")
    ap.add_argument("--build")
    args = ap.parse_args()

    kv, tensors, data_start = read_header(args.head)
    sel = [t for t in tensors if t["name"].startswith(PREFIXES)]
    for t in sel:
        t["nbytes"] = nbytes(t["dims"], t["type"])
        t["abs"] = data_start + t["offset"]

    total = sum(t["nbytes"] for t in sel)
    print(f"selected {len(sel)} tensors, {total / 2**20:.1f} MiB")
    print(f"  code: {sum(1 for t in sel if t['name'].startswith('a.gen.code.'))}"
          f"  wav:  {sum(1 for t in sel if t['name'].startswith('a.gen.wav.'))}"
          f"  front:{sum(1 for t in sel if not t['name'].startswith('a.gen.'))}")

    sel.sort(key=lambda t: t["abs"])
    spans = []
    for t in sel:
        s, e = t["abs"], t["abs"] + t["nbytes"]
        if spans and s - spans[-1][1] <= 2 * 2**20:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    print(f"spans: {len(spans)}  download {sum(e - s for s, e in spans) / 2**20:.1f} MiB")
    for i, (s, e) in enumerate(spans):
        print(f"  {i}: {s} .. {e-1}  ({(e-s)/2**20:.1f} MiB)")

    if args.plan:
        for t in sel[:8]:
            print(f"  e.g. {t['name']:44s} {t['dims']} t={t['type']}")
        return

    # ---- fetch ----
    out = Path(args.fetch)
    out.mkdir(parents=True, exist_ok=True)
    for i, (s, e) in enumerate(spans):
        dst = out / f"span_{i:02d}.bin"
        if dst.exists() and dst.stat().st_size == e - s:
            print(f"span {i}: cached")
            continue
        print(f"fetching {i}: {(e-s)/2**20:.1f} MiB ...", flush=True)
        r = subprocess.run(["curl.exe", "-L", "-s", "--retry", "3", "-r", f"{s}-{e-1}", "-o", str(dst), args.url])
        if r.returncode != 0 or dst.stat().st_size != e - s:
            raise SystemExit(f"span {i} failed")

    if not args.build:
        return

    # ---- build ----
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    import gguf
    from gguf.constants import GGMLQuantizationType as QT

    fw = gguf.GGUFWriter(str(args.build), "clip")
    for k, t, v in kv:
        if k.startswith("clip.gen.") or k == "clip.has_gen_audio_encoder":
            if t == 8:
                fw.add_string(k, v)
            elif t == 4:
                fw.add_uint32(k, v)
            elif t == 6:
                fw.add_float32(k, v)
            elif t == 7:
                fw.add_bool(k, v)
            elif t == 5:
                fw.add_int32(k, v)
            elif t == 10:
                fw.add_uint64(k, v)
            elif t == 11:
                fw.add_int64(k, v)
            elif t == 12:
                fw.add_float64(k, v)
            else:
                raise SystemExit(f"unhandled kv type {t} for {k}")
    fw.add_string("general.name", "Qwen3-Omni voice (MTP + Code2Wav)")

    for t in sel:
        span_idx = next(i for i, (s, e) in enumerate(spans) if s <= t["abs"] and t["abs"] + t["nbytes"] <= e)
        s, _ = spans[span_idx]
        with open(out / f"span_{span_idx:02d}.bin", "rb") as f:
            f.seek(t["abs"] - s)
            raw = f.read(t["nbytes"])
        blk, sz = BLK[t["type"]]
        hf = list(reversed(t["dims"]))
        byte_shape = hf[:-1] + [hf[-1] // blk * sz]
        fw.add_tensor(t["name"], np.frombuffer(raw, dtype=np.uint8),
                      raw_dtype=QT(t["type"]), raw_shape=byte_shape)

    fw.write_header_to_file()
    fw.write_kv_data_to_file()
    fw.write_tensors_to_file()
    fw.close()
    print(f"wrote {args.build} ({Path(args.build).stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
