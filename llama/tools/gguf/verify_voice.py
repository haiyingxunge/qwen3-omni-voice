import sys
sys.path.insert(0, "tools/talker-test")
from extract_voice_from_unified import read_header, nbytes
kv0, t0, ds0 = read_header("build-omni/hf_head.bin")
kv1, t1, ds1 = read_header(r"E:\dol\models-omni\omni_voice_q8.gguf")
src = {t["name"]: dict(t, abs=ds0 + t["offset"]) for t in t0}
d = {t["name"]: t for t in t1}
print("snake-ish names:", [n for n in d if "snake" in n or "res." in n][:6])
with open("build-omni/voice_span/span_00.bin", "rb") as f, open(r"E:\dol\models-omni\omni_voice_q8.gguf", "rb") as g:
    S = 19278075584
    bad = []
    for name in d:
        a, b = src[name], d[name]
        n = nbytes(a["dims"], a["type"])
        f.seek(a["abs"] - S); g.seek(ds1 + b["offset"])
        if f.read(n) != g.read(n):
            bad.append(name)
print("full sweep mismatches:", len(bad), "/", len(d), bad[:5])
print("total tensor bytes MiB:", sum(nbytes(t["dims"], t["type"]) for t in t1) / 2**20)
