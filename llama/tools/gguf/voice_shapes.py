import re
import sys

sys.path.insert(0, "tools/talker-test")
from extract_voice_from_unified import read_header

kv, ts, ds = read_header(r"E:\dol\models-omni\omni_voice_q8.gguf")
for t in ts:
    n = t["name"]
    if n.startswith(("a.gen.wav.tfm.0.", "a.gen.wav.tfm.4.", "a.gen.wav.up.0.", "a.gen.wav.up.3.",
                     "a.gen.wav.dac.blk.0.", "a.gen.wav.dac.blk.3.", "a.gen.wav.dac.entry",
                     "a.gen.wav.dac.post")):
        print(f"{n:46s} {t['dims']}")
print("tfm layers:", len({re.match(r"a\.gen\.wav\.tfm\.(\d+)", t["name"]).group(1)
                          for t in ts if t["name"].startswith("a.gen.wav.tfm.")}))
print("up blocks:", len({re.match(r"a\.gen\.wav\.up\.(\d+)", t["name"]).group(1)
                         for t in ts if t["name"].startswith("a.gen.wav.up.")}))
print("dac blocks:", len({re.match(r"a\.gen\.wav\.dac\.blk\.(\d+)", t["name"]).group(1)
                          for t in ts if t["name"].startswith("a.gen.wav.dac.blk.")}))
