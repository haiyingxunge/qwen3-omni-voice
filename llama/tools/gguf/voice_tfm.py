import sys

sys.path.insert(0, "tools/talker-test")
from extract_voice_from_unified import read_header

kv, ts, ds = read_header(r"E:\dol\models-omni\omni_voice_q8.gguf")
for t in ts:
    n = t["name"]
    if "tfm" in n or n.startswith("a.gen.wav.up.0."):
        print(f"{n:48s} {t['dims']}")
