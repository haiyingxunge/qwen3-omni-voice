import sys

sys.path.insert(0, "tools/talker-test")
from extract_voice_from_unified import read_header

kv, ts, ds = read_header(r"E:\dol\models-omni\omni_voice_q8.gguf")
for t in ts:
    if "projection" in t["name"] or "codec_special" in t["name"]:
        print(f"{t['name']:48s} {t['dims']} type={t['type']}")
