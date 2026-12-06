import sys
sys.path.insert(0, "tools/talker-test")
from extract_voice_from_unified import read_header, nbytes
kv, ts, ds = read_header(r"E:\dol\models-omni\omni_voice_q8.gguf")
for t in ts:
    print(f"{t['name']:52s} {t['dims']}")
