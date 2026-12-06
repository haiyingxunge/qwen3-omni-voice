"""用 faster-whisper 回识别合成结果，检查"念的是不是那句话"。

用法：
    python asr_check.py <wav目录> [文件名后缀]

默认扫 <wav目录>/*_0.wav（omni_ab.py 每个配置第 0 次的那个）。不需要 ffmpeg：
自己读 RIFF、用 np.interp 从 24 kHz 重采样到 16 kHz（装 scipy 也行，但 numpy 2 下会崩）。
"""
import os, sys, glob, struct
import numpy as np
from faster_whisper import WhisperModel

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get('TEMP', '/tmp'), 'omni_ab')
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else '_0'


def read_wav(path):
    data = open(path, 'rb').read()
    i = 12
    while i < len(data):
        cid = data[i:i + 4]
        size = struct.unpack('<I', data[i + 4:i + 8])[0]
        if cid == b'data':
            return np.frombuffer(data[i + 8:i + 8 + size], dtype='<i2').astype(np.float32) / 32768.0
        i += 8 + size + (size & 1)
    raise ValueError(path)


model = WhisperModel('tiny', device='cpu', compute_type='int8')

for f in sorted(glob.glob(os.path.join(OUT, '*' + SUFFIX + '.wav'))):
    pcm = read_wav(f)
    n16 = int(len(pcm) * 2 / 3)
    pcm16 = np.interp(np.arange(n16) * 1.5, np.arange(len(pcm)), pcm).astype(np.float32)
    lang = 'en' if f.endswith('_en' + SUFFIX + '.wav') else 'zh'
    segs, _ = model.transcribe(pcm16, language=lang, beam_size=1, vad_filter=False)
    text = ''.join(s.text for s in segs).strip()
    print(f'{os.path.basename(f):28s} {len(pcm) / 24000:6.2f}s | {text}', flush=True)
