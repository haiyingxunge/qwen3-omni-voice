"""第二轮：短句退化率 + 采样种子的方差。"""
import os, json, subprocess, hashlib, struct, threading, queue, time
import numpy as np

EXE = os.environ.get('OMNI_TALKER_EXE', 'llama-omni-tts')
THINKER = os.environ['OMNI_THINKER_GGUF']
TALKER = os.environ['OMNI_TALKER_GGUF']
VOICE = os.environ['OMNI_VOICE_GGUF']
OUT = os.environ.get('OMNI_BENCH_OUT') or os.path.join(os.environ.get('TEMP', '/tmp'), 'omni_ab2')
os.makedirs(OUT, exist_ok=True)

TEXTS = [
    '今天天气不错。',
    '好的。',
    '我明白了。',
    '请稍等，我查一下。',
    '这个问题有点复杂，我们一步一步来。',
    'Okay.',
]
SPEAKER = 'chelsie'

# (名字, flags)
CONFIGS = [('greedy', ['--top-k', '1', '--seed', '1'])]
for s in (1, 2, 3, 4):
    CONFIGS.append((f'sample_s{s}', ['--top-k', '0', '--seed', str(s)]))


def read_wav(path):
    data = open(path, 'rb').read()
    i = 12
    while i < len(data):
        cid = data[i:i + 4]
        size = struct.unpack('<I', data[i + 4:i + 8])[0]
        if cid == b'data':
            return np.frombuffer(data[i + 8:i + 8 + size], dtype='<i2').astype(np.float64) / 32768.0
        i += 8 + size + (size & 1)
    raise ValueError(path)


def voiced(pcm, thresh=0.01):
    hop = 240
    n = len(pcm) // hop
    e = np.array([np.sqrt(np.mean(pcm[i * hop:(i + 1) * hop] ** 2)) for i in range(n)])
    idx = np.where(e > thresh)[0]
    if not len(idx):
        return 0.0, 0.0
    return (idx[-1] + 1) * 0.01, float(e.mean())


def run(name, flags):
    log = os.path.join(OUT, f'{name}.log')
    lf = open(log, 'wb')
    cmd = [EXE, '--thinker', THINKER, '--talker', TALKER, '--mmproj', VOICE,
           '--server', '--speaker', SPEAKER, '--max-frames', '900'] + flags
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, bufsize=0)
    t0 = time.time()
    while time.time() - t0 < 300:
        if b'server: ready' in open(log, 'rb').read():
            break
        time.sleep(0.3)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout], daemon=True).start()

    res = []
    for i, text in enumerate(TEXTS):
        out = os.path.join(OUT, f'{name}_{i}.wav')
        p.stdin.write(f'{SPEAKER}\t900\t{out}\t{text}\n'.encode('utf-8'))
        p.stdin.flush()
        resp = q.get(timeout=300).decode('utf-8', 'replace').strip()
        if not resp.startswith('OK'):
            res.append((i, text, -1, -1, -1, 'ERR'))
            continue
        _, ms, samples = resp.split('\t')
        pcm = read_wav(out)
        dur = len(pcm) / 24000
        v, rms = voiced(pcm)
        bad = dur > 20 or (dur > 0.3 and v < dur * 0.5) or dur < 0.3
        res.append((i, text, dur, v, rms, 'BAD' if bad else 'ok'))
        print(f'{name:10s} [{i}] {dur:6.2f}s voiced {v:6.2f}s rms {rms:.3f} {"BAD" if bad else "ok"}  {text}', flush=True)
    p.stdin.close()
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    lf.close()
    return res


if __name__ == '__main__':
    allres = {}
    for name, flags in CONFIGS:
        allres[name] = run(name, flags)
    json.dump(allres, open(os.path.join(OUT, 'result.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    bad = {k: sum(1 for r in v if r[5] == 'BAD') for k, v in allres.items()}
    print('\nBAD counts:', bad, flush=True)
