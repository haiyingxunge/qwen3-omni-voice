"""对照实验：--top-k（MTP 采样 vs 贪心）与 --embd-quant（词嵌入精度）。"""
import os, sys, json, subprocess, hashlib, struct, threading, queue, time
import numpy as np

EXE = os.environ.get('OMNI_TALKER_EXE', 'llama-omni-tts')
THINKER = os.environ['OMNI_THINKER_GGUF']
TALKER = os.environ['OMNI_TALKER_GGUF']
VOICE = os.environ['OMNI_VOICE_GGUF']
OUT = os.environ.get('OMNI_BENCH_OUT') or os.path.join(os.environ.get('TEMP', '/tmp'), 'omni_ab')
os.makedirs(OUT, exist_ok=True)

TEXTS = {
    'zh_long': '你好，我是运行在本地电脑上的千问三全能模型，今天我们来试试声音和文字的同步效果。',
    'zh_short': '今天天气不错。',
    'en': 'Hello world. This is Qwen three Omni speaking on my own computer.',
}
CONFIGS = [
    ('greedy_native', ['--top-k', '1']),
    ('sample_native', ['--top-k', '0']),
    ('greedy_q8embd', ['--top-k', '1', '--embd-quant', 'Q8_0']),
    ('greedy_q4embd', ['--top-k', '1', '--embd-quant', 'Q4_K']),
    ('greedy_q2embd', ['--top-k', '1', '--embd-quant', 'Q2_K']),
]
N = 5
SPEAKER = 'chelsie'


def read_wav(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'RIFF'
    i = 12
    while i < len(data):
        cid = data[i:i + 4]
        size = struct.unpack('<I', data[i + 4:i + 8])[0]
        if cid == b'data':
            return np.frombuffer(data[i + 8:i + 8 + size], dtype='<i2').astype(np.float64) / 32768.0
        i += 8 + size + (size & 1)
    raise ValueError('no data')


def run_config(name, flags):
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
    else:
        raise RuntimeError('no ready: ' + open(log, 'rb').read()[-400:].decode('utf-8', 'replace'))

    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout], daemon=True).start()

    rec = {}
    for key, text in TEXTS.items():
        takes = []
        for k in range(N):
            out = os.path.join(OUT, f'{name}_{key}_{k}.wav')
            p.stdin.write(f'{SPEAKER}\t900\t{out}\t{text}\n'.encode('utf-8'))
            p.stdin.flush()
            resp = q.get(timeout=300).decode('utf-8', 'replace').strip()
            if not resp.startswith('OK'):
                print('FAIL', name, key, k, resp, flush=True)
                continue
            _, ms, samples = resp.split('\t')
            pcm = read_wav(out)
            takes.append({'ms': int(ms), 'samples': int(samples), 'pcm': pcm,
                          'sha': hashlib.sha256(pcm.tobytes()).hexdigest()[:16],
                          'rms': float(np.sqrt(np.mean(pcm ** 2)))})
        rec[key] = takes
        d = [t['samples'] / 24000 for t in takes] or [0]
        print(f'{name:14s} {key:9s} dur {min(d):.2f}-{max(d):.2f}s '
              f'({np.mean(d):.2f}±{np.std(d):.2f}) uniq {len(set(t["sha"] for t in takes))}/{len(takes)} '
              f'rms {np.mean([t["rms"] for t in takes]):.3f} ms {np.mean([t["ms"] for t in takes]):.0f}', flush=True)
    p.stdin.close()
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    lf.close()
    return rec


if __name__ == '__main__':
    all_rec = {}
    for name, flags in CONFIGS:
        all_rec[name] = run_config(name, flags)
    json.dump({c: {t: [{k: v for k, v in take.items() if k != 'pcm'} for take in takes]
                   for t, takes in rec.items()} for c, rec in all_rec.items()},
              open(os.path.join(OUT, 'result.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('done', flush=True)
