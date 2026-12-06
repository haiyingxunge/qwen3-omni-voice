"""omni_tts_omni.py —— OpenAI 兼容的 TTS 网关，后端是本机 Qwen3-Omni Talker。

默认放 8090（8080 留给 qwen-tts 常驻），接口与 qwen-tts 相同，前端 /tts/speech 一行都不用改：

    POST /v1/audio/speech  {model, input, voice, language, response_format}
        response_format = "pcm" → audio/pcm, s16le / 24000 Hz / 单声道
        response_format = "wav" → audio/wav
    GET  /v1/models         → 让 /tts/health 判定可用
    GET  /v1/audio/voices   → 三个音色

后端进程只起一次（llama-omni-tts.exe --server），常驻后单句 0.6~1.3 s。
"""
import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("OMNI_MODELS_DIR", os.path.join(os.path.dirname(HERE), "models"))

CFG = {
    "port": int(os.environ.get("OMNI_TTS_PORT", "8090")),
    "host": os.environ.get("OMNI_TTS_HOST", "0.0.0.0"),
    # 三个权重的默认位置：仓库根下的 models\，可以用环境变量改
    "exe": os.environ.get("OMNI_TALKER_EXE", "llama-omni-tts.exe"),
    "thinker": os.environ.get("OMNI_THINKER_GGUF", os.path.join(MODELS_DIR, "qwen3-omni-30b-instruct.gguf")),
    "talker": os.environ.get("OMNI_TALKER_GGUF", os.path.join(MODELS_DIR, "omni_talker_q8.gguf")),
    "mmproj": os.environ.get("OMNI_VOICE_GGUF", os.path.join(MODELS_DIR, "omni_voice_q8.gguf")),
    "speaker": os.environ.get("OMNI_SPEAKER", "chelsie"),
    "prompt": "Please read this aloud.",
    "max_frames": 600,
    "model_id": "qwen3-omni-tts",
    # 空闲多久把 talker 从显存里卸掉（秒；0 = 不卸）。按“最后一次活动”算，不是固定倒计时。
    "idle_sec": int(os.environ.get("OMNI_TTS_IDLE_SEC", "300")),
    # thinker（llama-server）换成别的模型时，立刻把 talker 卸掉
    "evict_on_switch": os.environ.get("OMNI_EVICT_ON_SWITCH", "1").lower() not in ("0", "off", "false", "no"),
    "thinker_url": os.environ.get("OMNI_THINKER_URL", "127.0.0.1:8093"),
    "thinker_model": os.environ.get("OMNI_THINKER_MODEL", "qwen3-omni-30b-instruct"),
}

VOICES = {"chelsie", "ethan", "aiden"}
VOICE_ALIAS = {"qingliang": "chelsie", "default": "chelsie"}

LOCK = threading.Lock()
PROC = None
PROC_LOCK = threading.Lock()


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Backend:
    """llama-omni-tts.exe --server 的一层壳：TSV 请求 / 一行响应。"""

    def __init__(self):
        self.p = None
        self.stderr_file = None
        self.last_activity = time.time()
        self.busy = 0

    # ---- 活动标记：空闲卸载按“最后一次活动”计时，不按进程启动时间
    def touch(self):
        self.last_activity = time.time()

    def alive(self):
        return bool(self.p and self.p.poll() is None)

    def is_busy(self):
        return self.busy > 0

    @contextmanager
    def session(self):
        """整轮对话期间占住后端：既重置空闲计时，也不让卸载线程插进来。"""
        self.busy += 1
        self.touch()
        try:
            yield
        finally:
            self.busy -= 1
            self.touch()

    def start(self):
        with PROC_LOCK:
            if self.p and self.p.poll() is None:
                return
            logdir = os.path.join(tempfile.gettempdir(), "omni-tts-omni")
            os.makedirs(logdir, exist_ok=True)
            self.stderr_file = open(os.path.join(logdir, "backend.log"), "ab", buffering=0)
            self.stderr_file.write(("\n=== start %s ===\n" % time.strftime("%F %T")).encode())
            cmd = [CFG["exe"], "--thinker", CFG["thinker"], "--talker", CFG["talker"],
                   "--mmproj", CFG["mmproj"], "--server", "--threads", "16", "--ngl", "99"]
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self.stderr_file,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log("后端进程已启动 pid=%d" % self.p.pid)

    def synth(self, text, voice, max_frames):
        """返回 (wav_bytes, ms)。串行调用。"""
        self.touch()
        voice = VOICE_ALIAS.get(voice, voice)
        if voice not in VOICES:
            voice = CFG["speaker"]
        if not text.strip():
            raise ValueError("input 为空")
        self.start()
        fd, out = tempfile.mkstemp(suffix=".wav", dir=os.path.join(tempfile.gettempdir(), "omni-tts-omni"))
        os.close(fd)
        line = "%s\t%d\t%s\t%s\n" % (voice, int(max_frames), out, text.replace("\t", " ").replace("\n", " "))
        t0 = time.time()
        with LOCK:
            try:
                self.p.stdin.write(line.encode("utf-8"))
                self.p.stdin.flush()
                resp = self.p.stdout.readline()
            except Exception:
                # 进程死了：重启一次再试
                try:
                    self.p.kill()
                except Exception:
                    pass
                self.p = None
                self.start()
                self.p.stdin.write(line.encode("utf-8"))
                self.p.stdin.flush()
                resp = self.p.stdout.readline()
        ms = int((time.time() - t0) * 1000)
        msg = resp.decode("utf-8", "replace").strip()
        try:
            if not msg.startswith("OK"):
                raise RuntimeError("后端: " + msg[:200] or "无响应")
            wav = open(out, "rb").read()
        finally:
            try:
                os.remove(out)
            except OSError:
                pass
        if len(wav) < 100:
            raise RuntimeError("后端输出为空")
        self.touch()
        return wav, ms

    def stop(self, why=""):
        with PROC_LOCK:
            p = self.p
            self.p = None
            if p and p.poll() is None:
                try:
                    p.stdin.close()
                except Exception:
                    pass
                try:
                    p.wait(timeout=5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            if self.stderr_file:
                try:
                    self.stderr_file.close()
                except Exception:
                    pass
                self.stderr_file = None
            log("后端进程已卸载%s" % ("（%s）" % why if why else ""))


BACKEND = Backend()

# ---------------------------------------------------------------- 空闲 / 换模型 卸载
WATCH_INTERVAL = 2.0                 # 探测间隔（秒）：换模型要"立马"，所以勤一点
MISSING_TICKS = 300                  # 连续 ~10 分钟看不到 thinker 模型才卸（router 自己也会卸载，别跟它抢）


def _arg(args, key):
    for i, a in enumerate(args[:-1]):
        if a == key:
            return args[i + 1]
    return ""


def thinker_loaded(timeout=3.0):
    """8093 上当前真正加载的模型：[(id, model_path), ...]；连不上返回 None。

    8093 是 router（--models-dir）时，每个 preset 带 status.value，只有 "loaded" 的算数；
    普通 llama-server 没有 status 字段，整条就当已加载。
    """
    host, _, port = CFG["thinker_url"].partition(":")
    try:
        c = http.client.HTTPConnection(host or "127.0.0.1", int(port or 8093), timeout=timeout)
        c.request("GET", "/v1/models")
        r = c.getresponse()
        body = r.read()
        c.close()
        if r.status != 200:
            return None
        data = json.loads(body or b"{}")
    except Exception:
        return None
    out = []
    for m in data.get("data") or []:
        st = m.get("status")
        if isinstance(st, dict):
            if (st.get("value") or "") != "loaded":
                continue
            out.append((m.get("id") or "", _arg(st.get("args") or [], "--model")))
        else:
            out.append((m.get("id") or "", ""))
    return out


def _same_model(path):
    if not path:
        return True          # 拿不到路径就不当作切换
    want = os.path.normcase(os.path.abspath(CFG["thinker"]))
    got = os.path.normcase(os.path.abspath(path))
    return got == want


def _is_ours(mid, path):
    if path and _same_model(path):
        return True
    name = (mid or "").split(":")[0]
    return bool(CFG["thinker_model"]) and name == CFG["thinker_model"]


def watch_tick(state):
    """探测一次。返回动作名（keep / busy / unloaded / unload），方便单独测。"""
    if not BACKEND.alive():
        state.clear()
        return "unloaded"
    if BACKEND.is_busy():
        return "busy"
    # 8090 的纯 TTS 没有 session()，用 LOCK 探一下有没有人在合成
    if not LOCK.acquire(timeout=0.2):
        return "busy"
    LOCK.release()

    reason = None
    if CFG["evict_on_switch"]:
        loaded = thinker_loaded()
        if not loaded:
            # 没有模型 / 连不上：等一会儿再卸，别在 router 换模型的空档里乱动
            state["missing"] = state.get("missing", 0) + 1
            if state["missing"] >= MISSING_TICKS:
                reason = "thinker 侧已 10 分钟没有模型"
        else:
            state["missing"] = 0
            if any(_is_ours(mid, path) for mid, path in loaded):
                state["mismatch"] = 0
            else:
                state["mismatch"] = state.get("mismatch", 0) + 1
                if state["mismatch"] >= 2:      # 连续两次，躲开切换瞬间
                    reason = "thinker 已换成 %s" % loaded[0][0]

    if reason is None and CFG["idle_sec"] > 0:
        idle = time.time() - BACKEND.last_activity
        if idle >= CFG["idle_sec"]:
            reason = "空闲 %d 秒" % int(idle)

    if reason is None:
        return "keep"
    state.clear()
    BACKEND.stop(why=reason)
    return "unload"


def start_watchdog():
    if CFG["idle_sec"] <= 0 and not CFG["evict_on_switch"]:
        log("卸载线程：空闲与换模型卸载都关着，不起")
        return
    state = {}

    def loop():
        while True:
            time.sleep(WATCH_INTERVAL)
            try:
                watch_tick(state)
            except Exception as e:
                log("卸载线程异常:", e)

    threading.Thread(target=loop, daemon=True, name="omni-unload").start()
    log("卸载策略：空闲 %s；换模型 %s（thinker=%s）" % (
        ("%d 秒" % CFG["idle_sec"]) if CFG["idle_sec"] > 0 else "关",
        "立刻卸" if CFG["evict_on_switch"] else "关", CFG["thinker_url"]))


def wav_to_pcm(wav):
    """去掉 RIFF 头，返回 s16le 数据（服务端固定 24k 单声道 16bit）。"""
    if len(wav) < 44 or wav[:4] != b"RIFF":
        return wav
    # 找 data chunk，别硬编码 44
    i = 12
    while i + 8 <= len(wav):
        cid = wav[i:i + 4]
        sz = int.from_bytes(wav[i + 4:i + 8], "little")
        if cid == b"data":
            return wav[i + 8:i + 8 + sz]
        i += 8 + sz + (sz & 1)
    return wav[44:]


def est_frames(text, cap):
    n = len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z]+|\d+", text))
    # 实测约 2.3 帧/汉字；给 2 倍余量，防失控
    return max(24, min(cap, int(n * 5) + 40))


# ---------------------------------------------------------------- HTTP
import http.server


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "omni-tts-omni/1.0"

    def log_message(self, fmt, *args):
        log("%s %s" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, code, body, ctype):
        self.send_response_only(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self.send_response_only(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/models":
            return self._json(200, {"object": "list", "data": [
                {"id": CFG["model_id"], "object": "model", "owned_by": "local",
                 "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]}}]})
        if path == "/v1/audio/voices":
            return self._json(200, {"voices": [{"name": v} for v in ("chelsie", "ethan", "aiden")]})
        if path in ("/", "/health"):
            return self._send(200, (b"omni-tts-omni: POST /v1/audio/speech {input, voice, response_format}"),
                              "text/plain; charset=utf-8")
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/v1/audio/speech":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            j = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as e:
            return self._json(400, {"error": "bad json: %s" % e})
        text = (j.get("input") or "").strip()
        if not text:
            return self._json(400, {"error": "input 为空"})
        voice = j.get("voice") or CFG["speaker"]
        fmt = (j.get("response_format") or "pcm").lower()
        mf = est_frames(text, CFG["max_frames"])
        try:
            wav, ms = BACKEND.synth(text, voice, mf)
        except Exception as e:
            log("合成失败:", e)
            return self._json(500, {"error": str(e)})
        pcm = wav_to_pcm(wav)
        log("speech %d 字 → %.2fs, %d ms (voice=%s, fmt=%s)", len(text), len(pcm) / 48000.0, ms, voice, fmt)
        if fmt == "wav":
            return self._send(200, wav, "audio/wav")
        return self._send(200, pcm, "audio/pcm")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=CFG["port"])
    ap.add_argument("--host", default=CFG["host"])
    ap.add_argument("--voice", default=CFG["speaker"])
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    CFG["port"], CFG["host"], CFG["speaker"] = a.port, a.host, a.voice

    log("omni-tts-omni 启动 http://%s:%d  后端=%s" % (a.host, a.port, CFG["exe"]))
    BACKEND.start()
    start_watchdog()
    if not a.no_warmup:
        try:
            t0 = time.time()
            BACKEND.synth("嗯，语音就绪。", CFG["speaker"], 80)
            log("预热完成 %.1fs" % (time.time() - t0))
        except Exception as e:
            log("预热失败（不影响启动）:", e)
    try:
        Server((a.host, a.port), Handler).serve_forever()
    finally:
        BACKEND.stop()


if __name__ == "__main__":
    main()
