"""omni_chat_omni.py —— 语音对话后端（一次 POST：音频 + 文本 → 文本 + 音频）。

    POST /voice-chat   {text, audio_b64, voice, max_frames}
        SSE：data: {"t":"…"}      文本增量（thinker 边想边吐）
             data: {"a":"<b64>"}  24 kHz s16le 单声道 PCM 块（talker 合成，与文本对齐）
             data: {"m":{...}}    收尾统计
             data: [DONE]
    GET  /health       → {"ok":true,"talker":true|false}

内部两段：
  1) thinker：127.0.0.1:8093 的 qwen3-omni-30b-instruct，吃 input_audio + text，流式出文本
  2) talker ：本机 llama-omni-tts.exe --server（stdin TSV），把 thinker 吐的同一段文本逐句出声

两个线程 + 一个输出队列，保证文本先到先发、音频按句跟上，不用等整段生成完。
端口默认 8085，不占 8080（8080 留给原来的 qwen-tts）。
"""
import argparse
import base64
import codecs
import json
import os
import queue
import re
import sys
import threading
import time

import http.server

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omni_tts_omni as T          # 复用 Talker 常驻进程 / wav→pcm / 帧数估计

CFG = {
    "host": "127.0.0.1",
    "port": 8085,
    "thinker": os.environ.get("OMNI_THINKER", "127.0.0.1:8093"),
    "model": os.environ.get("OMNI_THINKER_MODEL", "qwen3-omni-30b-instruct"),
    "voice": "chelsie",
    "max_frames": 900,
}

SENT_END = '。！？；!?;…\n'


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- 切句
def split_sentences(buf, final=False, first=False):
    """把累积文本切成「可以读的整句」，返回 (句子列表, 剩余)。
    没有标点就攒到 90 字再说；first=True（还没出过声）时门槛降到 14 字，
    第一句早点给出去，页面才不会干等太久。"""
    out, start, i, n = [], 0, 0, len(buf)
    while i < n:
        ch = buf[i]
        if ch in SENT_END:
            # 连续的标点（？！、……）一起收尾
            j = i + 1
            while j < n and buf[j] in SENT_END:
                j += 1
            seg = buf[start:j].strip()
            if seg:
                out.append(seg)
            start = i = j
            continue
        if ch in '，,、' and (i - start >= 90 or (first and i - start >= 14)):
            seg = buf[start:i + 1].strip()
            if seg:
                out.append(seg)
            start = i + 1
        i += 1
    rest = buf[start:]
    if final and rest.strip():
        out.append(rest.strip())
        rest = ""
    return out, rest


# 送进 talker 之前要剥掉不该念的东西：模型爱写 *轻咳两声*、（轻声）这类舞台说明，
# 原样合成就是"屏幕上写的和耳朵听到的不是一回事"。文本照常显示，只是不念。
RE_STAR = re.compile(r"\*[^*\n]{0,60}\*")
RE_PAREN = re.compile(r"[（(][^）)\n]{0,40}[）)]")
RE_MD = re.compile(r"[`#>~|]+|(\*\*|__)")


def speak_text(s):
    t = RE_STAR.sub("", s)
    t = RE_PAREN.sub("", t)
    t = RE_MD.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" 　…,，、。")
    return t


# ---------------------------------------------------------------- thinker
def thinker_stream(text, audio_b64, fmt="wav", cancel=None):
    """向 8093 发一次流式请求，逐块 yield 文本增量。cancel 置位就立刻收手。"""
    import http.client
    host, _, port = CFG["thinker"].partition(":")
    parts = []
    if audio_b64:
        parts.append({"type": "input_audio", "input_audio": {"data": audio_b64, "format": fmt}})
    if text:
        parts.append({"type": "text", "text": text})
    if not parts:
        raise ValueError("音频和文本至少给一个")
    body = json.dumps({
        "model": CFG["model"], "stream": True, "temperature": 0.7, "top_p": 0.8,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": parts}],
    }, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, int(port), timeout=600)
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                          "Accept-Encoding": "identity", "Connection": "close"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError("thinker %s: %s" % (resp.status, resp.read()[:300]))
    try:
        carry = ""
        dec = codecs.getincrementaldecoder("utf-8")("replace")   # 多字节字符可能被切在两块之间
        while True:
            if cancel is not None and cancel.is_set():
                break
            chunk = resp.read1(8192)   # read(n) 会等满 n 字节，read1 才是"有多少给多少"
            if not chunk:
                break
            carry += dec.decode(chunk)
            lines = carry.split("\n")
            carry = lines.pop() if lines else ""
            for ln in lines:
                s = ln.strip()
                if not s.startswith("data:"):
                    continue
                s = s[5:].strip()
                if not s or s == "[DONE]":
                    continue
                try:
                    j = json.loads(s)
                except Exception:
                    continue
                d = (j.get("choices") or [{}])[0].get("delta") or {}
                piece = d.get("content") or ""
                if piece:
                    yield piece
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------- 一条对话
def run_chat(text, audio_b64, voice, max_frames, cancel=None):
    """返回事件迭代器：("t", str) / ("a", pcm_bytes) / ("m", dict)
    cancel（threading.Event）置位后两个线程都尽快收手：页面断开就别再白算几十秒音频。"""
    out_q = queue.Queue()
    tts_in = queue.Queue()
    if cancel is None:
        cancel = threading.Event()
    stats = {"chars": 0, "chunks": 0, "ms_tts": 0, "t0": time.time(), "err": None, "canceled": False}

    def tts_worker():
        while True:
            try:
                item = tts_in.get(timeout=0.5)
            except queue.Empty:
                if cancel.is_set():
                    break
                continue
            if item is None:
                break
            if cancel.is_set():
                break
            idx, seg = item
            try:
                say = speak_text(seg)
                if not say:          # 整句都是 *动作* / （音效），没东西可念
                    stats["skipped"] = stats.get("skipped", 0) + 1
                    continue
                wav, ms = T.BACKEND.synth(say, voice, T.est_frames(say, max_frames))
                pcm = T.wav_to_pcm(wav)
                stats["chunks"] += 1
                stats["ms_tts"] += ms
                out_q.put(("a", {"i": idx, "pcm": pcm}))
            except Exception as e:
                stats["err"] = "tts: %s" % e
                log("合成失败:", e)
        out_q.put(("a_done", None))

    def think_worker():
        buf = ""
        emitted = False
        idx = 0
        try:
            for piece in thinker_stream(text, audio_b64, cancel=cancel):
                if cancel.is_set():
                    break
                stats["chars"] += len(piece)
                buf += piece
                segs, buf = split_sentences(buf, first=not emitted)
                # 文本增量先发（页面立刻看到），再发"第几句定稿了"，前端从尾巴里摘出来做成可高亮的 span
                out_q.put(("t", piece))
                for s in segs:
                    out_q.put(("s", {"i": idx, "t": s}))
                    tts_in.put((idx, s))
                    idx += 1
                    emitted = True
        except Exception as e:
            stats["err"] = "thinker: %s" % e
            log("thinker 失败:", e)
        finally:
            segs, buf = split_sentences(buf, final=True)
            if not cancel.is_set():
                for s in segs:
                    out_q.put(("s", {"i": idx, "t": s}))
                    tts_in.put((idx, s))
                    idx += 1
            tts_in.put(None)

    th1 = threading.Thread(target=think_worker, daemon=True)
    th2 = threading.Thread(target=tts_worker, daemon=True)
    th1.start(); th2.start()

    while True:
        if cancel.is_set():
            stats["canceled"] = True
            log("本轮被取消（已生成 %d 字 / %d 段音频）", stats["chars"], stats["chunks"])
            return
        try:
            ev, data = out_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if ev == "a_done":
            break
        if ev == "t" and not data:
            continue
        yield ev, data
    stats["ms"] = int((time.time() - stats["t0"]) * 1000)
    stats.pop("t0", None)
    yield "m", stats


# ---------------------------------------------------------------- HTTP
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "omni-chat-omni/1.0"

    def log_message(self, fmt, *args):
        log("%s %s" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response_only(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response_only(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/health", "/voice-chat/health"):
            alive = bool(T.BACKEND.p and T.BACKEND.p.poll() is None)
            return self._json(200, {"ok": True, "talker": alive, "model": CFG["model"]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        p = self.path.split("?")[0]
        if p not in ("/voice-chat", "/v1/voice-chat"):
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            j = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as e:
            return self._json(400, {"error": "bad json: %s" % e})
        text = (j.get("text") or "").strip()
        audio = j.get("audio_b64") or ""
        if not text and not audio:
            return self._json(400, {"error": "text 和 audio_b64 至少要有一个"})
        voice = j.get("voice") or CFG["voice"]
        mf = int(j.get("max_frames") or CFG["max_frames"])

        self.send_response_only(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.flush()
        except Exception:
            pass

        t0 = time.time()
        sent_audio = 0
        cancel = threading.Event()
        T.BACKEND.touch()          # 这一轮算"有活动"，空闲计时从头算
        T.BACKEND.busy += 1        # 整轮期间不允许空闲/换模型把 talker 卸掉
        try:
            for ev, data in run_chat(text, audio, voice, mf, cancel=cancel):
                if ev == "t":
                    payload = {"t": data}
                elif ev == "s":
                    payload = {"s": data}                # {"i":句号,"t":整句文本}，页面按句排版
                elif ev == "a":
                    sent_audio += len(data["pcm"])
                    payload = {"a": base64.b64encode(data["pcm"]).decode("ascii"), "i": data["i"]}
                else:
                    payload = {"m": data}
                self.wfile.write(("data: %s\n\n" % json.dumps(payload, ensure_ascii=False)).encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            log("voice-chat 输入 %d 字, 音频 %.2fs, %.2fs 总耗时" % (
                len(text), sent_audio / 48000.0, time.time() - t0))
        except ConnectionError:      # BrokenPipe / Reset / Abort(10053) 都算页面那头走了
            cancel.set()          # 页面关了/点了停止：让 thinker 和 talker 立刻收手
            log("客户端断开，已发音频 %.2fs" % (sent_audio / 48000.0))
        except Exception as e:
            cancel.set()
            log("会话出错:", e)
            try:
                self.wfile.write(("data: %s\n\n" % json.dumps({"e": str(e)})).encode())
                self.wfile.flush()
            except Exception:
                pass
        finally:
            T.BACKEND.busy -= 1
            T.BACKEND.touch()      # 收尾也算活动，避免刚说完就计时到期


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=CFG["port"])
    ap.add_argument("--host", default=CFG["host"])
    ap.add_argument("--voice", default=CFG["voice"])
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    CFG["port"], CFG["host"], CFG["voice"] = a.port, a.host, a.voice

    log("omni-chat-omni 启动 http://%s:%d  thinker=%s(%s)" % (
        a.host, a.port, CFG["thinker"], CFG["model"]))
    T.BACKEND.start()
    T.start_watchdog()
    if not a.no_warmup:
        try:
            t0 = time.time()
            T.BACKEND.synth("嗯，语音通道就绪。", a.voice, 90)
            log("Talker 预热完成 %.1fs" % (time.time() - t0))
        except Exception as e:
            log("预热失败（不影响启动）:", e)
    try:
        Server((a.host, a.port), Handler).serve_forever()
    finally:
        T.BACKEND.stop()


if __name__ == "__main__":
    main()
