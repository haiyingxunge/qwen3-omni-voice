/* voice-chat.js —— 语音对话：点一下开始录音、再点一下结束（可顺带输入框里的文字），一次 POST /voice-chat。
   后端 thinker 先吐文本、talker 逐句出声；这里把文本增量画进气泡、音频块接龙播放。
   播放复用 tts.js 的 ttsCtxGet / ttsPcmBuffer / ttsSchedule（同样 24 kHz s16le 单声道）。
   用点击而不是长按：长按在手机上会弹系统菜单（复制/翻译），把录音打断。 */
"use strict";
(function(){
  const btn = document.getElementById('btnTalk');
  window.__vcReady = !!btn;          // 页面自检用：脚本跑到了、按钮找得到
  if (!btn) return;
  // 别让长按/双击在这颗按钮上触发选择、放大镜、系统菜单
  btn.style.touchAction = 'manipulation';
  btn.style.userSelect = 'none';
  btn.style.webkitUserSelect = 'none';
  btn.style.webkitTouchCallout = 'none';
  btn.addEventListener('contextmenu', e => e.preventDefault());

  let stream = null, rec = null, chunks = [], t0 = 0, tick = 0, pill = null;
  let canceled = false, busy = false, recording = false;

  /* ---------- 播放 + 朗读跟随 ---------- */
  let sents = [];            // 后端切好的整句（按句号递增），文本按句渲染成 span
  let pending = '';          // 还没成句的尾巴（thinker 的增量），照常实时显示
  let playingIdx = -1;       // 当前念到第几句
  let contentEl = null;
  let hlTimers = [];

  function applyPlaying(){
    if (!contentEl) return;
    const old = contentEl.querySelector('.vc-s.playing');
    if (old) old.classList.remove('playing');
    if (playingIdx < 0) return;
    const cur = contentEl.querySelector('.vc-s[data-i="' + playingIdx + '"]');
    if (cur) cur.classList.add('playing');
  }

  function inlineMd(t){
    // md() 会把内容包成 <p>，塞进 <span> 里浏览器会把 span 拆掉、高亮就丢了
    return md(t).replace(/<p>/g, '<span class="vc-p">').replace(/<\/p>/g, '</span>');
  }

  function paintStream(){
    if (!contentEl) return;
    let html = '';
    for (let k = 0; k < sents.length; k++){
      html += '<span class="vc-s" data-i="' + k + '">' + inlineMd(sents[k]) + '</span>';
    }
    if (pending) html += '<span class="vc-tail">' + inlineMd(pending) + '</span>';
    contentEl.innerHTML = html + '<span class="caret"></span>';
    applyPlaying();
  }

  function resetStreamState(){
    hlTimers.forEach(clearTimeout); hlTimers = [];
    sents = []; pending = ''; playingIdx = -1;
  }

  function vcPlay(b64, idx){
    const bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const ctx = ttsCtxGet();
    // 这一块会在什么时候开始放：和 ttsSchedule 内部同一套算法（至少晚 0.08 s，或接在队尾）
    const startAt = Math.max(ctx.currentTime + 0.08, (typeof ttsPlayAt === 'number' ? ttsPlayAt : 0));
    ttsSchedule(ttsPcmBuffer(u8));
    ttsPlayAt += 0.22;          // 后端每句单独合成，这里补一点句间空隙
    if (idx != null && idx >= 0){
      const delay = Math.max(0, (startAt - ctx.currentTime) * 1000);
      hlTimers.push(setTimeout(() => { playingIdx = idx; applyPlaying(); }, delay));
    }
  }

  /* ---------- 请求 ---------- */
  async function vcPost(b64, text, onText, onSent, onAudio, signal){
    const r = await fetch('/voice-chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, audio_b64: b64, voice: 'chelsie' }),
      signal
    });
    if (!r.ok){
      const t = await r.text().catch(() => '');
      throw new Error('HTTP ' + r.status + ' ' + t.slice(0, 160));
    }
    const reader = r.body.getReader(), dec = new TextDecoder('utf-8');
    let buf = '';
    for (;;){
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0){
        const blk = buf.slice(0, i); buf = buf.slice(i + 2);
        for (const line of blk.split('\n')){
          const s = line.startsWith('data:') ? line.slice(5).trim() : '';
          if (!s || s === '[DONE]') continue;
          let j; try { j = JSON.parse(s); } catch (e) { continue; }
          if (j.e) throw new Error(j.e);
          if (j.s) onSent(j.s);
          if (j.t) onText(j.t);
          if (j.a) onAudio(j.a, j.i);
        }
      }
    }
  }

  /* ---------- 一轮对话 ---------- */
  let curCtrl = null;                 // 这一轮的 AbortController：再点一下按钮就掐掉

  async function vcRun(file){
    if (busy) return;
    busy = true;
    curCtrl = new AbortController();
    resetStreamState();
    let out = '', content = null, am = null;
    try {
      const ta = $('#ta');
      const text = (ta && ta.value || '').trim();
      const att = await fileToAttachment(file);
      if (!cur()) newChat();
      const c = cur();
      c.msgs.push({ role: 'user', text, atts: [att] });
      if (c.title === '新对话') c.title = (text || '语音对话').slice(0, 24);
      am = { role: 'assistant', text: '', meta: { vc: 1 } };
      c.msgs.push(am);
      renderChats(); renderMsgs();
      if (ta){ ta.value = ''; if (typeof resetComposerSize === 'function') resetComposerSize(); }

      ttsStop();                                  // 掐掉上一轮的朗读/合成
      ttsCtxGet();                                // 在用户手势里解锁播放
      btn.classList.add('busy');                  // 按钮变成"可停止"
      const nodes = document.querySelectorAll('#stream .msg.assist');
      const node = nodes[nodes.length - 1];
      content = node && node.querySelector('.content');
      contentEl = content;
      // 等 thinker 出第一个字可能要好几秒（模型有可能刚被 idle 卸载），先给个明确的状态
      if (content) content.innerHTML = '<span class="vc-hint">正在听 / 正在理解…</span><span class="caret"></span>';
      scrollBottom(true);

      let lastPaint = 0, got = false;
      await vcPost(att.b64, text,
        d => {
          got = true;
          out += d;
          pending += d;
          const now = performance.now();
          if (now - lastPaint > 80){
            lastPaint = now;
            paintStream();
            scrollBottom();
          }
        },
        s => {
          // 一句话定稿：从尾巴里摘出来，变成可高亮的 span
          sents.push(s.t);
          const p = pending.indexOf(s.t);
          pending = p >= 0 ? pending.slice(p + s.t.length) : '';
          paintStream();
          scrollBottom();
        },
        (a, i) => vcPlay(a, i), curCtrl.signal);

      am.text = out;
      paintStream();               // 保留句子结构，最后一句的高亮能留到音频播完
      scrollBottom();
      save();
      if (!got) toast('模型没吐字（可能还在加载），换个问法或稍等再试');
    } catch (e) {
      if (e && e.name === 'AbortError'){
        hlTimers.forEach(clearTimeout); hlTimers = [];
        playingIdx = -1;
        const tail = '_（已停止）_';
        if (am){
          am.text = out ? out + '\n\n' + tail : tail;
          if (content) content.innerHTML = md(am.text);
          scrollBottom(); save();
        }
        return;
      }
      toast('语音对话失败：' + String(e && e.message || e).slice(0, 120));
    } finally {
      busy = false;
      curCtrl = null;
      contentEl = content;
      btn.classList.remove('busy');
    }
  }

  /* ---------- 录音（点一下开始、再点一下结束） ---------- */
  function showPill(){
    if (pill) return;
    pill = document.createElement('div');
    pill.className = 'recpill';
    pill.innerHTML = '<i></i><b>再点一下 结束</b><em>0.0s</em>';
    document.body.appendChild(pill);
    const c = document.querySelector('.composer');
    if (c) pill.style.bottom = Math.round(innerHeight - c.getBoundingClientRect().top + 12) + 'px';
  }
  const setPill = s => { if (pill) pill.querySelector('em').textContent = s.toFixed(1) + 's'; };
  const hidePill = () => { if (pill){ pill.remove(); pill = null; } };

  async function start(){
    if (recording) return;
    if (busy){ toast('上一轮还在回答（再点一下按钮可停止）'); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
      const h = location.hostname;
      if (location.protocol === 'http:' && h !== 'localhost' && h !== '127.0.0.1' && h !== '::1'){
        toast('麦克风要 HTTPS，正在切到 8443 …');
        setTimeout(() => { location.href = 'https://' + h + ':8443' + (location.pathname || '/'); }, 900);
        return;
      }
      toast('这个地址拿不到麦克风：要用 localhost 或 https 打开'); return;
    }
    canceled = false; recording = true;
    // 先给反馈再要麦克风：授权弹窗/权限被拒时，点下去立刻能看到计时条
    btn.classList.add('rec');
    showPill(); setPill(0);
    t0 = Date.now();
    tick = setInterval(() => setPill((Date.now() - t0) / 1000), 100);
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      stopRec(true);
      toast('麦克风被拒了：' + (e.name || '未知原因')); return;
    }
    if (!recording){                       // 等授权期间用户又点了一次
      if (stream){ stream.getTracks().forEach(t => t.stop()); stream = null; }
      return;
    }
    const mime = window.MediaRecorder && MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : '';
    rec = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
    chunks = [];
    rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.onstop = async () => {
      const secs = (Date.now() - t0) / 1000;
      if (stream){ stream.getTracks().forEach(t => t.stop()); stream = null; }
      if (canceled) return;
      if (secs < 0.6){ toast('说太短了，点一下开始、说完再点一下结束'); return; }
      try {
        const wav = await toWavFile(new Blob(chunks, { type: 'audio/webm' }));
        await vcRun(wav);
      } catch (err) {
        toast('这段音频处理失败：' + ((err && err.message) || err));
      }
    };
    rec.start(200);
  }

  function stopRec(cancel){
    if (cancel) canceled = true;
    recording = false;
    clearInterval(tick);
    hidePill();
    btn.classList.remove('rec');
    const r = rec; rec = null;
    if (r && r.state !== 'inactive') r.stop();
  }

  btn.addEventListener('click', e => {
    e.preventDefault();
    if (recording) stopRec(false);
    else if (busy){                       // 正在等回答/出声：这一下就是「停止」
      if (curCtrl) { try { curCtrl.abort(); } catch (_) {} }
      ttsStop();
      toast('已停止');
    } else start();
  });
  // 触屏上 pointercancel（来电话、切后台）就当放弃这段，不要发出去
  btn.addEventListener('pointercancel', () => { if (recording) stopRec(true); });
})();
