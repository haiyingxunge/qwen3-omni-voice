# web/voice-chat.js

这是宿主页面里 `js/voice-chat.js` 的原文，**不能单独跑**：它按顺序依赖宿主页面的其它模块

- `tts.js`：`ttsPcmBuffer()` / `ttsSchedule()` —— 把 PCM 块排进同一个 AudioContext 队列；
- `voice.js`：`toWavFile()` —— 录音的 PCM 转 16 kHz WAV；
- `md.js` / `stream.js`：把文本渲染成气泡（`inlineMd()` 用的是宿主的 markdown 渲染器）。

拿它当参考时，重点看三处：

1. **点按切换**：`click` 里 `recording ? stop() : start()`，没有 `pointerdown/up`，
   按钮上配了 `touch-action: manipulation` + `user-select: none` + `contextmenu` 拦截，
   不然手机长按会弹系统菜单，把录音 `pointercancel` 掉。
2. **句号对齐**：服务端 `{"s":{"i","t"}}` 把整句定稿，前端用 `span.vc-s` 替换掉正在流式追加的那一段，
   这样后面才能按 `i` 精确高亮。
3. **朗读跟随**：`{"a":b64,"i"}` 到达时先算好起播时刻
   （`Math.max(ctx.currentTime + 0.08, ttsPlayAt)`），再用 `setTimeout` 到点切 `.playing`；
   音频比文本晚到，高亮永远跟着声音走，而不是跟着最后一个字走。

真正的播放调度、队列清空、停止逻辑都在宿主的 `tts.js` 里，这里只负责"哪一句正在响"。
