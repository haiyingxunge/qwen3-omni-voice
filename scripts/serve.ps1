# serve.ps1 —— 起/停/查 语音对话（8085）与独立 TTS 网关（8090）
#
#   pwsh scripts\serve.ps1 start            # 两个都起
#   pwsh scripts\serve.ps1 start -NoTts     # 只起 8085
#   pwsh scripts\serve.ps1 status
#   pwsh scripts\serve.ps1 stop
#
# 前提：thinker 已经在跑（默认 127.0.0.1:8093，模型名 qwen3-omni-30b-instruct），
#       OMNI_TALKER_EXE / OMNI_THINKER_GGUF / OMNI_TALKER_GGUF / OMNI_VOICE_GGUF 已设置。
# 用 WMI 起进程 + ShowWindow=0：桌面上不会多出 cmd 黑框，调用方也不会被管道句柄挂住。

param(
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action = 'start',
    [string]$Python = 'python',
    [int]$VoiceChatPort = 8085,
    [int]$TtsPort = 8090,
    [string]$ListenHost = '127.0.0.1',
    [string]$Voice = 'chelsie',
    [switch]$NoTts,
    [switch]$NoWarmup
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$root   = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root 'server'
$logDir = Join-Path $env:TEMP 'qwen3-omni-voice'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

function Get-Owner([int]$p) {
    Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty OwningProcess
}

function Test-Up([int]$p, [string]$path) {
    try {
        $r = Invoke-WebRequest "http://127.0.0.1:$p$path" -UseBasicParsing -TimeoutSec 3
        return $r.StatusCode -eq 200
    } catch { return $false }
}

function Get-HealthPath([string]$name) {
    if ($name -eq 'voice-chat') { return '/health' } else { return '/v1/models' }
}

function Show-State([string]$name, [int]$port) {
    $own = Get-Owner $port
    $up  = if ($own) { Test-Up $port (Get-HealthPath $name) } else { $false }
    $txt = if (-not $own) { '未监听' } elseif ($up) { "pid $own / 可用" } else { "pid $own / 不健康" }
    Write-Host ("{0,-11} :{1}  {2}" -f $name, $port, $txt)
}

function Stop-Svc([string]$name, [int]$port) {
    $own = Get-Owner $port
    if (-not $own) { Write-Host "$name :$port 没有监听" -ForegroundColor DarkGray; return }
    $p = Get-Process -Id $own -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -notin @('python', 'python3')) {
        throw "端口 $port 被 $($p.ProcessName) (pid $own) 占着，不是本服务的进程，不杀"
    }
    Stop-Process -Id $own -Force
    Write-Host "$name 已停止 (pid $own)" -ForegroundColor Yellow
}

function Start-Svc([string]$name, [string]$entry, [string[]]$svcArgs, [int]$port) {
    $script = Join-Path $server $entry
    if (-not (Test-Path $script)) { throw "找不到 $script" }

    $own = Get-Owner $port
    if ($own) {
        if (Test-Up $port (Get-HealthPath $name)) {
            Write-Host "$name 已在跑 (pid $own)，复用；要重启先 stop" -ForegroundColor DarkGray
            return
        }
        $p = Get-Process -Id $own -ErrorAction SilentlyContinue
        if ($p -and $p.ProcessName -notin @('python', 'python3')) {
            throw "端口 $port 被 $($p.ProcessName) (pid $own) 占着，换个端口或先处理它"
        }
        Stop-Svc $name $port
    }

    $outLog = Join-Path $logDir "$name.out.log"
    $errLog = Join-Path $logDir "$name.err.log"
    Remove-Item $outLog, $errLog -ErrorAction SilentlyContinue

    $svcArgv = @($script) + $svcArgs
    $argLine = ($svcArgv | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $wrapper = Join-Path $logDir "run-$name.cmd"
    $cmdText = "@echo off`r`n`"$Python`" $argLine > `"$outLog`" 2> `"$errLog`"`r`n"
    # cmd 的默认代码页是 936：包装脚本按 GBK 落盘，中文路径才不会变乱码
    [IO.File]::WriteAllText($wrapper, $cmdText, [Text.Encoding]::GetEncoding(936))

    $startup = ([wmiclass]'Win32_ProcessStartup').CreateInstance()
    $startup.ShowWindow = 0
    $r = ([wmiclass]'Win32_Process').Create('cmd.exe /c "' + $wrapper + '"', $PSScriptRoot, $startup)
    if ($r.ReturnValue -ne 0) { throw "WMI 启动 $name 失败，返回码 $($r.ReturnValue)" }

    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt 180) {
        Start-Sleep -Milliseconds 500
        if (Test-Up $port (Get-HealthPath $name)) {
            Write-Host ("{0} 就绪 {1:N1}s  端口 {2}" -f $name, $sw.Elapsed.TotalSeconds, $port) -ForegroundColor Green
            return
        }
        if (-not (Get-Process -Id $r.ProcessId -ErrorAction SilentlyContinue) -and -not (Get-Owner $port)) {
            $tail = (Get-Content $outLog, $errLog -Tail 15 -ErrorAction SilentlyContinue) -join "`n"
            throw "$name 启动失败，日志 $logDir`n$tail"
        }
    }
    throw "$name 180s 未就绪，看 $outLog / $errLog"
}

switch ($Action) {
    'status' {
        Show-State 'voice-chat' $VoiceChatPort
        if (-not $NoTts) { Show-State 'tts' $TtsPort }
        break
    }
    'stop' {
        Stop-Svc 'voice-chat' $VoiceChatPort
        if (-not $NoTts) { Stop-Svc 'tts' $TtsPort }
        break
    }
    'start' {
        $vcArgs = @('--host', $ListenHost, '--port', "$VoiceChatPort", '--voice', $Voice)
        if ($NoWarmup) { $vcArgs += '--no-warmup' }
        Start-Svc 'voice-chat' 'omni_chat_omni.py' $vcArgs $VoiceChatPort

        if (-not $NoTts) {
            Start-Svc 'tts' 'omni_tts_omni.py' @('--host', $ListenHost, '--port', "$TtsPort") $TtsPort
        }
        Write-Host ""
        Write-Host "voice-chat : POST http://127.0.0.1:$VoiceChatPort/voice-chat  {text, audio_b64} -> SSE" -ForegroundColor Yellow
        if (-not $NoTts) { Write-Host "tts        : POST http://127.0.0.1:$TtsPort/v1/audio/speech" -ForegroundColor Yellow }
        break
    }
}
