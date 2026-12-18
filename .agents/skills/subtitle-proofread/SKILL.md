---
name: subtitle-proofread
description: 按原片时间校对本项目的 Whisper 转录，交付前复审多人署名、黏句、漏句和切点。Use for subtitle proofreading and pre-delivery review against original media.
---

# 对照原片校对字幕

## 下载待转录素材

- 用户给的是视频链接时，优先用工作台「粘贴链接」下载。下载目标为原生 1080p（横屏 1920×1080，竖屏 1080×1920）。下载后从任务 `job.json` 找到 `input_path`，用 FFprobe 检查实际尺寸。已有本地原片直接核对尺寸。
- 工作台下载失败或落到低清时，先用 `yt-dlp -F <URL>` 查 1080p 视频及独立音轨。用项目下载器重试时可指定 `bv[height=1080]+ba/b[height=1080]`，竖屏改按 `width=1080`。分片很慢时，在同分辨率下优先选可用的 HTTPS 直连流。平台只有更低清晰度或 1080p 一直取不到时，向用户报告实际尺寸；用户接受低清后再继续。
- 长视频优先保留下载的原片。选段时审校稿继续使用原片时间，最终由 subtitle-translate 一次截取并烧录。避免先编码一个截取片，再跑一次烧录。

```powershell
.\tools\ffmpeg\ffprobe.exe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 $video
```

## 准备审校稿

在仓库根目录打开用户指定的粗转录任务。`runs/<ID>` 提供取证用的原片和 Whisper 初稿；AI 的审校稿和交付物属于独立成片库 `works/<ID>`。如果粗任务里已有旧版 `agent/preview.json`，先用 `agent_subtitles migrate $run` 迁入成片库，继续已有稿，不要从 Whisper 重新起稿。

```powershell
$run = 'runs\<任务ID>'
$out = Join-Path 'works' (Split-Path -Leaf $run)
$review = Join-Path $out 'reviewed.json'
$job = Get-Content -Raw -Encoding utf8 (Join-Path $run 'job.json') | ConvertFrom-Json
$video = (Resolve-Path -LiteralPath $job.input_path).Path
if (!(Test-Path -LiteralPath $review)) {
    .\.venv\Scripts\python.exe -X utf8 -m moss_transcribe_diarize.app.agent_subtitles prepare $run --output $review
}
.\.venv\Scripts\python.exe -X utf8 -m moss_transcribe_diarize.app.agent_subtitles hints $run --review $review
```

## 怎么选复核片段

- 整片校对先通读全稿。上面的只读命令按原片秒数列出三类线索。uncovered_words 是原始词时间落在现有字幕以外，before 与 after 给出前后字幕 ID；asr_flag 是转录时留下的可疑标记；overlap 是两位说话人或上下两轨在时间上相交。旧任务没有置信度时仍可利用逐词时间。增删字幕前核实原片。
- 将这些线索与读稿发现的人名、否定词、突兀换人和长空档合起来，优先核实会改变句意或发言人的地方。全片另抽查无标记的普通对白和转场。用户只指定一句时，读其前后问答，复核范围以解释该句为准。
- 相邻疑点放在同一短窗，按原片 PTS 定位。能听看就直接听看。只能查看画面时，检查前后帧里的原生字幕、输入框、菜单或聊天，并留意文字的出现、更新和残留。听辨仍有分歧时，切出对应原声用本地 ASR 重解。整段持续漏词、漂移或用户要求加深复核时，再扩大识别范围。
- 临时帧和短音频可在操作系统可写的临时目录取用，用后清理。需要交付纠错证据时，只保留能说明问题的片段。下面是 04:21.67 的例子，按需运行其中一条 FFmpeg 命令。

```powershell
$at = 261.67
$probe = Join-Path ([IO.Path]::GetTempPath()) ("moss-check-" + [guid]::NewGuid())
.\tools\ffmpeg\ffmpeg.exe -nostdin -loglevel error -ss $at -i $video -frames:v 1 "$probe.jpg"
.\tools\ffmpeg\ffmpeg.exe -nostdin -loglevel error -ss ([Math]::Max(0,$at-2)) -i $video -t 7 -map 0:a:0 -c:a pcm_s16le "$probe.wav"
```

## 把证据写回字幕

初校完成后、交付或交给翻译之前，按[交付前复审](references/final-review.md)再走一遍。新切片覆盖整个选段；局部修订覆盖相关的完整对话。复审、修正和回验均由制作方完成。

1. 在审校稿的顶层数组写入实际原话 `en`。非英语片保留原语。起止时间用原片秒数；若材料为剪辑，先换回原片时间。合并断句时保留一个原有 ID 以及全部原分段序号 `source`（从 1 起算）。补句使用唯一新 ID，无原分段时填 `source: []`。
2. 区分主播、其他说话人、游戏电台或打赏声。同一时刻需要显示两句时保留重叠，按画面空间分别用 `lane: bottom` 和 `lane: top`。结合称呼、声线、发言动作和原生字幕的更新时间判断 `who`；归属不明可留空。对仍有争议的读法，在 `note` 记下时间、能确认的部分和依据。
3. 多人反应视频先分清外层主播、内层直播和提示音。选各人独立开口的一句作参照，对每次换人回查原声和画面；尤其留意主播模仿另一人、连读、插话，以及原生字幕停留到下一人开口的情况。pyannote 编号和单帧里的名字都不能直接当署名。将时间窗、疑问或短应答的依据记在对应行的 note。
4. 保留已有翻译，原文改动时复核对应译文。只做校对时也要交付：在仓库根目录运行下方命令，再从网页「成片库」打开作品，点一句核实说话人及播放时间。首次交付选段加 `--clip 原片起始秒 原片结束秒`；已有交付默认继承范围。审校稿保留原片时间轴。若接着翻译烧录，可直接由 subtitle-translate 一次交付最终版本。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m moss_transcribe_diarize.app.agent_subtitles deliver $run --review $review
```

非英语片加实际语言代码（如 `--source-lang ja`）。向用户提供 `/?work=<ID>`，而不是粗任务链接。成片库预览不能依赖 `runs` 下的文件；不要复制一份成片回粗任务。
