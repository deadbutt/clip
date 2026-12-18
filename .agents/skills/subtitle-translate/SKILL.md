---
name: subtitle-translate
description: 把本项目校好的原语字幕译成简体中文，导出双语字幕并烧录成片，支持按 ID 或时间点单句重译。Use for Chinese subtitle translation, burn-in, and targeted bilingual revisions.
---

# 翻译与单句重译

在项目根目录打开用户指定的审校稿，翻译由当前 agent 完成。若只有 Whisper 初稿且用户要求校译，先使用 subtitle-proofread。原文在 `en`（其他源语言也沿用此字段），中文在 `zh`。

```powershell
$run = 'runs\<任务ID>'
$out = Join-Path 'works' (Split-Path -Leaf $run)
$review = Join-Path $out 'reviewed.json'
```

## 选范围，核对用词

- Neuro 圈称呼：Swarm / the Swarm 指 Neuro 的粉丝群体时固定译「蜂群」，字幕、标题、简介、标签统一。比如 Swarm refugees 在 Mini 招呼串台观众时可译「来我这儿避难的蜂群朋友」。普通名词或其他游戏设定按上下文处理。
- 梗先找铺垫和包袱，再译成角色当场会说的口语。保留故意重复、嘴硬和反问；画面或下一句要接的关键词前后一致，不额外造梗，也不在笑点出现前解释。

- 阅读前后完整的一问一答，注意说话人、抢话、`note`、场景转换和目标观众。人名、专名和梗在整段保持一致。双关结合画面译；例如展示穿搭时的 drip 可以先译「潮」，下一句再接「滴水」。主播念留言与提示音播报分别署名。证据不足的地方沿用原稿里的不确定程度。
- 单句按 ID 定位；只有时间时检查所有覆盖该时刻的条目，重叠时再用说话人和上下文定位。只改用户点名的译文，照应词可参考邻句。全片任务可按完整场景分批；并行时各批返回独立补丁，由一个进程汇总写入同一稿。
- 直接使用已校定的原话和时间。怀疑源稿出错时回原片核实，报告会影响原意的地方。只有链接时，先按 subtitle-proofread 的「下载待转录素材」获取原生 1080p 并核对尺寸。

## 应用补丁

把要修改的行写成 UTF-8 JSON 数组。每条抄入该行当前 ID、原话和现有中文（首次翻译为空字符串），再填写新译文。例如：

```json
[{"id":"seg_0438","en":"Sing time?","old_zh":"到唱歌的时间了吗？","zh":"要开唱了吗？"}]
```

把示例值换成实际稿件的值，用临时补丁的真实路径执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m moss_transcribe_diarize.app.agent_subtitles apply-translations $review $patch
```

`$patch` 为本批补丁文件路径。旧稿缺少 ID 时用其当前数组顺序（从 1 起）的 `cue_0001` 等虚拟 ID，并核对原话。原话或旧译与当前稿冲突时整批保留原状；重新读取涉及的行，决定是否仍应改动。重复应用已写入的补丁会跳过相同行。局部翻译允许其他行只有原文。全片翻译应逐条检查非空译文，尤其是否漏译否定、主语或第二位说话人。

## 导出与成片

翻译好后、烧录前，执行[交付前复审](../subtitle-proofread/references/final-review.md)。如果本版原语稿已经过这轮审核，可沿用已核的署名和轴，重点看译文的代词、否定和问答归属。若重译时发现两个人的话合在一条，回原片拆轴，并重新核这段完整问答。烧录后按同一复审说明回验最终 MP4。

翻译完成后从原片直接烧录，用 `deliver` 交付到独立的 `works/<ID>`。校订稿、字幕、预览和烧录视频放在同一作品目录；`runs/<ID>` 只留粗转录。用户只要字幕时省略 `--burn`。重译后从原片替换同一份成片；不要用已烧字的 MP4 当原片。其他原语加实际 `--source-lang`。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m moss_transcribe_diarize.app.agent_subtitles deliver $run --review $review --burn
```

首次交付选段，命令加 `--clip 起始秒 结束秒`。审校稿用原片秒数，成片与预览台词自动归零。重复交付会继承既有范围和边距；明确改做整片时用 `--full`。烧录范围内须每句有译文。

粗任务已清理时，直接改 `works/<ID>/reviewed.json`，把上面命令的 `$run` 换成作品目录 `$out`。如作品记录的未烧字原片已移位，在同一命令加 `--video 原片路径`。不要为了修改现有作品重新创建粗任务。

默认以 1080p 排版：小号彩色人名、46px 白色中文、另起一行的 34px 非粗体英文，底部 Dialogue。双语 SRT 为「【人名】中文」换行接英文。原片有硬字幕时，以实际画面选择 `--bottom-margin`；若硬字幕在几句里改变位置，可在相应审校行设 `margin_v`（原画面像素），以能同时读清为准。无需黑条或裁画面。

验收从工作台「成片库」打开 `/?work=<ID>`，播放整段、点改过的人名或抢话跳播，检查原生字幕和片尾。首次从旧流程接手有 `agent/preview.json` 的任务，先用 `agent_subtitles migrate $run`，不要再生成一套 MP4。选段核对原片区间、播放器时长、分辨率与音轨。交付链接指向成片库；粗任务的删除不应影响播放。若后续还要重烧，清理粗任务前先确认保留了未烧字的原片。
