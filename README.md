# 蝶殇工作台 (DieShang Workbench)

基于 [MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) 二次开发的**本地视频字幕工作台**：

```
下载或导入 → Whisper 转录与时间轴 → agent 对照原片校对 → agent 翻译 → 本地 FFmpeg 烧录
```

转录和烧录在本机执行。在打开项目的 Codex 或 DSH 对话里使用下面的两个 skill，校译无需在工作台另配 API Key。视频下载和首次模型下载需要联网。

## 在 agent 里做字幕

1. 用工作台下载或导入原片，完成 Whisper 转录。从任务详情复制任务目录，或者直接向 agent 提供原片和任务路径。
2. 对 agent 说「用 `$subtitle-proofread` 校对 `runs/<任务ID>`，回看重叠对白和听不清的位置」。AI 在独立的 `works/<任务ID>/reviewed.json` 保存原文、时间、说话人、字幕位置和疑点。[校对 skill](.agents/skills/subtitle-proofread/SKILL.md)
3. 接着说「用 `$subtitle-translate` 翻成简体中文，导出双语字幕并烧录」。也可以说「只重译 17:26 那句，其他句子照旧」。agent 在同一份稿上改译文，按需重新导出或烧录。[翻译 skill](.agents/skills/subtitle-translate/SKILL.md)

网页「任务」用来检查原片和 Whisper 粗稿，「成片库」单独列出已交付作品。作品链接 `/?work=<ID>` 可播放整段，也可点台词跳播。粗任务删除后，这个链接、作品字幕、已烧录视频及其投稿回执都保留。两个 skill 位于 `.agents/skills/`。

在仓库根目录运行 `.\.venv\Scripts\python.exe -m moss_transcribe_diarize.app.agent_subtitles deliver runs/<任务ID> --burn`，即可更新成片库中同一份 MP4；省略 `--burn` 时保留作品预览所需的源媒体并显示校订字幕。首次交付选段加 `--clip 起始秒 结束秒`。已有旧版 `runs/<ID>/agent/preview.json` 的作品用同模块的 `migrate runs/<ID>` 迁移，无须重烧。已烧录作品不额外保存大原片；以后还要重新压字幕时，请保留未烧字的原片。

校对时，`hints` 能从既有逐词时间找出分段没覆盖的词，并列出可能的误识别和重叠时段。翻译时，`apply-translations` 按字幕 ID、原文和原译文检查一批改动，只更新命中的中文。两个 skill 中有可直接使用的命令和补丁示例。

已清理粗任务的作品可以继续改译：编辑 `works/<ID>/reviewed.json` 后运行 `agent_subtitles deliver works/<ID> --burn`。若源文件移位，加 `--video 未烧字原片路径`。`works/<ID>/publish.json` 保存这部作品的投稿设置和平台回执，不会因重译或重烧被覆盖。

---

## 功能总览

| 环节 | 实现 | 说明 |
| --- | --- | --- |
| 视频/音频下载 | yt-dlp（`tools/yt-dlp/yt-dlp.exe`） | 默认 `best[height<=1080]` 保留视频供烧录；输出 MKV 容器；默认 `--cookies-from-browser firefox`；实时进度（百分比/速度/ETA） |
| 语音转录 | faster-whisper（large-v3-turbo / medium） | 词级时间戳；VAD 用 faster-whisper 原生默认；`hallucination_silence_threshold=2.0` 抑制静音幻觉；支持热词 |
| 人声分离 | demucs（htdemucs） | 与 whisper 并行执行；`has_background_audio` 门控（词间隙/语音响度比 > 0.12 才启用人声轨）；whisper 始终吃原始音频 |
| 说话人分离 | pyannote speaker-diarization-3.1 | auto 模式自由聚类（上限 4 人）+ 时长占比 <10% 杂簇收编；跨说话人段用词级时间戳归属；说话人数量可指定 1-10 |
| 字幕后处理 | 词级重组 | 从词级时间戳重新断句，逗号软切（优先标点边界，避免在动词/介词/固定短语中间硬切）；合并 ≤4 权重碎段、拆分 >11s 长段；剔除重复幻觉 |
| 校对原稿 | subtitle-proofread | 按时间查看原片、字幕、弹幕或菜单，修正原话、切点和说话人 |
| 翻译 | subtitle-translate | 结合说话人、上下文与术语翻译，可只修指定 ID 或时刻的译文 |
| 字幕编辑器 | Web 内置 | 视频预览实时叠加字幕；Ctrl+Enter 光标拆分（词边界对齐）；⇊ 相邻合并；校对 diff 确认弹窗；SRT/ASS 外部编辑自动检测同步 |
| 烧录/切片 | ffmpeg（`tools/ffmpeg/ffmpeg.exe`） | 整片使用 H.264 CRF 23，有源视频码率时据此约束峰值。整片 MP4 复制原 AAC 音轨，其他音频转 AAC；切片单独编码 |

---

## 系统要求

- Windows（启动脚本为 `.bat`；核心代码跨平台，但未在其他系统测试）
- Python 3.10+（推荐 3.12）
- [uv](https://docs.astral.sh/uv/) 包管理器
- NVIDIA GPU 可选（转录/分离 CPU 可跑但慢）

## 安装

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[torch-runtime,diarization,bilibili]"
```

可选依赖组：

| 组 | 内容 |
| --- | --- |
| `torch-runtime` | torch / torchaudio / librosa 等运行依赖；demucs 包需另行准备 |
| `diarization` | pyannote.audio（说话人分离必需） |
| `bilibili` | B 站扫码登录、视频分片上传和稿件提交 |
| `flash-attn` | 可选实验依赖；安装它不会自动加速 faster-whisper/CTranslate2，当前默认流程不需要 |
| `dev` | pytest / Ruff |

### 本地模型

首次使用按需运行根目录脚本下载模型到 `models/`（已 gitignore）：

| 脚本 | 模型 | 用途 |
| --- | --- | --- |
| `download_faster_whisper_large_v3_turbo.bat` | faster-whisper-large-v3-turbo | 转录主力模型（默认） |
| `download_faster_whisper_medium.bat` | faster-whisper-medium | 轻量备选 |
| `download_qwen3_asr.bat` | qwen3-asr-1.7b | 备选 ASR 后端（质量弱于 whisper，未进生产） |

pyannote 需要 HF Token（gated 模型），或提前本地化到 `models/pyannote-speaker-diarization-local`。
Demucs 需要额外安装兼容的 demucs 包，并准备 `models/demucs-htdemucs/955717e8.safetensors`；当前 `torch-runtime` 依赖组不包含 demucs，缺少组件时不会启用人声分离。

### 分发给别人：推荐的最省事方案

当前最容易可靠交付的是**代码与工具包 + 独立模型包 + 目标电脑首次安装依赖**。项目依赖 Python、CUDA/torch、FFmpeg 和本地语音模型，发布内容需要同时管理这些版本。单个 exe 并不能省掉模型、外部工具和驱动兼容问题。

#### 发布目录（当前可用的源码交付方式）

从已验证的项目版本创建单独的发布目录，推荐结构如下：

```text
DieShang-Workbench/
├── .agents/skills/                # 随项目分发校对和翻译两个 skill
├── moss_transcribe_diarize/
├── start.bat
├── pyproject.toml / uv.lock
├── models/                        # 只放准备离线使用的模型
├── tools/ffmpeg/                  # ffmpeg.exe + ffprobe.exe
├── tools/yt-dlp/                  # 可选：yt-dlp.exe
└── config/
    ├── hotwords.json
    └── protected_terms.json
```

程序和工具可以打成一个 zip，模型另打一个包并解压到 `models/`，方便以后只更新程序。**不要复制开发机的 `.venv` 当成便携环境**：它可能引用创建环境时的 Python 绝对路径，editable 安装也可能引用源码绝对路径。对方解压后需要按下一节建立自己的环境。

不要把包含真实 API Key 的 `config/llm_profiles.json` 放进公开压缩包；交付前删除它，或者只保留不含密钥的示例文件。`runs/`、`.pytest_cache/`、`.ruff_cache/`、`.git/` 和测试截图也不需要分发。

#### 收到压缩包后的首次安装

用户安装 uv 和合适的显卡驱动，在解压目录打开 PowerShell。下面是手动安装方式；有网络时 uv 可按需下载 Python：

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[torch-runtime,diarization,bilibili]"
```

再把模型放入 `models/`，准备好 `tools/ffmpeg/`，双击 `start.bat`。这些命令是开发安装入口，**并不保证复现开发机的 CUDA wheel 和全部版本**；正式发布应固定经过验收的依赖及 torch/torchaudio 下载源。也可先验证随包的 `uv.lock`，再使用 `uv sync --locked --extra torch-runtime --extra diarization --extra bilibili`，不能把未验证的锁文件当成当前环境快照。

当前 `start.bat` 使用 NVIDIA CUDA / float16，默认自动检测语言。已知日语素材可明确指定 `--language ja`；CPU 用户应按启动一节手动指定设备。

#### 未来的“解压即用”整合包

如果目标是让非技术用户不用安装 Python，建议另做 **Windows NVIDIA 版文件夹整合包**：携带可重定位的独立 Python runtime、固定依赖和工具，再由专用启动器使用相对路径启动。它需要新的打包/安装脚本，并在没有开发环境的新电脑上验证；当前仓库还没有实现这种发行包。随后可用安装器封装这个目录，而不是一开始把所有内容塞进一个巨大 exe。

建议分开发布程序包、模型包；更新时保留用户的 `config/`、`runs/`、`videos/` 和 `works/`。同一批模型无需每次重新下载，默认词表只在首次安装时初始化，升级不要覆盖用户修改。

#### 分发前检查清单

1. 在一台干净的 Windows 电脑上解压测试，不要依赖开发机的 PATH、全局 Python 或缓存模型。
2. 双击 `start.bat`，上传一段短视频并确认转录完成。在 agent 中运行上述两个 skill，检查双语字幕与烧录视频。
3. 如果要使用说话人分离，确认 `models/pyannote-speaker-diarization-local` 已完整携带，或给用户说明 HF Token 的配置方法。
4. 确认 NVIDIA 驱动满足 torch/CTranslate2 的运行库要求。记录并交付工具/模型许可证，按各自条款确认权重和二进制的再分发方式；项目的 Apache-2.0 不自动覆盖所有依赖。
5. 如有领域词表，可随包提供 `config/hotwords.json` 供 Whisper 转录使用，或把 `config/protected_terms.json` 提供给翻译 agent。

当前有部分 ASR 下载脚本，但没有覆盖所有模型的一键安装器。近期推荐先把“首次安装 + 环境检测”脚本做完整，固定一个 Windows NVIDIA 配置进行验收；需要免安装体验时再制作独立 runtime 整合包。

### 外部工具

- **ffmpeg / ffprobe**：优先使用 `tools/` 下的便携版（依次查找 `tools/ffmpeg/bin`、`tools/ffmpeg`，以及 `tools/` 下任何同时包含 `ffmpeg.exe` 与 `ffprobe.exe` 的子目录）；没有便携版时回退到系统 PATH。推荐便携版，避免和系统全局环境互相干扰
- **yt-dlp**：优先使用 `tools/yt-dlp/yt-dlp.exe`（依次尝试当前运行目录、项目根目录、启动文件所在目录）；都没有时回退到系统 PATH 中的 `yt-dlp`

---

## 启动

### Web 界面（推荐）

双击 `start.bat`，或：

```powershell
.venv\Scripts\mtd-subtitle-web.exe                # 默认 http://127.0.0.1:7860
.venv\Scripts\mtd-subtitle-web.exe --port 8080    # 自定义端口
```

`start.bat` 已自动附加常用参数（本地 `large-v3-turbo`、CUDA + float16、自动检测语言、HF 镜像）。它适用于 NVIDIA 配置。手动启动时按需传参，完整列表见 `.venv\Scripts\mtd-subtitle-web.exe --help`，常用参数如下：

自动检测语言时不要传 `--language`，例如：

```powershell
.venv\Scripts\mtd-subtitle-web.exe --model models/faster-whisper-large-v3-turbo --device cuda --dtype float16
```

关闭浏览器标签不会停止后台服务。在启动窗口按 `Ctrl+C` 停止服务，再运行 `start.bat` 即可重启。修改 Python 后端或启动参数后需要重启；仅修改前端文件时刷新页面即可。网页保存词表后会用于后续任务，不需要重启，也不会自动改写已有任务。

**转录**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | `small` | Whisper 模型：HF 名称（如 `large-v3-turbo`）或本地模型目录 |
| `--device` / `--dtype` | `auto` / `auto` | 计算设备与精度；N 卡一般 `cuda` + `float16`，纯 CPU 用 `cpu` + `int8` |
| `--language` | 自动检测 | 固定语言代码（`en` / `zh` / `ja`…），设置后跳过检测 |
| `--beam-size` | `5` | 束宽；长视频 3 是速度/质量折中，1 只适合草稿 |
| `--decoding` / `--temperature` | `greedy` / `1.0` | 历史兼容入口；当前 Whisper runner 不使用它们控制解码 |
| `--prompt` | 内置 | Whisper 初始提示词（可放领域词引导） |

明确指定日语时可这样启动；默认不传 `--language`，由模型自动检测：

```powershell
.venv\Scripts\mtd-subtitle-web.exe --model models/faster-whisper-large-v3-turbo --device cuda --dtype float16 --language ja
```

自动检测不会注入英文示例；faster-whisper 会对原音频多个位置的短片段综合判断语言，避免片头或伴奏影响首段检测。选出的主要语言会用于整段转录和后续缺口补录，避免短片段重新检测后切换语言。任务的 `transcription_info` 保存实际语言、检测概率和取样结果，供复查使用。混合语言素材仍按主要语言处理；明确传入 `--language` 可覆盖检测。
| `--max-new-tokens` / `--max-len` | `8192` / `131072` | 历史兼容入口；当前 Whisper runner 忽略它们，不能通过调大来提升质量 |

**说话人分离**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--diarization-backend` | `none` | `auto`（自由聚类+杂簇收编）/ `pyannote` / `cluster` / `none` |
| `--pyannote-model` | `pyannote/speaker-diarization-3.1` | 可指向 `models/` 下的本地化目录 |
| `--speaker-count` | 自动 | 指定目标人数；先放宽上限自由聚类，再按嵌入质心收编到目标人数 |
| `--hf-token` | 读 `HF_TOKEN` | pyannote gated 模型下载凭据 |
| `--diarization-device` | `auto` | 说话人模型计算设备 |

**服务**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / `7860` | 监听地址与端口 |
| `--runs-dir` | `runs` | 任务产物根目录 |

日常校译直接使用上面的 agent 对话。已有自动化仍可通过 `mtd-subtitle --translate-base-url ... --translate-model ...` 显式调用旧翻译接口，使用这条兼容路径时才需要相应的翻译服务。

上传与链接页面的 **Whisper 热词** 共用 `config/hotwords.json`。默认显示已保存词表且不可编辑，点击“修改”后可以添加、删除或清空，点击“保存”生效，也可“取消”。保存后的词表供后续转录使用；多个词用逗号或换行分隔。

既有术语可在校译时提供给 agent。Whisper 热词与 `config/protected_terms.json` 中的翻译保护词分别维护。

### 环境变量

`start.bat` 已预设好模型下载镜像与超时，手动跑 CLI 时按需自设：

| 变量 | 作用 |
| --- | --- |
| `HF_ENDPOINT` | HuggingFace 下载镜像；`start.bat` 默认 `https://hf-mirror.com`（国内加速） |
| `HF_TOKEN` | pyannote gated 模型下载凭据（等价于 `--hf-token`） |
| `HF_HUB_OFFLINE` | 设为 `1` 强制离线，全部使用本地模型 |
| `HF_HUB_ETAG_TIMEOUT` / `HF_HUB_DOWNLOAD_TIMEOUT` | 下载超时；`start.bat` 调大到 300s / 1800s |
| `HF_HUB_DISABLE_XET` | `start.bat` 设 `1`，规避 Xet 传输在部分网络下卡住的问题 |
| `MTD_SHARED_SPEAKER_EMBEDDING` | 默认启用同一窗口的重复声纹计算复用；设 `0` 使用原路径。仅对已验证的 pyannote.audio 4.0.7 / CUDA / WeSpeakerResNet34 推理启用，其他模型和版本保持原路径 |

声纹复用保留全部音频、窗口、说话人掩码与原聚类规则；三份完整素材的轮次与最终字幕回归一致，但 CUDA 批次变化仍可能产生微小浮点差异。实测与适用范围见 [性能报告](docs/performance-audit-2026-09-17.md)。回退时在启动应用前设置环境变量，例如 PowerShell：`$env:MTD_SHARED_SPEAKER_EMBEDDING = "0"`。

### 命令行

```powershell
mtd-subtitle --help
```

核心参数与 Web 版一致，另支持 `--segments-input`（跳过转录直接吃已有 segments JSON）、`--no-speaker-labeling`、`--out-dir` 等。

---

## Web 界面指南

第一次完整跑通一个任务的流程：

1. **建任务**：首页上传本地音视频（多文件自动排队），或贴 URL 由 yt-dlp 下载（进度实时显示）
2. **等待处理**：转录与 demucs 人声分离并行执行，说话人分离吃人声轨；完成后任务进入待审状态
3. 在编辑器使用校对或翻译入口，将当前任务交给 agent。校对和翻译共用 `works/<ID>/reviewed.json`。
4. 用 agent 的 `deliver` 命令交付后，从「成片库」查看。网页粗稿编辑器的烧录按钮仍使用编辑器当前的字幕。

### 首页（上传）

- **文件上传**：本地音视频，多文件排队
- **URL 任务**：在线视频直链，先下载后转录，进度实时显示
- **切片 AI 服务**：需要 AI 分析切片时，在此维护模型与 API 配置。
- **下载 Cookie**：默认 Firefox（Chrome/Edge 的 App-Bound Encryption 导致 yt-dlp 读不到）

### 关注更新（YouTube / B 站）

点击侧栏「关注更新」，添加 YouTube 频道主页、@账号或 UC 频道 ID，或 B 站 UP 主主页 / 数字 UID。默认每 10 分钟检查一次，支持暂停、修改间隔和手动检查。

- 默认「提醒，确认后下载」：发现新投稿后显示未读提示，在更新列表点击「确认下载」加入任务队列。也可以选择「自动下载」。
- 默认只下载原视频；勾选「下载完成后自动转录」才会接着转录。只下载的任务完成后可查看文件位置、另存原视频或手动开始转录，文件保存在 `runs/<job_id>/`。
- 首次成功检查只记录近期投稿，不自动下载历史视频；切换到「全部近期视频」可以手动下载历史投稿。已记录的视频会去重，重复检查、重复确认和服务重启不会重复创建下载任务。
- 服务运行时持续轮询，关闭网页不影响检查和自动下载；关闭程序后暂停。可选的浏览器桌面提醒需要开启通知权限并保持页面打开，未读提示会保留到下次打开。
- 关注列表与更新记录保存在 `config/subscriptions.json`。首次成功关注时会保存最近 5 条投稿（标题、封面、发布时间；B 站还会显示平台返回的时长），服务每次启动和后台轮询都会再检查更新。长时间停机仍可能遗漏超出平台近期列表的投稿；此功能检查视频投稿，不监控动态、直播开播或提供即时推送。
- 付费、大会员、充电专属或地区受限视频，能否下载取决于所选浏览器登录账号是否有权限。平台可能允许读取标题和封面，但下载时仍返回权限错误；卡片会保留错误信息，可换有资格的 Firefox 账号后重试。
- YouTube 需要本机网络能够访问；平台限流或网络失败会显示错误并延后重试。关注设置里的「检查与下载登录态」默认使用 Firefox：订阅检查和后续 yt-dlp 下载共用同一个浏览器登录态，B 站被匿名请求拦截时成功率更高。Firefox 必须先登录对应平台；程序只在本机读取匹配域名的 Cookie，不上传 Cookie。Chrome / Edge 可能受 Cookie 加密限制，建议 Firefox。公开视频也可以选择「不使用」。

#### 关注更新的登录态

首次添加 B 站或 YouTube 关注时，建议先在 Firefox 登录对应网站，再选择「Firefox（推荐，检查和下载共用）」。程序会读取本机 Firefox 配置中的 `cookies.sqlite`，复制后只提取对应域名的 Cookie，用于订阅检查和视频下载。Firefox 正在运行时通常也可以读取；如果读取失败，完全退出 Firefox 后再点“检查”。

Cookie 失效、平台风控或网络限制仍可能导致 HTTP 412、-352 等错误。这表示平台拒绝了本次请求，不代表频道链接格式错误；稍后重试或在 Firefox 中重新登录即可。

### 编辑器

- **预览**：视频上方实时叠加字幕，字体/颜色/描边/字号/底边距所见即所得
- **拆分**：双击文本框进入编辑，光标放到目标位置，`Ctrl+Enter` 在最近词边界拆分（词级时间戳保证音画对齐）
- **合并**：段尾 ⇊ 按钮合并下一段
- **校对与翻译**：复制当前任务的 skill 指令，在 Codex 或 DSH 中运行。审校稿支持单句改译和重导出。
- **切片**：选时间段导出 MP4 片段（含烧录字幕）
- **烧录**：整片 ASS 烧录；MP4 可直接保留源 AAC 音轨

### 设置（任务详情）

- **样式**：字体（15 种）、字幕颜色、描边颜色、字号、底边距、说话人前缀开关、配色模式（统一/按说话人，单人自动回落统一色）
- **遮罩**：底部遮罩（模糊/纯色），高度、位置、透明度可调
- **说话人名称**：给 S01/S02… 起名，配合"说话人前缀"在预览/SRT/烧录中显示为 `名称: 字幕`
- **底部"保存修改"**：保存样式与字幕改动

---

## 配置文件（`config/`，已 gitignore，含密钥勿提交）

| 文件 | 内容 |
| --- | --- |
| `hotwords.json` | 全局 Whisper 热词词表（如 Neuro、Vedal 等专名）；上传/链接页维护，应用校对术语后自动沉淀 |
| `protected_terms.json` | 全局翻译保护词，工作台把已保存的词附在复制给 agent 的翻译请求里 |
| `llm_profiles.json` | 切片 AI 服务与兼容接口的模型配置，含密钥，不要公开分发 |

## 目录结构与产物

```
├── moss_transcribe_diarize/     # Python 包（历史名，不改）
│   ├── app/
│   │   ├── server.py            # FastAPI 路由
│   │   ├── static/              # 前端三件套 index.html / style.css / app.js
│   │   ├── jobs.py              # 任务管理器、拆分/合并、字幕文件读写
│   │   ├── agent_subtitles.py   # 准备 agent 审校稿，导出双语字幕和烧录
│   │   ├── whisper_runner.py    # 转录（含缺口恢复）
│   │   ├── downloader.py        # yt-dlp 下载
│   │   ├── vocal_separator.py   # demucs 人声分离
│   │   ├── speaker_labeler.py   # pyannote 说话人分离
│   │   ├── proofreader.py       # LLM 两遍校对
│   │   ├── text_translator.py   # 翻译（openai/ollama）
│   │   ├── clips.py / ffmpeg.py # 切片与烧录
│   │   └── llm_profiles.py      # LLM 配置存储
│   ├── subtitle/                # 数据模型、SRT/ASS/文本导出、后处理
│   └── transcript_parser.py     # whisper 原始输出解析
├── tests/                       # Python 与浏览器回归测试
├── config/                      # 运行时配置（不入库）
├── models/                      # 本地模型（不入库）
├── tools/                       # ffmpeg / yt-dlp 可执行（不入库）
├── works/<job_id>/              # 独立作品：校订稿、字幕、预览及可选烧录视频、封面和投稿回执
└── runs/<job_id>/               # 粗转录任务，可独立清理
    ├── input.*                  # 原始媒体
    ├── segments.json            # 字幕数据（含词级时间戳、翻译）
    ├── segments.source.json     # 翻译前源稿备份（结构同步，保证重译一致）
    ├── subtitle.srt             # SRT（供参考/外部编辑回同步）
    ├── subtitle.ass             # ASS（烧录用）
    ├── raw_transcript.txt       # 原始转录文本
    └── output.mp4               # 如曾单独从粗稿编辑器烧录
```

上传和下载的视频保存在各自的任务目录。删除粗任务会删除其中的输入和工作文件，不会删除 `works/` 中的已交付作品；删除前应先迁移旧交付物。只存在粗任务中的未烧字原片也会随之删除。旧任务仍可读取 `videos/` 中的原片。

> 外部编辑提示：直接改 `runs/<job>/subtitle.srt` 会被网页检测到并同步回 `segments.json`（应用自己写出的文件不会误触发）。

---

## 字幕处理管线细节

1. **转录**：whisper 输出词级时间戳；长音频缺口自动恢复（时间偏移修正）
2. **重组**：`regroup_sentences_from_words` 按词级时间戳重建句子——标点软切、碎段合并、长段拆分，避免"半句话"断轴
3. **说话人归属**：pyannote 吃 demucs 人声轨产出说话人轮次，跨轮次段落按词级时间戳逐词归属
4. agent 按原片时间校对并保留分段来源；重叠的前景对白和背景提示可分别放在下方和上方。
5. agent 按稳定 ID 修改译文；本地导出从同一份稿生成双语字幕，局部重译可直接沿用已校定的时间。

## 开发

```powershell
uv pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m ruff check moss_transcribe_diarize tests
npm ci
npx playwright install chromium  # 首次运行一次
npm run test:frontend
```

前端改动直接编辑 `moss_transcribe_diarize/app/static/` 下的文件（服务端 no-store，刷新即生效）。Playwright 测试使用固定 API 夹具，不加载模型或调用外部服务。CI（GitHub Actions）跑 ruff、pytest 和 Chromium 前端流程测试。

## 常见问题

- **GPU 没用上 / 想纯 CPU 跑**：手动启动传 `--device cuda --dtype float16`（N 卡）或 `--device cpu --dtype int8`（CPU）；`auto` 会自动探测。CPU 能跑但慢很多。
- **pyannote 报 401/403**：`speaker-diarization-3.1` 是 gated 模型——先在 HuggingFace 模型页登录并同意协议，再通过 `--hf-token` 或 `HF_TOKEN` 提供令牌；也可以把模型本地化到 `models/pyannote-speaker-diarization-local`，用 `--pyannote-model` 指向本地目录。
- **URL 下载失败 / 读不到浏览器 cookies**：默认使用 Firefox 的 cookies（Chrome/Edge 的 App-Bound Encryption 会导致 yt-dlp 读不到），可在首页"下载 Cookie"处换浏览器来源。
- **报 ffmpeg 不可用**：按"外部工具"一节放置便携版到 `tools/ffmpeg/`，或把 `ffmpeg` / `ffprobe` 装进系统 PATH。
- **模型下载慢 / 失败**：`start.bat` 已默认走 `hf-mirror.com` 镜像并调大超时；手动启动时自行设置 `HF_ENDPOINT` 等环境变量（见上表）。
- **端口被占用**：`mtd-subtitle-web --port 8080` 换端口启动。
- **想完全离线使用**：把用到的模型全部本地化到 `models/`，设 `HF_HUB_OFFLINE=1`。
- **给别人打包**：见“分发给别人”一节。当前推荐代码/工具与模型分包，目标电脑重建环境；直接复制开发机 `.venv` 不可靠，真正的免安装 runtime 整合包尚未实现。

## 已知限制

- 说话人归属在快速抢话、相似音色等场景可能出错，算法生成的标签数量不等于真实人数；现有回归结果不能当作所有素材的准确率保证
- 热词只对近音错听有效（如 Nero→Neuro），远距错听救不回来
- Windows 优先；其他平台未测试

## 致谢与许可

本项目基于 [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) 二次开发（包名 `moss_transcribe_diarize` 保留上游命名），在其转录/字幕骨架上重构并扩展了本地字幕工作台的大部分功能。遵循 [Apache-2.0](LICENSE) 协议开源。

依赖的关键开源组件：[faster-whisper](https://github.com/SYSTRAN/faster-whisper)（转录）、[pyannote.audio](https://github.com/pyannote/pyannote-audio)（说话人分离）、[demucs](https://github.com/adefossez/demucs)（人声分离）、[yt-dlp](https://github.com/yt-dlp/yt-dlp)（下载）、[FFmpeg](https://ffmpeg.org)（切片/烧录）。
