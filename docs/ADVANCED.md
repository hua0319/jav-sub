# 进阶设置与排错

[返回使用说明](../README.md) · [启动与下载](#启动与下载) · [API 翻译](#api-翻译) · [本地翻译](#本地翻译) · [翻译风格与词表](#翻译风格与词表) · [显卡与取消](#显卡与取消) · [结果与恢复](#结果与恢复) · [存储与清理](#存储与清理) · [配置校验](#配置校验) · [从源码运行](#从源码运行) · [反馈问题](#反馈问题)

本文补充 README 未展开的参数设置、命令行用法、排错方法与源码运行步骤。初次使用建议先按 [快速开始](../README.md#快速开始) 测试一个短视频。

## 启动与下载

### 程序窗口打不开

`jav-sub.exe` 默认以无黑窗桌面方式启动；如需排查启动异常或使用命令行，请使用同目录的 `jav-sub-cli.cmd`。

直接双击 `jav-sub-cli.cmd` 即可运行环境自检与修复，或在 PowerShell 中执行：

```powershell
.\jav-sub-cli.cmd --doctor
```

自检会检查程序文件、FFmpeg、可用独立显卡（NVIDIA CUDA / AMD·Intel Vulkan）、推理运行库与 Python 依赖，缺少依赖时自动补装。若提示程序文件不完整，按 [升级与模型更新](../README.md#升级与模型更新) 将同版本压缩包重新覆盖一次即可。

启动器常用参数：

| 参数 | 作用 |
| --- | --- |
| `--update` | 检查 GitHub Releases 最新稳定版并在线覆盖升级 |
| `--doctor` | 检查环境与依赖完整性，自动修复缺失依赖 |
| `--keep-console` | 打开主窗口后保留控制台，便于查看实时日志 |
| `--no-window` | 仅启动本地 HTTP / SSE 服务，不打开桌面窗口（用于外部工具对接） |
| `--proxy <地址>` | 指定本次启动使用的 HTTP / HTTPS / SOCKS5 代理 |
| `--cn-mirror` | 开启国内镜像加速（依赖与模型下载），自动保存到 `config/config.json` |
| `--yes` | 安装、自检和升级过程中跳过交互确认 |
| `--reinstall` | 重新安装 `.venv` 运行环境 |
| `--install-only` | 仅执行安装、自检或升级，不打开主窗口 |

发布包本身约 100 MB（内置 FFmpeg / FFprobe），装齐 Python 环境、推理运行库与默认模型后共占约 10 GB，请预留充足磁盘空间。

### 下载慢或连接失败

首次启动时程序会自动测速：若直连较慢或超时，可直接输入 `m` 开启 **国内镜像加速**，或输入 `y` 配置本地代理（也可在命令行直接执行 `.\jav-sub-cli.cmd --cn-mirror` 或 `.\jav-sub-cli.cmd --proxy <地址>`）。

安装完成后，也可在控制台左侧展开 **网络设置**：

- **国内镜像加速**（配置键 `CN_MIRROR_ENABLED`，默认关闭，可与网络代理同时开启）：
  - Python 依赖与运行时使用清华 / 腾讯云 PyPI 与南京大学 / 阿里云国内镜像（保持锁定哈希校验，失败自动回退官方源）；
  - 本地翻译模型 `Hy-MT3-7B-GGUF` 优先通过魔搭社区腾讯官方仓国内镜像下载并校验 SHA-256，失败自动回退 Hugging Face；
  - 语音识别模型默认切换至 `https://hf-mirror.com`（若在 `config/config.json` 中显式填写了 `HF_ENDPOINT`，始终以手动填写地址为最高优先级）；
  - 模型与运行库下载均支持 HTTP `Range` 断点续传，中断后再次运行可从已下载进度继续。
- **网络代理**：选择 `http`、`https` 或 `socks5`，填写主机与端口后开启开关，点击 **测试连接** 验证连通性；也可通过命令行临时传入：

```powershell
.\jav-sub-cli.cmd --cn-mirror
.\jav-sub-cli.cmd --proxy http://127.0.0.1:7890
.\jav-sub-cli.cmd --proxy socks5://127.0.0.1:1080
```

#### 离线手动放置模型与运行库

如果网络环境无法稳定拉取 GitHub Releases（`llama.cpp` 运行库）或 Hugging Face 模型，可用外部下载工具下载后直接放入 `models/` 对应目录，程序会自动识别并跳过下载：

```text
models/
├── tencent-Hy-MT3-7B-GGUF/
│   └── Hy-MT3-7B-Q4_K_M.gguf
├── jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF/
│   ├── MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf
│   └── mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf
└── runtime/
    └── llama-cpp/
        ├── llama-server.exe
        └── 对应后端（CUDA / Vulkan）的全部 DLL 文件
```

> NVIDIA CUDA 用户需同时下载并解压同版本（`b12977`）的 `llama-b12977-bin-win-cuda-13.5-x64.zip` 与 `cudart-llama-bin-win-cuda-13.5-x64.zip` 到 `models/runtime/llama-cpp/`；AMD / Intel Arc / 旧款 N 卡用户解压 `llama-b12977-bin-win-vulkan-x64.zip` 即可。

### 在线升级

发布版支持在线一键升级（源码 Git 目录默认不覆盖更新，请直接使用 `git pull`）：

- **自动检测**：启动时默认后台查询 GitHub 最新正式版（忽略草稿与预发布版本）。可在右上角版本号弹窗关闭「启动时自动检测新版本」，或在 `config/config.json` 中设置 `"JAV_SUB_DISABLE_UPDATE_CHECK": "1"`。
- **轻量更新**：点击升级或运行 `jav-sub-cli.cmd --update` 时，若本机 `bin/`（FFmpeg 组件）SHA-256 与新版 `release-manifest.json` 一致，会自动仅下载不含 `bin/` 的 `jav-sub-update.zip`（约 10 MB，支持跨任意版本直接升级）；组件缺失、变更或轻量包不可用时自动回退下载完整 `jav-sub-windows-x64.zip`。
- **保留数据**：升级过程会自动校验安装包与文件清单，覆盖更新程序文件后自动重启，完整保留 `.venv`、`.python/`、`models/`、`config/`、`outputs/` 与 `cache/`。

### 语音识别模型可选更新

- 程序内置推荐的 MOSS 主模型与音频投影（`mmproj`）校验信息，并在右上角版本号弹窗提供 **检查模型更新** 入口。本机已有默认权重且未关闭「启动时自动检测新版本」时，启动后也会在后台静默检查 Hugging Face 最新配对权重（仅提示，不自动下载）。
- 本机已有完整旧权重时可直接继续使用，不会强制重下；若选择更新，程序会固定同一 Hugging Face 提交仅下载发生变化的文件，校验通过后统一切换（非内置校验的远端新版在切换前会先验证本地推理运行库兼容性）。
- 若在 `config/config.json` 中自定义了 `ASR_MODEL_REPO`、模型文件名或显式本地路径，将自动跳过默认模型更新提示。

## API 翻译

API 翻译使用标准 OpenAI 兼容 Chat Completions 协议（`/chat/completions`），请求仅发送协议必填字段 `model` 与 `messages`，温度、输出上限等其余参数均由服务商按模型默认策略处理，以兼容各类官方及第三方兼容端点。

### 常见服务配置

| 服务 | Base URL 示例 | 模型名示例 |
| --- | --- | --- |
| OpenRouter（默认） | `https://openrouter.ai/api/v1` | `deepseek/deepseek-v4.1-flash-1214` |
| DeepSeek 官方 | `https://api.deepseek.com` | `deepseek-flash` |
| OpenAI 官方 | `https://api.openai.com/v1` | `gpt-6-luna` |

切换服务商时，先填写 API Key 与 Base URL，再点击模型旁的 **获取** 重新选择模型并保存。Base URL 包含路径段（如 `/v1`、`/api/v3`、`/api/paas/v4`、`/v1beta/openai`）时直接追加 `/chat/completions`，仅填写域名时自动补全 `/v1/chat/completions`。

### 翻译分批与复译

API 翻译与本地翻译均按批处理，遇到空译文、原文回显、假名残留或术语漏用时会自动触发局部复译。API 默认每批 200 条（6000 字上限，JSON 批量输出，遇截断或格式异常自动拆批重试）；本地翻译采用 Hy-MT3 官方分隔符小批协议（默认每批 12 条 / 1200 字上限，遇到超过 15 秒的静默场景切换自动断批），遇到分隔符数量不匹配或局部复译时自动退回官方原生单句上下文模板。

## 本地翻译

默认使用本地翻译后端（`TRANSLATION_BACKEND=llamacpp`，搭配 `Hy-MT3-7B Q4`）：

- **共享推理运行库**：MOSS 语音识别与本地翻译共用 `./models/runtime/llama-cpp/` 下的官方 Windows x64 `llama.cpp`（`b12977`）运行库；缺失时按显卡自动下载——NVIDIA 显卡使用 CUDA 13.5 及配套 `cudart` DLL（约 630 MB），AMD 与 Intel Arc 显卡使用 Vulkan 运行库（约 37 MB）。
- **自适应显存**：首次本地翻译自动下载 `Hy-MT3-7B-Q4_K_M.gguf`（约 4.8 GB）。`LOCAL_TRANSLATION_CTX_SIZE` 与 `LOCAL_TRANSLATION_PARALLEL` 默认为 `auto`，启动时按模型 GGUF 几何参数与空闲显存自动推算并发槽数（每槽默认 `2048` 上下文、单句模式为 `1024`，8 GB 显卡常用 `4–5` 槽，12 GB+ 自动扩展至自动上限 `8` 槽），也可在 `config/config.json` 填写整数覆盖（手动上限 `16` 槽）。
- **后端选择与离线覆盖**：`GPU_BACKEND` 默认为 `auto`（优先使用支持 CUDA 13 的 NVIDIA 显卡；不支持 CUDA 13 的旧款 N 卡如 GTX 10 系列，以及无 N 卡时的 AMD / Intel Arc 独立显卡均自动回退至 Vulkan 后端），必要时可在 `config/config.json` 中手动设为 `cuda` 或 `vulkan`。如需手动提供共享运行库或权重，可将对应后端的官方 Windows x64 运行库解压到 `./models/runtime/llama-cpp/`（`LLAMACPP_SERVER_PATH` 仅用于指定外部本地翻译 `llama-server`，语音识别仍使用受管 GGML 运行库），并通过 `LOCAL_TRANSLATION_GGUF_PATH`（或 `LOCAL_TRANSLATION_MODEL_REPO` / `LOCAL_TRANSLATION_MODEL_FILE`）指定本地 GGUF 翻译模型。

## 翻译风格与词表

以下设置对 **本地翻译** 与 **API 翻译** 均生效。在控制台 **翻译设置** 中可直接切换 `默认` / `色气` / `自定义` 风格，点击 **微调** 可调整对应项（持久化到 `config/config.json`）：

- `TRANSLATION_STYLE`：自定义翻译风格提示词（最多 400 字，留空走默认忠实口语）；仅用于设定语气与口吻，勿写删句、合并或改格式要求。
- `TRANSLATION_TERM_MALE` / `TRANSLATION_TERM_FEMALE`：中文目标语言下的默认部位译词（默认 `肉棒` / `小穴`，最多 16 字）；自动覆盖常见平/片假名变体，留空则由模型按原文自译。
- `TRANSLATION_CUSTOM_GLOSSARY`：自定义术语表，每行 `日文-译文`（也支持 `词1/词2-译文` 同义词合并写法），优先级高于默认部位译词。

## 显卡与取消

### 显卡不可用或显存不足

语音识别与本地翻译优先使用 NVIDIA CUDA 13 加速（Turing / RTX 20 / GTX 16 及以上，计算能力 ≥ 7.5）；不支持 CUDA 13 的旧款 NVIDIA 独立显卡（如 GTX 10 系列，计算能力 < 7.5，实验性）、AMD 独立显卡（请使用较新 AMD Adrenalin 驱动）及 Intel Arc 独立显卡（请使用较新 Intel Graphics 驱动）均自动使用 Vulkan 后端，不支持核显或 CPU 回退。支持 **6 GB 及以上**独立显卡（`GPU_MIN_PHYSICAL_VRAM_MB` 默认 `5120`，如需进一步放宽可设为更低值或 `0` 关闭门槛）；6 GB 显卡建议使用仅日文模式或 API 翻译，本地 7B 翻译（`Hy-MT3-7B Q4`）推荐 **8 GB 及以上**显存（界面会提示本地翻译显存建议但不拦截）。如需在不下载模型的情况下单独验证运行库与显卡驱动自检，可执行 `.\jav-sub-cli.cmd models prepare --runtime-only`（支持 `--set GPU_BACKEND=vulkan --json`）。

### 多显卡并行调度

机器装有多张符合显存门槛（默认 ≥ 6 GB）的同后端独立显卡（如双 Intel Arc A770 或双 NVIDIA 独显）时，桌面端队列与 CLI 批处理均默认启用**任务级多卡并行**：全队共享统一 FIFO 队列，每张空闲显卡按队首顺序自动领取并独立执行一个完整任务（各自拥有独立的识别进程、本地翻译实例与显存调度，不跨卡拆模型）；单卡机器保持原样单路执行。

- `GPU_MAX_WORKERS`：多卡并行任务数上限（默认 `auto`，按检测到的合资格独立显卡数量自动启用；可在 `config/config.json` 或 CLI `--set` 中设为 `1`–`8`，设为 `1` 可随时限制为单卡运行）。

### 语音识别与自定义模型

长视频会自动在低能量停顿处按默认 180 秒目标上限分块识别（尾段过短时最多顺延 15% 合并，避免切出极短碎片），并结合原文句末与停顿边界整理字幕时间轴。常用高级配置项可在 `config/config.json` 中设置：

- `ASR_MODEL_REPO` / `ASR_MODEL_FILE` / `ASR_MMPROJ_FILE`：切换默认语音识别仓库或文件名（例如切换为原版 MOSS 等兼容 GGUF 模型）。
- `ASR_GGUF_PATH` / `ASR_MMPROJ_PATH`：直接指定本地 GGUF 主模型与音频投影文件路径。
- `ASR_PARALLEL`：语音识别并发槽位数（默认 `auto`，按显卡类型与可用显存自动选择多路 F16 共享 KV 池并发，8 GB NVIDIA 显卡通常自动启用 4 路、12–16 GB 自动扩展至 6 路、24 GB+ 自动扩展至 8 路，并按每块最坏上下文预算动态准入与补位）；也可在 `config/config.json` 或 CLI `--set` 中手动指定 `1`–`8`（设为 `1` 可切回单路串行便于兼容性排查）。
- `ASR_DEGRADED_TOLERANCE`：语音识别未恢复异常空段的容错档位（默认 `auto`）。`auto` 允许单任务累计不超过全片 `5%` 且上限 `300` 秒的未恢复空段；若影片包含大量连续非对白片段，可在 `config/config.json` 或 CLI `--set` 中设为 `relaxed`（放宽至全片 `20%` 且上限 `360` 秒）；若优先保证完整对白不允许任何未恢复空段，可设为 `strict`（`0% / 0` 秒）。所有档位均自动豁免高置信纯背景音/纯发声循环、禁止将异常分块写入缓存，并在存在未恢复异常且全片无有效字幕时中止报错。任务完成后若仍存在未恢复区间，Web 控制台会在该任务卡片上显示降级徽标，点开可查看区间时间轴并一键复制清单（正常任务不显示徽标）。
- `ASR_SOURCE_LANG`：指定源视频语音语言（如 `en`、`ru`、`ko`、`auto`，留空默认按日语优化），同步控制多音轨匹配、ASR 提示词与翻译提示词；也可在命令行通过 `--source-lang` 单次覆盖。
- `ASR_HOTWORDS`：补充人名、专有名词等识别热词。
- `AUDIO_PREFETCH_CONCURRENCY`：批量队列与 CLI 批处理的后台音频预提取并发数（默认 `auto`）。`auto` 模式下检测到 UNC / 映射网络盘，或本轮实测某来源提取明显较慢时自动开启单路预取，使后续任务的音频提取与当前任务的 GPU 推理重叠，本地快盘默认关闭；设为 `0` 完全关闭；若使用支持多连接叠加带宽的云盘或高速存储，可在 `config/config.json` 或 CLI `--set` 中手动设为 `1`–`3`（严格限制并发提取与待消费临时音频总数，并额外保留至少 2 GiB 磁盘余量）。
- `SUBTITLE_FILTER_VOCALISATIONS`：设为 `"1"` 开启纯喘息 / 语气词过滤（默认 `"0"` 关闭，也可在控制台左侧 **翻译设置** 中直接切换）；在分句后、翻译与排版前生效，保留独立回答、问句及正常对白，规则阈值位于 `src/subtitles/vocalisation.py` 顶部常量。
- `SUBTITLE_STRIP_PUNCTUATION`：设为 `"1"` 开启导出 SRT 时去除标点符号并以空格替代（默认 `"0"` 关闭，也可在控制台左侧 **翻译设置** 中直接切换）；仅作用于导出排版，保留内部归档原文，切换后可直接对已完成任务执行 **重新导出** 即时生效。
- `SUBTITLE_WRAP_LINES`：控制导出 SRT 时是否按长度自动将较长字幕拆分为两行（默认 `"1"` 开启，设为 `"0"` 关闭后长字幕保持单行，仍保留双语上下行与双人对话换行，也可在控制台左侧 **翻译设置** 中直接切换）；仅作用于导出与 MKV 封装排版，保留内部归档原文，切换后可直接 **重新导出** 即时生效。

### 取消任务与 GPU 释放

点击任务卡 **取消** 后，任务会进入「停止中」并在当前阶段安全退出后变为「已取消」。语音识别与本地翻译互斥使用 GPU：连续识别时会复用已驻留模型，切换到本地翻译前会自动释放识别显存；本地翻译完成后会自动卸载 `llama-server` 释放显存。若子进程异常残留，任务列表顶部会提示并提供 **重新检查** 与 **重试清理**。

## 结果与恢复

### 导出失败恢复

任务完成后，程序会先将 SRT、双语 JSON 与任务日志归档至 `outputs/<job_id>/`，再写出到所选输出目录。若目标目录因权限不足或磁盘满导致导出失败，排除问题后在任务卡点击 **重试导出** 即可直接写出，无需重新识别和翻译。

### 命令行与本地接口

除桌面窗口外，`jav-sub` 也提供无头命令行（`run` / `doctor` / `config` / `jobs` / `models` / `storage`，均支持 `--json`）、无窗口本地服务（`--no-window`）以及本地 HTTP + SSE 接口：

```powershell
# 命令行生成字幕（支持目录递归、单次参数覆盖与 --dry-run 预演）
.\jav-sub-cli.cmd run sample-a.mp4 --mode bilingual --on-exists skip --json

# 读取已完成任务的结构化双语字幕或查看全部配置项 Schema
.\jav-sub-cli.cmd jobs subtitles <job_id> --json
.\jav-sub-cli.cmd config schema --json

# 仅启动本地 HTTP + SSE 服务（不打开桌面窗口）
.\jav-sub-cli.cmd --no-window
```

完整的 CLI 参数、退出码、HTTP 端点、SSE 事件断线对账方式、结构化双语字幕读取接口（`GET /api/jobs/{job_id}/subtitles`）与 Python 示例，详见 [本地自动化与 API 对接](API.md)。

### 存储与清理

点击控制台右上角 **存储与清理** 图标（或命令行运行 `storage summary` / `storage clean --yes`）可按分类查看空间占用并执行二次确认清理：

- **推荐清理（默认勾选）**：包含 `v1.0.x` 与早期旧格式识别缓存、已完成任务的临时文件与历史 `cache/uv/` 安装缓存（自动保留待重启升级文件与未结束/失败任务音频），以及 7 天前的 `.log` 历史日志。
- **其他可清理内容（默认折叠、不勾选）**：包含现役识别缓存（`cache/asr/chunks.db` 与未迁移的旧分块 JSON）、翻译缓存（`cache/llm/`）、失败任务保留的提取音频与升级备份（`tmp/upgrade-leftovers/`）、经清单校验的正式任务归档（`outputs/`，含陌生文件的目录自动跳过，不影响已导出 `.srt`；清理后对应历史任务卡的 **`···` 重新导出 / 重新翻译** 入口将提示归档已清理），以及可逐项勾选的 **未使用的模型权重**（以当前 `config/config.json` 实际配置的现役 ASR 与翻译模型为准，自动保护当前配置模型及分片 GGUF、含陌生文件的目录与 `models/` 下自定义平铺目录，并将 `models/asr-managed/` 与 `models/hub/` 中未在配置中启用的旧版本、已切换掉的其他仓库或同仓库旧量化权重文件纳入可选清理；配置或清单损坏时自动禁清）。
- **并发与暂停规则**：存在运行中或排队中的任务、正在归档重导出、正在执行软件/模型更新，或同目录开着其他程序窗口时禁止清理（清理期间持有跨进程维护锁，同步阻止命令行修改配置）；全部任务处于「已暂停」状态时允许清理，并自动保护暂停任务的音频、重译依赖的源归档与待重试导出归档。

### 目录用途与清理

| 位置 | 内容 | 说明 |
| --- | --- | --- |
| 所选输出目录 | 导出的 `.srt`（仅日文为 `.ja.srt`） | 留空时保存在视频同目录，不受存储清理影响 |
| `config/config.json` | 持久化设置（API Key、代理、高级参数） | 升级保留，请勿公开分享 |
| `logs/` | 进程日志（`app-<PID>.log`）、识别/翻译子进程日志（`asr-worker-*.log`、`llamacpp_server*.log`）与单任务日志（`logs/jobs/<job_id>/*.run.log`） | 排查报错时查看；可在「存储与清理」中按 7 天前清理 `.log` 文件 |
| `outputs/` | 历史任务归档（SRT、`.bilingual.json`、`.run.log`） | 删除任务卡不删归档，可通过「存储与清理」按清单安全清理 |
| `cache/` | 任务状态库（`cache/web/state.db`）、单文件语音识别缓存（`cache/asr/chunks.db`，自动 LRU 上限 50,000 条 / 512 MB）与翻译缓存（`cache/llm/`） | 升级保留，用于中断续跑与复译复用；旧版 `v1.1.x` 识别 JSON 命中后会自动迁入 SQLite；发布版同步依赖不再沉淀 `cache/uv/` |
| `models/` | 受管模型权重（`asr-managed/`、`hub/`）与推理运行库（`runtime/llama-cpp/`） | 升级保留，详见 [模型目录说明](../models/README.md) |
| `tmp/` | 临时工作目录（提取音频、分块、升级暂存） | 成功任务自动清理，失败保留音频便于重试；超过约 32 小时的超长视频会自动改用原始 PCM16 提取（安全上限 16 GiB），请确保临时目录所在磁盘留足对应空间；可通过「存储与清理」释放残留 |

## 配置校验

`config/config.json` 使用标准 JSON 对象格式，未填写项使用默认值；同名进程环境变量优先于 `config/config.json`（其中进程环境变量 `API_KEY` / `OPENAI_API_KEY` 仅绑定到同环境声明的 `OPENAI_COMPATIBILITY_BASE_URL` 或默认端点来源，不会跨源发送给 `config/config.json` 中切换后的其他服务商地址）。若配置文件格式损坏，界面日志与 `doctor` 会明确提示错误，保存设置时不会覆盖损坏的原文件；数值越界或文本超长会自动修正并在日志中提示。保存设置时会自动清理已废弃的旧配置键，并拒绝写入未知配置项。

## 从源码运行

从源码运行需要 Git、`uv`、满足 `pyproject.toml` 要求的 Python（`>= 3.14, < 3.16`），以及 `PATH` 中可用的 `ffmpeg` 与 `ffprobe`：

```powershell
winget install --id Gyan.FFmpeg --exact

git clone https://github.com/jaykwok/jav-sub.git
cd jav-sub

$env:PYTHONIOENCODING = "utf-8"
uv venv
uv sync
uv run --no-sync python launcher.py
```

无头命令行模式可直接运行 `uv run --no-sync python launcher.py doctor` 或 `uv run --no-sync python launcher.py run sample-a.mp4`；完整任务管理（含 `jobs retry --mode`、`jobs retry --failed` 等参数）见 [API 文档](API.md#jobs查询任务读取结构化字幕重导出重试与删除)。

## 反馈问题

请在 [GitHub Issues](https://github.com/jaykwok/jav-sub/issues) 提交反馈，说明所用模式与复现步骤，并附上 `logs/jobs/` 中对应的 `.run.log`，或 `logs/` 下的 `app-<PID>.log`、`asr-worker-*.log`、`llamacpp_server*.log` 报错片段。

> 提交反馈时请勿附带 API Key 或 `config/config.json`。
