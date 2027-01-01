jav-sub 安装与使用
====================

双击 jav-sub.exe 启动程序。首次运行会自动测速并询问是否开启国内镜像加速（输入 m）
或配置本地代理（输入 y，自动保存到 config\config.json），随后自动装好运行环境
（约 75 MB）并打开主窗口；中断后重新双击可续装。也可在控制台左侧「网络设置」随时开关。

所需模型与本地推理运行库均按需自动下载到 models\（升级时全部保留）：
* 推理运行库（llama.cpp）：NVIDIA 约 630 MB（CUDA），AMD / Intel Arc / 旧款 N 卡约 37 MB（Vulkan）
* 语音识别模型（MOSS-Transcribe-Diarize BF16）：约 1.8 GB
* 本地翻译模型（Hy-MT3-7B Q4）：约 4.8 GB

批量任务支持顶部「全部暂停 / 全部开始」与插队「下一个」，完成后可点任务卡「···」
重新导出、跳过识别重新翻译或无损封装 MKV 软字幕；长期使用可点右上角「存储与清理」
图标一键释放旧缓存与日志。

升级到新版本
------------

推荐方式（在线一键升级）：
等待运行中任务完成或先点击「全部暂停」后，点击右上角高亮版本号中的「立即升级」（暂停队列升级重启后保留），
或在程序目录 PowerShell 运行：

  jav-sub-cli.cmd --update

手动覆盖方式（离线备用）：
1. 关闭程序窗口。
2. 打开新版压缩包，进入里面的 jav-sub 文件夹，全选内容复制到旧目录并替换同名文件。
3. 双击 jav-sub.exe（勿把 jav-sub 文件夹整层嵌套放进旧目录）。

升级自动保留 .venv、.python\、models\、config\、outputs\、cache\ 与已导出字幕；
已下载的旧版语音模型可继续使用，有新权重时界面会提示按需更新。

打不开时怎么办
--------------

直接双击同目录的 jav-sub-cli.cmd 自动自检修复，或在 PowerShell 运行：

  jav-sub-cli.cmd --doctor

若提示缺少 Microsoft Edge WebView2 运行时，可在微软官网下载安装：
https://developer.microsoft.com/en-us/microsoft-edge/webview2/

需要注意
--------

* 请解压到普通可写目录并预留约 10 GB 空间，勿放在 C:\Program Files。
* 需要 >= 6 GB 显存的独立显卡（本地 7B 翻译推荐 >= 8 GB；NVIDIA Turing 及以上支持 CUDA 13；旧款 N 卡、AMD 与 Intel Arc 走 Vulkan）。
* 反馈问题时请附 logs\jobs\ 下对应的 .run.log，或 logs\ 下的 app-<PID>.log、
  asr-worker-*.log / llamacpp_server*.log 片段，请勿附带 API Key 或 config\config.json。

常用命令行参数
--------------

  jav-sub-cli.cmd                                 双击运行环境自检与修复
  jav-sub-cli.cmd --update                        检查并在线覆盖升级到最新稳定版
  jav-sub-cli.cmd --doctor                        环境自检与依赖修复
  jav-sub-cli.cmd --keep-console                  打开窗口后保留控制台
  jav-sub-cli.cmd --no-window                     仅启动本地 HTTP + SSE 服务（不打开窗口）
  jav-sub-cli.cmd --proxy http://127.0.0.1:7890   指定代理启动
  jav-sub-cli.cmd --cn-mirror                     开启国内镜像加速并保存配置
  jav-sub-cli.cmd --yes                           自动确认交互提示
  jav-sub-cli.cmd --reinstall                     重新安装 .venv 运行环境
  jav-sub-cli.cmd --install-only                  仅完成安装/自检/升级后退出
  jav-sub-cli.cmd run sample-a.mp4 --json         无头命令行生成字幕并输出 JSONL（支持 --no-wrap-lines / --set GPU_MAX_WORKERS / ASR_DEGRADED_TOLERANCE）
  jav-sub-cli.cmd jobs list --json                查看任务（另支持 show/subtitles/reexport/mux/retranslate/retry [--mode|--failed]/delete）
  jav-sub-cli.cmd models status --json            查看模型状态（另支持 prepare/list-api/check/update）
  jav-sub-cli.cmd models prepare --runtime-only   仅准备并自检本地推理运行库（不下载模型）
  jav-sub-cli.cmd storage summary --json          扫描存储占用（清理需 storage clean ... --yes）
  jav-sub-cli.cmd config schema --json            查询全部配置项（另支持 show/validate/set/reset/test-proxy）
