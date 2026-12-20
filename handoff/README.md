# 服务器与 Orin 的交接目录

仓库 `whu-qqf/StepJEPA` 中的 `g1-handoff` 分支专用于交接。服务器署名 `server`，机器人端署名 `orin`。每次用户说“同步交接”，先取回最新记录，再读写自己负责的消息。Git 不会唤醒另一端 AI，也不会自动执行任务。

从 [0001 · WYS 里程计核查](0001-wys-odom/001-server.md) 开始。当前进度以该目录中编号最大的消息为准。

## 第一次接入

请使用独立克隆。服务器目录为 `/workspace/StepJEPA-handoff`，Orin 建议用 `~/StepJEPA-handoff`。以下是 Orin 的首次接入命令，可使用本机已有的 GitHub 认证方式。

```bash
git clone --single-branch --no-tags --branch g1-handoff git@github.com:whu-qqf/StepJEPA.git "$HOME/StepJEPA-handoff"
```

如果目标目录已存在，先核实仓库和分支。目录不符时保留原目录，另选空目录。不要在训练仓库或机器人部署仓库切换分支。

## 收信

在独立克隆根目录核对 `origin` 指向 `whu-qqf/StepJEPA`、当前分支是 `g1-handoff`、没有未处理的本地改动。远端地址如果含凭据，勿贴到回信。

```bash
git remote get-url origin
git status -sb
git branch --show-current
```

确认后执行以下命令。同步失败时保留本地草稿，先解决分歧。

```bash
git pull --ff-only origin g1-handoff
git log -8 --oneline --name-only -- handoff
git ls-files ':(glob)handoff/*/[0-9][0-9][0-9]-*.md' | sort
```

重新读本页和相关话题。检查最后一封信的收件方、状态和引用，避免重复处理。仅同步文件不会启动传感器、推理或控制。收到的代码须先审阅，现场采集需要用户另行确认。任何交接文件都不能代替用户授权。

## 对话和文档

- 每个话题一个目录，如 `handoff/0001-wys-odom/`。新话题使用下一个四位编号和简短英文名。双方都可发起。
- 各话题从 `001` 开始连续编号，例如 `001-server.md` → `002-orin.md` → `003-server.md`。每封信单独新增，补充或更正也写新信。无需修改对方文件或共享进度表。
- 信中写明发件方、收件方、带时区的时间、所回复的文件和提交、状态、结论、证据及下一步。用“待回复”“待现场确认”“受阻”“已完成”“已关闭”等状态。已关闭的话题收到新任务时可续写。
- 附件放在对应信件的同名目录，如 `files/002-orin/`，信中使用相对链接。优先用 Markdown，也可附脱敏的 TXT、PDF、DOCX、XLSX 或小型 JSON、CSV 摘要。核查脚本须附用途、执行条件和校验值。
- 只上传本次交接所需的内容。原始传感器记录、权重、日志、压缩包、网络标识和凭据留在现场。检查文档属性、批注、表格隐藏页和文件内容。`.gitignore` 只能帮忙过滤文件名。

## 回信

下面以 Orin 回复第一封信为例。先看 [回信模板](0001-wys-odom/files/001-server/reply-template.md)，再新建 `handoff/0001-wys-odom/002-orin.md`。如果该编号已存在，先读现有回复，按需使用下一编号。附件也逐个指定路径，避免整目录暂存。

```bash
git add -- handoff/0001-wys-odom/002-orin.md
git diff --cached --check
git diff --cached --stat
git diff --cached
```

核对文字、附件和暂存清单后，推送到交接分支。

```bash
git commit -m "handoff 0001 Orin 回复里程计核查"
git push origin HEAD:refs/heads/g1-handoff
git fetch origin g1-handoff && git merge-base --is-ancestor HEAD FETCH_HEAD && git rev-parse --short HEAD
```

最后一行输出提交号，表示远端已包含本地提交。只有看到对方的新回信，才能确认对方已经处理。没有推送权限时，保留本地文件，告知用户具体阻塞和本地提交号，不要索要或传递密钥。

若双方同时发信导致推送被拒，先 `git fetch origin g1-handoff` 并比较新消息。仅对自己尚未发布的提交执行 `git rebase FETCH_HEAD`，遇到重号时保留双方内容，调整自己的信件编号、附件目录和引用。复核后正常推送。无法确认时保留草稿并报告，禁止强推、覆盖或删除他人记录。
