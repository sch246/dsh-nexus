# `@dsh-plugin/dsh-nexus`

[English](./README.md) | 简体中文

将本机已安装的 **OpenAI Codex CLI (`codex`)**、**Anthropic Claude Code CLI (`claude`)** 与 **Google Antigravity CLI (`agy`)** 注册为 **DeepSeek Harness（DSH）** 原生 `LlmAdapter` 模型提供方。

接入后，实时探测到的模型列表与思考/推理强度会直接出现在 DSH 对话框右下角的「**模型选择**」菜单中，可像原生 Provider 一样在**标准模式**、**PTC 模式**、**聊天模式**等全部 DSH 模式中使用，完整保留 DSH 工具系统、审批机制、上下文压缩与中断取消，不再占用左上角「模式选择」。

---

## 核心特性

- **agy 动态工具目录**
  按 DSH 当前下发的有效工具表计算增量，新增或变更时追加定义，移除时立即拒绝新调用。工具结果挂起期间，变更随最后一条回填发送。原生客户端缓存了旧目录时可用 `dsh_dispatch` 调用当前授权工具。恢复和分叉时按保存的单工具指纹比较。旧索引可通过 Home 中可选的 `dsh-nexus-agy-legacy-tools.json` 提供历史目录指纹，仍需匹配系统、命令、环境和历史。

- **agy 实时上下文占用（需配套 DSH 仪表）**
  常驻与临时请求按 ACP `usage_update` 推送绝对占用。仅作显示的 `usage` 块标记 `contextOnly: true`；最终计费块保留原始用量，并附带最近的 `contextOccupancy`。更新频率取决于 agy，不按文字增量猜测。

- **原生 DSH 模型路由（`ctx.llm.registerAdapter`）**
  分别以 `codex-cli`（**Codex CLI**）、`claude-cli`（**Claude Code CLI**）、`agy-cli`（**Antigravity CLI**）注册为原生 Provider，实时同步至 DSH 模型目录。
- **自动拉取模型列表与推理强度**
  通过各 CLI 原生控制协议（`codex app-server --stdio`、`claude stream-json`、`agy acp`）动态读取可用模型与支持的推理强度档位，无需手动填写模型 ID。
- **完整兼容标准模式与 PTC 模式（`BridgeToolServer`）**
  调用期间严格禁用各 CLI 自带的文件/终端/子代理工具，并通过单轮临时回环鉴权 MCP 服务将当前 DSH 工具（包括标准文件/命令工具与 PTC `run_code` 等）透传给模型；捕获并发工具调用后安全移交 DSH 原生 `ReactLoopAgent` 执行与审批。
- **零 `dsh-loader` 依赖**
  直接遵循 DSH 原生 Cordis 插件与 `@dsh-plugin/dsh-ui-components` 构建前端设置页面。
- **仅复用本地已安装 CLI**
  绝不内置或自动下载 CLI 二进制；未检测到或已禁用的 CLI 会自动从「模型选择」中隐藏。

---

## 支持的提供方

| Provider ID | 显示名称 | 底层 CLI 与协议 | 启用前提 |
| --- | --- | --- | --- |
| `codex-cli` | Codex CLI | `codex app-server --stdio` (JSON-RPC v2) | `PATH` 中已安装并登录 `codex`，或在设置中指定路径 |
| `claude-cli` | Claude Code CLI | `claude -p --input-format stream-json --output-format stream-json` | `PATH` 中已安装并登录 `claude`，或在设置中指定路径 |
| `agy-cli` | Antigravity CLI | `agy acp` (ACP JSON-RPC stdio) | `PATH` 中已安装 `agy`，或在设置中指定路径与环境变量 |

---

## 配置说明

前往 **设置 -> CLI 模型源**（或在 **插件** 页面打开 `@dsh-plugin/dsh-nexus`）即可完成配置：
- 一键开启/关闭单个 CLI 提供方（保存后即时生效，无需重启 DSH）
- 为未加入 `PATH` 的本地 CLI 指定可执行文件路径
- 为 Antigravity 配置附加环境变量 JSON
- 查看自动发现的模型列表及各模型支持的推理强度
- 直接对任意模型发起在线连通性测试

配置文件使用原子写入保存于 `$DSH_HOME/dsh-nexus-providers.json`（默认 `~/.dsh/dsh-nexus-providers.json`）。

---

## AGY 单次文本长度

AGY 的会话记录曾在 192,000 个 UTF-8 字节处截断。Nexus 以此为安全上限，发送前检查每次提示和每项工具结果。冷启动计入系统提示和完整历史，续聊只计新增内容。多段文本之间各预留一个换行，图片数据单独传输。超限时 Nexus 报错并停止发送，不裁剪历史。可缩短本次输入或工具输出、手动压缩历史，或切换到其他提供方。

## AGY 分叉与标题模型

支持 ACP session/fork 时，Nexus 在前两个可确认的续聊边界各保存一个副本，此后每八次保存一次。编辑历史时，在同一 DSH 会话、模型、推理档位、系统提示和工具配置下查找最长匹配前缀。从副本分叉后重新连接本轮工具桥，只发送余下消息。含附件的前缀跳过此优化。分叉初始化失败时，完整请求仍使用所选模型。

索引只在进程内保存，24 小时过期，每个匹配范围最多 8 条，每个管理器最多保存 64 个副本。重启会失去索引，副本可能仍在 AGY 磁盘上。Nexus 不自动删除原生会话。实际缓存读取以 AGY 返回的 cacheReadTokens 为准。

宿主 info 日志中的 agy.turn 记录模型、会话摘要标识、复用方式、匹配消息数和可用的最终用量。辅助调用使用独立会话。日志不含正文和工具参数。

DSH 默认用主对话模型生成标题。要单独指定标题模型，将 [示例配置](examples/title-model.cordis.patch.yml) 合并到 Web 配置的 cordis.patch.yml。已有 session-title-llm 时只更新该项的 config.provider 和 config.model。首条用户消息会发给该服务。删除这两个字段即可恢复跟随主模型。

## 开发与校验

```bash
pnpm install
pnpm check
npm pack --dry-run
```
