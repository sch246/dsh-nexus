# `@dsh-plugin/dsh-nexus`

English | [简体中文](./README.zh_CN.md)

Register locally installed **OpenAI Codex CLI (`codex`)**, **Anthropic Claude Code CLI (`claude`)**, and **Google Antigravity CLI (`agy`)** as first-class **DeepSeek Harness (DSH)** `LlmAdapter` model providers.

Once enabled, their live-discovered models and reasoning effort levels appear directly inside DSH's native bottom-right **Model Selector**, working seamlessly across **Standard Mode**, **PTC Mode**, **Chat Mode**, and every DSH built-in tool, permission flow, compaction pass, and cancellation — with zero conflict with DSH's top-left **Mode Selector**.

---

## Highlights

- **Live agy context occupancy (requires the matching DSH meter)**
  Persistent and ephemeral prompts forward absolute ACP `usage_update` readings. Display-only `usage` chunks carry `contextOnly: true`; the final billing chunk retains its original totals alongside the latest `contextOccupancy`. Updates follow agy notifications, not text estimates.

- **Native DSH Provider Architecture (`ctx.llm.registerAdapter`)**
  Exposes `codex-cli` (**Codex CLI**), `claude-cli` (**Claude Code CLI**), and `agy-cli` (**Antigravity CLI**) alongside native DSH providers.
- **Live Model & Reasoning Effort Discovery**
  Queries real models and supported reasoning/thinking levels directly from each CLI's native protocol (`codex app-server --stdio`, `claude stream-json`, `agy acp`) — no manual model ID typing required.
- **Full Compatibility with DSH Standard & PTC Modes (`BridgeToolServer`)**
  All CLI built-in file/shell/subagent tools are locked out; DSH's active tool schemas (such as `read`, `write`, `bash`, `run_code`) are bridged per turn over an ephemeral, bearer-token-authenticated loopback MCP server. Tool calls are captured (including parallel tool-call batches) and handed cleanly back to DSH's native `ReactLoopAgent` and approval system.
- **Zero `dsh-loader` Dependency**
  Standalone native Cordis bundle for DSH `>= 0.2.3-alpha.0`, with Settings UI built directly using `@dsh-plugin/dsh-ui-components`.
- **Strictly Reuses User-Installed CLIs**
  Never bundles or auto-downloads external CLIs. Missing or disabled CLIs are cleanly excluded from DSH's model selector.

---

## Supported Providers

| Provider ID | Display Name | Underlying CLI & Protocol | Availability Policy |
| --- | --- | --- | --- |
| `codex-cli` | Codex CLI | `codex app-server --stdio` (JSON-RPC v2) | Local `codex` on `PATH` or configured `binPath` |
| `claude-cli` | Claude Code CLI | `claude -p --input-format stream-json --output-format stream-json` | Local `claude` on `PATH` or configured `binPath` |
| `agy-cli` | Antigravity CLI | `agy acp` (ACP JSON-RPC stdio) | Local `agy` on `PATH` or configured `binPath` + optional `envJson` |

---

## Configuration

Open **Settings -> CLI Providers** (or open `@dsh-plugin/dsh-nexus` on the **Plugins** page) to:
- Toggle any CLI provider on/off (updates DSH's model selector live without restarting)
- Set explicit executable paths when CLIs are installed outside `PATH`
- Supply optional extra environment variables (`envJson`) for Antigravity
- Inspect live-discovered models and supported reasoning levels
- Run an inline connectivity smoke test against any discovered model

Configuration persists atomically at `$DSH_HOME/dsh-nexus-providers.json` (defaulting to `~/.dsh/dsh-nexus-providers.json`).

---

## AGY text limit

AGY transcripts have shown truncation at 192,000 UTF-8 bytes. Nexus uses this as a safety limit for each prompt and each tool result. A cold start includes the system instructions and replayed history. A continuation counts only the new input. Nexus reserves one newline between text blocks and excludes binary image data. If the text exceeds the limit, Nexus stops before sending it and leaves the history intact. Shorten the input or tool output, compact the history manually, or switch providers.

## Development

```bash
pnpm install
pnpm check
npm pack --dry-run
```
