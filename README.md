# ask

Fast, local-first AI terminal assistant powered by [Ollama](https://ollama.com), with live web search, webpage extraction, tool calling, piped stdin/file context, an interactive REPL, and VRAM management.

`ask` is built for a clean terminal workflow: the model's answer goes to **stdout**, while status updates, tool traces, thinking output, warnings, and performance metrics go to **stderr**. That means you can safely pipe answers into files, clipboards, and other tools.

```powershell
ask "write a PowerShell one-liner to find files over 100MB" | Set-Clipboard
git diff | ask "write a crisp conventional commit message"
```

## Features

- **Local-first by default** — talks directly to Ollama's native `/api/chat` NDJSON streaming endpoint. No cloud API keys.
- **Live web search without API keys** — DuckDuckGo HTML/Lite search with exponential backoff, redirect unwrapping, and a Lite fallback.
- **Readable webpage extraction** — strips navigation/scripts/forms, preserves headings, paragraphs, lists, and table rows.
- **Agentic tool loop** — web search, webpage fetch, current date/time, and optional confirmed local shell commands.
- **Self-healing model capabilities** — if a model does not support `think` or `tools`, `ask` detects Ollama's HTTP 400 response, removes the unsupported parameter, warns once, and retries.
- **Robust NDJSON framing** — buffers TCP chunks across arbitrary packet boundaries, including batched or split JSON lines.
- **Small-model guardrails** — hard tool-round cap, duplicate tool-call detection, forced final-round synthesis, 2 MiB webpage download cap, and UTF-8-safe truncation.
- **Piped stdin and file context** — attach one or more files with `-f/--file`, or pipe logs/diffs directly into the prompt.
- **Interactive REPL** — multi-turn chat, history, multiline input, and slash commands.
- **VRAM control** — `ask unload` immediately unloads a model from GPU memory with `keep_alive = 0`.
- **TTY and `NO_COLOR` aware** — ANSI color only when stderr is a terminal and color is not disabled.
- **Windows 11 / PowerShell 7 friendly** — plain-text REPL prompt avoids ConPTY cursor-width glitches; PowerShell 7 (`pwsh`) is preferred for shell tool execution.

## Requirements

- **Rust** (stable toolchain; this repository is tested with current stable Rust).
- **Ollama** running locally or reachable over the network.
- **`qwen3:4b`** (default model) or another Ollama model you prefer.
- **Windows 11 + PowerShell 7** is the primary target, but the code also builds and runs on Linux/macOS.
- On Windows, the MSVC linker from **Visual Studio Build Tools** is required for Rust builds.

Install Ollama and pull the default model:

```powershell
winget install Ollama.Ollama
ollama serve
ollama pull qwen3:4b
```

If Rust is not installed:

```powershell
winget install Rustlang.Rustup
```

Open a new PowerShell window after installing Rust so `cargo` is on `PATH`.

## Installation

From the repository root:

```powershell
# First build generates Cargo.lock.
cargo build --release

# Install the binary into %USERPROFILE%\.cargo\bin (already on PATH).
cargo install --path . --locked
```

For development without installing:

```powershell
cargo run -- "hello"
```

The binary is named `ask` (`ask.exe` on Windows).

## Quick start

```powershell
# Create a persistent config file (%APPDATA%\ask\config.toml).
ask config init

# One-shot question. The model may search the web automatically.
ask "who is top of the Premier League right now"

# Force a live search first and print token/sec stats.
ask -s --stats "latest NVIDIA RTX 3050 driver version"

# Enable Qwen3 reasoning trace for a harder problem.
ask -t "prove why sqrt(2) is irrational"

# Pure offline mode: no web tools, no network search.
ask -n "write a PowerShell one-liner to find files over 100MB"

# Pipe command output or diffs.
git diff | ask "write a crisp conventional commit message"
Get-Content app.log -Tail 80 | ask "what caused this crash"

# Attach local files.
ask -f Cargo.toml -f src\main.rs "spot any performance bottlenecks"

# Launch the interactive REPL.
ask

# Free VRAM before launching a game.
ask unload
```

## Configuration

`ask` loads an optional TOML file from the platform config directory:

- Windows: `%APPDATA%\ask\config.toml`
- Linux: `$XDG_CONFIG_HOME/ask/config.toml` (usually `~/.config/ask/config.toml`)
- macOS: `~/Library/Application Support/ask/config.toml`

Show the active merged configuration (file + CLI overrides), print its path, or create a default file:

```powershell
ask config show
ask config path
ask config init
ask config init --force
```

### `config.toml` options

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `host` | string | `"http://127.0.0.1:11434"` | Ollama server base URL. `127.0.0.1:11434` is normalized to include `http://`. |
| `model` | string | `"qwen3:4b"` | Ollama model name. |
| `search_mode` | `"auto"`, `"always"`, or `"off"` | `"auto"` | Web search behavior. |
| `think` | bool | `false` | Request a reasoning/thinking trace from thinking-capable models. |
| `hide_thinking` | bool | `false` | Hide thinking trace on stderr even when `think = true`. |
| `num_ctx` | integer | `8192` | Context window size sent as `options.num_ctx`. |
| `temperature` | float | `0.4` | Sampling temperature (validated to `0.0..=2.0`). |
| `top_p` | float or omitted | omitted | Optional nucleus sampling value (`0.0..=1.0`). |
| `keep_alive` | string | `"5m"` | Ollama keep-alive duration. Numeric values such as `"0"` are sent as numbers; durations such as `"5m"` are sent as strings. |
| `max_tool_rounds` | integer | `5` | Maximum agentic rounds per turn. At least one tool round plus a final synthesis round is enforced. |
| `max_search_results` | integer | `6` | Default number of search results (clamped to 1–10). |
| `max_webpage_chars` | integer | `6000` | Default extracted webpage characters (clamped to 500–20000). |
| `max_file_chars` | integer | `24000` | Maximum characters read from each attached file or piped stdin. |
| `request_timeout_secs` | integer | `300` | Overall Ollama request timeout. |
| `web_timeout_secs` | integer | `15` | Web search/fetch timeout. |
| `show_stats` | bool | `false` | Print token throughput and latency metrics to stderr. |
| `allow_exec` | bool | `false` | Add the `run_shell_command` tool. Every command still requires `[y/N]` confirmation. |
| `system_prompt` | string or omitted | omitted | Override the built-in system prompt. |

Example `config.toml`:

```toml
host = "http://127.0.0.1:11434"
model = "qwen3:4b"
search_mode = "auto"
think = false
hide_thinking = false
num_ctx = 8192
temperature = 0.4
keep_alive = "5m"
max_tool_rounds = 5
max_search_results = 6
max_webpage_chars = 6000
max_file_chars = 24000
request_timeout_secs = 300
web_timeout_secs = 15
show_stats = false
allow_exec = false
```

If a config file is malformed and you want to reset it:

```powershell
ask config init --force
```

## CLI reference

```text
ask [OPTIONS] [PROMPT]...
ask <COMMAND>
```

### Global options

| Option | Environment | Description |
| --- | --- | --- |
| `-m, --model <MODEL>` | `ASK_MODEL` | Ollama model name. |
| `--host <HOST>` | `OLLAMA_HOST` | Ollama server URL. Bare hosts are normalized to `http://...`. |
| `-i, --chat` | | Stay in the REPL after answering an initial prompt. |
| `-s, --search` | | Force a web search before answering (same as `--search-mode always`). Conflicts with `-n` and `--search-mode`. |
| `-n, --no-search` | | Disable web tools entirely (same as `--search-mode off`). Conflicts with `-s` and `--search-mode`. |
| `--search-mode <auto\|always\|off>` | | Explicit search mode. |
| `-t, --think` | | Enable the reasoning/thinking trace. |
| `--no-think` | | Disable the reasoning/thinking trace. Conflicts with `-t`. |
| `--hide-thinking` | | Hide the trace on stderr even when thinking is enabled. |
| `-f, --file <PATH>` | | Attach a file as context. Repeat for multiple files. |
| `--system <TEXT>` | | Override the system prompt. |
| `--raw` | | Send the prompt without a system prompt or tools. |
| `--temp <FLOAT>` | | Sampling temperature. |
| `--ctx <N>` | | Context window size (`num_ctx`). |
| `--keep-alive <DURATION>` | | Ollama keep-alive, e.g. `5m`, `30m`, or `0` to unload immediately. |
| `--max-rounds <N>` | | Maximum agentic rounds per turn. |
| `--allow-exec` | | Enable the confirmed shell-command tool. |
| `--stats` | | Print token throughput and latency to stderr. |
| `-q, --quiet` | | Suppress status, tool logs, thinking, and stats on stderr. Warnings and errors still appear. |
| `--no-color` | | Disable ANSI color. `NO_COLOR` is also honored. |

### Subcommands

| Command | Description |
| --- | --- |
| `ask models` | List locally installed Ollama models. |
| `ask unload [-m MODEL]` | Immediately unload a model from GPU VRAM (`keep_alive = 0`). |
| `ask search <QUERY>... [-k N] [--fetch-top]` | Run a standalone DuckDuckGo search without invoking the LLM. |
| `ask config show` | Print the active merged configuration as TOML. |
| `ask config init [--force]` | Create a default `config.toml`. |
| `ask config path` | Print the `config.toml` path. |

Examples:

```powershell
ask models
ask unload -m qwen3:4b
ask search "rust async runtime comparison" -k 5 --fetch-top
ask config show
```

## Search modes

| Mode | Behavior |
| --- | --- |
| `auto` | The model decides when to call `web_search` or `fetch_webpage`. Best for everyday use. |
| `always` | `ask` performs a live web search before every user turn and injects the results into context. The model may still call `fetch_webpage` for details. |
| `off` | No web tools and no network search. The system prompt tells the model it is offline. |

```powershell
ask --search-mode auto "explain Rust lifetimes"
ask -s "today's top technology headlines"
ask -n "write a regex for ISO-8601 dates"
```

## Interactive REPL

Run `ask` with no prompt on an interactive terminal:

```powershell
ask
```

The REPL supports multi-turn conversation, persistent history, and slash commands. End a line with `\` to continue on the next line. Press `Ctrl+C` to cancel the current input or streamed response, and `Ctrl+D` to exit.

| Slash command | Description |
| --- | --- |
| `/help`, `/h` | Show help. |
| `/search [auto\|always\|off]` | View or change the search mode. |
| `/think [on\|off]` | Toggle or set thinking mode. |
| `/model [name]` | View or switch the active model. |
| `/models` | List locally installed Ollama models. |
| `/stats [on\|off]` | Toggle token/sec stats. |
| `/file <path> [prompt]` | Attach a file and ask about it. Quote paths containing spaces. |
| `/system <text>` | Replace the system prompt for this session. |
| `/history` | Show message count and approximate context size. |
| `/clear` | Clear conversation history. |
| `/save <path.json>` | Save the conversation transcript as JSON. |
| `/load <path.json>` | Load a conversation transcript from JSON. |
| `/unload` | Unload the active model from GPU VRAM. |
| `/exit`, `/quit`, `/q` | Exit the REPL. |

History is stored at:

- Windows: `%LOCALAPPDATA%\ask\history.txt`
- Linux: `$XDG_DATA_HOME/ask/history.txt` (usually `~/.local/share/ask/history.txt`)
- macOS: `~/Library/Application Support/ask/history.txt`

## PowerShell examples

```powershell
# Ask a question and copy only the answer to the clipboard.
ask "summarize the difference between TCP and UDP" | Set-Clipboard

# Hide stderr status/tool logs.
ask -q "explain the borrow checker"

# Show stats without hiding tool traces.
ask --stats "what is the latest stable Rust version"

# Use a different model and host.
ask -m llama3.2 --host http://192.168.1.20:11434 "hello"

# Force offline mode for speed.
ask -n "write a PowerShell function to hash a file"

# Pipe a diff and keep stdout clean.
git diff | ask "review this diff and list risks"

# Attach source files.
ask -f Cargo.toml -f src\main.rs -f src\ollama.rs "find performance bottlenecks"

# Interactive REPL with a custom system prompt.
ask -i --system "You are a terse PowerShell expert." "help me audit this script"

# Standalone web search.
ask search "PowerShell 7 release notes" -k 4 --fetch-top
```

## stdout and stderr

In one-shot mode:

- **stdout** receives only the model's answer.
- **stderr** receives status lines, tool traces, thinking traces, warnings, errors, and stats.

This separation is intentional:

```powershell
# Save only the answer.
ask "write a JSON schema for a user" > schema.json

# Suppress logs but keep warnings/errors.
ask "hello" 2>$null
```

Use `--quiet` to suppress status/tool/thinking/stats logs, `--hide-thinking` to hide only the thinking trace, and `--no-color` (or the `NO_COLOR` environment variable) to disable ANSI color.

The REPL is interactive, so its prompt is written to the terminal by the line editor.

## Web tools and safety

`ask` exposes these tools to capable models:

- `web_search` — DuckDuckGo HTML search, with a DuckDuckGo Lite fallback.
- `fetch_webpage` — downloads an `http://` or `https://` page and extracts readable text, including tables.
- `get_current_datetime` — returns the local date, time, day of week, and UTC offset.
- `run_shell_command` — only when `--allow-exec` is enabled. The command is always shown and requires explicit `[y/N]` confirmation. Non-interactive stdin refuses to execute.

Guardrails:

- Webpage downloads are capped at **2 MiB**.
- Extracted webpage text is capped by `max_webpage_chars`.
- Only HTML/XML/text-like responses are accepted for extraction.
- The agent loop has a hard round cap and a forced final synthesis round.
- Duplicate tool calls with identical arguments are skipped.
- URLs are unwrapped from DuckDuckGo redirect links and restricted to `http`/`https`.
- Shell commands time out after 30 seconds and output is truncated.

## VRAM management

Ollama keeps models loaded according to its keep-alive policy. To free GPU memory immediately:

```powershell
ask unload
ask unload -m llama3.2
```

You can also control the keep-alive per request:

```powershell
ask --keep-alive 30m "long coding session"
ask --keep-alive 0 "answer once and unload immediately"
```

## Troubleshooting

### `Could not connect to Ollama`

Start Ollama:

```powershell
ollama serve
```

Check the host:

```powershell
ask --host http://127.0.0.1:11434 models
```

### `Model 'qwen3:4b' is not installed`

```powershell
ollama pull qwen3:4b
```

### Model does not support thinking or tools

This is expected for some models. `ask` automatically retries without the unsupported parameter and prints a warning once. To avoid the warning entirely, use `--no-think` or `--search-mode off` as appropriate.

### DuckDuckGo rate limits

DuckDuckGo may return HTTP `202` or `429` on heavily used networks. `ask` retries with exponential backoff and falls back to DuckDuckGo Lite. If both endpoints are rate-limited, wait a moment and try again.

### Webpage fetch says unsupported content type

Only HTML/XML/text-like pages are extracted. PDFs, images, and other binary downloads are rejected by design.

### ANSI colors look wrong on Windows

Use Windows Terminal with PowerShell 7. If colors still cause issues, pass `--no-color` or set:

```powershell
$env:NO_COLOR = "1"
```

### Multiline input and Windows paths

In the REPL, a line ending in `\` continues on the next line. Windows paths that end with `\` can therefore be mistaken for continuation lines; quote the path or use forward slashes.

### Reset a broken config

```powershell
ask config init --force
```

## Development

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
```

The test suite covers:

- DuckDuckGo redirect URL unwrapping and unsafe/internal link rejection.
- DuckDuckGo HTML and Lite result parsing, including ad skipping.
- HTML readable-text and table extraction.
- Charset decoding.
- UTF-8-safe truncation.
- Ollama host normalization.
- `keep_alive` parsing.
- Ollama error extraction and token/sec stats.
- `clap` CLI flag, conflict, and subcommand parsing.
- Input decoding and dynamic code fences.

## Project layout

```text
ask/
├── Cargo.toml
├── Cargo.lock
├── README.md
├── .gitignore
└── src/
    ├── main.rs      # Entrypoint, stdin/file ingestion, system prompt, subcommand dispatch
    ├── cli.rs       # Clap CLI flags, env vars, and subcommands
    ├── config.rs    # Persistent TOML config + OLLAMA_HOST normalization
    ├── ollama.rs    # Native /api/chat NDJSON streaming, metrics, capability fallback
    ├── tools.rs     # Tool schemas, deduped agent loop, confirmed shell execution
    ├── web.rs       # DuckDuckGo HTML/Lite search + readable HTML/table extraction
    ├── repl.rs      # Interactive REPL with history and slash commands
    └── ui.rs        # TTY/NO_COLOR-aware ANSI formatting and stream separation
```

## Notes

- `ask` is intentionally dependency-light and does not bundle an inference engine; Ollama does the model work.
- The default `qwen3:4b` model is a good balance of speed and quality for local terminal use. For stronger reasoning, try a larger model and raise `num_ctx` if your hardware allows it.
- Web search uses DuckDuckGo's public no-JavaScript endpoints. No API key is required, but availability can vary by network and rate limits.
