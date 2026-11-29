use crate::cli::SearchMode;
use crate::config::{truncate_utf8, Config};
use crate::ollama::{ChatParams, Message, ModelOptions, OllamaClient, ToolCall};
use crate::ui::Ui;
use crate::web::{format_search_results, WebClient};
use anyhow::Result;
use chrono::Local;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{self, IsTerminal, Write};
use std::time::Duration;
use tokio::process::Command;

pub struct AgentRuntime<'a> {
    pub ollama: &'a OllamaClient,
    pub web: &'a WebClient,
    pub config: &'a Config,
    pub ui: &'a Ui,
}

pub fn build_tool_schemas(include_web: bool, allow_exec: bool) -> Vec<Value> {
    let mut tools = Vec::new();

    if include_web {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live web using DuckDuckGo. Use this for current events, recent releases, live sports scores or standings, prices, weather, documentation, or any fact you are not 100% certain of.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise, specific search query"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of results to return (1-10, default 6)"
                        }
                    }
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "fetch_webpage",
                "description": "Download and extract readable text (including tables) from a specific http/https URL. Use after web_search when snippets are incomplete or you need full tables, standings, changelogs, or documentation.",
                "parameters": {
                    "type": "object",
                    "required": ["url"],
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Exact http:// or https:// URL to fetch"
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "Maximum characters to extract (500-12000, default 6000)"
                        }
                    }
                }
            }
        }));
    }

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the exact current local date, time, day of week, and UTC offset.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }));

    if allow_exec {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "run_shell_command",
                "description": "Run a local shell command (PowerShell on Windows, sh on Unix) after asking the user for explicit confirmation. Keep commands read-only and minimal unless asked otherwise.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute"
                        }
                    }
                }
            }
        }));
    }

    tools
}

pub async fn run_agent_turn(
    rt: &AgentRuntime<'_>,
    messages: &mut Vec<Message>,
    raw_mode: bool,
) -> Result<()> {
    let include_web = rt.config.search_mode != SearchMode::Off;
    let tools_enabled = !raw_mode && (include_web || rt.config.allow_exec);
    let schemas = if tools_enabled {
        Some(build_tool_schemas(include_web, rt.config.allow_exec))
    } else {
        None
    };

    let options = ModelOptions {
        num_ctx: Some(rt.config.num_ctx),
        temperature: rt.config.temperature,
        top_p: rt.config.top_p,
    };

    let max_rounds = rt.config.max_tool_rounds.max(2);
    let mut seen_calls: HashSet<(String, String)> = HashSet::new();

    for round in 0..max_rounds {
        let is_final_round = round + 1 == max_rounds;
        let round_tools = if is_final_round {
            None
        } else {
            schemas.clone()
        };

        let params = ChatParams {
            model: rt.config.model.clone(),
            messages: messages.clone(),
            tools: round_tools,
            think: Some(rt.config.think),
            keep_alive: rt.config.keep_alive.clone(),
            options: options.clone(),
        };

        let outcome = rt.ollama.stream_chat(&params, rt.ui).await?;

        if outcome.interrupted {
            let mut message = outcome.message;
            message.tool_calls = None;
            if !message.content.is_empty() {
                messages.push(message);
            }
            return Ok(());
        }

        let tool_calls = outcome.message.tool_calls.clone().unwrap_or_default();
        messages.push(outcome.message);

        if tool_calls.is_empty() {
            rt.ui.print_stats(&outcome.stats);
            return Ok(());
        }

        if !tools_enabled {
            rt.ui
                .warn("Model returned tool calls but tools are disabled; ignoring them.");
            discard_unanswered_tool_calls(messages);
            rt.ui.print_stats(&outcome.stats);
            return Ok(());
        }

        if is_final_round {
            rt.ui.warn(
                "Model requested tools on the final round; ignoring them and using the response as-is.",
            );
            discard_unanswered_tool_calls(messages);
            rt.ui.print_stats(&outcome.stats);
            return Ok(());
        }

        for call in &tool_calls {
            let args_map = normalize_args(&call.function.arguments);
            let dedup_key = (
                call.function.name.clone(),
                serde_json::to_string(&args_map).unwrap_or_default(),
            );

            let tool_output = if !seen_calls.insert(dedup_key) {
                rt.ui
                    .tool_call(&call.function.name, "skipped duplicate call");
                "You already executed this exact tool call with identical arguments in this turn. \
                 Use the information already returned above to answer the user directly."
                    .to_string()
            } else {
                execute_tool(call, &args_map, rt).await
            };

            messages.push(Message::tool(call.function.name.clone(), tool_output));
        }
    }

    Ok(())
}

async fn execute_tool(call: &ToolCall, args: &Value, rt: &AgentRuntime<'_>) -> String {
    match call.function.name.as_str() {
        "web_search" => {
            if rt.config.search_mode == SearchMode::Off {
                return "Error: Web search is disabled in offline mode.".to_string();
            }
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return "Error: Missing required 'query' argument.".to_string();
            }
            let max_results = args
                .get("max_results")
                .and_then(Value::as_u64)
                .map(|n| n.clamp(1, 10) as usize)
                .unwrap_or(rt.config.max_search_results);

            rt.ui.tool_call("web_search", query);
            match rt.web.search(query, max_results).await {
                Ok(results) => format_search_results(query, &results),
                Err(e) => format!("Error executing web_search: {e}"),
            }
        }

        "fetch_webpage" => {
            if rt.config.search_mode == SearchMode::Off {
                return "Error: Web fetching is disabled in offline mode.".to_string();
            }
            let url = args.get("url").and_then(Value::as_str).unwrap_or("").trim();
            if url.is_empty() {
                return "Error: Missing required 'url' argument.".to_string();
            }
            let max_chars = args
                .get("max_chars")
                .and_then(Value::as_u64)
                .map(|n| n.clamp(500, 12_000) as usize)
                .unwrap_or(rt.config.max_webpage_chars);

            rt.ui.tool_call("fetch_webpage", url);
            match rt.web.fetch_page(url, max_chars).await {
                Ok(page) => {
                    let mut out = format!("Fetched URL: {}\n", page.url);
                    if !page.title.is_empty() {
                        out.push_str(&format!("Title: {}\n", page.title));
                    }
                    out.push_str("\n--- Page Content ---\n");
                    out.push_str(&page.content);
                    if page.truncated {
                        out.push_str("\n\n[content truncated]");
                    }
                    out
                }
                Err(e) => format!("Error fetching webpage: {e}"),
            }
        }

        "get_current_datetime" => {
            rt.ui.tool_call("get_current_datetime", "local clock");
            let now = Local::now();
            format!(
                "Current local date and time: {} ({})",
                now.format("%A, %B %d, %Y %H:%M:%S"),
                now.format("%:z")
            )
        }

        "run_shell_command" => {
            if !rt.config.allow_exec {
                return "Error: Shell execution is disabled. The user must pass --allow-exec to enable it."
                    .to_string();
            }
            let cmd = args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if cmd.is_empty() {
                return "Error: Missing required 'command' argument.".to_string();
            }
            execute_confirmed_shell(cmd, rt.ui).await
        }

        other => format!("Error: Unknown tool '{other}'."),
    }
}

async fn execute_confirmed_shell(cmd: &str, ui: &Ui) -> String {
    if !io::stdin().is_terminal() {
        return "Error: Cannot prompt for shell confirmation when stdin is not interactive."
            .to_string();
    }

    let cmd_owned = cmd.to_string();
    let color = ui.color_stderr;
    let approved = tokio::task::spawn_blocking(move || -> bool {
        if color {
            eprintln!("\n\x1b[1;33m[confirm shell command]\x1b[0m");
            eprintln!("  \x1b[36m{cmd_owned}\x1b[0m");
        } else {
            eprintln!("\n[confirm shell command]");
            eprintln!("  {cmd_owned}");
        }
        eprint!("Execute? [y/N]: ");
        let _ = io::stderr().flush();

        let mut input = String::new();
        if io::stdin().read_line(&mut input).is_err() {
            return false;
        }
        matches!(input.trim().to_ascii_lowercase().as_str(), "y" | "yes")
    })
    .await
    .unwrap_or(false);

    if !approved {
        return "User declined to execute the shell command.".to_string();
    }

    ui.tool_call("run_shell_command", cmd);

    let fut = async {
        #[cfg(windows)]
        {
            let pwsh_res = Command::new("pwsh")
                .args(["-NoProfile", "-NonInteractive", "-Command", cmd])
                .output()
                .await;
            match pwsh_res {
                Ok(out) => Ok(out),
                Err(_) => {
                    Command::new("powershell")
                        .args(["-NoProfile", "-NonInteractive", "-Command", cmd])
                        .output()
                        .await
                }
            }
        }
        #[cfg(not(windows))]
        {
            Command::new("sh").args(["-c", cmd]).output().await
        }
    };

    match tokio::time::timeout(Duration::from_secs(30), fut).await {
        Ok(Ok(output)) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let code = output.status.code().unwrap_or(-1);
            format!(
                "Exit code: {code}\nSTDOUT:\n{}\nSTDERR:\n{}",
                truncate_utf8(stdout.trim(), 6000),
                truncate_utf8(stderr.trim(), 2000)
            )
        }
        Ok(Err(e)) => format!("Error launching shell command: {e}"),
        Err(_) => "Error: Shell command timed out after 30 seconds.".to_string(),
    }
}

fn discard_unanswered_tool_calls(messages: &mut Vec<Message>) {
    let Some(last) = messages.last_mut() else {
        return;
    };
    last.tool_calls = None;
    let empty = last.content.is_empty();
    if empty {
        messages.pop();
    }
}

fn normalize_args(raw: &Value) -> Value {
    match raw {
        Value::Object(_) => raw.clone(),
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
        _ => json!({}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::ToolFunction;
    use serde_json::json;

    fn assistant_with_tool_call(content: &str) -> Message {
        Message {
            role: "assistant".to_string(),
            content: content.to_string(),
            thinking: None,
            tool_calls: Some(vec![ToolCall {
                r#type: Some("function".to_string()),
                function: ToolFunction {
                    index: Some(0),
                    name: "web_search".to_string(),
                    arguments: json!({"query": "rust"}),
                },
            }]),
            tool_name: None,
        }
    }

    #[test]
    fn discards_dangling_tool_calls_and_empty_assistant_messages() {
        let mut messages = vec![Message::user("hi")];
        messages.push(assistant_with_tool_call(""));
        discard_unanswered_tool_calls(&mut messages);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");

        let mut messages = vec![Message::user("hi")];
        messages.push(assistant_with_tool_call("Here is the answer."));
        discard_unanswered_tool_calls(&mut messages);
        assert_eq!(messages.len(), 2);
        assert!(messages[1].tool_calls.is_none());
        assert_eq!(messages[1].content, "Here is the answer.");
    }
}
