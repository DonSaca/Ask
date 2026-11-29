use crate::cli::SearchMode;
use crate::config::Config;
use crate::ollama::{Message, OllamaClient};
use crate::tools::{run_agent_turn, AgentRuntime};
use crate::ui::Ui;
use crate::web::{format_search_results, WebClient};
use crate::{build_system_prompt, read_attached_file};
use anyhow::Result;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;
use std::fs;
use std::path::Path;

pub async fn run_repl(
    ollama: &OllamaClient,
    web: &WebClient,
    config: &mut Config,
    ui: &mut Ui,
    messages: &mut Vec<Message>,
    raw_mode: bool,
) -> Result<()> {
    let mut rl = DefaultEditor::new()?;
    let history_path = Config::history_path().ok();
    if let Some(ref path) = history_path {
        let _ = rl.load_history(path);
    }

    ui.repl_banner(&config.model, config.search_mode, config.think);

    loop {
        let prompt = ui.repl_prompt(&config.model);
        let line = match read_multiline(&mut rl, &prompt) {
            ReadOutcome::Line(text) => text,
            ReadOutcome::Interrupted => continue,
            ReadOutcome::Eof => break,
            ReadOutcome::Error(e) => {
                ui.error(&format!("Readline error: {e}"));
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(trimmed);

        if trimmed.starts_with('/') {
            let should_exit =
                handle_slash_command(trimmed, ollama, web, config, ui, messages, raw_mode).await;
            if should_exit {
                break;
            }
            continue;
        }

        let user_content = if config.search_mode == SearchMode::Always && !raw_mode {
            presearch_augment(web, trimmed, config.max_search_results, ui).await
        } else {
            trimmed.to_string()
        };

        let len_before = messages.len();
        messages.push(Message::user(user_content));

        let rt = AgentRuntime {
            ollama,
            web,
            config,
            ui,
        };
        if let Err(e) = run_agent_turn(&rt, messages, raw_mode).await {
            ui.error(&format!("{e:#}"));
            messages.truncate(len_before);
        }
    }

    if let Some(ref path) = history_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = rl.save_history(path);
    }

    Ok(())
}

enum ReadOutcome {
    Line(String),
    Interrupted,
    Eof,
    Error(ReadlineError),
}

fn read_multiline(rl: &mut DefaultEditor, prompt: &str) -> ReadOutcome {
    let mut buffer = String::new();
    let mut current_prompt = prompt;

    loop {
        match rl.readline(current_prompt) {
            Ok(line) => {
                let line = line.trim_end_matches('\r');
                if let Some(stripped) = line.strip_suffix('\\') {
                    buffer.push_str(stripped);
                    buffer.push('\n');
                    current_prompt = "...> ";
                } else {
                    buffer.push_str(&line);
                    return ReadOutcome::Line(buffer);
                }
            }
            Err(ReadlineError::Interrupted) => {
                eprintln!();
                return ReadOutcome::Interrupted;
            }
            Err(ReadlineError::Eof) => {
                return ReadOutcome::Eof;
            }
            Err(e) => return ReadOutcome::Error(e),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_slash_command(
    input: &str,
    ollama: &OllamaClient,
    web: &WebClient,
    config: &mut Config,
    ui: &mut Ui,
    messages: &mut Vec<Message>,
    raw_mode: bool,
) -> bool {
    let mut parts = input.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("").trim();

    match cmd {
        "/exit" | "/quit" | "/q" => return true,

        "/help" | "/h" => {
            eprintln!(
                "\
Slash commands:
  /help                    Show this help message
  /search [auto|always|off] View or switch web search mode
  /think [on|off]          Toggle or set model thinking mode
  /model [name]            View or switch active Ollama model
  /models                  List locally installed Ollama models
  /stats [on|off]          Toggle token/sec performance stats
  /file <path> [prompt]    Attach a file and ask about it (quote paths with spaces)
  /system <text>           Replace system prompt for this session
  /history                 Show message count and approximate context size
  /clear                   Clear conversation history
  /save <path.json>        Save conversation transcript to JSON
  /load <path.json>        Load conversation transcript from JSON
  /unload                  Unload active model from GPU VRAM immediately
  /exit, /quit             Exit REPL"
            );
        }

        "/search" => {
            if arg.is_empty() {
                ui.info(&format!("search mode: {}", config.search_mode));
            } else {
                match arg.to_ascii_lowercase().as_str() {
                    "auto" => {
                        config.search_mode = SearchMode::Auto;
                        refresh_system_prompt(messages, config, raw_mode);
                        ui.info("search mode set to: auto");
                    }
                    "always" | "on" => {
                        config.search_mode = SearchMode::Always;
                        refresh_system_prompt(messages, config, raw_mode);
                        ui.info("search mode set to: always");
                    }
                    "off" | "none" => {
                        config.search_mode = SearchMode::Off;
                        refresh_system_prompt(messages, config, raw_mode);
                        ui.info("search mode set to: off");
                    }
                    _ => ui.warn("Usage: /search [auto|always|off]"),
                }
            }
        }

        "/think" => {
            if arg.is_empty() {
                config.think = !config.think;
            } else {
                match arg.to_ascii_lowercase().as_str() {
                    "on" | "true" | "1" => config.think = true,
                    "off" | "false" | "0" => config.think = false,
                    _ => {
                        ui.warn("Usage: /think [on|off]");
                        return false;
                    }
                }
            }
            ui.info(&format!(
                "thinking mode: {}",
                if config.think { "on" } else { "off" }
            ));
        }

        "/stats" => {
            if arg.is_empty() {
                ui.show_stats = !ui.show_stats;
            } else {
                match arg.to_ascii_lowercase().as_str() {
                    "on" | "true" | "1" => ui.show_stats = true,
                    "off" | "false" | "0" => ui.show_stats = false,
                    _ => {
                        ui.warn("Usage: /stats [on|off]");
                        return false;
                    }
                }
            }
            config.show_stats = ui.show_stats;
            ui.info(&format!(
                "stats: {}",
                if ui.show_stats { "on" } else { "off" }
            ));
        }

        "/model" => {
            if arg.is_empty() {
                ui.info(&format!("active model: {}", config.model));
            } else {
                config.model = arg.to_string();
                ui.info(&format!("switched model to: {}", config.model));
            }
        }

        "/models" => match ollama.list_models().await {
            Ok(models) => {
                if models.is_empty() {
                    ui.info("No local Ollama models found.");
                } else {
                    for m in models {
                        let active = if m.name == config.model
                            || m.name.strip_suffix(":latest") == Some(config.model.as_str())
                        {
                            "*"
                        } else {
                            " "
                        };
                        let gb = m.size as f64 / (1024.0 * 1024.0 * 1024.0);
                        eprintln!(
                            "{active} {:<28} {:>5.2} GB  {} {}",
                            m.name, gb, m.details.parameter_size, m.details.quantization_level
                        );
                    }
                }
            }
            Err(e) => ui.error(&e.to_string()),
        },

        "/file" => {
            if arg.is_empty() {
                ui.warn("Usage: /file <path> [optional question]");
                return false;
            }
            let (path_str, question) = split_path_and_prompt(arg);
            if path_str.is_empty() {
                ui.warn("Usage: /file <path> [optional question]");
                return false;
            }

            match read_attached_file(Path::new(path_str), config.max_file_chars) {
                Ok(block) => {
                    let prompt_text = if question.is_empty() {
                        format!("{block}\n\nSummarize and analyze this file.")
                    } else {
                        format!("{block}\n\n{question}")
                    };
                    let len_before = messages.len();
                    messages.push(Message::user(prompt_text));
                    let rt = AgentRuntime {
                        ollama,
                        web,
                        config,
                        ui,
                    };
                    if let Err(e) = run_agent_turn(&rt, messages, raw_mode).await {
                        ui.error(&format!("{e:#}"));
                        messages.truncate(len_before);
                    }
                }
                Err(e) => ui.error(&format!("{e:#}")),
            }
        }

        "/system" => {
            if arg.is_empty() {
                ui.warn("Usage: /system <new system prompt>");
            } else {
                if raw_mode {
                    ui.warn("Raw mode is active; the system prompt will not be sent.");
                }
                config.system_prompt = Some(arg.to_string());
                refresh_system_prompt(messages, config, raw_mode);
                ui.info("System prompt updated.");
            }
        }

        "/history" => {
            let total_chars: usize = messages.iter().map(|m| m.content.len()).sum();
            let approx_tokens = total_chars / 4;
            ui.info(&format!(
                "{} messages in session (~{} tokens, num_ctx={})",
                messages.len(),
                approx_tokens,
                config.num_ctx
            ));
        }

        "/clear" => {
            messages.clear();
            if !raw_mode {
                messages.push(Message::system(build_system_prompt(config)));
            }
            ui.info("Conversation cleared.");
        }

        "/save" => {
            if arg.is_empty() {
                ui.warn("Usage: /save <filename.json>");
            } else {
                let path = unquote_path(arg);
                match serde_json::to_string_pretty(messages) {
                    Ok(json_str) => match fs::write(path, json_str) {
                        Ok(_) => ui.info(&format!("Saved conversation to {path}")),
                        Err(e) => ui.error(&format!("Failed to write {path}: {e}")),
                    },
                    Err(e) => ui.error(&format!("Serialization failed: {e}")),
                }
            }
        }

        "/load" => {
            if arg.is_empty() {
                ui.warn("Usage: /load <filename.json>");
            } else {
                let path = unquote_path(arg);
                match fs::read_to_string(path) {
                    Ok(raw) => match serde_json::from_str::<Vec<Message>>(&raw) {
                        Ok(loaded) => {
                            *messages = loaded;
                            ui.info(&format!("Loaded {} messages from {path}", messages.len()));
                        }
                        Err(e) => ui.error(&format!("Invalid transcript JSON: {e}")),
                    },
                    Err(e) => ui.error(&format!("Failed to read {path}: {e}")),
                }
            }
        }

        "/unload" => match ollama.unload_model(&config.model).await {
            Ok(_) => ui.info(&format!("Unloaded '{}' from VRAM.", config.model)),
            Err(e) => ui.error(&e.to_string()),
        },

        _ => ui.warn(&format!("Unknown command '{cmd}'. Type /help for options.")),
    }

    false
}

fn split_path_and_prompt(arg: &str) -> (&str, &str) {
    let arg = arg.trim();
    if let Some(rest) = arg.strip_prefix('"') {
        if let Some(end) = rest.find('"') {
            return (&rest[..end], rest[end + 1..].trim());
        }
    }
    if let Some(rest) = arg.strip_prefix('\'') {
        if let Some(end) = rest.find('\'') {
            return (&rest[..end], rest[end + 1..].trim());
        }
    }
    let mut parts = arg.splitn(2, char::is_whitespace);
    let path = parts.next().unwrap_or("");
    let prompt = parts.next().unwrap_or("").trim();
    (path, prompt)
}

fn unquote_path(arg: &str) -> &str {
    let trimmed = arg.trim();
    if trimmed.len() >= 2 {
        let bytes = trimmed.as_bytes();
        if (bytes[0] == b'"' && bytes[trimmed.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[trimmed.len() - 1] == b'\'')
        {
            return &trimmed[1..trimmed.len() - 1];
        }
    }
    trimmed
}

fn refresh_system_prompt(messages: &mut Vec<Message>, config: &Config, raw_mode: bool) {
    if raw_mode {
        return;
    }
    let new_sys = build_system_prompt(config);
    if let Some(first) = messages.first_mut() {
        if first.role == "system" {
            first.content = new_sys;
            return;
        }
    }
    messages.insert(0, Message::system(new_sys));
}

pub async fn presearch_context(
    web: &WebClient,
    query: &str,
    max_results: usize,
    ui: &Ui,
) -> Option<String> {
    ui.tool_call("web_search", query);
    match web.search(query, max_results).await {
        Ok(results) if !results.is_empty() => Some(format_search_results(query, &results)),
        Ok(_) => {
            ui.warn("Forced web search returned 0 results; answering without search context.");
            None
        }
        Err(e) => {
            ui.warn(&format!(
                "Forced web search failed ({e}); answering without search context."
            ));
            None
        }
    }
}

pub async fn presearch_augment(
    web: &WebClient,
    query: &str,
    max_results: usize,
    ui: &Ui,
) -> String {
    match presearch_context(web, query, max_results, ui).await {
        Some(context) => format!(
            "Live web search context retrieved just now:\n\n{context}\n\n\
             Using the live results above (and calling fetch_webpage if a snippet is missing details), \
             answer the following user request:\n\n{query}"
        ),
        None => query.to_string(),
    }
}
