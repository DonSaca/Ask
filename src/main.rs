mod cli;
mod config;
mod ollama;
mod repl;
mod tools;
mod ui;
mod web;

use crate::cli::{Cli, Commands, ConfigAction, SearchMode};
use crate::config::{truncate_utf8, Config};
use crate::ollama::{Message, OllamaClient};
use crate::repl::{presearch_context, run_repl};
use crate::tools::{run_agent_turn, AgentRuntime};
use crate::ui::Ui;
use crate::web::WebClient;
use anyhow::{bail, Context, Result};
use chrono::Local;
use clap::Parser;
use encoding_rs::Encoding;
use std::fs;
use std::io::{self, IsTerminal, Read};
use std::path::Path;

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();

    if let Some(Commands::Config {
        action: ConfigAction::Init { force },
    }) = &cli.command
    {
        let path = Config::write_default(*force)?;
        let ui = Ui::new(cli.no_color, cli.quiet, false, false);
        ui.status(&format!(
            "Wrote default configuration to {}",
            path.display()
        ));
        return Ok(());
    }

    if let Some(Commands::Config {
        action: ConfigAction::Path,
    }) = &cli.command
    {
        println!("{}", Config::config_path()?.display());
        return Ok(());
    }

    let mut config = Config::load()?;
    config.apply_cli(&cli);

    if let Some(cmd) = cli.command {
        if !matches!(&cmd, Commands::Config { .. }) {
            config.validate()?;
        }
        let ui = Ui::new(
            cli.no_color,
            cli.quiet,
            !config.hide_thinking,
            config.show_stats,
        );
        let ollama = OllamaClient::new(config.host.clone(), config.request_timeout_secs)?;
        let web = WebClient::new(config.web_timeout_secs)?;
        return handle_subcommand(cmd, &ollama, &web, &config, &ui).await;
    }

    config.validate()?;

    let mut ui = Ui::new(
        cli.no_color,
        cli.quiet,
        !config.hide_thinking,
        config.show_stats,
    );

    let ollama = OllamaClient::new(config.host.clone(), config.request_timeout_secs)?;
    let web = WebClient::new(config.web_timeout_secs)?;

    let stdin_data = if !io::stdin().is_terminal() {
        let mut bytes = Vec::new();
        io::stdin()
            .read_to_end(&mut bytes)
            .context("Failed to read piped stdin")?;
        let text = decode_text(&bytes, "piped stdin")?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    } else {
        None
    };

    let mut file_blocks: Vec<String> = Vec::new();
    for path in &cli.files {
        file_blocks.push(read_attached_file(path, config.max_file_chars)?);
    }

    let prompt_arg = cli.prompt.join(" ").trim().to_string();
    let has_initial_input =
        !prompt_arg.is_empty() || stdin_data.is_some() || !file_blocks.is_empty();

    let mut messages: Vec<Message> = Vec::new();
    if !cli.raw {
        messages.push(Message::system(build_system_prompt(&config)));
    }

    if !has_initial_input {
        if !io::stdin().is_terminal() {
            bail!("No prompt provided on command line or stdin.");
        }
        return run_repl(&ollama, &web, &mut config, &mut ui, &mut messages, cli.raw).await;
    }

    let mut assembled_parts: Vec<String> = file_blocks;
    if let Some(piped) = stdin_data {
        let truncated = piped.chars().count() > config.max_file_chars;
        let capped = truncate_utf8(&piped, config.max_file_chars);
        let suffix = if truncated { "\n[stdin truncated]" } else { "" };
        if prompt_arg.is_empty() {
            assembled_parts.push(format!("{capped}{suffix}"));
        } else {
            let fence = code_fence_for(capped);
            assembled_parts.push(format!("Piped stdin:\n{fence}\n{capped}{suffix}\n{fence}"));
        }
    }

    let context_so_far = assembled_parts.join("\n\n");
    if config.search_mode == SearchMode::Always && !cli.raw {
        let search_query = if !prompt_arg.is_empty() {
            prompt_arg.as_str()
        } else {
            truncate_utf8(&context_so_far, 200)
        };
        if let Some(context) =
            presearch_context(&web, search_query, config.max_search_results, &ui).await
        {
            assembled_parts.push(format!(
                "Live web search context retrieved just now:\n\n{context}\n\n\
                 Using the live results above (and calling fetch_webpage if a snippet is missing details) when answering."
            ));
        }
    }
    if !prompt_arg.is_empty() {
        assembled_parts.push(prompt_arg.clone());
    }

    let final_user_msg = assembled_parts.join("\n\n");
    messages.push(Message::user(final_user_msg));

    {
        let rt = AgentRuntime {
            ollama: &ollama,
            web: &web,
            config: &config,
            ui: &ui,
        };
        run_agent_turn(&rt, &mut messages, cli.raw).await?;
    }

    if cli.chat {
        if !io::stdin().is_terminal() {
            ui.warn("Ignoring --chat because stdin is not an interactive terminal.");
        } else {
            run_repl(&ollama, &web, &mut config, &mut ui, &mut messages, cli.raw).await?;
        }
    }

    Ok(())
}

async fn handle_subcommand(
    cmd: Commands,
    ollama: &OllamaClient,
    web: &WebClient,
    config: &Config,
    ui: &Ui,
) -> Result<()> {
    match cmd {
        Commands::Models => {
            let models = ollama.list_models().await?;
            if models.is_empty() {
                println!("No local models found in Ollama at {}.", ollama.host());
                return Ok(());
            }
            println!(
                "{:<2} {:<30} {:>8}  {:<10} QUANT",
                "", "MODEL", "SIZE", "PARAMS"
            );
            for m in models {
                let marker = if m.name == config.model
                    || m.name.strip_suffix(":latest") == Some(config.model.as_str())
                {
                    "*"
                } else {
                    " "
                };
                let gb = m.size as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "{marker}  {:<30} {:>5.2} GB  {:<10} {}",
                    m.name, gb, m.details.parameter_size, m.details.quantization_level
                );
            }
        }

        Commands::Unload { model } => {
            let target = model.as_deref().unwrap_or(&config.model);
            ollama.unload_model(target).await?;
            ui.status(&format!("Unloaded '{target}' from VRAM."));
        }

        Commands::Search {
            query,
            max_results,
            fetch_top,
        } => {
            let q = query.join(" ");
            let results = web.search(&q, max_results).await?;
            print!("{}", crate::web::format_search_results(&q, &results));
            if fetch_top {
                if let Some(first) = results.first() {
                    ui.tool_call("fetch_webpage", &first.url);
                    match web.fetch_page(&first.url, config.max_webpage_chars).await {
                        Ok(page) => {
                            if page.title.is_empty() {
                                println!("=== {} ===", page.url);
                            } else {
                                println!("=== {} ({}) ===", page.url, page.title);
                            }
                            println!("{}", page.content);
                            if page.truncated {
                                ui.status("[page content truncated]");
                            }
                        }
                        Err(e) => ui.warn(&format!("Failed to fetch top result: {e}")),
                    }
                }
            }
        }

        Commands::Config { action } => match action {
            ConfigAction::Path => {
                println!("{}", Config::config_path()?.display());
            }
            ConfigAction::Init { force } => {
                let path = Config::write_default(force)?;
                ui.status(&format!(
                    "Wrote default configuration to {}",
                    path.display()
                ));
            }
            ConfigAction::Show => {
                let toml_out = toml::to_string_pretty(config)?;
                print!("{toml_out}");
            }
        },
    }
    Ok(())
}

pub fn build_system_prompt(config: &Config) -> String {
    if let Some(ref custom) = config.system_prompt {
        return custom.clone();
    }

    let now = Local::now();
    let date_str = now.format("%A, %B %d, %Y %H:%M %:z");
    let os = std::env::consts::OS;
    let shell_hint = if cfg!(windows) {
        "Windows PowerShell 7"
    } else {
        "POSIX shell"
    };

    let tool_rules = match config.search_mode {
        SearchMode::Off => {
            "You are running completely offline with no internet access. \
             Be concise, direct, and accurate. If asked about events after your knowledge cutoff, state clearly that you are offline."
        }
        SearchMode::Auto | SearchMode::Always => {
            "You have access to live web tools (`web_search` and `fetch_webpage`).\n\
             - Always call `web_search` for current events, sports scores/standings, software versions, prices, weather, or any fact you are not completely sure of.\n\
             - If search snippets lack full details (such as league tables, rankings, or documentation), call `fetch_webpage` on the most authoritative result URL.\n\
             - Never fabricate URLs, statistics, or recent events.\n\
             - When answering with web results, be concise and cite the source domain or URL naturally."
        }
    };

    let exec_rule = if config.allow_exec {
        "\nYou may propose a local shell command via `run_shell_command`. \
         The user must explicitly confirm every command; keep commands read-only and minimal unless asked otherwise."
    } else {
        ""
    };

    let no_think_rule = if !config.think {
        "\n/no_think"
    } else {
        ""
    };

    format!(
        "You are `ask`, a fast, accurate terminal assistant.\n\
         Current local date and time: {date_str}\n\
         Environment: {os} ({shell_hint})\n\
         {tool_rules}{exec_rule}{no_think_rule}\n\
         Format answers cleanly for a terminal: concise, concrete, no filler."
    )
}

pub fn read_attached_file(path: &Path, max_chars: usize) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("Failed to read file '{}'", path.display()))?;
    let raw = decode_text(&bytes, &format!("file '{}'", path.display()))?;
    let truncated = raw.chars().count() > max_chars;
    let slice = truncate_utf8(&raw, max_chars);
    let notice = if truncated {
        "\n[file truncated to fit context window]"
    } else {
        ""
    };
    let fence = code_fence_for(slice);
    Ok(format!(
        "File: {}\n{fence}\n{slice}{notice}\n{fence}",
        path.display()
    ))
}

fn decode_text(bytes: &[u8], source: &str) -> Result<String> {
    if let Some((encoding, bom_len)) = Encoding::for_bom(bytes) {
        let (decoded, _, _) = encoding.decode(&bytes[bom_len..]);
        return Ok(decoded.into_owned());
    }

    if bytes.iter().take(8192).any(|&b| b == 0) {
        bail!("{source} appears to be binary (contains NUL bytes); only text input is supported");
    }

    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(text.to_string()),
        Err(_) => Ok(String::from_utf8_lossy(bytes).into_owned()),
    }
}

fn code_fence_for(content: &str) -> String {
    let mut longest = 0usize;
    let mut current = 0usize;
    for ch in content.chars() {
        if ch == '`' {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat((longest + 1).max(3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_code_fences_longer_than_content_runs() {
        assert_eq!(code_fence_for("plain text"), "```");
        assert_eq!(code_fence_for("```"), "````");
        assert_eq!(code_fence_for("``````"), "```````");
    }

    #[test]
    fn decodes_utf8_and_utf16_input() {
        assert_eq!(decode_text(b"hello", "test").unwrap(), "hello");

        let mut utf16 = vec![0xFF, 0xFE];
        for unit in "hi".encode_utf16() {
            utf16.extend_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(decode_text(&utf16, "test").unwrap(), "hi");
    }

    #[test]
    fn rejects_binary_input() {
        assert!(decode_text(&[0, 1, 2, 3], "test").is_err());
    }

    #[test]
    fn system_prompt_mentions_offline_mode_and_exec() {
        let config = Config {
            search_mode: SearchMode::Off,
            allow_exec: true,
            ..Config::default()
        };
        let prompt = build_system_prompt(&config);
        assert!(prompt.contains("completely offline"));
        assert!(prompt.contains("run_shell_command"));
    }
}
