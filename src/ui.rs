use crate::cli::SearchMode;
use crate::ollama::ChatStats;
use std::io::{self, IsTerminal, Write};

#[derive(Debug, Clone)]
pub struct Ui {
    pub color_stderr: bool,
    pub quiet: bool,
    pub show_thinking: bool,
    pub show_stats: bool,
}

impl Ui {
    pub fn new(no_color: bool, quiet: bool, show_thinking: bool, show_stats: bool) -> Self {
        let env_no_color = std::env::var_os("NO_COLOR").is_some();
        let allow_color = !no_color && !env_no_color;
        Self {
            color_stderr: allow_color && io::stderr().is_terminal(),
            quiet,
            show_thinking,
            show_stats,
        }
    }

    pub fn status(&self, msg: &str) {
        if self.quiet {
            return;
        }
        if self.color_stderr {
            eprintln!("\x1b[2m{msg}\x1b[0m");
        } else {
            eprintln!("{msg}");
        }
    }

    pub fn info(&self, msg: &str) {
        if self.color_stderr {
            eprintln!("\x1b[36m{msg}\x1b[0m");
        } else {
            eprintln!("{msg}");
        }
    }

    pub fn warn(&self, msg: &str) {
        if self.color_stderr {
            eprintln!("\x1b[33mwarning:\x1b[0m {msg}");
        } else {
            eprintln!("warning: {msg}");
        }
    }

    pub fn error(&self, msg: &str) {
        if self.color_stderr {
            eprintln!("\x1b[31merror:\x1b[0m {msg}");
        } else {
            eprintln!("error: {msg}");
        }
    }

    pub fn tool_call(&self, name: &str, detail: &str) {
        if self.quiet {
            return;
        }
        if self.color_stderr {
            eprintln!("\x1b[2;36m[{name}]\x1b[0m \x1b[2m{detail}\x1b[0m");
        } else {
            eprintln!("[{name}] {detail}");
        }
    }

    pub fn thinking_start(&self) {
        if !self.show_thinking || self.quiet {
            return;
        }
        if self.color_stderr {
            eprintln!("\x1b[2;3m--- thinking ---");
        } else {
            eprintln!("--- thinking ---");
        }
        let _ = io::stderr().flush();
    }

    pub fn thinking_token(&self, token: &str) {
        if !self.show_thinking || self.quiet {
            return;
        }
        eprint!("{token}");
        let _ = io::stderr().flush();
    }

    pub fn thinking_end(&self) {
        if !self.show_thinking || self.quiet {
            return;
        }
        if self.color_stderr {
            eprintln!("\n--- end thinking ---\x1b[0m\n");
        } else {
            eprintln!("\n--- end thinking ---\n");
        }
    }

    pub fn content_token(&self, token: &str) {
        let mut out = io::stdout().lock();
        let _ = out.write_all(token.as_bytes());
        let _ = out.flush();
    }

    pub fn finish_content_line(&self) {
        let mut out = io::stdout().lock();
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }

    pub fn print_stats(&self, stats: &ChatStats) {
        if !self.show_stats || self.quiet {
            return;
        }
        let mut parts: Vec<String> = Vec::new();
        if let Some(tok_s) = stats.decode_tok_per_sec() {
            parts.push(format!("{tok_s:.1} tok/s"));
        }
        if let Some(eval) = stats.eval_count {
            parts.push(format!("{eval} gen"));
        }
        if let Some(prompt) = stats.prompt_eval_count {
            parts.push(format!("{prompt} prompt"));
        }
        if let Some(load_ms) = stats.load_duration.map(|ns| ns as f64 / 1_000_000.0) {
            if load_ms >= 100.0 {
                parts.push(format!("load {:.2}s", load_ms / 1000.0));
            }
        }
        if let Some(total_s) = stats.total_duration.map(|ns| ns as f64 / 1_000_000_000.0) {
            parts.push(format!("total {total_s:.2}s"));
        }
        if parts.is_empty() {
            return;
        }
        let line = format!("[stats: {}]", parts.join(" | "));
        if self.color_stderr {
            eprintln!("\x1b[2m{line}\x1b[0m");
        } else {
            eprintln!("{line}");
        }
    }

    pub fn repl_banner(&self, model: &str, search_mode: SearchMode, think: bool) {
        if self.quiet {
            return;
        }
        let flags = format!(
            "model={model} | search={search_mode} | think={}",
            if think { "on" } else { "off" }
        );
        if self.color_stderr {
            eprintln!("\x1b[1;36mask\x1b[0m \x1b[2m({flags})\x1b[0m");
            eprintln!("\x1b[2mType /help for commands, end a line with \\ for multiline, Ctrl+C to cancel, Ctrl+D to exit.\x1b[0m\n");
        } else {
            eprintln!("ask ({flags})");
            eprintln!("Type /help for commands, end a line with \\ for multiline, Ctrl+C to cancel, Ctrl+D to exit.\n");
        }
    }

    pub fn repl_prompt(&self, model: &str) -> String {
        // Plain text prompt prevents cursor-width glitches on Windows ConPTY
        format!("ask [{model}]> ")
    }
}
