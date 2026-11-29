use crate::cli::{Cli, SearchMode};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

pub const DEFAULT_HOST: &str = "http://127.0.0.1:11434";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub host: String,
    pub model: String,
    pub search_mode: SearchMode,
    pub think: bool,
    pub hide_thinking: bool,
    pub num_ctx: u32,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub keep_alive: String,
    pub max_tool_rounds: usize,
    pub max_search_results: usize,
    pub max_webpage_chars: usize,
    pub max_file_chars: usize,
    pub request_timeout_secs: u64,
    pub web_timeout_secs: u64,
    pub show_stats: bool,
    pub allow_exec: bool,
    pub system_prompt: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            model: "qwen3:4b".to_string(),
            search_mode: SearchMode::Auto,
            think: false,
            hide_thinking: false,
            num_ctx: 8192,
            temperature: Some(0.4),
            top_p: None,
            keep_alive: "5m".to_string(),
            max_tool_rounds: 5,
            max_search_results: 6,
            max_webpage_chars: 6000,
            max_file_chars: 24_000,
            request_timeout_secs: 300,
            web_timeout_secs: 15,
            show_stats: false,
            allow_exec: false,
            system_prompt: None,
        }
    }
}

impl Config {
    pub fn config_path() -> Result<PathBuf> {
        let base = dirs::config_dir()
            .ok_or_else(|| anyhow!("Could not determine user config directory"))?;
        Ok(base.join("ask").join("config.toml"))
    }

    pub fn history_path() -> Result<PathBuf> {
        let base = dirs::data_local_dir()
            .or_else(dirs::config_dir)
            .ok_or_else(|| anyhow!("Could not determine user data directory"))?;
        Ok(base.join("ask").join("history.txt"))
    }

    pub fn load() -> Result<Self> {
        let path = Self::config_path()?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config file at {}", path.display()))?;
        let mut cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML config at {}", path.display()))?;
        cfg.host = normalize_host(&cfg.host);
        Ok(cfg)
    }

    pub fn write_default(force: bool) -> Result<PathBuf> {
        let path = Self::config_path()?;
        if path.exists() && !force {
            bail!(
                "Config already exists at {} (use --force to overwrite)",
                path.display()
            );
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create config directory {}", parent.display())
            })?;
        }
        let content = toml::to_string_pretty(&Self::default())
            .context("Failed to serialize default config")?;
        fs::write(&path, content)
            .with_context(|| format!("Failed to write config file at {}", path.display()))?;
        Ok(path)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty() {
            bail!("Model name cannot be empty");
        }
        if self.host.trim().is_empty() {
            bail!("Ollama host cannot be empty");
        }
        if self.num_ctx == 0 {
            bail!("num_ctx must be greater than 0");
        }
        if let Some(temp) = self.temperature {
            if !temp.is_finite() || !(0.0..=2.0).contains(&temp) {
                bail!("temperature must be a finite value between 0.0 and 2.0");
            }
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
                bail!("top_p must be a finite value between 0.0 and 1.0");
            }
        }
        if self.request_timeout_secs == 0 {
            bail!("request_timeout_secs must be greater than 0");
        }
        if self.web_timeout_secs == 0 {
            bail!("web_timeout_secs must be greater than 0");
        }
        if self.max_file_chars == 0 {
            bail!("max_file_chars must be greater than 0");
        }
        Ok(())
    }

    pub fn apply_cli(&mut self, cli: &Cli) {
        if let Some(ref host) = cli.host {
            self.host = normalize_host(host);
        } else {
            self.host = normalize_host(&self.host);
        }

        if let Some(ref model) = cli.model {
            self.model = model.trim().to_string();
        }

        if cli.search {
            self.search_mode = SearchMode::Always;
        } else if cli.no_search {
            self.search_mode = SearchMode::Off;
        } else if let Some(mode) = cli.search_mode {
            self.search_mode = mode;
        }

        if cli.think {
            self.think = true;
        } else if cli.no_think {
            self.think = false;
        }

        if cli.hide_thinking {
            self.hide_thinking = true;
        }

        if let Some(temp) = cli.temperature {
            self.temperature = Some(temp);
        }

        if let Some(ctx) = cli.num_ctx {
            self.num_ctx = ctx;
        }

        if let Some(ref ka) = cli.keep_alive {
            self.keep_alive = ka.trim().to_string();
        }

        if let Some(rounds) = cli.max_rounds {
            self.max_tool_rounds = rounds.max(2);
        }

        if cli.allow_exec {
            self.allow_exec = true;
        }

        if cli.stats {
            self.show_stats = true;
        }

        if let Some(ref sys) = cli.system {
            self.system_prompt = Some(sys.clone());
        }
    }
}

pub fn normalize_host(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_HOST.to_string();
    }

    let lower = trimmed.to_ascii_lowercase();
    let candidate = if lower.starts_with("http://") {
        format!("http://{}", &trimmed[7..])
    } else if lower.starts_with("https://") {
        format!("https://{}", &trimmed[8..])
    } else {
        format!("http://{trimmed}")
    };

    let candidate = candidate.trim_end_matches('/').to_string();
    if candidate.is_empty() || candidate == "http:" || candidate == "https:" {
        DEFAULT_HOST.to_string()
    } else {
        candidate
    }
}

pub fn truncate_utf8(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_host_without_scheme() {
        assert_eq!(normalize_host("127.0.0.1:11434"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("localhost:11434/"), "http://localhost:11434");
        assert_eq!(
            normalize_host("  localhost:11434///  "),
            "http://localhost:11434"
        );
    }

    #[test]
    fn normalizes_host_with_scheme() {
        assert_eq!(
            normalize_host("http://127.0.0.1:11434/"),
            "http://127.0.0.1:11434"
        );
        assert_eq!(
            normalize_host("https://ollama.example.com/"),
            "https://ollama.example.com"
        );
        assert_eq!(
            normalize_host("HTTP://localhost:11434"),
            "http://localhost:11434"
        );
    }

    #[test]
    fn normalizes_empty_or_invalid_host_to_default() {
        assert_eq!(normalize_host(""), DEFAULT_HOST);
        assert_eq!(normalize_host("   "), DEFAULT_HOST);
        assert_eq!(normalize_host("http://"), DEFAULT_HOST);
        assert_eq!(normalize_host("https://"), DEFAULT_HOST);
    }

    #[test]
    fn truncates_ascii_safely() {
        assert_eq!(truncate_utf8("hello", 3), "hel");
        assert_eq!(truncate_utf8("hello", 10), "hello");
        assert_eq!(truncate_utf8("hello", 0), "");
        assert_eq!(truncate_utf8("", 5), "");
    }

    #[test]
    fn truncates_multibyte_utf8_on_char_boundaries() {
        assert_eq!(truncate_utf8("héllo", 2), "hé");
        assert_eq!(truncate_utf8("日本語", 2), "日本");
        assert_eq!(truncate_utf8("a😀b", 2), "a😀");
        assert_eq!(truncate_utf8("😀😀", 1), "😀");
    }

    #[test]
    fn default_config_is_valid() {
        Config::default().validate().unwrap();
    }
}
