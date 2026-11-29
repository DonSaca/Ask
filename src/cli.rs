use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// Model decides when to search the web or fetch pages
    Auto,
    /// Always run a web search first and inject live results into context
    Always,
    /// Completely offline: disable all web tools and network search
    Off,
}

impl fmt::Display for SearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SearchMode::Auto => write!(f, "auto"),
            SearchMode::Always => write!(f, "always"),
            SearchMode::Off => write!(f, "off"),
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ask",
    version,
    about = "Fast local-first AI terminal assistant powered by Ollama with live web search",
    long_about = None
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Prompt text (omit in an interactive terminal to launch the REPL)
    #[arg(value_name = "PROMPT")]
    pub prompt: Vec<String>,

    /// Ollama model name (e.g. qwen3:4b, llama3.2, deepseek-r1:8b)
    #[arg(short = 'm', long = "model", env = "ASK_MODEL")]
    pub model: Option<String>,

    /// Ollama server URL
    #[arg(long = "host", env = "OLLAMA_HOST")]
    pub host: Option<String>,

    /// Stay in interactive chat mode (even after answering an initial prompt)
    #[arg(short = 'i', long = "chat")]
    pub chat: bool,

    /// Force a live web search before answering (shorthand for --search-mode always)
    #[arg(
        short = 's',
        long = "search",
        conflicts_with_all = ["no_search", "search_mode"]
    )]
    pub search: bool,

    /// Disable web search completely (shorthand for --search-mode off)
    #[arg(
        short = 'n',
        long = "no-search",
        conflicts_with_all = ["search", "search_mode"]
    )]
    pub no_search: bool,

    /// Explicit web search mode
    #[arg(long = "search-mode", value_enum)]
    pub search_mode: Option<SearchMode>,

    /// Enable reasoning/thinking trace for thinking-capable models
    #[arg(short = 't', long = "think", conflicts_with = "no_think")]
    pub think: bool,

    /// Disable reasoning/thinking trace
    #[arg(long = "no-think", conflicts_with = "think")]
    pub no_think: bool,

    /// Hide thinking trace output on stderr even when --think is enabled
    #[arg(long = "hide-thinking")]
    pub hide_thinking: bool,

    /// Attach one or more local files as context
    #[arg(short = 'f', long = "file", value_name = "PATH")]
    pub files: Vec<PathBuf>,

    /// Override the system prompt
    #[arg(long = "system")]
    pub system: Option<String>,

    /// Send raw prompt with no system prompt injection
    #[arg(long = "raw")]
    pub raw: bool,

    /// Sampling temperature (e.g. 0.0 to 1.5)
    #[arg(long = "temp")]
    pub temperature: Option<f64>,

    /// Context window size (num_ctx)
    #[arg(long = "ctx")]
    pub num_ctx: Option<u32>,

    /// Model keep-alive duration in Ollama (e.g. 5m, 30m, 0 to unload immediately)
    #[arg(long = "keep-alive")]
    pub keep_alive: Option<String>,

    /// Maximum agentic tool-calling rounds per turn
    #[arg(long = "max-rounds")]
    pub max_rounds: Option<usize>,

    /// Allow the assistant to propose local shell commands (always asks [y/N] confirmation)
    #[arg(long = "allow-exec")]
    pub allow_exec: bool,

    /// Print token throughput and latency metrics to stderr
    #[arg(long = "stats")]
    pub stats: bool,

    /// Suppress status and tool logs on stderr
    #[arg(short = 'q', long = "quiet")]
    pub quiet: bool,

    /// Disable ANSI color output
    #[arg(long = "no-color")]
    pub no_color: bool,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// List locally installed Ollama models
    Models,

    /// Immediately unload a model from GPU VRAM (keep_alive = 0)
    Unload {
        /// Model name to unload (defaults to configured model)
        #[arg(short = 'm', long = "model")]
        model: Option<String>,
    },

    /// Run a standalone web search from the terminal without invoking the LLM
    Search {
        /// Search query
        #[arg(required = true)]
        query: Vec<String>,

        /// Maximum number of results to display
        #[arg(short = 'k', long = "max-results", default_value_t = 6)]
        max_results: usize,

        /// Also fetch and display readable text from the top result
        #[arg(long = "fetch-top")]
        fetch_top: bool,
    },

    /// Manage persistent configuration
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Debug, Subcommand)]
pub enum ConfigAction {
    /// Print the active merged configuration
    Show,
    /// Create a default config.toml file
    Init {
        /// Overwrite an existing config.toml
        #[arg(long = "force")]
        force: bool,
    },
    /// Print the path to config.toml
    Path,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("CLI should parse")
    }

    #[test]
    fn parses_prompt_and_global_flags() {
        let cli = parse(&[
            "ask",
            "-m",
            "llama3.2",
            "--host",
            "localhost:11434",
            "-i",
            "-t",
            "--hide-thinking",
            "--raw",
            "--temp",
            "0.7",
            "--ctx",
            "4096",
            "--keep-alive",
            "0",
            "--max-rounds",
            "3",
            "--allow-exec",
            "--stats",
            "-q",
            "--no-color",
            "--system",
            "be brief",
            "hello",
            "world",
        ]);

        assert_eq!(cli.model.as_deref(), Some("llama3.2"));
        assert_eq!(cli.host.as_deref(), Some("localhost:11434"));
        assert!(cli.chat);
        assert!(cli.think);
        assert!(cli.hide_thinking);
        assert!(cli.raw);
        assert_eq!(cli.temperature, Some(0.7));
        assert_eq!(cli.num_ctx, Some(4096));
        assert_eq!(cli.keep_alive.as_deref(), Some("0"));
        assert_eq!(cli.max_rounds, Some(3));
        assert!(cli.allow_exec);
        assert!(cli.stats);
        assert!(cli.quiet);
        assert!(cli.no_color);
        assert_eq!(cli.system.as_deref(), Some("be brief"));
        assert_eq!(cli.prompt, vec!["hello", "world"]);
        assert!(cli.command.is_none());
    }

    #[test]
    fn parses_search_shorthands() {
        let cli = parse(&["ask", "-s", "latest news"]);
        assert!(cli.search);
        assert!(!cli.no_search);
        assert_eq!(cli.search_mode, None);

        let cli = parse(&["ask", "-n", "offline question"]);
        assert!(!cli.search);
        assert!(cli.no_search);
    }

    #[test]
    fn parses_explicit_search_mode() {
        let cli = parse(&["ask", "--search-mode", "off", "question"]);
        assert_eq!(cli.search_mode, Some(SearchMode::Off));
        assert_eq!(SearchMode::Off.to_string(), "off");
    }

    #[test]
    fn rejects_conflicting_flags() {
        assert!(Cli::try_parse_from(["ask", "-s", "-n", "x"]).is_err());
        assert!(Cli::try_parse_from(["ask", "-s", "--search-mode", "auto", "x"]).is_err());
        assert!(Cli::try_parse_from(["ask", "-n", "--search-mode", "auto", "x"]).is_err());
        assert!(Cli::try_parse_from(["ask", "-t", "--no-think", "x"]).is_err());
    }

    #[test]
    fn parses_multiple_files() {
        let cli = parse(&["ask", "-f", "a.rs", "-f", "b.rs", "review"]);
        assert_eq!(
            cli.files,
            vec![PathBuf::from("a.rs"), PathBuf::from("b.rs")]
        );
        assert_eq!(cli.prompt, vec!["review"]);
    }

    #[test]
    fn parses_models_and_unload_subcommands() {
        let cli = parse(&["ask", "models"]);
        assert!(matches!(cli.command, Some(Commands::Models)));

        let cli = parse(&["ask", "unload", "-m", "qwen3:4b"]);
        match cli.command {
            Some(Commands::Unload { model }) => {
                assert_eq!(model.as_deref(), Some("qwen3:4b"));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_search_subcommand() {
        let cli = parse(&["ask", "search", "rust", "async", "-k", "3", "--fetch-top"]);
        match cli.command {
            Some(Commands::Search {
                query,
                max_results,
                fetch_top,
            }) => {
                assert_eq!(query, vec!["rust", "async"]);
                assert_eq!(max_results, 3);
                assert!(fetch_top);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        assert!(Cli::try_parse_from(["ask", "search"]).is_err());
    }

    #[test]
    fn parses_config_subcommands() {
        let cli = parse(&["ask", "config", "show"]);
        assert!(matches!(
            cli.command,
            Some(Commands::Config {
                action: ConfigAction::Show
            })
        ));

        let cli = parse(&["ask", "config", "path"]);
        assert!(matches!(
            cli.command,
            Some(Commands::Config {
                action: ConfigAction::Path
            })
        ));

        let cli = parse(&["ask", "config", "init", "--force"]);
        match cli.command {
            Some(Commands::Config {
                action: ConfigAction::Init { force },
            }) => assert!(force),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_empty_invocation() {
        let cli = parse(&["ask"]);
        assert!(cli.command.is_none());
        assert!(cli.prompt.is_empty());
        assert!(!cli.chat);
        assert!(!cli.search);
        assert!(!cli.no_search);
        assert!(!cli.raw);
    }
}
