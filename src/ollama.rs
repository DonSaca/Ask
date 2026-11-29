use crate::ui::Ui;
use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

const MAX_NDJSON_LINE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
            thinking: None,
            tool_calls: None,
            tool_name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            thinking: None,
            tool_calls: None,
            tool_name: None,
        }
    }

    pub fn tool(tool_name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: content.into(),
            thinking: None,
            tool_calls: None,
            tool_name: Some(tool_name.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ModelOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ChatParams {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Option<Vec<Value>>,
    pub think: Option<bool>,
    pub keep_alive: String,
    pub options: ModelOptions,
}

#[derive(Debug, Serialize)]
struct WireChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<Value>,
    options: &'a ModelOptions,
}

#[derive(Debug, Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<ChunkMessage>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    total_duration: Option<u64>,
    #[serde(default)]
    load_duration: Option<u64>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    prompt_eval_duration: Option<u64>,
    #[serde(default)]
    eval_count: Option<u64>,
    #[serde(default)]
    eval_duration: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ChunkMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatStats {
    pub total_duration: Option<u64>,
    pub load_duration: Option<u64>,
    pub prompt_eval_count: Option<u64>,
    pub prompt_eval_duration: Option<u64>,
    pub eval_count: Option<u64>,
    pub eval_duration: Option<u64>,
}

impl ChatStats {
    pub fn decode_tok_per_sec(&self) -> Option<f64> {
        let count = self.eval_count?;
        let dur_ns = self.eval_duration?;
        if dur_ns == 0 {
            return None;
        }
        Some(count as f64 / (dur_ns as f64 / 1_000_000_000.0))
    }
}

#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub message: Message,
    pub stats: ChatStats,
    pub interrupted: bool,
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<ModelInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub details: ModelDetails,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelDetails {
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
}

#[derive(Clone)]
pub struct OllamaClient {
    host: String,
    client: reqwest::Client,
}

impl OllamaClient {
    pub fn new(host: String, timeout_secs: u64) -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()
            .context("Failed to construct Ollama HTTP client")?;
        Ok(Self { host, client })
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/api/tags", self.host);
        let resp = self.client.get(&url).send().await.map_err(|e| {
            anyhow!(
                "Could not connect to Ollama at {} ({e}). Is Ollama running? Try: ollama serve",
                self.host
            )
        })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("Ollama /api/tags failed with HTTP {status}: {body}");
        }

        let parsed: TagsResponse = resp
            .json()
            .await
            .context("Failed to decode Ollama /api/tags response")?;
        let mut models = parsed.models;
        models.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(models)
    }

    pub async fn unload_model(&self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            bail!("Model name cannot be empty");
        }
        let url = format!("{}/api/generate", self.host);
        let resp = self
            .client
            .post(&url)
            .json(&json!({
                "model": model,
                "keep_alive": 0
            }))
            .send()
            .await
            .map_err(|e| {
                anyhow!(
                    "Could not connect to Ollama at {} ({e}). Is Ollama running?",
                    self.host
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "Failed to unload model '{model}' (HTTP {status}): {}",
                extract_ollama_error(&body)
            );
        }
        Ok(())
    }

    pub async fn stream_chat(&self, params: &ChatParams, ui: &Ui) -> Result<StreamOutcome> {
        if params.model.trim().is_empty() {
            bail!("Model name cannot be empty");
        }

        let url = format!("{}/api/chat", self.host);
        let keep_alive_val = parse_keep_alive(&params.keep_alive);

        let mut think_opt = params.think;
        let think_was_requested = think_opt == Some(true);
        let mut tools_opt = params.tools.as_deref();

        let resp = {
            let mut chosen_resp = None;
            for _ in 0..3 {
                let req_body = WireChatRequest {
                    model: &params.model,
                    messages: &params.messages,
                    stream: true,
                    tools: tools_opt,
                    think: think_opt,
                    keep_alive: keep_alive_val.clone(),
                    options: &params.options,
                };

                let r = self
                    .client
                    .post(&url)
                    .json(&req_body)
                    .send()
                    .await
                    .map_err(|e| {
                        anyhow!(
                            "Could not connect to Ollama at {} ({e}). Is Ollama running? Try: ollama serve",
                            self.host
                        )
                    })?;

                if r.status().is_success() {
                    chosen_resp = Some(r);
                    break;
                }

                let status = r.status();
                let body = r.text().await.unwrap_or_default();
                let err_msg = extract_ollama_error(&body);
                let err_lower = err_msg.to_lowercase();

                if status.as_u16() == 400
                    && (err_lower.contains("does not support thinking")
                        || err_lower.contains("does not support think"))
                    && think_opt.is_some()
                {
                    if think_was_requested {
                        ui.warn(&format!(
                            "Model '{}' does not support the thinking parameter; retrying without it.",
                            params.model
                        ));
                    }
                    think_opt = None;
                    continue;
                }

                if status.as_u16() == 400
                    && (err_lower.contains("does not support tools")
                        || err_lower.contains("does not support tool"))
                    && tools_opt.is_some()
                {
                    ui.warn(&format!(
                        "Model '{}' does not support native tool calling; continuing without tools.",
                        params.model
                    ));
                    tools_opt = None;
                    continue;
                }

                if status.as_u16() == 404 && err_lower.contains("not found") {
                    bail!(
                        "Model '{}' is not installed in Ollama. Pull it with:\n  ollama pull {}",
                        params.model,
                        params.model
                    );
                }

                bail!("Ollama API error (HTTP {status}): {err_msg}");
            }

            chosen_resp
                .ok_or_else(|| anyhow!("Ollama request failed after capability fallbacks"))?
        };

        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::with_capacity(8192);

        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut tool_calls_acc: Vec<ToolCall> = Vec::new();
        let mut stats = ChatStats::default();

        let mut in_thinking = false;
        let mut printed_content = false;
        let mut interrupted = false;

        let mut ctrl_c: Pin<Box<dyn Future<Output = std::io::Result<()>> + Send>> =
            Box::pin(tokio::signal::ctrl_c());

        loop {
            let next_chunk = tokio::select! {
                biased;
                res = &mut ctrl_c => {
                    match res {
                        Ok(()) => {
                            interrupted = true;
                            break;
                        }
                        Err(e) => {
                            ui.warn(&format!("Failed to listen for Ctrl+C: {e}"));
                            ctrl_c = Box::pin(std::future::pending::<std::io::Result<()>>());
                            continue;
                        }
                    }
                }
                item = stream.next() => item,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let bytes = chunk_res.context("Stream error while receiving Ollama response")?;
            buf.extend_from_slice(&bytes);

            let mut start = 0usize;
            while let Some(rel) = buf[start..].iter().position(|&b| b == b'\n') {
                let end = start + rel;
                if end - start > MAX_NDJSON_LINE_BYTES {
                    bail!("Ollama sent an NDJSON line larger than the safety limit");
                }
                let line = String::from_utf8_lossy(&buf[start..end]);
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    process_chunk_line(
                        trimmed,
                        ui,
                        &mut content_acc,
                        &mut thinking_acc,
                        &mut tool_calls_acc,
                        &mut stats,
                        &mut in_thinking,
                        &mut printed_content,
                    )?;
                }
                start = end + 1;
            }
            if start > 0 {
                buf.drain(..start);
            }
            if buf.len() > MAX_NDJSON_LINE_BYTES {
                bail!("Ollama sent an NDJSON line larger than the safety limit");
            }
        }

        if !interrupted && !buf.is_empty() {
            let tail = String::from_utf8_lossy(&buf);
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                process_chunk_line(
                    trimmed,
                    ui,
                    &mut content_acc,
                    &mut thinking_acc,
                    &mut tool_calls_acc,
                    &mut stats,
                    &mut in_thinking,
                    &mut printed_content,
                )?;
            }
        }

        if in_thinking {
            ui.thinking_end();
        }
        if printed_content && !content_acc.ends_with('\n') {
            ui.finish_content_line();
        }
        if interrupted {
            ui.status("[interrupted]");
        }

        let message = Message {
            role: "assistant".to_string(),
            content: content_acc,
            thinking: if thinking_acc.is_empty() {
                None
            } else {
                Some(thinking_acc)
            },
            tool_calls: if tool_calls_acc.is_empty() {
                None
            } else {
                Some(tool_calls_acc)
            },
            tool_name: None,
        };

        Ok(StreamOutcome {
            message,
            stats,
            interrupted,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn process_chunk_line(
    line: &str,
    ui: &Ui,
    content_acc: &mut String,
    thinking_acc: &mut String,
    tool_calls_acc: &mut Vec<ToolCall>,
    stats: &mut ChatStats,
    in_thinking: &mut bool,
    printed_content: &mut bool,
) -> Result<()> {
    let chunk: ChatChunk = serde_json::from_str(line)
        .with_context(|| format!("Failed to parse Ollama NDJSON chunk: {line}"))?;

    if let Some(err) = chunk.error {
        bail!("Ollama stream error: {err}");
    }

    if let Some(msg) = chunk.message {
        if let Some(think_delta) = msg.thinking {
            if !think_delta.is_empty() {
                if !*in_thinking {
                    *in_thinking = true;
                    ui.thinking_start();
                }
                thinking_acc.push_str(&think_delta);
                ui.thinking_token(&think_delta);
            }
        }

        if !msg.content.is_empty() {
            let cleaned = strip_think_tags(&msg.content);
            if *in_thinking {
                *in_thinking = false;
                ui.thinking_end();
            }
            content_acc.push_str(&cleaned);
            ui.content_token(&cleaned);
            *printed_content = true;
        }

        if let Some(tcs) = msg.tool_calls {
            if !tcs.is_empty() {
                if *in_thinking {
                    *in_thinking = false;
                    ui.thinking_end();
                }
                tool_calls_acc.extend(tcs);
            }
        }
    }

    if chunk.done {
        if let Some(value) = chunk.total_duration {
            stats.total_duration = Some(value);
        }
        if let Some(value) = chunk.load_duration {
            stats.load_duration = Some(value);
        }
        if let Some(value) = chunk.prompt_eval_count {
            stats.prompt_eval_count = Some(value);
        }
        if let Some(value) = chunk.prompt_eval_duration {
            stats.prompt_eval_duration = Some(value);
        }
        if let Some(value) = chunk.eval_count {
            stats.eval_count = Some(value);
        }
        if let Some(value) = chunk.eval_duration {
            stats.eval_duration = Some(value);
        }
    }

    Ok(())
}

fn parse_keep_alive(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(num) = trimmed.parse::<i64>() {
        Some(json!(num))
    } else {
        Some(Value::String(trimmed.to_string()))
    }
}

fn extract_ollama_error(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        if let Some(msg) = v.get("error").and_then(|e| e.as_str()) {
            return crate::config::truncate_utf8(msg, 2000).to_string();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "Unknown error".to_string()
    } else {
        crate::config::truncate_utf8(trimmed, 2000).to_string()
    }
}

/// Strip the first `ìn...\]` tag pair from `content`.
/// Returns the content with that tag pair removed (and the text inside discarded).
/// This does not handle split‑tag boundaries across arbitrary chunk boundaries;
/// a stateful parser maintaining a buffer would be required for that.
fn strip_think_tags(content: &str) -> String {
    if let Some(idx) = content.find("ìn") {
        let after = &content[idx+1..];
        if let Some(end) = after.find("]") {
            return content[..idx].to_string() + &after[end + 1..];
        }
    }
    content.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keep_alive_values() {
        assert_eq!(parse_keep_alive("0"), Some(json!(0)));
        assert_eq!(parse_keep_alive(" -1 "), Some(json!(-1)));
        assert_eq!(parse_keep_alive("5m"), Some(json!("5m")));
        assert_eq!(parse_keep_alive("0s"), Some(json!("0s")));
        assert_eq!(parse_keep_alive("1h30m"), Some(json!("1h30m")));
        assert_eq!(parse_keep_alive("1.5"), Some(json!("1.5")));
        assert_eq!(parse_keep_alive(""), None);
        assert_eq!(parse_keep_alive("   "), None);
    }

    #[test]
    fn extracts_ollama_error_messages() {
        assert_eq!(
            extract_ollama_error(r#"{"error":"model not found"}"#),
            "model not found"
        );
        assert_eq!(extract_ollama_error("plain failure"), "plain failure");
        assert_eq!(extract_ollama_error("   "), "Unknown error");
    }

    #[test]
    fn computes_decode_tokens_per_second() {
        let stats = ChatStats {
            eval_count: Some(100),
            eval_duration: Some(2_000_000_000),
            ..ChatStats::default()
        };
        let tok_s = stats.decode_tok_per_sec().unwrap();
        assert!((tok_s - 50.0).abs() < 1e-9);

        let zero_duration = ChatStats {
            eval_count: Some(10),
            eval_duration: Some(0),
            ..ChatStats::default()
        };
        assert_eq!(zero_duration.decode_tok_per_sec(), None);
    }

    #[test]
    fn serializes_messages_without_empty_optional_fields() {
        let message = Message::user("hello");
        let json = serde_json::to_string(&message).unwrap();
        assert!(json.contains("\"role\":\"user\""));
        assert!(json.contains("\"content\":\"hello\""));
        assert!(!json.contains("thinking"));
        assert!(!json.contains("tool_calls"));
    }
}
