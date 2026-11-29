use crate::config::truncate_utf8;
use anyhow::{anyhow, bail, Context, Result};
use encoding_rs::Encoding;
use futures_util::StreamExt;
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, CONTENT_TYPE, REFERER};
use reqwest::redirect::Policy;
use scraper::{ElementRef, Html, Node, Selector};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::time::Duration;
use url::{form_urlencoded, Url};

const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
    (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const MAX_DOWNLOAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_SEARCH_RESULTS: usize = 10;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct FetchedPage {
    pub url: String,
    pub title: String,
    pub content: String,
    pub truncated: bool,
}

#[derive(Clone)]
pub struct WebClient {
    client: reqwest::Client,
}

impl WebClient {
    pub fn new(timeout_secs: u64) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs.max(1)))
            .redirect(Policy::limited(5))
            .build()
            .context("Failed to construct HTTP client for web search")?;
        Ok(Self { client })
    }

    pub async fn search(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            bail!("Search query cannot be empty");
        }
        let limit = max_results.clamp(1, MAX_SEARCH_RESULTS);

        let mut html_error = None;
        match self.search_ddg_html(trimmed, limit).await {
            Ok(results) => {
                let results = dedupe_results(results, limit);
                if !results.is_empty() {
                    return Ok(results);
                }
            }
            Err(err) => html_error = Some(err),
        }

        match self.search_ddg_lite(trimmed, limit).await {
            Ok(results) => Ok(dedupe_results(results, limit)),
            Err(lite_error) => match html_error {
                Some(html_error) => Err(anyhow!(
                    "DuckDuckGo HTML search failed ({html_error}); Lite search also failed ({lite_error})"
                )),
                None => Err(lite_error),
            },
        }
    }

    async fn search_ddg_html(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        let body_form: String = form_urlencoded::Serializer::new(String::new())
            .append_pair("q", query)
            .append_pair("kl", "wt-wt")
            .finish();

        let mut last_err = anyhow!("DuckDuckGo HTML search failed");
        for attempt in 0..3u32 {
            let resp = self
                .client
                .post("https://html.duckduckgo.com/html/")
                .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
                .header(ACCEPT, "text/html,application/xhtml+xml")
                .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9")
                .header(REFERER, "https://duckduckgo.com/")
                .body(body_form.clone())
                .send()
                .await;

            match resp {
                Ok(r) => {
                    let status = r.status();
                    if status.as_u16() == 202 || status.as_u16() == 429 || status.is_server_error()
                    {
                        last_err = anyhow!("DuckDuckGo HTML returned HTTP {status}");
                        if attempt < 2 {
                            let delay_ms = 900 * (1u64 << attempt);
                            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                            continue;
                        }
                        break;
                    }
                    if !status.is_success() {
                        bail!("DuckDuckGo HTML returned HTTP {status}");
                    }
                    let html = r
                        .text()
                        .await
                        .context("Failed to read DuckDuckGo HTML body")?;
                    return Ok(parse_ddg_html(&html, max_results));
                }
                Err(e) => {
                    last_err = e.into();
                    if attempt < 2 {
                        tokio::time::sleep(Duration::from_millis(700)).await;
                    }
                }
            }
        }
        Err(last_err)
    }

    async fn search_ddg_lite(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        let body_form: String = form_urlencoded::Serializer::new(String::new())
            .append_pair("q", query)
            .finish();

        let mut last_err = anyhow!("DuckDuckGo Lite search failed");
        for attempt in 0..2u32 {
            let resp = self
                .client
                .post("https://lite.duckduckgo.com/lite/")
                .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
                .header(ACCEPT, "text/html,application/xhtml+xml")
                .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9")
                .header(REFERER, "https://lite.duckduckgo.com/")
                .body(body_form.clone())
                .send()
                .await;

            match resp {
                Ok(r) => {
                    let status = r.status();
                    if status.as_u16() == 202 || status.as_u16() == 429 || status.is_server_error()
                    {
                        last_err = anyhow!("DuckDuckGo Lite returned HTTP {status}");
                        if attempt == 0 {
                            tokio::time::sleep(Duration::from_millis(800)).await;
                            continue;
                        }
                        break;
                    }
                    if !status.is_success() {
                        bail!("DuckDuckGo Lite returned HTTP {status}");
                    }
                    let html = r
                        .text()
                        .await
                        .context("Failed to read DuckDuckGo Lite response")?;
                    return Ok(parse_ddg_lite(&html, max_results));
                }
                Err(e) => {
                    last_err = e.into();
                    if attempt == 0 {
                        tokio::time::sleep(Duration::from_millis(700)).await;
                    }
                }
            }
        }
        Err(last_err)
    }

    pub async fn fetch_page(&self, raw_url: &str, max_chars: usize) -> Result<FetchedPage> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            bail!("URL cannot be empty");
        }
        let parsed = Url::parse(trimmed).with_context(|| format!("Invalid URL: {raw_url}"))?;
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            bail!("Only http:// and https:// URLs are allowed");
        }
        if parsed.host_str().is_none() {
            bail!("URL must include a host");
        }

        let resp = self
            .client
            .get(parsed.clone())
            .header(
                ACCEPT,
                "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
            )
            .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9")
            .send()
            .await
            .with_context(|| format!("Failed to fetch {parsed}"))?;

        if !resp.status().is_success() {
            bail!("HTTP {} while fetching {parsed}", resp.status());
        }

        let final_url = resp.url().to_string();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();

        let mut bytes: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut download_truncated = false;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("Error while reading webpage stream")?;
            let remaining = MAX_DOWNLOAD_BYTES.saturating_sub(bytes.len());
            if remaining == 0 {
                download_truncated = true;
                break;
            }
            if chunk.len() > remaining {
                bytes.extend_from_slice(&chunk[..remaining]);
                download_truncated = true;
                break;
            }
            bytes.extend_from_slice(&chunk);
        }

        if bytes.is_empty() {
            bail!("Received an empty response body from {final_url}");
        }

        let body = decode_body(&bytes, &content_type);
        if body.chars().take(8192).any(|c| c == '\0') {
            bail!("Response from {final_url} appears to be binary; only HTML and text pages are supported");
        }

        let limit = max_chars.clamp(500, 20_000);
        let mut is_html =
            content_type.contains("text/html") || content_type.contains("application/xhtml+xml");
        let is_text = !is_html
            && (content_type.starts_with("text/")
                || content_type.contains("application/json")
                || content_type.contains("application/xml"));

        if !is_text && !is_html {
            if content_type.is_empty() || content_type.contains("application/octet-stream") {
                if body.trim_start().starts_with('<') {
                    is_html = true;
                }
            } else {
                bail!("Unsupported content type '{content_type}' while fetching {final_url}");
            }
        }

        if is_html {
            let (title, extracted) = extract_readable_text(&body, limit);
            let truncated = download_truncated || extracted.chars().count() > limit;
            let content = truncate_utf8(&extracted, limit).to_string();
            return Ok(FetchedPage {
                url: final_url,
                title,
                content,
                truncated,
            });
        }

        let cleaned = normalize_whitespace(&body);
        let truncated = download_truncated || cleaned.chars().count() > limit;
        let content = truncate_utf8(&cleaned, limit).to_string();
        Ok(FetchedPage {
            url: final_url,
            title: String::new(),
            content,
            truncated,
        })
    }
}

pub fn format_search_results(query: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return format!("No web search results found for query: \"{query}\".");
    }
    let mut out = String::new();
    let _ = writeln!(out, "Web search results for \"{query}\":");
    out.push('\n');
    for (idx, r) in results.iter().enumerate() {
        let _ = writeln!(out, "{}. {}", idx + 1, r.title);
        let _ = writeln!(out, "   URL: {}", r.url);
        if !r.snippet.is_empty() {
            let _ = writeln!(out, "   Snippet: {}", r.snippet);
        }
        out.push('\n');
    }
    out
}

fn dedupe_results(results: Vec<SearchResult>, limit: usize) -> Vec<SearchResult> {
    let mut seen = HashSet::new();
    let mut deduped = Vec::new();
    for result in results {
        if result.url.is_empty() || !seen.insert(result.url.clone()) {
            continue;
        }
        deduped.push(result);
        if deduped.len() >= limit {
            break;
        }
    }
    deduped
}

fn parse_ddg_html(html: &str, max_results: usize) -> Vec<SearchResult> {
    let doc = Html::parse_document(html);
    let Ok(result_sel) = Selector::parse("div.result") else {
        return Vec::new();
    };
    let Ok(link_sel) = Selector::parse("a.result__a") else {
        return Vec::new();
    };
    let Ok(snippet_sel) = Selector::parse(".result__snippet") else {
        return Vec::new();
    };

    let mut results = Vec::new();
    for item in doc.select(&result_sel) {
        if item
            .value()
            .classes()
            .any(|c| c == "result--ad" || c == "result--ad--small")
        {
            continue;
        }
        let Some(link) = item.select(&link_sel).next() else {
            continue;
        };
        let title = collapse_inline(&link.text().collect::<Vec<_>>().join(" "));
        let raw_href = link.value().attr("href").unwrap_or("");
        let real_url = unwrap_ddg_url(raw_href);

        if title.is_empty() || real_url.is_empty() {
            continue;
        }

        let snippet = item
            .select(&snippet_sel)
            .next()
            .map(|el| collapse_inline(&el.text().collect::<Vec<_>>().join(" ")))
            .unwrap_or_default();

        results.push(SearchResult {
            title,
            url: real_url,
            snippet,
        });
        if results.len() >= max_results {
            break;
        }
    }
    results
}

fn parse_ddg_lite(html: &str, max_results: usize) -> Vec<SearchResult> {
    let doc = Html::parse_document(html);
    let Ok(link_sel) = Selector::parse("a.result-link") else {
        return Vec::new();
    };
    let Ok(snippet_sel) = Selector::parse("td.result-snippet") else {
        return Vec::new();
    };
    let Ok(row_sel) = Selector::parse("tr") else {
        return Vec::new();
    };

    let mut results = Vec::new();
    let mut pending: Option<SearchResult> = None;

    for row in doc.select(&row_sel) {
        if let Some(link) = row.select(&link_sel).next() {
            if let Some(previous) = pending.take() {
                if results.len() >= max_results {
                    return results;
                }
                results.push(previous);
            }
            let title = collapse_inline(&link.text().collect::<Vec<_>>().join(" "));
            let raw_href = link.value().attr("href").unwrap_or("");
            let real_url = unwrap_ddg_url(raw_href);
            if !title.is_empty() && !real_url.is_empty() {
                pending = Some(SearchResult {
                    title,
                    url: real_url,
                    snippet: String::new(),
                });
            }
        }

        if let Some(snippet_el) = row.select(&snippet_sel).next() {
            if let Some(mut item) = pending.take() {
                item.snippet = collapse_inline(&snippet_el.text().collect::<Vec<_>>().join(" "));
                if results.len() >= max_results {
                    return results;
                }
                results.push(item);
            }
        }
    }

    if let Some(item) = pending {
        if results.len() < max_results {
            results.push(item);
        }
    }

    results
}

fn unwrap_ddg_url(raw_href: &str) -> String {
    let trimmed = raw_href.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("javascript:")
        || lower.starts_with("mailto:")
        || lower.starts_with("data:")
    {
        return String::new();
    }

    let candidate = if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else if trimmed.starts_with('/') {
        format!("https://duckduckgo.com{trimmed}")
    } else {
        trimmed.to_string()
    };

    let Ok(parsed) = Url::parse(&candidate) else {
        return String::new();
    };

    if let Some((_, dest)) = parsed.query_pairs().find(|(k, _)| k == "uddg") {
        let dest_str = dest.into_owned();
        if let Ok(dest_url) = Url::parse(&dest_str) {
            if dest_url.scheme() == "http" || dest_url.scheme() == "https" {
                return dest_url.to_string();
            }
        }
        return String::new();
    }

    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return String::new();
    }

    let host = parsed.host_str().unwrap_or("");
    if host.contains("duckduckgo.com")
        && (parsed.path().starts_with("/y.js") || parsed.path().starts_with("/l/"))
    {
        return String::new();
    }

    parsed.to_string()
}

fn decode_body(bytes: &[u8], content_type: &str) -> String {
    if let Some((encoding, bom_len)) = Encoding::for_bom(bytes) {
        let (decoded, _, _) = encoding.decode(&bytes[bom_len..]);
        return decoded.into_owned();
    }

    for part in content_type.split(';') {
        let Some((key, value)) = part.split_once('=') else {
            continue;
        };
        if !key.trim().eq_ignore_ascii_case("charset") {
            continue;
        }
        let label = value.trim().trim_matches('"').trim_matches('\'');
        if let Some(encoding) = Encoding::for_label(label.as_bytes()) {
            let (decoded, _, _) = encoding.decode(bytes);
            return decoded.into_owned();
        }
    }

    String::from_utf8_lossy(bytes).into_owned()
}

fn extract_readable_text(html: &str, max_chars: usize) -> (String, String) {
    let doc = Html::parse_document(html);

    let title = Selector::parse("title")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .map(|el| collapse_inline(&el.text().collect::<Vec<_>>().join(" ")))
        .unwrap_or_default();

    let root_el = Selector::parse("main")
        .ok()
        .and_then(|s| doc.select(&s).next())
        .or_else(|| {
            Selector::parse("article")
                .ok()
                .and_then(|s| doc.select(&s).next())
        })
        .or_else(|| {
            Selector::parse("body")
                .ok()
                .and_then(|s| doc.select(&s).next())
        });

    let mut raw_text = String::with_capacity(max_chars.min(16_384));
    if let Some(el) = root_el {
        walk_element(el, &mut raw_text, max_chars);
    }
    if raw_text.trim().is_empty() {
        if let Some(body) = Selector::parse("body")
            .ok()
            .and_then(|s| doc.select(&s).next())
        {
            walk_element(body, &mut raw_text, max_chars);
        }
    }

    (title, normalize_whitespace(&raw_text))
}

fn walk_element(el: ElementRef<'_>, out: &mut String, max_chars: usize) {
    let byte_cap = max_chars.saturating_mul(4).max(4096);
    if out.len() >= byte_cap {
        return;
    }

    let tag = el.value().name();
    if is_skipped_tag(tag)
        || el.value().attr("hidden").is_some()
        || el.value().attr("aria-hidden") == Some("true")
    {
        return;
    }

    let is_pre = tag == "pre";
    let is_block = matches!(
        tag,
        "p" | "div"
            | "section"
            | "article"
            | "main"
            | "header"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "li"
            | "tr"
            | "br"
            | "pre"
            | "blockquote"
            | "hr"
            | "table"
            | "thead"
            | "tbody"
            | "tfoot"
            | "dl"
            | "dt"
            | "dd"
            | "figure"
            | "figcaption"
            | "details"
            | "summary"
    );
    let is_cell = matches!(tag, "td" | "th");

    if is_block && !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if is_cell && !out.is_empty() && !out.ends_with('\n') && !out.ends_with("| ") {
        out.push_str(" | ");
    }

    for child in el.children() {
        match child.value() {
            Node::Text(text) => append_text(out, text, is_pre),
            Node::Element(_) => {
                if let Some(child_el) = ElementRef::wrap(child) {
                    walk_element(child_el, out, max_chars);
                }
            }
            _ => {}
        }
        if out.len() >= byte_cap {
            break;
        }
    }

    if is_block && !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if out.len() > byte_cap {
        truncate_bytes(out, byte_cap);
    }
}

fn append_text(out: &mut String, raw: &str, preserve_line_breaks: bool) {
    if preserve_line_breaks {
        let mut first = true;
        for line in raw.lines() {
            if !first {
                out.push('\n');
            }
            out.push_str(line);
            first = false;
        }
        if raw.ends_with('\n') {
            out.push('\n');
        }
        return;
    }

    let starts_whitespace = raw.chars().next().is_some_and(char::is_whitespace);
    let ends_whitespace = raw.chars().last().is_some_and(char::is_whitespace);
    let collapsed = collapse_inline(raw);

    if collapsed.is_empty() {
        if starts_whitespace && needs_separator(out) {
            out.push(' ');
        }
        return;
    }

    if starts_whitespace && needs_separator(out) {
        out.push(' ');
    }
    out.push_str(&collapsed);
    if ends_whitespace && !ends_with_space_or_newline(out) && !out.ends_with("| ") {
        out.push(' ');
    }
}

fn needs_separator(out: &str) -> bool {
    !out.is_empty() && !ends_with_space_or_newline(out) && !out.ends_with("| ")
}

fn ends_with_space_or_newline(s: &str) -> bool {
    s.ends_with(' ') || s.ends_with('\n')
}

fn truncate_bytes(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    s.truncate(idx);
}

fn is_skipped_tag(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "svg"
            | "canvas"
            | "iframe"
            | "nav"
            | "footer"
            | "aside"
            | "form"
            | "button"
            | "head"
            | "template"
            | "meta"
            | "link"
            | "input"
            | "select"
            | "textarea"
            | "option"
            | "object"
            | "embed"
    )
}

fn collapse_inline(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_whitespace(s: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut prev_empty = false;

    for raw_line in s.lines() {
        let cleaned = collapse_inline(raw_line);
        if cleaned.is_empty() {
            if !prev_empty && !lines.is_empty() {
                lines.push(String::new());
                prev_empty = true;
            }
        } else {
            lines.push(cleaned);
            prev_empty = false;
        }
    }

    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwraps_duckduckgo_redirect_urls() {
        assert_eq!(
            unwrap_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc"),
            "https://example.com/page"
        );
        assert_eq!(
            unwrap_ddg_url("/l/?uddg=https%3A%2F%2Fexample.org%2Fa%3Fb%3D1"),
            "https://example.org/a?b=1"
        );
        assert_eq!(
            unwrap_ddg_url("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.net"),
            "https://example.net/"
        );
    }

    #[test]
    fn keeps_direct_urls_and_rejects_internal_or_unsafe_links() {
        assert_eq!(
            unwrap_ddg_url("https://example.com/direct"),
            "https://example.com/direct"
        );
        assert_eq!(unwrap_ddg_url("//example.com/x"), "https://example.com/x");
        assert_eq!(unwrap_ddg_url(""), "");
        assert_eq!(unwrap_ddg_url("javascript:alert(1)"), "");
        assert_eq!(unwrap_ddg_url("mailto:user@example.com"), "");
        assert_eq!(unwrap_ddg_url("https://duckduckgo.com/y.js?ad=1"), "");
        assert_eq!(unwrap_ddg_url("/l/?rut=abc"), "");
    }

    #[test]
    fn extracts_readable_text_and_tables() {
        let html = r#"
            <html>
              <head><title>Test Document</title></head>
              <body>
                <nav>Navigation should be skipped</nav>
                <main>
                  <h1>Main Heading</h1>
                  <p>Hello <b>world</b>.</p>
                  <table>
                    <tr><th>Name</th><th>Score</th></tr>
                    <tr><td>Alice</td><td>10</td></tr>
                    <tr><td>Bob</td><td>7</td></tr>
                  </table>
                  <script>alert('bad')</script>
                </main>
                <footer>Footer should be skipped</footer>
              </body>
            </html>
        "#;

        let (title, content) = extract_readable_text(html, 6000);

        assert_eq!(title, "Test Document");
        assert!(content.contains("Main Heading"));
        assert!(content.contains("Hello world."));
        assert!(content.contains("Name | Score"));
        assert!(content.contains("Alice | 10"));
        assert!(content.contains("Bob | 7"));
        assert!(!content.contains("Navigation should be skipped"));
        assert!(!content.contains("Footer should be skipped"));
        assert!(!content.contains("alert('bad')"));
    }

    #[test]
    fn prefers_main_over_body_and_handles_missing_main() {
        let html = r#"
            <html><head><title>Doc</title></head><body>
              <div>Outside main</div>
              <article><p>Article text</p></article>
            </body></html>
        "#;
        let (title, content) = extract_readable_text(html, 1000);
        assert_eq!(title, "Doc");
        assert!(content.contains("Article text"));
        assert!(!content.contains("Outside main"));
    }

    #[test]
    fn parses_ddg_html_results_and_skips_ads() {
        let html = r#"
            <div class="result results_links">
              <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example &amp; Title</a>
              <a class="result__snippet">A <b>snippet</b> here</a>
            </div>
            <div class="result result--ad">
              <a class="result__a" href="https://ads.example.com/">Ad</a>
              <a class="result__snippet">Sponsored</a>
            </div>
        "#;

        let results = parse_ddg_html(html, 6);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Example & Title");
        assert_eq!(results[0].url, "https://example.com/page");
        assert_eq!(results[0].snippet, "A snippet here");
    }

    #[test]
    fn parses_ddg_lite_results() {
        let html = r#"
            <table>
              <tr><td>1.</td><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org">Example</a></td></tr>
              <tr><td></td><td class="result-snippet">Lite snippet</td></tr>
              <tr><td>2.</td><td><a class="result-link" href="https://second.example/">Second</a></td></tr>
            </table>
        "#;

        let results = parse_ddg_lite(html, 6);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Example");
        assert_eq!(results[0].url, "https://example.org/");
        assert_eq!(results[0].snippet, "Lite snippet");
        assert_eq!(results[1].title, "Second");
        assert_eq!(results[1].snippet, "");
    }

    #[test]
    fn decodes_charset_from_content_type() {
        let bytes = b"caf\xe9";
        assert_eq!(decode_body(bytes, "text/html; charset=iso-8859-1"), "café");
        assert_eq!(decode_body("hello".as_bytes(), "text/plain"), "hello");
    }

    #[test]
    fn normalizes_whitespace_and_drops_trailing_blank_lines() {
        assert_eq!(normalize_whitespace("  a   b \n\n\n c \n"), "a b\n\nc");
    }
}
