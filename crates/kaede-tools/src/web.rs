//! Native zero-dependency web fetch (with rich HTML-to-Markdown extraction) and web search.

use anyhow::{Context, bail};
use regex::Regex;
use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;
use tokio::process::Command;

const BROWSER_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const MAX_WEB_FETCH_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct WebFetchOptions {
    pub raw: bool,
    pub method: String,
    pub headers: HashMap<String, String>,
    pub body: Option<String>,
}

impl Default for WebFetchOptions {
    fn default() -> Self {
        Self {
            raw: false,
            method: "GET".to_string(),
            headers: HashMap::new(),
            body: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn command_available(bin: &str) -> bool {
    let trimmed = bin.trim();
    if trimmed.is_empty() {
        return false;
    }
    let p = Path::new(trimmed);
    if p.components().count() > 1 {
        return p.is_file();
    }
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|dir| dir.join(trimmed).is_file())
    })
}

/// Fetch web page preferring local `obscura fetch` when installed, falling back cleanly to `reqwest`.
pub async fn web_fetch_url(url: &str, obscura_bin: &str) -> anyhow::Result<String> {
    web_fetch_with_options(url, obscura_bin, &WebFetchOptions::default()).await
}

pub async fn web_fetch_with_options(
    url: &str,
    obscura_bin: &str,
    opts: &WebFetchOptions,
) -> anyhow::Result<String> {
    let method_upper = opts.method.trim().to_ascii_uppercase();
    let use_obscura = !opts.raw
        && method_upper == "GET"
        && opts.headers.is_empty()
        && opts.body.is_none()
        && !url.ends_with(".json")
        && command_available(obscura_bin);

    if use_obscura {
        let attempt = tokio::time::timeout(
            Duration::from_secs(35),
            Command::new(obscura_bin)
                .args(["fetch", "--dump", "markdown", url])
                .output(),
        )
        .await;
        if let Ok(Ok(output)) = attempt
            && output.status.success()
        {
            if output.stdout.len() > MAX_WEB_FETCH_BYTES {
                bail!(
                    "obscura fetch from {url} is {} bytes (exceeds {} MiB web_fetch cap); use web(action='download') to stream large files to disk.",
                    output.stdout.len(),
                    MAX_WEB_FETCH_BYTES / (1024 * 1024)
                );
            }
            let txt = String::from_utf8_lossy(&output.stdout).to_string();
            if !txt.trim().is_empty() {
                if looks_like_raw_html(&txt) {
                    return Ok(html_to_readable_text(&txt));
                }
                return Ok(txt);
            }
        }
    }

    let method = reqwest::Method::from_bytes(method_upper.as_bytes())
        .with_context(|| format!("invalid HTTP method '{method_upper}'"))?;
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::limited(8))
        .build()?;
    let mut req = client
        .request(method, url)
        .header("User-Agent", BROWSER_UA)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
        )
        .header("Accept-Language", "es-ES,es;q=0.9,en-US;q=0.8,en;q=0.7");
    for (k, v) in &opts.headers {
        req = req.header(k.as_str(), v.as_str());
    }
    if let Some(ref b) = opts.body {
        req = req.body(b.clone());
    }
    let mut resp = req
        .send()
        .await
        .with_context(|| format!("failed to fetch {url}"))?;
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Some(len) = resp.content_length()
        && len > MAX_WEB_FETCH_BYTES as u64
    {
        bail!(
            "HTTP response from {url} is {len} bytes (exceeds {} MiB web_fetch cap); use web(action='download') to stream large files to disk.",
            MAX_WEB_FETCH_BYTES / (1024 * 1024)
        );
    }
    let mut raw_bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if raw_bytes.len() + chunk.len() > MAX_WEB_FETCH_BYTES {
            bail!(
                "HTTP response from {url} exceeded {} MiB web_fetch cap; use web(action='download') to stream large files to disk.",
                MAX_WEB_FETCH_BYTES / (1024 * 1024)
            );
        }
        raw_bytes.extend_from_slice(&chunk);
    }
    let body = String::from_utf8_lossy(&raw_bytes).into_owned();
    if !status.is_success() {
        bail!("HTTP {status} fetching {url}: {body}");
    }
    if opts.raw || is_structured_or_plain_content(&content_type, &body) {
        return Ok(body);
    }
    Ok(html_to_readable_text(&body))
}

fn looks_like_raw_html(body: &str) -> bool {
    let head = body.trim_start();
    let prefix: String = head.chars().take(64).collect::<String>().to_ascii_lowercase();
    prefix.starts_with("<!doctype html") || prefix.starts_with("<html")
}

fn is_structured_or_plain_content(content_type: &str, body: &str) -> bool {
    if content_type.contains("application/json")
        || content_type.contains("+json")
        || content_type.contains("text/plain")
        || content_type.contains("text/markdown")
        || content_type.contains("application/xml")
        || content_type.contains("text/xml")
        || content_type.contains("application/toml")
        || content_type.contains("yaml")
    {
        return true;
    }
    if content_type.contains("html") {
        return false;
    }
    let trimmed = body.trim_start();
    trimmed.starts_with('{') || trimmed.starts_with('[')
}

/// Convert HTML into clean, readable Markdown-like text without external tools.
pub fn html_to_readable_text(input: &str) -> String {
    static COMMENT_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?is)<!--.*?-->").unwrap());
    static NOISE_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?is)<(script|style|noscript|svg|template|iframe)[^>]*>.*?</(script|style|noscript|svg|template|iframe)>").unwrap()
    });
    static LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"(?is)<a\b[^>]*href\s*=\s*["']([^"']+)["'][^>]*>(.*?)</a>"#).unwrap()
    });
    static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?is)<h([1-6])\b[^>]*>(.*?)</h[1-6]>").unwrap()
    });
    static LI_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?is)<li\b[^>]*>").unwrap());
    static BLOCK_BREAK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?is)</?(?:p|div|section|article|main|header|footer|nav|tr|blockquote|pre|code|ul|ol|table|hr|br)\b[^>]*>").unwrap()
    });
    static TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());
    static HORIZ_WS_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[ \t\r]{2,}").unwrap());
    static MULTI_NL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

    let no_comments = COMMENT_RE.replace_all(input, "");
    let no_noise = NOISE_BLOCK_RE.replace_all(&no_comments, " ");
    let with_headings = HEADING_RE.replace_all(&no_noise, |caps: &regex::Captures<'_>| {
        let level: usize = caps[1].parse().unwrap_or(2);
        let hashes = "#".repeat(level.clamp(1, 6));
        let inner = TAG_RE.replace_all(&caps[2], " ");
        format!("\n\n{hashes} {}\n", inner.trim())
    });
    let with_links = LINK_RE.replace_all(&with_headings, |caps: &regex::Captures<'_>| {
        let href = caps[1].trim();
        let inner = TAG_RE.replace_all(&caps[2], " ");
        let label = inner.split_whitespace().collect::<Vec<_>>().join(" ");
        if label.is_empty()
            || href.is_empty()
            || href.starts_with('#')
            || href.to_ascii_lowercase().starts_with("javascript:")
        {
            label
        } else {
            format!("[{label}]({href})")
        }
    });
    let with_lists = LI_RE.replace_all(&with_links, "\n- ");
    let with_breaks = BLOCK_BREAK_RE.replace_all(&with_lists, "\n");
    let stripped = TAG_RE.replace_all(&with_breaks, "");
    let decoded = decode_html_entities(&stripped);

    let mut lines = Vec::new();
    for line in decoded.lines() {
        let collapsed = HORIZ_WS_RE.replace_all(line.trim(), " ");
        if !collapsed.is_empty() {
            lines.push(collapsed.into_owned());
        } else if !lines.last().is_some_and(|l: &String| l.is_empty()) {
            lines.push(String::new());
        }
    }
    MULTI_NL_RE
        .replace_all(&lines.join("\n"), "\n\n")
        .trim()
        .to_string()
}

/// Decode common named and numeric (`&#123;`, `&#x1F;`) HTML entities.
pub fn decode_html_entities(input: &str) -> String {
    static NUM_ENTITY_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"&#(x[0-9a-fA-F]+|[0-9]+);").unwrap());

    let named = input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
        .replace("&hellip;", "…")
        .replace("&laquo;", "«")
        .replace("&raquo;", "»");

    NUM_ENTITY_RE
        .replace_all(&named, |caps: &regex::Captures<'_>| {
            let code = &caps[1];
            let parsed = if let Some(hex) = code.strip_prefix('x').or_else(|| code.strip_prefix('X'))
            {
                u32::from_str_radix(hex, 16).ok()
            } else {
                code.parse::<u32>().ok()
            };
            parsed
                .and_then(char::from_u32)
                .map(|c| c.to_string())
                .unwrap_or_default()
        })
        .into_owned()
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn unwrap_ddg_url(raw: &str) -> String {
    let trimmed = decode_html_entities(raw.trim());
    let normalized = if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else {
        trimmed
    };
    if let Some(pos) = normalized.find("uddg=") {
        let rest = &normalized[pos + 5..];
        let encoded = rest.split('&').next().unwrap_or(rest);
        let decoded = percent_decode(encoded);
        if decoded.starts_with("http://") || decoded.starts_with("https://") {
            return decoded;
        }
    }
    normalized
}

fn strip_tags_inline(input: &str) -> String {
    static TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());
    let no_tags = TAG_RE.replace_all(input, " ");
    decode_html_entities(&no_tags)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parse search results from DuckDuckGo HTML (`/html/`) response.
pub fn parse_ddg_html_results(html: &str, limit: usize) -> Vec<SearchResult> {
    static BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"(?is)<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>(?:.*?<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|.*?<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>)?"#).unwrap()
    });

    let mut out = Vec::new();
    for caps in BLOCK_RE.captures_iter(html) {
        let url = unwrap_ddg_url(&caps[1]);
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        if url.contains("duckduckgo.com/y.js") {
            continue;
        }
        let title = strip_tags_inline(&caps[2]);
        if title.is_empty() {
            continue;
        }
        let snippet_raw = caps
            .get(3)
            .or_else(|| caps.get(4))
            .map(|m| m.as_str())
            .unwrap_or("");
        let snippet = strip_tags_inline(snippet_raw);
        out.push(SearchResult {
            title,
            url,
            snippet,
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

/// Parse search results from DuckDuckGo Lite (`/lite/`) fallback response.
pub fn parse_ddg_lite_results(html: &str, limit: usize) -> Vec<SearchResult> {
    static LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"(?is)<a[^>]*rel="nofollow"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).unwrap()
    });
    let mut out = Vec::new();
    for caps in LINK_RE.captures_iter(html) {
        let url = unwrap_ddg_url(&caps[1]);
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        if url.contains("duckduckgo.com") {
            continue;
        }
        let title = strip_tags_inline(&caps[2]);
        if title.is_empty() {
            continue;
        }
        out.push(SearchResult {
            title,
            url,
            snippet: String::new(),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

pub fn format_search_results(query: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return format!(
            "No search results found for '{query}'. Try rephrasing keywords or use `web_fetch` on a direct documentation URL."
        );
    }
    let mut lines = vec![format!("Web search results for '{query}':")];
    for (idx, r) in results.iter().enumerate() {
        lines.push(format!("{}. {}", idx + 1, r.title));
        lines.push(format!("   URL: {}", r.url));
        if !r.snippet.is_empty() {
            lines.push(format!("   {}", r.snippet));
        }
    }
    lines.join("\n")
}

/// Execute web search via optional custom SearXNG endpoint or built-in DuckDuckGo HTML/Lite.
pub async fn web_search(
    query: &str,
    limit: usize,
    configured_search_url: &str,
) -> anyhow::Result<String> {
    let q = query.trim();
    if q.is_empty() {
        bail!("web_search query cannot be empty");
    }
    let cap = limit.max(1);
    let client = Client::builder()
        .timeout(Duration::from_secs(18))
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()?;

    let custom_url = std::env::var("KAEDE_SEARCH_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| configured_search_url.trim().to_string());

    if !custom_url.is_empty() {
        let resp = client
            .get(&custom_url)
            .query(&[("q", q), ("format", "json")])
            .header("User-Agent", BROWSER_UA)
            .send()
            .await
            .with_context(|| format!("failed to query custom search endpoint {custom_url}"))?;
        if resp.status().is_success() {
            let parsed: Value = resp.json().await?;
            let mut results = Vec::new();
            if let Some(arr) = parsed.get("results").and_then(|v| v.as_array()) {
                for item in arr.iter().take(cap) {
                    let title = item
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let url = item
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let snippet = item
                        .get("content")
                        .or_else(|| item.get("snippet"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if !title.is_empty() && !url.is_empty() {
                        results.push(SearchResult {
                            title,
                            url,
                            snippet,
                        });
                    }
                }
            }
            if !results.is_empty() {
                return Ok(format_search_results(q, &results));
            }
        }
    }

    // Primary zero-config engine: DuckDuckGo HTML endpoint.
    let ddg_html = client
        .post("https://html.duckduckgo.com/html/")
        .header("User-Agent", BROWSER_UA)
        .header("Accept-Language", "es-ES,es;q=0.9,en-US;q=0.8,en;q=0.7")
        .form(&[("q", q)])
        .send()
        .await;
    if let Ok(resp) = ddg_html
        && resp.status().is_success()
        && let Ok(body) = resp.text().await
    {
        let parsed = parse_ddg_html_results(&body, cap);
        if !parsed.is_empty() {
            return Ok(format_search_results(q, &parsed));
        }
    }

    // Secondary fallback: DuckDuckGo Lite.
    let ddg_lite = client
        .post("https://lite.duckduckgo.com/lite/")
        .header("User-Agent", BROWSER_UA)
        .form(&[("q", q)])
        .send()
        .await
        .with_context(|| format!("web_search request failed for '{q}'"))?;
    if ddg_lite.status().is_success() {
        let body = ddg_lite.text().await.unwrap_or_default();
        let parsed = parse_ddg_lite_results(&body, cap);
        return Ok(format_search_results(q, &parsed));
    }

    Ok(format_search_results(q, &[]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_to_readable_text_preserves_headings_links_and_entities() {
        let html = r#"
            <html><head><style>body{color:red}</style><script>alert(1)</script></head>
            <body>
                <!-- comment -->
                <h1>Kaede &amp; Docs</h1>
                <p>Visita <a href="https://example.com/guide">la gu&iacute;a oficial</a> &mdash; r&aacute;pido.</p>
                <ul><li>Paso&#32;1</li><li>Paso&#x20;2</li></ul>
            </body></html>
        "#;
        let out = html_to_readable_text(html);
        assert!(!out.contains("alert(1)"), "{out}");
        assert!(!out.contains("color:red"), "{out}");
        assert!(out.contains("# Kaede & Docs"), "{out}");
        assert!(out.contains("[la gu\u{ed}a oficial](https://example.com/guide)") || out.contains("https://example.com/guide"), "{out}");
        assert!(out.contains("- Paso 1"), "{out}");
        assert!(out.contains("- Paso 2"), "{out}");
    }

    #[test]
    fn parses_ddg_html_and_unwraps_redirects() {
        let sample = r#"
            <div class="result">
              <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.rs%2Freqwest&amp;rut=abc">reqwest - Rust Docs</a>
              <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.rs%2Freqwest">HTTP client for &quot;Rust&quot;.</a>
            </div>
        "#;
        let res = parse_ddg_html_results(sample, 5);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].title, "reqwest - Rust Docs");
        assert_eq!(res[0].url, "https://docs.rs/reqwest");
        assert_eq!(res[0].snippet, "HTTP client for \"Rust\".");
    }
}
