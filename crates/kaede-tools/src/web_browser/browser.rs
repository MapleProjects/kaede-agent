//! Finding, launching and attaching to a browser that speaks CDP.
//!
//! The agent should never have to know whether a browser is already running,
//! which port it picked, or which tab is the interesting one. This module
//! answers all three on every call.
//!
//! Which browser is used is a sticky choice, like `use` in kaede-android-tools:
//! it is made once and every later call follows it, so the agent does not have
//! to repeat `browser=vivaldi` on every single action.

use anyhow::{Context, Result, anyhow};
use serde_json::Value;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use super::cdp::Cdp;

/// A browser this tool knows how to drive.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Vivaldi,
    Chrome,
    Brave,
    Edge,
    Chromium,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Vivaldi => "vivaldi",
            Kind::Chrome => "chrome",
            Kind::Brave => "brave",
            Kind::Edge => "edge",
            Kind::Chromium => "chromium",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "vivaldi" | "v" => Some(Kind::Vivaldi),
            "chrome" | "google-chrome" | "google" | "c" => Some(Kind::Chrome),
            "brave" | "brave-browser" | "b" => Some(Kind::Brave),
            "edge" | "microsoft-edge" | "msedge" | "e" => Some(Kind::Edge),
            "chromium" | "chromium-browser" => Some(Kind::Chromium),
            _ => None,
        }
    }

    pub fn all() -> &'static [Kind] {
        &[
            Kind::Vivaldi,
            Kind::Chrome,
            Kind::Brave,
            Kind::Edge,
            Kind::Chromium,
        ]
    }

    /// Binaries to look for, in order.
    fn binaries(self) -> &'static [&'static str] {
        match self {
            Kind::Vivaldi => &["vivaldi", "vivaldi-stable"],
            Kind::Chrome => &["google-chrome-stable", "google-chrome"],
            Kind::Brave => &["brave-browser", "brave"],
            Kind::Edge => &["microsoft-edge", "microsoft-edge-stable"],
            Kind::Chromium => &["chromium", "chromium-browser"],
        }
    }

    /// The debugging port this browser is expected on.
    ///
    /// Vivaldi uses 9222 because that is where the user's own browser already
    /// listens; the others get a port of their own so they never collide with
    /// it or with each other.
    pub fn port(self) -> u16 {
        match self {
            Kind::Vivaldi => 9222,
            Kind::Chrome => 9223,
            Kind::Brave => 9224,
            Kind::Edge => 9333,
            Kind::Chromium => 9334,
        }
    }

    /// Where this browser keeps its profile.
    ///
    /// Vivaldi is the user's real browser: it must use the real profile, or the
    /// sessions they are logged into are not there. The others get a private
    /// profile so automation never touches a personal one.
    fn profile(self) -> PathBuf {
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()));
        match self {
            Kind::Vivaldi => home.join(".config").join("vivaldi"),
            other => {
                let base = std::env::var("XDG_CACHE_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| home.join(".cache"));
                base.join("kaede-web-tools")
                    .join(format!("{}-profile", other.name()))
            }
        }
    }

    /// Extra flags this browser needs to start with a debugging port.
    fn extra_args(self) -> Vec<String> {
        match self {
            // Vivaldi on this machine runs on Wayland with VA-API; starting it
            // without those flags gives a window that renders badly or not at
            // all, and the user is looking at it.
            Kind::Vivaldi => vec![
                "--ozone-platform=wayland".into(),
                "--enable-features=VaapiVideoDecoder,VaapiIgnoreDriverChecks,AcceleratedVideoDecodeLinuxGL".into(),
                "--disable-features=AcceleratedVideoDecodeLinuxZeroCopyGL".into(),
            ],
            _ => Vec::new(),
        }
    }

    /// Whether this browser is the user's own, with their real sessions.
    pub fn is_personal(self) -> bool {
        matches!(self, Kind::Vivaldi)
    }
}

/// The sticky selection, stored on disk so it survives a restart of the server.
fn state_file() -> PathBuf {
    let base = std::env::var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache")
        });
    base.join("kaede-web-tools").join("current-browser")
}

/// The browser in use: the one chosen last, else the env var, else Vivaldi.
///
/// Vivaldi is the default because it is the user's real browser with their
/// real sessions; a private Chrome profile has none of their logins.
pub fn current() -> Kind {
    if let Ok(s) = std::fs::read_to_string(state_file()) {
        if let Some(k) = Kind::parse(&s) {
            return k;
        }
    }
    if let Ok(s) = std::env::var("KAEDE_BROWSER") {
        if let Some(k) = Kind::parse(&s) {
            return k;
        }
    }
    Kind::Vivaldi
}

/// Make `kind` the browser every later call uses.
pub fn select(kind: Kind) -> Result<()> {
    let path = state_file();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&path, kind.name())
        .with_context(|| format!("cannot record the browser choice in {}", path.display()))?;
    Ok(())
}

/// The viewport override, stored on disk.
///
/// `Emulation.setDeviceMetricsOverride` belongs to the CDP session, and this
/// tool opens a fresh session per call. Without persisting it, `viewport`
/// would apply to exactly one call and the next `see` would capture at the
/// window's own size again.
fn viewport_file() -> PathBuf {
    state_file().with_file_name("viewport")
}

pub fn saved_viewport() -> Option<(u32, u32)> {
    let s = std::fs::read_to_string(viewport_file()).ok()?;
    let (w, h) = s.trim().split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

pub fn save_viewport(w: u32, h: u32) -> Result<()> {
    let path = viewport_file();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&path, format!("{w}x{h}"))?;
    Ok(())
}

pub fn clear_viewport() {
    std::fs::remove_file(viewport_file()).ok();
}

pub struct Target {
    pub id: String,
    pub kind: String,
    pub url: String,
    pub title: String,
    pub ws: String,
}

pub struct Browser {
    pub port: u16,
    pub kind: Kind,
    /// Kept alive for as long as the server runs. Dropping it would close the
    /// browser the agent is in the middle of using.
    _child: Option<Child>,
}

fn http(port: u16, path: &str) -> String {
    format!("http://127.0.0.1:{port}{path}")
}

async fn get_json(port: u16, path: &str) -> Result<Value> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    let r = client.get(http(port, path)).send().await?;
    if !r.status().is_success() {
        return Err(anyhow!("HTTP {} from {path}", r.status()));
    }
    Ok(r.json().await?)
}

/// A port that answers `/json/version` is a browser we can drive.
async fn alive(port: u16) -> bool {
    get_json(port, "/json/version").await.is_ok()
}

fn find_binary(kind: Kind) -> Option<PathBuf> {
    // An explicit override wins, so a browser installed somewhere unusual can
    // still be used without editing the code.
    let env_key = format!("KAEDE_{}_BIN", kind.name().to_uppercase());
    if let Ok(p) = std::env::var(&env_key) {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    if kind == Kind::Chrome {
        if let Ok(p) = std::env::var("KAEDE_CHROME") {
            let p = PathBuf::from(p);
            if p.exists() {
                return Some(p);
            }
        }
    }
    for name in kind.binaries() {
        if let Ok(out) = Command::new("sh")
            .arg("-c")
            .arg(format!("command -v {name}"))
            .output()
        {
            if out.status.success() {
                let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !path.is_empty() {
                    return Some(PathBuf::from(path));
                }
            }
        }
    }
    None
}

/// Whether this browser is installed on the machine.
pub fn installed(kind: Kind) -> bool {
    find_binary(kind).is_some()
}

impl Browser {
    /// Attach to the chosen browser, or start it and wait until it answers.
    ///
    /// Si el navegador guardado ya no esta instalado (se desinstalo, o el
    /// fichero de estado quedo apuntando a uno que nunca existio), se cae a
    /// Vivaldi en vez de dejar todas las llamadas rotas.
    pub async fn ensure() -> Result<Self> {
        let want = current();
        match Self::ensure_kind(want).await {
            Ok(b) => Ok(b),
            Err(err) if want != Kind::Vivaldi && !installed(want) => {
                tracing::warn!(
                    browser = want.name(),
                    error = %err,
                    "el navegador guardado no esta instalado; se usa vivaldi"
                );
                Self::ensure_kind(Kind::Vivaldi).await
            }
            Err(err) => Err(err),
        }
    }

    pub async fn ensure_kind(kind: Kind) -> Result<Self> {
        // An explicit port override is for one specific browser; honour it only
        // when it is the one being asked for.
        if let Ok(p) = std::env::var("KAEDE_CDP_PORT") {
            if let Ok(port) = p.parse::<u16>() {
                if alive(port).await {
                    return Ok(Self {
                        port,
                        kind,
                        _child: None,
                    });
                }
            }
        }
        let port = kind.port();
        if alive(port).await {
            return Ok(Self {
                port,
                kind,
                _child: None,
            });
        }
        Self::launch(kind).await
    }

    async fn launch(kind: Kind) -> Result<Self> {
        let bin = find_binary(kind).ok_or_else(|| {
            anyhow!(
                "{} is not installed. Available: {}. Install it, or set KAEDE_{}_BIN to the \
                 binary, or switch with web(action=\"use\", text=\"<browser>\")",
                kind.name(),
                Kind::all()
                    .iter()
                    .filter(|k| installed(**k))
                    .map(|k| k.name())
                    .collect::<Vec<_>>()
                    .join(", "),
                kind.name().to_uppercase()
            )
        })?;
        let port = kind.port();
        let profile = kind.profile();
        std::fs::create_dir_all(&profile).ok();

        let mut cmd = Command::new(&bin);
        cmd.arg(format!("--remote-debugging-port={port}"));
        // The personal browser already has a profile; passing --user-data-dir
        // to it would start a second instance with none of the user's sessions.
        if !kind.is_personal() {
            cmd.arg(format!("--user-data-dir={}", profile.display()));
        }
        for a in kind.extra_args() {
            cmd.arg(a);
        }
        cmd.arg("--no-first-run")
            .arg("--no-default-browser-check")
            .arg("--hide-crash-restore-bubble")
            .arg("--window-size=1440,900")
            .arg("about:blank")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child = cmd
            .spawn()
            .with_context(|| format!("cannot start {}", bin.display()))?;

        // A browser needs a moment before the debugging endpoint answers. Poll
        // instead of sleeping a fixed amount: on a warm start it is ready in
        // under 200 ms and a fixed sleep would waste most of a second.
        for _ in 0..150 {
            if alive(port).await {
                return Ok(Self {
                    port,
                    kind,
                    _child: Some(child),
                });
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Err(anyhow!(
            "{} started on port {port} but never answered /json/version",
            kind.name()
        ))
    }

    pub async fn targets(&self) -> Result<Vec<Target>> {
        let v = get_json(self.port, "/json/list").await?;
        let arr = v.as_array().cloned().unwrap_or_default();
        Ok(arr
            .into_iter()
            .filter_map(|t| {
                let kind = t.get("type")?.as_str()?.to_string();
                Some(Target {
                    id: t.get("id")?.as_str()?.to_string(),
                    kind,
                    url: t
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    title: t
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    ws: t
                        .get("webSocketDebuggerUrl")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                })
            })
            .filter(|t| t.kind == "page" && !t.ws.is_empty())
            .collect())
    }

    /// The page the agent means: the one it named, else the last real page.
    ///
    /// `about:blank` tabs are skipped unless nothing else exists, because a
    /// fresh browser always has one and it is never what the agent wants.
    pub async fn pick(&self, want: Option<&str>) -> Result<Target> {
        let pages = self.targets().await?;
        if pages.is_empty() {
            return Err(anyhow!(
                "no page targets in this browser; open one with act action=open"
            ));
        }
        if let Some(w) = want {
            let w = w.trim();
            if !w.is_empty() {
                // A full id, or the 8-character prefix the tool prints in its
                // header. Requiring all 32 hex characters means the agent has
                // to copy a value it was shown truncated.
                if let Some(t) = pages
                    .iter()
                    .find(|t| t.id == w || (w.len() >= 4 && t.id.starts_with(w)))
                {
                    return Ok(Target {
                        id: t.id.clone(),
                        kind: t.kind.clone(),
                        url: t.url.clone(),
                        title: t.title.clone(),
                        ws: t.ws.clone(),
                    });
                }
                if let Some(t) = pages.iter().find(|t| {
                    t.url.contains(w) || t.title.to_lowercase().contains(&w.to_lowercase())
                }) {
                    return Ok(Target {
                        id: t.id.clone(),
                        kind: t.kind.clone(),
                        url: t.url.clone(),
                        title: t.title.clone(),
                        ws: t.ws.clone(),
                    });
                }
                return Err(anyhow!(
                    "no page matches {w:?}; open pages: {}",
                    pages
                        .iter()
                        .map(|t| format!("{} {}", t.id, t.url))
                        .collect::<Vec<_>>()
                        .join(" | ")
                ));
            }
        }
        let real = pages
            .iter()
            .find(|t| !t.url.starts_with("about:") && !t.url.starts_with("chrome"))
            .or_else(|| pages.last())
            .unwrap();
        Ok(Target {
            id: real.id.clone(),
            kind: real.kind.clone(),
            url: real.url.clone(),
            title: real.title.clone(),
            ws: real.ws.clone(),
        })
    }

    pub async fn attach(&self, want: Option<&str>) -> Result<(Target, Cdp)> {
        let t = self.pick(want).await?;
        let cdp = Cdp::connect(&t.ws).await?;
        // Domains are enabled once per attach; every later call relies on them.
        // They only switch on event streams and their results are never read, so
        // they are fired and forgotten: a target that is still warming up must
        // not add hundreds of milliseconds to every single tool call.
        cdp.fire("Page.enable", serde_json::json!({})).ok();
        cdp.fire("Runtime.enable", serde_json::json!({})).ok();
        cdp.fire("Log.enable", serde_json::json!({})).ok();
        // Re-apply the viewport the agent asked for. It is per session, and
        // this is a new session every call.
        if let Some((w, h)) = saved_viewport() {
            let _ = cdp
                .call(
                    "Emulation.setDeviceMetricsOverride",
                    serde_json::json!({"width": w, "height": h, "deviceScaleFactor": 1, "mobile": false}),
                )
                .await;
        }
        Ok((t, cdp))
    }

    /// Open a new tab and return its target.
    pub async fn open(&self, url: &str) -> Result<Target> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()?;
        let r = client
            .put(http(self.port, &format!("/json/new?{url}")))
            .send()
            .await?;
        let v: Value = r.json().await?;
        Ok(Target {
            id: v
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            kind: "page".into(),
            url: v
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or(url)
                .to_string(),
            title: String::new(),
            ws: v
                .get("webSocketDebuggerUrl")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        })
    }

    pub async fn close(&self, id: &str) -> Result<()> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        client
            .get(http(self.port, &format!("/json/close/{id}")))
            .send()
            .await?;
        Ok(())
    }
}
