use crate::channels::{
    MAX_ATTACHMENT_BYTES, THINKING_VERBS, auto_read_text, clip_inline_preview, ext_from_mime,
    extract_tool_command_preview, format_channel_label, format_elapsed, is_textual_mime,
    load_persisted_cooldowns, parse_control_command, parse_question_reply, persist_cooldown,
    route_includes, sanitize_file_name, short_tool_name, split_markdown_strict, tool_action_verb,
};
use crate::daemon::{DaemonApp, SubmitOutcome};
use futures::{SinkExt, StreamExt};
use kaede_core::config::DiscordConfig;
use kaede_core::protocol::{
    ChannelKind, ControlCommand, ImageAttachment, MediaDelivery, PendingQuestion, RouteTarget,
    ServerEvent, StepItem, StepStatus, SubagentStatus,
};
use reqwest::{Client, StatusCode, multipart};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, broadcast::error::RecvError, mpsc, watch};
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMessage};
use uuid::Uuid;

const DC_API_BASE: &str = "https://discord.com/api/v10";
const DEFAULT_GATEWAY_URL: &str = "wss://gateway.discord.gg";
/// Conservative chunk budget under Discord's 2000-character message hard cap.
const DISCORD_CHUNK_CHARS: usize = 1850;
/// Live streaming preview cap (leaves safety room inside 2000 chars).
const DISCORD_PREVIEW_MAX_CHARS: usize = 1940;
/// Gateway Intents: GUILDS (1) | GUILD_MESSAGES (512) | DIRECT_MESSAGES (4096) | MESSAGE_CONTENT (32768).
const DISCORD_INTENTS: u64 = (1 << 0) | (1 << 9) | (1 << 12) | (1 << 15);
/// Recommended OAuth2 permission bits (view, send, embed, attach, history, threads, reactions).
const INVITE_PERMISSIONS: u64 = 309_237_763_136;
const FLAG_GATEWAY_MESSAGE_CONTENT: u64 = 1 << 18;
const FLAG_GATEWAY_MESSAGE_CONTENT_LIMITED: u64 = 1 << 19;
const FLAG_GATEWAY_GUILD_MEMBERS: u64 = 1 << 16;
const FLAG_GATEWAY_GUILD_MEMBERS_LIMITED: u64 = 1 << 17;
const HOME_CHANNEL_KV_KEY: &str = "dc_home_channel";

/// Per-channel Discord REST rate-limit cooldown timestamps (`retry_after` / `X-RateLimit-Reset-After`).
static DC_CHANNEL_COOLDOWN: LazyLock<std::sync::Mutex<HashMap<String, Instant>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

#[derive(Debug, Clone)]
pub struct DiscordBotProfile {
    pub app_id: String,
    pub bot_name: String,
    pub owner_id: Option<String>,
    pub owner_name: Option<String>,
    pub message_content_intent: bool,
    pub server_members_intent: bool,
    pub guild_count: Option<u64>,
}

impl DiscordBotProfile {
    pub fn invite_url(&self) -> String {
        format!(
            "https://discord.com/oauth2/authorize?client_id={}&scope=bot+applications.commands&permissions={}&integration_type=0",
            self.app_id, INVITE_PERMISSIONS
        )
    }
}

/// Inspect the bot application via `GET /applications/@me` (token validity, intents, owner ID).
pub async fn inspect_bot_application(
    http: &Client,
    token: &str,
) -> anyhow::Result<DiscordBotProfile> {
    let clean = token.trim();
    if clean.is_empty() {
        anyhow::bail!("Discord bot token is empty");
    }
    if clean.chars().all(|c| c.is_ascii_digit()) {
        anyhow::bail!(
            "El valor parece un Application ID numérico, no un Bot Token (cópialo desde Developer Portal -> Bot -> Reset Token)"
        );
    }
    let resp = http
        .get(format!("{DC_API_BASE}/applications/@me"))
        .header("Authorization", format!("Bot {clean}"))
        .send()
        .await?;
    let status = resp.status();
    if status == StatusCode::UNAUTHORIZED {
        anyhow::bail!(
            "Discord rechazó el token (401). Ve a Developer Portal -> Bot -> Reset Token y actualiza DISCORD_BOT_TOKEN."
        );
    }
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("Discord /applications/@me HTTP {status}: {body}");
    }
    let app: Value = resp.json().await?;
    let app_id = app
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("Discord response missing application id"))?
        .to_string();
    let bot_name = app
        .pointer("/bot/username")
        .and_then(|v| v.as_str())
        .or_else(|| app.get("name").and_then(|v| v.as_str()))
        .unwrap_or(&app_id)
        .to_string();

    let (owner_id, owner_name) = if let Some(oid) = app.pointer("/owner/id").and_then(|v| v.as_str())
    {
        (
            Some(oid.to_string()),
            app.pointer("/owner/username")
                .and_then(|v| v.as_str())
                .map(str::to_string),
        )
    } else if let Some(members) = app.pointer("/team/members").and_then(|v| v.as_array()) {
        let accepted = members
            .iter()
            .find(|m| m.get("membership_state").and_then(|v| v.as_u64()) == Some(2));
        (
            accepted
                .and_then(|m| m.pointer("/user/id"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            accepted
                .and_then(|m| m.pointer("/user/username"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
        )
    } else {
        (None, None)
    };

    let flags = app.get("flags").and_then(|v| v.as_u64()).unwrap_or(0);
    let message_content_intent =
        (flags & (FLAG_GATEWAY_MESSAGE_CONTENT | FLAG_GATEWAY_MESSAGE_CONTENT_LIMITED)) != 0;
    let server_members_intent =
        (flags & (FLAG_GATEWAY_GUILD_MEMBERS | FLAG_GATEWAY_GUILD_MEMBERS_LIMITED)) != 0;
    let guild_count = app.get("approximate_guild_count").and_then(|v| v.as_u64());

    Ok(DiscordBotProfile {
        app_id,
        bot_name,
        owner_id,
        owner_name,
        message_content_intent,
        server_members_intent,
        guild_count,
    })
}

fn dc_progress_key(session_id: &str, channel_id: &str) -> String {
    format!("dc_progress:{session_id}:{channel_id}")
}

fn dc_cooldown_key(channel_id: &str) -> String {
    format!("dc_cooldown:{channel_id}")
}

fn load_persisted_dc_cooldowns(store: &kaede_core::store::StateStore) {
    let loaded = load_persisted_cooldowns(store, "dc_cooldown:", |raw| {
        let clean = raw.trim();
        (!clean.is_empty()).then(|| clean.to_string())
    });
    if !loaded.is_empty() {
        DC_CHANNEL_COOLDOWN.lock().unwrap().extend(loaded);
    }
}

fn dc_cooldown_remaining(channel_id: &str) -> Option<Duration> {
    let mut map = DC_CHANNEL_COOLDOWN.lock().unwrap();
    let until = *map.get(channel_id)?;
    let now = Instant::now();
    if until > now {
        Some(until - now)
    } else {
        map.remove(channel_id);
        None
    }
}

fn record_dc_cooldown(channel_id: &str, wait_secs: u64, persist_store: Option<&kaede_core::store::StateStore>) {
    if wait_secs == 0 {
        return;
    }
    let clamped = wait_secs.clamp(1, 3600);
    DC_CHANNEL_COOLDOWN
        .lock()
        .unwrap()
        .insert(channel_id.to_string(), Instant::now() + Duration::from_secs(clamped));
    if clamped >= 5
        && let Some(store) = persist_store
    {
        persist_cooldown(store, &dc_cooldown_key(channel_id), clamped);
    }
}

fn parse_discord_retry_after(body: Option<&Value>, header_val: Option<&str>) -> u64 {
    let from_json = body
        .and_then(|v| v.get("retry_after"))
        .and_then(|v| v.as_f64().or_else(|| v.as_u64().map(|u| u as f64)));
    let from_hdr = header_val.and_then(|h| h.trim().parse::<f64>().ok());
    let secs = from_json.or(from_hdr).unwrap_or(2.0);
    (secs.ceil().max(1.0) as u64).clamp(1, 3600) + 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuthDecision {
    Allow,
    Reject(&'static str),
}

fn normalized_set(entries: &[String]) -> HashSet<String> {
    entries
        .iter()
        .map(|s| DiscordConfig::normalize_id(s))
        .filter(|s| !s.is_empty())
        .collect()
}

/// Fail-closed authorization for Discord messages:
/// ONLY configured `allowed_users` can ever trigger the agent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_message_authorization(
    cfg: &DiscordConfig,
    author_id: &str,
    author_is_bot: bool,
    is_webhook: bool,
    channel_id: &str,
    parent_channel_id: Option<&str>,
    is_dm: bool,
    mentions_bot: bool,
    reply_to_bot: bool,
) -> AuthDecision {
    if author_is_bot || is_webhook {
        return AuthDecision::Reject("bot_or_webhook");
    }
    let norm_author = DiscordConfig::normalize_id(author_id);
    if norm_author.is_empty() {
        return AuthDecision::Reject("missing_author");
    }
    let allowed_users = normalized_set(&cfg.allowed_users);
    if allowed_users.is_empty() {
        return AuthDecision::Reject("empty_allowed_users");
    }
    if !allowed_users.contains(&norm_author) {
        return AuthDecision::Reject("unauthorized_user");
    }
    if is_dm {
        return if cfg.allow_dms {
            AuthDecision::Allow
        } else {
            AuthDecision::Reject("dms_disabled")
        };
    }

    let allowed_ch = normalized_set(&cfg.allowed_channels);
    if !allowed_ch.is_empty() {
        let ch_ok = allowed_ch.contains(channel_id)
            || parent_channel_id.is_some_and(|p| allowed_ch.contains(p));
        if !ch_ok {
            return AuthDecision::Reject("channel_not_allowed");
        }
    }

    if cfg.require_mention_in_guilds {
        let free_ch = normalized_set(&cfg.free_response_channels);
        let is_free = free_ch.contains(channel_id)
            || parent_channel_id.is_some_and(|p| free_ch.contains(p));
        if !mentions_bot && !reply_to_bot && !is_free {
            return AuthDecision::Reject("mention_required");
        }
    }

    AuthDecision::Allow
}

/// Fail-closed authorization for Discord slash commands and component clicks.
pub(crate) fn check_interaction_authorization(
    cfg: &DiscordConfig,
    user_id: &str,
    user_is_bot: bool,
    channel_id: Option<&str>,
    parent_channel_id: Option<&str>,
    is_dm: bool,
) -> AuthDecision {
    if user_is_bot {
        return AuthDecision::Reject("bot_user");
    }
    let norm_user = DiscordConfig::normalize_id(user_id);
    if norm_user.is_empty() {
        return AuthDecision::Reject("missing_user");
    }
    let allowed_users = normalized_set(&cfg.allowed_users);
    if allowed_users.is_empty() {
        return AuthDecision::Reject("empty_allowed_users");
    }
    if !allowed_users.contains(&norm_user) {
        return AuthDecision::Reject("unauthorized_user");
    }
    if is_dm {
        return if cfg.allow_dms {
            AuthDecision::Allow
        } else {
            AuthDecision::Reject("dms_disabled")
        };
    }
    let allowed_ch = normalized_set(&cfg.allowed_channels);
    if !allowed_ch.is_empty() {
        let ch_ok = channel_id.is_some_and(|c| allowed_ch.contains(c))
            || parent_channel_id.is_some_and(|p| allowed_ch.contains(p));
        if !ch_ok {
            return AuthDecision::Reject("channel_not_allowed");
        }
    }
    AuthDecision::Allow
}

#[derive(Clone, Debug)]
enum Activity {
    Thinking,
    Tool {
        name: String,
        started: Instant,
    },
    Writing,
}

struct ActiveDraft {
    session_id: String,
    channel_id: String,
    message_id: Option<String>,
    last_pushed_text: String,
    buf: String,
    last_edit: Instant,
    started: Instant,
    activity: Activity,
    last_tool_name: Option<String>,
    last_tool_command: Option<String>,
    last_tool_running: bool,
    steps: Vec<StepItem>,
    recent_actions: Vec<(String, usize)>,
    tool_count: usize,
    status_title: Option<&'static str>,
    retry_note: Option<String>,
    tick: usize,
    dirty: bool,
}

impl ActiveDraft {
    fn step_badge(&self) -> Option<String> {
        if self.steps.is_empty() {
            return None;
        }
        let done = self
            .steps
            .iter()
            .filter(|s| matches!(s.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        Some(format!("paso {done}/{}", self.steps.len()))
    }
}

struct DraftPushTarget {
    run_id: String,
    channel_id: String,
    message_id: Option<String>,
    preview: String,
}

#[derive(Clone)]
struct QuestionUi {
    question: PendingQuestion,
    selections: Vec<Vec<usize>>,
}

enum DiscordWork {
    SendText {
        channel_id: String,
        text: String,
    },
    SendTyping {
        channel_id: String,
    },
    SendQuestion {
        channel_id: String,
        question: PendingQuestion,
    },
    FlushDraft {
        run_id: String,
    },
    DeliverStepMessage {
        run_id: String,
        session_id: String,
        source_channel: ChannelKind,
        route: RouteTarget,
        text: String,
    },
    FailSession {
        session_id: String,
        error: String,
    },
    FinishTurn {
        run_id: String,
        session_id: String,
        source_channel: ChannelKind,
        route: RouteTarget,
        final_text: String,
        media: Vec<MediaDelivery>,
    },
}

struct BoundedIdDedup {
    seen: HashSet<String>,
    order: VecDeque<String>,
    cap: usize,
}

impl BoundedIdDedup {
    fn new(cap: usize) -> Self {
        Self {
            seen: HashSet::with_capacity(cap),
            order: VecDeque::with_capacity(cap),
            cap: cap.max(64),
        }
    }

    fn insert_if_new(&mut self, id: &str) -> bool {
        if self.seen.contains(id) {
            return false;
        }
        if self.order.len() >= self.cap
            && let Some(oldest) = self.order.pop_front()
        {
            self.seen.remove(&oldest);
        }
        self.seen.insert(id.to_string());
        self.order.push_back(id.to_string());
        true
    }
}

/// Start the native Discord Gateway + REST channel adapter.
pub async fn run_discord_adapter(app: Arc<DaemonApp>, token: String) {
    load_persisted_dc_cooldowns(&app.store);
    let http = match Client::builder()
        .timeout(Duration::from_secs(60))
        .user_agent("kaede-agent (https://github.com/maple/kaede-agent, 0.1)")
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            tracing::error!(error = %err, "failed to build Discord HTTP client");
            return;
        }
    };
    let clean_token = token.trim().to_string();

    if app.cfg.channels.discord.allowed_users.is_empty() {
        tracing::warn!(
            "Discord fail-closed: channels.discord.allowed_users is empty; all incoming Discord traffic will be ignored"
        );
    }

    let mut initial_app_id = None;
    match inspect_bot_application(&http, &clean_token).await {
        Ok(profile) => {
            tracing::info!(
                bot = %profile.bot_name,
                app_id = %profile.app_id,
                message_content = profile.message_content_intent,
                owner_id = profile.owner_id.as_deref().unwrap_or("-"),
                "Discord bot verified"
            );
            if !profile.message_content_intent {
                tracing::error!(
                    app_id = %profile.app_id,
                    "Discord Message Content Intent is OFF — enable it at https://discord.com/developers/applications/{}/bot before Discord accepts Gateway Identify",
                    profile.app_id
                );
            }
            initial_app_id = Some(profile.app_id);
        }
        Err(err) => {
            tracing::warn!(error = %err, "Discord /applications/@me preflight warning");
        }
    }

    let drafts: Arc<Mutex<HashMap<String, ActiveDraft>>> = Arc::new(Mutex::new(HashMap::new()));
    let question_uis: Arc<Mutex<HashMap<String, QuestionUi>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let thread_parents: Arc<Mutex<HashMap<String, String>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let app_id_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(initial_app_id));
    let (work_tx, mut work_rx) = mpsc::unbounded_channel::<DiscordWork>();

    // Background 1.3s ticker so Discord typing & progress elapsed counters advance gently without spam.
    {
        let tick_drafts = Arc::clone(&drafts);
        let tick_tx = work_tx.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(1300));
            loop {
                ticker.tick().await;
                let to_flush: Vec<(String, String)> = {
                    let mut guard = tick_drafts.lock().await;
                    let mut list = Vec::new();
                    for (rid, draft) in guard.iter_mut() {
                        if draft.buf.is_empty() && draft.last_edit.elapsed() >= Duration::from_secs(5) {
                            draft.tick = draft.tick.wrapping_add(1);
                            draft.dirty = true;
                            list.push((rid.clone(), draft.channel_id.clone()));
                        }
                    }
                    list
                };
                for (run_id, channel_id) in to_flush {
                    let _ = tick_tx.send(DiscordWork::FlushDraft { run_id });
                    let _ = tick_tx.send(DiscordWork::SendTyping { channel_id });
                }
            }
        });
    }

    // Fast non-blocking event collector subscribing to DaemonApp broadcasts.
    {
        let ev_app = Arc::clone(&app);
        let ev_drafts = Arc::clone(&drafts);
        let ev_questions = Arc::clone(&question_uis);
        let tx = work_tx.clone();
        let edit_interval =
            Duration::from_millis(app.cfg.channels.discord.stream_edit_ms.max(700));
        let mut rx = app.events.subscribe();

        tokio::spawn(async move {
            loop {
                let ev = match rx.recv().await {
                    Ok(ev) => ev,
                    Err(RecvError::Lagged(skipped)) => {
                        tracing::warn!(skipped, "Discord broadcast receiver lagged");
                        continue;
                    }
                    Err(RecvError::Closed) => break,
                };
                match ev {
                    ServerEvent::TurnStart {
                        session_id,
                        run_id,
                        channel,
                        user_text,
                        ..
                    } => {
                        let Ok(Some(sess)) = ev_app.store.get_session(&session_id) else {
                            continue;
                        };
                        if !route_includes(&sess.route, ChannelKind::Discord, channel) {
                            continue;
                        }
                        let Some(channel_id) = resolve_target_channel(&ev_app, &session_id) else {
                            continue;
                        };
                        if channel != ChannelKind::Discord {
                            let preview = clip_inline_preview(&user_text, 240);
                            let _ = tx.send(DiscordWork::SendText {
                                channel_id: channel_id.clone(),
                                text: format!(
                                    "**[{}]** *{}*",
                                    format_channel_label(channel),
                                    preview
                                ),
                            });
                        }
                        let _ = tx.send(DiscordWork::SendTyping {
                            channel_id: channel_id.clone(),
                        });
                        let persisted_mid = ev_app
                            .store
                            .get_kv(&dc_progress_key(&session_id, &channel_id))
                            .ok()
                            .flatten()
                            .filter(|v| !v.trim().is_empty());
                        ev_drafts.lock().await.insert(
                            run_id.clone(),
                            ActiveDraft {
                                session_id,
                                channel_id,
                                message_id: persisted_mid,
                                last_pushed_text: String::new(),
                                buf: String::new(),
                                last_edit: Instant::now() - edit_interval,
                                started: Instant::now(),
                                activity: Activity::Thinking,
                                last_tool_name: None,
                                last_tool_command: None,
                                last_tool_running: false,
                                steps: sess.steps,
                                recent_actions: Vec::new(),
                                tool_count: 0,
                                status_title: None,
                                retry_note: None,
                                tick: 0,
                                dirty: true,
                            },
                        );
                        let _ = tx.send(DiscordWork::FlushDraft { run_id });
                    }
                    ServerEvent::TurnRedirected {
                        session_id,
                        run_id,
                        channel,
                        user_text,
                        ..
                    } => {
                        let Ok(Some(sess)) = ev_app.store.get_session(&session_id) else {
                            continue;
                        };
                        if !route_includes(&sess.route, ChannelKind::Discord, channel) {
                            continue;
                        }
                        if channel != ChannelKind::Discord
                            && let Some(channel_id) = resolve_target_channel(&ev_app, &session_id)
                        {
                            let preview = clip_inline_preview(&user_text, 240);
                            let _ = tx.send(DiscordWork::SendText {
                                channel_id,
                                text: format!(
                                    "**[{}]** *{}*",
                                    format_channel_label(channel),
                                    preview
                                ),
                            });
                        }
                        let kicked = {
                            let mut guard = ev_drafts.lock().await;
                            if let Some(draft) = guard.get_mut(&run_id) {
                                draft.buf.clear();
                                draft.activity = Activity::Thinking;
                                draft.last_tool_running = false;
                                draft.status_title = Some("Redirigiendo");
                                draft.retry_note = Some(clip_inline_preview(&user_text, 100));
                                draft.dirty = true;
                                true
                            } else {
                                false
                            }
                        };
                        if kicked {
                            let _ = tx.send(DiscordWork::FlushDraft { run_id });
                        }
                    }
                    ServerEvent::StepsUpdated { session_id, steps } => {
                        let mut kick_ids = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for (rid, draft) in guard.iter_mut() {
                                if draft.session_id == session_id {
                                    draft.steps = steps.clone();
                                    draft.dirty = true;
                                    kick_ids.push(rid.clone());
                                }
                            }
                        }
                        for run_id in kick_ids {
                            let _ = tx.send(DiscordWork::FlushDraft { run_id });
                        }
                    }
                    ServerEvent::TextDelta { run_id, delta, .. } => {
                        let mut should_flush = false;
                        {
                            let mut guard = ev_drafts.lock().await;
                            if let Some(draft) = guard.get_mut(&run_id) {
                                draft.buf.push_str(&delta);
                                draft.activity = Activity::Writing;
                                draft.status_title = None;
                                draft.retry_note = None;
                                draft.dirty = true;
                                if draft.buf.len() >= 24 && draft.last_edit.elapsed() >= edit_interval {
                                    should_flush = true;
                                }
                            }
                        }
                        if should_flush {
                            let _ = tx.send(DiscordWork::FlushDraft { run_id });
                        }
                    }
                    ServerEvent::StepMessage {
                        session_id,
                        run_id,
                        source_channel,
                        route,
                        text,
                    } => {
                        {
                            let mut guard = ev_drafts.lock().await;
                            if let Some(draft) = guard.get_mut(&run_id) {
                                draft.buf.clear();
                                draft.last_pushed_text.clear();
                                draft.activity = Activity::Thinking;
                                draft.dirty = true;
                            }
                        }
                        let _ = tx.send(DiscordWork::DeliverStepMessage {
                            run_id,
                            session_id,
                            source_channel,
                            route,
                            text,
                        });
                    }
                    ServerEvent::ToolStart {
                        run_id,
                        name,
                        preview,
                        ..
                    } => {
                        let cmd = extract_tool_command_preview(&name, &preview);
                        let mut kick = false;
                        {
                            let mut guard = ev_drafts.lock().await;
                            if let Some(draft) = guard.get_mut(&run_id) {
                                draft.buf.clear();
                                draft.last_tool_name = Some(name.clone());
                                draft.last_tool_command = (!cmd.is_empty()).then_some(cmd);
                                draft.last_tool_running = true;
                                draft.activity = Activity::Tool {
                                    name,
                                    started: Instant::now(),
                                };
                                draft.status_title = None;
                                draft.retry_note = None;
                                draft.dirty = true;
                                if draft.last_edit.elapsed() >= Duration::from_millis(900) {
                                    kick = true;
                                }
                            }
                        }
                        if kick {
                            let _ = tx.send(DiscordWork::FlushDraft { run_id });
                        }
                    }
                    ServerEvent::Notice {
                        session_id,
                        level,
                        message,
                    } => {
                        let status_label = if level == "warn" {
                            Some("Reconexión")
                        } else if message.starts_with("Recibido (") {
                            Some("Mensaje recibido")
                        } else {
                            None
                        };
                        if let Some(title) = status_label {
                            let mut kick_ids = Vec::new();
                            {
                                let mut guard = ev_drafts.lock().await;
                                for (rid, draft) in guard.iter_mut() {
                                    if draft.session_id == session_id {
                                        draft.status_title = Some(title);
                                        draft.retry_note = Some(message.clone());
                                        draft.dirty = true;
                                        kick_ids.push(rid.clone());
                                    }
                                }
                            }
                            for run_id in kick_ids {
                                let _ = tx.send(DiscordWork::FlushDraft { run_id });
                            }
                        }
                    }
                    ServerEvent::ToolResult {
                        run_id, name, ok, ..
                    } => {
                        let short = short_tool_name(&name);
                        let label = if ok {
                            format!("✓ {short}")
                        } else {
                            format!("✗ {short}")
                        };
                        let mut guard = ev_drafts.lock().await;
                        if let Some(draft) = guard.get_mut(&run_id) {
                            draft.tool_count += 1;
                            if let Some((_, c)) =
                                draft.recent_actions.iter_mut().find(|(k, _)| k == &label)
                            {
                                *c += 1;
                            } else {
                                draft.recent_actions.push((label, 1));
                            }
                            draft.activity = Activity::Thinking;
                            draft.last_tool_running = false;
                            draft.dirty = true;
                        }
                    }
                    ServerEvent::TurnComplete {
                        session_id,
                        run_id,
                        source_channel,
                        route,
                        final_text,
                        media,
                        ..
                    } => {
                        let _ = tx.send(DiscordWork::FinishTurn {
                            run_id,
                            session_id,
                            source_channel,
                            route,
                            final_text,
                            media,
                        });
                    }
                    ServerEvent::QuestionPrompt {
                        session_id,
                        question,
                    } => {
                        if let Some(channel_id) = resolve_target_channel(&ev_app, &session_id) {
                            let _ = tx.send(DiscordWork::SendQuestion {
                                channel_id,
                                question,
                            });
                        }
                    }
                    ServerEvent::QuestionResolved { question_id, .. } => {
                        ev_questions.lock().await.remove(&question_id);
                    }
                    ServerEvent::Error {
                        session_id,
                        message,
                    } => {
                        let _ = tx.send(DiscordWork::FailSession {
                            session_id,
                            error: message,
                        });
                    }
                    _ => {}
                }
            }
        });
    }

    // Outbound Discord REST delivery worker.
    {
        let out_app = Arc::clone(&app);
        let out_http = http.clone();
        let out_token = clean_token.clone();
        let out_drafts = Arc::clone(&drafts);
        let out_questions = Arc::clone(&question_uis);
        tokio::spawn(async move {
            while let Some(first) = work_rx.recv().await {
                let mut batch = vec![first];
                while let Ok(more) = work_rx.try_recv() {
                    batch.push(more);
                }

                let mut seen_flush = HashSet::new();
                let mut seen_typing = HashSet::new();
                let mut deduped = Vec::with_capacity(batch.len());
                for item in batch.into_iter().rev() {
                    match &item {
                        DiscordWork::FlushDraft { run_id } => {
                            if seen_flush.insert(run_id.clone()) {
                                deduped.push(item);
                            }
                        }
                        DiscordWork::SendTyping { channel_id } => {
                            if seen_typing.insert(channel_id.clone()) {
                                deduped.push(item);
                            }
                        }
                        _ => deduped.push(item),
                    }
                }
                deduped.reverse();

                for work in deduped {
                    match work {
                        DiscordWork::SendText { channel_id, text } => {
                            if dc_cooldown_remaining(&channel_id).is_some() {
                                continue;
                            }
                            for chunk in split_discord_chunks(&text) {
                                let _ = dc_send_message(&out_http, &out_token, &out_app, &channel_id, &chunk, None).await;
                            }
                        }
                        DiscordWork::SendTyping { channel_id } => {
                            if dc_cooldown_remaining(&channel_id).is_some() {
                                continue;
                            }
                            let _ = dc_trigger_typing(&out_http, &out_token, &channel_id).await;
                        }
                        DiscordWork::SendQuestion {
                            channel_id,
                            question,
                        } => {
                            send_question_prompt(
                                &out_http,
                                &out_token,
                                &out_app,
                                &channel_id,
                                &question,
                                &out_questions,
                            )
                            .await;
                        }
                        DiscordWork::FlushDraft { run_id } => {
                            let target = {
                                let mut guard = out_drafts.lock().await;
                                guard.get_mut(&run_id).and_then(|draft| {
                                    if !draft.dirty {
                                        return None;
                                    }
                                    let rendered = render_discord_preview(draft);
                                    if rendered == draft.last_pushed_text {
                                        draft.dirty = false;
                                        return None;
                                    }
                                    draft.dirty = false;
                                    draft.last_edit = Instant::now();
                                    Some(DraftPushTarget {
                                        run_id: run_id.clone(),
                                        channel_id: draft.channel_id.clone(),
                                        message_id: draft.message_id.clone(),
                                        preview: rendered,
                                    })
                                })
                            };
                            if let Some(target) = target {
                                push_draft_preview(&out_http, &out_token, &out_app, &out_drafts, target)
                                    .await;
                            }
                        }
                        DiscordWork::DeliverStepMessage {
                            run_id,
                            session_id,
                            source_channel,
                            route,
                            text,
                        } => {
                            if !route_includes(&route, ChannelKind::Discord, source_channel)
                                || text.trim().is_empty()
                            {
                                continue;
                            }
                            let (channel_id, fallback_mid) = {
                                let mut guard = out_drafts.lock().await;
                                if let Some(d) = guard.get_mut(&run_id) {
                                    if dc_cooldown_remaining(&d.channel_id).is_some() {
                                        continue;
                                    }
                                    (Some(d.channel_id.clone()), d.message_id.take())
                                } else {
                                    (None, None)
                                }
                            };
                            let Some(channel_id) =
                                channel_id.or_else(|| resolve_target_channel(&out_app, &session_id))
                            else {
                                continue;
                            };
                            if dc_cooldown_remaining(&channel_id).is_some() {
                                continue;
                            }
                            let _ = out_app
                                .store
                                .delete_kv(&dc_progress_key(&session_id, &channel_id));
                            deliver_final_text(
                                &out_http,
                                &out_token,
                                &out_app,
                                &channel_id,
                                fallback_mid,
                                &text,
                            )
                            .await;
                            let next_target = {
                                let mut guard = out_drafts.lock().await;
                                guard
                                    .get_mut(&run_id)
                                    .filter(|d| d.buf.trim().is_empty())
                                    .map(|d| {
                                        d.tick = d.tick.wrapping_add(1);
                                        d.dirty = false;
                                        d.last_edit = Instant::now();
                                        DraftPushTarget {
                                            run_id: run_id.clone(),
                                            channel_id: d.channel_id.clone(),
                                            message_id: d.message_id.clone(),
                                            preview: render_discord_preview(d),
                                        }
                                    })
                            };
                            if let Some(target) = next_target {
                                push_draft_preview(&out_http, &out_token, &out_app, &out_drafts, target)
                                    .await;
                            }
                        }
                        DiscordWork::FailSession { session_id, error } => {
                            let removed = {
                                let mut guard = out_drafts.lock().await;
                                let rids: Vec<String> = guard
                                    .iter()
                                    .filter(|(_, d)| d.session_id == session_id)
                                    .map(|(rid, _)| rid.clone())
                                    .collect();
                                rids.into_iter()
                                    .filter_map(|rid| guard.remove(&rid))
                                    .collect::<Vec<_>>()
                            };
                            let channel_id = removed
                                .first()
                                .map(|d| d.channel_id.clone())
                                .or_else(|| resolve_target_channel(&out_app, &session_id));
                            let Some(channel_id) = channel_id else {
                                continue;
                            };
                            let _ = out_app
                                .store
                                .delete_kv(&dc_progress_key(&session_id, &channel_id));
                            let card = format_error_card_md(removed.first(), &error);
                            if let Some(mid) = removed.first().and_then(|d| d.message_id.as_deref())
                                && dc_edit_message(
                                    &out_http,
                                    &out_token,
                                    &out_app,
                                    &channel_id,
                                    mid,
                                    &card,
                                    None,
                                )
                                .await
                                .is_ok()
                            {
                                continue;
                            }
                            let _ = dc_send_message(&out_http, &out_token, &out_app, &channel_id, &card, None).await;
                        }
                        DiscordWork::FinishTurn {
                            run_id,
                            session_id,
                            source_channel,
                            route,
                            final_text,
                            media,
                        } => {
                            let draft = out_drafts.lock().await.remove(&run_id);
                            if !route_includes(&route, ChannelKind::Discord, source_channel) {
                                continue;
                            }
                            let channel_id = draft
                                .as_ref()
                                .map(|d| d.channel_id.clone())
                                .or_else(|| resolve_target_channel(&out_app, &session_id));
                            let Some(channel_id) = channel_id else {
                                continue;
                            };
                            let _ = out_app
                                .store
                                .delete_kv(&dc_progress_key(&session_id, &channel_id));
                            let text = if final_text.trim().is_empty() {
                                "El procesamiento terminó, pero no se generó ninguna respuesta."
                                    .to_string()
                            } else {
                                final_text
                            };
                            deliver_final_text(
                                &out_http,
                                &out_token,
                                &out_app,
                                &channel_id,
                                draft.and_then(|d| d.message_id),
                                &text,
                            )
                            .await;
                            for item in media {
                                let _ = dc_send_media_file(
                                    &out_http,
                                    &out_token,
                                    &out_app,
                                    &channel_id,
                                    &item,
                                )
                                .await;
                            }
                        }
                    }
                }
            }
        });
    }

    // Gateway WebSocket reconnect / resume loop.
    let mut resume_state = GatewayResumeState::default();
    let dedup = Arc::new(Mutex::new(BoundedIdDedup::new(2000)));
    let slash_synced = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut backoff_secs = 2u64;

    loop {
        let base_ws = if let Some(ref resume_url) = resume_state.resume_gateway_url
            && resume_state.session_id.is_some()
        {
            resume_url.trim_end_matches('/').to_string()
        } else {
            discover_gateway_url(&http, &clean_token).await
        };
        let ws_url = format!("{base_ws}/?v=10&encoding=json");

        match run_gateway_connection(
            &app,
            &http,
            &clean_token,
            &ws_url,
            &mut resume_state,
            &app_id_slot,
            &thread_parents,
            &question_uis,
            &dedup,
            &slash_synced,
        )
        .await
        {
            GatewayExit::FatalAuth(msg) => {
                tracing::error!(error = %msg, "Discord Gateway authentication failed; adapter stopped");
                return;
            }
            GatewayExit::DisallowedIntents => {
                tracing::error!(
                    "Discord Gateway closed (4014 Disallowed Intents). Enable Message Content Intent in Developer Portal -> Bot -> Privileged Gateway Intents; retrying in 30s"
                );
                resume_state.clear();
                tokio::time::sleep(Duration::from_secs(30)).await;
                backoff_secs = 5;
            }
            GatewayExit::ResumeSoon => {
                backoff_secs = 2;
                tokio::time::sleep(Duration::from_millis(800)).await;
            }
            GatewayExit::ResetAndBackoff(reason) => {
                tracing::warn!(reason = %reason, backoff_secs, "Discord Gateway disconnected; reconnecting cleanly");
                resume_state.clear();
                tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
                backoff_secs = (backoff_secs * 2).min(45);
            }
        }
    }
}

#[derive(Default)]
struct GatewayResumeState {
    session_id: Option<String>,
    resume_gateway_url: Option<String>,
    last_seq: Option<u64>,
    bot_user_id: Option<String>,
}

impl GatewayResumeState {
    fn clear(&mut self) {
        self.session_id = None;
        self.resume_gateway_url = None;
        self.last_seq = None;
    }
}

enum GatewayExit {
    FatalAuth(String),
    DisallowedIntents,
    ResumeSoon,
    ResetAndBackoff(String),
}

async fn discover_gateway_url(http: &Client, token: &str) -> String {
    if let Ok(resp) = http
        .get(format!("{DC_API_BASE}/gateway/bot"))
        .header("Authorization", format!("Bot {token}"))
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<Value>().await
        && let Some(url) = val.get("url").and_then(|v| v.as_str())
        && !url.trim().is_empty()
    {
        return url.trim_end_matches('/').to_string();
    }
    DEFAULT_GATEWAY_URL.to_string()
}

#[allow(clippy::too_many_arguments)]
async fn run_gateway_connection(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    ws_url: &str,
    resume: &mut GatewayResumeState,
    app_id_slot: &Arc<Mutex<Option<String>>>,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    dedup: &Arc<Mutex<BoundedIdDedup>>,
    slash_synced: &Arc<std::sync::atomic::AtomicBool>,
) -> GatewayExit {
    let (ws_stream, _) = match connect_async(ws_url).await {
        Ok(pair) => pair,
        Err(err) => return GatewayExit::ResetAndBackoff(format!("WS connect error: {err}")),
    };
    let (mut ws_sink, mut ws_rx) = ws_stream.split();

    // First frame from Discord Gateway must be Op 10 Hello.
    let hello_ms = match tokio::time::timeout(Duration::from_secs(15), ws_rx.next()).await {
        Ok(Some(Ok(WsMessage::Text(txt)))) => match serde_json::from_str::<Value>(&txt) {
            Ok(v) if v.get("op").and_then(|x| x.as_u64()) == Some(10) => v
                .pointer("/d/heartbeat_interval")
                .and_then(|x| x.as_u64())
                .unwrap_or(41_250),
            Ok(other) => {
                return GatewayExit::ResetAndBackoff(format!("Expected Hello, got {other}"));
            }
            Err(err) => return GatewayExit::ResetAndBackoff(format!("Malformed Hello: {err}")),
        },
        Ok(Some(Ok(WsMessage::Close(Some(cf))))) => {
            let code: u16 = cf.code.into();
            return map_close_code(code, cf.reason.to_string());
        }
        other => return GatewayExit::ResetAndBackoff(format!("No Hello received: {other:?}")),
    };

    // Identify or Resume.
    let handshake = if let (Some(sid), Some(seq)) = (resume.session_id.clone(), resume.last_seq) {
        tracing::debug!(session_id = %sid, seq, "Sending Discord Gateway Resume");
        json!({
            "op": 6,
            "d": {
                "token": token,
                "session_id": sid,
                "seq": seq
            }
        })
    } else {
        json!({
            "op": 2,
            "d": {
                "token": token,
                "intents": DISCORD_INTENTS,
                "properties": {
                    "os": std::env::consts::OS,
                    "browser": "kaede-agent",
                    "device": "kaede-agent"
                },
                "presence": {
                    "status": "online",
                    "activities": [{
                        "name": "Kaede Agent",
                        "type": 3
                    }],
                    "afk": false
                }
            }
        })
    };
    if let Err(err) = ws_sink.send(WsMessage::Text(handshake.to_string().into())).await {
        return GatewayExit::ResetAndBackoff(format!("Failed sending Identify/Resume: {err}"));
    }

    let (hb_out_tx, mut hb_out_rx) = mpsc::unbounded_channel::<String>();
    let (seq_tx, seq_rx) = watch::channel(resume.last_seq);
    let last_ack = Arc::new(Mutex::new(Instant::now()));
    let interval_ms = hello_ms.clamp(5_000, 120_000);

    let hb_ack = Arc::clone(&last_ack);
    let hb_task = tokio::spawn(async move {
        // Jitter first beat inside (0, interval) per Discord Gateway spec.
        tokio::time::sleep(Duration::from_millis((interval_ms / 2).max(1000))).await;
        let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
        loop {
            let seq_val = *seq_rx.borrow();
            let frame = json!({ "op": 1, "d": seq_val }).to_string();
            if hb_out_tx.send(frame).is_err() {
                break;
            }
            ticker.tick().await;
            let stale_secs = hb_ack.lock().await.elapsed().as_millis() as u64;
            if stale_secs > interval_ms * 2 + 5_000 {
                tracing::warn!(stale_secs, "Discord Gateway heartbeat ACK stalled; closing to resume");
                break;
            }
        }
    });

    let exit = loop {
        tokio::select! {
            Some(hb_json) = hb_out_rx.recv() => {
                if let Err(_err) = ws_sink.send(WsMessage::Text(hb_json.into())).await {
                    break GatewayExit::ResumeSoon;
                }
            }
            msg = ws_rx.next() => {
                let Some(frame) = msg else {
                    break GatewayExit::ResumeSoon;
                };
                match frame {
                    Ok(WsMessage::Text(raw)) => {
                        let Ok(payload) = serde_json::from_str::<Value>(&raw) else {
                            continue;
                        };
                        if let Some(s) = payload.get("s").and_then(|v| v.as_u64()) {
                            resume.last_seq = Some(s);
                            let _ = seq_tx.send(Some(s));
                        }
                        match payload.get("op").and_then(|v| v.as_u64()).unwrap_or(99) {
                            0 => {
                                let ev_type = payload.get("t").and_then(|v| v.as_str()).unwrap_or("");
                                let d = payload.get("d").unwrap_or(&Value::Null);
                                handle_dispatch_event(
                                    ev_type,
                                    d,
                                    app,
                                    http,
                                    token,
                                    resume,
                                    app_id_slot,
                                    thread_parents,
                                    question_uis,
                                    dedup,
                                    slash_synced,
                                )
                                .await;
                            }
                            1 => {
                                let req = json!({ "op": 1, "d": resume.last_seq }).to_string();
                                let _ = ws_sink.send(WsMessage::Text(req.into())).await;
                            }
                            7 => {
                                tracing::info!("Discord Gateway requested Op 7 Reconnect");
                                break GatewayExit::ResumeSoon;
                            }
                            9 => {
                                let resumable = payload.get("d").and_then(|v| v.as_bool()).unwrap_or(false);
                                if resumable {
                                    break GatewayExit::ResumeSoon;
                                } else {
                                    break GatewayExit::ResetAndBackoff("Invalid Session (non-resumable)".to_string());
                                }
                            }
                            11 => {
                                *last_ack.lock().await = Instant::now();
                            }
                            _ => {}
                        }
                    }
                    Ok(WsMessage::Close(Some(cf))) => {
                        let code: u16 = cf.code.into();
                        break map_close_code(code, cf.reason.to_string());
                    }
                    Ok(WsMessage::Close(None)) => {
                        break GatewayExit::ResumeSoon;
                    }
                    Ok(WsMessage::Ping(p)) => {
                        let _ = ws_sink.send(WsMessage::Pong(p)).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::debug!(error = %err, "Discord Gateway read error");
                        break GatewayExit::ResumeSoon;
                    }
                }
            }
        }
    };

    hb_task.abort();
    exit
}

fn map_close_code(code: u16, reason: String) -> GatewayExit {
    match code {
        4004 => GatewayExit::FatalAuth(format!("4004 Invalid Token: {reason}")),
        4014 => GatewayExit::DisallowedIntents,
        4010..=4013 | 4007 | 4009 => {
            GatewayExit::ResetAndBackoff(format!("Close code {code}: {reason}"))
        }
        _ => GatewayExit::ResumeSoon,
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_dispatch_event(
    ev_type: &str,
    d: &Value,
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    resume: &mut GatewayResumeState,
    app_id_slot: &Arc<Mutex<Option<String>>>,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    dedup: &Arc<Mutex<BoundedIdDedup>>,
    slash_synced: &Arc<std::sync::atomic::AtomicBool>,
) {
    match ev_type {
        "READY" => {
            if let Some(sid) = d.get("session_id").and_then(|v| v.as_str()) {
                resume.session_id = Some(sid.to_string());
            }
            if let Some(url) = d.get("resume_gateway_url").and_then(|v| v.as_str()) {
                resume.resume_gateway_url = Some(url.to_string());
            }
            if let Some(uid) = d.pointer("/user/id").and_then(|v| v.as_str()) {
                resume.bot_user_id = Some(uid.to_string());
            }
            let aid = d
                .pointer("/application/id")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            if let Some(ref id) = aid {
                *app_id_slot.lock().await = Some(id.clone());
                if !slash_synced.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    let sync_http = http.clone();
                    let sync_token = token.to_string();
                    let sync_aid = id.clone();
                    tokio::spawn(async move {
                        register_global_commands(&sync_http, &sync_token, &sync_aid).await;
                    });
                }
            }
            let tag = d
                .pointer("/user/username")
                .and_then(|v| v.as_str())
                .unwrap_or("discord-bot");
            tracing::info!(
                bot = %tag,
                bot_user_id = resume.bot_user_id.as_deref().unwrap_or("-"),
                "Discord Gateway READY"
            );
        }
        "RESUMED" => {
            tracing::info!("Discord Gateway session resumed");
        }
        "THREAD_CREATE" | "CHANNEL_CREATE" => {
            if let (Some(id), Some(parent_id)) = (
                d.get("id").and_then(|v| v.as_str()),
                d.get("parent_id").and_then(|v| v.as_str()),
            ) {
                thread_parents
                    .lock()
                    .await
                    .insert(id.to_string(), parent_id.to_string());
            }
        }
        "MESSAGE_CREATE" => {
            let msg = d.clone();
            let app_c = Arc::clone(app);
            let http_c = http.clone();
            let token_c = token.to_string();
            let bot_id = resume.bot_user_id.clone();
            let parents_c = Arc::clone(thread_parents);
            let qu_c = Arc::clone(question_uis);
            let dedup_c = Arc::clone(dedup);
            tokio::spawn(async move {
                handle_message_create(
                    &app_c,
                    &http_c,
                    &token_c,
                    bot_id.as_deref(),
                    &parents_c,
                    &qu_c,
                    &dedup_c,
                    &msg,
                )
                .await;
            });
        }
        "INTERACTION_CREATE" => {
            let inter = d.clone();
            let app_c = Arc::clone(app);
            let http_c = http.clone();
            let token_c = token.to_string();
            let aid_c = app_id_slot.lock().await.clone();
            let parents_c = Arc::clone(thread_parents);
            let qu_c = Arc::clone(question_uis);
            tokio::spawn(async move {
                handle_interaction_create(
                    &app_c,
                    &http_c,
                    &token_c,
                    aid_c.as_deref(),
                    &parents_c,
                    &qu_c,
                    &inter,
                )
                .await;
            });
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_message_create(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    bot_user_id: Option<&str>,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    _question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    dedup: &Arc<Mutex<BoundedIdDedup>>,
    msg: &Value,
) {
    let msg_id = msg.get("id").and_then(|v| v.as_str()).unwrap_or("");
    if !msg_id.is_empty() && !dedup.lock().await.insert_if_new(msg_id) {
        return;
    }

    let author_id = msg
        .pointer("/author/id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let author_is_bot = msg
        .pointer("/author/bot")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || bot_user_id.is_some_and(|bid| bid == author_id);
    let is_webhook = msg.get("webhook_id").is_some_and(|v| !v.is_null());

    let channel_id = msg.get("channel_id").and_then(|v| v.as_str()).unwrap_or("");
    if channel_id.is_empty() {
        return;
    }
    let is_dm = msg.get("guild_id").is_none_or(Value::is_null);

    let parent_id = if is_dm {
        None
    } else {
        let cached = thread_parents.lock().await.get(channel_id).cloned();
        if cached.is_some() {
            cached
        } else {
            msg.pointer("/thread/parent_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        }
    };

    let raw_content = extract_message_content(msg);
    let mentions_bot = bot_user_id.is_some_and(|bid| {
        msg.get("mentions")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| arr.iter().any(|u| u.get("id").and_then(|v| v.as_str()) == Some(bid)))
            || raw_content.contains(&format!("<@{bid}>"))
            || raw_content.contains(&format!("<@!{bid}>"))
    });
    let reply_to_bot = bot_user_id.is_some_and(|bid| {
        msg.pointer("/referenced_message/author/id")
            .and_then(|v| v.as_str())
            == Some(bid)
    });

    match check_message_authorization(
        &app.cfg.channels.discord,
        author_id,
        author_is_bot,
        is_webhook,
        channel_id,
        parent_id.as_deref(),
        is_dm,
        mentions_bot,
        reply_to_bot,
    ) {
        AuthDecision::Allow => {}
        AuthDecision::Reject(reason) => {
            if reason == "empty_allowed_users" || reason == "unauthorized_user" {
                tracing::warn!(
                    author_id = %author_id,
                    channel_id = %channel_id,
                    reason,
                    "blocked unauthorized Discord message"
                );
            }
            return;
        }
    }

    let mut clean_text = strip_bot_mention(&raw_content, bot_user_id);

    let (images, attach_notes) =
        collect_discord_attachments(http, msg, &app.paths.blobs_dir).await;
    if !attach_notes.is_empty() {
        let joined = attach_notes.join("\n");
        if clean_text.is_empty() {
            clean_text = joined;
        } else {
            clean_text = format!("{clean_text}\n\n{joined}");
        }
    }
    if clean_text.trim().is_empty() && images.is_empty() {
        return;
    }

    let active_session = match app.resolve_peer_session(
        ChannelKind::Discord,
        channel_id,
        &app.cfg.channels.discord.default_session,
    ) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, "failed to resolve Discord session");
            return;
        }
    };

    if clean_text.starts_with('/') {
        if let Some(reply_md) = handle_discord_slash_command(
            app,
            http,
            token,
            channel_id,
            &active_session,
            &clean_text,
        )
        .await
        {
            for chunk in split_discord_chunks(&reply_md) {
                let _ = dc_send_message(http, token, app, channel_id, &chunk, None).await;
            }
        }
        return;
    }

    // Resolve any pending `ask_question` before queueing/steering a new turn.
    if let Some(pending) = app.get_pending_question(&active_session).await {
        let (answers, custom) = parse_question_reply(&pending, &clean_text);
        match app
            .resolve_question(&active_session, &pending.id, answers, custom)
            .await
        {
            Ok(summary) => {
                let _ = dc_send_message(
                    http,
                    token,
                    app,
                    channel_id,
                    &format!("**Respondido:**\n{summary}"),
                    None,
                )
                .await;
                return;
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to resolve pending Discord question");
            }
        }
    }

    let final_prompt = if clean_text.trim().is_empty() && !images.is_empty() {
        "Inspecciona la imagen adjunta.".to_string()
    } else {
        clean_text
    };

    let _ = dc_trigger_typing(http, token, channel_id).await;

    let run_app = Arc::clone(app);
    let run_http = http.clone();
    let run_token = token.to_string();
    let run_ch = channel_id.to_string();
    tokio::spawn(async move {
        match run_app
            .submit_user_message(&active_session, &final_prompt, images, ChannelKind::Discord, None)
            .await
        {
            Ok(SubmitOutcome::Steered { .. }) => {}
            Ok(SubmitOutcome::RanTurn(_)) => {}
            Err(err) => {
                tracing::warn!(error = %err, session = %active_session, "Discord turn failed");
                let err_msg = format!("**Error:** {}", clip_inline_preview(&format!("{err:#}"), 1200));
                let _ = dc_send_message(&run_http, &run_token, &run_app, &run_ch, &err_msg, None).await;
            }
        }
    });
}

fn extract_message_content(msg: &Value) -> String {
    let direct = msg
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if !direct.is_empty() {
        return direct;
    }
    // Forwarded message snapshots (Hermes pattern).
    if let Some(snaps) = msg.get("message_snapshots").and_then(|v| v.as_array()) {
        let parts: Vec<String> = snaps
            .iter()
            .filter_map(|s| s.pointer("/message/content").and_then(|v| v.as_str()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    String::new()
}

pub(crate) fn strip_bot_mention(text: &str, bot_user_id: Option<&str>) -> String {
    let Some(bid) = bot_user_id else {
        return text.trim().to_string();
    };
    text.replace(&format!("<@{bid}>"), "")
        .replace(&format!("<@!{bid}>"), "")
        .trim()
        .to_string()
}

async fn handle_interaction_create(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    app_id: Option<&str>,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    inter: &Value,
) {
    let inter_id = inter.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let inter_token = inter.get("token").and_then(|v| v.as_str()).unwrap_or("");
    let inter_type = inter.get("type").and_then(|v| v.as_u64()).unwrap_or(0);
    if inter_id.is_empty() || inter_token.is_empty() {
        return;
    }

    let user_obj = inter.pointer("/member/user").or_else(|| inter.get("user"));
    let user_id = user_obj
        .and_then(|u| u.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let user_is_bot = user_obj
        .and_then(|u| u.get("bot"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let channel_id = inter.get("channel_id").and_then(|v| v.as_str());
    let is_dm = inter.get("guild_id").is_none_or(Value::is_null);
    let parent_id = if is_dm {
        None
    } else if let Some(cid) = channel_id {
        thread_parents.lock().await.get(cid).cloned()
    } else {
        None
    };

    if let AuthDecision::Reject(reason) = check_interaction_authorization(
        &app.cfg.channels.discord,
        user_id,
        user_is_bot,
        channel_id,
        parent_id.as_deref(),
        is_dm,
    ) {
        tracing::warn!(user_id = %user_id, reason, "blocked unauthorized Discord interaction");
        let _ = dc_interaction_callback(
            http,
            inter_id,
            inter_token,
            json!({
                "type": 4,
                "data": { "content": "No autorizado.", "flags": 64 }
            }),
        )
        .await;
        return;
    }

    match inter_type {
        // Application Slash Command
        2 => {
            let Some(cid) = channel_id else { return };
            let cmd_name = inter
                .pointer("/data/name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let arg = extract_slash_option_text(inter.pointer("/data/options"));
            let full_text = if arg.is_empty() {
                format!("/{cmd_name}")
            } else {
                format!("/{cmd_name} {arg}")
            };

            // Acknowledge quickly within Discord's 3-second deadline using deferred reply.
            let _ = dc_interaction_callback(
                http,
                inter_id,
                inter_token,
                json!({ "type": 5 }),
            )
            .await;

            let active_session = match app.resolve_peer_session(
                ChannelKind::Discord,
                cid,
                &app.cfg.channels.discord.default_session,
            ) {
                Ok(s) => s,
                Err(err) => {
                    edit_interaction_followup(http, app_id, inter_token, &format!("Error: {err:#}"))
                        .await;
                    return;
                }
            };

            let reply = handle_discord_slash_command(
                app,
                http,
                token,
                cid,
                &active_session,
                &full_text,
            )
            .await
            .unwrap_or_else(|| "Comando procesado.".to_string());
            let first = split_discord_chunks(&reply)
                .into_iter()
                .next()
                .unwrap_or_else(|| "Listo.".to_string());
            edit_interaction_followup(http, app_id, inter_token, &first).await;
        }
        // Message Component (Buttons for ask_question / resume quick actions)
        3 => {
            let custom_id = inter
                .pointer("/data/custom_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            handle_component_click(app, http, inter_id, inter_token, question_uis, custom_id).await;
        }
        _ => {}
    }
}

fn extract_slash_option_text(options: Option<&Value>) -> String {
    let Some(arr) = options.and_then(|v| v.as_array()) else {
        return String::new();
    };
    let mut parts = Vec::new();
    for opt in arr {
        if let Some(s) = opt.get("value").and_then(|v| v.as_str()) {
            parts.push(s.trim().to_string());
        } else if let Some(i) = opt.get("value").and_then(|v| v.as_i64()) {
            parts.push(i.to_string());
        } else if let Some(b) = opt.get("value").and_then(|v| v.as_bool()) {
            parts.push(b.to_string());
        }
    }
    parts.join(" ")
}

async fn edit_interaction_followup(
    http: &Client,
    app_id: Option<&str>,
    inter_token: &str,
    content: &str,
) {
    let Some(aid) = app_id else { return };
    let url = format!("{DC_API_BASE}/webhooks/{aid}/{inter_token}/messages/@original");
    let clipped: String = content.chars().take(DISCORD_PREVIEW_MAX_CHARS).collect();
    let _ = http
        .patch(&url)
        .json(&json!({ "content": clipped }))
        .send()
        .await;
}

async fn handle_component_click(
    app: &Arc<DaemonApp>,
    http: &Client,
    inter_id: &str,
    inter_token: &str,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    custom_id: &str,
) {
    if let Some(rest) = custom_id.strip_prefix("q:") {
        let mut parts = rest.splitn(3, ':');
        if let (Some(qid), Some(qi_str), Some(oi_str)) = (parts.next(), parts.next(), parts.next())
            && let (Ok(qi), Ok(oi)) = (qi_str.parse::<usize>(), oi_str.parse::<usize>())
            && let Some(ui) = question_uis.lock().await.remove(qid)
        {
            let chosen = ui
                .question
                .questions
                .get(qi)
                .and_then(|q| q.options.get(oi))
                .cloned()
                .unwrap_or_else(|| format!("Opción {}", oi + 1));
            match app
                .resolve_question(&ui.question.session_id, qid, vec![vec![oi]], None)
                .await
            {
                Ok(_) => {
                    let _ = dc_interaction_callback(
                        http,
                        inter_id,
                        inter_token,
                        json!({
                            "type": 7,
                            "data": {
                                "content": format!("**Respondido:** {chosen}"),
                                "components": []
                            }
                        }),
                    )
                    .await;
                    return;
                }
                Err(err) => {
                    let _ = dc_interaction_callback(
                        http,
                        inter_id,
                        inter_token,
                        json!({
                            "type": 4,
                            "data": { "content": format!("Error: {err:#}"), "flags": 64 }
                        }),
                    )
                    .await;
                    return;
                }
            }
        }
    } else if let Some(rest) = custom_id.strip_prefix("qt:") {
        let mut parts = rest.splitn(3, ':');
        if let (Some(qid), Some(qi_str), Some(oi_str)) = (parts.next(), parts.next(), parts.next())
            && let (Ok(qi), Ok(oi)) = (qi_str.parse::<usize>(), oi_str.parse::<usize>())
        {
            let updated_payload = {
                let mut guard = question_uis.lock().await;
                if let Some(ui) = guard.get_mut(qid)
                    && let Some(sel) = ui.selections.get_mut(qi)
                {
                    let multi = ui
                        .question
                        .questions
                        .get(qi)
                        .is_some_and(|q| q.is_multi_select);
                    if multi {
                        if let Some(pos) = sel.iter().position(|&x| x == oi) {
                            sel.remove(pos);
                        } else {
                            sel.push(oi);
                        }
                    } else {
                        sel.clear();
                        sel.push(oi);
                    }
                    Some(render_discord_question(ui))
                } else {
                    None
                }
            };
            if let Some((text, components)) = updated_payload {
                let mut data = json!({ "content": text });
                if let Some(comps) = components {
                    data["components"] = comps;
                }
                let _ = dc_interaction_callback(
                    http,
                    inter_id,
                    inter_token,
                    json!({ "type": 7, "data": data }),
                )
                .await;
                return;
            }
        }
    } else if let Some(qid) = custom_id.strip_prefix("qs:")
        && let Some(ui) = question_uis.lock().await.remove(qid)
    {
        if ui.selections.iter().all(|v| v.is_empty()) {
            question_uis.lock().await.insert(qid.to_string(), ui);
            let _ = dc_interaction_callback(
                http,
                inter_id,
                inter_token,
                json!({
                    "type": 4,
                    "data": { "content": "Selecciona al menos una opción primero.", "flags": 64 }
                }),
            )
            .await;
            return;
        }
        match app
            .resolve_question(&ui.question.session_id, qid, ui.selections.clone(), None)
            .await
        {
            Ok(summary) => {
                let _ = dc_interaction_callback(
                    http,
                    inter_id,
                    inter_token,
                    json!({
                        "type": 7,
                        "data": {
                            "content": format!("**Respondido:**\n{summary}"),
                            "components": []
                        }
                    }),
                )
                .await;
                return;
            }
            Err(err) => {
                let _ = dc_interaction_callback(
                    http,
                    inter_id,
                    inter_token,
                    json!({
                        "type": 4,
                        "data": { "content": format!("Error: {err:#}"), "flags": 64 }
                    }),
                )
                .await;
                return;
            }
        }
    }

    let _ = dc_interaction_callback(
        http,
        inter_id,
        inter_token,
        json!({
            "type": 4,
            "data": { "content": "Esta pregunta ya expiró o fue respondida.", "flags": 64 }
        }),
    )
    .await;
}

/// Handle slash/text commands on Discord. Returns optional immediate markdown reply.
async fn handle_discord_slash_command(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    channel_id: &str,
    active_session: &str,
    text: &str,
) -> Option<String> {
    let trimmed = text.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd.as_str() {
        "/start" | "/help" => Some(format_help_md()),
        "/sethome" => {
            let _ = app.store.set_kv(HOME_CHANNEL_KV_KEY, channel_id);
            Some(format!(
                "**Canal principal fijado:** `{channel_id}`\nLas notificaciones proactivas y tareas programadas se enviarán aquí."
            ))
        }
        "/status" => {
            if let Ok(Some(s)) = app.store.get_session(active_session) {
                let running = app.is_session_running(active_session).await;
                let subs = app.list_subagents_for_session(active_session).await;
                let jobs = app.list_background_tasks_for_session(active_session).await;
                let ctx_win = app.cfg.prompt.context_window_tokens.max(1) as u64;
                let active_ctx = s.usage.active_context_tokens();
                let pct = ((active_ctx as f64 / ctx_win as f64) * 100.0).min(100.0);
                let cache_rate = if s.usage.total_prompt_tokens() > 0 {
                    format!(
                        "{:.1}% (último {:.1}%)",
                        s.usage.cache_hit_ratio() * 100.0,
                        s.usage.last_cache_hit_ratio() * 100.0
                    )
                } else {
                    "—".to_string()
                };
                let state = if running { "En ejecución" } else { "En espera" };
                let title = if s.title.trim().is_empty() { &s.id } else { &s.title };
                Some(format!(
                    "**Estado actual**\n\
                     • **Estado:** {state}\n\
                     • **Sesión:** `{title}` (`{}`)\n\
                     • **Modelo:** `{}`\n\
                     • **Modo:** `{}` · **Ruta:** `{:?}`\n\
                     • **Contexto:** `{active_ctx} / {ctx_win} tokens` (`{pct:.1}%` · caché `{cache_rate}`)\n\
                     • **Subagentes / procesos:** `{}` subagentes · `{}` procesos\n\
                     • **Directorio:** `{}`",
                    s.id,
                    s.model,
                    s.mode.as_str(),
                    s.route,
                    subs.len(),
                    jobs.len(),
                    s.cwd
                ))
            } else {
                Some("No se encontró la sesión activa.".to_string())
            }
        }
        "/sessions" | "/resume" if arg.is_empty() => {
            let mut out = build_resume_summary_md(app, active_session, false).await;
            if let Ok(list) = app.store.list_sessions() {
                if !list.is_empty() {
                    let _ = write!(
                        out,
                        "\n\n**Sesiones recientes (usa `/resume <id|n>`):**"
                    );
                    for (idx, s) in list.into_iter().take(12).enumerate() {
                        let mark = if s.id == active_session { "* " } else { "" };
                        let label = if s.title.trim().is_empty() { &s.id } else { &s.title };
                        let tasks = if s.steps.is_empty() {
                            String::new()
                        } else {
                            let done = s
                                .steps
                                .iter()
                                .filter(|st| matches!(st.status, StepStatus::Done | StepStatus::Skipped))
                                .count();
                            format!(" · tareas {done}/{}", s.steps.len())
                        };
                        let _ = write!(
                            out,
                            "\n`{}.` {mark}**{label}** (`{}` · {} msgs{tasks})",
                            idx + 1,
                            s.id,
                            s.message_count
                        );
                    }
                }
            }
            Some(out)
        }
        "/resume" => {
            let target_id = if let Ok(idx) = arg.parse::<usize>()
                && idx >= 1
                && let Ok(list) = app.store.list_sessions()
                && let Some(chosen) = list.get(idx - 1)
            {
                chosen.id.clone()
            } else {
                arg.to_string()
            };
            match app
                .handle_command(
                    active_session,
                    ControlCommand::SwitchSession {
                        session_id: target_id.clone(),
                    },
                    ChannelKind::Discord,
                )
                .await
            {
                Ok(_) => {
                    let _ = app
                        .store
                        .set_channel_binding(ChannelKind::Discord, channel_id, &target_id, true);
                    Some(build_resume_summary_md(app, &target_id, true).await)
                }
                Err(err) => Some(format!("**Error:** {err:#}")),
            }
        }
        "/tasks" => {
            if let Ok(Some(s)) = app.store.get_session(active_session) {
                let subs = app.list_subagents_for_session(active_session).await;
                let jobs = app.list_background_tasks_for_session(active_session).await;
                let mut md = format!("**Tareas y progreso activos**\n**Sesión:** `{}`", s.id);
                if !s.steps.is_empty() {
                    let total = s.steps.len();
                    let done = s
                        .steps
                        .iter()
                        .filter(|st| matches!(st.status, StepStatus::Done | StepStatus::Skipped))
                        .count();
                    let pct = (done * 100) / total.max(1);
                    let filled = (done * 10) / total.max(1);
                    let bar = format!("{}{}", "█".repeat(filled), "░".repeat(10 - filled));
                    let _ = write!(md, "\n**Progreso:** `[{bar}]` {done}/{total} ({pct}%)");
                    for st in &s.steps {
                        let _ = write!(md, "\n• {} {}", st.status.symbol(), st.title);
                    }
                }
                if !subs.is_empty() {
                    let _ = write!(md, "\n\n**Subagentes ({}):**", subs.len());
                    for sub in &subs {
                        let sym = match sub.status {
                            SubagentStatus::Running => "◐",
                            SubagentStatus::Waiting | SubagentStatus::Completed => "✓",
                            SubagentStatus::Failed | SubagentStatus::Killed => "✗",
                        };
                        let wt = if sub.workspace == "worktree" { " [wt]" } else { "" };
                        let _ = write!(
                            md,
                            "\n• {sym} **{}** (`{}`){wt} — {:?}",
                            sub.role, sub.type_name, sub.status
                        );
                    }
                }
                if !jobs.is_empty() {
                    let _ = write!(md, "\n\n**Procesos en segundo plano ({}):**", jobs.len());
                    for j in &jobs {
                        let status = if j.running {
                            format!("en ejecución · {}s", j.elapsed_secs)
                        } else {
                            format!("exit={}", j.exit_code.unwrap_or(0))
                        };
                        let _ = write!(md, "\n• `{}` ({status}) — `{}`", j.id, j.command);
                    }
                }
                if s.steps.is_empty() && subs.is_empty() && jobs.is_empty() {
                    md.push_str("\nNo hay checklist ni tareas en ejecución.");
                }
                Some(md)
            } else {
                Some("No se encontró la sesión activa.".to_string())
            }
        }
        "/unbind" => {
            let _ = app
                .store
                .remove_channel_binding(ChannelKind::Discord, channel_id);
            Some("**Sesión desvinculada.**\nEl próximo mensaje iniciará una conversación nueva y limpia.".to_string())
        }
        "/btw" => {
            if arg.is_empty() {
                return Some("Uso: `/btw <pregunta>`\nResponde aparte usando el contexto actual sin alterar el historial.".to_string());
            }
            let btw_app = Arc::clone(app);
            let btw_http = http.clone();
            let btw_token = token.to_string();
            let btw_cid = channel_id.to_string();
            let btw_sid = active_session.to_string();
            let btw_q = arg.to_string();
            tokio::spawn(async move {
                match btw_app.run_btw(&btw_sid, &btw_q).await {
                    Ok(ans) => {
                        let body = format!("**/btw:** *{}*\n\n{}", btw_q, ans);
                        for chunk in split_discord_chunks(&body) {
                            let _ = dc_send_message(&btw_http, &btw_token, &btw_app, &btw_cid, &chunk, None).await;
                        }
                    }
                    Err(err) => {
                        let _ = dc_send_message(
                            &btw_http,
                            &btw_token,
                            &btw_app,
                            &btw_cid,
                            &format!("**Error /btw:** {err:#}"),
                            None,
                        )
                        .await;
                    }
                }
            });
            None
        }
        _ => {
            if let Some(parsed) = parse_control_command(trimmed) {
                match app
                    .handle_command(active_session, parsed.clone(), ChannelKind::Discord)
                    .await
                {
                    Ok(reply) => {
                        match parsed {
                            ControlCommand::SwitchSession { ref session_id } => {
                                let _ = app.store.set_channel_binding(
                                    ChannelKind::Discord,
                                    channel_id,
                                    session_id,
                                    true,
                                );
                            }
                            ControlCommand::NewSession { .. } => {
                                if let Some(start) = reply.find('\'')
                                    && let Some(end) = reply[start + 1..].find('\'')
                                {
                                    let new_id = &reply[start + 1..start + 1 + end];
                                    let _ = app.store.set_channel_binding(
                                        ChannelKind::Discord,
                                        channel_id,
                                        new_id,
                                        false,
                                    );
                                }
                            }
                            _ => {}
                        }
                        Some(format_command_reply_md(&parsed, &reply))
                    }
                    Err(err) => Some(format!("**Error:** {err:#}")),
                }
            } else {
                Some(format!(
                    "Comando desconocido: `{cmd}`\nUsa `/help` para ver los comandos disponibles."
                ))
            }
        }
    }
}

async fn build_resume_summary_md(app: &DaemonApp, sid: &str, switched: bool) -> String {
    let Ok(Some(s)) = app.store.get_session(sid) else {
        return format!("Sesión `{sid}`");
    };
    let subs = app.list_subagents_for_session(sid).await;
    let jobs = app.list_background_tasks_for_session(sid).await;
    let msgs = app.store.get_messages(sid, Some(16)).unwrap_or_default();
    let heading = if switched {
        "**Sesión reanudada**"
    } else {
        "**Sesión actual**"
    };
    let mut md = format!(
        "{heading}\n**{}** (`{}`)\n{} msgs · modo `{}` · `{}`",
        s.title,
        s.id,
        s.message_count,
        s.mode.as_str(),
        s.cwd
    );
    if !s.steps.is_empty() {
        let done = s
            .steps
            .iter()
            .filter(|st| matches!(st.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        let _ = write!(md, "\n\n**Tareas ({done}/{}):**", s.steps.len());
        for st in s.steps.iter().take(6) {
            let _ = write!(md, "\n• {} {}", st.status.symbol(), st.title);
        }
    }
    if !subs.is_empty() || !jobs.is_empty() {
        let _ = write!(
            md,
            "\n\n**Activos:** {} subagentes, {} procesos",
            subs.len(),
            jobs.len()
        );
    }
    let recent: Vec<_> = msgs
        .into_iter()
        .filter(|m| matches!(m.role.as_str(), "user" | "assistant") && !m.content.trim().is_empty())
        .collect();
    if !recent.is_empty() {
        md.push_str("\n\n**Últimos mensajes:**");
        let start = recent.len().saturating_sub(4);
        for m in &recent[start..] {
            let who = if m.role == "user" {
                format_channel_label(m.source_channel)
            } else {
                "Kaede"
            };
            let snippet = clip_inline_preview(&m.content, 180);
            let _ = write!(md, "\n• **{who}:** {snippet}");
        }
    }
    md
}

fn format_help_md() -> String {
    "**Comandos de Kaede (Discord)**\n\n\
     **Sesiones**\n\
     • `/new [id]` — Iniciar sesión limpia\n\
     • `/resume [id|n]` — Ver mensajes/tareas o reanudar sesión\n\
     • `/rewind [n]` — Deshacer los últimos n turnos\n\
     • `/rename <título>` — Renombrar sesión\n\
     • `/bind <id>` / `/unbind` — Fijar o desvincular canal\n\
     • `/sethome` — Fijar canal principal para entregas proactivas\n\n\
     **Ejecución y estado**\n\
     • `/status` — Estado, modelo, caché y tokens\n\
     • `/tasks` — Checklist vivo, subagentes y procesos\n\
     • `/mode <build|plan>` — Alternar Build y Plan (solo lectura)\n\
     • `/model <id>` — Cambiar modelo activo\n\
     • `/cwd <ruta>` — Cambiar directorio de trabajo\n\
     • `/route <all|origin|tui|telegram|discord|whatsapp>` — Entrega en vivo\n\
     • `/btw <pregunta>` — Pregunta rápida aparte\n\
     • `/compact` — Resumir turnos antiguos\n\
     • `/abort` — Detener ejecución en curso\n\n\
     **MCP y codebase**\n\
     • `/mcp` — Estado de servidores MCP\n\
     • `/mcp add|remove|reload` — Hotplug sin reiniciar\n\
     • `/index [ruta]` — Indexar workspace en grafo de codebase"
        .to_string()
}

fn format_command_reply_md(cmd: &ControlCommand, raw_reply: &str) -> String {
    match cmd {
        ControlCommand::NewSession { .. } => {
            format!("**Nueva sesión iniciada**\n`{raw_reply}`")
        }
        ControlCommand::Rewind { .. } => {
            format!("**Turno revertido**\n{raw_reply}")
        }
        ControlCommand::SetModel { model } => format!("Modelo cambiado a `{model}`"),
        ControlCommand::SetMode { mode } => format!("Modo cambiado a `{}`", mode.as_str()),
        ControlCommand::SetCwd { cwd } => format!("Directorio cambiado a `{cwd}`"),
        ControlCommand::RenameSession { title } => format!("Título actualizado: **{title}**"),
        ControlCommand::Abort => "**Detención solicitada.** Puedes continuar esta sesión.".to_string(),
        ControlCommand::McpList => format!("**Servidores MCP**\n```\n{raw_reply}\n```"),
        ControlCommand::CodebaseIndex { .. } => {
            format!("**Indexado de codebase**\n```\n{raw_reply}\n```")
        }
        _ => raw_reply.to_string(),
    }
}

fn resolve_target_channel(app: &DaemonApp, session_id: &str) -> Option<String> {
    if let Ok(bindings) = app.store.list_bindings_for_session(session_id) {
        for (ch, peer) in bindings {
            if ch == "discord" && !peer.trim().is_empty() {
                return Some(peer);
            }
        }
    }
    if let Ok(Some(saved_home)) = app.store.get_kv(HOME_CHANNEL_KV_KEY)
        && !saved_home.trim().is_empty()
    {
        return Some(saved_home.trim().to_string());
    }
    let home = DiscordConfig::normalize_id(&app.cfg.channels.discord.home_channel_id);
    (!home.is_empty()).then_some(home)
}

/// Render live progress draft in clean Discord Markdown without emojis.
fn render_discord_preview(draft: &ActiveDraft) -> String {
    let badge = draft
        .step_badge()
        .map(|b| format!(" · {b}"))
        .unwrap_or_default();
    let elapsed = format_elapsed(draft.started.elapsed());

    let mut action_line = if let Some(title) = draft.status_title {
        format!("**{title}...**{badge} · {elapsed}")
    } else {
        match &draft.activity {
            Activity::Thinking => {
                if draft.tool_count > 0 || !draft.steps.is_empty() {
                    let verb = THINKING_VERBS[draft.tick % THINKING_VERBS.len()];
                    format!("**Pensando ({verb})...**{badge} · {elapsed}")
                } else {
                    format!("**Pensando...**{badge} · {elapsed}")
                }
            }
            Activity::Tool { name, .. } => {
                let short = short_tool_name(name);
                let verb = tool_action_verb(name);
                format!("**{verb} {short}...**{badge} · {elapsed}")
            }
            Activity::Writing => format!("**Escribiendo...**{badge} · {elapsed}"),
        }
    };

    if let Some(ref note) = draft.retry_note {
        let clipped = clip_inline_preview(note, 110);
        let _ = write!(action_line, "\n> `{clipped}`");
    }

    let mut sections: Vec<String> = vec![action_line];

    if !draft.steps.is_empty() {
        let total = draft.steps.len();
        let done = draft
            .steps
            .iter()
            .filter(|s| matches!(s.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        let pct = (done * 100) / total.max(1);
        let active = draft
            .steps
            .iter()
            .find(|s| s.status == StepStatus::InProgress);
        let pending = draft
            .steps
            .iter()
            .filter(|s| s.status == StepStatus::Pending)
            .count();

        let mut plan_block = format!("> **Plan · {done}/{total} ({pct}%)**");
        if let Some(cur) = active {
            let _ = write!(
                plan_block,
                "\n> **En curso:** {}",
                clip_inline_preview(&cur.title, 76)
            );
        }
        let mut status_bits = Vec::new();
        if done > 0 {
            status_bits.push(format!("{done} completadas"));
        }
        if pending > 0 {
            status_bits.push(format!("{pending} pendientes"));
        }
        if !status_bits.is_empty() {
            let _ = write!(plan_block, "\n> *{}*", status_bits.join(" · "));
        }
        sections.push(plan_block);
    }

    if draft.tool_count > 0 || matches!(draft.activity, Activity::Tool { .. }) {
        let mut items: Vec<String> = Vec::new();
        let start = draft.recent_actions.len().saturating_sub(4);
        for (lbl, cnt) in &draft.recent_actions[start..] {
            if *cnt > 1 {
                items.push(format!("{lbl} ×{cnt}"));
            } else {
                items.push(lbl.clone());
            }
        }
        if let Activity::Tool { name, started } = &draft.activity {
            items.push(format!("`[>]` {} ({}s)", short_tool_name(name), started.elapsed().as_secs()));
        }
        sections.push(format!(
            "> **Actividad · {} llamadas**\n> {}",
            draft.tool_count,
            items.join(" · ")
        ));
    }

    if let Some(ref tool) = draft.last_tool_name {
        let short = short_tool_name(tool);
        let cmd_state = match (&draft.last_tool_command, draft.last_tool_running) {
            (Some(c), true) => format!("En ejecución · {short}\n> `{}`", clip_inline_preview(c, 130)),
            (Some(c), false) => format!("Último · {short}\n> `{}`", clip_inline_preview(c, 130)),
            (None, true) => format!("En ejecución · {short}"),
            (None, false) => format!("Último · {short}"),
        };
        sections.push(format!("> **{cmd_state}**"));
    }

    let trimmed = draft.buf.trim();
    if !trimmed.is_empty() {
        let header_block = sections.join("\n\n");
        let header_chars = header_block.chars().count();
        let max_body = DISCORD_PREVIEW_MAX_CHARS.saturating_sub(header_chars + 16);
        let preview_body = clip_tail_chars(trimmed, max_body);
        format!("{header_block}\n---\n{preview_body}")
    } else {
        let joined = sections.join("\n\n");
        joined.chars().take(DISCORD_PREVIEW_MAX_CHARS).collect()
    }
}

fn clip_tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars || max_chars < 40 {
        return text.chars().take(max_chars).collect();
    }
    let tail: String = text
        .chars()
        .skip(total.saturating_sub(max_chars - 6))
        .collect();
    format!("...\n{tail}")
}

fn format_error_card_md(draft: Option<&ActiveDraft>, error: &str) -> String {
    let err_preview = clip_inline_preview(error, 500);
    let header = match draft {
        Some(d) => format!("**Error de proveedor · {}**", format_elapsed(d.started.elapsed())),
        None => "**Error de proveedor**".to_string(),
    };
    let footer = match draft.map(|d| d.tool_count).unwrap_or(0) {
        0 => "\n*Envía continúa para reintentar.*".to_string(),
        n => format!("\n*Progreso previo: {n} acciones. Envía continúa para retomar.*"),
    };
    format!("{header}\n```\n{err_preview}\n```{footer}")
}

pub(crate) fn split_discord_chunks(md: &str) -> Vec<String> {
    split_markdown_strict(md, DISCORD_CHUNK_CHARS)
}

async fn push_draft_preview(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    drafts: &Arc<Mutex<HashMap<String, ActiveDraft>>>,
    target: DraftPushTarget,
) {
    if dc_cooldown_remaining(&target.channel_id).is_some() {
        return;
    }
    if let Some(mid) = target.message_id {
        match dc_edit_message(
            http,
            token,
            app,
            &target.channel_id,
            &mid,
            &target.preview,
            None,
        )
        .await
        {
            Ok(()) => {
                if let Some(d) = drafts.lock().await.get_mut(&target.run_id) {
                    d.last_pushed_text = target.preview;
                }
                return;
            }
            Err(err) => {
                tracing::debug!(error = %err, "Discord edit failed during progress flush");
                // Fall back to fresh message if the original was deleted (10008).
                if !err.to_string().contains("10008") {
                    return;
                }
            }
        }
    }
    match dc_send_message(http, token, app, &target.channel_id, &target.preview, None).await {
        Ok(Some(new_id)) => {
            if let Some(d) = drafts.lock().await.get_mut(&target.run_id) {
                let _ = app
                    .store
                    .set_kv(&dc_progress_key(&d.session_id, &d.channel_id), &new_id);
                d.message_id = Some(new_id);
                d.last_pushed_text = target.preview;
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::warn!(error = %err, channel = %target.channel_id, "Discord send progress failed");
        }
    }
}

async fn deliver_final_text(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    draft_msg_id: Option<String>,
    text: &str,
) {
    let chunks = split_discord_chunks(text);
    for (idx, chunk) in chunks.into_iter().enumerate() {
        if let Some(rem) = dc_cooldown_remaining(channel_id) {
            tracing::warn!(channel = %channel_id, secs = rem.as_secs(), "waiting Discord rate-limit cooldown before final delivery");
            tokio::time::sleep(rem).await;
        }
        if idx == 0
            && let Some(ref mid) = draft_msg_id
            && dc_edit_message(http, token, app, channel_id, mid, &chunk, None)
                .await
                .is_ok()
        {
            continue;
        }
        if let Err(err) = dc_send_message(http, token, app, channel_id, &chunk, None).await {
            tracing::warn!(error = %err, channel = %channel_id, "Discord final delivery error");
        }
    }
}

fn render_discord_question(ui: &QuestionUi) -> (String, Option<Value>) {
    let q = &ui.question;
    let mut md = String::from("**Pregunta pendiente del agente**");
    if let Some(ref ctx) = q.context
        && !ctx.trim().is_empty()
    {
        for line in ctx.trim().lines() {
            let _ = write!(md, "\n> {line}");
        }
    }

    let multi_mode = q.questions.len() > 1 || q.questions.iter().any(|it| it.is_multi_select);
    for (qi, item) in q.questions.iter().enumerate() {
        if q.questions.len() > 1 {
            let _ = write!(md, "\n\n**{}. {}**", qi + 1, item.question);
        } else {
            let _ = write!(md, "\n\n**{}**", item.question);
        }
        for (oi, opt) in item.options.iter().enumerate() {
            let selected = ui.selections.get(qi).is_some_and(|v| v.contains(&oi));
            let mark = if selected { "[x] " } else { "" };
            let _ = write!(md, "\n  `{mark}[{}]` {opt}", oi + 1);
        }
    }

    let total_opts: usize = q.questions.iter().map(|it| it.options.len()).sum();
    if !multi_mode && q.questions.len() == 1 && q.questions[0].options.len() <= 25 {
        let buttons: Vec<Value> = q.questions[0]
            .options
            .iter()
            .enumerate()
            .map(|(oi, opt)| {
                let clipped: String = opt.chars().take(72).collect();
                json!({
                    "type": 2,
                    "style": 1,
                    "label": format!("{} · {}", oi + 1, clipped),
                    "custom_id": format!("q:{}:0:{}", q.id, oi)
                })
            })
            .collect();
        let rows: Vec<Value> = buttons
            .chunks(5)
            .map(|chunk| json!({ "type": 1, "components": chunk }))
            .collect();
        md.push_str("\n\n*Toca una opción o responde con texto libre.*");
        return (md, Some(Value::Array(rows)));
    }

    if total_opts > 0 && total_opts <= 20 {
        let mut rows: Vec<Value> = Vec::new();
        let mut buttons: Vec<Value> = Vec::new();
        for (qi, item) in q.questions.iter().enumerate() {
            for (oi, opt) in item.options.iter().enumerate() {
                let selected = ui.selections.get(qi).is_some_and(|v| v.contains(&oi));
                let prefix = if q.questions.len() > 1 {
                    format!("P{}.{} ", qi + 1, oi + 1)
                } else {
                    format!("{}. ", oi + 1)
                };
                let clipped: String = opt.chars().take(65).collect();
                buttons.push(json!({
                    "type": 2,
                    "style": if selected { 3 } else { 2 },
                    "label": format!("{prefix}{clipped}"),
                    "custom_id": format!("qt:{}:{qi}:{oi}", q.id)
                }));
            }
        }
        // Up to 4 option rows + 1 confirm row (Discord allows max 5 rows total).
        for chunk in buttons.chunks(5).take(4) {
            rows.push(json!({ "type": 1, "components": chunk }));
        }
        rows.push(json!({
            "type": 1,
            "components": [{
                "type": 2,
                "style": 1,
                "label": "Confirmar respuestas",
                "custom_id": format!("qs:{}", q.id)
            }]
        }));
        md.push_str("\n\n*Toca tus opciones y pulsa Confirmar respuestas, o escribe números (ej: 1 2) / texto libre.*");
        return (md, Some(Value::Array(rows)));
    }

    md.push_str("\n\n*Responde con el número (ej: 1 o 1,2) o escribe una respuesta libre.*");
    (md, None)
}

async fn send_question_prompt(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    q: &PendingQuestion,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
) {
    let ui = QuestionUi {
        question: q.clone(),
        selections: vec![Vec::new(); q.questions.len()],
    };
    let (md, components) = render_discord_question(&ui);
    question_uis.lock().await.insert(q.id.clone(), ui);
    let _ = dc_send_message(http, token, app, channel_id, &md, components).await;
}

async fn collect_discord_attachments(
    http: &Client,
    msg: &Value,
    blobs_dir: &Path,
) -> (Vec<ImageAttachment>, Vec<String>) {
    let mut images = Vec::new();
    let mut notes = Vec::new();
    let Some(atts) = msg.get("attachments").and_then(|v| v.as_array()) else {
        return (images, notes);
    };
    for att in atts {
        let Some(url) = att.get("url").and_then(|v| v.as_str()) else {
            continue;
        };
        let raw_name = att
            .get("filename")
            .and_then(|v| v.as_str())
            .map(sanitize_file_name)
            .unwrap_or_else(|| "attachment".to_string());
        let mime = att
            .get("content_type")
            .and_then(|v| v.as_str())
            .map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase())
            .unwrap_or_else(|| infer_mime_from_filename(&raw_name).to_string());
        let size = att.get("size").and_then(|v| v.as_u64());
        if size.is_some_and(|n| n > MAX_ATTACHMENT_BYTES) {
            notes.push(format!("[Archivo omitido (>20 MB): {raw_name}]"));
            continue;
        }
        match download_discord_file(http, url, blobs_dir, &raw_name, &mime).await {
            Ok(local_path) => {
                let candidate = ImageAttachment {
                    source: local_path.clone(),
                    mime: mime.clone(),
                    caption: None,
                    name: Some(raw_name.clone()),
                    size,
                };
                if candidate.is_raster_image() {
                    images.push(candidate);
                } else if (is_textual_mime(&mime) || is_textual_extension(&raw_name))
                    && let Some(content) = auto_read_text(Path::new(&local_path)).await
                {
                    notes.push(format!(
                        "[Archivo adjunto: {raw_name} ({local_path})]\n```\n{content}\n```"
                    ));
                } else {
                    notes.push(format!(
                        "[Archivo adjunto] {raw_name} ({mime}, {} bytes) -> {local_path}",
                        size.unwrap_or(0)
                    ));
                }
            }
            Err(err) => {
                notes.push(format!("[No se pudo descargar {raw_name}: {err}]"));
            }
        }
    }
    (images, notes)
}

fn infer_mime_from_filename(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "txt" | "log" | "rs" | "py" | "ts" | "js" | "toml" | "yaml" | "yml" => "text/plain",
        "json" => "application/json",
        "md" => "text/markdown",
        "csv" => "text/csv",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

fn is_textual_extension(name: &str) -> bool {
    let ext = Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "txt" | "md" | "log" | "json" | "toml" | "yaml" | "yml" | "csv" | "xml" | "rs" | "py" | "js" | "ts" | "sh" | "sql"
    )
}

async fn download_discord_file(
    http: &Client,
    url: &str,
    blobs_dir: &Path,
    filename: &str,
    mime: &str,
) -> anyhow::Result<String> {
    let resp = http.get(url).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("HTTP {}", resp.status());
    }
    let bytes = resp.bytes().await?;
    if bytes.len() as u64 > MAX_ATTACHMENT_BYTES {
        anyhow::bail!("archivo excede límite de 20 MB");
    }
    tokio::fs::create_dir_all(blobs_dir).await?;
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .or_else(|| ext_from_mime(mime).map(str::to_string))
        .unwrap_or_else(|| "bin".to_string());
    let out = blobs_dir.join(format!("dc-{}.{ext}", Uuid::new_v4()));
    tokio::fs::write(&out, &bytes).await?;
    Ok(out.display().to_string())
}

fn apply_rate_limit_headers(channel_id: &str, headers: &reqwest::header::HeaderMap) {
    let remaining = headers
        .get("x-ratelimit-remaining")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    if remaining == Some(0)
        && let Some(reset_after) = headers
            .get("x-ratelimit-reset-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
    {
        let secs = reset_after.ceil().max(1.0) as u64;
        record_dc_cooldown(channel_id, secs, None);
    }
}

async fn dc_trigger_typing(http: &Client, token: &str, channel_id: &str) -> anyhow::Result<()> {
    let _ = http
        .post(format!("{DC_API_BASE}/channels/{channel_id}/typing"))
        .header("Authorization", format!("Bot {token}"))
        .send()
        .await?;
    Ok(())
}

async fn dc_send_message(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    content: &str,
    components: Option<Value>,
) -> anyhow::Result<Option<String>> {
    let mut payload = json!({
        "content": content,
        "allowed_mentions": { "parse": [] }
    });
    if let Some(comps) = components {
        payload["components"] = comps;
    }
    let resp = http
        .post(format!("{DC_API_BASE}/channels/{channel_id}/messages"))
        .header("Authorization", format!("Bot {token}"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let hdr_retry = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    apply_rate_limit_headers(channel_id, resp.headers());
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if status == StatusCode::TOO_MANY_REQUESTS {
        let wait = parse_discord_retry_after(Some(&val), hdr_retry.as_deref());
        record_dc_cooldown(channel_id, wait, Some(&app.store));
        anyhow::bail!("Discord 429 cooldown={wait}s");
    }
    if !status.is_success() {
        anyhow::bail!("Discord POST /messages {status}: {val}");
    }
    Ok(val.get("id").and_then(|v| v.as_str()).map(str::to_string))
}

async fn dc_edit_message(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    message_id: &str,
    content: &str,
    components: Option<Value>,
) -> anyhow::Result<()> {
    let mut payload = json!({
        "content": content,
        "allowed_mentions": { "parse": [] }
    });
    if let Some(comps) = components {
        payload["components"] = comps;
    }
    let resp = http
        .patch(format!(
            "{DC_API_BASE}/channels/{channel_id}/messages/{message_id}"
        ))
        .header("Authorization", format!("Bot {token}"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let hdr_retry = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    apply_rate_limit_headers(channel_id, resp.headers());
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if status == StatusCode::TOO_MANY_REQUESTS {
        let wait = parse_discord_retry_after(Some(&val), hdr_retry.as_deref());
        record_dc_cooldown(channel_id, wait, Some(&app.store));
        anyhow::bail!("Discord 429 cooldown={wait}s");
    }
    if !status.is_success() {
        anyhow::bail!("Discord PATCH /messages/{message_id} {status}: {val}");
    }
    Ok(())
}

async fn dc_send_media_file(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    media: &MediaDelivery,
) -> anyhow::Result<()> {
    let bytes = tokio::fs::read(&media.path).await?;
    let fname = Path::new(&media.path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file.bin")
        .to_string();
    let payload_json = json!({
        "content": media.caption.as_deref().unwrap_or(""),
        "allowed_mentions": { "parse": [] }
    })
    .to_string();
    let part = multipart::Part::bytes(bytes).file_name(fname);
    let form = multipart::Form::new()
        .text("payload_json", payload_json)
        .part("files[0]", part);
    let resp = http
        .post(format!("{DC_API_BASE}/channels/{channel_id}/messages"))
        .header("Authorization", format!("Bot {token}"))
        .multipart(form)
        .send()
        .await?;
    let status = resp.status();
    if status == StatusCode::TOO_MANY_REQUESTS {
        let hdr = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let val: Value = resp.json().await.unwrap_or(Value::Null);
        let wait = parse_discord_retry_after(Some(&val), hdr.as_deref());
        record_dc_cooldown(channel_id, wait, Some(&app.store));
        anyhow::bail!("Discord media 429 cooldown={wait}s");
    }
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("Discord media upload HTTP {status}: {body}");
    }
    Ok(())
}

async fn dc_interaction_callback(
    http: &Client,
    interaction_id: &str,
    interaction_token: &str,
    payload: Value,
) -> anyhow::Result<()> {
    let _ = http
        .post(format!(
            "{DC_API_BASE}/interactions/{interaction_id}/{interaction_token}/callback"
        ))
        .json(&payload)
        .send()
        .await?;
    Ok(())
}

async fn register_global_commands(http: &Client, token: &str, app_id: &str) {
    let defs = json!([
        { "name": "new", "description": "Iniciar una sesión limpia", "options": [{ "type": 3, "name": "id", "description": "ID opcional", "required": false }] },
        { "name": "resume", "description": "Ver o reanudar sesión", "options": [{ "type": 3, "name": "id", "description": "ID o número de lista", "required": false }] },
        { "name": "status", "description": "Ver estado, modelo, contexto y caché" },
        { "name": "tasks", "description": "Ver checklist, subagentes y procesos activos" },
        { "name": "abort", "description": "Detener ejecución en curso" },
        { "name": "compact", "description": "Compactar historial conservando la cola" },
        { "name": "mode", "description": "Cambiar modo build o plan", "options": [{ "type": 3, "name": "mode", "description": "build o plan", "required": true }] },
        { "name": "model", "description": "Cambiar modelo activo", "options": [{ "type": 3, "name": "model", "description": "ID de modelo", "required": true }] },
        { "name": "btw", "description": "Pregunta rápida aparte sin alterar sesión", "options": [{ "type": 3, "name": "question", "description": "Pregunta", "required": true }] },
        { "name": "sethome", "description": "Fijar este canal para entregas proactivas" },
        { "name": "help", "description": "Listar comandos de Kaede" }
    ]);
    match http
        .put(format!("{DC_API_BASE}/applications/{app_id}/commands"))
        .header("Authorization", format!("Bot {token}"))
        .json(&defs)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => {
            tracing::debug!(app_id = %app_id, "Synced global Discord slash commands");
        }
        Ok(r) => {
            let st = r.status();
            let body = r.text().await.unwrap_or_default();
            tracing::warn!(status = %st, body = %body, "Discord slash command sync warning");
        }
        Err(err) => {
            tracing::debug!(error = %err, "Discord slash command sync failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner_only_cfg() -> DiscordConfig {
        DiscordConfig {
            enabled: true,
            allowed_users: vec!["<@!111222333444555666>".to_string()],
            ..Default::default()
        }
    }

    #[test]
    fn fail_closed_when_allowed_users_empty() {
        let mut cfg = DiscordConfig::default();
        cfg.enabled = true;
        cfg.allowed_channels = vec!["999".to_string()];
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                false,
                false,
                "999",
                None,
                true,
                true,
                false
            ),
            AuthDecision::Reject("empty_allowed_users")
        );
        assert_eq!(
            check_interaction_authorization(&cfg, "111222333444555666", false, Some("999"), None, false),
            AuthDecision::Reject("empty_allowed_users")
        );
    }

    #[test]
    fn rejects_non_owner_bots_and_webhooks_even_in_allowed_channels() {
        let mut cfg = owner_only_cfg();
        cfg.allowed_channels = vec!["999".to_string()];
        cfg.free_response_channels = vec!["999".to_string()];

        assert_eq!(
            check_message_authorization(
                &cfg,
                "777888999000111222",
                false,
                false,
                "999",
                None,
                false,
                true,
                true
            ),
            AuthDecision::Reject("unauthorized_user")
        );
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                true,
                false,
                "999",
                None,
                true,
                true,
                false
            ),
            AuthDecision::Reject("bot_or_webhook")
        );
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                false,
                true,
                "999",
                None,
                false,
                true,
                false
            ),
            AuthDecision::Reject("bot_or_webhook")
        );
    }

    #[test]
    fn owner_dm_and_guild_mention_rules_work_cleanly() {
        let cfg = owner_only_cfg();
        // Owner DM allowed without mention.
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                false,
                false,
                "dm1",
                None,
                true,
                false,
                false
            ),
            AuthDecision::Allow
        );
        // Guild without mention denied by default.
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                false,
                false,
                "ch1",
                None,
                false,
                false,
                false
            ),
            AuthDecision::Reject("mention_required")
        );
        // Guild with @mention allowed for owner.
        assert_eq!(
            check_message_authorization(
                &cfg,
                "111222333444555666",
                false,
                false,
                "ch1",
                None,
                false,
                true,
                false
            ),
            AuthDecision::Allow
        );
    }

    #[test]
    fn snowflake_normalization_and_mention_strip_handle_discord_formats() {
        assert_eq!(DiscordConfig::normalize_id("<@!123456>"), "123456");
        assert_eq!(DiscordConfig::normalize_id("<#7890>"), "7890");
        assert_eq!(
            DiscordConfig::normalize_id("https://discord.com/channels/111/222333/"),
            "222333"
        );
        assert_eq!(
            strip_bot_mention("<@!999> /status", Some("999")),
            "/status"
        );
        assert_eq!(strip_bot_mention("<@999> hola", Some("999")), "hola");
    }

    #[test]
    fn discord_chunking_respects_2000_char_cap_and_fences() {
        let huge = format!("```rust\n{}\n```", "let x = 42;\n".repeat(400));
        let chunks = split_discord_chunks(&huge);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(c.chars().count() <= 1900);
        }
        let unbroken = "x".repeat(4200);
        let unbroken_chunks = split_discord_chunks(&unbroken);
        assert!(unbroken_chunks.len() >= 3);
        for c in &unbroken_chunks {
            assert!(c.chars().count() <= 1900);
        }
    }

    #[test]
    fn retry_after_parser_handles_float_json_and_headers() {
        let val = json!({ "retry_after": 1.25 });
        assert_eq!(parse_discord_retry_after(Some(&val), None), 3);
        assert_eq!(parse_discord_retry_after(None, Some("4.1")), 6);
    }

    #[test]
    fn discord_preview_has_no_emojis_and_stays_under_cap() {
        let draft = ActiveDraft {
            session_id: "dc-1".to_string(),
            channel_id: "99".to_string(),
            message_id: None,
            last_pushed_text: String::new(),
            buf: "a".repeat(3000),
            last_edit: Instant::now(),
            started: Instant::now(),
            activity: Activity::Writing,
            last_tool_name: Some("bash".to_string()),
            last_tool_command: Some("cargo test --workspace".to_string()),
            last_tool_running: false,
            steps: vec![StepItem {
                title: "Implementar Discord".to_string(),
                status: StepStatus::InProgress,
            }],
            recent_actions: vec![("✓ bash".to_string(), 2)],
            tool_count: 2,
            status_title: None,
            retry_note: None,
            tick: 0,
            dirty: true,
        };
        let rendered = render_discord_preview(&draft);
        assert!(rendered.chars().count() <= DISCORD_PREVIEW_MAX_CHARS);
        assert!(rendered.contains("Plan · 0/1"));
        assert!(rendered.contains("cargo test --workspace"));
        assert!(!rendered.contains('🤖'));
    }

    #[test]
    fn question_components_fit_discord_limits() {
        let q = PendingQuestion {
            id: "11111111-2222-3333-4444-555555555555".to_string(),
            session_id: "dc-1".to_string(),
            context: Some("Contexto técnico".to_string()),
            questions: vec![kaede_core::protocol::QuestionSpec {
                question: "¿Continuar?".to_string(),
                options: vec!["Sí".to_string(), "No".to_string()],
                is_multi_select: false,
            }],
            created_at: "0".to_string(),
        };
        let ui = QuestionUi {
            question: q,
            selections: vec![Vec::new()],
        };
        let (md, comps) = render_discord_question(&ui);
        assert!(md.contains("Contexto técnico"));
        let rows = comps.unwrap();
        let arr = rows.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        let btns = arr[0]["components"].as_array().unwrap();
        assert_eq!(btns.len(), 2);
        assert!(btns[0]["custom_id"].as_str().unwrap().len() <= 100);
    }
}
