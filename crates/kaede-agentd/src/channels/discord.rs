use crate::channels::{
    MAX_ATTACHMENT_BYTES, THINKING_VERBS, auto_read_text, clip_inline_preview, ext_from_mime,
    extract_tool_command_preview, format_channel_label, format_elapsed, format_steps_badge,
    instant_from_rfc3339, is_textual_mime, load_persisted_cooldowns, parse_control_command,
    parse_question_reply, persist_cooldown, resolve_bound_peers, resolve_session_target_arg,
    route_includes, sanitize_file_name, short_tool_name, split_markdown_strict,
    steps_progress_summary, tool_action_verb,
};
use crate::daemon::{DaemonApp, SubmitOutcome};
use futures::{SinkExt, StreamExt};
use kaede_core::config::DiscordConfig;
use kaede_core::protocol::{
    ActiveRunInfo, ActiveRunSnapshot, ChannelKind, ControlCommand, ImageAttachment, MediaDelivery,
    PendingQuestion, RouteTarget, ServerEvent, StepItem, SubagentStatus,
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
    title: String,
    channel_id: String,
    message_id: Option<String>,
    last_pushed_text: String,
    background: bool,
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
    status_title: Option<String>,
    retry_note: Option<String>,
    live_note: Option<String>,
    tick: usize,
    dirty: bool,
}

impl ActiveDraft {
    fn step_badge(&self) -> Option<String> {
        format_steps_badge(&self.steps)
    }
}

struct DraftPushTarget {
    run_id: String,
    channel_id: String,
    message_id: Option<String>,
    preview: String,
    components: Option<Value>,
}

#[derive(Clone)]
struct QuestionUi {
    question: PendingQuestion,
    selections: Vec<Vec<usize>>,
}

type DcDraftMap = Arc<Mutex<HashMap<(String, String), ActiveDraft>>>;
type DcChannelSessions = Arc<Mutex<HashMap<String, String>>>;
type DcQuestionMsgs = Arc<Mutex<HashMap<String, Vec<(String, String)>>>>;

enum DiscordWork {
    SendText {
        channel_id: String,
        text: String,
    },
    SendComponents {
        channel_id: String,
        text: String,
        components: Option<Value>,
    },
    SendTyping {
        channel_id: String,
    },
    SendQuestion {
        channel_id: String,
        question: PendingQuestion,
    },
    ResolveQuestionUi {
        messages: Vec<(String, String)>,
        answer_summary: String,
    },
    FlushDraft {
        run_id: String,
        channel_id: Option<String>,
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
        .user_agent(concat!("kaede-agent/", env!("CARGO_PKG_VERSION")))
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

    let drafts: DcDraftMap = Arc::new(Mutex::new(HashMap::new()));
    let channel_sessions: DcChannelSessions = Arc::new(Mutex::new(HashMap::new()));
    let question_uis: Arc<Mutex<HashMap<String, QuestionUi>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let question_messages: DcQuestionMsgs = Arc::new(Mutex::new(HashMap::new()));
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
                let to_flush: Vec<(String, String, bool)> = {
                    let mut guard = tick_drafts.lock().await;
                    let mut list = Vec::new();
                    for ((rid, cid), draft) in guard.iter_mut() {
                        let gap = if draft.background {
                            Duration::from_secs(6)
                        } else {
                            Duration::from_secs(5)
                        };
                        if (draft.buf.is_empty() || draft.background) && draft.last_edit.elapsed() >= gap {
                            draft.tick = draft.tick.wrapping_add(1);
                            draft.dirty = true;
                            list.push((rid.clone(), cid.clone(), draft.background));
                        }
                    }
                    list
                };
                for (run_id, channel_id, background) in to_flush {
                    let _ = tick_tx.send(DiscordWork::FlushDraft {
                        run_id,
                        channel_id: Some(channel_id.clone()),
                    });
                    if !background {
                        let _ = tick_tx.send(DiscordWork::SendTyping { channel_id });
                    }
                }
            }
        });
    }

    // Fast non-blocking event collector subscribing to DaemonApp broadcasts.
    {
        let ev_app = Arc::clone(&app);
        let ev_drafts = Arc::clone(&drafts);
        let ev_channels = Arc::clone(&channel_sessions);
        let ev_questions = Arc::clone(&question_uis);
        let ev_qmsgs = Arc::clone(&question_messages);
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
                        let channels = resolve_bound_dc_channels(&ev_app, &session_id);
                        if channels.is_empty() {
                            continue;
                        }
                        let active_map = ev_channels.lock().await.clone();
                        for channel_id in channels {
                            if active_map
                                .get(&channel_id)
                                .is_some_and(|bound| bound != &session_id)
                            {
                                continue;
                            }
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
                                (run_id.clone(), channel_id.clone()),
                                ActiveDraft {
                                    session_id: session_id.clone(),
                                    title: sess.title.clone(),
                                    channel_id: channel_id.clone(),
                                    message_id: persisted_mid,
                                    last_pushed_text: String::new(),
                                    background: false,
                                    buf: String::new(),
                                    last_edit: Instant::now() - edit_interval,
                                    started: Instant::now(),
                                    activity: Activity::Thinking,
                                    last_tool_name: None,
                                    last_tool_command: None,
                                    last_tool_running: false,
                                    steps: sess.steps.clone(),
                                    recent_actions: Vec::new(),
                                    tool_count: 0,
                                    status_title: None,
                                    retry_note: None,
                                    live_note: None,
                                    tick: 0,
                                    dirty: true,
                                },
                            );
                            let _ = tx.send(DiscordWork::FlushDraft {
                                run_id: run_id.clone(),
                                channel_id: Some(channel_id),
                            });
                        }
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
                        if channel != ChannelKind::Discord {
                            let preview = clip_inline_preview(&user_text, 240);
                            for channel_id in resolve_bound_dc_channels(&ev_app, &session_id) {
                                let _ = tx.send(DiscordWork::SendText {
                                    channel_id,
                                    text: format!(
                                        "**[{}]** *{}*",
                                        format_channel_label(channel),
                                        preview
                                    ),
                                });
                            }
                        }
                        let mut kick_targets = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for ((rid, cid), draft) in guard.iter_mut() {
                                if rid == &run_id {
                                    draft.buf.clear();
                                    draft.activity = Activity::Thinking;
                                    draft.last_tool_running = false;
                                    draft.status_title = Some("Redirigiendo".to_string());
                                    draft.retry_note = Some(clip_inline_preview(&user_text, 100));
                                    draft.live_note = None;
                                    draft.dirty = true;
                                    kick_targets.push((rid.clone(), cid.clone()));
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(DiscordWork::FlushDraft {
                                run_id: rid,
                                channel_id: Some(cid),
                            });
                        }
                    }
                    ServerEvent::StepsUpdated { session_id, steps } => {
                        let mut kick_targets = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for ((rid, cid), draft) in guard.iter_mut() {
                                if draft.session_id == session_id {
                                    draft.steps = steps.clone();
                                    draft.dirty = true;
                                    kick_targets.push((rid.clone(), cid.clone()));
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(DiscordWork::FlushDraft {
                                run_id: rid,
                                channel_id: Some(cid),
                            });
                        }
                    }
                    ServerEvent::TextDelta { run_id, delta, .. } => {
                        let mut kick_targets = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for ((rid, cid), draft) in guard.iter_mut() {
                                if rid == &run_id {
                                    draft.buf.push_str(&delta);
                                    draft.activity = Activity::Writing;
                                    draft.status_title = None;
                                    draft.retry_note = None;
                                    draft.dirty = true;
                                    if !draft.background
                                        && draft.buf.len() >= 24
                                        && draft.last_edit.elapsed() >= edit_interval
                                    {
                                        kick_targets.push((rid.clone(), cid.clone()));
                                    }
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(DiscordWork::FlushDraft {
                                run_id: rid,
                                channel_id: Some(cid),
                            });
                        }
                    }
                    ServerEvent::StepMessage {
                        session_id,
                        run_id,
                        source_channel,
                        route,
                        text,
                        interim,
                    } => {
                        if interim {
                            let clipped = clip_inline_preview(text.trim(), 220);
                            let mut kick_targets = Vec::new();
                            {
                                let mut guard = ev_drafts.lock().await;
                                for ((rid, cid), draft) in guard.iter_mut() {
                                    if rid == &run_id {
                                        draft.buf.clear();
                                        draft.last_pushed_text.clear();
                                        draft.activity = Activity::Thinking;
                                        if !clipped.is_empty() {
                                            draft.live_note = Some(clipped.clone());
                                        }
                                        draft.dirty = true;
                                        if !draft.background
                                            && draft.last_edit.elapsed() >= Duration::from_millis(900)
                                        {
                                            kick_targets.push((rid.clone(), cid.clone()));
                                        }
                                    }
                                }
                            }
                            for (rid, cid) in kick_targets {
                                let _ = tx.send(DiscordWork::FlushDraft {
                                    run_id: rid,
                                    channel_id: Some(cid),
                                });
                            }
                        } else {
                            {
                                let mut guard = ev_drafts.lock().await;
                                for ((rid, _), draft) in guard.iter_mut() {
                                    if rid == &run_id {
                                        draft.buf.clear();
                                        draft.last_pushed_text.clear();
                                        draft.live_note = None;
                                        draft.activity = Activity::Thinking;
                                        draft.dirty = true;
                                    }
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
                    }
                    ServerEvent::ToolStart {
                        run_id,
                        name,
                        preview,
                        ..
                    } => {
                        let cmd = extract_tool_command_preview(&name, &preview);
                        let mut kick_targets = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for ((rid, cid), draft) in guard.iter_mut() {
                                if rid == &run_id {
                                    draft.buf.clear();
                                    draft.last_tool_name = Some(name.clone());
                                    draft.last_tool_command = (!cmd.is_empty()).then_some(cmd.clone());
                                    draft.last_tool_running = true;
                                    draft.activity = Activity::Tool {
                                        name: name.clone(),
                                        started: Instant::now(),
                                    };
                                    draft.status_title = None;
                                    draft.retry_note = None;
                                    draft.dirty = true;
                                    let min_gap = if draft.background {
                                        Duration::from_millis(2500)
                                    } else {
                                        Duration::from_millis(900)
                                    };
                                    if draft.last_edit.elapsed() >= min_gap {
                                        kick_targets.push((rid.clone(), cid.clone()));
                                    }
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(DiscordWork::FlushDraft {
                                run_id: rid,
                                channel_id: Some(cid),
                            });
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
                            let mut kick_targets = Vec::new();
                            {
                                let mut guard = ev_drafts.lock().await;
                                for ((rid, cid), draft) in guard.iter_mut() {
                                    if draft.session_id == session_id {
                                        draft.status_title = Some(title.to_string());
                                        draft.retry_note = Some(message.clone());
                                        draft.dirty = true;
                                        kick_targets.push((rid.clone(), cid.clone()));
                                    }
                                }
                            }
                            for (rid, cid) in kick_targets {
                                let _ = tx.send(DiscordWork::FlushDraft {
                                    run_id: rid,
                                    channel_id: Some(cid),
                                });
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
                        for ((rid, _), draft) in guard.iter_mut() {
                            if rid == &run_id {
                                draft.tool_count += 1;
                                if let Some((_, c)) =
                                    draft.recent_actions.iter_mut().find(|(k, _)| k == &label)
                                {
                                    *c += 1;
                                } else {
                                    draft.recent_actions.push((label.clone(), 1));
                                }
                                draft.activity = Activity::Thinking;
                                draft.last_tool_running = false;
                                draft.dirty = true;
                            }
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
                        let fg_channels = resolve_bound_dc_channels(&ev_app, &session_id);
                        for channel_id in &fg_channels {
                            let _ = tx.send(DiscordWork::SendQuestion {
                                channel_id: channel_id.clone(),
                                question: question.clone(),
                            });
                        }
                        let bg_channels: Vec<String> = {
                            let guard = ev_drafts.lock().await;
                            let mut seen = HashSet::new();
                            guard
                                .values()
                                .filter(|d| {
                                    d.session_id == session_id
                                        && d.background
                                        && !fg_channels.contains(&d.channel_id)
                                        && seen.insert(d.channel_id.clone())
                                })
                                .map(|d| d.channel_id.clone())
                                .collect()
                        };
                        for channel_id in bg_channels {
                            let _ = tx.send(DiscordWork::SendComponents {
                                channel_id,
                                text: format!(
                                    "**Pregunta pendiente en segundo plano**\nLa sesión `{session_id}` espera tu respuesta."
                                ),
                                components: Some(dc_resume_button_row(&session_id, "Ir a responder")),
                            });
                        }
                    }
                    ServerEvent::QuestionResolved {
                        question_id,
                        answer_summary,
                        ..
                    } => {
                        ev_questions.lock().await.remove(&question_id);
                        if let Some(messages) = ev_qmsgs.lock().await.remove(&question_id)
                            && !messages.is_empty()
                        {
                            let _ = tx.send(DiscordWork::ResolveQuestionUi {
                                messages,
                                answer_summary,
                            });
                        }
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
        let out_qmsgs = Arc::clone(&question_messages);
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
                        DiscordWork::FlushDraft { run_id, channel_id } => {
                            let key = (run_id.clone(), channel_id.clone());
                            if seen_flush.insert(key) {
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
                        DiscordWork::SendComponents {
                            channel_id,
                            text,
                            components,
                        } => {
                            if dc_cooldown_remaining(&channel_id).is_some() {
                                continue;
                            }
                            let _ = dc_send_message(
                                &out_http,
                                &out_token,
                                &out_app,
                                &channel_id,
                                &text,
                                components,
                            )
                            .await;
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
                            match send_question_prompt(
                                &out_http,
                                &out_token,
                                &out_app,
                                &channel_id,
                                &question,
                                &out_questions,
                            )
                            .await
                            {
                                Ok(mid_opt) => {
                                    out_app.mark_question_delivered(&question.id).await;
                                    if let Some(mid) = mid_opt {
                                        out_qmsgs
                                            .lock()
                                            .await
                                            .entry(question.id.clone())
                                            .or_default()
                                            .push((channel_id, mid));
                                    }
                                }
                                Err(err) => {
                                    out_questions.lock().await.remove(&question.id);
                                    out_app
                                        .report_question_delivery_failure(
                                            &question.session_id,
                                            &question.id,
                                            ChannelKind::Discord,
                                            &err,
                                        )
                                        .await;
                                }
                            }
                        }
                        DiscordWork::ResolveQuestionUi {
                            messages,
                            answer_summary,
                        } => {
                            let content = format!(
                                "**Respondido:** {}",
                                clip_inline_preview(&answer_summary, 320)
                            );
                            for (cid, mid) in messages {
                                let _ = dc_edit_message(
                                    &out_http,
                                    &out_token,
                                    &out_app,
                                    &cid,
                                    &mid,
                                    &content,
                                    Some(json!([])),
                                )
                                .await;
                            }
                        }
                        DiscordWork::FlushDraft { run_id, channel_id } => {
                            let targets: Vec<DraftPushTarget> = {
                                let mut guard = out_drafts.lock().await;
                                let mut list = Vec::new();
                                for ((rid, cid), draft) in guard.iter_mut() {
                                    if rid != &run_id
                                        || channel_id
                                            .as_ref()
                                            .is_some_and(|want| want != cid)
                                        || !draft.dirty
                                    {
                                        continue;
                                    }
                                    let rendered = render_discord_preview(draft);
                                    if rendered == draft.last_pushed_text {
                                        draft.dirty = false;
                                        continue;
                                    }
                                    draft.dirty = false;
                                    draft.last_edit = Instant::now();
                                    let components = draft
                                        .background
                                        .then(|| dc_resume_button_row(&draft.session_id, "Volver"));
                                    list.push(DraftPushTarget {
                                        run_id: rid.clone(),
                                        channel_id: draft.channel_id.clone(),
                                        message_id: draft.message_id.clone(),
                                        preview: rendered,
                                        components,
                                    });
                                }
                                list
                            };
                            for target in targets {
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
                            let fg_targets: Vec<(String, Option<String>)> = {
                                let mut guard = out_drafts.lock().await;
                                let mut list = Vec::new();
                                for ((rid, _), d) in guard.iter_mut() {
                                    if rid != &run_id || d.background {
                                        continue;
                                    }
                                    if dc_cooldown_remaining(&d.channel_id).is_some() {
                                        continue;
                                    }
                                    list.push((d.channel_id.clone(), d.message_id.take()));
                                }
                                list
                            };
                            let targets = if !fg_targets.is_empty() {
                                fg_targets
                            } else {
                                resolve_bound_dc_channels(&out_app, &session_id)
                                    .into_iter()
                                    .map(|cid| (cid, None))
                                    .collect()
                            };
                            for (channel_id, fallback_mid) in targets {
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
                                        .get_mut(&(run_id.clone(), channel_id.clone()))
                                        .filter(|d| !d.background && d.buf.trim().is_empty())
                                        .map(|d| {
                                            d.tick = d.tick.wrapping_add(1);
                                            d.dirty = false;
                                            d.last_edit = Instant::now();
                                            DraftPushTarget {
                                                run_id: run_id.clone(),
                                                channel_id: d.channel_id.clone(),
                                                message_id: d.message_id.clone(),
                                                preview: render_discord_preview(d),
                                                components: None,
                                            }
                                        })
                                };
                                if let Some(target) = next_target {
                                    push_draft_preview(&out_http, &out_token, &out_app, &out_drafts, target)
                                        .await;
                                }
                            }
                        }
                        DiscordWork::FailSession { session_id, error } => {
                            let removed = {
                                let mut guard = out_drafts.lock().await;
                                let keys: Vec<(String, String)> = guard
                                    .iter()
                                    .filter(|(_, d)| d.session_id == session_id)
                                    .map(|(k, _)| k.clone())
                                    .collect();
                                keys.into_iter()
                                    .filter_map(|k| guard.remove(&k))
                                    .collect::<Vec<_>>()
                            };
                            let mut seen = HashSet::new();
                            for d in &removed {
                                seen.insert(d.channel_id.clone());
                                let _ = out_app
                                    .store
                                    .delete_kv(&dc_progress_key(&session_id, &d.channel_id));
                                if d.background {
                                    let err_preview = clip_inline_preview(&error, 400);
                                    let card = format!(
                                        "**Error en segundo plano**\n**{}** (`{}`)\n```\n{err_preview}\n```",
                                        clip_inline_preview(&d.title, 48),
                                        d.session_id
                                    );
                                    let comps = Some(dc_resume_button_row(&d.session_id, "Revisar"));
                                    if let Some(ref mid) = d.message_id
                                        && dc_edit_message(
                                            &out_http,
                                            &out_token,
                                            &out_app,
                                            &d.channel_id,
                                            mid,
                                            &card,
                                            comps.clone(),
                                        )
                                        .await
                                        .is_ok()
                                    {
                                        continue;
                                    }
                                    let _ = dc_send_message(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &d.channel_id,
                                        &card,
                                        comps,
                                    )
                                    .await;
                                } else {
                                    let card = format_error_card_md(Some(d), &error);
                                    if let Some(ref mid) = d.message_id
                                        && dc_edit_message(
                                            &out_http,
                                            &out_token,
                                            &out_app,
                                            &d.channel_id,
                                            mid,
                                            &card,
                                            Some(json!([])),
                                        )
                                        .await
                                        .is_ok()
                                    {
                                        continue;
                                    }
                                    let _ = dc_send_message(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &d.channel_id,
                                        &card,
                                        None,
                                    )
                                    .await;
                                }
                            }
                            if removed.is_empty() {
                                for channel_id in resolve_bound_dc_channels(&out_app, &session_id) {
                                    if !seen.insert(channel_id.clone()) {
                                        continue;
                                    }
                                    let _ = out_app
                                        .store
                                        .delete_kv(&dc_progress_key(&session_id, &channel_id));
                                    let card = format_error_card_md(None, &error);
                                    let _ = dc_send_message(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &channel_id,
                                        &card,
                                        None,
                                    )
                                    .await;
                                }
                            }
                        }
                        DiscordWork::FinishTurn {
                            run_id,
                            session_id,
                            source_channel,
                            route,
                            final_text,
                            media,
                        } => {
                            let removed = {
                                let mut guard = out_drafts.lock().await;
                                let keys: Vec<(String, String)> = guard
                                    .keys()
                                    .filter(|(rid, _)| rid == &run_id)
                                    .cloned()
                                    .collect();
                                keys.into_iter()
                                    .filter_map(|k| guard.remove(&k))
                                    .collect::<Vec<_>>()
                            };
                            if !route_includes(&route, ChannelKind::Discord, source_channel) {
                                continue;
                            }
                            let text = if final_text.trim().is_empty() {
                                "El procesamiento terminó, pero no se generó ninguna respuesta."
                                    .to_string()
                            } else {
                                final_text
                            };
                            let mut delivered = false;
                            for d in removed {
                                delivered = true;
                                let _ = out_app
                                    .store
                                    .delete_kv(&dc_progress_key(&session_id, &d.channel_id));
                                if d.background {
                                    let snippet = clip_inline_preview(&text, 300);
                                    let card = format!(
                                        "**Tarea completada en segundo plano**\n**{}** (`{}`)\n> {snippet}",
                                        clip_inline_preview(&d.title, 48),
                                        session_id
                                    );
                                    let comps = Some(dc_resume_button_row(&session_id, "Ver resultado"));
                                    if let Some(ref mid) = d.message_id
                                        && dc_edit_message(
                                            &out_http,
                                            &out_token,
                                            &out_app,
                                            &d.channel_id,
                                            mid,
                                            &card,
                                            comps.clone(),
                                        )
                                        .await
                                        .is_ok()
                                    {
                                        continue;
                                    }
                                    let _ = dc_send_message(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &d.channel_id,
                                        &card,
                                        comps,
                                    )
                                    .await;
                                } else {
                                    deliver_final_text(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &d.channel_id,
                                        d.message_id,
                                        &text,
                                    )
                                    .await;
                                    for item in &media {
                                        let _ = dc_send_media_file(
                                            &out_http,
                                            &out_token,
                                            &out_app,
                                            &d.channel_id,
                                            item,
                                        )
                                        .await;
                                    }
                                }
                            }
                            if !delivered {
                                for channel_id in resolve_bound_dc_channels(&out_app, &session_id) {
                                    let _ = out_app
                                        .store
                                        .delete_kv(&dc_progress_key(&session_id, &channel_id));
                                    deliver_final_text(
                                        &out_http,
                                        &out_token,
                                        &out_app,
                                        &channel_id,
                                        None,
                                        &text,
                                    )
                                    .await;
                                    for item in &media {
                                        let _ = dc_send_media_file(
                                            &out_http,
                                            &out_token,
                                            &out_app,
                                            &channel_id,
                                            item,
                                        )
                                        .await;
                                    }
                                }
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
            &drafts,
            &channel_sessions,
            &thread_parents,
            &question_uis,
            &work_tx,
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
#[allow(clippy::too_many_arguments)]
async fn run_gateway_connection(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    ws_url: &str,
    resume: &mut GatewayResumeState,
    app_id_slot: &Arc<Mutex<Option<String>>>,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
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
                                    drafts,
                                    channel_sessions,
                                    thread_parents,
                                    question_uis,
                                    work_tx,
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
#[allow(clippy::too_many_arguments)]
async fn handle_dispatch_event(
    ev_type: &str,
    d: &Value,
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    resume: &mut GatewayResumeState,
    app_id_slot: &Arc<Mutex<Option<String>>>,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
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
            let drafts_c = Arc::clone(drafts);
            let channels_c = Arc::clone(channel_sessions);
            let parents_c = Arc::clone(thread_parents);
            let qu_c = Arc::clone(question_uis);
            let tx_c = work_tx.clone();
            let dedup_c = Arc::clone(dedup);
            tokio::spawn(async move {
                handle_message_create(
                    &app_c,
                    &http_c,
                    &token_c,
                    bot_id.as_deref(),
                    &drafts_c,
                    &channels_c,
                    &parents_c,
                    &qu_c,
                    &tx_c,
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
            let drafts_c = Arc::clone(drafts);
            let channels_c = Arc::clone(channel_sessions);
            let parents_c = Arc::clone(thread_parents);
            let qu_c = Arc::clone(question_uis);
            let tx_c = work_tx.clone();
            tokio::spawn(async move {
                handle_interaction_create(
                    &app_c,
                    &http_c,
                    &token_c,
                    aid_c.as_deref(),
                    &drafts_c,
                    &channels_c,
                    &parents_c,
                    &qu_c,
                    &tx_c,
                    &inter,
                )
                .await;
            });
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
async fn handle_message_create(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    bot_user_id: Option<&str>,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    _question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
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

    let bound_session = app
        .store
        .get_channel_binding(ChannelKind::Discord, channel_id)
        .ok()
        .flatten();
    if let Some(ref s) = bound_session {
        channel_sessions
            .lock()
            .await
            .insert(channel_id.to_string(), s.clone());
    }

    if clean_text.starts_with('/') {
        if let Some((reply_md, components)) = handle_discord_slash_command(
            app,
            http,
            token,
            drafts,
            channel_sessions,
            work_tx,
            channel_id,
            bound_session.as_deref(),
            &clean_text,
        )
        .await
        {
            let chunks = split_discord_chunks(&reply_md);
            let last_idx = chunks.len().saturating_sub(1);
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let comps = (idx == last_idx).then(|| components.clone()).flatten();
                let _ = dc_send_message(http, token, app, channel_id, &chunk, comps).await;
            }
        }
        return;
    }

    let active_session = match bound_session {
        Some(s) => s,
        None => match app.resolve_peer_session(
            ChannelKind::Discord,
            channel_id,
            &app.cfg.channels.discord.default_session,
        ) {
            Ok(s) => {
                channel_sessions
                    .lock()
                    .await
                    .insert(channel_id.to_string(), s.clone());
                s
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to resolve Discord session");
                return;
            }
        },
    };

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
    // Forwarded message snapshots.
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

#[allow(clippy::too_many_arguments)]
async fn handle_interaction_create(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    app_id: Option<&str>,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    thread_parents: &Arc<Mutex<HashMap<String, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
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

            let bound_session = app
                .store
                .get_channel_binding(ChannelKind::Discord, cid)
                .ok()
                .flatten();
            if let Some(ref s) = bound_session {
                channel_sessions
                    .lock()
                    .await
                    .insert(cid.to_string(), s.clone());
            }

            let reply = handle_discord_slash_command(
                app,
                http,
                token,
                drafts,
                channel_sessions,
                work_tx,
                cid,
                bound_session.as_deref(),
                &full_text,
            )
            .await;
            let (text, components) = reply.unwrap_or_else(|| ("Comando procesado.".to_string(), None));
            let chunks = split_discord_chunks(&text);
            let mut chunk_iter = chunks.into_iter();
            let first = chunk_iter
                .next()
                .unwrap_or_else(|| "Listo.".to_string());
            let rest: Vec<String> = chunk_iter.collect();
            let first_comps = if rest.is_empty() { components.clone() } else { None };
            edit_interaction_followup_with_components(http, app_id, inter_token, &first, first_comps)
                .await;
            let rest_last = rest.len().saturating_sub(1);
            for (idx, chunk) in rest.into_iter().enumerate() {
                let comps = (idx == rest_last).then(|| components.clone()).flatten();
                let _ = dc_send_message(http, token, app, cid, &chunk, comps).await;
            }
        }
        // Message Component (Buttons for ask_question / resume / pagination)
        3 => {
            let custom_id = inter
                .pointer("/data/custom_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let orig_text = inter
                .pointer("/message/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            handle_component_click(
                app,
                http,
                inter_id,
                inter_token,
                drafts,
                channel_sessions,
                question_uis,
                work_tx,
                channel_id.unwrap_or(""),
                orig_text,
                custom_id,
            )
            .await;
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

async fn edit_interaction_followup_with_components(
    http: &Client,
    app_id: Option<&str>,
    inter_token: &str,
    content: &str,
    components: Option<Value>,
) {
    let Some(aid) = app_id else { return };
    let url = format!("{DC_API_BASE}/webhooks/{aid}/{inter_token}/messages/@original");
    let clipped: String = content.chars().take(DISCORD_PREVIEW_MAX_CHARS).collect();
    let mut payload = json!({ "content": clipped });
    if let Some(comps) = components {
        payload["components"] = comps;
    }
    let _ = http.patch(&url).json(&payload).send().await;
}

#[allow(clippy::too_many_arguments)]
async fn handle_component_click(
    app: &Arc<DaemonApp>,
    http: &Client,
    inter_id: &str,
    inter_token: &str,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
    channel_id: &str,
    orig_text: &str,
    custom_id: &str,
) {
    if let Some(raw_page) = custom_id.strip_prefix("resume_page:")
        && !channel_id.is_empty()
    {
        let page = raw_page.trim().parse::<usize>().unwrap_or(0);
        let active = app
            .store
            .get_channel_binding(ChannelKind::Discord, channel_id)
            .ok()
            .flatten()
            .unwrap_or_default();
        if let Some((text, comps)) = build_discord_sessions_picker(app, &active, false, page).await
        {
            let clipped: String = text.chars().take(DISCORD_PREVIEW_MAX_CHARS).collect();
            let mut data = json!({ "content": clipped });
            if let Some(c) = comps {
                data["components"] = c;
            } else {
                data["components"] = json!([]);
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

    if let Some(target_sid) = custom_id.strip_prefix("resume:")
        && !channel_id.is_empty()
    {
        match attach_discord_session(
            app,
            drafts,
            channel_sessions,
            work_tx,
            channel_id,
            target_sid,
        )
        .await
        {
            Ok(summary) => {
                let clipped: String = summary.chars().take(DISCORD_PREVIEW_MAX_CHARS).collect();
                let resp_type = if orig_text.contains("Sesiones disponibles") {
                    7
                } else {
                    4
                };
                let data = if resp_type == 7 {
                    json!({ "content": clipped, "components": [] })
                } else {
                    json!({ "content": clipped })
                };
                let _ = dc_interaction_callback(
                    http,
                    inter_id,
                    inter_token,
                    json!({ "type": resp_type, "data": data }),
                )
                .await;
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
            }
        }
        return;
    }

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

fn resolve_bound_dc_channels(app: &DaemonApp, session_id: &str) -> Vec<String> {
    resolve_bound_peers(app, ChannelKind::Discord, session_id)
}

fn dc_resume_button_row(session_id: &str, label: &str) -> Value {
    json!([{
        "type": 1,
        "components": [{
            "type": 2,
            "style": 1,
            "label": clip_inline_preview(label, 72),
            "custom_id": format!("resume:{session_id}")
        }]
    }])
}

fn draft_from_active_run(
    session_id: &str,
    title: &str,
    steps: Vec<StepItem>,
    channel_id: &str,
    snap: ActiveRunSnapshot,
) -> ActiveDraft {
    let started = instant_from_rfc3339(&snap.started_at);
    let activity = if let Some(ref tool_name) = snap.active_tool_name {
        let tool_started = snap
            .active_tool_started_at
            .as_deref()
            .map(instant_from_rfc3339)
            .unwrap_or(started);
        Activity::Tool {
            name: tool_name.clone(),
            started: tool_started,
        }
    } else if !snap.live_text.is_empty() {
        Activity::Writing
    } else {
        Activity::Thinking
    };
    let last_tool_running = snap.active_tool_name.is_some();
    ActiveDraft {
        session_id: session_id.to_string(),
        title: title.to_string(),
        channel_id: channel_id.to_string(),
        message_id: None,
        last_pushed_text: String::new(),
        background: false,
        buf: snap.live_text,
        last_edit: Instant::now() - Duration::from_secs(2),
        started,
        activity,
        last_tool_name: snap.active_tool_name,
        last_tool_command: snap.active_tool_command,
        last_tool_running,
        steps,
        recent_actions: snap.recent_actions,
        tool_count: snap.tool_count,
        status_title: snap.status_title,
        retry_note: snap.retry_note,
        live_note: None,
        tick: 0,
        dirty: true,
    }
}

async fn park_discord_channel_drafts(
    drafts: &DcDraftMap,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
    channel_id: &str,
    keep_session: Option<&str>,
) -> usize {
    let mut to_flush = Vec::new();
    {
        let mut guard = drafts.lock().await;
        for ((rid, cid), d) in guard.iter_mut() {
            if cid != channel_id {
                continue;
            }
            if keep_session.is_some_and(|keep| keep == d.session_id) {
                continue;
            }
            if !d.background {
                d.background = true;
                d.dirty = true;
                to_flush.push(rid.clone());
            }
        }
    }
    let count = to_flush.len();
    for run_id in to_flush {
        let _ = work_tx.send(DiscordWork::FlushDraft {
            run_id,
            channel_id: Some(channel_id.to_string()),
        });
    }
    count
}

async fn attach_discord_session(
    app: &Arc<DaemonApp>,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
    channel_id: &str,
    target_sid: &str,
) -> anyhow::Result<String> {
    let current_sid = app
        .store
        .get_channel_binding(ChannelKind::Discord, channel_id)
        .ok()
        .flatten()
        .unwrap_or_else(|| target_sid.to_string());

    let _ = app
        .handle_command(
            &current_sid,
            ControlCommand::SwitchSession {
                session_id: target_sid.to_string(),
            },
            ChannelKind::Discord,
        )
        .await?;

    let _ = park_discord_channel_drafts(drafts, work_tx, channel_id, Some(target_sid)).await;
    let _ = app
        .store
        .set_channel_binding(ChannelKind::Discord, channel_id, target_sid, true);
    channel_sessions
        .lock()
        .await
        .insert(channel_id.to_string(), target_sid.to_string());
    let _ = app.store.delete_kv(&dc_progress_key(target_sid, channel_id));

    let mut flush_run_id: Option<String> = None;
    {
        let mut guard = drafts.lock().await;
        for ((rid, cid), d) in guard.iter_mut() {
            if cid == channel_id && d.session_id == target_sid {
                d.background = false;
                d.message_id = None;
                d.last_pushed_text.clear();
                d.dirty = true;
                flush_run_id = Some(rid.clone());
            }
        }
    }
    if flush_run_id.is_none()
        && let Some(snap) = app.active_run_snapshot(target_sid)
        && let Ok(Some(sess)) = app.store.get_session(target_sid)
    {
        let rid = snap.run_id.clone();
        let hydrated = draft_from_active_run(target_sid, &sess.title, sess.steps, channel_id, snap);
        drafts
            .lock()
            .await
            .insert((rid.clone(), channel_id.to_string()), hydrated);
        if app.is_run_active(target_sid, &rid) {
            flush_run_id = Some(rid);
        } else {
            drafts
                .lock()
                .await
                .remove(&(rid, channel_id.to_string()));
        }
    }
    if let Some(run_id) = flush_run_id {
        let _ = work_tx.send(DiscordWork::FlushDraft {
            run_id,
            channel_id: Some(channel_id.to_string()),
        });
    }
    if let Some(pq) = app.get_pending_question(target_sid).await {
        let _ = work_tx.send(DiscordWork::SendQuestion {
            channel_id: channel_id.to_string(),
            question: pq,
        });
    }

    Ok(build_resume_summary_md(app, target_sid, true).await)
}

async fn build_discord_sessions_picker(
    app: &DaemonApp,
    active_session: &str,
    show_current_context: bool,
    page: usize,
) -> Option<(String, Option<Value>)> {
    const PER_PAGE: usize = 4;
    let list = app.store.list_sessions().ok()?;
    let active_runs = app.list_active_runs();
    let running_map: HashMap<&str, &ActiveRunInfo> = active_runs
        .iter()
        .map(|r| (r.session_id.as_str(), r))
        .collect();

    let total = list.len();
    let total_pages = total.div_ceil(PER_PAGE).max(1);
    let page = page.min(total_pages - 1);
    let start = page * PER_PAGE;
    let end = (start + PER_PAGE).min(total);

    let mut md = String::new();
    if show_current_context && !active_session.is_empty() {
        let current = build_resume_summary_md(app, active_session, false).await;
        if !current.is_empty() {
            md.push_str(&current);
            md.push_str("\n\n---\n");
        }
    }
    if total_pages > 1 {
        let _ = writeln!(
            md,
            "**Sesiones disponibles** · página {}/{} de {total}",
            page + 1,
            total_pages
        );
    } else {
        md.push_str("**Sesiones disponibles**\n");
    }

    let mut rows: Vec<Value> = Vec::new();
    for (offset, s) in list[start..end].iter().enumerate() {
        let idx = start + offset;
        let run_info = running_map.get(s.id.as_str()).copied();
        let mark = match (s.id == active_session, run_info) {
            (true, Some(_)) => "[actual · activa] ",
            (true, None) => "[actual] ",
            (false, Some(_)) => "[en curso] ",
            (false, None) => "",
        };
        let label = if s.title.trim().is_empty() {
            &s.id
        } else {
            &s.title
        };
        let tasks = if s.steps.is_empty() {
            String::new()
        } else {
            let (done, total_st, _) = steps_progress_summary(&s.steps);
            let pct = (done * 100) / total_st.max(1);
            format!(" · plan {done}/{total_st} ({pct}%)")
        };
        let run_tag = run_info
            .map(|r| format!(" · {}", format_channel_label(r.origin_channel)))
            .unwrap_or_default();
        let _ = write!(
            md,
            "\n`{}.` {mark}**{}** (`{}` · {} msgs{tasks}{run_tag})",
            idx + 1,
            label,
            s.id,
            s.message_count
        );
        let btn_prefix = if run_info.is_some() { "[Activa] " } else { "" };
        rows.push(json!({
            "type": 1,
            "components": [{
                "type": 2,
                "style": if s.id == active_session { 3 } else { 2 },
                "label": clip_inline_preview(&format!("{}. {btn_prefix}{label}", idx + 1), 64),
                "custom_id": format!("resume:{}", s.id)
            }]
        }));
    }

    if total_pages > 1 {
        let mut nav = Vec::new();
        if page > 0 {
            nav.push(json!({
                "type": 2,
                "style": 2,
                "label": "Anteriores",
                "custom_id": format!("resume_page:{}", page - 1)
            }));
        }
        if page + 1 < total_pages {
            nav.push(json!({
                "type": 2,
                "style": 2,
                "label": "Siguientes",
                "custom_id": format!("resume_page:{}", page + 1)
            }));
        }
        if !nav.is_empty() {
            rows.push(json!({ "type": 1, "components": nav }));
        }
    }

    md.push_str("\n\nUsa un botón o `/resume <id|número>`.");
    let comps = (!rows.is_empty()).then(|| json!(rows));
    Some((md, comps))
}

fn resolve_or_init_dc_session(
    app: &DaemonApp,
    channel_id: &str,
    bound_session: Option<&str>,
) -> anyhow::Result<String> {
    if let Some(sid) = bound_session {
        return Ok(sid.to_string());
    }
    app.resolve_peer_session(
        ChannelKind::Discord,
        channel_id,
        &app.cfg.channels.discord.default_session,
    )
}

/// Handle slash/text commands on Discord. Returns optional immediate markdown reply and buttons.
#[allow(clippy::too_many_arguments)]
async fn handle_discord_slash_command(
    app: &Arc<DaemonApp>,
    http: &Client,
    token: &str,
    drafts: &DcDraftMap,
    channel_sessions: &DcChannelSessions,
    work_tx: &mpsc::UnboundedSender<DiscordWork>,
    channel_id: &str,
    bound_session: Option<&str>,
    text: &str,
) -> Option<(String, Option<Value>)> {
    let trimmed = text.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd.as_str() {
        "/start" | "/help" => Some((format_help_md(), None)),
        "/sethome" => {
            let _ = app.store.set_kv(HOME_CHANNEL_KV_KEY, channel_id);
            Some((
                format!(
                    "**Canal principal fijado:** `{channel_id}`\nSolo los avisos explícitos dirigidos a este canal se enviarán aquí."
                ),
                None,
            ))
        }
        "/unbind" => {
            drafts.lock().await.retain(|(_, cid), _| cid != channel_id);
            channel_sessions.lock().await.remove(channel_id);
            let _ = app
                .store
                .remove_channel_binding(ChannelKind::Discord, channel_id);
            Some((
                "**Sesión desvinculada.**\nNo recibirás mensajes de ninguna sesión hasta escribir un mensaje o usar `/resume`."
                    .to_string(),
                None,
            ))
        }
        "/sessions" => build_discord_sessions_picker(app, bound_session.unwrap_or(""), false, 0)
            .await
            .or_else(|| Some(("No hay sesiones guardadas.".to_string(), None))),
        "/resume" | "/session" | "/attach" | "/switch" | "/bind" if arg.is_empty() => {
            build_discord_sessions_picker(app, bound_session.unwrap_or(""), true, 0)
                .await
                .or_else(|| Some(("No hay sesiones guardadas.".to_string(), None)))
        }
        "/resume" | "/session" | "/attach" | "/switch" | "/bind" => {
            match resolve_session_target_arg(app, arg) {
                Ok(target_id) => match attach_discord_session(
                    app,
                    drafts,
                    channel_sessions,
                    work_tx,
                    channel_id,
                    &target_id,
                )
                .await
                {
                    Ok(summary) => Some((summary, None)),
                    Err(err) => Some((format!("**Error:** {err:#}"), None)),
                },
                Err(err) => Some((format!("**Error:** {err:#}"), None)),
            }
        }
        "/new" => {
            let parked = park_discord_channel_drafts(drafts, work_tx, channel_id, None).await;
            let prev_sid = bound_session.unwrap_or("main");
            let session_id = (!arg.is_empty()).then(|| arg.to_string());
            match app
                .handle_command(
                    prev_sid,
                    ControlCommand::NewSession {
                        session_id,
                        cwd: None,
                    },
                    ChannelKind::Discord,
                )
                .await
            {
                Ok(reply) => {
                    let mut out = format!("**Nueva sesión iniciada**\n`{reply}`");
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
                        channel_sessions
                            .lock()
                            .await
                            .insert(channel_id.to_string(), new_id.to_string());
                    }
                    if parked > 0 {
                        let _ = write!(
                            out,
                            "\n\n*{parked} tarea(s) anterior(es) continúan en segundo plano sin cancelarse. Usa `/tasks` o los botones para volver.*"
                        );
                    }
                    Some((out, None))
                }
                Err(err) => Some((format!("**Error:** {err:#}"), None)),
            }
        }
        "/tasks" => {
            let active_runs = app.list_active_runs();
            let mut md = String::from("**Tareas y ejecuciones activas**");
            let mut rows: Vec<Value> = Vec::new();

            if let Some(active_sid) = bound_session
                && let Ok(Some(s)) = app.store.get_session(active_sid)
            {
                let subs = app.list_subagents_for_session(active_sid).await;
                let jobs = app.list_background_tasks_for_session(active_sid).await;
                let _ = write!(md, "\n**Sesión actual:** **{}** (`{}`)", s.title, s.id);
                if !s.steps.is_empty() {
                    let stats = kaede_core::steps::tree_stats(&s.steps);
                    let pct = (stats.done * 100) / stats.total.max(1);
                    let filled = (stats.done * 10) / stats.total.max(1);
                    let bar = format!("{}{}", "█".repeat(filled), "░".repeat(10 - filled));
                    let sub_info = if stats.subtask_total > 0 {
                        format!(
                            " · {}/{} principales · {}/{} subtareas",
                            stats.root_done, stats.root_total, stats.subtask_done, stats.subtask_total
                        )
                    } else {
                        String::new()
                    };
                    let _ = write!(
                        md,
                        "\n**Progreso:** `[{bar}]` {}/{} ({pct}%){sub_info}",
                        stats.done, stats.total
                    );
                    let tree = kaede_core::steps::render_tree_lines(
                        &s.steps,
                        &kaede_core::steps::TreeRenderOpts {
                            pending_only: false,
                            show_ids: true,
                            show_branch_counts: true,
                            max_title_chars: 72,
                            max_lines: None,
                            max_chars: None,
                        },
                    );
                    for line in tree.lines {
                        let _ = write!(md, "\n{line}");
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
                        let wt = if sub.workspace == "worktree" {
                            " [wt]"
                        } else {
                            ""
                        };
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
                    md.push_str("\nSin checklist ni subprocesos en la sesión actual.");
                }
            } else {
                md.push_str("\n*Canal sin sesión vinculada actualmente.*");
            }

            if !active_runs.is_empty() {
                let _ = write!(
                    md,
                    "\n\n**Ejecuciones vivas en el daemon ({}):**",
                    active_runs.len()
                );
                for run in &active_runs {
                    let is_current = bound_session == Some(run.session_id.as_str());
                    let tag = if is_current { " [actual]" } else { "" };
                    let elapsed = format_elapsed(instant_from_rfc3339(&run.started_at).elapsed());
                    let step_info = if run.total_steps > 0 {
                        let pct = (run.done_steps * 100) / run.total_steps.max(1);
                        format!(" · plan {}/{} ({pct}%)", run.done_steps, run.total_steps)
                    } else if let Some(tool) = run.active_tool.as_deref() {
                        format!(" · {}", short_tool_name(tool))
                    } else {
                        String::new()
                    };
                    let _ = write!(
                        md,
                        "\n• **{}**{tag} (`{}`) · {} · {}{}",
                        clip_inline_preview(&run.title, 44),
                        run.session_id,
                        format_channel_label(run.origin_channel),
                        elapsed,
                        step_info
                    );
                    if !is_current && rows.len() < 5 {
                        rows.push(json!({
                            "type": 1,
                            "components": [{
                                "type": 2,
                                "style": 1,
                                "label": clip_inline_preview(&format!("Seguir: {}", run.title), 60),
                                "custom_id": format!("resume:{}", run.session_id)
                            }]
                        }));
                    }
                }
            }

            let comps = (!rows.is_empty()).then(|| json!(rows));
            Some((md, comps))
        }
        "/schedule" | "/schedules" | "/cron" => {
            let sub = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            match sub.as_str() {
                "cancel" | "rm" | "del" => {
                    let id = arg.split_whitespace().nth(1).unwrap_or("");
                    if id.is_empty() {
                        Some(("Uso: `/schedule cancel <id>`".to_string(), None))
                    } else {
                        let msg = match app.store.cancel_schedule(id) {
                            Ok(true) => {
                                app.emit_schedules_updated();
                                format!("Tarea programada `{id}` cancelada.")
                            }
                            Ok(false) => {
                                format!("No hay ninguna tarea activa con id `{id}`.")
                            }
                            Err(err) => format!("Error al cancelar: {err:#}"),
                        };
                        Some((msg, None))
                    }
                }
                _ => {
                    let all = sub == "all";
                    let jobs = if all {
                        app.store.list_schedules()
                    } else {
                        app.store.list_active_schedules()
                    };
                    let body = match jobs {
                        Ok(jobs) => crate::channels::format_schedules_text(&jobs, true),
                        Err(err) => format!("Error al listar tareas: {err:#}"),
                    };
                    Some((body, None))
                }
            }
        }
        "/status" => {
            let Ok(active_session) = resolve_or_init_dc_session(app, channel_id, bound_session)
            else {
                return Some(("No se pudo resolver la sesión activa.".to_string(), None));
            };
            channel_sessions
                .lock()
                .await
                .insert(channel_id.to_string(), active_session.clone());
            if let Ok(Some(s)) = app.store.get_session(&active_session) {
                let running = app.is_session_running(&active_session).await;
                let subs = app.list_subagents_for_session(&active_session).await;
                let jobs = app.list_background_tasks_for_session(&active_session).await;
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
                let title = if s.title.trim().is_empty() {
                    &s.id
                } else {
                    &s.title
                };
                Some((
                    format!(
                        "**Estado actual**\n\
                         • **Estado:** {state}\n\
                         • **Sesión:** `{title}` (`{}`)\n\
                         • **Modelo:** `{}`\n\
                         • **Reasoning:** `{}` (efectivo: `{}`)\n\
                         • **Modo:** `{}` · **Ruta:** `{:?}`\n\
                         • **Contexto:** `{active_ctx} / {ctx_win} tokens` (`{pct:.1}%` · caché `{cache_rate}`)\n\
                         • **Subagentes / procesos:** `{}` subagentes · `{}` procesos\n\
                         • **Directorio:** `{}`",
                        s.id,
                        s.model,
                        app.active_reasoning_setting(),
                        app.current_effective_reasoning_sync(&s.model)
                            .unwrap_or_else(|| "ninguno".to_string()),
                        s.mode.as_str(),
                        s.route,
                        subs.len(),
                        jobs.len(),
                        s.cwd
                    ),
                    None,
                ))
            } else {
                Some(("No se encontró la sesión activa.".to_string(), None))
            }
        }
        "/btw" => {
            if arg.is_empty() {
                return Some((
                    "Uso: `/btw <pregunta>`\nResponde aparte usando el contexto actual sin alterar el historial."
                        .to_string(),
                    None,
                ));
            }
            let Ok(active_session) = resolve_or_init_dc_session(app, channel_id, bound_session)
            else {
                return Some(("No se pudo resolver la sesión.".to_string(), None));
            };
            channel_sessions
                .lock()
                .await
                .insert(channel_id.to_string(), active_session.clone());
            let btw_app = Arc::clone(app);
            let btw_http = http.clone();
            let btw_token = token.to_string();
            let btw_cid = channel_id.to_string();
            let btw_q = arg.to_string();
            tokio::spawn(async move {
                match btw_app.run_btw(&active_session, &btw_q).await {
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
                let Ok(active_session) = resolve_or_init_dc_session(app, channel_id, bound_session)
                else {
                    return Some(("No se pudo resolver la sesión activa.".to_string(), None));
                };
                channel_sessions
                    .lock()
                    .await
                    .insert(channel_id.to_string(), active_session.clone());
                match app
                    .handle_command(&active_session, parsed.clone(), ChannelKind::Discord)
                    .await
                {
                    Ok(reply) => {
                        if let ControlCommand::SwitchSession { ref session_id } = parsed {
                            return match attach_discord_session(
                                app,
                                drafts,
                                channel_sessions,
                                work_tx,
                                channel_id,
                                session_id,
                            )
                            .await
                            {
                                Ok(summary) => Some((summary, None)),
                                Err(err) => Some((format!("**Error:** {err:#}"), None)),
                            };
                        }
                        Some((format_command_reply_md(&parsed, &reply), None))
                    }
                    Err(err) => Some((format!("**Error:** {err:#}"), None)),
                }
            } else {
                Some((
                    format!(
                        "Comando desconocido: `{cmd}`\nUsa `/help` para ver los comandos disponibles."
                    ),
                    None,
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
    let active_snap = app.active_run_snapshot(sid);
    let msgs = app.store.get_messages(sid, Some(16)).unwrap_or_default();
    let heading = if switched {
        if active_snap.is_some() {
            "**Sesión reanudada · En ejecución**"
        } else {
            "**Sesión reanudada**"
        }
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
    if let Some(ref snap) = active_snap {
        let elapsed = format_elapsed(instant_from_rfc3339(&snap.started_at).elapsed());
        let origin = snap
            .origin_channel
            .map(format_channel_label)
            .unwrap_or("Sesión");
        let tool_tag = snap
            .active_tool_name
            .as_deref()
            .map(|t| format!(" · herramienta `{}`", short_tool_name(t)))
            .unwrap_or_default();
        let _ = write!(
            md,
            "\n*Estado en vivo: activa desde {origin} · {elapsed}{tool_tag}*"
        );
    }
    if !s.steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(&s.steps);
        let pct = (stats.done * 100) / stats.total.max(1);
        let _ = write!(md, "\n\n**Tareas ({}/{} · {pct}%):**", stats.done, stats.total);
        let tree = kaede_core::steps::render_tree_lines(
            &s.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: true,
                show_ids: false,
                show_branch_counts: true,
                max_title_chars: 52,
                max_lines: Some(20),
                max_chars: Some(1100),
            },
        );
        if tree.collapsed_done_roots > 0 {
            let _ = write!(
                md,
                "\n*✓ {} tarea(s) principal(es) completada(s)*",
                tree.collapsed_done_roots
            );
        }
        if tree.lines.is_empty() {
            md.push_str("\n*Todas las tareas completadas.*");
        } else {
            for line in tree.lines {
                let _ = write!(md, "\n{line}");
            }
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
     • `/reasoning [auto|max|xhigh|high|medium|low|minimal|none|detect]` — Reasoning global en caliente\n\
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
        ControlCommand::SetReasoning { .. } => format!("**Reasoning global**\n```\n{raw_reply}\n```"),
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

// Strict session isolation: never fall back to home_channel_id or HOME_CHANNEL_KV_KEY.

/// Render live progress draft in clean Discord Markdown without emojis.
fn render_discord_background_preview(draft: &ActiveDraft) -> String {
    let elapsed = format_elapsed(draft.started.elapsed());
    let (done, total, active_step) = steps_progress_summary(&draft.steps);
    let progress = if total > 0 {
        let pct = (done * 100) / total;
        if let Some(step) = active_step {
            format!("Plan {done}/{total} ({pct}%) · {}", clip_inline_preview(step, 56))
        } else {
            format!("Plan {done}/{total} ({pct}%)")
        }
    } else if let Some(ref tool) = draft.last_tool_name {
        if draft.last_tool_running {
            format!("Ejecutando {}", short_tool_name(tool))
        } else {
            format!("Activo · {}", short_tool_name(tool))
        }
    } else if !draft.buf.trim().is_empty() {
        "Escribiendo respuesta en segundo plano".to_string()
    } else {
        "Trabajando en segundo plano".to_string()
    };
    format!(
        "**En segundo plano · {}**\n`{}` · *{elapsed}*\n> {progress}",
        clip_inline_preview(&draft.title, 48),
        draft.session_id
    )
}

fn render_discord_preview(draft: &ActiveDraft) -> String {
    if draft.background {
        return render_discord_background_preview(draft);
    }
    let badge = draft
        .step_badge()
        .map(|b| format!(" · {b}"))
        .unwrap_or_default();
    let elapsed = format_elapsed(draft.started.elapsed());

    let mut action_line = if let Some(ref title) = draft.status_title {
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

    if let Some(ref live_note) = draft.live_note
        && !live_note.trim().is_empty()
    {
        sections.push(format!(
            "> **En curso:** *{}*",
            clip_inline_preview(live_note, 220)
        ));
    }

    if !draft.steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(&draft.steps);
        let done = stats.done;
        let total = stats.total;
        let pct = (done * 100) / total.max(1);
        let tree = kaede_core::steps::render_tree_lines(
            &draft.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: true,
                show_ids: false,
                show_branch_counts: true,
                max_title_chars: 50,
                max_lines: Some(16),
                max_chars: Some(880),
            },
        );

        let mut plan_block = format!("> **Plan · {done}/{total} ({pct}%)**");
        if tree.collapsed_done_roots > 0 && stats.done < stats.total {
            let _ = write!(
                plan_block,
                "\n> *✓ {} tarea(s) principal(es) completada(s)*",
                tree.collapsed_done_roots
            );
        }
        if tree.lines.is_empty() {
            if let Some(last) = draft.steps.last() {
                let _ = write!(
                    plan_block,
                    "\n> **{}**",
                    clip_inline_preview(&last.title, 72)
                );
            }
        } else {
            for line in &tree.lines {
                if line.contains(" ◐ ") {
                    let _ = write!(plan_block, "\n> **{line}**");
                } else {
                    let _ = write!(plan_block, "\n> {line}");
                }
            }
        }
        let remaining = total.saturating_sub(done);
        let breakdown = if stats.subtask_total > 0 {
            format!(
                " ({}/{} princ. · {}/{} sub.)",
                stats.root_done, stats.root_total, stats.subtask_done, stats.subtask_total
            )
        } else {
            String::new()
        };
        if remaining == 0 {
            let _ = write!(plan_block, "\n> *Etapas completadas{breakdown}*");
        } else {
            let _ = write!(plan_block, "\n> *{done} completadas · {remaining} pendientes{breakdown}*");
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
    drafts: &DcDraftMap,
    target: DraftPushTarget,
) {
    if dc_cooldown_remaining(&target.channel_id).is_some() {
        return;
    }
    let key = (target.run_id.clone(), target.channel_id.clone());
    if let Some(mid) = target.message_id {
        match dc_edit_message(
            http,
            token,
            app,
            &target.channel_id,
            &mid,
            &target.preview,
            target.components.clone(),
        )
        .await
        {
            Ok(()) => {
                if let Some(d) = drafts.lock().await.get_mut(&key) {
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
    match dc_send_message(
        http,
        token,
        app,
        &target.channel_id,
        &target.preview,
        target.components,
    )
    .await
    {
        Ok(Some(new_id)) => {
            if let Some(d) = drafts.lock().await.get_mut(&key) {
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

fn render_discord_question_chunks(ui: &QuestionUi) -> (Vec<String>, Option<Value>) {
    let (md, components) = render_discord_question(ui);
    let chunks = split_discord_chunks(&md);
    if chunks.is_empty() {
        return (vec![md], components);
    }
    (chunks, components)
}

async fn send_question_prompt(
    http: &Client,
    token: &str,
    app: &DaemonApp,
    channel_id: &str,
    q: &PendingQuestion,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
) -> Result<Option<String>, String> {
    let ui = QuestionUi {
        question: q.clone(),
        selections: vec![Vec::new(); q.questions.len()],
    };
    let (chunks, components) = render_discord_question_chunks(&ui);
    let Some((last, lead)) = chunks.split_last() else {
        return Err("rendered discord question was empty".to_string());
    };
    question_uis.lock().await.insert(q.id.clone(), ui);

    for (idx, chunk) in lead.iter().enumerate() {
        if let Err(err) = dc_send_message(http, token, app, channel_id, chunk, None).await {
            tracing::warn!(
                channel = %channel_id,
                question_id = %q.id,
                chunk = idx + 1,
                total = chunks.len(),
                error = %err,
                "Discord question context chunk failed"
            );
        }
    }

    match dc_send_message(http, token, app, channel_id, last, components.clone()).await {
        Ok(mid) => Ok(mid),
        Err(err) => {
            if components.is_some() {
                tracing::warn!(
                    channel = %channel_id,
                    question_id = %q.id,
                    error = %err,
                    "Discord rejected question components; retrying without components"
                );
                if let Ok(mid) = dc_send_message(http, token, app, channel_id, last, None).await {
                    return Ok(mid);
                }
            }
            tracing::error!(
                channel = %channel_id,
                question_id = %q.id,
                error = %err,
                "Discord ask_question delivery failed"
            );
            Err(err.to_string())
        }
    }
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
        { "name": "sessions", "description": "Listar sesiones y ejecuciones activas" },
        { "name": "unbind", "description": "Desvincular este canal de la sesión actual" },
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
    use kaede_core::protocol::StepStatus;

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
            title: "Discord task".to_string(),
            channel_id: "99".to_string(),
            message_id: None,
            last_pushed_text: String::new(),
            background: false,
            buf: "a".repeat(3000),
            last_edit: Instant::now(),
            started: Instant::now(),
            activity: Activity::Writing,
            last_tool_name: Some("bash".to_string()),
            last_tool_command: Some("cargo test --workspace".to_string()),
            last_tool_running: false,
            steps: vec![StepItem::new("Implementar Discord", StepStatus::InProgress)],
            recent_actions: vec![("✓ bash".to_string(), 2)],
            tool_count: 2,
            status_title: None,
            retry_note: None,
            live_note: None,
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
    fn hydrated_discord_draft_and_background_preview() {
        let snap = ActiveRunSnapshot {
            run_id: "run-dc-1".into(),
            started_at: chrono::Utc::now().to_rfc3339(),
            origin_channel: Some(ChannelKind::Tui),
            active_tool_name: Some("bash".into()),
            active_tool_command: Some("cargo build".into()),
            active_tool_started_at: Some(chrono::Utc::now().to_rfc3339()),
            live_text: String::new(),
            live_reasoning: String::new(),
            recent_actions: vec![("✓ read".into(), 1)],
            tool_count: 1,
            status_title: None,
            retry_note: None,
        };
        let steps = vec![
            StepItem::new("Paso 1", StepStatus::Done),
            StepItem::new("Paso 2", StepStatus::InProgress),
        ];
        let mut d = draft_from_active_run("cli-dc", "Sync task", steps, "888", snap);
        let fg = render_discord_preview(&d);
        assert!(fg.contains("Plan · 1/2 (50%)"));
        assert!(fg.contains("cargo build"));

        d.background = true;
        let bg = render_discord_preview(&d);
        assert!(bg.contains("En segundo plano"));
        assert!(bg.contains("Plan 1/2 (50%)"));
        assert!(bg.contains("cli-dc"));
    }

    #[test]
    fn discord_preview_renders_hierarchical_pending_subtasks() {
        let d = ActiveDraft {
            session_id: "dc-tree".to_string(),
            title: "App task".to_string(),
            channel_id: "99".to_string(),
            message_id: None,
            last_pushed_text: String::new(),
            background: false,
            buf: String::new(),
            last_edit: Instant::now(),
            started: Instant::now(),
            activity: Activity::Thinking,
            last_tool_name: None,
            last_tool_command: None,
            last_tool_running: false,
            steps: vec![
                StepItem::new("Preparar repo", StepStatus::Done),
                StepItem::with_subtasks(
                    "Desarrollar app",
                    StepStatus::InProgress,
                    vec![
                        StepItem::new("Crear login", StepStatus::Done),
                        StepItem::new("Revisar web ajena", StepStatus::InProgress),
                    ],
                ),
                StepItem::new("Publicar release", StepStatus::Pending),
            ],
            recent_actions: Vec::new(),
            tool_count: 1,
            status_title: None,
            retry_note: None,
            live_note: None,
            tick: 0,
            dirty: true,
        };
        let rendered = render_discord_preview(&d);
        assert!(rendered.contains("Plan · 2/5 (40%)"), "got: {rendered}");
        assert!(rendered.contains("Desarrollar app"), "got: {rendered}");
        assert!(rendered.contains("Revisar web ajena"), "got: {rendered}");
        assert!(rendered.contains("Publicar release"), "got: {rendered}");
        assert!(!rendered.contains("Preparar repo"), "done root collapsed: {rendered}");
        assert!(rendered.chars().count() <= DISCORD_PREVIEW_MAX_CHARS);
        let _ = d.step_badge();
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

    #[test]
    fn oversized_discord_question_splits_within_2000_char_cap() {
        let q = PendingQuestion {
            id: "dc-big-1".to_string(),
            session_id: "dc-1".to_string(),
            context: Some("hallazgo verificado con evidencia extensa\n".repeat(80)),
            questions: vec![kaede_core::protocol::QuestionSpec {
                question: "¿Qué opción?".to_string(),
                options: vec!["Uno".to_string(), "Dos".to_string()],
                is_multi_select: false,
            }],
            created_at: "0".to_string(),
        };
        let ui = QuestionUi {
            question: q,
            selections: vec![Vec::new()],
        };
        let (chunks, comps) = render_discord_question_chunks(&ui);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(c.chars().count() <= DISCORD_CHUNK_CHARS);
        }
        assert!(comps.is_some());
    }
}
