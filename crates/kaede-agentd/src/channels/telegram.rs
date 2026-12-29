use crate::channels::telegram_markdown::{
    CHUNK_CHARS, ensure_closed_code_fences, split_markdown_chunks, to_telegram_html,
};
use crate::channels::{
    MAX_ATTACHMENT_BYTES, THINKING_VERBS, auto_read_text, clip_inline_preview, ext_from_mime,
    extract_tool_command_preview, format_channel_label, format_elapsed, is_textual_mime,
    load_persisted_cooldowns, parse_control_command, parse_question_reply, persist_cooldown,
    route_includes, sanitize_file_name, short_tool_name, tool_action_verb,
};
use crate::daemon::DaemonApp;
use kaede_core::protocol::{
    ChannelKind, ControlCommand, ImageAttachment, MediaDelivery, PendingQuestion, RouteTarget,
    ServerEvent, StepItem, SubagentStatus,
};
use reqwest::{Client, multipart};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, broadcast::error::RecvError, mpsc};
use uuid::Uuid;

/// Per-chat Telegram Bot API rate-limit cooldown timestamps (`retry_after`) to avoid 429 blackouts.
static TG_CHAT_COOLDOWN: LazyLock<std::sync::Mutex<HashMap<i64, Instant>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Last `(html, markup_json)` successfully rendered to each chat's panel message so
/// unchanged ticks never burn Bot API edit quota.
static TG_PANEL_LAST_PAYLOAD: LazyLock<std::sync::Mutex<HashMap<i64, (i64, String, String)>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

fn tg_panel_payload_matches(chat_id: i64, message_id: i64, html: &str, markup_json: &str) -> bool {
    TG_PANEL_LAST_PAYLOAD
        .lock()
        .unwrap()
        .get(&chat_id)
        .is_some_and(|(mid, prev_html, prev_markup)| {
            *mid == message_id && prev_html == html && prev_markup == markup_json
        })
}

fn record_tg_panel_payload(chat_id: i64, message_id: i64, html: &str, markup_json: &str) {
    TG_PANEL_LAST_PAYLOAD.lock().unwrap().insert(
        chat_id,
        (message_id, html.to_string(), markup_json.to_string()),
    );
}

fn clear_tg_panel_payload(chat_id: i64) {
    TG_PANEL_LAST_PAYLOAD.lock().unwrap().remove(&chat_id);
}

fn tg_panel_cadence(
    edit_interval: Duration,
    dirty: bool,
    background: bool,
    pushed: bool,
    multi_drafts: bool,
) -> Duration {
    let base_cadence = if background {
        if dirty {
            Duration::from_millis(10_000)
        } else {
            Duration::from_millis(20_000)
        }
    } else if !dirty {
        if pushed {
            Duration::from_millis(15_000)
        } else {
            Duration::from_millis(1_500)
        }
    } else {
        edit_interval.max(Duration::from_millis(4_000))
    };
    if multi_drafts {
        base_cadence.max(Duration::from_millis(6_000))
    } else {
        base_cadence
    }
}

fn tg_flush_min_gap(edit_interval: Duration, background: bool, buf_empty: bool) -> Duration {
    if background {
        Duration::from_millis(8_000)
    } else if buf_empty {
        Duration::from_millis(4_500)
    } else {
        edit_interval.max(Duration::from_millis(4_000))
    }
}

/// Monotonic counter so same-millisecond outbox entries never overwrite each other.
static TG_OUTBOX_SEQ: AtomicU64 = AtomicU64::new(0);

fn tg_progress_key(session_id: &str, chat_id: i64) -> String {
    format!("tg_progress:{session_id}:{chat_id}")
}

/// Single unified progress/panel message per chat (progress + session buttons).
fn tg_panel_key(chat_id: i64) -> String {
    format!("tg_panel:{chat_id}")
}

/// Last Bot API message id observed in `chat_id` (any sender). The panel is
/// re-posted whenever it falls behind this id so the live card never stays
/// buried above newer messages.
fn tg_last_msg_key(chat_id: i64) -> String {
    format!("tg_last_msg:{chat_id}")
}

fn tg_last_msg_id(store: &kaede_core::store::StateStore, chat_id: i64) -> Option<i64> {
    store
        .get_kv(&tg_last_msg_key(chat_id))
        .ok()
        .flatten()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|&id| id > 0)
}

fn note_tg_last_msg(store: &kaede_core::store::StateStore, chat_id: i64, message_id: i64) {
    if message_id <= 0 {
        return;
    }
    let prev = tg_last_msg_id(store, chat_id).unwrap_or(0);
    if message_id > prev {
        let _ = store.set_kv(&tg_last_msg_key(chat_id), &message_id.to_string());
    }
}

/// True when the panel message `panel_mid` is no longer the newest message of
/// the chat, i.e. something was posted after it.
fn tg_panel_is_buried(
    store: &kaede_core::store::StateStore,
    chat_id: i64,
    panel_mid: i64,
) -> bool {
    tg_last_msg_id(store, chat_id).is_some_and(|last| last > panel_mid)
}

/// Pending background result awaiting the user's tap on «Ver resultado».
fn tg_result_key(chat_id: i64, session_id: &str) -> String {
    format!("tg_result:{chat_id}:{session_id}")
}

/// Persist a finished background result so its button survives panel re-renders
/// and daemon restarts until the user actually taps it.
fn store_pending_result(
    store: &kaede_core::store::StateStore,
    chat_id: i64,
    session_id: &str,
    title: &str,
    snippet: &str,
) {
    let payload = json!({
        "session_id": session_id,
        "title": title,
        "snippet": snippet,
        "created_at": chrono::Utc::now().to_rfc3339(),
    });
    let _ = store.set_kv(&tg_result_key(chat_id, session_id), &payload.to_string());
}

fn clear_pending_result(store: &kaede_core::store::StateStore, chat_id: i64, session_id: &str) {
    let _ = store.delete_kv(&tg_result_key(chat_id, session_id));
}

/// Marker so an already-delivered result is never re-sent on every switch back.
fn tg_result_seen_key(chat_id: i64, session_id: &str) -> String {
    format!("tg_result_seen:{chat_id}:{session_id}")
}

fn result_already_seen(
    store: &kaede_core::store::StateStore,
    chat_id: i64,
    session_id: &str,
    stamp: &str,
) -> bool {
    store
        .get_kv(&tg_result_seen_key(chat_id, session_id))
        .ok()
        .flatten()
        .is_some_and(|v| v == stamp)
}

fn mark_result_seen(
    store: &kaede_core::store::StateStore,
    chat_id: i64,
    session_id: &str,
    stamp: &str,
) {
    let _ = store.set_kv(&tg_result_seen_key(chat_id, session_id), stamp);
}

fn has_pending_result(store: &kaede_core::store::StateStore, chat_id: i64, session_id: &str) -> bool {
    store
        .get_kv(&tg_result_key(chat_id, session_id))
        .ok()
        .flatten()
        .is_some()
}

fn pending_results(store: &kaede_core::store::StateStore, chat_id: i64) -> Vec<Value> {
    let prefix = format!("tg_result:{chat_id}:");
    let mut out: Vec<Value> = store
        .list_kv_prefix(&prefix)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(_, v)| serde_json::from_str::<Value>(&v).ok())
        .collect();
    out.sort_by(|a, b| {
        let ka = a.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        let kb = b.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        ka.cmp(kb)
    });
    out
}

fn tg_cooldown_key(chat_id: i64) -> String {
    format!("tg_cooldown:{chat_id}")
}

/// Outbox key for a final or command message queued during cooldown.
/// Epoch + monotonic sequence guarantees insertion order and collision freedom.
fn tg_outbox_key(chat_id: i64, millis: u128, seq: u64) -> String {
    format!("tg_outbox:{chat_id}:{millis:020}_{seq:06}")
}

fn persist_tg_outbox(store: &kaede_core::store::StateStore, chat_id: i64, html: &str) {
    if html.trim().is_empty() {
        return;
    }
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = TG_OUTBOX_SEQ.fetch_add(1, Ordering::Relaxed);
    let _ = store.set_kv(&tg_outbox_key(chat_id, millis, seq), html);
}

/// Send up to a bounded batch of queued chunks for `chat_id` once its cooldown clears.
async fn drain_tg_outbox(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    chat_id: i64,
) -> usize {
    if tg_chat_cooldown_remaining(chat_id).is_some() {
        return 0;
    }
    let prefix = format!("tg_outbox:{chat_id}:");
    let Ok(entries) = app.store.list_kv_prefix(&prefix) else {
        return 0;
    };
    let mut sent = 0usize;
    const MAX_PER_TICK: usize = 4;
    for (key, html) in entries {
        if sent >= MAX_PER_TICK {
            break;
        }
        match send_html(http, base, chat_id, &html).await {
            Ok(mid) => {
                note_tg_last_msg(&app.store, chat_id, mid);
                let _ = app.store.delete_kv(&key);
                sent += 1;
                if sent < MAX_PER_TICK {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                }
            }
            Err(err) => {
                if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                    persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
                    tracing::warn!(chat_id, cooldown_secs = rem.as_secs(), "Telegram outbox paused on 429 cooldown");
                    break;
                }
                let msg = err.to_string();
                let permanent_client_error = (msg.contains("(400 Bad Request)")
                    && !is_entity_error(&err))
                    || msg.contains("(403 Forbidden)");
                if permanent_client_error {
                    let _ = app.store.delete_kv(&key);
                    tracing::warn!(chat_id, key = %key, error = %err, "Dropped unsendable Telegram outbox entry");
                    continue;
                }
                tracing::warn!(chat_id, error = %err, "Telegram outbox retry failed; preserved for next tick");
                break;
            }
        }
    }
    sent
}

/// Chat ids that still have queued chunks waiting in the outbox.
fn tg_outbox_chats(store: &kaede_core::store::StateStore) -> Vec<i64> {
    let Ok(entries) = store.list_kv_prefix("tg_outbox:") else {
        return Vec::new();
    };
    let mut chats: Vec<i64> = entries
        .iter()
        .filter_map(|(k, _)| {
            k.strip_prefix("tg_outbox:")
                .and_then(|rest| rest.split(':').next())
                .and_then(|cid| cid.parse::<i64>().ok())
        })
        .collect();
    chats.sort_unstable();
    chats.dedup();
    chats
}

fn load_persisted_tg_cooldowns(store: &kaede_core::store::StateStore) {
    let loaded = load_persisted_cooldowns(store, "tg_cooldown:", |cid| cid.parse::<i64>().ok());
    if !loaded.is_empty() {
        TG_CHAT_COOLDOWN.lock().unwrap().extend(loaded);
    }
}

fn tg_chat_cooldown_remaining(chat_id: i64) -> Option<Duration> {
    let mut map = TG_CHAT_COOLDOWN.lock().unwrap();
    let until = *map.get(&chat_id)?;
    let now = Instant::now();
    if until > now {
        Some(until - now)
    } else {
        map.remove(&chat_id);
        None
    }
}

/// Fail fast when the chat is inside an active 429 cooldown.
///
/// Every Bot API call path must go through this guard so a long `retry_after`
/// never turns into a stream of rejected requests (which extends the penalty).
fn tg_cooldown_guard(chat_id: i64) -> anyhow::Result<()> {
    match tg_chat_cooldown_remaining(chat_id) {
        Some(rem) => anyhow::bail!("Telegram 429 cooldown active ({}s remaining)", rem.as_secs()),
        None => Ok(()),
    }
}

fn record_tg_rate_limit(chat_id: i64, val: &Value) -> Option<u64> {
    let retry_secs = val
        .pointer("/parameters/retry_after")
        .and_then(|v| v.as_u64())
        .or_else(|| {
            let desc = val.get("description").and_then(|v| v.as_str()).unwrap_or("");
            desc.split_whitespace()
                .last()
                .and_then(|w| w.trim_end_matches(|c: char| !c.is_ascii_digit()).parse::<u64>().ok())
        })?;
    let wait_secs = retry_secs.clamp(2, 3600) + 1;
    tracing::warn!(
        chat_id,
        retry_after_secs = retry_secs,
        cooldown_secs = wait_secs,
        "Telegram API 429 rate-limit triggered; activating cooldown"
    );
    TG_CHAT_COOLDOWN
        .lock()
        .unwrap()
        .insert(chat_id, Instant::now() + Duration::from_secs(wait_secs));
    Some(wait_secs)
}

fn persist_tg_rate_limit(store: &kaede_core::store::StateStore, chat_id: i64, wait_secs: u64) {
    persist_cooldown(store, &tg_cooldown_key(chat_id), wait_secs);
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

fn next_seed_draft_id() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1);
    ((secs % 1_000_000_000) as i64).max(1)
}

fn allocate_draft_id(seq: &AtomicI64) -> i64 {
    let raw_id = seq.fetch_add(1, Ordering::Relaxed);
    ((raw_id.unsigned_abs() % (i32::MAX as u64 - 1)) as i64) + 1
}

use crate::channels::{
    format_steps_badge, instant_from_rfc3339, resolve_bound_peers, resolve_session_target_arg,
    steps_progress_summary,
};
use kaede_core::protocol::ActiveRunSnapshot;
use std::collections::HashSet;

struct ActiveDraft {
    session_id: String,
    title: String,
    chat_id: i64,
    draft_id: i64,
    message_id: Option<i64>,
    allow_native_draft: bool,
    has_pushed_once: bool,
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
    chat_id: i64,
    message_id: Option<i64>,
    draft_id: i64,
    allow_native: bool,
    preview: String,
    reply_markup: Option<Value>,
}

#[derive(Clone)]
struct QuestionUi {
    question: PendingQuestion,
    selections: Vec<Vec<usize>>,
}

enum TgWork {
    SendHtml {
        chat_id: i64,
        html: String,
    },
    SendHtmlMarkup {
        chat_id: i64,
        html: String,
        reply_markup: Option<Value>,
    },
    SendChatAction {
        chat_id: i64,
        action: &'static str,
    },
    SendQuestion {
        chat_ids: Vec<i64>,
        question: PendingQuestion,
    },
    ResolveQuestionUi {
        messages: Vec<(i64, i64)>,
        answer_summary: String,
    },
    FlushDraft {
        run_id: String,
        chat_id: Option<i64>,
    },
    /// Repaint the panel from stored state when no draft is live.
    PanelRefresh {
        chat_id: i64,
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

type TgDraftMap = Arc<Mutex<HashMap<(String, i64), ActiveDraft>>>;
type TgQuestionMsgs = Arc<Mutex<HashMap<String, Vec<(i64, i64)>>>>;

pub async fn run_telegram_adapter(app: Arc<DaemonApp>, token: String) {
    let http = Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .expect("reqwest telegram client");
    let base = format!("https://api.telegram.org/bot{token}");
    load_persisted_tg_cooldowns(&app.store);
    tracing::info!("Telegram Bot API adapter started (long polling)");

    register_bot_commands(&http, &base).await;

    let drafts: TgDraftMap = Arc::new(Mutex::new(HashMap::new()));
    let chat_sessions: Arc<Mutex<HashMap<i64, String>>> = Arc::new(Mutex::new(HashMap::new()));
    let question_uis: Arc<Mutex<HashMap<String, QuestionUi>>> = Arc::new(Mutex::new(HashMap::new()));
    let question_messages: TgQuestionMsgs = Arc::new(Mutex::new(HashMap::new()));
    let _use_native_draft = Arc::new(AtomicBool::new(app.cfg.channels.telegram.native_draft));
    let next_draft_id = Arc::new(AtomicI64::new(next_seed_draft_id()));
    let (work_tx, mut work_rx) = mpsc::unbounded_channel::<TgWork>();

    // Fast non-blocking event collector: NEVER awaits HTTP calls so broadcast never lags or drops.
    {
        let ev_app = Arc::clone(&app);
        let ev_drafts = Arc::clone(&drafts);
        let ev_chats = Arc::clone(&chat_sessions);
        let ev_questions = Arc::clone(&question_uis);
        let ev_qmsgs = Arc::clone(&question_messages);
        let ev_draft_seq = Arc::clone(&next_draft_id);
        let tx = work_tx.clone();
        let edit_interval =
            Duration::from_millis(app.cfg.channels.telegram.stream_edit_ms.max(400));
        let mut rx = app.events.subscribe();

        tokio::spawn(async move {
            loop {
                let ev = match rx.recv().await {
                    Ok(ev) => ev,
                    Err(RecvError::Lagged(skipped)) => {
                        tracing::warn!(skipped, "Telegram broadcast receiver lagged, continuing");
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
                        if !route_includes(&sess.route, ChannelKind::Telegram, channel) {
                            continue;
                        }
                        let chats = resolve_bound_tg_chats(&ev_app, &session_id);
                        if chats.is_empty() {
                            continue;
                        }
                        let active_map = ev_chats.lock().await.clone();
                        for chat_id in chats {
                            if active_map
                                .get(&chat_id)
                                .is_some_and(|bound| bound != &session_id)
                            {
                                continue;
                            }
                            if channel != ChannelKind::Telegram {
                                let preview = clip_inline_preview(&user_text, 240);
                                let _ = tx.send(TgWork::SendHtml {
                                    chat_id,
                                    html: format!(
                                        "<b>[{}]</b> <i>{}</i>",
                                        escape_html_text(format_channel_label(channel)),
                                        escape_html_text(&preview)
                                    ),
                                });
                            }
                            let _ = tx.send(TgWork::SendChatAction {
                                chat_id,
                                action: "typing",
                            });
                            let persisted_mid = ev_app
                                .store
                                .get_kv(&tg_progress_key(&session_id, chat_id))
                                .ok()
                                .flatten()
                                .and_then(|v| v.parse::<i64>().ok())
                                .filter(|&id| id > 0);
                            let draft_id = allocate_draft_id(&ev_draft_seq);
                            ev_drafts.lock().await.insert(
                                (run_id.clone(), chat_id),
                                ActiveDraft {
                                    session_id: session_id.clone(),
                                    title: sess.title.clone(),
                                    chat_id,
                                    draft_id,
                                    message_id: persisted_mid,
                                    allow_native_draft: ev_app.cfg.channels.telegram.native_draft
                                        && chat_id > 0,
                                    has_pushed_once: persisted_mid.is_some(),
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
                            let _ = tx.send(TgWork::FlushDraft {
                                run_id: run_id.clone(),
                                chat_id: Some(chat_id),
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
                        if !route_includes(&sess.route, ChannelKind::Telegram, channel) {
                            continue;
                        }
                        if channel != ChannelKind::Telegram {
                            let preview = clip_inline_preview(&user_text, 240);
                            for chat_id in resolve_bound_tg_chats(&ev_app, &session_id) {
                                let _ = tx.send(TgWork::SendHtml {
                                    chat_id,
                                    html: format!(
                                        "<b>[{}]</b> <i>{}</i>",
                                        escape_html_text(format_channel_label(channel)),
                                        escape_html_text(&preview)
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
                                    kick_targets.push((rid.clone(), *cid));
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(TgWork::FlushDraft {
                                run_id: rid,
                                chat_id: Some(cid),
                            });
                        }
                    }
                    ServerEvent::StepsUpdated { session_id, steps } => {
                        let mut kick_targets = Vec::new();
                        let mut touched_chats: Vec<i64> = Vec::new();
                        {
                            let mut guard = ev_drafts.lock().await;
                            for ((rid, cid), draft) in guard.iter_mut() {
                                if draft.session_id == session_id {
                                    draft.steps = steps.clone();
                                    draft.dirty = true;
                                    kick_targets.push((rid.clone(), *cid));
                                    touched_chats.push(*cid);
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(TgWork::FlushDraft {
                                run_id: rid,
                                chat_id: Some(cid),
                            });
                        }
                        // A plan change with no live draft (after a restart, or
                        // between turns) used to leave the panel showing the old
                        // checklist forever. The panel is the only place the plan
                        // is visible, so it has to be repainted from the event
                        // itself, not only from an active draft.
                        if touched_chats.is_empty() {
                            let chats: Vec<i64> = {
                                let guard = ev_chats.lock().await;
                                guard
                                    .iter()
                                    .filter(|(_, sid)| sid.as_str() == session_id)
                                    .map(|(cid, _)| *cid)
                                    .collect()
                            };
                            for chat_id in chats {
                                clear_tg_panel_payload(chat_id);
                                let _ = tx.send(TgWork::PanelRefresh { chat_id });
                            }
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
                                        kick_targets.push((rid.clone(), *cid));
                                    }
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(TgWork::FlushDraft {
                                run_id: rid,
                                chat_id: Some(cid),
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
                            let clipped = clip_inline_preview(text.trim(), 240);
                            let mut kick_targets = Vec::new();
                            {
                                let mut guard = ev_drafts.lock().await;
                                for ((rid, cid), draft) in guard.iter_mut() {
                                    if rid == &run_id {
                                        draft.buf.clear();
                                        draft.activity = Activity::Thinking;
                                        if !clipped.is_empty() {
                                            draft.live_note = Some(clipped.clone());
                                        }
                                        draft.dirty = true;
                                        if !draft.background
                                            && draft.last_edit.elapsed() >= Duration::from_millis(900)
                                        {
                                            kick_targets.push((rid.clone(), *cid));
                                        }
                                    }
                                }
                            }
                            for (rid, cid) in kick_targets {
                                let _ = tx.send(TgWork::FlushDraft {
                                    run_id: rid,
                                    chat_id: Some(cid),
                                });
                            }
                        } else {
                            {
                                let mut guard = ev_drafts.lock().await;
                                for ((rid, _), draft) in guard.iter_mut() {
                                    if rid == &run_id {
                                        draft.buf.clear();
                                        draft.live_note = None;
                                        draft.activity = Activity::Thinking;
                                        draft.dirty = true;
                                    }
                                }
                            }
                            let _ = tx.send(TgWork::DeliverStepMessage {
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
                                    // Tool execution always takes precedence so intermediate text never locks out progress cards.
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
                                        Duration::from_millis(2400)
                                    } else {
                                        Duration::from_millis(900)
                                    };
                                    if draft.last_edit.elapsed() >= min_gap {
                                        kick_targets.push((rid.clone(), *cid));
                                    }
                                }
                            }
                        }
                        for (rid, cid) in kick_targets {
                            let _ = tx.send(TgWork::FlushDraft {
                                run_id: rid,
                                chat_id: Some(cid),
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
                                        kick_targets.push((rid.clone(), *cid));
                                    }
                                }
                            }
                            for (rid, cid) in kick_targets {
                                let _ = tx.send(TgWork::FlushDraft {
                                    run_id: rid,
                                    chat_id: Some(cid),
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
                        let _ = tx.send(TgWork::FinishTurn {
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
                        let fg_chats = resolve_bound_tg_chats(&ev_app, &session_id);
                        if !fg_chats.is_empty() {
                            let _ = tx.send(TgWork::SendQuestion {
                                chat_ids: fg_chats.clone(),
                                question: question.clone(),
                            });
                        }
                        let bg_chats: Vec<i64> = {
                            let guard = ev_drafts.lock().await;
                            let mut seen = HashSet::new();
                            guard
                                .values()
                                .filter(|d| {
                                    d.session_id == session_id
                                        && d.background
                                        && !fg_chats.contains(&d.chat_id)
                                        && seen.insert(d.chat_id)
                                })
                                .map(|d| d.chat_id)
                                .collect()
                        };
                        for chat_id in bg_chats {
                            let html = format!(
                                "<b>Pregunta pendiente en segundo plano</b>\nLa sesión <code>{}</code> requiere tu respuesta.",
                                escape_html_text(&session_id)
                            );
                            let _ = tx.send(TgWork::SendHtmlMarkup {
                                chat_id,
                                html,
                                reply_markup: Some(json!({
                                    "inline_keyboard": [[{
                                        "text": "↻ Ir a responder",
                                        "callback_data": format!("resume:{session_id}")
                                    }]]
                                })),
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
                            let _ = tx.send(TgWork::ResolveQuestionUi {
                                messages,
                                answer_summary,
                            });
                        }
                    }
                    ServerEvent::Error {
                        session_id,
                        message,
                    } => {
                        let _ = tx.send(TgWork::FailSession {
                            session_id,
                            error: message,
                        });
                    }
                    _ => {}
                }
            }
        });
    }

    // Serialized Telegram outbound & live animation ticker task.
    {
        let out_app = Arc::clone(&app);
        let out_http = http.clone();
        let out_base = base.clone();
        let out_drafts = Arc::clone(&drafts);
        let out_questions = Arc::clone(&question_uis);
        let out_qmsgs = Arc::clone(&question_messages);
        let out_draft_seq = Arc::clone(&next_draft_id);
        let out_chats = Arc::clone(&chat_sessions);
        let edit_interval =
            Duration::from_millis(app.cfg.channels.telegram.stream_edit_ms.max(1500));
        let mut deferred_questions: Vec<(i64, PendingQuestion)> = Vec::new();

        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(900));
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        if !deferred_questions.is_empty() {
                            let mut still_waiting = Vec::new();
                            for (chat_id, q) in std::mem::take(&mut deferred_questions) {
                                if tg_chat_cooldown_remaining(chat_id).is_some() {
                                    still_waiting.push((chat_id, q));
                                    continue;
                                }
                                let active = out_app
                                    .get_pending_question(&q.session_id)
                                    .await
                                    .is_some_and(|pq| pq.id == q.id);
                                if !active {
                                    out_questions.lock().await.remove(&q.id);
                                    continue;
                                }
                                match send_question_prompt(
                                    &out_http,
                                    &out_base,
                                    &out_app,
                                    chat_id,
                                    &q,
                                    &out_questions,
                                )
                                .await
                                {
                                    QuestionSendOutcome::Delivered(msg_id) => {
                                        out_app.mark_question_delivered(&q.id).await;
                                        if msg_id > 0 {
                                            out_qmsgs
                                                .lock()
                                                .await
                                                .entry(q.id.clone())
                                                .or_default()
                                                .push((chat_id, msg_id));
                                        }
                                    }
                                    QuestionSendOutcome::DeferredCooldown(_) => {
                                        still_waiting.push((chat_id, q));
                                    }
                                    QuestionSendOutcome::Failed(err) => {
                                        out_questions.lock().await.remove(&q.id);
                                        out_app
                                            .report_question_delivery_failure(
                                                &q.session_id,
                                                &q.id,
                                                ChannelKind::Telegram,
                                                &err,
                                            )
                                            .await;
                                    }
                                }
                            }
                            deferred_questions = still_waiting;
                        }
                        // One unified panel message per chat: pick the chats whose focused
                        // draft is due, then refresh that single message.
                        let due_chats: Vec<i64> = {
                            let guard = out_drafts.lock().await;
                            let mut by_chat: HashMap<i64, Vec<(String, Instant, bool, bool, bool)>> =
                                HashMap::new();
                            for ((rid, _), d) in guard.iter() {
                                by_chat.entry(d.chat_id).or_default().push((
                                    rid.clone(),
                                    d.last_edit,
                                    d.dirty,
                                    d.background,
                                    d.has_pushed_once,
                                ));
                            }
                            let mut chats = Vec::new();
                            for (chat_id, entries) in by_chat {
                                if tg_chat_cooldown_remaining(chat_id).is_some() {
                                    continue;
                                }
                                // Focused draft: foreground first, else the most recently edited.
                                let focused = entries
                                    .iter()
                                    .filter(|e| !e.3)
                                    .max_by_key(|e| e.1)
                                    .or_else(|| entries.iter().max_by_key(|e| e.1));
                                let Some(f) = focused else { continue };
                                let (_, last_edit, dirty, background, pushed) = *f;
                                let cadence = tg_panel_cadence(
                                    edit_interval,
                                    dirty,
                                    background,
                                    pushed,
                                    entries.len() > 1,
                                );
                                if last_edit.elapsed() >= cadence {
                                    chats.push(chat_id);
                                }
                            }
                            chats
                        };
                        for chat_id in due_chats {
                            push_chat_panel(
                                &out_http,
                                &out_base,
                                &out_app,
                                &out_drafts,
                                &out_chats,
                                chat_id,
                            )
                            .await;
                        }
                        // Reenvio de mensajes finales que quedaron encolados
                        // por un cooldown 429 largo. Solo toca chats cuyo
                        // cooldown ya expiro, asi que no genera trafico extra.
                        for chat_id in tg_outbox_chats(&out_app.store) {
                            let sent = drain_tg_outbox(
                                &out_http,
                                &out_base,
                                &out_app,
                                chat_id,
                            )
                            .await;
                            if sent > 0 {
                                tracing::info!(chat_id, sent, "Telegram outbox drenado");
                            }
                        }
                    }
                    work = work_rx.recv() => {
                        let Some(work) = work else { break; };
                        match work {
                            TgWork::SendHtml { chat_id, html } => {
                                let _ = send_html_reliable(
                                    &out_http, &out_base, &out_app, chat_id, &html, None,
                                )
                                .await;
                            }
                            TgWork::SendHtmlMarkup {
                                chat_id,
                                html,
                                reply_markup,
                            } => {
                                let _ = send_html_reliable(
                                    &out_http,
                                    &out_base,
                                    &out_app,
                                    chat_id,
                                    &html,
                                    reply_markup,
                                )
                                .await;
                            }
                            TgWork::SendChatAction { chat_id, action } => {
                                let _ = send_chat_action(&out_http, &out_base, chat_id, action).await;
                            }
                            TgWork::SendQuestion { chat_ids, question } => {
                                let mut any_delivered = false;
                                let mut any_deferred = false;
                                let mut last_err: Option<String> = None;
                                for chat_id in chat_ids {
                                    match send_question_prompt(
                                        &out_http,
                                        &out_base,
                                        &out_app,
                                        chat_id,
                                        &question,
                                        &out_questions,
                                    )
                                    .await
                                    {
                                        QuestionSendOutcome::Delivered(msg_id) => {
                                            any_delivered = true;
                                            out_app.mark_question_delivered(&question.id).await;
                                            if msg_id > 0 {
                                                out_qmsgs
                                                    .lock()
                                                    .await
                                                    .entry(question.id.clone())
                                                    .or_default()
                                                    .push((chat_id, msg_id));
                                            }
                                        }
                                        QuestionSendOutcome::DeferredCooldown(rem) => {
                                            any_deferred = true;
                                            tracing::warn!(
                                                chat_id,
                                                question_id = %question.id,
                                                cooldown_secs = rem.as_secs(),
                                                "Telegram 429 cooldown active; deferred ask_question prompt"
                                            );
                                            deferred_questions.push((chat_id, question.clone()));
                                        }
                                        QuestionSendOutcome::Failed(err) => {
                                            tracing::error!(
                                                chat_id,
                                                question_id = %question.id,
                                                error = %err,
                                                "Telegram ask_question delivery failed"
                                            );
                                            last_err = Some(err);
                                        }
                                    }
                                }
                                if !any_delivered && !any_deferred {
                                    out_questions.lock().await.remove(&question.id);
                                    if let Some(err) = last_err {
                                        out_app
                                            .report_question_delivery_failure(
                                                &question.session_id,
                                                &question.id,
                                                ChannelKind::Telegram,
                                                &err,
                                            )
                                            .await;
                                    }
                                }
                            }
                            TgWork::ResolveQuestionUi {
                                messages,
                                answer_summary,
                            } => {
                                let html = format!(
                                    "<b>Respondido</b>\n{}",
                                    escape_html_text(&clip_inline_preview(&answer_summary, 3500))
                                );
                                for (chat_id, mid) in messages {
                                    if let Err(err) = edit_html_with_markup(
                                        &out_http, &out_base, chat_id, mid, &html, None,
                                    )
                                    .await
                                    {
                                        tracing::warn!(chat_id, message_id = mid, error = %err, "Telegram question resolve edit failed");
                                    }
                                }
                            }
                            TgWork::FlushDraft { run_id, chat_id } => {
                                let chats: Vec<i64> = {
                                    let mut guard = out_drafts.lock().await;
                                    let mut list = Vec::new();
                                    for ((rid, cid), draft) in guard.iter_mut() {
                                        if rid != &run_id
                                            || chat_id.is_some_and(|want| want != *cid)
                                        {
                                            continue;
                                        }
                                        let min_gap = tg_flush_min_gap(
                                            edit_interval,
                                            draft.background,
                                            draft.buf.is_empty(),
                                        );
                                        if draft.has_pushed_once && draft.last_edit.elapsed() < min_gap {
                                            continue;
                                        }
                                        draft.tick = draft.tick.wrapping_add(1);
                                        draft.dirty = false;
                                        draft.last_edit = Instant::now();
                                        list.push(draft.chat_id);
                                    }
                                    list
                                };
                                for chat_id in chats {
                                    push_chat_panel(
                                        &out_http,
                                        &out_base,
                                        &out_app,
                                        &out_drafts,
                                        &out_chats,
                                        chat_id,
                                    )
                                    .await;
                                }
                            }
                            TgWork::PanelRefresh { chat_id } => {
                                push_chat_panel(
                                    &out_http,
                                    &out_base,
                                    &out_app,
                                    &out_drafts,
                                    &out_chats,
                                    chat_id,
                                )
                                .await;
                            }
                            TgWork::DeliverStepMessage {
                                run_id,
                                session_id,
                                source_channel,
                                route,
                                text,
                            } => {
                                if !route_includes(&route, ChannelKind::Telegram, source_channel)
                                    || text.trim().is_empty()
                                {
                                    continue;
                                }
                                let foreground_targets: Vec<(i64, Option<i64>)> = {
                                    let mut guard = out_drafts.lock().await;
                                    let mut list = Vec::new();
                                    for ((rid, _), d) in guard.iter_mut() {
                                        if rid != &run_id || d.background {
                                            continue;
                                        }
                                        d.has_pushed_once = false;
                                        d.draft_id = allocate_draft_id(&out_draft_seq);
                                        list.push((d.chat_id, d.message_id.take()));
                                    }
                                    list
                                };
                                let targets = if !foreground_targets.is_empty() {
                                    foreground_targets
                                } else {
                                    resolve_bound_tg_chats(&out_app, &session_id)
                                        .into_iter()
                                        .map(|cid| (cid, None))
                                        .collect()
                                };
                                for (chat_id, fallback_mid) in targets {
                                    // NO se salta el chat por estar en cooldown: el
                                    // mensaje final es lo mas importante del turno.
                                    // deliver_final_text espera el cooldown y
                                    // reintenta por su cuenta.
                                    let _ = out_app
                                        .store
                                        .delete_kv(&tg_progress_key(&session_id, chat_id));
                                    deliver_final_text(
                                        &out_http,
                                        &out_base,
                                        &out_app,
                                        chat_id,
                                        fallback_mid,
                                        &text,
                                    )
                                    .await;
                                    // The step message just took the bottom slot of the chat:
                                    // retire the card that was edited into it and re-post the
                                    // live panel below the new message.
                                    let _ = out_app.store.delete_kv(&tg_panel_key(chat_id));
                                    let next_target = {
                                        let mut guard = out_drafts.lock().await;
                                        guard
                                            .get_mut(&(run_id.clone(), chat_id))
                                            .filter(|d| !d.background && d.buf.trim().is_empty())
                                            .map(|d| {
                                                d.tick = d.tick.wrapping_add(1);
                                                d.dirty = false;
                                                d.last_edit = Instant::now();
                                                d.chat_id
                                            })
                                    };
                                    if next_target.is_some() {
                                        push_chat_panel(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            &out_drafts,
                                            &out_chats,
                                            chat_id,
                                        )
                                        .await;
                                    }
                                }
                            }
                            TgWork::FailSession { session_id, error } => {
                                let removed = {
                                    let mut guard = out_drafts.lock().await;
                                    let keys: Vec<(String, i64)> = guard
                                        .iter()
                                        .filter(|(_, d)| d.session_id == session_id)
                                        .map(|(k, _)| k.clone())
                                        .collect();
                                    keys.into_iter()
                                        .filter_map(|k| guard.remove(&k))
                                        .collect::<Vec<_>>()
                                };
                                let mut seen_chats = HashSet::new();
                                for d in &removed {
                                    seen_chats.insert(d.chat_id);
                                    let _ = out_app
                                        .store
                                        .delete_kv(&tg_progress_key(&session_id, d.chat_id));
                                    if d.background {
                                        let err_preview = clip_inline_preview(&error, 240);
                                        // A failed background run also leaves a persistent
                                        // «Ver resultado» button until the user taps it.
                                        store_pending_result(
                                            &out_app.store,
                                            d.chat_id,
                                            &session_id,
                                            &d.title,
                                            &format!("Error: {err_preview}"),
                                        );
                                        push_chat_panel(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            &out_drafts,
                                            &out_chats,
                                            d.chat_id,
                                        )
                                        .await;
                                    } else {
                                        let html = format_error_card_html(Some(d), &error);
                                        if let Some(mid) = d.message_id
                                            && edit_html(&out_http, &out_base, d.chat_id, mid, &html)
                                                .await
                                                .is_ok()
                                        {
                                            continue;
                                        }
                                        let _ = send_html_reliable(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            d.chat_id,
                                            &html,
                                            None,
                                        )
                                        .await;
                                    }
                                }
                                if removed.is_empty() {
                                    for chat_id in resolve_bound_tg_chats(&out_app, &session_id) {
                                        if !seen_chats.insert(chat_id) {
                                            continue;
                                        }
                                        let _ = out_app
                                            .store
                                            .delete_kv(&tg_progress_key(&session_id, chat_id));
                                        let html = format_error_card_html(None, &error);
                                        let _ = send_html_reliable(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            chat_id,
                                            &html,
                                            None,
                                        )
                                        .await;
                                    }
                                }
                            }
                            TgWork::FinishTurn {
                                run_id,
                                session_id,
                                source_channel,
                                route,
                                final_text,
                                media,
                            } => {
                                let removed = {
                                    let mut guard = out_drafts.lock().await;
                                    let keys: Vec<(String, i64)> = guard
                                        .keys()
                                        .filter(|(rid, _)| rid == &run_id)
                                        .cloned()
                                        .collect();
                                    keys.into_iter()
                                        .filter_map(|k| guard.remove(&k))
                                        .collect::<Vec<_>>()
                                };
                                if !route_includes(&route, ChannelKind::Telegram, source_channel) {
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
                                        .delete_kv(&tg_progress_key(&session_id, d.chat_id));
                                    if d.background {
                                        let snippet = clip_inline_preview(&text, 240);
                                        // Persist the result so its «Ver resultado» button survives
                                        // every panel re-render and daemon restart until tapped.
                                        store_pending_result(
                                            &out_app.store,
                                            d.chat_id,
                                            &session_id,
                                            &d.title,
                                            &snippet,
                                        );
                                        push_chat_panel(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            &out_drafts,
                                            &out_chats,
                                            d.chat_id,
                                        )
                                        .await;
                                    } else {
                                        deliver_final_text(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            d.chat_id,
                                            d.message_id,
                                            &text,
                                        )
                                        .await;
                                        for item in &media {
                                            if let Err(err) = send_media_file(
                                                &out_http, &out_base, d.chat_id, item,
                                            )
                                            .await
                                            {
                                                tracing::error!(
                                                    chat_id = d.chat_id,
                                                    path = %item.path,
                                                    error = %err,
                                                    "Telegram media delivery failed"
                                                );
                                            }
                                        }
                                        // The panel message was consumed by the final answer;
                                        // drop the stale id so the next run opens a fresh one.
                                        clear_tg_panel_payload(d.chat_id);
                                        let _ = out_app.store.delete_kv(&tg_panel_key(d.chat_id));
                                    }
                                }
                                if !delivered {
                                    for chat_id in resolve_bound_tg_chats(&out_app, &session_id) {
                                        let _ = out_app
                                            .store
                                            .delete_kv(&tg_progress_key(&session_id, chat_id));
                                        deliver_final_text(
                                            &out_http,
                                            &out_base,
                                            &out_app,
                                            chat_id,
                                            None,
                                            &text,
                                        )
                                        .await;
                                        for item in &media {
                                            if let Err(err) = send_media_file(
                                                &out_http, &out_base, chat_id, item,
                                            )
                                            .await
                                            {
                                                tracing::error!(
                                                    chat_id,
                                                    path = %item.path,
                                                    error = %err,
                                                    "Telegram media delivery failed"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    // Inbound long-polling loop.
    let mut offset: i64 = 0;
    loop {
        let url = format!("{base}/getUpdates?timeout=30&offset={offset}");
        let resp = match http.get(&url).send().await {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(error = %err.without_url(), "Telegram getUpdates error");
                tokio::time::sleep(Duration::from_secs(3)).await;
                continue;
            }
        };
        let Ok(body) = resp.json::<Value>().await else {
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        };
        let Some(updates) = body.get("result").and_then(|v| v.as_array()) else {
            if body.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                tracing::warn!(response = %body, "Telegram getUpdates returned non-ok response");
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        };

        for upd in updates {
            if let Some(uid) = upd.get("update_id").and_then(|v| v.as_i64()) {
                offset = offset.max(uid + 1);
            }

            if let Some(cb) = upd.get("callback_query") {
                handle_callback_query(
                    &app,
                    &http,
                    &base,
                    &drafts,
                    &chat_sessions,
                    &question_uis,
                    &next_draft_id,
                    &work_tx,
                    cb,
                )
                .await;
                continue;
            }

            let Some(msg) = upd.get("message") else {
                continue;
            };
            let chat_id = msg.pointer("/chat/id").and_then(|v| v.as_i64()).unwrap_or(0);
            let user_id = msg.pointer("/from/id").and_then(|v| v.as_i64()).unwrap_or(0);
            if chat_id == 0 {
                continue;
            }

            if !is_allowed_telegram(&app, user_id, chat_id) {
                tracing::warn!(user_id, chat_id, "blocked unauthorized Telegram message");
                let _ = send_html(
                    &http,
                    &base,
                    chat_id,
                    &format!(
                        "<b>Acceso no autorizado</b>\nID de usuario: <code>{user_id}</code>\nID de chat: <code>{chat_id}</code>"
                    ),
                )
                .await;
                continue;
            }

            let peer_key = chat_id.to_string();
            if let Some(mid) = msg.get("message_id").and_then(|v| v.as_i64()) {
                note_tg_last_msg(&app.store, chat_id, mid);
            }
            let bound_session = app
                .store
                .get_channel_binding(ChannelKind::Telegram, &peer_key)
                .ok()
                .flatten();
            if let Some(ref s) = bound_session {
                chat_sessions.lock().await.insert(chat_id, s.clone());
            }

            let mut text = msg
                .get("text")
                .or_else(|| msg.get("caption"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();

            let (images, attachment_notes) =
                collect_telegram_attachments(&http, &base, &token, msg, &app.paths.blobs_dir).await;

            if text.is_empty() && images.is_empty() && attachment_notes.is_empty() {
                continue;
            }
            if !attachment_notes.is_empty() {
                let block = attachment_notes.join("\n");
                text = if text.is_empty() {
                    block
                } else {
                    format!("{text}\n\n{block}")
                };
            }
            if text.is_empty() {
                text = "Inspecciona la imagen adjunta.".to_string();
            }

            if handle_telegram_slash_command(
                &app,
                &http,
                &base,
                &drafts,
                &chat_sessions,
                &question_uis,
                &next_draft_id,
                &work_tx,
                chat_id,
                &peer_key,
                bound_session.as_deref(),
                &text,
            )
            .await
            {
                continue;
            }

            let active_session = match bound_session {
                Some(s) => s,
                None => match app.resolve_peer_session(
                    ChannelKind::Telegram,
                    &peer_key,
                    &app.cfg.channels.telegram.default_session,
                ) {
                    Ok(s) => {
                        chat_sessions.lock().await.insert(chat_id, s.clone());
                        s
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed to resolve telegram session");
                        continue;
                    }
                },
            };

            // If this session has a pending `ask_question`, treat non-command text as the answer.
            if let Some(pq) = app.get_pending_question(&active_session).await {
                let (answers, custom) = parse_question_reply(&pq, &text);
                match app
                    .resolve_question(&active_session, &pq.id, answers, custom)
                    .await
                {
                    Ok(summary) => {
                        question_uis.lock().await.remove(&pq.id);
                        let _ = send_html(
                            &http,
                            &base,
                            chat_id,
                            &format!(
                                "<b>Respondido</b>\n{}",
                                escape_html_text(&clip_inline_preview(&summary, 3500))
                            ),
                        )
                        .await;
                    }
                    Err(err) => {
                        let _ = send_html(
                            &http,
                            &base,
                            chat_id,
                            &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                        )
                        .await;
                    }
                }
                continue;
            }

            let run_app = Arc::clone(&app);
            let run_session = active_session.clone();
            tokio::spawn(async move {
                let _ = run_app
                    .submit_user_message(&run_session, &text, images, ChannelKind::Telegram, None)
                    .await;
            });
        }
    }
}

async fn register_bot_commands(http: &Client, base: &str) {
    let commands = json!([
        { "command": "start", "description": "Iniciar Kaede en sesión limpia" },
        { "command": "help", "description": "Mostrar los comandos disponibles" },
        { "command": "new", "description": "Iniciar una sesión limpia nueva" },
        { "command": "resume", "description": "Ver mensajes/tareas de la sesión o reanudar otra" },
        { "command": "status", "description": "Ver estado, modelo, ruta y caché" },
        { "command": "tasks", "description": "Ver checklist, subagentes y tareas activas" },
        { "command": "mode", "description": "Cambiar modo build o plan" },
        { "command": "model", "description": "Cambiar el modelo de la sesión" },
        { "command": "reasoning", "description": "Ver o cambiar el reasoning global (auto|max|...|none|detect)" },
        { "command": "cwd", "description": "Cambiar directorio de trabajo" },
        { "command": "route", "description": "Cambiar entrega en vivo (all, tui, telegram)" },
        { "command": "rename", "description": "Renombrar la sesión actual" },
        { "command": "rewind", "description": "Deshacer el último turno" },
        { "command": "compact", "description": "Comprimir turnos antiguos" },
        { "command": "btw", "description": "Pregunta rápida sin interrumpir" },
        { "command": "bind", "description": "Fijar este chat a una sesión" },
        { "command": "unbind", "description": "Desvincular sesión para iniciar en limpio" },
        { "command": "abort", "description": "Detener el agente en ejecución" }
    ]);

    for scope in [
        json!({ "type": "default" }),
        json!({ "type": "all_private_chats" }),
        json!({ "type": "all_group_chats" }),
    ] {
        match http
            .post(format!("{base}/setMyCommands"))
            .json(&json!({ "commands": commands, "scope": scope }))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                tracing::info!(scope = %scope["type"], "Telegram setMyCommands updated");
            }
            Ok(resp) => {
                let txt = resp.text().await.unwrap_or_default();
                tracing::warn!(scope = %scope["type"], body = %txt, "Telegram setMyCommands rejected");
            }
            Err(err) => {
                tracing::warn!(scope = %scope["type"], error = %err, "Telegram setMyCommands failed");
            }
        }
    }
}

async fn park_telegram_chat_drafts(
    drafts: &TgDraftMap,
    work_tx: &mpsc::UnboundedSender<TgWork>,
    chat_id: i64,
    keep_session: Option<&str>,
) -> usize {
    let mut to_flush = Vec::new();
    {
        let mut guard = drafts.lock().await;
        for ((rid, cid), d) in guard.iter_mut() {
            if *cid != chat_id {
                continue;
            }
            if keep_session.is_some_and(|keep| keep == d.session_id) {
                continue;
            }
            if !d.background {
                d.background = true;
                d.allow_native_draft = false;
                d.has_pushed_once = false;
                d.dirty = true;
                to_flush.push(rid.clone());
            }
        }
    }
    let count = to_flush.len();
    for run_id in to_flush {
        let _ = work_tx.send(TgWork::FlushDraft {
            run_id,
            chat_id: Some(chat_id),
        });
    }
    count
}

#[allow(clippy::too_many_arguments)]
async fn attach_telegram_session(
    app: &Arc<DaemonApp>,
    http: &Client,
    base: &str,
    drafts: &TgDraftMap,
    chat_sessions: &Arc<Mutex<HashMap<i64, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    next_draft_seq: &Arc<AtomicI64>,
    work_tx: &mpsc::UnboundedSender<TgWork>,
    chat_id: i64,
    peer_key: &str,
    target_sid: &str,
    _edit_message_id: Option<i64>,
) -> anyhow::Result<()> {
    let current_sid = app
        .store
        .get_channel_binding(ChannelKind::Telegram, peer_key)
        .ok()
        .flatten()
        .unwrap_or_else(|| target_sid.to_string());

    let _ = app
        .handle_command(
            &current_sid,
            ControlCommand::SwitchSession {
                session_id: target_sid.to_string(),
            },
            ChannelKind::Telegram,
        )
        .await?;

    let _ = park_telegram_chat_drafts(drafts, work_tx, chat_id, Some(target_sid)).await;
    let _ = app
        .store
        .set_channel_binding(ChannelKind::Telegram, peer_key, target_sid, true);
    chat_sessions
        .lock()
        .await
        .insert(chat_id, target_sid.to_string());
    let _ = app.store.delete_kv(&tg_progress_key(target_sid, chat_id));

    // Re-promote or hydrate an active run for this session in real time without interrupting it.
    let mut flush_run_id: Option<String> = None;
    {
        let mut guard = drafts.lock().await;
        for ((rid, cid), d) in guard.iter_mut() {
            if *cid == chat_id && d.session_id == target_sid {
                d.background = false;
                d.message_id = None;
                d.allow_native_draft = app.cfg.channels.telegram.native_draft && chat_id > 0;
                d.has_pushed_once = false;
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
        let draft_id = allocate_draft_id(next_draft_seq);
        let hydrated = draft_from_active_run(
            target_sid,
            &sess.title,
            sess.steps,
            chat_id,
            draft_id,
            snap,
            app.cfg.channels.telegram.native_draft && chat_id > 0,
        );
        drafts.lock().await.insert((rid.clone(), chat_id), hydrated);
        if app.is_run_active(target_sid, &rid) {
            flush_run_id = Some(rid);
        } else {
            drafts.lock().await.remove(&(rid, chat_id));
        }
    }

    // If the session already finished while the user was away, push its result
    // automatically instead of making them ask the agent for it. The `seen`
    // marker keeps it from being re-sent on every switch back.
    if flush_run_id.is_none() {
        let stamp = app
            .store
            .get_session(target_sid)
            .ok()
            .flatten()
            .map(|s| s.updated_at)
            .unwrap_or_default();
        let has_result = has_pending_result(&app.store, chat_id, target_sid);
        let steps_done = app
            .store
            .get_session(target_sid)
            .ok()
            .flatten()
            .map(|s| {
                let st = kaede_core::steps::tree_stats(&s.steps);
                st.total > 0 && st.done == st.total
            })
            .unwrap_or(false);
        let unseen = !stamp.is_empty()
            && !result_already_seen(&app.store, chat_id, target_sid, &stamp);
        if (has_result || steps_done) && unseen {
            deliver_session_result(app, http, base, chat_id, target_sid).await;
            mark_result_seen(&app.store, chat_id, target_sid, &stamp);
        }
    }

    // Refresh the unified panel (progress + session buttons) instead of a separate summary card.
    push_chat_panel(http, base, app, drafts, chat_sessions, chat_id).await;
    if let Some(run_id) = flush_run_id {
        let _ = work_tx.send(TgWork::FlushDraft {
            run_id,
            chat_id: Some(chat_id),
        });
    }

    if let Some(pq) = app.get_pending_question(target_sid).await {
        if let QuestionSendOutcome::Delivered(_) =
            send_question_prompt(http, base, app, chat_id, &pq, question_uis).await
        {
            app.mark_question_delivered(&pq.id).await;
        }
    }

    Ok(())
}

/// Deliver the final result of a finished session and clear its pending-result
/// marker, so the «Ver resultado» button disappears only after the user taps it.
async fn deliver_session_result(
    app: &Arc<DaemonApp>,
    http: &Client,
    base: &str,
    chat_id: i64,
    session_id: &str,
) {
    let pending = app
        .store
        .get_kv(&tg_result_key(chat_id, session_id))
        .ok()
        .flatten()
        .and_then(|v| serde_json::from_str::<Value>(&v).ok());

    let title = pending
        .as_ref()
        .and_then(|p| p.get("title"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            app.store
                .get_session(session_id)
                .ok()
                .flatten()
                .map(|s| s.title)
        })
        .unwrap_or_else(|| session_id.to_string());

    let last_assistant = app
        .store
        .get_messages(session_id, Some(40))
        .unwrap_or_default()
        .into_iter()
        .rev()
        .find(|m| m.role == "assistant" && !m.content.trim().is_empty())
        .map(|m| m.content);

    let body = last_assistant
        .or_else(|| {
            pending
                .as_ref()
                .and_then(|p| p.get("snippet"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "La sesión terminó sin respuesta registrada.".to_string());

    let header = format!(
        "<b>Resultado · {}</b>\n<code>{}</code>\n\n",
        escape_html_text(&clip_inline_preview(&title, 48)),
        escape_html_text(session_id)
    );
    let chunks = split_markdown_chunks(&body, CHUNK_CHARS);
    for (idx, chunk) in chunks.iter().enumerate() {
        let html = if idx == 0 {
            format!("{header}{}", to_telegram_html(chunk))
        } else {
            to_telegram_html(chunk)
        };
        let _ = send_html_reliable(http, base, app, chat_id, &html, None).await;
    }

    clear_pending_result(&app.store, chat_id, session_id);
}

#[allow(clippy::too_many_arguments)]
async fn handle_callback_query(
    app: &Arc<DaemonApp>,
    http: &Client,
    base: &str,
    drafts: &TgDraftMap,
    chat_sessions: &Arc<Mutex<HashMap<i64, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    next_draft_seq: &Arc<AtomicI64>,
    work_tx: &mpsc::UnboundedSender<TgWork>,
    cb: &Value,
) {
    let cb_id = cb.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let user_id = cb.pointer("/from/id").and_then(|v| v.as_i64()).unwrap_or(0);
    let chat_id = cb
        .pointer("/message/chat/id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let message_id = cb
        .pointer("/message/message_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let data = cb.get("data").and_then(|v| v.as_str()).unwrap_or("");

    if chat_id == 0 || !is_allowed_telegram(app, user_id, chat_id) {
        let _ = answer_callback(http, base, cb_id, "No autorizado").await;
        return;
    }
    let peer_key = chat_id.to_string();
    if message_id > 0 {
        note_tg_last_msg(&app.store, chat_id, message_id);
    }

    if let Some(raw_page) = data.strip_prefix("resume_page:") {
        let page = raw_page.trim().parse::<usize>().unwrap_or(0);
        let active = app
            .store
            .get_channel_binding(ChannelKind::Telegram, &peer_key)
            .ok()
            .flatten()
            .unwrap_or_default();
        match build_sessions_picker(app, &active, false, page).await {
            Some((html, markup, _, _)) => {
                let _ = answer_callback(http, base, cb_id, "").await;
                if message_id > 0 {
                    if let Err(err) =
                        edit_html_with_markup(http, base, chat_id, message_id, &html, markup).await
                    {
                        tracing::warn!(chat_id, error = %err, "Telegram session picker page edit failed");
                    }
                } else {
                    let _ = send_html_with_markup(http, base, chat_id, &html, markup).await;
                }
            }
            None => {
                let _ = answer_callback(http, base, cb_id, "No hay sesiones").await;
            }
        }
        return;
    }

    if let Some(target_sid) = data.strip_prefix("result:") {
        let _ = answer_callback(http, base, cb_id, "Abriendo resultado").await;
        deliver_session_result(app, http, base, chat_id, target_sid).await;
        return;
    }

    if let Some(target_sid) = data.strip_prefix("resume:") {
        let edit_target = cb
            .pointer("/message/text")
            .and_then(|v| v.as_str())
            .is_some_and(|t| t.contains("Sesiones disponibles"))
            .then_some(message_id)
            .filter(|&id| id > 0);
        match attach_telegram_session(
            app,
            http,
            base,
            drafts,
            chat_sessions,
            question_uis,
            next_draft_seq,
            work_tx,
            chat_id,
            &peer_key,
            target_sid,
            edit_target,
        )
        .await
        {
            Ok(()) => {
                let _ = answer_callback(http, base, cb_id, "Sesión reanudada").await;
            }
            Err(err) => {
                let _ = answer_callback(http, base, cb_id, "Error").await;
                let _ = send_html(
                    http,
                    base,
                    chat_id,
                    &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                )
                .await;
            }
        }
        return;
    }

    if let Some(rest) = data.strip_prefix("qt:") {
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() == 3
            && let (Ok(qi), Ok(oi)) = (parts[1].parse::<usize>(), parts[2].parse::<usize>())
        {
            let qid = parts[0];
            let updated_view = {
                let mut guard = question_uis.lock().await;
                if let Some(ui) = guard.get_mut(qid)
                    && qi < ui.question.questions.len()
                    && oi < ui.question.questions[qi].options.len()
                {
                    if ui.question.questions[qi].is_multi_select {
                        let slot = &mut ui.selections[qi];
                        if let Some(pos) = slot.iter().position(|&x| x == oi) {
                            slot.remove(pos);
                        } else {
                            slot.push(oi);
                            slot.sort_unstable();
                        }
                    } else {
                        ui.selections[qi] = vec![oi];
                    }
                    let (mut chunks, markup) = render_question_messages(ui);
                    Some((chunks.pop().unwrap_or_default(), markup))
                } else {
                    None
                }
            };
            if let Some((html, markup)) = updated_view {
                let _ = answer_callback(http, base, cb_id, "Opción actualizada").await;
                if message_id > 0
                    && let Err(err) =
                        edit_html_with_markup(http, base, chat_id, message_id, &html, markup).await
                {
                    tracing::warn!(chat_id, message_id, error = %err, "Telegram question toggle edit failed");
                }
            } else {
                let _ = answer_callback(http, base, cb_id, "Pregunta expirada").await;
            }
            return;
        }
    }

    if let Some(qid) = data.strip_prefix("qs:") {
        let ui_info = {
            let guard = question_uis.lock().await;
            guard
                .get(qid)
                .map(|ui| (ui.question.session_id.clone(), ui.selections.clone()))
        };
        let Some((q_sid, selections)) = ui_info else {
            let _ = answer_callback(http, base, cb_id, "Pregunta expirada").await;
            return;
        };
        if let Some(missing_idx) = selections.iter().position(|v| v.is_empty()) {
            let _ = answer_callback(
                http,
                base,
                cb_id,
                &format!("Falta seleccionar opción para la pregunta {}", missing_idx + 1),
            )
            .await;
            return;
        }
        submit_question_callback(
            app,
            http,
            base,
            question_uis,
            cb_id,
            chat_id,
            message_id,
            &q_sid,
            qid,
            selections,
        )
        .await;
        return;
    }

    if let Some(rest) = data.strip_prefix("q:") {
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() == 3
            && let (Ok(qi), Ok(oi)) = (parts[1].parse::<usize>(), parts[2].parse::<usize>())
        {
            let qid = parts[0];
            let target_sid = {
                let guard = question_uis.lock().await;
                guard.get(qid).map(|ui| ui.question.session_id.clone())
            }
            .or_else(|| {
                app.store
                    .get_channel_binding(ChannelKind::Telegram, &peer_key)
                    .ok()
                    .flatten()
            });
            if let Some(active_sid) = target_sid {
                let mut answers = Vec::new();
                for idx in 0..=qi {
                    answers.push(if idx == qi { vec![oi] } else { Vec::new() });
                }
                submit_question_callback(
                    app,
                    http,
                    base,
                    question_uis,
                    cb_id,
                    chat_id,
                    message_id,
                    &active_sid,
                    qid,
                    answers,
                )
                .await;
                return;
            }
        }
    }

    let _ = answer_callback(http, base, cb_id, "").await;
}

#[allow(clippy::too_many_arguments)]
async fn submit_question_callback(
    app: &Arc<DaemonApp>,
    http: &Client,
    base: &str,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    cb_id: &str,
    chat_id: i64,
    message_id: i64,
    session_id: &str,
    qid: &str,
    answers: Vec<Vec<usize>>,
) {
    match app.resolve_question(session_id, qid, answers, None).await {
        Ok(summary) => {
            question_uis.lock().await.remove(qid);
            let _ = answer_callback(http, base, cb_id, "Respuesta enviada").await;
            if message_id > 0 {
                let _ = edit_html_with_markup(
                    http,
                    base,
                    chat_id,
                    message_id,
                    &format!(
                        "<b>Respondido</b>\n{}",
                        escape_html_text(&clip_inline_preview(&summary, 3500))
                    ),
                    None,
                )
                .await;
            }
        }
        Err(err) => {
            let _ = answer_callback(http, base, cb_id, "Pregunta expirada").await;
            let _ = send_html(
                http,
                base,
                chat_id,
                &escape_html_text(&format!("{err:#}")),
            )
            .await;
        }
    }
}

fn resolve_or_init_tg_session(
    app: &DaemonApp,
    peer_key: &str,
    bound_session: Option<&str>,
) -> anyhow::Result<String> {
    if let Some(sid) = bound_session {
        return Ok(sid.to_string());
    }
    app.resolve_peer_session(
        ChannelKind::Telegram,
        peer_key,
        &app.cfg.channels.telegram.default_session,
    )
}

#[allow(clippy::too_many_arguments)]
async fn handle_telegram_slash_command(
    app: &Arc<DaemonApp>,
    http: &Client,
    base: &str,
    drafts: &TgDraftMap,
    chat_sessions: &Arc<Mutex<HashMap<i64, String>>>,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
    next_draft_seq: &Arc<AtomicI64>,
    work_tx: &mpsc::UnboundedSender<TgWork>,
    chat_id: i64,
    peer_key: &str,
    bound_session: Option<&str>,
    text: &str,
) -> bool {
    let trimmed = text.trim();
    if !trimmed.starts_with('/') {
        return false;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts
        .next()
        .unwrap_or("")
        .split('@')
        .next()
        .unwrap_or("")
        .to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd.as_str() {
        "/start" | "/help" => {
            let html = format_help_html();
            let _ = send_html_reliable(http, base, app, chat_id, &html, None).await;
            true
        }
        "/unbind" => {
            drafts.lock().await.retain(|(_, cid), _| *cid != chat_id);
            chat_sessions.lock().await.remove(&chat_id);
            let _ = app
                .store
                .remove_channel_binding(ChannelKind::Telegram, peer_key);
            let _ = send_html_reliable(
                http,
                base,
                app,
                chat_id,
                "<b>Sesión desvinculada.</b>\nNo recibirás mensajes de ninguna sesión hasta que escribas un mensaje o uses <code>/resume</code>.",
                None,
            )
            .await;
            true
        }
        "/sessions" => {
            send_sessions_picker(
                app,
                http,
                base,
                chat_id,
                bound_session.unwrap_or(""),
                false,
            )
            .await;
            true
        }
        "/resume" | "/session" | "/attach" | "/switch" | "/bind" if arg.is_empty() => {
            send_sessions_picker(
                app,
                http,
                base,
                chat_id,
                bound_session.unwrap_or(""),
                true,
            )
            .await;
            true
        }
        "/resume" | "/session" | "/attach" | "/switch" | "/bind" => {
            match resolve_session_target_arg(app, arg) {
                Ok(target_id) => {
                    if let Err(err) = attach_telegram_session(
                        app,
                        http,
                        base,
                        drafts,
                        chat_sessions,
                        question_uis,
                        next_draft_seq,
                        work_tx,
                        chat_id,
                        peer_key,
                        &target_id,
                        None,
                    )
                    .await
                    {
                        let _ = send_html_reliable(
                            http,
                            base,
                            app,
                            chat_id,
                            &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                            None,
                        )
                        .await;
                    }
                }
                Err(err) => {
                    let _ = send_html_reliable(
                        http,
                        base,
                        app,
                        chat_id,
                        &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                        None,
                    )
                    .await;
                }
            }
            true
        }
        "/new" => {
            let parked = park_telegram_chat_drafts(drafts, work_tx, chat_id, None).await;
            let prev_sid = bound_session.unwrap_or("main");
            let session_id = (!arg.is_empty()).then(|| arg.to_string());
            match app
                .handle_command(
                    prev_sid,
                    ControlCommand::NewSession {
                        session_id,
                        cwd: None,
                    },
                    ChannelKind::Telegram,
                )
                .await
            {
                Ok(reply) => {
                    let mut body = format!(
                        "<b>Nueva sesión iniciada</b>\n<code>{}</code>",
                        escape_html_text(&reply)
                    );
                    if let Some(start) = reply.find('\'')
                        && let Some(end) = reply[start + 1..].find('\'')
                    {
                        let new_id = &reply[start + 1..start + 1 + end];
                        let _ = app.store.set_channel_binding(
                            ChannelKind::Telegram,
                            peer_key,
                            new_id,
                            false,
                        );
                        chat_sessions
                            .lock()
                            .await
                            .insert(chat_id, new_id.to_string());
                    }
                    if parked > 0 {
                        let _ = write!(
                            body,
                            "\n\n<i>{} tarea(s) anterior(es) continúan en segundo plano sin cancelarse. Usa /tasks o los botones para volver.</i>",
                            parked
                        );
                    }
                    let _ = send_html_reliable(http, base, app, chat_id, &body, None).await;
                }
                Err(err) => {
                    let _ = send_html_reliable(
                        http,
                        base,
                        app,
                        chat_id,
                        &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                        None,
                    )
                    .await;
                }
            }
            true
        }
        "/tasks" => {
            let active_runs = app.list_active_runs();
            let mut html = String::from("<b>Tareas y ejecuciones activas</b>");
            let mut kb_rows: Vec<Vec<Value>> = Vec::new();

            if let Some(active_sid) = bound_session
                && let Ok(Some(s)) = app.store.get_session(active_sid)
            {
                let subs = app.list_subagents_for_session(active_sid).await;
                let jobs = app.list_background_tasks_for_session(active_sid).await;
                let _ = write!(
                    html,
                    "\n\n<b>Sesión actual:</b> <b>{}</b> · <code>{}</code>",
                    escape_html_text(&s.title),
                    escape_html_text(&s.id)
                );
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
                        html,
                        "\n<b>Progreso:</b> <code>[{bar}]</code> {}/{} ({pct}%){sub_info}",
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
                        let _ = write!(html, "\n{}", escape_html_text(&line));
                    }
                }
                if !subs.is_empty() {
                    let _ = write!(html, "\n\n<b>Subagentes ({}):</b>", subs.len());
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
                            html,
                            "\n• {sym} <b>{}</b> (<code>{}</code>){wt} — {:?}",
                            escape_html_text(&sub.role),
                            escape_html_text(&sub.type_name),
                            sub.status
                        );
                    }
                }
                if !jobs.is_empty() {
                    let _ = write!(
                        html,
                        "\n\n<b>Procesos en segundo plano ({}):</b>",
                        jobs.len()
                    );
                    for j in &jobs {
                        let status = if j.running {
                            format!("en ejecución · {}s", j.elapsed_secs)
                        } else {
                            format!("exit={}", j.exit_code.unwrap_or(0))
                        };
                        let _ = write!(
                            html,
                            "\n• <code>{}</code> ({status}) — <code>{}</code>",
                            escape_html_text(&j.id),
                            escape_html_text(&j.command)
                        );
                    }
                }
                if s.steps.is_empty() && subs.is_empty() && jobs.is_empty() {
                    html.push_str("\nSin checklist ni subprocesos en la sesión actual.");
                }
            } else {
                html.push_str("\n\n<i>Chat sin sesión vinculada actualmente.</i>");
            }

            if !active_runs.is_empty() {
                let _ = write!(
                    html,
                    "\n\n<b>Ejecuciones vivas en el daemon ({}):</b>",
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
                        html,
                        "\n• <b>{}</b>{tag} · <code>{}</code>\n  <i>{} · {}{}</i>",
                        escape_html_text(&clip_inline_preview(&run.title, 44)),
                        escape_html_text(&run.session_id),
                        escape_html_text(format_channel_label(run.origin_channel)),
                        elapsed,
                        escape_html_text(&step_info)
                    );
                    if !is_current {
                        let btn_label = format!(
                            "↻ Seguir: {}",
                            clip_inline_preview(&run.title, 36)
                        );
                        kb_rows.push(vec![json!({
                            "text": btn_label,
                            "callback_data": format!("resume:{}", run.session_id)
                        })]);
                    }
                }
            }

            let markup = (!kb_rows.is_empty()).then(|| json!({ "inline_keyboard": kb_rows }));
            if html.chars().count() <= 3800 {
                let _ = send_html_reliable(http, base, app, chat_id, &html, markup).await;
            } else {
                let chunks = split_html_lines_chunks(&html, 3600);
                let last_idx = chunks.len().saturating_sub(1);
                for (i, chunk) in chunks.into_iter().enumerate() {
                    let m = if i == last_idx { markup.clone() } else { None };
                    let _ = send_html_reliable(http, base, app, chat_id, &chunk, m).await;
                }
            }
            true
        }
        "/status" => {
            let Ok(active_session) = resolve_or_init_tg_session(app, peer_key, bound_session)
            else {
                return true;
            };
            chat_sessions
                .lock()
                .await
                .insert(chat_id, active_session.clone());
            if let Ok(Some(s)) = app.store.get_session(&active_session) {
                let running = app.is_session_running(&active_session).await;
                let stats = kaede_core::steps::tree_stats(&s.steps);
                let done = stats.done;
                let cache_pct = s.usage.cache_hit_ratio() * 100.0;
                let last_cache_pct = s.usage.last_cache_hit_ratio() * 100.0;
                let total_prompt = s.usage.total_prompt_tokens();
                let active_ctx = s.usage.active_context_tokens();
                let max_ctx = app.cfg.prompt.context_window_tokens.max(1) as u64;
                let ctx_pct = (active_ctx as f64 / max_ctx as f64) * 100.0;
                let state_str = if running { "En curso" } else { "Inactivo" };
                let html = format!(
                    "<b>Estado de Kaede</b>\n\n\
                     <b>ID de sesión:</b> <code>{}</code>\n\
                     <b>Título:</b> {}\n\
                     <b>Modo:</b> <code>{}</code>\n\
                     <b>Modelo:</b> <code>{}</code>\n\
                     <b>Reasoning:</b> <code>{}</code> (efectivo: <code>{}</code>)\n\
                     <b>Directorio:</b> <code>{}</code>\n\
                     <b>Ruta en vivo:</b> <code>{:?}</code>\n\
                     <b>Mensajes:</b> {} · <b>Checklist:</b> {}/{}\n\
                     <b>Contexto actual:</b> {}/{} ({:.1}%)\n\
                     <b>Caché de prompt:</b> {:.1}% último paso · {:.1}% sesión (total {} = {} caché + {} nuevos · {} salida)\n\
                     <b>Agente activo:</b> {}",
                    escape_html_text(&s.id),
                    escape_html_text(&s.title),
                    escape_html_text(s.mode.as_str()),
                    escape_html_text(&s.model),
                    escape_html_text(&app.active_reasoning_setting()),
                    escape_html_text(
                        &app.current_effective_reasoning_sync(&s.model)
                            .unwrap_or_else(|| "ninguno".to_string())
                    ),
                    escape_html_text(&s.cwd),
                    s.route,
                    s.message_count,
                    done,
                    stats.total,
                    active_ctx,
                    max_ctx,
                    ctx_pct,
                    last_cache_pct,
                    cache_pct,
                    total_prompt,
                    s.usage.cache_read_tokens,
                    s.usage.input_tokens,
                    s.usage.output_tokens,
                    state_str
                );
                let _ = send_html_reliable(http, base, app, chat_id, &html, None).await;
            }
            true
        }
        "/schedule" | "/schedules" | "/cron" => {
            let sub = arg.split_whitespace().next().unwrap_or("").to_lowercase();
            match sub.as_str() {
                "cancel" | "rm" | "del" => {
                    let id = arg.split_whitespace().nth(1).unwrap_or("");
                    if id.is_empty() {
                        let _ = send_html_reliable(
                            http,
                            base,
                            app,
                            chat_id,
                            "Uso: <code>/schedule cancel &lt;id&gt;</code>",
                            None,
                        )
                        .await;
                    } else {
                        let msg = match app.store.cancel_schedule(id) {
                            Ok(true) => {
                                app.emit_schedules_updated();
                                format!("Tarea programada <code>{}</code> cancelada.", escape_html_text(id))
                            }
                            Ok(false) => format!(
                                "No hay ninguna tarea activa con id <code>{}</code>.",
                                escape_html_text(id)
                            ),
                            Err(err) => format!("Error al cancelar: {}", escape_html_text(&format!("{err:#}"))),
                        };
                        let _ = send_html_reliable(http, base, app, chat_id, &msg, None).await;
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
                    let _ = send_html_reliable(
                        http,
                        base,
                        app,
                        chat_id,
                        &escape_html_text(&body),
                        None,
                    )
                    .await;
                }
            }
            true
        }
        "/btw" => {
            if arg.is_empty() {
                let _ = send_html_reliable(
                    http,
                    base,
                    app,
                    chat_id,
                    "Uso: <code>/btw &lt;pregunta&gt;</code>\nResponde aparte usando el contexto actual sin alterar el historial.",
                    None,
                )
                .await;
            } else {
                let Ok(active_session) = resolve_or_init_tg_session(app, peer_key, bound_session)
                else {
                    return true;
                };
                chat_sessions
                    .lock()
                    .await
                    .insert(chat_id, active_session.clone());
                let btw_app = Arc::clone(app);
                let btw_http = http.clone();
                let btw_base = base.to_string();
                let btw_q = arg.to_string();
                tokio::spawn(async move {
                    match btw_app.run_btw(&active_session, &btw_q).await {
                        Ok(ans) => {
                            let body = format!(
                                "<b>/btw:</b> <i>{}</i>\n\n{}",
                                escape_html_text(&btw_q),
                                to_telegram_html(&ans)
                            );
                            let _ = send_html_reliable(
                                &btw_http,
                                &btw_base,
                                &btw_app,
                                chat_id,
                                &body,
                                None,
                            )
                            .await;
                        }
                        Err(err) => {
                            let _ = send_html_reliable(
                                &btw_http,
                                &btw_base,
                                &btw_app,
                                chat_id,
                                &format!("<b>Error /btw:</b> {}", escape_html_text(&format!("{err:#}"))),
                                None,
                            )
                            .await;
                        }
                    }
                });
            }
            true
        }
        _ => {
            if let Some(parsed) = parse_control_command(text) {
                let Ok(active_session) = resolve_or_init_tg_session(app, peer_key, bound_session)
                else {
                    return true;
                };
                chat_sessions
                    .lock()
                    .await
                    .insert(chat_id, active_session.clone());
                match app
                    .handle_command(&active_session, parsed.clone(), ChannelKind::Telegram)
                    .await
                {
                    Ok(reply) => {
                        if let ControlCommand::SwitchSession { ref session_id } = parsed {
                            let _ = attach_telegram_session(
                                app,
                                http,
                                base,
                                drafts,
                                chat_sessions,
                                question_uis,
                                next_draft_seq,
                                work_tx,
                                chat_id,
                                peer_key,
                                session_id,
                                None,
                            )
                            .await;
                            return true;
                        }
                        let formatted = format_command_reply_html(&parsed, &reply);
                        let _ =
                            send_html_reliable(http, base, app, chat_id, &formatted, None).await;
                    }
                    Err(err) => {
                        let _ = send_html_reliable(
                            http,
                            base,
                            app,
                            chat_id,
                            &format!("<b>Error:</b> {}", escape_html_text(&format!("{err:#}"))),
                            None,
                        )
                        .await;
                    }
                }
                true
            } else {
                let _ = send_html_reliable(
                    http,
                    base,
                    app,
                    chat_id,
                    &format!(
                        "Comando desconocido: <code>{}</code>\nUsa /help para ver los comandos disponibles.",
                        escape_html_text(&cmd)
                    ),
                    None,
                )
                .await;
                true
            }
        }
    }
}

fn format_help_html() -> String {
    "<b>Comandos de Kaede</b>\n\n\
     <b>Sesiones</b>\n\
     • <code>/new [id]</code> — Iniciar sesión limpia\n\
     • <code>/resume [id|n]</code> — Ver mensajes/tareas o reanudar sesión\n\
     • <code>/rewind [n]</code> — Deshacer los últimos n turnos\n\
     • <code>/rename &lt;título&gt;</code> — Renombrar sesión\n\
     • <code>/bind &lt;id&gt;</code> / <code>/unbind</code> — Fijar o desvincular chat\n\n\
     <b>Ejecución y estado</b>\n\
     • <code>/status</code> — Estado, modelo, caché y tokens\n\
     • <code>/tasks</code> — Checklist vivo, subagentes y procesos\n\
     • <code>/mode &lt;build|plan&gt;</code> — Alternar entre Build y Plan (solo lectura)\n\
     • <code>/model &lt;id&gt;</code> — Cambiar modelo activo\n\
     • <code>/reasoning [auto|max|xhigh|high|medium|low|minimal|none|detect]</code> — Reasoning global en caliente\n\
     • <code>/cwd &lt;ruta&gt;</code> — Cambiar directorio de trabajo\n\
     • <code>/route &lt;all|origin|tui|telegram|discord|whatsapp&gt;</code> — Entrega en vivo\n\
     • <code>/btw &lt;pregunta&gt;</code> — Pregunta rápida aparte\n\
     • <code>/compact</code> — Resumir turnos antiguos\n\
     • <code>/abort</code> — Detener ejecución en curso\n\n\
     <b>MCP y codebase</b>\n\
     • <code>/mcp</code> — Estado de servidores MCP y herramientas\n\
     • <code>/mcp add &lt;nombre&gt; &lt;comando&gt; [args...]</code> — Hotplug sin reiniciar\n\
     • <code>/mcp remove &lt;nombre&gt;</code> — Quitar servidor en caliente\n\
     • <code>/mcp reload [nombre]</code> — Reconectar servidor(es)\n\
     • <code>/index [ruta]</code> — Indexar workspace en el grafo de codebase"
        .to_string()
}

fn format_command_reply_html(cmd: &ControlCommand, raw_reply: &str) -> String {
    match cmd {
        ControlCommand::NewSession { .. } => {
            format!("<b>Nueva sesión iniciada</b>\n<code>{}</code>", escape_html_text(raw_reply))
        }
        ControlCommand::Rewind { .. } => {
            format!("<b>Turno revertido</b>\n{}", escape_html_text(raw_reply))
        }
        ControlCommand::SetModel { model } => {
            format!("Modelo cambiado a <code>{}</code>", escape_html_text(model))
        }
        ControlCommand::SetReasoning { .. } => format!(
            "<b>Reasoning global</b>\n<pre>{}</pre>",
            escape_html_text(raw_reply)
        ),
        ControlCommand::SetMode { mode } => {
            format!("Modo cambiado a <code>{}</code>", escape_html_text(mode.as_str()))
        }
        ControlCommand::SetCwd { cwd } => {
            format!("Directorio cambiado a <code>{}</code>", escape_html_text(cwd))
        }
        ControlCommand::RenameSession { title } => {
            format!("Título actualizado: <b>{}</b>", escape_html_text(title))
        }
        ControlCommand::Abort => "<b>Detención solicitada.</b> Puedes continuar esta sesión.".to_string(),
        ControlCommand::Compact => escape_html_text(raw_reply),
        ControlCommand::McpList => format!(
            "<b>Servidores MCP</b>\n<pre>{}</pre>",
            escape_html_text(raw_reply)
        ),
        ControlCommand::McpAdd { name, .. } => format!(
            "<b>MCP hotplug:</b> <code>{}</code>\n{}",
            escape_html_text(name),
            escape_html_text(raw_reply)
        ),
        ControlCommand::McpRemove { name, .. } => format!(
            "<b>MCP removido:</b> <code>{}</code>\n{}",
            escape_html_text(name),
            escape_html_text(raw_reply)
        ),
        ControlCommand::McpReload { name } => format!(
            "<b>MCP recargado:</b> <code>{}</code>\n{}",
            escape_html_text(if name.is_empty() { "todos" } else { name }),
            escape_html_text(raw_reply)
        ),
        ControlCommand::CodebaseIndex { .. } => format!(
            "<b>Indexado de codebase</b>\n<pre>{}</pre>",
            escape_html_text(raw_reply)
        ),
        _ => escape_html_text(raw_reply),
    }
}

async fn build_resume_summary_html(app: &DaemonApp, sid: &str, switched: bool) -> String {
    let Ok(Some(s)) = app.store.get_session(sid) else {
        return String::new();
    };
    let subs = app.list_subagents_for_session(sid).await;
    let jobs = app.list_background_tasks_for_session(sid).await;
    let active_snap = app.active_run_snapshot(sid);
    let msgs = app.store.get_messages(sid, Some(12)).unwrap_or_default();

    let heading = if switched {
        if active_snap.is_some() {
            "<b>Sesión reanudada · En ejecución</b>"
        } else {
            "<b>Sesión reanudada</b>"
        }
    } else {
        "<b>Sesión actual</b>"
    };
    let mut html = format!(
        "{heading}\n\
         <b>{}</b> · <code>{}</code>\n\
         <i>{} msgs · {} · {}</i>",
        escape_html_text(&s.title),
        escape_html_text(&s.id),
        s.message_count,
        escape_html_text(s.mode.as_str()),
        escape_html_text(&s.cwd),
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
            .map(|t| format!(" · herramienta {}", short_tool_name(t)))
            .unwrap_or_default();
        let _ = write!(
            html,
            "\n<i>Estado en vivo: activa desde {origin} · {elapsed}{tool_tag}</i>"
        );
    }

    if !s.steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(&s.steps);
        let pct = (stats.done * 100) / stats.total.max(1);
        let _ = write!(html, "\n\n<b>Tareas ({}/{} · {pct}%):</b>", stats.done, stats.total);
        let tree = kaede_core::steps::render_tree_lines(
            &s.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: true,
                show_ids: false,
                show_branch_counts: true,
                max_title_chars: 58,
                max_lines: Some(28),
                max_chars: Some(1600),
            },
        );
        if tree.collapsed_done_roots > 0 {
            let _ = write!(
                html,
                "\n<i>✓ {} tarea(s) principal(es) completada(s)</i>",
                tree.collapsed_done_roots
            );
        }
        if tree.lines.is_empty() {
            html.push_str("\n<i>Todas las tareas completadas.</i>");
        } else {
            for line in tree.lines {
                let _ = write!(html, "\n{}", escape_html_text(&line));
            }
        }
    }
    if !subs.is_empty() || !jobs.is_empty() {
        let _ = write!(
            html,
            "\n<i>Subagentes: {} · Procesos: {}</i>",
            subs.len(),
            jobs.len()
        );
    }

    let recent: Vec<_> = msgs
        .into_iter()
        .filter(|m| {
            matches!(m.role.as_str(), "user" | "assistant") && !m.content.trim().is_empty()
        })
        .collect();
    if recent.is_empty() {
        html.push_str("\n\n<i>Sin mensajes todavía. Escribe para continuar.</i>");
    } else {
        html.push_str("\n\n<b>Mensajes recientes:</b>");
        let start = recent.len().saturating_sub(4);
        for m in &recent[start..] {
            let who = if m.role == "user" { "Tú" } else { "Kaede" };
            let snippet = clip_inline_preview(&m.content, 160);
            let _ = write!(
                html,
                "\n• <b>{who}:</b> {}",
                escape_html_text(&snippet)
            );
        }
    }
    html
}

/// Sessions listed per picker page (one inline button each).
const SESSIONS_PER_PAGE: usize = 6;

/// Clamp `page` into range and return `(start, end, page, total_pages)` for the slice.
fn sessions_page_bounds(total: usize, page: usize) -> (usize, usize, usize, usize) {
    let total_pages = total.div_ceil(SESSIONS_PER_PAGE).max(1);
    let page = page.min(total_pages - 1);
    let start = page * SESSIONS_PER_PAGE;
    let end = (start + SESSIONS_PER_PAGE).min(total);
    (start, end, page, total_pages)
}

/// Build one page of the `/resume` picker: body text, inline keyboard, page index, page count.
///
/// Buttons are labelled with the session title (not the opaque id) so the picker is
/// readable on mobile; the id stays in the body for `/resume <id>` power users.
async fn build_sessions_picker(
    app: &DaemonApp,
    active_session: &str,
    show_current_context: bool,
    page: usize,
) -> Option<(String, Option<Value>, usize, usize)> {
    let list = app.store.list_sessions().ok()?;
    let active_runs = app.list_active_runs();
    let running_map: HashMap<&str, &kaede_core::protocol::ActiveRunInfo> = active_runs
        .iter()
        .map(|r| (r.session_id.as_str(), r))
        .collect();
    let total = list.len();
    let (start, end, page, total_pages) = sessions_page_bounds(total, page);

    let mut html = String::new();
    if show_current_context && !active_session.is_empty() {
        let current = build_resume_summary_html(app, active_session, false).await;
        if !current.is_empty() {
            html.push_str(&current);
            html.push_str("\n\n━━━━━━━━━━━━━━\n");
        }
    }
    if total_pages > 1 {
        let _ = writeln!(
            html,
            "<b>Sesiones disponibles</b> · página {}/{} de {total}",
            page + 1,
            total_pages
        );
    } else {
        html.push_str("<b>Sesiones disponibles</b>\n");
    }

    let mut kb_rows: Vec<Vec<Value>> = Vec::new();
    for (offset, s) in list[start..end].iter().enumerate() {
        let idx = start + offset;
        let run_info = running_map.get(s.id.as_str()).copied();
        let mark = match (s.id == active_session, run_info) {
            (true, Some(_)) => "[actual · activa] ",
            (true, None) => "[actual] ",
            (false, Some(r)) => {
                // Keep concise channel tag for live background runs.
                if r.origin_channel == ChannelKind::Telegram {
                    "[en curso] "
                } else {
                    "[en curso · otro canal] "
                }
            }
            (false, None) => "",
        };
        let tasks_tag = if s.steps.is_empty() {
            String::new()
        } else {
            let stats = kaede_core::steps::tree_stats(&s.steps);
            let pct = (stats.done * 100) / stats.total.max(1);
            format!(" · plan {}/{} ({pct}%)", stats.done, stats.total)
        };
        let run_tag = run_info
            .map(|r| format!(" · {}", format_channel_label(r.origin_channel)))
            .unwrap_or_default();
        let _ = write!(
            html,
            "\n{}. {mark}<b>{}</b> · <code>{}</code>\n   <i>{} msgs{tasks_tag}{run_tag} · {} · {}</i>",
            idx + 1,
            escape_html_text(&s.title),
            escape_html_text(&s.id),
            s.message_count,
            escape_html_text(s.mode.as_str()),
            escape_html_text(&s.cwd),
        );
        // Button label: title only (Telegram caps button text at 64 chars).
        let run_prefix = if run_info.is_some() { "[Activa] " } else { "" };
        let label = format!(
            "{}. {run_prefix}{}",
            idx + 1,
            clip_inline_preview(&s.title, 34)
        );
        kb_rows.push(vec![json!({
            "text": label,
            "callback_data": format!("resume:{}", s.id)
        })]);
    }

    if total_pages > 1 {
        let mut nav: Vec<Value> = Vec::with_capacity(2);
        if page > 0 {
            nav.push(json!({
                "text": "◀ Anteriores",
                "callback_data": format!("resume_page:{}", page - 1)
            }));
        }
        if page + 1 < total_pages {
            nav.push(json!({
                "text": "Siguientes ▶",
                "callback_data": format!("resume_page:{}", page + 1)
            }));
        }
        if !nav.is_empty() {
            kb_rows.push(nav);
        }
    }

    html.push_str("\n\nUso: toca un botón o envía <code>/resume &lt;id|número&gt;</code>.");
    let markup = if kb_rows.is_empty() {
        None
    } else {
        Some(json!({ "inline_keyboard": kb_rows }))
    };
    Some((html, markup, page, total_pages))
}

async fn send_sessions_picker(
    app: &DaemonApp,
    http: &Client,
    base: &str,
    chat_id: i64,
    active_session: &str,
    show_current_context: bool,
) {
    if let Some((html, markup, _, _)) =
        build_sessions_picker(app, active_session, show_current_context, 0).await
    {
        let _ = send_html_reliable(http, base, app, chat_id, &html, markup).await;
    }
}

const TG_QUESTION_MAX_UTF16: usize = 3800;

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Split raw text into chunks whose HTML-escaped UTF-16 length stays within `max_utf16`.
/// Prefers line boundaries, then whitespace, then char boundaries so no text is dropped.
fn split_escaped_utf16_chunks(text: &str, max_utf16: usize) -> Vec<String> {
    let budget = max_utf16.max(64);
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;

    for raw_line in text.split('\n') {
        let escaped_line = escape_html_text(raw_line);
        let line_len = utf16_len(&escaped_line);
        let sep_len = usize::from(!cur.is_empty());

        if cur_len + sep_len + line_len <= budget {
            if !cur.is_empty() {
                cur.push('\n');
                cur_len += 1;
            }
            cur.push_str(&escaped_line);
            cur_len += line_len;
            continue;
        }

        if !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur_len = 0;
        }

        if line_len <= budget {
            cur.push_str(&escaped_line);
            cur_len = line_len;
            continue;
        }

        // Single line exceeds the budget: split the raw line safely before escaping.
        let mut rest = raw_line;
        while !rest.is_empty() {
            let mut piece_raw = String::new();
            let mut piece_esc_len = 0usize;
            let mut last_space_byte: Option<usize> = None;
            let mut consumed = 0usize;
            for (idx, ch) in rest.char_indices() {
                let esc = match ch {
                    '&' => "&amp;",
                    '<' => "&lt;",
                    '>' => "&gt;",
                    _ => "",
                };
                let add_len = if esc.is_empty() { ch.len_utf16() } else { esc.len() };
                if piece_esc_len + add_len > budget && !piece_raw.is_empty() {
                    break;
                }
                if ch.is_whitespace() {
                    last_space_byte = Some(idx);
                }
                piece_raw.push(ch);
                piece_esc_len += add_len;
                consumed = idx + ch.len_utf8();
            }
            let cut = if consumed < rest.len() {
                last_space_byte.filter(|&b| b > 0).unwrap_or(consumed)
            } else {
                consumed
            };
            let segment = rest[..cut].trim_end();
            if !segment.is_empty() {
                chunks.push(escape_html_text(segment));
            }
            rest = rest[cut..].trim_start();
        }
    }

    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn build_question_markup(ui: &QuestionUi) -> (Option<Value>, &'static str) {
    let q = &ui.question;
    let multi_mode = q.questions.len() > 1 || q.questions.iter().any(|it| it.is_multi_select);
    let total_opts: usize = q.questions.iter().map(|it| it.options.len()).sum();

    if !multi_mode && q.questions.len() == 1 && q.questions[0].options.len() <= 8 {
        let rows: Vec<Value> = q.questions[0]
            .options
            .iter()
            .enumerate()
            .map(|(oi, opt)| {
                let clipped: String = opt.chars().take(46).collect();
                json!([{
                    "text": format!("{} · {}", oi + 1, clipped),
                    "callback_data": format!("q:{}:0:{}", q.id, oi)
                }])
            })
            .collect();
        return (
            Some(json!({ "inline_keyboard": rows })),
            "Toca una opción o escribe tu respuesta libre.",
        );
    }

    if total_opts > 0 && total_opts <= 60 {
        let pack_two = total_opts > 20;
        let max_label = if pack_two { 22 } else { 38 };
        let mut rows: Vec<Value> = Vec::new();
        for (qi, item) in q.questions.iter().enumerate() {
            let mut row: Vec<Value> = Vec::new();
            for (oi, opt) in item.options.iter().enumerate() {
                let selected = ui.selections.get(qi).is_some_and(|v| v.contains(&oi));
                let prefix = if q.questions.len() > 1 {
                    format!("P{}.{} ", qi + 1, oi + 1)
                } else {
                    format!("{}. ", oi + 1)
                };
                let check = if selected { "[x] " } else { "" };
                let clipped: String = opt.chars().take(max_label).collect();
                row.push(json!({
                    "text": format!("{check}{prefix}{clipped}"),
                    "callback_data": format!("qt:{}:{qi}:{oi}", q.id)
                }));
                if !pack_two || row.len() == 2 {
                    rows.push(Value::Array(std::mem::take(&mut row)));
                }
            }
            if !row.is_empty() {
                rows.push(Value::Array(row));
            }
        }
        rows.push(json!([{
            "text": "Confirmar respuestas",
            "callback_data": format!("qs:{}", q.id)
        }]));
        return (
            Some(json!({ "inline_keyboard": rows })),
            "Toca tus opciones y luego Confirmar respuestas, o escribe los números (ej: 1 2) o texto libre.",
        );
    }

    (
        None,
        "Responde con el número (ej: 1 o 1 2) o escribe una respuesta libre.",
    )
}

/// Render a `PendingQuestion` into one or more valid HTML messages guaranteed
/// to stay below Telegram's 4096 UTF-16 code unit limit, returning the optional
/// inline keyboard for the final message.
fn render_question_messages(ui: &QuestionUi) -> (Vec<String>, Option<Value>) {
    let q = &ui.question;
    let (markup, hint) = build_question_markup(ui);
    let hint_html = format!("<i>{hint}</i>");
    let body_budget = TG_QUESTION_MAX_UTF16.saturating_sub(utf16_len(&hint_html) + 8);

    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::from("<b>Pregunta pendiente del agente</b>");

    if let Some(ref ctx) = q.context
        && !ctx.trim().is_empty()
    {
        let first_avail = body_budget.saturating_sub(utf16_len(&cur) + 32);
        let escaped_full = escape_html_text(ctx.trim());
        if utf16_len(&escaped_full) <= first_avail {
            let _ = write!(cur, "\n\n<blockquote>{escaped_full}</blockquote>");
        } else {
            let ctx_parts = split_escaped_utf16_chunks(ctx.trim(), TG_QUESTION_MAX_UTF16.saturating_sub(64));
            for (idx, part) in ctx_parts.into_iter().enumerate() {
                if idx == 0 {
                    let header = "<b>Pregunta pendiente del agente</b>";
                    let candidate = format!("{header}\n\n<blockquote>{part}</blockquote>");
                    if utf16_len(&candidate) <= TG_QUESTION_MAX_UTF16 {
                        chunks.push(candidate);
                    } else {
                        chunks.push(header.to_string());
                        chunks.push(format!("<blockquote>{part}</blockquote>"));
                    }
                } else {
                    let header = "<b>Contexto (cont.)</b>";
                    let candidate = format!("{header}\n\n<blockquote>{part}</blockquote>");
                    if utf16_len(&candidate) <= TG_QUESTION_MAX_UTF16 {
                        chunks.push(candidate);
                    } else {
                        chunks.push(format!("<blockquote>{part}</blockquote>"));
                    }
                }
            }
            cur.clear();
        }
    }

    for (qi, item) in q.questions.iter().enumerate() {
        let heading = if q.questions.len() > 1 {
            format!("<b>{}. {}</b>", qi + 1, escape_html_text(&item.question))
        } else {
            format!("<b>{}</b>", escape_html_text(&item.question))
        };
        let opt_lines: Vec<String> = item
            .options
            .iter()
            .enumerate()
            .map(|(oi, opt)| {
                let selected = ui.selections.get(qi).is_some_and(|v| v.contains(&oi));
                let mark = if selected { "[x] " } else { "" };
                format!("  <code>{mark}[{}]</code> {}", oi + 1, escape_html_text(opt))
            })
            .collect();
        let qblock = if opt_lines.is_empty() {
            heading.clone()
        } else {
            format!("{heading}\n{}", opt_lines.join("\n"))
        };

        let sep = if cur.is_empty() { 0 } else { 2 };
        if utf16_len(&cur) + sep + utf16_len(&qblock) <= body_budget {
            if !cur.is_empty() {
                cur.push_str("\n\n");
            }
            cur.push_str(&qblock);
            continue;
        }

        if !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
        }

        if utf16_len(&qblock) <= body_budget {
            cur = qblock;
            continue;
        }

        // Single question block itself exceeds the budget: split options across chunks.
        let cont_heading = if q.questions.len() > 1 {
            format!("<b>{}. {} (cont.)</b>", qi + 1, escape_html_text(&item.question))
        } else {
            format!("<b>{} (cont.)</b>", escape_html_text(&item.question))
        };
        let mut part = if utf16_len(&heading) <= body_budget {
            heading.clone()
        } else {
            let h_parts = split_escaped_utf16_chunks(&item.question, body_budget.saturating_sub(16));
            for hp in h_parts.iter().take(h_parts.len().saturating_sub(1)) {
                chunks.push(format!("<b>{hp}</b>"));
            }
            h_parts
                .last()
                .map(|last| format!("<b>{last}</b>"))
                .unwrap_or_default()
        };

        for opt_line in opt_lines {
            if utf16_len(&part) + 1 + utf16_len(&opt_line) <= body_budget {
                if !part.is_empty() {
                    part.push('\n');
                }
                part.push_str(&opt_line);
                continue;
            }
            if !part.is_empty() {
                chunks.push(std::mem::take(&mut part));
            }
            if utf16_len(&cont_heading) + 1 + utf16_len(&opt_line) <= body_budget {
                part = format!("{cont_heading}\n{opt_line}");
            } else {
                part = opt_line;
            }
        }
        cur = part;
    }

    if cur.is_empty() {
        cur = hint_html;
    } else if utf16_len(&cur) + 2 + utf16_len(&hint_html) <= TG_QUESTION_MAX_UTF16 {
        cur.push_str("\n\n");
        cur.push_str(&hint_html);
    } else {
        chunks.push(cur);
        cur = hint_html;
    }
    chunks.push(cur);

    (chunks, markup)
}

#[cfg(test)]
fn render_question_html_and_markup(ui: &QuestionUi) -> (String, Option<Value>) {
    let (mut chunks, markup) = render_question_messages(ui);
    let last = chunks.pop().unwrap_or_default();
    (last, markup)
}

#[derive(Debug)]
enum QuestionSendOutcome {
    Delivered(i64),
    DeferredCooldown(Duration),
    Failed(String),
}

async fn send_question_prompt(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    chat_id: i64,
    q: &PendingQuestion,
    question_uis: &Arc<Mutex<HashMap<String, QuestionUi>>>,
) -> QuestionSendOutcome {
    if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
        return QuestionSendOutcome::DeferredCooldown(rem);
    }

    let ui = QuestionUi {
        question: q.clone(),
        selections: vec![Vec::new(); q.questions.len()],
    };
    let (chunks, markup) = render_question_messages(&ui);
    let Some((last_html, lead_chunks)) = chunks.split_last() else {
        return QuestionSendOutcome::Failed("rendered question was empty".to_string());
    };

    question_uis.lock().await.insert(q.id.clone(), ui);

    for (idx, chunk) in lead_chunks.iter().enumerate() {
        match send_html(http, base, chat_id, chunk).await {
            Ok(mid) => note_tg_last_msg(&app.store, chat_id, mid),
            Err(err) => {
                if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                    persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
                    if idx == 0 {
                        return QuestionSendOutcome::DeferredCooldown(rem);
                    }
                    persist_tg_outbox(&app.store, chat_id, chunk);
                    for rest in &lead_chunks[idx + 1..] {
                        persist_tg_outbox(&app.store, chat_id, rest);
                    }
                    return QuestionSendOutcome::DeferredCooldown(rem);
                }
                tracing::warn!(
                    chat_id,
                    question_id = %q.id,
                    chunk = idx + 1,
                    total = chunks.len(),
                    error = %err,
                    "Telegram question context chunk failed"
                );
            }
        }
    }

    let send_res = send_html_with_markup(http, base, chat_id, last_html, markup.clone()).await;
    match send_res {
        Ok(mid) => {
            note_tg_last_msg(&app.store, chat_id, mid);
            QuestionSendOutcome::Delivered(mid)
        }
        Err(err) => {
            if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
                return QuestionSendOutcome::DeferredCooldown(rem);
            }
            let err_str = err.to_string();
            let too_long = err_str.to_lowercase().contains("message is too long");
            // Retry without inline keyboard if Bot API rejected the markup.
            if markup.is_some() && err_str.contains("(400 Bad Request)") && !too_long {
                tracing::warn!(
                    chat_id,
                    question_id = %q.id,
                    error = %err,
                    "Telegram rejected question inline keyboard; retrying without markup"
                );
                if let Ok(mid) = send_html(http, base, chat_id, last_html).await {
                    note_tg_last_msg(&app.store, chat_id, mid);
                    return QuestionSendOutcome::Delivered(mid);
                }
            }
            // Belt-and-suspenders plain-text split if Telegram still reports message is too long.
            if too_long {
                tracing::warn!(
                    chat_id,
                    question_id = %q.id,
                    error = %err,
                    "Telegram reported question message too long; splitting as plain text"
                );
                let plain = strip_tags(last_html);
                let plain_chunks = split_html_lines_chunks(&plain, 3500);
                let mut last_mid: Option<i64> = None;
                for pc in plain_chunks {
                    match send_message(http, base, chat_id, &pc, None).await {
                        Ok(mid) => {
                            note_tg_last_msg(&app.store, chat_id, mid);
                            last_mid = Some(mid);
                        }
                        Err(e2) => {
                            if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                                persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
                                return QuestionSendOutcome::DeferredCooldown(rem);
                            }
                            return QuestionSendOutcome::Failed(e2.to_string());
                        }
                    }
                }
                if let Some(mid) = last_mid {
                    return QuestionSendOutcome::Delivered(mid);
                }
            }
            QuestionSendOutcome::Failed(err_str)
        }
    }
}

fn is_allowed_telegram(app: &DaemonApp, user_id: i64, chat_id: i64) -> bool {
    let tg = &app.cfg.channels.telegram;
    if tg.allowed_users.is_empty() && tg.allowed_chats.is_empty() {
        return false;
    }
    tg.allowed_users.contains(&user_id) || tg.allowed_chats.contains(&chat_id)
}

fn resolve_bound_tg_chats(app: &DaemonApp, session_id: &str) -> Vec<i64> {
    resolve_bound_peers(app, ChannelKind::Telegram, session_id)
        .into_iter()
        .filter_map(|p| p.parse::<i64>().ok())
        .collect()
}

/// One session row inside the unified Telegram panel.
#[derive(Clone, Debug)]
struct PanelSession {
    session_id: String,
    title: String,
    running: bool,
    background: bool,
    done: usize,
    total: usize,
    active_step: Option<String>,
    pending_result: bool,
}

/// Collect every session that deserves a button in the unified panel:
/// live runs (foreground or background) plus sessions with an unread result.
async fn collect_panel_sessions(
    app: &DaemonApp,
    chat_id: i64,
    active_session: &str,
) -> Vec<PanelSession> {
    let mut rows: Vec<PanelSession> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for run in app.list_active_runs() {
        seen.insert(run.session_id.clone());
        rows.push(PanelSession {
            session_id: run.session_id.clone(),
            title: run.title.clone(),
            running: true,
            background: run.session_id != active_session,
            done: run.done_steps,
            total: run.total_steps,
            active_step: run.active_step_title.clone(),
            pending_result: false,
        });
    }

    for res in pending_results(&app.store, chat_id) {
        let sid = res
            .get("session_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if sid.is_empty() {
            continue;
        }
        if let Some(row) = rows.iter_mut().find(|r| r.session_id == sid) {
            row.pending_result = true;
            continue;
        }
        if !seen.insert(sid.clone()) {
            continue;
        }
        let title = res
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("Sesión")
            .to_string();
        let (done, total) = app
            .store
            .get_session(&sid)
            .ok()
            .flatten()
            .map(|s| {
                let st = kaede_core::steps::tree_stats(&s.steps);
                (st.done, st.total)
            })
            .unwrap_or((0, 0));
        rows.push(PanelSession {
            session_id: sid,
            title,
            running: false,
            background: true,
            done,
            total,
            active_step: None,
            pending_result: true,
        });
    }

    // Keep the active session first so its button is always the top row.
    rows.sort_by_key(|r| (r.session_id != active_session, !r.running, r.session_id.clone()));
    rows
}

/// Inline keyboard for the unified panel: one switch button per session plus a
/// persistent «Ver resultado» button for every session with an unread result.
fn panel_markup(rows: &[PanelSession], active_session: &str) -> Option<Value> {
    let mut kb: Vec<Vec<Value>> = Vec::new();
    for r in rows {
        let is_active = r.session_id == active_session;
        let prefix = if is_active {
            "● "
        } else if r.running {
            "◐ "
        } else {
            ""
        };
        let label = format!("{prefix}{}", clip_inline_preview(&r.title, 34));
        kb.push(vec![json!({
            "text": label,
            "callback_data": format!("resume:{}", r.session_id)
        })]);
    }
    for r in rows.iter().filter(|r| r.pending_result) {
        kb.push(vec![json!({
            "text": format!("↻ Ver resultado · {}", clip_inline_preview(&r.title, 26)),
            "callback_data": format!("result:{}", r.session_id)
        })]);
    }
    (!kb.is_empty()).then(|| json!({ "inline_keyboard": kb }))
}

/// Render the unified panel body: live progress of the focused session plus a
/// compact list of the other sessions that have buttons.
fn render_panel_html(
    rows: &[PanelSession],
    active_session: &str,
    focused_preview: Option<&str>,
) -> String {
    let mut html = String::new();
    if let Some(preview) = focused_preview {
        html.push_str(preview);
    } else if let Some(cur) = rows.iter().find(|r| r.session_id == active_session) {
        let _ = write!(
            html,
            "<b>{}</b>\n<code>{}</code>",
            escape_html_text(&clip_inline_preview(&cur.title, 48)),
            escape_html_text(&cur.session_id)
        );
        if cur.total > 0 {
            let pct = (cur.done * 100) / cur.total.max(1);
            let _ = write!(html, "\n<i>Plan {}/{} ({pct}%)</i>", cur.done, cur.total);
        }
    }

    let others: Vec<&PanelSession> = rows
        .iter()
        .filter(|r| r.session_id != active_session)
        .collect();
    if !others.is_empty() {
        if !html.is_empty() {
            html.push_str("\n\n");
        }
        html.push_str("<b>Sesiones</b>");
        for r in others {
            let state = if r.running {
                if r.total > 0 {
                    let pct = (r.done * 100) / r.total.max(1);
                    format!("en curso · {}/{} ({pct}%)", r.done, r.total)
                } else {
                    "en curso".to_string()
                }
            } else if r.pending_result {
                "resultado listo".to_string()
            } else {
                "inactiva".to_string()
            };
            let _ = write!(
                html,
                "\n• <b>{}</b> · <i>{state}</i>",
                escape_html_text(&clip_inline_preview(&r.title, 40))
            );
        }
    }
    html
}

fn draft_from_active_run(
    session_id: &str,
    title: &str,
    steps: Vec<StepItem>,
    chat_id: i64,
    draft_id: i64,
    snap: ActiveRunSnapshot,
    allow_native_draft: bool,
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
        chat_id,
        draft_id,
        message_id: None,
        allow_native_draft,
        has_pushed_once: false,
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

fn render_background_preview(draft: &ActiveDraft) -> String {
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
            format!("En ejecución · {}", short_tool_name(tool))
        }
    } else if !draft.buf.trim().is_empty() {
        "Escribiendo respuesta en segundo plano".to_string()
    } else {
        "Trabajando en segundo plano".to_string()
    };
    format!(
        "<b>En segundo plano · {}</b>\n<code>{}</code> · <i>{}</i>\n<i>{}</i>",
        escape_html_text(&clip_inline_preview(&draft.title, 48)),
        escape_html_text(&draft.session_id),
        elapsed,
        escape_html_text(&progress),
    )
}

/// Construye el borrador animado de progreso sin emojis ni spinner, manteniendo el comando al final hasta el siguiente.
fn render_preview(draft: &ActiveDraft) -> String {
    if draft.background {
        return render_background_preview(draft);
    }
    let badge = draft
        .step_badge()
        .map(|b| format!(" · {b}"))
        .unwrap_or_default();
    let elapsed = format_elapsed(draft.started.elapsed());

    if !draft.buf.trim().is_empty() {
        let status = match &draft.activity {
            Activity::Tool { name, .. } => {
                format!("usando {}{badge} · {elapsed}", short_tool_name(name))
            }
            _ => format!("Escribiendo{badge} · {elapsed}"),
        };
        let body = tail_chars(&draft.buf, 3300);
        let body = ensure_closed_code_fences(&body);
        let body = to_telegram_html(&body);
        return format!("<i>{}</i>\n\n{}", escape_html_text(&status), body);
    }

    let mut html = match &draft.activity {
        Activity::Tool { name, .. } => {
            let verb = tool_action_verb(name);
            let short = short_tool_name(name);
            format!(
                "<b>{verb}</b> <code>{}</code>{badge} · <i>{elapsed}</i>",
                escape_html_text(&short)
            )
        }
        Activity::Thinking => {
            let raw_verb = THINKING_VERBS[(draft.tick / 2) % THINKING_VERBS.len()];
            let mut chars = raw_verb.chars();
            let title = match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => "Analizando".to_string(),
            };
            format!("<b>{title}</b>{badge} · <i>{elapsed}</i>")
        }
        Activity::Writing => format!("<b>Redactando</b>{badge} · <i>{elapsed}</i>"),
    };

    if let Some(ref note) = draft.retry_note {
        let label = draft.status_title.as_deref().unwrap_or("Estado");
        let _ = write!(
            html,
            "\n\n<b>{label}</b>\n<blockquote><i>{}</i></blockquote>",
            escape_html_text(&clip_inline_preview(note, 160))
        );
    }

    if let Some(ref live_note) = draft.live_note
        && !live_note.trim().is_empty()
    {
        let _ = write!(
            html,
            "\n\n<b>En curso</b>\n<blockquote><i>{}</i></blockquote>",
            escape_html_text(&clip_inline_preview(live_note, 240))
        );
    }

    if !draft.steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(&draft.steps);
        let done = stats.done;
        let total = stats.total;
        let pct = (done * 100) / total.max(1);
        let remaining = total.saturating_sub(done);
        let tree = kaede_core::steps::render_tree_lines(
            &draft.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: true,
                show_ids: false,
                show_branch_counts: true,
                max_title_chars: 56,
                max_lines: Some(36),
                max_chars: Some(2100),
            },
        );
        let breakdown = if stats.subtask_total > 0 {
            format!(
                " ({}/{} principales · {}/{} subtareas)",
                stats.root_done, stats.root_total, stats.subtask_done, stats.subtask_total
            )
        } else {
            String::new()
        };
        let meta = if remaining == 0 {
            format!("Etapas completadas{breakdown}")
        } else {
            format!("{done} completadas · {remaining} pendientes{breakdown}")
        };
        let mut block_lines = Vec::new();
        if tree.collapsed_done_roots > 0 && remaining > 0 {
            block_lines.push(format!(
                "<i>✓ {} tarea(s) principal(es) completada(s)</i>",
                tree.collapsed_done_roots
            ));
        }
        if tree.lines.is_empty() {
            if let Some(last) = draft.steps.last() {
                block_lines.push(format!(
                    "<b>{}</b>",
                    escape_html_text(&clip_inline_preview(&last.title, 76))
                ));
            }
        } else {
            for line in &tree.lines {
                let escaped = escape_html_text(line);
                if line.contains(" ◐ ") {
                    block_lines.push(format!("<b>{escaped}</b>"));
                } else {
                    block_lines.push(escaped);
                }
            }
        }
        block_lines.push(format!("<i>{}</i>", escape_html_text(&meta)));
        let _ = write!(
            html,
            "\n\n<b>Plan · {done}/{total} ({pct}%)</b>\n<blockquote>{}</blockquote>",
            block_lines.join("\n")
        );
    }

    if !draft.recent_actions.is_empty() {
        let recent: Vec<String> = draft
            .recent_actions
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|(k, c)| if *c > 1 { format!("{k} ×{c}") } else { k.clone() })
            .collect();
        let _ = write!(
            html,
            "\n\n<b>Actividad · {} llamadas</b>\n<blockquote>{}</blockquote>",
            draft.tool_count,
            escape_html_text(&recent.join(" · "))
        );
    }

    if let Some(ref tool_name) = draft.last_tool_name {
        let short = short_tool_name(tool_name);
        let timing = match &draft.activity {
            Activity::Tool { started, .. } if draft.last_tool_running => {
                format!(" ({})", format_elapsed(started.elapsed()))
            }
            _ => String::new(),
        };
        let label = if draft.last_tool_running {
            format!("En ejecución · <code>{}</code>{timing}", escape_html_text(&short))
        } else {
            format!("Último comando · <code>{}</code>", escape_html_text(&short))
        };
        let body = draft
            .last_tool_command
            .as_deref()
            .map(|c| clip_inline_preview(c, 88))
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| short.clone());
        let _ = write!(
            html,
            "\n\n<b>{label}</b>\n<blockquote><code>{}</code></blockquote>",
            escape_html_text(&body)
        );
    }

    html
}

fn format_error_card_html(draft: Option<&ActiveDraft>, error: &str) -> String {
    let err_preview = clip_inline_preview(error, 380);
    let mut header = "<b>Error de proveedor</b>".to_string();
    let mut footer = "<i>Envía <code>continúa</code> para reanudar.</i>".to_string();
    if let Some(d) = draft {
        let elapsed = format_elapsed(d.started.elapsed());
        header = format!("<b>Error de proveedor</b> · <i>{elapsed}</i>");
        if d.tool_count > 0 {
            footer = format!(
                "<i>Progreso previo: {} acciones. Envía <code>continúa</code> para retomar.</i>",
                d.tool_count
            );
        }
    }
    format!(
        "{header}\n\n<blockquote><code>{}</code></blockquote>\n\n{footer}",
        escape_html_text(&err_preview)
    )
}

fn escape_html_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn split_html_lines_chunks(html: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for line in html.lines() {
        let need = line.chars().count() + usize::from(!cur.is_empty());
        if !cur.is_empty() && cur.chars().count() + need > max_chars {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn tail_chars(text: &str, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max {
        return text.to_string();
    }
    let mut s: String = chars[chars.len() - max..].iter().collect();
    // Cortar en el primer salto de linea evita empezar a media palabra.
    if let Some(pos) = s.find('\n') {
        s = s[pos + 1..].to_string();
    }
    s.insert_str(0, "…\n");
    s
}

/// Send HTML (with optional inline keyboard) immediately, OR persist to `tg_outbox` on
/// cooldown/transient failure without blocking the outbound worker or command loop.
async fn send_html_reliable(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    chat_id: i64,
    html: &str,
    reply_markup: Option<Value>,
) -> anyhow::Result<bool> {
    if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
        persist_tg_outbox(&app.store, chat_id, html);
        tracing::info!(
            chat_id,
            cooldown_secs = rem.as_secs(),
            "Telegram 429 cooldown active; queued message in tg_outbox"
        );
        return Ok(false);
    }

    let res = if reply_markup.is_some() {
        send_html_with_markup(http, base, chat_id, html, reply_markup).await
    } else {
        send_html(http, base, chat_id, html).await
    };
    match res {
        Ok(mid) => {
            note_tg_last_msg(&app.store, chat_id, mid);
            Ok(true)
        }
        Err(err) => {
            if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
            }
            let msg = err.to_string();
            let permanent_client_error =
                (msg.contains("(400 Bad Request)") && !is_entity_error(&err))
                    || msg.contains("(403 Forbidden)");
            if permanent_client_error {
                tracing::error!(chat_id, error = %err, "Telegram rejected message permanently");
                return Err(err);
            }
            persist_tg_outbox(&app.store, chat_id, html);
            tracing::warn!(chat_id, error = %err, "Telegram send failed; queued message in tg_outbox");
            Ok(false)
        }
    }
}

async fn deliver_final_text(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    chat_id: i64,
    draft_msg_id: Option<i64>,
    text: &str,
) {
    let chunks = split_markdown_chunks(text, CHUNK_CHARS);
    const MAX_SHORT_COOLDOWN_WAIT: Duration = Duration::from_secs(6);

    // Avoid stalling the outbound worker during long 429 bans: wait briefly only for <= 6s
    // cooldowns, otherwise persist all chunks into tg_outbox immediately in order.
    if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
        if rem <= MAX_SHORT_COOLDOWN_WAIT {
            tracing::info!(
                chat_id,
                wait_secs = rem.as_secs(),
                "Telegram: waiting short 429 cooldown before final delivery"
            );
            tokio::time::sleep(rem + Duration::from_millis(100)).await;
        } else {
            for chunk in &chunks {
                persist_tg_outbox(&app.store, chat_id, &to_telegram_html(chunk));
            }
            tracing::warn!(
                chat_id,
                chunks = chunks.len(),
                cooldown_secs = rem.as_secs(),
                "Telegram long 429 cooldown active; queued final response chunks to tg_outbox without blocking"
            );
            return;
        }
    }

    for (idx, chunk) in chunks.iter().enumerate() {
        let html = to_telegram_html(chunk);
        if idx == 0
            && let Some(mid) = draft_msg_id
            && edit_html(http, base, chat_id, mid, &html).await.is_ok()
        {
            continue;
        }
        match send_html(http, base, chat_id, &html).await {
            Ok(mid) => note_tg_last_msg(&app.store, chat_id, mid),
            Err(err) => {
                if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                    persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
                    if rem <= MAX_SHORT_COOLDOWN_WAIT {
                        tokio::time::sleep(rem + Duration::from_millis(100)).await;
                        if let Ok(mid) = send_html(http, base, chat_id, &html).await {
                            note_tg_last_msg(&app.store, chat_id, mid);
                            continue;
                        }
                    }
                }
                // Queue current chunk AND every trailing chunk in exact order.
                persist_tg_outbox(&app.store, chat_id, &html);
                for rest in &chunks[idx + 1..] {
                    persist_tg_outbox(&app.store, chat_id, &to_telegram_html(rest));
                }
                tracing::warn!(
                    chat_id,
                    queued = chunks.len() - idx,
                    error = %err,
                    "Telegram send_html failed; queued remaining final chunks in tg_outbox"
                );
                break;
            }
        }
    }
}

/// Envia un mensaje con formato HTML.
///
/// Si la Bot API rechaza las entidades (400 "can't parse entities"), reintenta
/// como texto plano quitando las etiquetas: es preferible perder el formato a
/// perder la respuesta entera.
async fn send_or_edit_html_markup(
    http: &Client,
    base: &str,
    method: &str,
    chat_id: i64,
    message_id: Option<i64>,
    html: &str,
    reply_markup: Option<Value>,
) -> anyhow::Result<i64> {
    tg_cooldown_guard(chat_id)?;
    let build_body = |text: String, html_mode: bool| {
        let mut p = json!({
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": true
        });
        if let Some(mid) = message_id {
            p["message_id"] = json!(mid);
        }
        if html_mode {
            p["parse_mode"] = json!("HTML");
        }
        if let Some(ref rm) = reply_markup {
            p["reply_markup"] = rm.clone();
        } else if message_id.is_some() {
            p["reply_markup"] = json!({ "inline_keyboard": [] });
        }
        p
    };

    let payload = build_body(html.to_string(), true);
    let resp = http.post(format!("{base}/{method}")).json(&payload).send().await?;
    let status = resp.status();
    let val: Value = resp.json().await?;
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        if status.as_u16() == 429 {
            record_tg_rate_limit(chat_id, &val);
        }
        let desc = val.to_string();
        if desc.contains("can't parse") || desc.contains("Unsupported start tag") {
            let fallback = build_body(strip_tags(html), false);
            let r2 = http.post(format!("{base}/{method}")).json(&fallback).send().await?;
            let s2 = r2.status();
            let v2: Value = r2.json().await.unwrap_or(Value::Null);
            if !s2.is_success() || v2.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                if s2.as_u16() == 429 {
                    record_tg_rate_limit(chat_id, &v2);
                }
                anyhow::bail!("Telegram {method} plain fallback failed ({s2}): {v2}");
            }
            return Ok(v2.pointer("/result/message_id").and_then(|v| v.as_i64()).unwrap_or(0));
        }
        anyhow::bail!("Telegram {method} failed ({status}): {desc}");
    }
    Ok(val.pointer("/result/message_id").and_then(|v| v.as_i64()).unwrap_or(0))
}

async fn send_html_with_markup(
    http: &Client,
    base: &str,
    chat_id: i64,
    html: &str,
    reply_markup: Option<Value>,
) -> anyhow::Result<i64> {
    send_or_edit_html_markup(http, base, "sendMessage", chat_id, None, html, reply_markup).await
}

async fn edit_html_with_markup(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    html: &str,
    reply_markup: Option<Value>,
) -> anyhow::Result<()> {
    let _ = send_or_edit_html_markup(
        http,
        base,
        "editMessageText",
        chat_id,
        Some(message_id),
        html,
        reply_markup,
    )
    .await?;
    Ok(())
}

async fn answer_callback(http: &Client, base: &str, id: &str, text: &str) -> anyhow::Result<()> {
    let mut payload = json!({ "callback_query_id": id });
    if !text.is_empty() {
        payload["text"] = json!(text);
    }
    let _ = http
        .post(format!("{base}/answerCallbackQuery"))
        .json(&payload)
        .send()
        .await?;
    Ok(())
}

async fn send_html(http: &Client, base: &str, chat_id: i64, html: &str) -> anyhow::Result<i64> {
    match send_message(http, base, chat_id, html, Some("HTML")).await {
        Ok(mid) => Ok(mid),
        Err(err) if is_entity_error(&err) => {
            tracing::warn!(chat_id, "HTML rechazado por la Bot API, reintentando en plano");
            send_message(http, base, chat_id, &strip_tags(html), None).await
        }
        Err(err) => Err(err),
    }
}

async fn edit_html(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    html: &str,
) -> anyhow::Result<()> {
    match edit_message(http, base, chat_id, message_id, html, Some("HTML")).await {
        Ok(()) => Ok(()),
        Err(err) if is_entity_error(&err) => {
            edit_message(http, base, chat_id, message_id, &strip_tags(html), None).await
        }
        Err(err) => Err(err),
    }
}

/// Detecta el rechazo de entidades de la Bot API.
///
/// El codigo HTTP es 400 y el cuerpo trae "can't parse entities"; se comprueban
/// ambos porque un 400 por otra causa no debe degradar el formato.
fn is_entity_error(err: &anyhow::Error) -> bool {
    let msg = err.to_string();
    msg.contains("can't parse entities")
        || msg.contains("can't find end tag")
        || msg.contains("Unsupported start tag")
        || msg.contains("can't parse")
}

/// Quita las etiquetas HTML para el reintento en plano.
fn strip_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

async fn send_message(
    http: &Client,
    base: &str,
    chat_id: i64,
    text: &str,
    parse_mode: Option<&str>,
) -> anyhow::Result<i64> {
    tg_cooldown_guard(chat_id)?;
    let mut payload = json!({
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": true
    });
    if let Some(mode) = parse_mode {
        payload["parse_mode"] = json!(mode);
    }
    let resp = http
        .post(format!("{base}/sendMessage"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await?;
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        if status.as_u16() == 429 {
            record_tg_rate_limit(chat_id, &val);
        }
        anyhow::bail!("Telegram sendMessage failed ({status}): {val}");
    }
    let mid = val.pointer("/result/message_id").and_then(|v| v.as_i64()).unwrap_or(0);
    tracing::info!(chat_id, message_id = mid, "Telegram message delivered");
    Ok(mid)
}

/// Best-effort removal of a superseded panel message. Failures are ignored:
/// the caller already dropped the id and will post a fresh card.
async fn delete_message(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
) -> anyhow::Result<()> {
    let payload = json!({
        "chat_id": chat_id,
        "message_id": message_id,
    });
    let resp = http
        .post(format!("{base}/deleteMessage"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        tracing::debug!(chat_id, message_id, %val, "Telegram deleteMessage skipped");
    }
    Ok(())
}

enum DraftError {
    Unsupported { permanent_global: bool, reason: String },
    Transient(anyhow::Error),
}

/// Snapshot of the focused draft for one chat, taken under the drafts lock.
struct FocusedDraft {
    session_id: String,
    message_id: Option<i64>,
    draft_id: i64,
    allow_native: bool,
    preview: String,
}

/// Refresh the single unified panel message of `chat_id`: live progress of the
/// focused session plus one switch button per session and a persistent
/// «Ver resultado» button for every unread background result.
async fn push_chat_panel(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    drafts: &TgDraftMap,
    chat_sessions: &Arc<Mutex<HashMap<i64, String>>>,
    chat_id: i64,
) {
    if tg_chat_cooldown_remaining(chat_id).is_some() {
        return;
    }

    let focused: Option<FocusedDraft> = {
        let mut guard = drafts.lock().await;
        let mut candidates: Vec<(String, Instant)> = Vec::new();
        for ((rid, cid), d) in guard.iter() {
            if *cid == chat_id {
                candidates.push((rid.clone(), d.last_edit));
            }
        }
        // Prefer a foreground draft; otherwise the most recently edited one.
        let fg: Vec<&(String, Instant)> = candidates
            .iter()
            .filter(|(rid, _)| {
                guard
                    .get(&(rid.clone(), chat_id))
                    .is_some_and(|d| !d.background)
            })
            .collect();
        let chosen = fg
            .iter()
            .max_by_key(|(_, t)| *t)
            .copied()
            .or_else(|| candidates.iter().max_by_key(|(_, t)| *t));
        chosen.and_then(|(rid, _)| {
            guard.get_mut(&(rid.clone(), chat_id)).map(|d| {
                d.tick = d.tick.wrapping_add(1);
                d.dirty = false;
                d.last_edit = Instant::now();
                FocusedDraft {
                    session_id: d.session_id.clone(),
                    message_id: d.message_id,
                    draft_id: d.draft_id,
                    allow_native: d.allow_native_draft && !d.background,
                    preview: render_preview(d),
                }
            })
        })
    };

    let active_session = {
        let bound = chat_sessions.lock().await.get(&chat_id).cloned();
        bound
            .or_else(|| focused.as_ref().map(|f| f.session_id.clone()))
            .unwrap_or_default()
    };

    let rows = collect_panel_sessions(app, chat_id, &active_session).await;
    let html = render_panel_html(
        &rows,
        &active_session,
        focused.as_ref().map(|f| f.preview.as_str()),
    );
    let markup = panel_markup(&rows, &active_session);

    let persisted_mid = app
        .store
        .get_kv(&tg_panel_key(chat_id))
        .ok()
        .flatten()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|&id| id > 0);
    let mid = persisted_mid.or_else(|| focused.as_ref().and_then(|f| f.message_id));

    let markup_json = markup.as_ref().map(Value::to_string).unwrap_or_default();

    // The live card must always be the newest message of the chat: if anything
    // was posted after it, retire the old card and post a fresh one at the end.
    let mut buried = false;
    if let Some(id) = mid
        && tg_panel_is_buried(&app.store, chat_id, id)
    {
        buried = true;
        let _ = delete_message(http, base, chat_id, id).await;
        clear_tg_panel_payload(chat_id);
        let _ = app.store.delete_kv(&tg_panel_key(chat_id));
        let mut guard = drafts.lock().await;
        for ((_, cid), d) in guard.iter_mut() {
            if *cid == chat_id && d.message_id == Some(id) {
                d.message_id = None;
                d.has_pushed_once = false;
            }
        }
    } else if let Some(id) = mid {
        if tg_panel_payload_matches(chat_id, id, &html, &markup_json) {
            return;
        }
        let res = edit_html_with_markup(http, base, chat_id, id, &html, markup.clone()).await;
        if res.is_ok() {
            record_tg_panel_payload(chat_id, id, &html, &markup_json);
            return;
        }
        let err = res.unwrap_err();
        if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
            persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
        }
        let lower = err.to_string().to_lowercase();
        if lower.contains("message is not modified") {
            record_tg_panel_payload(chat_id, id, &html, &markup_json);
            return;
        }
        if !(lower.contains("message to edit not found") || lower.contains("message_id_invalid")) {
            tracing::debug!(error = %err, "Telegram panel edit skipped");
            return;
        }
        clear_tg_panel_payload(chat_id);
        let _ = app.store.delete_kv(&tg_panel_key(chat_id));
    }

    // Native drafts cannot carry inline keyboards, so only use them when there is no markup.
    // A buried card must be re-posted as a real message so it lands at the bottom.
    if !buried
        && markup.is_none()
        && chat_id > 0
        && let Some(ref f) = focused
        && f.allow_native
    {
        match send_message_draft(http, base, chat_id, f.draft_id, &html).await {
            Ok(()) => return,
            Err(DraftError::Unsupported { .. }) | Err(DraftError::Transient(_)) => {}
        }
    }

    match send_html_with_markup(http, base, chat_id, &html, markup).await {
        Ok(new_mid) => {
            record_tg_panel_payload(chat_id, new_mid, &html, &markup_json);
            let _ = app
                .store
                .set_kv(&tg_panel_key(chat_id), &new_mid.to_string());
            note_tg_last_msg(&app.store, chat_id, new_mid);
            if let Some(ref f) = focused {
                let mut guard = drafts.lock().await;
                for ((_, cid), d) in guard.iter_mut() {
                    if *cid == chat_id && d.session_id == f.session_id {
                        d.message_id = Some(new_mid);
                        d.has_pushed_once = true;
                    }
                }
            }
        }
        Err(err) => {
            if let Some(rem) = tg_chat_cooldown_remaining(chat_id) {
                persist_tg_rate_limit(&app.store, chat_id, rem.as_secs());
            }
            tracing::debug!(error = %err, "Telegram panel send failed");
        }
    }
}

#[allow(dead_code)]
async fn push_draft_preview(
    http: &Client,
    base: &str,
    app: &DaemonApp,
    drafts: &TgDraftMap,
    use_native_draft: &Arc<AtomicBool>,
    target: DraftPushTarget,
) {
    if tg_chat_cooldown_remaining(target.chat_id).is_some() {
        return;
    }
    let key = (target.run_id.clone(), target.chat_id);
    if let Some(id) = target.message_id {
        let res = if let Some(ref rm) = target.reply_markup {
            edit_html_with_markup(http, base, target.chat_id, id, &target.preview, Some(rm.clone()))
                .await
        } else {
            edit_html(http, base, target.chat_id, id, &target.preview).await
        };
        if let Err(err) = res {
            if let Some(rem) = tg_chat_cooldown_remaining(target.chat_id) {
                persist_tg_rate_limit(&app.store, target.chat_id, rem.as_secs());
            }
            let lower = err.to_string().to_lowercase();
            // If old persisted message_id was deleted or invalid, clear it so a fresh card can be sent.
            if lower.contains("message to edit not found") || lower.contains("message_id_invalid") {
                let mut guard = drafts.lock().await;
                if let Some(d) = guard.get_mut(&key) {
                    let _ = app.store.delete_kv(&tg_progress_key(&d.session_id, d.chat_id));
                    d.message_id = None;
                    d.has_pushed_once = false;
                }
            } else {
                tracing::debug!(error = %err, "Telegram draft edit skipped");
            }
        }
        return;
    }

    if target.chat_id > 0 && target.allow_native && use_native_draft.load(Ordering::Relaxed) {
        match send_message_draft(http, base, target.chat_id, target.draft_id, &target.preview).await {
            Ok(()) => {
                let mut guard = drafts.lock().await;
                if let Some(d) = guard.get_mut(&key) {
                    d.has_pushed_once = true;
                }
                return;
            }
            Err(DraftError::Unsupported {
                permanent_global,
                reason,
            }) => {
                tracing::info!(
                    chat_id = target.chat_id,
                    permanent_global,
                    %reason,
                    "Telegram sendMessageDraft unavailable, falling back to editMessageText"
                );
                if permanent_global {
                    use_native_draft.store(false, Ordering::Relaxed);
                }
                let mut guard = drafts.lock().await;
                if let Some(d) = guard.get_mut(&key) {
                    d.allow_native_draft = false;
                }
            }
            Err(DraftError::Transient(err)) => {
                if let Some(rem) = tg_chat_cooldown_remaining(target.chat_id) {
                    persist_tg_rate_limit(&app.store, target.chat_id, rem.as_secs());
                }
                tracing::debug!(error = %err, "Telegram sendMessageDraft transient skip");
                return;
            }
        }
    }

    let send_res = if target.reply_markup.is_some() {
        send_html_with_markup(http, base, target.chat_id, &target.preview, target.reply_markup).await
    } else {
        send_html(http, base, target.chat_id, &target.preview).await
    };
    match send_res {
        Ok(new_mid) => {
            let mut guard = drafts.lock().await;
            if let Some(d) = guard.get_mut(&key) {
                d.message_id = Some(new_mid);
                d.has_pushed_once = true;
                let _ = app
                    .store
                    .set_kv(&tg_progress_key(&d.session_id, d.chat_id), &new_mid.to_string());
            }
        }
        Err(_) => {
            if let Some(rem) = tg_chat_cooldown_remaining(target.chat_id) {
                persist_tg_rate_limit(&app.store, target.chat_id, rem.as_secs());
            }
        }
    }
}

async fn post_draft_payload(
    http: &Client,
    base: &str,
    chat_id: i64,
    draft_id: i64,
    text: &str,
    parse_mode: Option<&str>,
) -> Result<(), (reqwest::StatusCode, String)> {
    let mut payload = json!({
        "chat_id": chat_id,
        "draft_id": draft_id,
        "text": text,
    });
    if let Some(mode) = parse_mode {
        payload["parse_mode"] = json!(mode);
    }
    let resp = http
        .post(format!("{base}/sendMessageDraft"))
        .json(&payload)
        .send()
        .await
        .map_err(|e| (reqwest::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| (status, e.to_string()))?;
    if status.is_success() && val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
        return Ok(());
    }
    if status.as_u16() == 429 {
        record_tg_rate_limit(chat_id, &val);
    }
    Err((status, val.to_string()))
}

async fn send_message_draft(
    http: &Client,
    base: &str,
    chat_id: i64,
    draft_id: i64,
    html: &str,
) -> Result<(), DraftError> {
    match post_draft_payload(http, base, chat_id, draft_id, html, Some("HTML")).await {
        Ok(()) => Ok(()),
        Err((status, desc)) => {
            if desc.contains("can't parse")
                || desc.contains("Unsupported start tag")
                || desc.contains("can't find end tag")
            {
                return post_draft_payload(http, base, chat_id, draft_id, &strip_tags(html), None)
                    .await
                    .map_err(|(s, d)| DraftError::Transient(anyhow::anyhow!("sendMessageDraft ({s}): {d}")));
            }
            if status == reqwest::StatusCode::NOT_FOUND
                || desc.contains("method not found")
                || desc.contains("Unknown method")
            {
                return Err(DraftError::Unsupported {
                    permanent_global: true,
                    reason: desc,
                });
            }
            if status == reqwest::StatusCode::BAD_REQUEST || status == reqwest::StatusCode::FORBIDDEN {
                return Err(DraftError::Unsupported {
                    permanent_global: false,
                    reason: desc,
                });
            }
            Err(DraftError::Transient(anyhow::anyhow!(
                "Telegram sendMessageDraft failed ({status}): {desc}"
            )))
        }
    }
}

async fn edit_message(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    text: &str,
    parse_mode: Option<&str>,
) -> anyhow::Result<()> {
    tg_cooldown_guard(chat_id)?;
    let mut payload = json!({
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "disable_web_page_preview": true
    });
    if let Some(mode) = parse_mode {
        payload["parse_mode"] = json!(mode);
    }
    let resp = http
        .post(format!("{base}/editMessageText"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        if status.as_u16() == 429 {
            record_tg_rate_limit(chat_id, &val);
        }
        anyhow::bail!("Telegram editMessageText failed ({status}): {val}");
    }
    Ok(())
}

async fn send_chat_action(http: &Client, base: &str, chat_id: i64, action: &str) -> anyhow::Result<()> {
    if tg_chat_cooldown_remaining(chat_id).is_some() {
        return Ok(());
    }
    let _ = http
        .post(format!("{base}/sendChatAction"))
        .json(&json!({ "chat_id": chat_id, "action": action }))
        .send()
        .await?;
    Ok(())
}

/// Guess a MIME type from the file extension so Telegram can classify the upload.
fn media_mime_for(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "ogg" | "opus" => "audio/ogg",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "pdf" => "application/pdf",
        "txt" | "log" | "md" => "text/plain",
        "json" => "application/json",
        "zip" => "application/zip",
        _ => return None,
    })
}

/// Telegram caps captions at 1024 characters; a longer one fails the whole upload.
fn clip_caption(caption: &str) -> String {
    const MAX_CAPTION_CHARS: usize = 1024;
    if caption.chars().count() <= MAX_CAPTION_CHARS {
        return caption.to_string();
    }
    let mut out: String = caption.chars().take(MAX_CAPTION_CHARS - 1).collect();
    out.push('…');
    out
}

/// POST one multipart media upload and surface Bot API rejections.
///
/// The previous implementation discarded the response body, so every 400/403
/// (oversized photo, wrong MIME, bad caption) looked like a successful delivery
/// and the file silently never reached the user.
#[allow(clippy::too_many_arguments)]
async fn post_media(
    http: &Client,
    base: &str,
    chat_id: i64,
    endpoint: &str,
    field: &str,
    path: &Path,
    fname: &str,
    mime: Option<&'static str>,
    caption: Option<&str>,
) -> anyhow::Result<i64> {
    tg_cooldown_guard(chat_id)?;
    let bytes = tokio::fs::read(path).await?;
    let mut part = multipart::Part::bytes(bytes).file_name(fname.to_string());
    if let Some(m) = mime {
        part = part.mime_str(m)?;
    }
    let mut form = multipart::Form::new()
        .text("chat_id", chat_id.to_string())
        .part(field.to_string(), part);
    if let Some(cap) = caption {
        form = form.text("caption", cap.to_string());
    }
    let resp = http
        .post(format!("{base}/{endpoint}"))
        .multipart(form)
        .send()
        .await
        .map_err(|e| anyhow::Error::new(e.without_url()))?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        if status.as_u16() == 429 {
            record_tg_rate_limit(chat_id, &val);
        }
        anyhow::bail!("Telegram {endpoint} failed ({status}): {val}");
    }
    Ok(val
        .pointer("/result/message_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0))
}

async fn send_media_file(
    http: &Client,
    base: &str,
    chat_id: i64,
    media: &MediaDelivery,
) -> anyhow::Result<()> {
    let path = Path::new(&media.path);
    if !path.is_file() {
        anyhow::bail!("media file is missing or not a regular file: {}", path.display());
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("attachment")
        .to_string();
    let mime = media_mime_for(path);
    let caption = media.caption.as_deref().map(clip_caption);
    let (endpoint, field) = match media.kind.as_str() {
        "photo" => ("sendPhoto", "photo"),
        "audio" => ("sendAudio", "audio"),
        _ => ("sendDocument", "document"),
    };
    match post_media(
        http,
        base,
        chat_id,
        endpoint,
        field,
        path,
        &fname,
        mime,
        caption.as_deref(),
    )
    .await
    {
        Ok(mid) => {
            tracing::info!(
                chat_id,
                message_id = mid,
                kind = %media.kind,
                path = %media.path,
                "Telegram media delivered"
            );
            Ok(())
        }
        Err(err) => {
            // sendPhoto/sendAudio reject oversized or mislabeled files; the same
            // bytes almost always go through as a plain document.
            if endpoint != "sendDocument" {
                tracing::warn!(
                    chat_id,
                    kind = %media.kind,
                    error = %err,
                    "Telegram media rejected; retrying as document"
                );
                match post_media(
                    http,
                    base,
                    chat_id,
                    "sendDocument",
                    "document",
                    path,
                    &fname,
                    mime,
                    caption.as_deref(),
                )
                .await
                {
                    Ok(mid) => {
                        tracing::info!(
                            chat_id,
                            message_id = mid,
                            path = %media.path,
                            "Telegram media delivered as document fallback"
                        );
                        return Ok(());
                    }
                    Err(fallback_err) => {
                        tracing::error!(
                            chat_id,
                            path = %media.path,
                            error = %fallback_err,
                            "Telegram media delivery failed (document fallback)"
                        );
                        return Err(fallback_err);
                    }
                }
            }
            tracing::error!(
                chat_id,
                path = %media.path,
                error = %err,
                "Telegram media delivery failed"
            );
            Err(err)
        }
    }
}

/// Download a Telegram file into `blobs_dir`, keeping the original extension when known.
async fn download_tg_file(
    http: &Client,
    base: &str,
    token: &str,
    file_id: &str,
    blobs_dir: &Path,
    ext_hint: Option<&str>,
) -> anyhow::Result<String> {
    let meta: Value = http
        .get(format!("{base}/getFile?file_id={file_id}"))
        .send()
        .await
        .map_err(|e| anyhow::Error::new(e.without_url()))?
        .json()
        .await
        .map_err(|e| anyhow::Error::new(e.without_url()))?;
    let file_path = meta
        .pointer("/result/file_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing Telegram file_path"))?;
    let bytes = http
        .get(format!("https://api.telegram.org/file/bot{token}/{file_path}"))
        .send()
        .await
        .map_err(|e| anyhow::Error::new(e.without_url()))?
        .bytes()
        .await
        .map_err(|e| anyhow::Error::new(e.without_url()))?;
    tokio::fs::create_dir_all(blobs_dir).await?;
    let ext = ext_hint
        .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .or_else(|| {
            Path::new(file_path)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
        })
        .unwrap_or_else(|| "bin".to_string());
    let out = blobs_dir.join(format!("tg-{}.{ext}", Uuid::new_v4()));
    tokio::fs::write(&out, &bytes).await?;
    Ok(out.display().to_string())
}

/// Extract every attachment kind Telegram can deliver (photo, document, audio, video, voice,
/// video note, sticker, animation) into local blobs plus a prompt note block.
async fn collect_telegram_attachments(
    http: &Client,
    base: &str,
    token: &str,
    msg: &Value,
    blobs_dir: &Path,
) -> (Vec<ImageAttachment>, Vec<String>) {
    let mut images: Vec<ImageAttachment> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    // Photos: array of sizes, largest last.
    if let Some(photos) = msg.get("photo").and_then(|v| v.as_array())
        && let Some(largest) = photos.last()
        && let Some(file_id) = largest.get("file_id").and_then(|v| v.as_str())
    {
        match download_tg_file(http, base, token, file_id, blobs_dir, Some("jpg")).await {
            Ok(local_path) => {
                let size = largest.get("file_size").and_then(|v| v.as_u64());
                images.push(ImageAttachment {
                    source: local_path,
                    mime: "image/jpeg".to_string(),
                    caption: None,
                    name: Some("photo.jpg".to_string()),
                    size,
                });
            }
            Err(err) => notes.push(format!("[No se pudo descargar la foto: {err}]")),
        }
    }

    // Documents: any file the user sends "as file".
    if let Some(doc) = msg.get("document") {
        let file_id = doc.get("file_id").and_then(|v| v.as_str()).unwrap_or("");
        let raw_name = doc.get("file_name").and_then(|v| v.as_str()).unwrap_or("");
        let mime = doc
            .get("mime_type")
            .and_then(|v| v.as_str())
            .unwrap_or("application/octet-stream")
            .to_string();
        let size = doc.get("file_size").and_then(|v| v.as_u64());
        let name = sanitize_file_name(raw_name);
        if file_id.is_empty() {
            notes.push("[Documento recibido sin file_id; no se pudo descargar.]".to_string());
        } else if size.unwrap_or(0) > MAX_ATTACHMENT_BYTES {
            notes.push(format!(
                "[Archivo '{name}' omitido: {} MB supera el límite de {} MB de la Bot API.]",
                size.unwrap_or(0) / (1024 * 1024),
                MAX_ATTACHMENT_BYTES / (1024 * 1024)
            ));
        } else {
            let ext_hint = Path::new(&name)
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_string)
                .or_else(|| ext_from_mime(&mime).map(str::to_string));
            match download_tg_file(http, base, token, file_id, blobs_dir, ext_hint.as_deref()).await
            {
                Ok(local_path) => {
                    let mut note = format!(
                        "[Archivo adjunto] {name} ({mime}, {} bytes) -> {local_path}",
                        size.unwrap_or(0)
                    );
                    if is_textual_mime(&mime)
                        && let Some(body) = auto_read_text(Path::new(&local_path)).await
                    {
                        note.push_str(&format!("\nContenido de {name}:\n```\n{body}\n```"));
                    }
                    notes.push(note);
                    images.push(ImageAttachment {
                        source: local_path,
                        mime,
                        caption: None,
                        name: Some(name),
                        size,
                    });
                }
                Err(err) => notes.push(format!("[No se pudo descargar '{name}': {err}]")),
            }
        }
    }

    // Audio / voice / video / video note / animation / sticker: download and expose the path.
    let media_specs: [(&str, &str, &str); 6] = [
        ("audio", "audio", "mp3"),
        ("voice", "nota de voz", "ogg"),
        ("video", "video", "mp4"),
        ("video_note", "video mensaje", "mp4"),
        ("animation", "GIF/animación", "mp4"),
        ("sticker", "sticker", "webp"),
    ];
    for (field, label, default_ext) in media_specs {
        let Some(media) = msg.get(field) else { continue };
        let file_id = media.get("file_id").and_then(|v| v.as_str()).unwrap_or("");
        if file_id.is_empty() {
            continue;
        }
        let size = media.get("file_size").and_then(|v| v.as_u64());
        let mime = media
            .get("mime_type")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| match field {
                "sticker" => "image/webp".to_string(),
                "voice" => "audio/ogg".to_string(),
                "audio" => "audio/mpeg".to_string(),
                _ => "video/mp4".to_string(),
            });
        let raw_name = media
            .get("file_name")
            .and_then(|v| v.as_str())
            .map(sanitize_file_name)
            .unwrap_or_else(|| format!("{field}.{default_ext}"));
        if size.unwrap_or(0) > MAX_ATTACHMENT_BYTES {
            notes.push(format!(
                "[{label} '{raw_name}' omitido: {} MB supera el límite de {} MB.]",
                size.unwrap_or(0) / (1024 * 1024),
                MAX_ATTACHMENT_BYTES / (1024 * 1024)
            ));
            continue;
        }
        let ext_hint = Path::new(&raw_name)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_string)
            .or_else(|| ext_from_mime(&mime).map(str::to_string))
            .or_else(|| Some(default_ext.to_string()));
        match download_tg_file(http, base, token, file_id, blobs_dir, ext_hint.as_deref()).await {
            Ok(local_path) => {
                let extra = media
                    .get("duration")
                    .and_then(|v| v.as_u64())
                    .map(|d| format!(", {d}s"))
                    .unwrap_or_default();
                notes.push(format!(
                    "[{label}] {raw_name} ({mime}, {} bytes{extra}) -> {local_path}",
                    size.unwrap_or(0)
                ));
                images.push(ImageAttachment {
                    source: local_path,
                    mime,
                    caption: None,
                    name: Some(raw_name),
                    size,
                });
            }
            Err(err) => notes.push(format!("[No se pudo descargar {label}: {err}]")),
        }
    }

    (images, notes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaede_core::protocol::StepStatus;

    fn draft(buf: &str, activity: Activity) -> ActiveDraft {
        let (last_tool_name, last_tool_running) = match &activity {
            Activity::Tool { name, .. } => (Some(name.clone()), true),
            _ => (None, false),
        };
        ActiveDraft {
            session_id: "tg-test".to_string(),
            title: "Sesión de prueba".to_string(),
            chat_id: 1,
            draft_id: 1,
            message_id: None,
            allow_native_draft: true,
            has_pushed_once: false,
            background: false,
            buf: buf.to_string(),
            last_edit: Instant::now(),
            started: Instant::now(),
            activity,
            last_tool_name,
            last_tool_command: None,
            last_tool_running,
            steps: Vec::new(),
            recent_actions: Vec::new(),
            tool_count: 0,
            status_title: None,
            retry_note: None,
            live_note: None,
            tick: 0,
            dirty: false,
        }
    }

    #[test]
    fn hydrated_draft_and_background_preview_reflect_live_progress() {
        let snap = ActiveRunSnapshot {
            run_id: "run-42".into(),
            started_at: chrono::Utc::now().to_rfc3339(),
            origin_channel: Some(ChannelKind::Tui),
            active_tool_name: Some("bash".into()),
            active_tool_command: Some("cargo test".into()),
            active_tool_started_at: Some(chrono::Utc::now().to_rfc3339()),
            live_text: String::new(),
            live_reasoning: String::new(),
            recent_actions: vec![("✓ read".into(), 2)],
            tool_count: 2,
            status_title: None,
            retry_note: None,
        };
        let steps = vec![
            StepItem::new("Analizar código", StepStatus::Done),
            StepItem::new("Editar adaptadores", StepStatus::InProgress),
        ];
        let mut d = draft_from_active_run("cli-s1", "Fix multi-canal", steps, 55, 9, snap, true);
        assert_eq!(d.session_id, "cli-s1");
        assert!(d.last_tool_running);
        assert_eq!(d.tool_count, 2);
        let fg = render_preview(&d);
        assert!(fg.contains("Plan · 1/2 (50%)"));
        assert!(fg.contains("cargo test"));
        assert!(!fg.contains("⠋"));

        d.background = true;
        let bg = render_preview(&d);
        assert!(bg.contains("En segundo plano"));
        assert!(bg.contains("Plan 1/2 (50%)"));
        assert!(bg.contains("cli-s1"));
    }

    /// Counts TCP connections so tests can prove no Bot API request was emitted.
    async fn spawn_counting_server() -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = sock.read(&mut buf).await;
                    let body = r#"{"ok":true,"result":{"message_id":7}}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    use tokio::io::AsyncWriteExt;
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });
        (format!("http://{addr}"), hits)
    }

    fn set_cooldown(chat_id: i64, secs: u64) {
        TG_CHAT_COOLDOWN
            .lock()
            .unwrap()
            .insert(chat_id, Instant::now() + Duration::from_secs(secs));
    }

    fn clear_cooldown(chat_id: i64) {
        TG_CHAT_COOLDOWN.lock().unwrap().remove(&chat_id);
    }

    #[tokio::test]
    async fn cooldown_guard_blocks_every_bot_api_call_path() {
        let (base, hits) = spawn_counting_server().await;
        let http = Client::new();
        let chat_id = 9_000_001i64;
        set_cooldown(chat_id, 600);

        // sendMessage
        let e = send_message(&http, &base, chat_id, "hola", Some("HTML")).await;
        assert!(e.is_err(), "send_message must fail fast during cooldown");
        // editMessageText
        let e = edit_message(&http, &base, chat_id, 1, "hola", Some("HTML")).await;
        assert!(e.is_err(), "edit_message must fail fast during cooldown");
        // sendMessage / editMessageText with inline markup
        let e = send_or_edit_html_markup(&http, &base, "sendMessage", chat_id, None, "<b>x</b>", None).await;
        assert!(e.is_err(), "send_or_edit_html_markup must fail fast during cooldown");
        let e = send_or_edit_html_markup(&http, &base, "editMessageText", chat_id, Some(1), "<b>x</b>", None).await;
        assert!(e.is_err(), "edit markup path must fail fast during cooldown");
        // sendChatAction is a silent no-op
        assert!(send_chat_action(&http, &base, chat_id, "typing").await.is_ok());

        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "no HTTP request may reach the Bot API while a cooldown is active"
        );

        // Once the cooldown is cleared the same call goes through.
        clear_cooldown(chat_id);
        let mid = send_message(&http, &base, chat_id, "hola", Some("HTML"))
            .await
            .expect("send_message must work after cooldown expires");
        assert_eq!(mid, 7);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn sessions_picker_pages_clamp_and_cover_every_session() {
        // Empty store still yields one (empty) page instead of dividing by zero.
        assert_eq!(sessions_page_bounds(0, 0), (0, 0, 0, 1));
        assert_eq!(sessions_page_bounds(0, 5), (0, 0, 0, 1));
        // Exactly one page.
        assert_eq!(sessions_page_bounds(6, 0), (0, 6, 0, 1));
        // Two pages, second one partial.
        assert_eq!(sessions_page_bounds(8, 0), (0, 6, 0, 2));
        assert_eq!(sessions_page_bounds(8, 1), (6, 8, 1, 2));
        // Out-of-range page clamps to the last page.
        assert_eq!(sessions_page_bounds(8, 99), (6, 8, 1, 2));
        // Every session is reachable exactly once across all pages.
        let total = 23usize;
        let mut seen = Vec::new();
        let pages = sessions_page_bounds(total, 0).3;
        for p in 0..pages {
            let (start, end, _, _) = sessions_page_bounds(total, p);
            seen.extend(start..end);
        }
        assert_eq!(seen, (0..total).collect::<Vec<_>>());
    }

    #[test]
    fn help_and_command_templates_render_valid_html() {
        let help = format_help_html();
        assert!(help.contains("/resume"));
        assert!(help.contains("/btw"));
        assert!(!help.contains("/fork"));
        let r = format_command_reply_html(&ControlCommand::Abort, "ok");
        assert!(r.contains("Detención"));
        assert_eq!(clip_inline_preview("hola\n\n  mundo", 20), "hola mundo");
    }

    #[test]
    fn preview_shows_status_and_body() {
        let d = draft("**hola**", Activity::Writing);
        let out = render_preview(&d);
        assert!(out.starts_with("<i>Escribiendo · 0s</i>"), "got: {out}");
        assert!(out.contains("<b>hola</b>"), "got: {out}");
    }

    #[test]
    fn preview_places_sticky_command_below_activity_without_emojis_or_spinner() {
        let mut d = draft("", Activity::Tool {
            name: "bash".into(),
            started: Instant::now(),
        });
        d.last_tool_command = Some("git status -s\nline2".into());
        d.steps = vec![
            StepItem::new("Paso uno", StepStatus::Done),
            StepItem::new("Auditar código", StepStatus::InProgress),
        ];
        d.recent_actions.push(("✓ bash".into(), 3));
        d.tool_count = 3;
        let out = render_preview(&d);
        assert!(!out.contains("<pre>"), "no pre box expected: {out}");
        assert!(!out.contains("⠋"), "no spinner expected: {out}");
        assert!(!out.contains("💻"), "no emoji expected: {out}");
        assert!(!out.contains("●"), "no progress circle expected: {out}");
        let idx_plan = out.find("<b>Plan · 1/2 (50%)</b>").expect("plan section");
        let idx_act = out.find("<b>Actividad · 3 llamadas</b>").expect("activity section");
        let idx_cmd = out.find("<b>En ejecución · <code>bash</code>").expect("command section");
        assert!(idx_plan < idx_act && idx_act < idx_cmd, "wrong section order: {out}");
        assert!(out.contains("<blockquote><code>git status -s line2</code></blockquote>"), "got: {out}");

        // Transition to Thinking: command remains smoothly visible until next tool arrives.
        d.activity = Activity::Thinking;
        d.last_tool_running = false;
        let out_thinking = render_preview(&d);
        assert!(out_thinking.contains("<b>Último comando · <code>bash</code></b>"), "got: {out_thinking}");
        assert!(out_thinking.contains("git status -s line2"), "sticky command disappeared: {out_thinking}");
    }

    #[test]
    fn channel_labels_map_to_clean_spanish() {
        assert_eq!(format_channel_label(ChannelKind::Tui), "Consola");
        assert_eq!(format_channel_label(ChannelKind::WhatsApp), "WhatsApp");
    }

    #[test]
    fn error_card_includes_resume_hint() {
        let mut d = draft("", Activity::Thinking);
        d.tool_count = 5;
        let card = format_error_card_html(Some(&d), "503 Service Unavailable");
        assert!(card.contains("<b>Error de proveedor</b>"), "got: {card}");
        assert!(!card.contains("⚠️"), "no warning emoji expected: {card}");
        assert!(card.contains("<blockquote><code>503 Service Unavailable</code></blockquote>"));
        assert!(card.contains("5 acciones"));
    }

    #[test]
    fn preview_keeps_tail_of_long_text() {
        let long = format!("{}\nfinal", "x".repeat(5000));
        let d = draft(&long, Activity::Writing);
        let out = render_preview(&d);
        assert!(out.contains("final"));
        assert!(out.chars().count() < 4000);
    }

    #[test]
    fn preview_closes_open_fence() {
        let d = draft("```rust\nlet x = 1;", Activity::Writing);
        let out = render_preview(&d);
        assert!(out.contains("</code></pre>"), "got: {out}");
    }

    #[test]
    fn thinking_verb_advances_with_tick() {
        let mut d = draft("", Activity::Thinking);
        let a = render_preview(&d);
        d.tick = 2;
        let b = render_preview(&d);
        assert_ne!(a, b);
    }

    #[test]
    fn clearing_buf_restores_progress_cards_after_step_message() {
        let mut d = draft("Mensaje intermedio", Activity::Writing);
        d.steps = vec![StepItem::new("Medir RAM", StepStatus::InProgress)];
        let as_text = render_preview(&d);
        assert!(as_text.contains("Mensaje intermedio"));
        assert!(!as_text.contains("Plan · 0/1"));

        // Simulates ToolStart/StepMessage clearing buffer so live progress returns cleanly.
        d.buf.clear();
        d.activity = Activity::Tool {
            name: "bash".into(),
            started: Instant::now(),
        };
        d.last_tool_name = Some("bash".into());
        d.last_tool_running = true;
        let as_progress = render_preview(&d);
        assert!(as_progress.contains("Plan · 0/1"));
        assert!(as_progress.contains("En ejecución · <code>bash</code>"));
    }

    #[test]
    fn tool_name_is_shortened() {
        assert_eq!(short_tool_name("mcp__codebase_memory__search_graph"), "search_graph");
        assert_eq!(short_tool_name("bash"), "bash");
    }

    #[test]
    fn preview_renders_full_pending_task_and_subtask_tree() {
        let mut d = draft("", Activity::Thinking);
        d.steps = vec![
            StepItem::new("Inicializar entorno", StepStatus::Done),
            StepItem::with_subtasks(
                "Construir app principal",
                StepStatus::InProgress,
                vec![
                    StepItem::new("Crear servidor", StepStatus::Done),
                    StepItem::new("Revisar web incidental", StepStatus::InProgress),
                    StepItem::new("Finalizar vistas", StepStatus::Pending),
                ],
            ),
            StepItem::new("Desplegar producción", StepStatus::Pending),
        ];
        let out = render_preview(&d);
        assert!(out.contains("<b>Plan · 2/6 (33%)</b>"), "got: {out}");
        assert!(out.contains("Construir app principal"), "got: {out}");
        assert!(out.contains("Revisar web incidental"), "got: {out}");
        assert!(out.contains("Finalizar vistas"), "got: {out}");
        assert!(out.contains("Desplegar producción"), "got: {out}");
        assert!(!out.contains("Inicializar entorno"), "done root collapsed: {out}");
        assert!(!out.contains("●"), "no dot emoji/circle: {out}");
    }

    #[test]
    fn preview_renders_live_note_alongside_plan_tree() {
        let mut d = draft("", Activity::Thinking);
        d.live_note = Some("Verificando compilación de zbus 6.6 offline".into());
        d.steps = vec![StepItem::new("Corregir listener D-Bus", StepStatus::InProgress)];
        let out = render_preview(&d);
        assert!(out.contains("<b>En curso</b>"), "got: {out}");
        assert!(out.contains("Verificando compilación de zbus 6.6 offline"), "got: {out}");
        assert!(out.contains("<b>Plan · 0/1 (0%)</b>"), "got: {out}");
    }

    #[test]
    fn elapsed_formats_minutes() {
        assert_eq!(format_elapsed(Duration::from_secs(45)), "45s");
        assert_eq!(format_elapsed(Duration::from_secs(125)), "2m05s");
    }

    #[test]
    fn strip_tags_removes_markup() {
        assert_eq!(
            strip_tags("<b>a</b> &lt;b&gt; <pre><code class=\"language-rust\">x</code></pre>"),
            "a <b> x"
        );
    }

    #[test]
    fn entity_error_is_detected() {
        let e = anyhow::anyhow!(
            "Telegram sendMessage failed (400 Bad Request): {{\"ok\":false,\"description\":\"Bad Request: can't parse entities: Unsupported start tag\"}}"
        );
        assert!(is_entity_error(&e));
        let other = anyhow::anyhow!("Telegram sendMessage failed (429): too many requests");
        assert!(!is_entity_error(&other));
    }

    #[test]
    fn multi_question_renders_context_and_interactive_buttons() {
        use kaede_core::protocol::QuestionSpec;
        let pq = PendingQuestion {
            id: "abcd1234".into(),
            session_id: "tg-1".into(),
            context: Some("PRIME offload fuerza 150 MB extra de NVIDIA.".into()),
            questions: vec![
                QuestionSpec {
                    question: "Aplico el fix en env.lua?".into(),
                    options: vec!["Sí, aplicar".into(), "No".into()],
                    is_multi_select: false,
                },
                QuestionSpec {
                    question: "Acoto el raster cache?".into(),
                    options: vec!["Sí".into(), "No".into()],
                    is_multi_select: false,
                },
            ],
            created_at: "now".into(),
        };
        let mut ui = QuestionUi {
            question: pq,
            selections: vec![vec![0], vec![]],
        };
        let (html, markup) = render_question_html_and_markup(&ui);
        assert!(html.contains("<blockquote>PRIME offload"));
        assert!(!html.contains("❓"));
        let kb = markup.unwrap();
        let rows = kb["inline_keyboard"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0][0]["callback_data"], "qt:abcd1234:0:0");
        assert_eq!(rows[4][0]["callback_data"], "qs:abcd1234");
        assert!(rows[0][0]["text"].as_str().unwrap().starts_with("[x] P1.1"));

        ui.question.questions.pop();
        let (_h2, m2) = render_question_html_and_markup(&ui);
        assert_eq!(m2.unwrap()["inline_keyboard"][0][0]["callback_data"], "q:abcd1234:0:0");
    }

    #[test]
    fn sanitize_file_name_strips_paths_and_controls() {
        assert_eq!(sanitize_file_name("../../etc/passwd"), "passwd");
        assert_eq!(sanitize_file_name("C:\\Users\\Example\\a.torrent"), "a.torrent");
        assert_eq!(sanitize_file_name("bad\u{7}name.zip"), "bad_name.zip");
        assert_eq!(sanitize_file_name("   "), "attachment");
        assert_eq!(sanitize_file_name(""), "attachment");
        let long = "x".repeat(400);
        assert_eq!(sanitize_file_name(&long).chars().count(), 120);
    }

    #[test]
    fn ext_from_mime_covers_common_attachments() {
        assert_eq!(ext_from_mime("application/x-bittorrent"), Some("torrent"));
        assert_eq!(ext_from_mime("application/zip"), Some("zip"));
        assert_eq!(ext_from_mime("text/plain; charset=utf-8"), Some("txt"));
        assert_eq!(ext_from_mime("image/jpeg"), Some("jpg"));
        assert_eq!(ext_from_mime("application/octet-stream"), None);
    }

    #[test]
    fn textual_mime_detection() {
        assert!(is_textual_mime("text/plain"));
        assert!(is_textual_mime("application/json"));
        assert!(is_textual_mime("application/x-yaml"));
        assert!(!is_textual_mime("application/zip"));
        assert!(!is_textual_mime("image/png"));
    }

    #[test]
    fn attachment_labels_prefer_original_name() {
        let att = ImageAttachment {
            source: "/tmp/tg-abc.torrent".to_string(),
            mime: "application/x-bittorrent".to_string(),
            caption: None,
            name: Some("ELDEN RING.torrent".to_string()),
            size: Some(265669),
        };
        assert_eq!(att.label(), "ELDEN RING.torrent");
        assert!(!att.is_raster_image());
        let photo = ImageAttachment::from_path("/tmp/tg-x.jpg", "image/jpeg");
        assert_eq!(photo.label(), "/tmp/tg-x.jpg");
        assert!(photo.is_raster_image());
    }

    #[test]
    fn tg_outbox_preserves_order_for_same_millisecond_chunks() {
        let dir = std::env::temp_dir().join(format!("kaede-tg-ob-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store =
            kaede_core::store::StateStore::open(&dir.join("state.db"), "/tmp", "test-model")
                .unwrap();

        persist_tg_outbox(&store, 42, "chunk-1");
        persist_tg_outbox(&store, 42, "chunk-2");
        persist_tg_outbox(&store, 42, "chunk-3");

        let entries = store.list_kv_prefix("tg_outbox:42:").unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].1, "chunk-1");
        assert_eq!(entries[1].1, "chunk-2");
        assert_eq!(entries[2].1, "chunk-3");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end check against the real Bot API. Ignored by default; run with
    /// `KAEDE_TG_LIVE_TEST=1 cargo test --release -p kaede-agentd live_media -- --ignored`.
    #[tokio::test]
    #[ignore]
    async fn live_media_delivery_reaches_telegram() {
        let envf = std::env::var("HOME").unwrap() + "/.config/kaede-agent/.env";
        let raw = std::fs::read_to_string(&envf).expect("read .env");
        let token = raw
            .lines()
            .find_map(|l| l.strip_prefix("TELEGRAM_BOT_TOKEN="))
            .map(|v| v.trim().trim_matches('"').trim_matches('\'').to_string())
            .filter(|v| !v.is_empty())
            .expect("TELEGRAM_BOT_TOKEN in .env");
        let chat_id: i64 = std::env::var("KAEDE_TG_LIVE_CHAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_491_147_811);
        let path = std::env::var("KAEDE_TG_LIVE_FILE")
            .unwrap_or_else(|_| "/tmp/kaede_verify.png".to_string());
        let http = Client::new();
        let base = format!("https://api.telegram.org/bot{token}");
        let media = MediaDelivery {
            path,
            kind: "photo".to_string(),
            caption: Some("live test".to_string()),
        };
        send_media_file(&http, &base, chat_id, &media)
            .await
            .expect("media delivery must succeed");
    }

    #[test]
    fn media_mime_is_guessed_from_extension() {
        assert_eq!(media_mime_for(Path::new("/tmp/shot.PNG")), Some("image/png"));
        assert_eq!(media_mime_for(Path::new("/tmp/a.jpeg")), Some("image/jpeg"));
        assert_eq!(media_mime_for(Path::new("/tmp/a.mp3")), Some("audio/mpeg"));
        assert_eq!(media_mime_for(Path::new("/tmp/a.pdf")), Some("application/pdf"));
        assert_eq!(media_mime_for(Path::new("/tmp/a.unknownext")), None);
        assert_eq!(media_mime_for(Path::new("/tmp/noext")), None);
    }

    #[test]
    fn media_caption_is_clipped_to_telegram_limit() {
        let short = "hola";
        assert_eq!(clip_caption(short), "hola");
        let long = "x".repeat(2000);
        let clipped = clip_caption(&long);
        assert_eq!(clipped.chars().count(), 1024);
        assert!(clipped.ends_with('…'));
    }

    #[test]
    fn tg_cooldown_records_and_blocks_without_panic() {
        let chat_id = 999_001_234i64;
        let payload = json!({ "ok": false, "parameters": { "retry_after": 120 } });
        let recorded = record_tg_rate_limit(chat_id, &payload).unwrap();
        assert_eq!(recorded, 121);
        assert!(tg_cooldown_guard(chat_id).is_err());
        TG_CHAT_COOLDOWN.lock().unwrap().remove(&chat_id);
    }

    #[test]
    fn panel_markup_lists_one_button_per_session_and_persistent_result_button() {
        let rows = vec![
            PanelSession {
                session_id: "tg-1".into(),
                title: "Sesión activa".into(),
                running: true,
                background: false,
                done: 2,
                total: 4,
                active_step: None,
                pending_result: false,
            },
            PanelSession {
                session_id: "tg-2".into(),
                title: "Tarea de fondo".into(),
                running: false,
                background: true,
                done: 3,
                total: 3,
                active_step: None,
                pending_result: true,
            },
        ];
        let markup = panel_markup(&rows, "tg-1").expect("panel must expose buttons");
        let kb = markup["inline_keyboard"].as_array().unwrap();
        // One switch button per session + one «Ver resultado» button.
        assert_eq!(kb.len(), 3);
        assert_eq!(kb[0][0]["callback_data"], "resume:tg-1");
        assert_eq!(kb[1][0]["callback_data"], "resume:tg-2");
        assert_eq!(kb[2][0]["callback_data"], "result:tg-2");
        assert!(kb[2][0]["text"].as_str().unwrap().contains("Ver resultado"));
    }

    #[test]
    fn pending_result_survives_until_explicitly_cleared() {
        let dir = std::env::temp_dir().join(format!("kaede-tg-res-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store =
            kaede_core::store::StateStore::open(&dir.join("state.db"), "/tmp", "test-model")
                .unwrap();

        store_pending_result(&store, 42, "tg-9", "Tarea", "listo");
        assert!(has_pending_result(&store, 42, "tg-9"));
        // Re-rendering the panel must not drop the button.
        assert_eq!(pending_results(&store, 42).len(), 1);
        assert!(has_pending_result(&store, 42, "tg-9"));

        clear_pending_result(&store, 42, "tg-9");
        assert!(!has_pending_result(&store, 42, "tg-9"));
        assert!(pending_results(&store, 42).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn result_seen_marker_prevents_resending_the_same_finish() {
        let dir = std::env::temp_dir().join(format!("kaede-tg-seen-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store =
            kaede_core::store::StateStore::open(&dir.join("state.db"), "/tmp", "test-model")
                .unwrap();

        assert!(!result_already_seen(&store, 7, "tg-1", "2026-01-01T00:00:00Z"));
        mark_result_seen(&store, 7, "tg-1", "2026-01-01T00:00:00Z");
        assert!(result_already_seen(&store, 7, "tg-1", "2026-01-01T00:00:00Z"));
        // A newer finish (new updated_at) is delivered again.
        assert!(!result_already_seen(&store, 7, "tg-1", "2026-01-02T00:00:00Z"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn panel_body_shows_focused_progress_and_other_sessions() {
        let rows = vec![
            PanelSession {
                session_id: "tg-1".into(),
                title: "Sesión activa".into(),
                running: true,
                background: false,
                done: 1,
                total: 2,
                active_step: None,
                pending_result: false,
            },
            PanelSession {
                session_id: "tg-2".into(),
                title: "Tarea de fondo".into(),
                running: false,
                background: true,
                done: 3,
                total: 3,
                active_step: None,
                pending_result: true,
            },
        ];
        let html = render_panel_html(&rows, "tg-1", Some("<b>Ejecutando</b> bash"));
        assert!(html.contains("Ejecutando"));
        assert!(html.contains("Sesiones"));
        assert!(html.contains("Tarea de fondo"));
        assert!(html.contains("resultado listo"));
    }

    #[test]
    fn panel_is_buried_only_when_a_newer_message_exists() {
        let dir = std::env::temp_dir().join(format!("kaede-tg-buried-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store =
            kaede_core::store::StateStore::open(&dir.join("state.db"), "/tmp", "test-model")
                .unwrap();
        let chat_id = 4242i64;

        // Nothing observed yet: the panel is the newest thing we know about.
        assert!(!tg_panel_is_buried(&store, chat_id, 100));

        // The panel itself is the last message: keep editing it in place.
        note_tg_last_msg(&store, chat_id, 100);
        assert!(!tg_panel_is_buried(&store, chat_id, 100));

        // A newer message (user, step message, command reply) buries the card.
        note_tg_last_msg(&store, chat_id, 101);
        assert!(tg_panel_is_buried(&store, chat_id, 100));

        // Re-posting the panel at the bottom clears the burial.
        note_tg_last_msg(&store, chat_id, 102);
        assert!(!tg_panel_is_buried(&store, chat_id, 102));

        // Older ids never move the watermark backwards.
        note_tg_last_msg(&store, chat_id, 50);
        assert_eq!(tg_last_msg_id(&store, chat_id), Some(102));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn panel_payload_cache_dedupes_unchanged_edits_and_respects_message_id() {
        let chat_id = -987654321i64;
        clear_tg_panel_payload(chat_id);
        assert!(!tg_panel_payload_matches(chat_id, 10, "<b>a</b>", ""));

        record_tg_panel_payload(chat_id, 10, "<b>a</b>", "{\"inline_keyboard\":[]}");
        assert!(tg_panel_payload_matches(chat_id, 10, "<b>a</b>", "{\"inline_keyboard\":[]}"));
        assert!(!tg_panel_payload_matches(chat_id, 11, "<b>a</b>", "{\"inline_keyboard\":[]}"));
        assert!(!tg_panel_payload_matches(chat_id, 10, "<b>b</b>", "{\"inline_keyboard\":[]}"));
        assert!(!tg_panel_payload_matches(chat_id, 10, "<b>a</b>", ""));

        clear_tg_panel_payload(chat_id);
        assert!(!tg_panel_payload_matches(chat_id, 10, "<b>a</b>", "{\"inline_keyboard\":[]}"));
    }

    #[test]
    fn panel_cadences_stay_below_telegram_flood_threshold() {
        let fast = Duration::from_millis(1800);
        assert!(tg_panel_cadence(fast, true, false, true, false) >= Duration::from_secs(4));
        assert!(tg_panel_cadence(fast, false, false, true, false) >= Duration::from_secs(15));
        assert!(tg_panel_cadence(fast, true, true, true, false) >= Duration::from_secs(10));
        assert!(tg_panel_cadence(fast, false, true, true, false) >= Duration::from_secs(20));
        assert!(tg_panel_cadence(fast, true, false, true, true) >= Duration::from_secs(6));
        assert!(tg_flush_min_gap(fast, false, false) >= Duration::from_secs(4));
        assert!(tg_flush_min_gap(fast, false, true) >= Duration::from_millis(4500));
        assert!(tg_flush_min_gap(fast, true, false) >= Duration::from_secs(8));
    }

    #[test]
    fn oversized_multi_question_splits_within_telegram_limit_and_packs_buttons() {
        use kaede_core::protocol::QuestionSpec;
        let long_ctx = format!(
            "AUDITORIA:\n{}",
            "detalle verificado con <tags> & flechas -> estado real en codigo\n".repeat(65)
        );
        assert!(long_ctx.len() > 4096);
        let opts_q1: Vec<String> = (1..=26).map(|i| format!("item-{i}")).collect();
        let pq = PendingQuestion {
            id: "deadbeef".into(),
            session_id: "tg-1".into(),
            context: Some(long_ctx),
            questions: vec![
                QuestionSpec {
                    question: "Que items quieres en el dock?".into(),
                    options: opts_q1,
                    is_multi_select: true,
                },
                QuestionSpec {
                    question: "Como implemento el popover?".into(),
                    options: vec!["A".into(), "B".into(), "C".into()],
                    is_multi_select: false,
                },
                QuestionSpec {
                    question: "Que hago con el sidebar?".into(),
                    options: vec!["Borrar".into(), "Respaldo".into(), "Dejar".into()],
                    is_multi_select: false,
                },
                QuestionSpec {
                    question: "Volumen por app?".into(),
                    options: vec!["Solo activos".into(), "Activos+cerradas".into(), "Reset".into()],
                    is_multi_select: false,
                },
            ],
            created_at: "now".into(),
        };
        let ui = QuestionUi {
            question: pq,
            selections: vec![Vec::new(); 4],
        };
        let (chunks, markup) = render_question_messages(&ui);
        assert!(chunks.len() >= 2, "must split oversized prompt across messages");
        for (idx, c) in chunks.iter().enumerate() {
            let u16_len = utf16_len(c);
            assert!(
                u16_len <= TG_QUESTION_MAX_UTF16,
                "chunk {idx} exceeded budget: {u16_len}"
            );
            assert_eq!(
                c.matches("<blockquote>").count(),
                c.matches("</blockquote>").count(),
                "unbalanced blockquote in chunk {idx}"
            );
            assert_eq!(
                c.matches("<b>").count(),
                c.matches("</b>").count(),
                "unbalanced bold tag in chunk {idx}"
            );
        }
        let joined = chunks.join("\n");
        assert!(joined.contains("item-26"), "last option must not be lost");
        assert!(joined.contains("Volumen por app?"), "last question must not be lost");
        let kb = markup.expect("35 options should still get packed inline buttons");
        let rows = kb["inline_keyboard"].as_array().unwrap();
        let total_btns: usize = rows.iter().map(|r| r.as_array().unwrap().len()).sum();
        assert_eq!(total_btns, 36, "35 toggle buttons + 1 confirm button");
        assert_eq!(rows.last().unwrap()[0]["callback_data"], "qs:deadbeef");
    }

    #[tokio::test]
    async fn send_or_edit_html_markup_returns_err_when_plain_fallback_fails() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for body in [
                r#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse entities"}"#,
                r#"{"ok":false,"error_code":400,"description":"Bad Request: message is too long"}"#,
            ] {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });
        let base = format!("http://{addr}");
        let http = Client::new();
        let res = send_or_edit_html_markup(&http, &base, "sendMessage", 9_000_099, None, "<b>x</b>", None).await;
        assert!(res.is_err(), "failed plain fallback must never return Ok(0)");
    }

    #[tokio::test]
    async fn send_question_prompt_delivers_all_chunks_and_surfaces_permanent_errors() {
        use kaede_core::protocol::QuestionSpec;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let root = std::env::temp_dir().join(format!("kaede-tg-qsend-{}", Uuid::new_v4()));
        let cfg_dir = root.join("cfg");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();
        let paths = kaede_core::paths::KaedePaths {
            config_file: cfg_dir.join("config.toml"),
            env_file: cfg_dir.join(".env"),
            vault_key: cfg_dir.join("vault.key"),
            state_db: data_dir.join("state.db"),
            vault_db: data_dir.join("vault.db"),
            daemon_socket: data_dir.join("kaede.sock"),
            wa_bridge_socket: data_dir.join("wa.sock"),
            wa_data_dir: data_dir.join("wa"),
            blobs_dir: data_dir.join("blobs"),
            config_dir: cfg_dir,
            data_dir,
        };
        let app = DaemonApp::initialize(kaede_core::config::AgentConfig::default(), paths)
            .await
            .unwrap();
        let q_uis: Arc<Mutex<HashMap<String, QuestionUi>>> = Arc::new(Mutex::new(HashMap::new()));
        let q = PendingQuestion {
            id: "qtest123".into(),
            session_id: "tg-qtest".into(),
            context: Some("ctx line\n".repeat(450)),
            questions: vec![QuestionSpec {
                question: "Elegir?".into(),
                options: vec!["Uno".into(), "Dos".into()],
                is_multi_select: false,
            }],
            created_at: "now".into(),
        };

        // 1) Multi-chunk delivery returns ONLY the final message id.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count_srv = Arc::clone(&count);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                let n = count_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let body = format!(r#"{{"ok":true,"result":{{"message_id":{}}}}}"#, 100 + n);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });
        let http = Client::new();
        let base = format!("http://{addr}");
        let out = send_question_prompt(&http, &base, &app, 9_000_101, &q, &q_uis).await;
        let sent = count.load(std::sync::atomic::Ordering::SeqCst);
        assert!(sent >= 2, "expected multi-chunk sends, got {sent}");
        match out {
            QuestionSendOutcome::Delivered(mid) => assert_eq!(mid, 100 + sent as i64),
            other => panic!("expected Delivered, got {other:?}"),
        }

        // 2) Permanent 403 error is reported explicitly instead of swallowed.
        let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener2.accept().await else { break };
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let body = r#"{"ok":false,"error_code":403,"description":"Forbidden: bot was blocked by the user"}"#;
                let resp = format!(
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });
        let base2 = format!("http://{addr2}");
        let out2 = send_question_prompt(&http, &base2, &app, 9_000_102, &q, &q_uis).await;
        match out2 {
            QuestionSendOutcome::Failed(err) => assert!(err.contains("403")),
            other => panic!("expected Failed(403), got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
