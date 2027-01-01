use crate::protocol::{
    ChannelKind, ImageAttachment, InterruptedSession, RouteTarget, SessionMode, SessionSummary,
    StepItem, StoredMessage, ToolCallRecord, UsageMetrics,
};
use anyhow::Context;
use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

/// Binding between an external messaging peer and an active session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelBinding {
    pub channel: String,
    pub peer_id: String,
    pub session_id: String,
    pub pinned: bool,
    pub updated_at: String,
}

/// Lifecycle state of a scheduled job.
///
/// `enabled` alone cannot express "claimed by a worker right now" or "gave up
/// after N failures", so the state machine lives in its own column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ScheduleState {
    /// Waiting for its next run slot.
    #[default]
    Pending,
    /// Claimed by a worker; a turn is in flight.
    Running,
    /// One-shot that already ran successfully.
    Done,
    /// Gave up after exhausting retries.
    Failed,
    /// Cancelled by the user.
    Cancelled,
}

impl ScheduleState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "running" => Self::Running,
            "done" => Self::Done,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Pending,
        }
    }

    /// Single-glyph marker for checklists and chat replies.
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::Pending => "○",
            Self::Running => "◐",
            Self::Done => "✓",
            Self::Failed => "✗",
            Self::Cancelled => "⊘",
        }
    }
}

/// Column list shared by every `schedules` read, so the row mapper stays in sync.
const SCHEDULE_COLUMNS: &str = "id, session_id, prompt, interval_secs, cron_expr, next_run_epoch, \
     last_run_epoch, one_shot, enabled, state, attempts, max_attempts, last_error, claimed_at, \
     created_at, last_result, runs";

/// Scheduled cron or one-shot task stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledJob {
    pub id: String,
    pub session_id: String,
    pub prompt: String,
    pub interval_secs: Option<i64>,
    #[serde(default)]
    pub cron_expr: Option<String>,
    pub next_run_epoch: i64,
    pub last_run_epoch: Option<i64>,
    pub one_shot: bool,
    pub enabled: bool,
    /// Lifecycle state; see [`ScheduleState`].
    #[serde(default)]
    pub state: ScheduleState,
    /// Consecutive failed attempts since the last success.
    #[serde(default)]
    pub attempts: u32,
    /// Give up after this many consecutive failures. 0 = never give up.
    #[serde(default)]
    pub max_attempts: u32,
    /// Last failure message, cleared on success.
    #[serde(default)]
    pub last_error: Option<String>,
    /// Epoch at which a worker claimed the job; used to reclaim orphans.
    #[serde(default)]
    pub claimed_at: Option<i64>,
    #[serde(default)]
    pub created_at: i64,
    /// Short excerpt of the last successful result, for `/schedule` listings.
    #[serde(default)]
    pub last_result: Option<String>,
    /// How many times the job actually ran to completion.
    #[serde(default)]
    pub runs: u32,
}

fn map_schedule_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ScheduledJob> {
    Ok(ScheduledJob {
        id: r.get(0)?,
        session_id: r.get(1)?,
        prompt: r.get(2)?,
        interval_secs: r.get(3)?,
        cron_expr: r.get(4)?,
        next_run_epoch: r.get(5)?,
        last_run_epoch: r.get(6)?,
        one_shot: r.get::<_, i32>(7)? != 0,
        enabled: r.get::<_, i32>(8)? != 0,
        state: ScheduleState::from_str_lossy(&r.get::<_, String>(9)?),
        attempts: r.get::<_, i64>(10)?.max(0) as u32,
        max_attempts: r.get::<_, i64>(11)?.max(0) as u32,
        last_error: r.get(12)?,
        claimed_at: r.get(13)?,
        created_at: r.get(14)?,
        last_result: r.get(15)?,
        runs: r.get::<_, i64>(16)?.max(0) as u32,
    })
}

/// Generate a collision-free short session identifier (`<prefix>-MMDDHHMM-xxxx`).
pub fn generate_session_id(prefix: &str) -> String {
    let clean = prefix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect::<String>();
    let tag = if clean.is_empty() { "s" } else { clean.as_str() };
    let short = Uuid::new_v4().simple().to_string();
    format!("{}-{}-{}", tag, Utc::now().format("%m%d%H%M"), &short[..4])
}

/// Thread-safe SQLite WAL persistence store for shared sessions, messages, and schedules.
#[derive(Clone)]
pub struct StateStore {
    conn: Arc<Mutex<Connection>>,
}

impl StateStore {
    /// Open or initialize the SQLite database with WAL mode enabled.
    pub fn open(path: &Path, default_cwd: &str, default_model: &str) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open state db at {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;
             PRAGMA busy_timeout=5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                cwd TEXT NOT NULL,
                model TEXT NOT NULL,
                route_json TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                reasoning TEXT NOT NULL DEFAULT '',
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                tool_call_id TEXT,
                tool_name TEXT,
                images_json TEXT NOT NULL DEFAULT '[]',
                preflight_context TEXT,
                source_channel TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
            CREATE TABLE IF NOT EXISTS channel_bindings (
                channel TEXT NOT NULL,
                peer_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (channel, peer_id)
            );
            CREATE TABLE IF NOT EXISTS schedules (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                prompt TEXT NOT NULL,
                interval_secs INTEGER,
                cron_expr TEXT,
                next_run_epoch INTEGER NOT NULL,
                last_run_epoch INTEGER,
                one_shot INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                last_error TEXT,
                claimed_at INTEGER,
                created_at INTEGER NOT NULL DEFAULT 0,
                last_result TEXT,
                runs INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;

        // Backwards-compatible SQLite schema migrations.
        for stmt in [
            "ALTER TABLE sessions ADD COLUMN steps_json TEXT NOT NULL DEFAULT '[]'",
            "ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'build'",
            "ALTER TABLE channel_bindings ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE schedules ADD COLUMN cron_expr TEXT",
            "ALTER TABLE schedules ADD COLUMN state TEXT NOT NULL DEFAULT 'pending'",
            "ALTER TABLE schedules ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE schedules ADD COLUMN max_attempts INTEGER NOT NULL DEFAULT 3",
            "ALTER TABLE schedules ADD COLUMN last_error TEXT",
            "ALTER TABLE schedules ADD COLUMN claimed_at INTEGER",
            "ALTER TABLE schedules ADD COLUMN created_at INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE schedules ADD COLUMN last_result TEXT",
            "ALTER TABLE schedules ADD COLUMN runs INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN last_prompt_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN last_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN last_context_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN resume_attempts INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN in_progress INTEGER NOT NULL DEFAULT 0",
        ] {
            let _ = conn.execute(stmt, []);
        }

        let store = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        store.ensure_session("main", "Global Session", default_cwd, default_model)?;
        Ok(store)
    }

    pub fn ensure_session(
        &self,
        session_id: &str,
        title: &str,
        cwd: &str,
        model: &str,
    ) -> anyhow::Result<SessionSummary> {
        let now = Utc::now().to_rfc3339();
        let route_json = serde_json::to_string(&RouteTarget::default())?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR IGNORE INTO sessions
             (id, title, cwd, model, route_json, steps_json, mode, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, '[]', 'build', ?6, ?7)",
            params![session_id, title, cwd, model, route_json, now, now],
        )?;
        drop(conn);
        self.get_session(session_id)?
            .context("session missing immediately after insert")
    }

    pub fn create_fresh_session(
        &self,
        prefix: &str,
        title: Option<&str>,
        cwd: &str,
        model: &str,
    ) -> anyhow::Result<SessionSummary> {
        let id = generate_session_id(prefix);
        let label = title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let dir_name = Path::new(cwd)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("session");
                format!("{} ({})", dir_name, &id)
            });
        self.ensure_session(&id, &label, cwd, model)
    }

    fn row_to_session(r: &rusqlite::Row<'_>) -> rusqlite::Result<SessionSummary> {
        let route_raw: String = r.get(4)?;
        let route: RouteTarget = serde_json::from_str(&route_raw).unwrap_or_default();
        let steps_raw: String = r.get(10)?;
        let steps: Vec<StepItem> = serde_json::from_str(&steps_raw).unwrap_or_default();
        let mode_raw: String = r.get(11)?;
        let mode = match mode_raw.as_str() {
            "plan" => SessionMode::Plan,
            _ => SessionMode::Build,
        };
        Ok(SessionSummary {
            id: r.get(0)?,
            title: r.get(1)?,
            cwd: r.get(2)?,
            model: r.get(3)?,
            route,
            usage: UsageMetrics {
                input_tokens: r.get::<_, i64>(5)? as u64,
                output_tokens: r.get::<_, i64>(6)? as u64,
                cache_read_tokens: r.get::<_, i64>(7)? as u64,
                cache_write_tokens: r.get::<_, i64>(8)? as u64,
                reasoning_tokens: r.get::<_, i64>(9)? as u64,
                last_prompt_tokens: r.get::<_, i64>(15)? as u64,
                last_cache_read_tokens: r.get::<_, i64>(16)? as u64,
                last_context_tokens: r.get::<_, i64>(17)? as u64,
            },
            steps,
            mode,
            created_at: r.get(12)?,
            updated_at: r.get(13)?,
            message_count: r.get::<_, i64>(14)? as usize,
        })
    }

    const SESSION_COLUMNS: &'static str = "
        s.id, s.title, s.cwd, s.model, s.route_json,
        s.input_tokens, s.output_tokens, s.cache_read_tokens,
        s.cache_write_tokens, s.reasoning_tokens,
        s.steps_json, s.mode, s.created_at, s.updated_at,
        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS cnt,
        s.last_prompt_tokens, s.last_cache_read_tokens, s.last_context_tokens";

    pub fn get_session(&self, session_id: &str) -> anyhow::Result<Option<SessionSummary>> {
        let conn = self.conn.lock().unwrap();
        let sql = format!("SELECT {} FROM sessions s WHERE s.id = ?1", Self::SESSION_COLUMNS);
        let row = conn
            .query_row(&sql, params![session_id], Self::row_to_session)
            .optional()?;
        Ok(row)
    }

    pub fn get_latest_session(&self) -> anyhow::Result<Option<SessionSummary>> {
        let conn = self.conn.lock().unwrap();
        let sql = format!(
            "SELECT {} FROM sessions s ORDER BY CASE WHEN cnt > 0 THEN 0 ELSE 1 END, s.updated_at DESC LIMIT 1",
            Self::SESSION_COLUMNS
        );
        let row = conn.query_row(&sql, [], Self::row_to_session).optional()?;
        Ok(row)
    }

    pub fn list_sessions(&self) -> anyhow::Result<Vec<SessionSummary>> {
        let conn = self.conn.lock().unwrap();
        let sql = format!("SELECT {} FROM sessions s ORDER BY s.updated_at DESC", Self::SESSION_COLUMNS);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map([], Self::row_to_session)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Sessions whose last turn never finished (daemon restart, crash, or kill).
    ///
    /// A session counts as interrupted when it was actively marked `in_progress`, when its
    /// newest message is not a terminal assistant reply, or when tool calls remain unanswered.
    ///
    /// Sessions created with a `cli-` prefix are shared between ephemeral one-shot CLI invocations
    /// and interactive TUI sessions: only `cli-` sessions with persistent interactive channels
    /// (`tui`, `telegram`, `discord`, `whatsapp`) are eligible for auto-resume.
    pub fn list_interrupted_sessions(
        &self,
        max_attempts: u32,
    ) -> anyhow::Result<Vec<InterruptedSession>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT s.id, s.title, s.cwd, s.steps_json, s.updated_at, s.resume_attempts,
                    s.in_progress, m.role, m.tool_calls_json
             FROM sessions s
             LEFT JOIN messages m ON m.id = (
                 SELECT MAX(id) FROM messages WHERE session_id = s.id
             )
             WHERE (
                   s.id NOT LIKE 'cli-%'
                   OR EXISTS (
                       SELECT 1 FROM messages pm
                       WHERE pm.session_id = s.id
                         AND pm.source_channel IN ('tui', 'telegram', 'discord', 'whatsapp')
                   )
               )
             ORDER BY s.updated_at DESC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, Option<String>>(7)?,
                    r.get::<_, Option<String>>(8)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut out = Vec::new();
        for (id, title, cwd, steps_raw, updated_at, attempts, in_progress, last_role, tool_calls_raw) in rows {
            let attempts = attempts.max(0) as u32;
            // max_attempts == 0 significa sin limite: la sesion se reanuda
            // siempre, por muchos reinicios que haya sufrido. Es el mismo
            // convenio que max_turns y background_wait_max_secs.
            if max_attempts > 0 && attempts >= max_attempts {
                continue;
            }
            let steps: Vec<StepItem> = serde_json::from_str(&steps_raw).unwrap_or_default();
            let pending_steps: Vec<StepItem> = crate::steps::extract_open_subtrees(&steps);
            let pending_node_count = crate::steps::collect_pending_nodes(&steps).len();

            let mut reasons: Vec<String> = Vec::new();
            match last_role.as_deref() {
                None => {
                    if in_progress == 0 {
                        continue; // empty idle session
                    }
                    reasons.push("la sesión tenía un turno inicial en curso".to_string());
                }
                Some("assistant") => {
                    let has_calls = tool_calls_raw
                        .as_deref()
                        .map(|raw| {
                            serde_json::from_str::<Vec<ToolCallRecord>>(raw)
                                .map(|v| !v.is_empty())
                                .unwrap_or(false)
                        })
                        .unwrap_or(false);
                    if has_calls {
                        reasons.push(
                            "el último mensaje del asistente quedó con tool calls sin ejecutar"
                                .to_string(),
                        );
                    } else if in_progress != 0 {
                        reasons.push("el turno seguía marcado activo al cerrarse el daemon".to_string());
                    }
                }
                Some("user") => {
                    reasons.push("el turno se cortó antes de responder al último mensaje".to_string())
                }
                Some("tool") => {
                    reasons.push("el turno se cortó tras ejecutar herramientas".to_string())
                }
                Some(_) => {
                    if in_progress != 0 {
                        reasons.push("el turno seguía activo al cerrarse el daemon".to_string());
                    }
                }
            }
            // Open checklist items only enrich the prompt: a terminal assistant reply means the
            // turn finished, even if the agent left the checklist dirty.
            if !reasons.is_empty() && !pending_steps.is_empty() {
                reasons.push(format!(
                    "checklist con {} paso(s) sin terminar",
                    pending_node_count.max(pending_steps.len())
                ));
            }
            if reasons.is_empty() {
                continue;
            }
            out.push(InterruptedSession {
                session_id: id,
                title,
                cwd,
                reason: reasons.join("; "),
                last_role: last_role.unwrap_or_default(),
                pending_steps,
                resume_attempts: attempts,
                updated_at,
            });
        }
        Ok(out)
    }

    /// Persist whether a turn is currently actively running for crash/restart detection.
    pub fn mark_turn_in_progress(&self, session_id: &str, active: bool) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let flag = if active { 1i64 } else { 0i64 };
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET in_progress = ?1, updated_at = ?2 WHERE id = ?3",
            params![flag, now, session_id],
        )?;
        Ok(())
    }

    /// Fill synthetic `tool` results for any unanswered `tool_calls` left by a mid-execution daemon stop.
    pub fn repair_dangling_tool_calls(&self, session_id: &str) -> anyhow::Result<usize> {
        let msgs = self.get_messages(session_id, Some(32))?;
        let Some((ast_idx, ast_msg)) = msgs
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role != "tool")
            .filter(|(_, m)| m.role == "assistant" && !m.tool_calls.is_empty())
        else {
            return Ok(0);
        };

        let answered: std::collections::HashSet<&str> = msgs[ast_idx + 1..]
            .iter()
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();
        let mut repaired = 0usize;
        for tc in &ast_msg.tool_calls {
            if answered.contains(tc.id.as_str()) {
                continue;
            }
            let args_preview: String = tc.arguments.chars().take(320).collect();
            let text = format!(
                "[Interrumpido: kaede-agentd se detuvo o reinició mientras se ejecutaba '{}' ({}). El nuevo proceso ya está activo; comprueba el resultado real en el sistema antes de repetir esta operación.]",
                tc.name, args_preview
            );
            self.append_message(
                session_id,
                "tool",
                &text,
                "",
                &[],
                Some(&tc.id),
                Some(&tc.name),
                &[],
                None,
                ast_msg.source_channel,
            )?;
            repaired += 1;
        }
        Ok(repaired)
    }

    /// Return concise summaries of recent tool executions/messages before an interruption.
    pub fn recent_turn_actions(&self, session_id: &str, max_items: usize) -> anyhow::Result<Vec<String>> {
        let msgs = self.get_messages(session_id, Some(24))?;
        let mut tool_args_by_id: std::collections::HashMap<String, (String, String)> =
            std::collections::HashMap::new();
        for m in &msgs {
            for tc in &m.tool_calls {
                let preview: String = tc.arguments.chars().take(140).collect();
                tool_args_by_id.insert(tc.id.clone(), (tc.name.clone(), preview));
            }
        }
        let mut lines = Vec::new();
        for m in msgs.iter().rev() {
            if lines.len() >= max_items {
                break;
            }
            match m.role.as_str() {
                "tool" => {
                    let name = m.tool_name.as_deref().unwrap_or("tool");
                    let args = m
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| tool_args_by_id.get(id))
                        .map(|(_, a)| a.as_str())
                        .unwrap_or("");
                    let out_snip: String = m
                        .content
                        .lines()
                        .take(2)
                        .collect::<Vec<_>>()
                        .join(" / ")
                        .chars()
                        .take(150)
                        .collect();
                    lines.push(format!("- {name} {args} -> {out_snip}"));
                }
                "user" => {
                    let u_snip: String = m.content.chars().take(120).collect();
                    lines.push(format!("- [user] {u_snip}"));
                }
                _ => {}
            }
        }
        lines.reverse();
        Ok(lines)
    }

    /// Return the role of the latest message persisted in `session_id`.
    pub fn tail_role(&self, session_id: &str) -> anyhow::Result<Option<String>> {
        let conn = self.conn.lock().unwrap();
        let role = conn
            .query_row(
                "SELECT role FROM messages WHERE session_id = ?1 ORDER BY id DESC LIMIT 1",
                params![session_id],
                |r| r.get::<_, String>(0),
            )
            .optional()?;
        Ok(role)
    }

    /// Return the most recent user-facing originating channel for a session (Telegram, Discord, WhatsApp, TUI, CLI).
    pub fn last_user_channel(&self, session_id: &str) -> anyhow::Result<Option<ChannelKind>> {
        let conn = self.conn.lock().unwrap();
        let raw = conn
            .query_row(
                "SELECT source_channel FROM messages
                 WHERE session_id = ?1
                   AND source_channel NOT IN ('system', 'subagent', 'cron')
                 ORDER BY id DESC LIMIT 1",
                params![session_id],
                |r| r.get::<_, String>(0),
            )
            .optional()?;
        Ok(raw.map(|s| match s.as_str() {
            "tui" => ChannelKind::Tui,
            "cli" => ChannelKind::Cli,
            "telegram" => ChannelKind::Telegram,
            "discord" => ChannelKind::Discord,
            "whatsapp" => ChannelKind::WhatsApp,
            "cron" => ChannelKind::Cron,
            "subagent" => ChannelKind::Subagent,
            _ => ChannelKind::System,
        }))
    }

    /// Increment the auto-resume counter and return the new value.
    pub fn bump_resume_attempts(&self, session_id: &str) -> anyhow::Result<u32> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET resume_attempts = resume_attempts + 1 WHERE id = ?1",
            params![session_id],
        )?;
        let n: i64 = conn.query_row(
            "SELECT resume_attempts FROM sessions WHERE id = ?1",
            params![session_id],
            |r| r.get(0),
        )?;
        Ok(n.max(0) as u32)
    }

    /// Clear the auto-resume counter once a turn completes normally.
    pub fn reset_resume_attempts(&self, session_id: &str) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET resume_attempts = 0 WHERE id = ?1 AND resume_attempts != 0",
            params![session_id],
        )?;
        Ok(())
    }

    pub fn set_kv(&self, key: &str, value: &str) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO kv_state (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn get_kv(&self, key: &str) -> anyhow::Result<Option<String>> {
        let conn = self.conn.lock().unwrap();
        let val = conn
            .query_row("SELECT value FROM kv_state WHERE key = ?1", params![key], |r| r.get(0))
            .optional()?;
        Ok(val)
    }

    pub fn delete_kv(&self, key: &str) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute("DELETE FROM kv_state WHERE key = ?1", params![key])?;
        Ok(())
    }

    pub fn list_kv_prefix(&self, prefix: &str) -> anyhow::Result<Vec<(String, String)>> {
        let conn = self.conn.lock().unwrap();
        let pattern = format!("{prefix}%");
        let mut stmt = conn.prepare("SELECT key, value FROM kv_state WHERE key LIKE ?1")?;
        let rows = stmt
            .query_map(params![pattern], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn update_session_cwd(&self, session_id: &str, cwd: &str) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET cwd = ?1, updated_at = ?2 WHERE id = ?3",
            params![cwd, now, session_id],
        )?;
        Ok(())
    }

    pub fn update_session_model(&self, session_id: &str, model: &str) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET model = ?1, updated_at = ?2 WHERE id = ?3",
            params![model, now, session_id],
        )?;
        Ok(())
    }

    /// Set the model on every session (global model switch).
    pub fn update_all_sessions_model(&self, model: &str) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET model = ?1, updated_at = ?2",
            params![model, now],
        )?;
        Ok(())
    }

    pub fn update_session_route(&self, session_id: &str, route: &RouteTarget) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let raw = serde_json::to_string(route)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET route_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![raw, now, session_id],
        )?;
        Ok(())
    }

    pub fn update_session_steps(&self, session_id: &str, steps: &[StepItem]) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let raw = serde_json::to_string(steps)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET steps_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![raw, now, session_id],
        )?;
        Ok(())
    }

    pub fn update_session_mode(&self, session_id: &str, mode: SessionMode) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET mode = ?1, updated_at = ?2 WHERE id = ?3",
            params![mode.as_str(), now, session_id],
        )?;
        Ok(())
    }

    pub fn update_session_title(&self, session_id: &str, title: &str) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![title, now, session_id],
        )?;
        Ok(())
    }

    pub fn add_usage(&self, session_id: &str, usage: &UsageMetrics) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let last_prompt = if usage.last_prompt_tokens > 0 {
            usage.last_prompt_tokens
        } else {
            usage.total_prompt_tokens()
        };
        let last_cached = if usage.last_prompt_tokens > 0 {
            usage.last_cache_read_tokens.min(last_prompt)
        } else {
            usage.cache_read_tokens.min(last_prompt)
        };
        let last_ctx = if usage.last_context_tokens > 0 {
            usage.last_context_tokens
        } else {
            last_prompt + usage.output_tokens
        };
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE sessions SET
                input_tokens = input_tokens + ?1,
                output_tokens = output_tokens + ?2,
                cache_read_tokens = cache_read_tokens + ?3,
                cache_write_tokens = cache_write_tokens + ?4,
                reasoning_tokens = reasoning_tokens + ?5,
                last_prompt_tokens = CASE WHEN ?6 > 0 THEN ?6 ELSE last_prompt_tokens END,
                last_cache_read_tokens = CASE WHEN ?6 > 0 THEN ?7 ELSE last_cache_read_tokens END,
                last_context_tokens = CASE WHEN ?8 > 0 THEN ?8 ELSE last_context_tokens END,
                updated_at = ?9
             WHERE id = ?10",
            params![
                usage.input_tokens as i64,
                usage.output_tokens as i64,
                usage.cache_read_tokens as i64,
                usage.cache_write_tokens as i64,
                usage.reasoning_tokens as i64,
                last_prompt as i64,
                last_cached as i64,
                last_ctx as i64,
                now,
                session_id
            ],
        )?;
        Ok(())
    }

    /// Append a message into the session history without mutating prior messages.
    #[allow(clippy::too_many_arguments)]
    pub fn append_message(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        reasoning: &str,
        tool_calls: &[ToolCallRecord],
        tool_call_id: Option<&str>,
        tool_name: Option<&str>,
        images: &[ImageAttachment],
        preflight_context: Option<&str>,
        source_channel: ChannelKind,
    ) -> anyhow::Result<StoredMessage> {
        let now = Utc::now().to_rfc3339();
        let tc_json = serde_json::to_string(tool_calls)?;
        let img_json = serde_json::to_string(images)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO messages
             (session_id, role, content, reasoning, tool_calls_json, tool_call_id, tool_name,
              images_json, preflight_context, source_channel, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                session_id,
                role,
                content,
                reasoning,
                tc_json,
                tool_call_id,
                tool_name,
                img_json,
                preflight_context,
                source_channel.as_str(),
                now
            ],
        )?;
        let id = conn.last_insert_rowid();
        conn.execute(
            "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        )?;
        Ok(StoredMessage {
            id,
            session_id: session_id.to_string(),
            role: role.to_string(),
            content: content.to_string(),
            reasoning: reasoning.to_string(),
            tool_calls: tool_calls.to_vec(),
            tool_call_id: tool_call_id.map(str::to_string),
            tool_name: tool_name.map(str::to_string),
            images: images.to_vec(),
            preflight_context: preflight_context.map(str::to_string),
            source_channel,
            created_at: now,
        })
    }

    /// Fetch messages in chronological order (optionally capped to the last `limit`).
    pub fn get_messages(&self, session_id: &str, limit: Option<usize>) -> anyhow::Result<Vec<StoredMessage>> {
        let conn = self.conn.lock().unwrap();
        let sql = match limit {
            Some(n) => format!(
                "SELECT id, session_id, role, content, reasoning, tool_calls_json, tool_call_id,
                        tool_name, images_json, preflight_context, source_channel, created_at
                 FROM (
                     SELECT * FROM messages WHERE session_id = ?1 ORDER BY id DESC LIMIT {}
                 ) ORDER BY id ASC",
                n
            ),
            None => "SELECT id, session_id, role, content, reasoning, tool_calls_json, tool_call_id,
                            tool_name, images_json, preflight_context, source_channel, created_at
                     FROM messages WHERE session_id = ?1 ORDER BY id ASC"
                .to_string(),
        };
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(params![session_id], |r| {
                let tc_raw: String = r.get(5)?;
                let img_raw: String = r.get(8)?;
                let ch_raw: String = r.get(10)?;
                let source_channel = match ch_raw.as_str() {
                    "tui" => ChannelKind::Tui,
                    "cli" => ChannelKind::Cli,
                    "telegram" => ChannelKind::Telegram,
                    "discord" => ChannelKind::Discord,
                    "whatsapp" => ChannelKind::WhatsApp,
                    "cron" => ChannelKind::Cron,
                    "subagent" => ChannelKind::Subagent,
                    _ => ChannelKind::System,
                };
                Ok(StoredMessage {
                    id: r.get(0)?,
                    session_id: r.get(1)?,
                    role: r.get(2)?,
                    content: r.get(3)?,
                    reasoning: r.get(4)?,
                    tool_calls: serde_json::from_str(&tc_raw).unwrap_or_default(),
                    tool_call_id: r.get(6)?,
                    tool_name: r.get(7)?,
                    images: serde_json::from_str(&img_raw).unwrap_or_default(),
                    preflight_context: r.get(9)?,
                    source_channel,
                    created_at: r.get(11)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetch the text content of the latest `user` message in `session_id`.
    pub fn latest_user_prompt(&self, session_id: &str) -> Option<String> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT content FROM messages
             WHERE session_id = ?1 AND role = 'user'
             ORDER BY id DESC LIMIT 1",
            params![session_id],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .ok()
        .flatten()
    }

    /// Refresh the `preflight_context` stored on the latest `user` message in `session_id`
    /// after mid-turn memory/workflow mutations so the trailing system context never serves stale revisions.
    pub fn update_latest_preflight_context(
        &self,
        session_id: &str,
        preflight_context: Option<&str>,
    ) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE messages SET preflight_context = ?1
             WHERE id = (
                 SELECT id FROM messages
                 WHERE session_id = ?2 AND role = 'user'
                 ORDER BY id DESC LIMIT 1
             )",
            params![preflight_context, session_id],
        )?;
        Ok(())
    }

    /// Replace older messages before the tail with a single summary message during compaction.
    pub fn compact_session_history(&self, session_id: &str, summary: &str, keep_last_n: usize) -> anyhow::Result<usize> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        let all_ids: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY id ASC")?;
            stmt.query_map(params![session_id], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        if all_ids.len() <= keep_last_n + 1 {
            return Ok(0);
        }
        let cutoff_idx = all_ids.len() - keep_last_n;
        let cutoff_id = all_ids[cutoff_idx];
        let deleted = tx.execute(
            "DELETE FROM messages WHERE session_id = ?1 AND id < ?2",
            params![session_id, cutoff_id],
        )?;
        let now = Utc::now().to_rfc3339();
        // Insert summary just before kept tail by shifting or inserting with id < cutoff_id.
        let summary_id = cutoff_id - 1;
        tx.execute(
            "INSERT INTO messages
             (id, session_id, role, content, reasoning, tool_calls_json, tool_call_id, tool_name,
              images_json, preflight_context, source_channel, created_at)
             VALUES (?1, ?2, 'user', ?3, '', '[]', NULL, NULL, '[]', NULL, 'system', ?4)",
            params![
                summary_id,
                session_id,
                format!("[Compacted Session Summary]\n{}", summary),
                now
            ],
        )?;
        tx.commit()?;
        Ok(deleted)
    }

    /// Delete the last `turns` user turns (each from its user message onward).
    pub fn rewind_session(
        &self,
        session_id: &str,
        turns: usize,
    ) -> anyhow::Result<(usize, Option<String>)> {
        let keep_turns = turns.max(1);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        let user_rows: Vec<(i64, String)> = {
            let mut stmt = tx.prepare(
                "SELECT id, content FROM messages WHERE session_id = ?1 AND role = 'user' ORDER BY id DESC LIMIT ?2",
            )?;
            stmt.query_map(params![session_id, keep_turns as i64], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };
        let Some((cutoff_id, preview)) = user_rows.last().cloned() else {
            return Ok((0, None));
        };
        let deleted = tx.execute(
            "DELETE FROM messages WHERE session_id = ?1 AND id >= ?2",
            params![session_id, cutoff_id],
        )?;
        let now = Utc::now().to_rfc3339();
        tx.execute(
            "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
            params![now, session_id],
        )?;
        tx.commit()?;
        let short_preview: String = preview.chars().take(120).collect();
        Ok((deleted, Some(short_preview)))
    }

    /// Bind an external peer (e.g. Telegram chat ID or WhatsApp JID) to a session ID.
    pub fn set_channel_binding(
        &self,
        channel: ChannelKind,
        peer_id: &str,
        session_id: &str,
        pinned: bool,
    ) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO channel_bindings (channel, peer_id, session_id, pinned, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(channel, peer_id) DO UPDATE SET
                session_id = excluded.session_id,
                pinned = excluded.pinned,
                updated_at = excluded.updated_at",
            params![channel.as_str(), peer_id, session_id, pinned as i32, now],
        )?;
        Ok(())
    }

    pub fn get_channel_binding(&self, channel: ChannelKind, peer_id: &str) -> anyhow::Result<Option<String>> {
        let conn = self.conn.lock().unwrap();
        let val = conn
            .query_row(
                "SELECT session_id FROM channel_bindings WHERE channel = ?1 AND peer_id = ?2",
                params![channel.as_str(), peer_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val)
    }

    pub fn get_channel_binding_detail(
        &self,
        channel: ChannelKind,
        peer_id: &str,
    ) -> anyhow::Result<Option<ChannelBinding>> {
        let conn = self.conn.lock().unwrap();
        let val = conn
            .query_row(
                "SELECT channel, peer_id, session_id, pinned, updated_at
                 FROM channel_bindings WHERE channel = ?1 AND peer_id = ?2",
                params![channel.as_str(), peer_id],
                |r| {
                    Ok(ChannelBinding {
                        channel: r.get(0)?,
                        peer_id: r.get(1)?,
                        session_id: r.get(2)?,
                        pinned: r.get::<_, i32>(3)? != 0,
                        updated_at: r.get(4)?,
                    })
                },
            )
            .optional()?;
        Ok(val)
    }

    pub fn remove_channel_binding(&self, channel: ChannelKind, peer_id: &str) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "DELETE FROM channel_bindings WHERE channel = ?1 AND peer_id = ?2",
            params![channel.as_str(), peer_id],
        )?;
        Ok(())
    }

    pub fn list_bindings_for_session(&self, session_id: &str) -> anyhow::Result<Vec<(String, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT channel, peer_id FROM channel_bindings WHERE session_id = ?1",
        )?;
        let rows = stmt
            .query_map(params![session_id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn add_schedule(&self, job: &ScheduledJob) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        let created_at = if job.created_at > 0 {
            job.created_at
        } else {
            Utc::now().timestamp()
        };
        conn.execute(
            "INSERT OR REPLACE INTO schedules
             (id, session_id, prompt, interval_secs, cron_expr, next_run_epoch, last_run_epoch,
              one_shot, enabled, state, attempts, max_attempts, last_error, claimed_at,
              created_at, last_result, runs)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            params![
                job.id,
                job.session_id,
                job.prompt,
                job.interval_secs,
                job.cron_expr,
                job.next_run_epoch,
                job.last_run_epoch,
                job.one_shot as i32,
                job.enabled as i32,
                job.state.as_str(),
                job.attempts as i64,
                job.max_attempts as i64,
                job.last_error,
                job.claimed_at,
                created_at,
                job.last_result,
                job.runs as i64
            ],
        )?;
        Ok(())
    }

    /// Atomically claim every job whose slot has arrived.
    ///
    /// The `UPDATE ... RETURNING` runs as a single statement, so two workers
    /// polling at the same instant can never both claim the same row: the
    /// second one sees `state = 'running'` and skips it. This replaces the old
    /// read-then-write pair, which had a real double-run window.
    pub fn claim_due_schedules(&self, now_epoch: i64) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "UPDATE schedules
             SET state = 'running', claimed_at = ?1
             WHERE enabled = 1 AND state = 'pending' AND next_run_epoch <= ?1
             RETURNING {SCHEDULE_COLUMNS}"
        ))?;
        let rows = stmt
            .query_map(params![now_epoch], map_schedule_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Read-only view of due jobs, without claiming them.
    pub fn due_schedules(&self, now_epoch: i64) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "SELECT {SCHEDULE_COLUMNS} FROM schedules
             WHERE enabled = 1 AND state = 'pending' AND next_run_epoch <= ?1"
        ))?;
        let rows = stmt
            .query_map(params![now_epoch], map_schedule_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Record a successful run and schedule the next slot.
    ///
    /// Only called *after* the turn actually finished, so a crash mid-turn
    /// leaves the job in `running` where [`Self::reclaim_orphan_schedules`]
    /// can pick it up instead of silently losing it.
    pub fn mark_schedule_succeeded(
        &self,
        job: &ScheduledJob,
        now_epoch: i64,
        next_run_epoch: Option<i64>,
        result_excerpt: Option<&str>,
    ) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        let excerpt = result_excerpt.map(|s| s.chars().take(400).collect::<String>());
        if job.one_shot {
            conn.execute(
                "UPDATE schedules
                 SET state = 'done', enabled = 0, last_run_epoch = ?1, claimed_at = NULL,
                     attempts = 0, last_error = NULL, last_result = ?2, runs = runs + 1
                 WHERE id = ?3",
                params![now_epoch, excerpt, job.id],
            )?;
        } else {
            let next = next_run_epoch.unwrap_or_else(|| {
                let interval = job.interval_secs.unwrap_or(3600).max(10);
                now_epoch + interval
            });
            conn.execute(
                "UPDATE schedules
                 SET state = 'pending', last_run_epoch = ?1, next_run_epoch = ?2, claimed_at = NULL,
                     attempts = 0, last_error = NULL, last_result = ?3, runs = runs + 1
                 WHERE id = ?4",
                params![now_epoch, next, excerpt, job.id],
            )?;
        }
        Ok(())
    }

    /// Record a failed run: retry with backoff, or give up once `max_attempts`
    /// consecutive failures pile up.
    ///
    /// Returns `true` when the job will be retried, `false` when it was parked
    /// as `failed`.
    pub fn mark_schedule_failed(
        &self,
        job: &ScheduledJob,
        now_epoch: i64,
        error: &str,
    ) -> anyhow::Result<bool> {
        let conn = self.conn.lock().unwrap();
        let attempts = job.attempts.saturating_add(1);
        let max_attempts = job.max_attempts;
        let give_up = max_attempts > 0 && attempts >= max_attempts;
        let err_excerpt: String = error.chars().take(400).collect();

        if give_up {
            conn.execute(
                "UPDATE schedules
                 SET state = 'failed', enabled = 0, claimed_at = NULL, attempts = ?1,
                     last_error = ?2, last_run_epoch = ?3
                 WHERE id = ?4",
                params![attempts as i64, err_excerpt, now_epoch, job.id],
            )?;
            return Ok(false);
        }

        // Exponential backoff: 60s, 120s, 240s... capped at 1h. A cron job keeps
        // its own cadence as the floor so a retry never fires before the next
        // legitimate slot. `attempts` ya viene incrementado, asi que el primer
        // reintento usa 2^0 = 1 -> 60s.
        let backoff = 60i64
            .saturating_mul(1i64 << attempts.saturating_sub(1).min(6))
            .min(3600);
        let retry_at = now_epoch + backoff;
        let next_run = if job.cron_expr.is_some() {
            job.next_run_epoch.max(retry_at)
        } else {
            retry_at
        };
        conn.execute(
            "UPDATE schedules
             SET state = 'pending', claimed_at = NULL, attempts = ?1, last_error = ?2,
                 next_run_epoch = ?3, last_run_epoch = ?4
             WHERE id = ?5",
            params![attempts as i64, err_excerpt, next_run, now_epoch, job.id],
        )?;
        Ok(true)
    }

    /// Recover jobs stuck in `running` because the daemon died mid-turn.
    ///
    /// A claim older than `stale_after_secs` is considered abandoned. The job
    /// goes back to `pending` with its attempt counter bumped, so a job that
    /// reliably crashes the daemon still eventually parks as `failed` instead
    /// of looping forever.
    pub fn reclaim_orphan_schedules(
        &self,
        now_epoch: i64,
        stale_after_secs: i64,
    ) -> anyhow::Result<Vec<ScheduledJob>> {
        let cutoff = now_epoch - stale_after_secs.max(60);
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "UPDATE schedules
             SET state = 'pending', claimed_at = NULL,
                 attempts = attempts + 1,
                 last_error = 'interrumpido: el daemon se detuvo durante la ejecución'
             WHERE state = 'running' AND (claimed_at IS NULL OR claimed_at <= ?1)
             RETURNING {SCHEDULE_COLUMNS}"
        ))?;
        let rows = stmt
            .query_map(params![cutoff], map_schedule_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_schedule(&self, id: &str) -> anyhow::Result<Option<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "SELECT {SCHEDULE_COLUMNS} FROM schedules WHERE id = ?1"
        ))?;
        let row = stmt
            .query_row(params![id], map_schedule_row)
            .optional()?;
        Ok(row)
    }

    pub fn list_schedules(&self) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "SELECT {SCHEDULE_COLUMNS} FROM schedules ORDER BY next_run_epoch ASC"
        ))?;
        let rows = stmt
            .query_map([], map_schedule_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Active jobs only: pending or running. This is what `/schedule` shows by
    /// default, so finished one-shots stop cluttering the list.
    pub fn list_active_schedules(&self) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "SELECT {SCHEDULE_COLUMNS} FROM schedules
             WHERE state IN ('pending', 'running') ORDER BY next_run_epoch ASC"
        ))?;
        let rows = stmt
            .query_map([], map_schedule_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn cancel_schedule(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "UPDATE schedules SET enabled = 0, state = 'cancelled', claimed_at = NULL
             WHERE id = ?1 AND state IN ('pending', 'running')",
            params![id],
        )?;
        Ok(n > 0)
    }

    /// Delete terminal rows older than `keep_days` so the table cannot grow
    /// without bound. Returns how many rows were removed.
    pub fn prune_schedules(&self, now_epoch: i64, keep_days: i64) -> anyhow::Result<usize> {
        let cutoff = now_epoch - keep_days.max(1) * 86_400;
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "DELETE FROM schedules
             WHERE state IN ('done', 'failed', 'cancelled')
               AND COALESCE(last_run_epoch, created_at) <= ?1",
            params![cutoff],
        )?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::StepStatus;
    use uuid::Uuid;

    #[test]
    fn shared_session_persists_across_channels_and_compacts() {
        let tmp = std::env::temp_dir().join(format!("kaede-state-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "deepseek-v4.1-flash-1017").unwrap();
        store
            .append_message(
                "main",
                "user",
                "from telegram",
                "",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::Telegram,
            )
            .unwrap();
        store
            .append_message(
                "main",
                "assistant",
                "reply",
                "",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::Telegram,
            )
            .unwrap();
        store
            .append_message(
                "main",
                "user",
                "from whatsapp",
                "",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::WhatsApp,
            )
            .unwrap();
        store
            .append_message(
                "main",
                "user",
                "from tui",
                "",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::Tui,
            )
            .unwrap();

        let msgs = store.get_messages("main", None).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].source_channel, ChannelKind::Telegram);
        assert_eq!(msgs[2].source_channel, ChannelKind::WhatsApp);
        assert_eq!(msgs[3].source_channel, ChannelKind::Tui);

        let removed = store.compact_session_history("main", "Earlier work", 2).unwrap();
        assert_eq!(removed, 2);
        let after = store.get_messages("main", None).unwrap();
        assert_eq!(after.len(), 3);
        assert!(after[0].content.contains("Earlier work"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn fresh_sessions_steps_mode_and_pinned_bindings() {
        let tmp = std::env::temp_dir().join(format!("kaede-multi-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "deepseek-v4.1-flash-1017").unwrap();
        let s1 = store
            .create_fresh_session("cli", Some("Feature A"), "/tmp/a", "deepseek-v4.1-flash-1017")
            .unwrap();
        let s2 = store
            .create_fresh_session("tg", None, "/tmp/b", "deepseek-v4.1-flash-1017")
            .unwrap();
        assert_ne!(s1.id, s2.id);
        assert!(s1.id.starts_with("cli-"));
        assert!(s2.id.starts_with("tg-"));

        let steps = vec![
            StepItem::new("Map architecture", crate::protocol::StepStatus::Done),
            StepItem::new("Edit daemon", crate::protocol::StepStatus::InProgress),
        ];
        store.update_session_steps(&s1.id, &steps).unwrap();
        store.update_session_mode(&s1.id, SessionMode::Plan).unwrap();

        let fetched = store.get_session(&s1.id).unwrap().unwrap();
        assert_eq!(fetched.steps, steps);
        assert_eq!(fetched.mode, SessionMode::Plan);

        store
            .set_channel_binding(ChannelKind::Telegram, "12345", &s1.id, true)
            .unwrap();
        let b = store
            .get_channel_binding_detail(ChannelKind::Telegram, "12345")
            .unwrap()
            .unwrap();
        assert!(b.pinned);
        assert_eq!(b.session_id, s1.id);

        store.remove_channel_binding(ChannelKind::Telegram, "12345").unwrap();
        assert!(
            store
                .get_channel_binding_detail(ChannelKind::Telegram, "12345")
                .unwrap()
                .is_none()
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rewind_session_works() {
        let tmp = std::env::temp_dir().join(format!("kaede-rewind-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "deepseek-v4.1-flash-1017").unwrap();
        let s1 = store
            .create_fresh_session("cli", Some("Base"), "/tmp", "deepseek-v4.1-flash-1017")
            .unwrap();
        store
            .append_message(&s1.id, "user", "first q", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        store
            .append_message(&s1.id, "assistant", "first a", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        store
            .append_message(&s1.id, "user", "second q", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();

        let (removed, prev) = store.rewind_session(&s1.id, 1).unwrap();
        assert_eq!(removed, 1);
        assert_eq!(prev.as_deref(), Some("second q"));
        assert_eq!(store.get_messages(&s1.id, None).unwrap().len(), 2);

        store
            .add_usage(
                &s1.id,
                &UsageMetrics {
                    input_tokens: 1000,
                    output_tokens: 100,
                    cache_read_tokens: 5000,
                    cache_write_tokens: 0,
                    reasoning_tokens: 20,
                    last_prompt_tokens: 6000,
                    last_cache_read_tokens: 5000,
                    last_context_tokens: 6100,
                },
            )
            .unwrap();
        store
            .add_usage(
                &s1.id,
                &UsageMetrics {
                    input_tokens: 500,
                    output_tokens: 50,
                    cache_read_tokens: 6100,
                    cache_write_tokens: 0,
                    reasoning_tokens: 10,
                    last_prompt_tokens: 6600,
                    last_cache_read_tokens: 6100,
                    last_context_tokens: 6650,
                },
            )
            .unwrap();
        let updated = store.get_session(&s1.id).unwrap().unwrap();
        assert_eq!(updated.usage.total_prompt_tokens(), 12600);
        assert_eq!(updated.usage.active_context_tokens(), 6650);
        assert_eq!(updated.usage.last_cache_read_tokens, 6100);

        let _ = std::fs::remove_file(&tmp);
    }

    fn tmp_store() -> (StateStore, std::path::PathBuf) {
        let tmp = std::env::temp_dir().join(format!("kaede-resume-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "test-model").unwrap();
        store.ensure_session("s1", "Test", "/tmp", "test-model").unwrap();
        (store, tmp)
    }

    #[test]
    fn resume_max_attempts_zero_means_unlimited() {
        let (store, _tmp) = tmp_store();
        store
            .ensure_session("tg-x", "T", "/tmp", "m")
            .unwrap();
        store
            .append_message("tg-x", "user", "hola", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        store.mark_turn_in_progress("tg-x", true).unwrap();

        // Simular muchos reinicios: 50 intentos acumulados.
        for _ in 0..50 {
            store.bump_resume_attempts("tg-x").unwrap();
        }

        // Con limite 3, la sesion se descarta.
        let limited = store.list_interrupted_sessions(3).unwrap();
        assert!(
            limited.iter().all(|s| s.session_id != "tg-x"),
            "con limite 3 no deberia aparecer tras 50 intentos"
        );

        // Con 0 (sin limite), se reanuda siempre.
        let unlimited = store.list_interrupted_sessions(0).unwrap();
        assert!(
            unlimited.iter().any(|s| s.session_id == "tg-x"),
            "con 0 debe reanudarse aunque haya 50 intentos: {unlimited:?}"
        );
    }

    #[test]
    fn interrupted_session_resumes_regardless_of_age() {
        let (store, _tmp) = tmp_store();
        store
            .ensure_session("tg-old", "Old", "/tmp", "m")
            .unwrap();
        store
            .append_message("tg-old", "user", "pendiente", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "UPDATE sessions SET updated_at = '2020-01-01T00:00:00+00:00' WHERE id = 'tg-old'",
                [],
            )
            .unwrap();
        }
        let found = store.list_interrupted_sessions(0).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].session_id, "tg-old");
    }

    #[test]
    fn detects_session_cut_after_user_message() {
        let (store, _tmp) = tmp_store();
        store
            .append_message("s1", "user", "haz la tarea", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        let found = store.list_interrupted_sessions(3).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].session_id, "s1");
        assert_eq!(found[0].last_role, "user");
        assert!(found[0].reason.contains("turno se cortó"));
    }

    #[test]
    fn completed_turn_is_not_interrupted() {
        let (store, _tmp) = tmp_store();
        store
            .append_message("s1", "user", "hola", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        store
            .append_message("s1", "assistant", "listo", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        assert!(store.list_interrupted_sessions(3).unwrap().is_empty());
    }

    #[test]
    fn assistant_with_pending_tool_calls_is_interrupted() {
        let (store, _tmp) = tmp_store();
        store
            .append_message("s1", "user", "corre tests", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        let calls = vec![ToolCallRecord {
            id: "c1".to_string(),
            name: "bash".to_string(),
            arguments: "{}".to_string(),
        }];
        store
            .append_message("s1", "assistant", "", "", &calls, None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        let found = store.list_interrupted_sessions(3).unwrap();
        assert_eq!(found.len(), 1);
        assert!(found[0].reason.contains("tool calls sin ejecutar"));
    }

    #[test]
    fn pending_steps_alone_do_not_trigger_resume() {
        let (store, _tmp) = tmp_store();
        store
            .append_message("s1", "user", "go", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        store
            .append_message("s1", "assistant", "ok", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        store
            .update_session_steps(
                "s1",
                &[
                    StepItem::new("compilar", StepStatus::Done),
                    StepItem::new("desplegar", StepStatus::InProgress),
                ],
            )
            .unwrap();
        // Terminal assistant reply wins: a dirty checklist alone is not interrupted work.
        assert!(store.list_interrupted_sessions(3).unwrap().is_empty());

        // But it does enrich the prompt when the turn was actually cut.
        store
            .append_message("s1", "user", "sigue", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        let found = store.list_interrupted_sessions(3).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].pending_steps.len(), 1);
        assert_eq!(found[0].pending_steps[0].title, "desplegar");
        assert!(found[0].reason.contains("checklist"));
    }

    #[test]
    fn resume_attempts_cap_and_reset() {
        let (store, _tmp) = tmp_store();
        store
            .append_message("s1", "user", "go", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        assert_eq!(store.bump_resume_attempts("s1").unwrap(), 1);
        assert_eq!(store.bump_resume_attempts("s1").unwrap(), 2);
        assert_eq!(store.bump_resume_attempts("s1").unwrap(), 3);
        assert!(store.list_interrupted_sessions(3).unwrap().is_empty());
        store.reset_resume_attempts("s1").unwrap();
        assert_eq!(store.list_interrupted_sessions(3).unwrap().len(), 1);
    }

    #[test]
    fn empty_sessions_are_skipped() {
        let (store, _tmp) = tmp_store();
        store.ensure_session("empty", "Empty", "/tmp", "m").unwrap();
        assert!(store.list_interrupted_sessions(3).unwrap().is_empty());
    }

    #[test]
    fn repairs_dangling_tool_calls_and_tracks_in_progress_channel() {
        let (store, tmp) = tmp_store();
        store
            .append_message("s1", "user", "reinicia", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        let calls = vec![
            ToolCallRecord { id: "c1".into(), name: "bash".into(), arguments: "{}".into() },
            ToolCallRecord { id: "c2".into(), name: "read_file".into(), arguments: "{}".into() },
        ];
        store
            .append_message("s1", "assistant", "", "", &calls, None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        store
            .append_message("s1", "tool", "done", "", &[], Some("c1"), Some("bash"), &[], None, ChannelKind::Telegram)
            .unwrap();

        let repaired = store.repair_dangling_tool_calls("s1").unwrap();
        assert_eq!(repaired, 1);
        assert_eq!(store.repair_dangling_tool_calls("s1").unwrap(), 0);
        let msgs = store.get_messages("s1", None).unwrap();
        assert_eq!(msgs.last().unwrap().tool_call_id.as_deref(), Some("c2"));
        assert_eq!(store.last_user_channel("s1").unwrap(), Some(ChannelKind::Telegram));

        store.mark_turn_in_progress("s1", true).unwrap();
        let found = store.list_interrupted_sessions(3).unwrap();
        assert_eq!(found.len(), 1);
        store.mark_turn_in_progress("s1", false).unwrap();

        // Ephemeral cli-% sessions (empty or one-shot ChannelKind::Cli) must stay excluded,
        // while interactive TUI sessions (ChannelKind::Tui) must auto-resume when interrupted.
        store.ensure_session("cli-1209-abcd", "CLI shot", "/tmp", "m").unwrap();
        store.mark_turn_in_progress("cli-1209-abcd", true).unwrap();
        assert_eq!(store.list_interrupted_sessions(3).unwrap().len(), 1);

        store.ensure_session("cli-1209-oneshot", "CLI prompt", "/tmp", "m").unwrap();
        store
            .append_message("cli-1209-oneshot", "user", "ping", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        store.mark_turn_in_progress("cli-1209-oneshot", true).unwrap();
        assert_eq!(store.list_interrupted_sessions(3).unwrap().len(), 1);

        store.ensure_session("cli-1217-tui", "Interactive TUI", "/tmp", "m").unwrap();
        store
            .append_message("cli-1217-tui", "user", "trabaja", "", &[], None, None, &[], None, ChannelKind::Tui)
            .unwrap();
        store
            .append_message("cli-1217-tui", "assistant", "", "", &calls[..1], None, None, &[], None, ChannelKind::Tui)
            .unwrap();
        store.mark_turn_in_progress("cli-1217-tui", true).unwrap();
        let tui_found = store.list_interrupted_sessions(3).unwrap();
        assert_eq!(tui_found.len(), 2);
        assert!(tui_found.iter().any(|s| s.session_id == "cli-1217-tui"));
        assert_eq!(store.last_user_channel("cli-1217-tui").unwrap(), Some(ChannelKind::Tui));
        store.mark_turn_in_progress("cli-1217-tui", false).unwrap();
        store.set_kv("tg_progress:s1:123", "999").unwrap();
        assert_eq!(store.get_kv("tg_progress:s1:123").unwrap().as_deref(), Some("999"));
        store.delete_kv("tg_progress:s1:123").unwrap();
        assert!(store.get_kv("tg_progress:s1:123").unwrap().is_none());

        store.ensure_session("s-dc", "Discord test", "/tmp", "m").unwrap();
        store
            .append_message("s-dc", "user", "hola discord", "", &[], None, None, &[], None, ChannelKind::Discord)
            .unwrap();
        assert_eq!(store.last_user_channel("s-dc").unwrap(), Some(ChannelKind::Discord));
        assert_eq!(
            store.get_messages("s-dc", None).unwrap().last().unwrap().source_channel,
            ChannelKind::Discord
        );
        let _ = std::fs::remove_file(&tmp);
    }

    fn sched_job(id: &str, next_run: i64, one_shot: bool) -> ScheduledJob {
        ScheduledJob {
            id: id.to_string(),
            session_id: "s1".to_string(),
            prompt: "ping".to_string(),
            interval_secs: None,
            cron_expr: None,
            next_run_epoch: next_run,
            last_run_epoch: None,
            one_shot,
            enabled: true,
            state: ScheduleState::Pending,
            attempts: 0,
            max_attempts: 3,
            last_error: None,
            claimed_at: None,
            created_at: next_run,
            last_result: None,
            runs: 0,
        }
    }

    #[test]
    fn claim_is_atomic_and_only_once() {
        let tmp = std::env::temp_dir().join(format!("kaede-sched-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "m").unwrap();
        store.add_schedule(&sched_job("a", 100, true)).unwrap();

        // Primer claim: se lleva el job y lo marca running.
        let first = store.claim_due_schedules(200).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].state, ScheduleState::Running);
        assert_eq!(first[0].claimed_at, Some(200));

        // Segundo claim en el mismo instante: no debe devolverlo otra vez.
        let second = store.claim_due_schedules(200).unwrap();
        assert!(second.is_empty(), "un job reclamado no puede reclamarse dos veces");

        // Un job futuro tampoco entra.
        store.add_schedule(&sched_job("b", 999, true)).unwrap();
        assert!(store.claim_due_schedules(200).unwrap().is_empty());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn success_marks_one_shot_done_and_recurring_pending() {
        let tmp = std::env::temp_dir().join(format!("kaede-sched-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "m").unwrap();
        store.add_schedule(&sched_job("once", 100, true)).unwrap();
        let mut recurring = sched_job("loop", 100, false);
        recurring.interval_secs = Some(600);
        store.add_schedule(&recurring).unwrap();

        let claimed = store.claim_due_schedules(200).unwrap();
        assert_eq!(claimed.len(), 2);
        for job in &claimed {
            store
                .mark_schedule_succeeded(job, 200, None, Some("resultado ok"))
                .unwrap();
        }

        let once = store.get_schedule("once").unwrap().unwrap();
        assert_eq!(once.state, ScheduleState::Done);
        assert!(!once.enabled);
        assert_eq!(once.runs, 1);
        assert_eq!(once.last_result.as_deref(), Some("resultado ok"));

        let loop_job = store.get_schedule("loop").unwrap().unwrap();
        assert_eq!(loop_job.state, ScheduleState::Pending);
        assert!(loop_job.enabled);
        assert_eq!(loop_job.next_run_epoch, 800);
        assert_eq!(loop_job.runs, 1);

        // Los terminados no aparecen en la lista activa.
        let active = store.list_active_schedules().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].id, "loop");

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn failure_retries_with_backoff_then_parks() {
        let tmp = std::env::temp_dir().join(format!("kaede-sched-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "m").unwrap();
        let mut job = sched_job("flaky", 100, true);
        job.max_attempts = 3;
        store.add_schedule(&job).unwrap();

        // Intento 1: falla -> vuelve a pending con backoff de 60s.
        let claimed = store.claim_due_schedules(200).unwrap();
        let will_retry = store.mark_schedule_failed(&claimed[0], 200, "boom").unwrap();
        assert!(will_retry);
        let after1 = store.get_schedule("flaky").unwrap().unwrap();
        assert_eq!(after1.state, ScheduleState::Pending);
        assert_eq!(after1.attempts, 1);
        assert_eq!(after1.next_run_epoch, 260);
        assert_eq!(after1.last_error.as_deref(), Some("boom"));

        // Intento 2: backoff de 120s.
        let claimed = store.claim_due_schedules(260).unwrap();
        assert_eq!(claimed.len(), 1);
        assert!(store.mark_schedule_failed(&claimed[0], 260, "boom2").unwrap());
        let after2 = store.get_schedule("flaky").unwrap().unwrap();
        assert_eq!(after2.attempts, 2);
        assert_eq!(after2.next_run_epoch, 380);

        // Intento 3: agota max_attempts -> failed y deshabilitado.
        let claimed = store.claim_due_schedules(380).unwrap();
        assert_eq!(claimed.len(), 1);
        assert!(!store.mark_schedule_failed(&claimed[0], 380, "boom3").unwrap());
        let after3 = store.get_schedule("flaky").unwrap().unwrap();
        assert_eq!(after3.state, ScheduleState::Failed);
        assert!(!after3.enabled);
        assert_eq!(after3.attempts, 3);

        // Ya no se reclama nunca más.
        assert!(store.claim_due_schedules(10_000).unwrap().is_empty());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn orphan_running_job_is_reclaimed() {
        let tmp = std::env::temp_dir().join(format!("kaede-sched-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "m").unwrap();
        store.add_schedule(&sched_job("orphan", 100, true)).unwrap();

        // Un worker lo reclama y muere sin marcarlo terminado.
        let claimed = store.claim_due_schedules(200).unwrap();
        assert_eq!(claimed.len(), 1);
        assert_eq!(store.get_schedule("orphan").unwrap().unwrap().state, ScheduleState::Running);

        // Antes de que expire el plazo no se toca.
        assert!(store.reclaim_orphan_schedules(300, 1800).unwrap().is_empty());

        // Pasado el plazo, vuelve a pending con el intento contado.
        let reclaimed = store.reclaim_orphan_schedules(200 + 1801, 1800).unwrap();
        assert_eq!(reclaimed.len(), 1);
        let job = store.get_schedule("orphan").unwrap().unwrap();
        assert_eq!(job.state, ScheduleState::Pending);
        assert_eq!(job.attempts, 1);
        assert!(job.last_error.as_deref().unwrap().contains("interrumpido"));

        // Y se puede volver a reclamar para reintentarlo.
        assert_eq!(store.claim_due_schedules(200 + 1802).unwrap().len(), 1);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cancel_and_prune_clean_up_terminal_jobs() {
        let tmp = std::env::temp_dir().join(format!("kaede-sched-{}.db", Uuid::new_v4()));
        let store = StateStore::open(&tmp, "/tmp", "m").unwrap();
        store.add_schedule(&sched_job("c1", 100, true)).unwrap();
        store.add_schedule(&sched_job("c2", 100, true)).unwrap();

        assert!(store.cancel_schedule("c1").unwrap());
        // Cancelar dos veces no rompe: ya no está activo.
        assert!(!store.cancel_schedule("c1").unwrap());
        assert_eq!(store.get_schedule("c1").unwrap().unwrap().state, ScheduleState::Cancelled);

        // c2 se completa.
        let claimed = store.claim_due_schedules(200).unwrap();
        assert_eq!(claimed.len(), 1);
        store.mark_schedule_succeeded(&claimed[0], 200, None, None).unwrap();

        // La poda con retencion de 30 dias no borra nada reciente.
        assert_eq!(store.prune_schedules(200, 30).unwrap(), 0);
        // Con el reloj muy adelante, borra los dos terminales.
        let far = 200 + 31 * 86_400;
        assert_eq!(store.prune_schedules(far, 30).unwrap(), 2);
        assert!(store.list_schedules().unwrap().is_empty());

        let _ = std::fs::remove_file(&tmp);
    }
}
