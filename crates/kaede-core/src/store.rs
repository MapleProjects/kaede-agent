use crate::protocol::{
    ChannelKind, ImageAttachment, RouteTarget, SessionMode, SessionSummary, StepItem,
    StoredMessage, ToolCallRecord, UsageMetrics,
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
                enabled INTEGER NOT NULL DEFAULT 1
            );",
        )?;

        // Backwards-compatible SQLite schema migrations.
        for stmt in [
            "ALTER TABLE sessions ADD COLUMN steps_json TEXT NOT NULL DEFAULT '[]'",
            "ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'build'",
            "ALTER TABLE channel_bindings ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE schedules ADD COLUMN cron_expr TEXT",
            "ALTER TABLE sessions ADD COLUMN last_prompt_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN last_cache_read_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE sessions ADD COLUMN last_context_tokens INTEGER NOT NULL DEFAULT 0",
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
        conn.execute(
            "INSERT OR REPLACE INTO schedules
             (id, session_id, prompt, interval_secs, cron_expr, next_run_epoch, last_run_epoch, one_shot, enabled)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                job.id,
                job.session_id,
                job.prompt,
                job.interval_secs,
                job.cron_expr,
                job.next_run_epoch,
                job.last_run_epoch,
                job.one_shot as i32,
                job.enabled as i32
            ],
        )?;
        Ok(())
    }

    pub fn due_schedules(&self, now_epoch: i64) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, session_id, prompt, interval_secs, cron_expr, next_run_epoch, last_run_epoch, one_shot, enabled
             FROM schedules WHERE enabled = 1 AND next_run_epoch <= ?1",
        )?;
        let rows = stmt
            .query_map(params![now_epoch], |r| {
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
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn mark_schedule_ran(&self, job: &ScheduledJob, now_epoch: i64, next_run_epoch: Option<i64>) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        if job.one_shot {
            conn.execute(
                "UPDATE schedules SET enabled = 0, last_run_epoch = ?1 WHERE id = ?2",
                params![now_epoch, job.id],
            )?;
        } else {
            let next = next_run_epoch.unwrap_or_else(|| {
                let interval = job.interval_secs.unwrap_or(3600).max(10);
                now_epoch + interval
            });
            conn.execute(
                "UPDATE schedules SET last_run_epoch = ?1, next_run_epoch = ?2 WHERE id = ?3",
                params![now_epoch, next, job.id],
            )?;
        }
        Ok(())
    }

    pub fn list_schedules(&self) -> anyhow::Result<Vec<ScheduledJob>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, session_id, prompt, interval_secs, cron_expr, next_run_epoch, last_run_epoch, one_shot, enabled
             FROM schedules ORDER BY next_run_epoch ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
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
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn cancel_schedule(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("UPDATE schedules SET enabled = 0 WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            StepItem {
                title: "Map architecture".to_string(),
                status: crate::protocol::StepStatus::Done,
            },
            StepItem {
                title: "Edit daemon".to_string(),
                status: crate::protocol::StepStatus::InProgress,
            },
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
}
