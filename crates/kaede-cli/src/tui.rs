use crate::markdown::{render_diff, render_markdown};
use anyhow::{Context, bail};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::{SinkExt, StreamExt};
use image::GenericImageView;
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    ActiveRunInfo, BackgroundTaskInfo, ChannelKind, ClientFrame, ControlCommand, ImageAttachment,
    PendingQuestion, RouteTarget, ServerEvent, SessionMode, SessionSummary, StepItem, StepStatus,
    SubagentInfo, SubagentStatus,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap,
};
use std::io::{self, Write as _};
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMsg};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Geometria de la tira de adjuntos: cada tarjeta muestra una preview de la
/// imagen (o un icono si no es raster) y el nombre en una linea dim debajo.
///
/// La preview se dibuja con medio bloque por celda, asi que `ROWS` filas de
/// terminal dan `ROWS * 2` filas de pixeles: 16x10 pixeles reales, suficiente
/// para reconocer la imagen de un vistazo.
const ATTACH_PREVIEW_COLS: u16 = 16;
const ATTACH_PREVIEW_ROWS: u16 = 5;
const ATTACH_CARD_W: u16 = ATTACH_PREVIEW_COLS + 2;
const ATTACH_CARD_H: u16 = ATTACH_PREVIEW_ROWS + 3;
/// Ancho maximo de una tarjeta: el nombre manda hasta este tope.
const ATTACH_CARD_MAX_W: u16 = 28;

/// Cuantos pasos del checklist se pintan a la vez en el panel lateral.
const STEP_WINDOW: usize = 14;

const SLASH_HINTS: &[(&str, &str)] = &[
    ("/resume", "View session messages & tasks or resume another (/resume <id>)"),
    ("/new", "Start a fresh clean session (/clear)"),
    ("/clear", "Reset conversation view into a clean session"),
    ("/rewind", "Roll back the last N turns (/rewind [n])"),
    ("/plan", "Switch to Plan mode or submit a planning task"),
    ("/mode", "Toggle execution mode (build | plan)"),
    ("/diff", "Open interactive workspace git diff viewer"),
    ("/tasks", "Open Task & Subagent Manager overlay"),
    ("/agents", "Inspect active and waiting subagents"),
    ("/context", "Show context window and prefix-cache telemetry"),
    ("/btw", "Ask a quick side question without mutating session"),
    ("/copy", "Copy the latest Kaede response to clipboard"),
    ("/model", "Switch active model (/model <id>)"),
    ("/reasoning", "Global reasoning effort (/reasoning [auto|max|xhigh|high|medium|low|minimal|none|detect])"),
    ("/cwd", "Change workspace directory (/cwd <dir>)"),
    ("/rename", "Rename current session (/rename <title>)"),
    ("/route", "all | origin | telegram | discord | whatsapp | tui"),
    ("/mcp", "MCP servers: list | add <name> <cmd> [args] | remove <name> | reload [name]"),
    ("/index", "Index the workspace into the codebase graph (/index [path])"),
    ("/compact", "Summarize older turns preserving cache tail"),
    ("/abort", "Stop current generation immediately (Esc / Ctrl+X)"),
    ("/help", "Show all commands and keybindings"),
    ("/exit", "Exit terminal UI (/quit)"),
];

/// How `kaede` CLI launches its initial session.
#[derive(Debug, Clone)]
pub enum TuiStartup {
    /// Start in a brand-new clean session with no stale context.
    Fresh,
    /// Attach to the most recently updated non-empty session (`kaede -c`).
    Latest,
    /// Attach explicitly to a named session (`kaede -r <id>` / `kaede attach <id>`).
    Attach(String),
}

/// Startup overrides passed from Agy-compatible CLI flags (`-i`, `--mode`, `--model`).
#[derive(Debug, Clone)]
pub struct TuiOptions {
    pub startup: TuiStartup,
    pub ws_url: Option<String>,
    pub autostart: bool,
    pub initial_prompt: Option<String>,
    pub initial_mode: Option<SessionMode>,
    pub initial_model: Option<String>,
    pub context_window_tokens: u64,
}

enum EntryKind {
    User {
        channel: ChannelKind,
        /// Nombres de los adjuntos que el usuario envio con este mensaje.
        attachments: Vec<String>,
        /// Hora local del mensaje (HH:MM), como en Telegram.
        time: String,
    },
    Preflight,
    ToolStart { name: String, call_id: String },
    ToolResult {
        name: String,
        call_id: String,
        ok: bool,
        diff: Option<String>,
    },
    Reasoning,
    Assistant,
    /// Mensaje intermedio del agente durante un turno largo (lo que en
    /// Telegram se ve como un mensaje aparte antes del resultado final).
    Interim,
    Btw { question: String },
    Notice { level: String },
    Usage,
}

struct UiEntry {
    kind: EntryKind,
    body: String,
}

/// Adjunto pendiente de enviar, ya materializado en disco.
///
/// `preview` guarda una miniatura ya decodificada (RGBA) para las imagenes
/// raster; los documentos solo llevan icono + nombre.
struct PendingAttachment {
    attachment: ImageAttachment,
    /// Nombre visible en la tarjeta.
    label: String,
    /// Extension en minusculas, sin punto.
    ext: String,
    /// Miniatura ya escalada a `ATTACH_PREVIEW_COLS x ATTACH_PREVIEW_ROWS`.
    preview: Option<ImagePreview>,
}

/// Miniatura RGBA ya reducida al tamano de la tarjeta.
struct ImagePreview {
    width: u16,
    height: u16,
    /// `width * height` pixeles RGBA.
    pixels: Vec<[u8; 4]>,
}

impl PendingAttachment {
    /// Icono de una celda segun el tipo de archivo.
    fn icon(&self) -> &'static str {
        match self.ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "svg" => "🖼",
            "pdf" => "📕",
            "zip" | "tar" | "gz" | "xz" | "7z" | "rar" => "📦",
            "mp3" | "wav" | "ogg" | "flac" | "m4a" => "🎵",
            "mp4" | "mkv" | "mov" | "webm" | "avi" => "🎬",
            "rs" | "py" | "js" | "ts" | "go" | "c" | "h" | "cpp" | "java" | "sh" => "📜",
            "json" | "toml" | "yaml" | "yml" | "xml" | "csv" => "🧾",
            "md" | "txt" | "log" => "📄",
            _ => "📎",
        }
    }
}

struct ContextModalState;

struct SessionPickerState {
    sessions: Vec<SessionSummary>,
    filter: String,
    selected: usize,
}

impl SessionPickerState {
    fn filtered(&self) -> Vec<&SessionSummary> {
        let q = self.filter.trim().to_lowercase();
        self.sessions
            .iter()
            .filter(|s| {
                q.is_empty()
                    || s.id.to_lowercase().contains(&q)
                    || s.title.to_lowercase().contains(&q)
                    || s.cwd.to_lowercase().contains(&q)
            })
            .collect()
    }
}

struct DiffModalState {
    diff_text: String,
    scroll: u16,
}

struct TasksModalState {
    cursor: usize,
}

struct QuestionModalState {
    question: PendingQuestion,
    q_idx: usize,
    cursor: usize,
    selected: Vec<Vec<usize>>,
    custom_mode: bool,
    custom_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MouseAction {
    SwitchSession(String),
    AbortSession(String),
    KillTask { kind: &'static str, id: String },
    OpenTasksModal,
    OpenSessionPicker,
    OpenContextModal,
    ToggleTasksPanel,
    ToggleReasoning,
    ToggleMode,
    CloseModal,
    SelectQuestionOption(usize),
}

#[derive(Debug, Clone)]
struct MouseZone {
    rect: Rect,
    action: MouseAction,
}

/// Interactive hit-map rebuilt on every frame so mouse clicks always match rendered pixels.
#[derive(Debug, Default)]
struct MouseHitMap {
    /// Background zones (header, active bar, panel, statusline). Ignored while a modal is open.
    base_zones: Vec<MouseZone>,
    /// Modal-local zones evaluated only while `modal_rect` is set.
    modal_zones: Vec<MouseZone>,
    modal_rect: Option<Rect>,
    dismiss_on_outside_click: bool,
}

impl MouseHitMap {
    fn clear(&mut self) {
        self.base_zones.clear();
        self.modal_zones.clear();
        self.modal_rect = None;
        self.dismiss_on_outside_click = false;
    }

    fn set_modal(&mut self, rect: Rect, dismiss_on_outside_click: bool) {
        self.modal_rect = Some(rect);
        self.dismiss_on_outside_click = dismiss_on_outside_click;
        self.modal_zones.clear();
    }

    fn push_base(&mut self, rect: Rect, action: MouseAction) {
        if rect.width > 0 && rect.height > 0 {
            self.base_zones.push(MouseZone { rect, action });
        }
    }

    fn push_modal(&mut self, rect: Rect, action: MouseAction) {
        if rect.width > 0 && rect.height > 0 {
            self.modal_zones.push(MouseZone { rect, action });
        }
    }

    fn hit(&self, col: u16, row: u16) -> Option<MouseAction> {
        let pos = Position { x: col, y: row };
        if let Some(modal_rect) = self.modal_rect {
            if let Some(z) = self.modal_zones.iter().rev().find(|z| z.rect.contains(pos)) {
                return Some(z.action.clone());
            }
            if !modal_rect.contains(pos) && self.dismiss_on_outside_click {
                return Some(MouseAction::CloseModal);
            }
            return None;
        }
        self.base_zones
            .iter()
            .rev()
            .find(|z| z.rect.contains(pos))
            .map(|z| z.action.clone())
    }
}

#[derive(Debug, Clone)]
struct SessionTab {
    session_id: String,
    title: String,
    channel: ChannelKind,
    is_running: bool,
    is_current: bool,
    done_steps: usize,
    total_steps: usize,
}

fn channel_badge(ch: ChannelKind) -> (&'static str, Color, Color) {
    match ch {
        ChannelKind::Telegram => ("TG", Color::Rgb(24, 118, 180), Color::LightCyan),
        ChannelKind::Discord => ("DC", Color::Rgb(88, 101, 242), Color::LightBlue),
        ChannelKind::WhatsApp => ("WA", Color::Rgb(24, 138, 72), Color::LightGreen),
        ChannelKind::Cron => ("CRON", Color::Rgb(120, 72, 150), Color::LightMagenta),
        ChannelKind::System | ChannelKind::Subagent => {
            ("SYS", Color::Rgb(95, 70, 40), Color::Yellow)
        }
        ChannelKind::Tui | ChannelKind::Cli => ("CLI", Color::Rgb(42, 48, 60), Color::White),
    }
}

fn channel_from_session_id(id: &str) -> ChannelKind {
    if id.starts_with("tg-") {
        ChannelKind::Telegram
    } else if id.starts_with("dc-") {
        ChannelKind::Discord
    } else if id.starts_with("wa-") {
        ChannelKind::WhatsApp
    } else if id.starts_with("cron-") {
        ChannelKind::Cron
    } else if id.starts_with("sub-") {
        ChannelKind::Subagent
    } else {
        ChannelKind::Cli
    }
}

fn clip_cells(s: &str, max_cells: usize) -> String {
    if max_cells == 0 {
        return String::new();
    }
    let clean: String = s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let total_w: usize = clean.chars().map(char_cell_width).sum();
    if total_w <= max_cells {
        return clean;
    }
    if max_cells == 1 {
        return "…".to_string();
    }
    let limit = max_cells - 1;
    let mut out = String::new();
    let mut used = 0usize;
    for ch in clean.chars() {
        let w = char_cell_width(ch);
        if used + w > limit {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

fn span_cell_width(s: &str) -> u16 {
    Span::raw(s).width() as u16
}

fn picker_scroll_offset(selected: usize, total: usize, viewport_h: usize) -> usize {
    if viewport_h == 0 || total <= viewport_h {
        return 0;
    }
    let half = viewport_h / 2;
    selected.saturating_sub(half).min(total - viewport_h)
}

struct TuiState {
    session: Option<SessionSummary>,
    connected: bool,
    pending_reconnect_notice: Option<String>,
    running: bool,
    active_tool: Option<String>,
    spinner_tick: usize,
    entries: Vec<UiEntry>,
    live_reasoning: String,
    live_text: String,
    show_reasoning: bool,
    show_tasks_panel: bool,
    steps: Vec<StepItem>,
    /// Nombre de la accion en curso, actualizado en vivo desde el primer tool.
    live_task_title: Option<String>,
    subagents: Vec<SubagentInfo>,
    background_tasks: Vec<BackgroundTaskInfo>,
    active_runs: Vec<ActiveRunInfo>,
    /// Tareas programadas activas, refrescadas por `SchedulesUpdated`.
    schedules: Vec<kaede_core::store::ScheduledJob>,
    /// Sesiones visitadas recientemente en este TUI para volver con un clic.
    visited_sessions: Vec<(String, String, ChannelKind)>,
    input: String,
    cursor: usize,
    /// Adjuntos pendientes de enviar (imagenes pegadas o documentos).
    attachments: Vec<PendingAttachment>,
    slash_idx: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    scroll_from_bottom: u16,
    last_ctrl_c: Option<Instant>,
    last_esc: Option<Instant>,
    context_window_tokens: u64,
    context_modal: Option<ContextModalState>,
    picker: Option<SessionPickerState>,
    diff_modal: Option<DiffModalState>,
    tasks_modal: Option<TasksModalState>,
    question_modal: Option<QuestionModalState>,
}

impl TuiState {
    fn new(context_window_tokens: u64) -> Self {
        Self {
            session: None,
            connected: true,
            pending_reconnect_notice: None,
            running: false,
            active_tool: None,
            spinner_tick: 0,
            entries: Vec::new(),
            live_reasoning: String::new(),
            live_text: String::new(),
            show_reasoning: false,
            show_tasks_panel: true,
            steps: Vec::new(),
            live_task_title: None,
            subagents: Vec::new(),
            background_tasks: Vec::new(),
            active_runs: Vec::new(),
            schedules: Vec::new(),
            visited_sessions: Vec::new(),
            input: String::new(),
            cursor: 0,
            attachments: Vec::new(),
            slash_idx: 0,
            history: Vec::new(),
            history_idx: None,
            scroll_from_bottom: 0,
            last_ctrl_c: None,
            last_esc: None,
            context_window_tokens: context_window_tokens.max(1024),
            context_modal: None,
            picker: None,
            diff_modal: None,
            tasks_modal: None,
            question_modal: None,
        }
    }

    /// All live background sessions running in the daemon except the currently open one.
    fn visible_background_runs(&self, active_session: &str) -> Vec<&ActiveRunInfo> {
        self.active_runs
            .iter()
            .filter(|r| r.session_id != active_session)
            .collect()
    }

    fn record_visited_session(&mut self, id: &str, title: &str, channel: ChannelKind) {
        if id.is_empty() {
            return;
        }
        let clean_title = if title.trim().is_empty() {
            id.to_string()
        } else {
            title.trim().to_string()
        };
        self.visited_sessions.retain(|(existing, _, _)| existing != id);
        self.visited_sessions.insert(0, (id.to_string(), clean_title, channel));
        self.visited_sessions.truncate(6);
    }

    fn record_current_session(&mut self, active_session: &str) {
        if active_session.is_empty() {
            return;
        }
        let (title, ch) = if let Some(ref s) = self.session {
            if s.id == active_session {
                (s.title.clone(), channel_from_session_id(&s.id))
            } else {
                (active_session.to_string(), channel_from_session_id(active_session))
            }
        } else {
            (active_session.to_string(), channel_from_session_id(active_session))
        };
        self.record_visited_session(active_session, &title, ch);
    }

    fn active_switch_tabs(&self, active_session: &str) -> Vec<SessionTab> {
        let mut tabs: Vec<SessionTab> = Vec::new();
        for run in &self.active_runs {
            tabs.push(SessionTab {
                session_id: run.session_id.clone(),
                title: if run.title.trim().is_empty() {
                    run.session_id.clone()
                } else {
                    run.title.clone()
                },
                channel: run.origin_channel,
                is_running: true,
                is_current: run.session_id == active_session,
                done_steps: run.done_steps,
                total_steps: run.total_steps,
            });
        }
        if !active_session.is_empty() && !tabs.iter().any(|t| t.session_id == active_session) {
            let (title, done_steps, total_steps) = if let Some(ref s) = self.session {
                if s.id == active_session {
                    let stats = kaede_core::steps::tree_stats(&self.steps);
                    (s.title.clone(), stats.done, stats.total)
                } else {
                    (active_session.to_string(), 0, 0)
                }
            } else {
                (active_session.to_string(), 0, 0)
            };
            tabs.push(SessionTab {
                session_id: active_session.to_string(),
                title,
                channel: channel_from_session_id(active_session),
                is_running: self.running,
                is_current: true,
                done_steps,
                total_steps,
            });
        }
        for (id, title, ch) in &self.visited_sessions {
            if !tabs.iter().any(|t| &t.session_id == id) {
                tabs.push(SessionTab {
                    session_id: id.clone(),
                    title: title.clone(),
                    channel: *ch,
                    is_running: false,
                    is_current: id == active_session,
                    done_steps: 0,
                    total_steps: 0,
                });
            }
        }
        tabs
    }

    fn should_show_active_bar(&self, active_session: &str) -> bool {
        !self.active_runs.is_empty()
            || self
                .visited_sessions
                .iter()
                .any(|(id, _, _)| id != active_session)
    }

    fn insert_char(&mut self, c: char) {
        let byte_idx = char_to_byte_idx(&self.input, self.cursor);
        self.input.insert(byte_idx, c);
        self.cursor += 1;
        self.slash_idx = 0;
    }

    fn backspace_char(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.cursor - 1;
        let start = char_to_byte_idx(&self.input, prev);
        let end = char_to_byte_idx(&self.input, self.cursor);
        self.input.replace_range(start..end, "");
        self.cursor = prev;
        self.slash_idx = 0;
    }

    fn delete_char_at_cursor(&mut self) {
        let len_chars = self.input.chars().count();
        if self.cursor >= len_chars {
            return;
        }
        let start = char_to_byte_idx(&self.input, self.cursor);
        let end = char_to_byte_idx(&self.input, self.cursor + 1);
        self.input.replace_range(start..end, "");
    }

    fn delete_prev_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut p = self.cursor;
        while p > 0 && chars[p - 1].is_whitespace() {
            p -= 1;
        }
        while p > 0 && !chars[p - 1].is_whitespace() {
            p -= 1;
        }
        let start = char_to_byte_idx(&self.input, p);
        let end = char_to_byte_idx(&self.input, self.cursor);
        self.input.replace_range(start..end, "");
        self.cursor = p;
    }

    fn set_input(&mut self, val: String) {
        self.cursor = val.chars().count();
        self.input = val;
        self.slash_idx = 0;
    }

    fn clear_input(&mut self) {
        self.input.clear();
        self.cursor = 0;
        self.slash_idx = 0;
        self.history_idx = None;
    }

    /// Añade adjuntos pendientes evitando duplicados por ruta de origen.
    fn add_attachments(&mut self, items: Vec<PendingAttachment>) -> usize {
        let mut added = 0usize;
        for item in items {
            if self
                .attachments
                .iter()
                .any(|a| a.attachment.source == item.attachment.source)
            {
                continue;
            }
            self.attachments.push(item);
            added += 1;
        }
        added
    }

    /// Quita el ultimo adjunto pendiente (Backspace con composer vacio).
    fn pop_attachment(&mut self) -> Option<PendingAttachment> {
        self.attachments.pop()
    }

    fn take_attachments(&mut self) -> Vec<ImageAttachment> {
        self.attachments
            .drain(..)
            .map(|a| a.attachment)
            .collect()
    }

    /// Inserta texto pegado en la posicion del cursor, normalizando CRLF.
    fn insert_pasted_text(&mut self, text: &str) {
        let clean = text.replace("\r\n", "\n").replace('\r', "\n");
        let byte_idx = char_to_byte_idx(&self.input, self.cursor);
        self.input.insert_str(byte_idx, &clean);
        self.cursor += clean.chars().count();
        self.slash_idx = 0;
    }

    /// Registra la actividad en curso a partir del evento de tool.
    ///
    /// El panel NO inventa un checklist con cada tool: eso convertia el plan en
    /// un diario de acciones ("Revisar a.rs", "Ejecutar una accion") que no le
    /// dice nada al usuario. El checklist es exclusivamente lo que el modelo
    /// declara con `update_steps`; aqui solo se guarda el titulo de la accion
    /// viva para la cabecera del panel.
    fn track_auto_step(&mut self, tool: &str, preview: &str) {
        if self.live_task_title.is_none() {
            self.live_task_title = Some(describe_tool_action(tool, preview));
        }
    }

    /// Cierra la actividad viva cuando el tool termina.
    fn complete_auto_step(&mut self, _tool: &str, _ok: bool) {}

    /// Pasos a mostrar: exclusivamente los que declaro el modelo.
    fn effective_steps(&self) -> &[StepItem] {
        &self.steps
    }

    /// Reinicia la actividad viva al empezar un turno nuevo.
    fn reset_auto_steps(&mut self) {
        self.live_task_title = None;
    }

    fn push(&mut self, kind: EntryKind, body: impl Into<String>) {
        self.entries.push(UiEntry {
            kind,
            body: body.into(),
        });
        if self.entries.len() > 600 {
            let drain = self.entries.len() - 600;
            self.entries.drain(..drain);
        }
    }

    fn last_assistant_text(&self) -> Option<&str> {
        self.entries.iter().rev().find_map(|e| match e.kind {
            EntryKind::Assistant => Some(e.body.as_str()),
            _ => None,
        })
    }

    fn set_disconnected(&mut self, notice: Option<String>) {
        self.connected = false;
        self.running = false;
        self.active_tool = None;
        self.live_reasoning.clear();
        self.live_text.clear();
        self.reset_auto_steps();
        if let Some(msg) = notice {
            self.push(EntryKind::Notice { level: "warn".into() }, msg);
        }
    }

    fn apply_tui_input(&mut self, input: TuiInput, current_session: &mut String, open_picker: &mut bool) {
        match input {
            TuiInput::Server(ev) => self.apply_event(ev, current_session, open_picker),
            TuiInput::ConnectionChanged { connected, notice } => {
                if connected {
                    self.connected = true;
                    self.pending_reconnect_notice = notice;
                } else {
                    self.set_disconnected(notice);
                }
            }
        }
    }

    fn apply_event(&mut self, ev: ServerEvent, current_session: &mut String, open_picker: &mut bool) {
        match ev {
            ServerEvent::Snapshot {
                session,
                messages,
                running,
                subagents,
                background_tasks,
                pending_question,
                active_run,
                active_runs,
            } => {
                if let Some((_, cached_title, _)) = self
                    .visited_sessions
                    .iter_mut()
                    .find(|(id, _, _)| id == &session.id)
                    && !session.title.trim().is_empty()
                {
                    *cached_title = session.title.clone();
                }
                *current_session = session.id.clone();
                self.steps = session.steps.clone();
                self.session = Some(session);
                self.running = running || active_run.is_some();
                self.subagents = subagents;
                self.background_tasks = background_tasks;
                self.active_runs = active_runs;
                self.question_modal = pending_question.map(QuestionModalState::new);
                self.entries.clear();
                self.live_reasoning.clear();
                self.live_text.clear();
                self.active_tool = None;
                self.reset_auto_steps();

                for m in messages {
                    match m.role.as_str() {
                        "user" => {
                            if let Some(ref pf) = m.preflight_context
                                && !pf.trim().is_empty()
                            {
                                self.push(
                                    EntryKind::Preflight,
                                    format!("{} chars recalled", pf.len()),
                                );
                            }
                            if !m.content.trim().is_empty() {
                                self.push(
                                    EntryKind::User {
                                        channel: m.source_channel,
                                        attachments: m
                                            .images
                                            .iter()
                                            .map(|i| i.label().to_string())
                                            .collect(),
                                        time: hhmm_from_rfc3339(&m.created_at),
                                    },
                                    m.content,
                                );
                            }
                        }
                        "assistant" => {
                            if !m.reasoning.trim().is_empty() {
                                self.push(EntryKind::Reasoning, m.reasoning);
                            }
                            if !m.content.trim().is_empty() {
                                self.push(EntryKind::Assistant, m.content);
                            }
                            for tc in m.tool_calls {
                                self.push(
                                    EntryKind::ToolStart {
                                        name: tc.name.clone(),
                                        call_id: tc.id,
                                    },
                                    format_tool_arg_brief(&tc.name, &tc.arguments),
                                );
                            }
                        }
                        "tool" => {
                            let name = m.tool_name.unwrap_or_else(|| "tool".into());
                            let call_id = m.tool_call_id.unwrap_or_default();
                            let ok = !m.content.starts_with("Invalid")
                                && !m.content.starts_with("Error")
                                && !m.content.starts_with("Skipped duplicate");
                            self.push(
                                EntryKind::ToolResult {
                                    name,
                                    call_id,
                                    ok,
                                    diff: None,
                                },
                                format_bytes(m.content.len()),
                            );
                        }
                        _ => {}
                    }
                }

                if let Some(live) = active_run {
                    self.active_tool = live.active_tool_name.clone();
                    self.live_reasoning = live.live_reasoning;
                    self.live_text = live.live_text;
                    if let Some(ref tool) = live.active_tool_name {
                        let brief = live
                            .active_tool_command
                            .as_deref()
                            .unwrap_or("running in live turn")
                            .to_string();
                        self.track_auto_step(tool, &brief);
                        self.push(
                            EntryKind::ToolStart {
                                name: tool.clone(),
                                call_id: format!("live-{}", live.run_id),
                            },
                            brief,
                        );
                    }
                }
                if let Some(msg) = self.pending_reconnect_notice.take() {
                    self.push(EntryKind::Notice { level: "info".into() }, msg);
                }
            }
            ServerEvent::ActiveRunsUpdated { runs } => {
                self.active_runs = runs;
            }
            ServerEvent::SessionUpdated { session } => {
                if session.id == *current_session {
                    self.steps = session.steps.clone();
                    self.session = Some(session);
                }
            }
            ServerEvent::StepsUpdated { session_id, steps } => {
                if session_id == *current_session {
                    self.steps = steps;
                }
            }
            ServerEvent::SubagentUpdated {
                session_id,
                subagents,
            } => {
                if session_id == *current_session {
                    self.subagents = subagents;
                }
            }
            ServerEvent::BackgroundTaskUpdated { session_id, tasks } => {
                if session_id == *current_session {
                    self.background_tasks = tasks;
                }
            }
            ServerEvent::TasksReport {
                session_id,
                steps,
                subagents,
                background_tasks,
            } => {
                if session_id == *current_session {
                    self.steps = steps;
                    self.subagents = subagents;
                    self.background_tasks = background_tasks;
                    if let Some(ref mut tm) = self.tasks_modal {
                        let total = self.active_runs.len()
                            + self.subagents.len()
                            + self.background_tasks.len();
                        tm.cursor = tm.cursor.min(total.saturating_sub(1));
                    } else {
                        self.tasks_modal = Some(TasksModalState { cursor: 0 });
                    }
                }
            }
            ServerEvent::BtwReply {
                session_id,
                question,
                answer,
            } => {
                if session_id == *current_session {
                    self.push(EntryKind::Btw { question }, answer);
                }
            }
            ServerEvent::QuestionPrompt {
                session_id,
                question,
            } => {
                if session_id == *current_session {
                    self.question_modal = Some(QuestionModalState::new(question));
                }
            }
            ServerEvent::QuestionResolved {
                session_id,
                answer_summary,
                ..
            } => {
                if session_id == *current_session {
                    let was_open = self.question_modal.take().is_some();
                    if was_open && !answer_summary.trim().is_empty() {
                        self.push(
                            EntryKind::Notice {
                                level: "info".into(),
                            },
                            format!("Question answered: {answer_summary}"),
                        );
                    }
                }
            }
            ServerEvent::TurnStart {
                session_id: _,
                channel,
                user_text,
                images,
                ..
            } => {
                self.running = true;
                self.active_tool = None;
                self.live_reasoning.clear();
                self.live_text.clear();
                self.reset_auto_steps();
                self.push(
                    EntryKind::User {
                        channel,
                        attachments: images.iter().map(|i| i.label().to_string()).collect(),
                        time: now_hhmm(),
                    },
                    user_text,
                );
            }
            ServerEvent::TurnRedirected {
                channel,
                user_text,
                images,
                ..
            } => {
                self.running = true;
                self.active_tool = None;
                self.live_reasoning.clear();
                self.live_text.clear();
                self.push(
                    EntryKind::User {
                        channel,
                        attachments: images.iter().map(|i| i.label().to_string()).collect(),
                        time: now_hhmm(),
                    },
                    user_text,
                );
            }
            ServerEvent::MemoryPreflight {
                top_score,
                entities,
                injected_chars,
                ..
            } => {
                self.push(
                    EntryKind::Preflight,
                    format!(
                        "score={top_score:.3} • {injected_chars} chars • [{}]",
                        entities.join(", ")
                    ),
                );
            }
            ServerEvent::ReasoningDelta { delta, .. } => {
                self.live_reasoning.push_str(&delta);
            }
            ServerEvent::TextDelta { delta, .. } => {
                self.live_text.push_str(&delta);
            }
            ServerEvent::ToolStart {
                call_id,
                name,
                preview,
                ..
            } => {
                self.active_tool = Some(name.clone());
                self.track_auto_step(&name, &preview);
                self.push(
                    EntryKind::ToolStart {
                        name: name.clone(),
                        call_id,
                    },
                    format_tool_arg_brief(&name, &preview),
                );
            }
            ServerEvent::ToolResult {
                call_id,
                name,
                ok,
                bytes,
                diff,
                ..
            } => {
                self.active_tool = None;
                self.complete_auto_step(&name, ok);
                let mark = if ok {
                    format_bytes(bytes)
                } else {
                    format!("err ({})", format_bytes(bytes))
                };
                self.push(
                    EntryKind::ToolResult {
                        name,
                        call_id,
                        ok,
                        diff,
                    },
                    mark,
                );
            }
            ServerEvent::StepMessage { text, .. } => {
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if !r.trim().is_empty() {
                    self.push(EntryKind::Reasoning, r);
                }
                let trimmed = text.trim();
                let duplicate = !trimmed.is_empty()
                    && self
                        .entries
                        .last()
                        .is_some_and(|e| {
                        matches!(e.kind, EntryKind::Interim) && e.body.trim() == trimmed
                    });
                if !trimmed.is_empty() && !duplicate {
                    // Mensaje intermedio del turno: burbuja propia en scrollback TUI.
                    self.push(EntryKind::Interim, text);
                }
            }
            ServerEvent::TurnComplete {
                final_text, usage, ..
            } => {
                self.running = false;
                self.active_tool = None;
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if !r.trim().is_empty() {
                    self.push(EntryKind::Reasoning, r);
                }
                if !final_text.trim().is_empty() {
                    self.push(EntryKind::Assistant, final_text);
                }
                self.push(
                    EntryKind::Usage,
                    format!(
                        "prompt={} (cached={} {:.1}%, new={}) · ctx={} · out={}",
                        format_tokens(usage.total_prompt_tokens()),
                        format_tokens(usage.cache_read_tokens),
                        usage.cache_hit_ratio() * 100.0,
                        format_tokens(usage.input_tokens),
                        format_tokens(usage.active_context_tokens()),
                        format_tokens(usage.output_tokens),
                    ),
                );
            }
            ServerEvent::Notice { level, message, .. } => {
                self.push(EntryKind::Notice { level }, message);
            }
            ServerEvent::Error { message, .. } => {
                self.running = false;
                self.active_tool = None;
                self.push(
                    EntryKind::Notice {
                        level: "error".into(),
                    },
                    message,
                );
            }
            ServerEvent::SessionsList { sessions } => {
                if *open_picker {
                    *open_picker = false;
                    let selected = sessions
                        .iter()
                        .position(|s| s.id == *current_session)
                        .unwrap_or(0);
                    self.picker = Some(SessionPickerState {
                        sessions,
                        filter: String::new(),
                        selected,
                    });
                } else {
                    let lines: Vec<String> = sessions
                        .into_iter()
                        .map(|s| format!("{} | msgs={} | {}", s.id, s.message_count, s.cwd))
                        .collect();
                    self.push(
                        EntryKind::Notice {
                            level: "info".into(),
                        },
                        lines.join("\n"),
                    );
                }
            }
            ServerEvent::StatusReport {
                active_runs,
                sessions_count,
                memory_backend,
                model,
            } => {
                self.push(
                    EntryKind::Notice {
                        level: "info".into(),
                    },
                    format!("runs={active_runs} sessions={sessions_count} memory={memory_backend} model={model}"),
                );
            }
            ServerEvent::SchedulesUpdated { jobs } => {
                // La lista vive en el estado del panel; aqui solo se refleja el
                // cambio para que el indicador de "tareas programadas" se
                // actualice sin que el usuario tenga que pedir /schedule.
                self.schedules = jobs;
            }
        }
    }
}

impl QuestionModalState {
    fn new(question: PendingQuestion) -> Self {
        let selected = vec![Vec::new(); question.questions.len()];
        Self {
            question,
            q_idx: 0,
            cursor: 0,
            selected,
            custom_mode: false,
            custom_text: String::new(),
        }
    }
}

pub async fn connect_or_autostart(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    autostart: bool,
) -> anyhow::Result<UnixStream> {
    let sock = cfg
        .daemon
        .unix_socket
        .clone()
        .unwrap_or_else(|| paths.daemon_socket.clone());

    if let Ok(stream) = UnixStream::connect(&sock).await {
        return Ok(stream);
    }
    if !autostart {
        bail!("daemon socket not reachable at {}", sock.display());
    }

    let exe = std::env::current_exe().context("cannot resolve current kaede binary")?;
    StdCommand::new(exe)
        .arg("daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to auto-start kaede daemon")?;

    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(120)).await;
        if let Ok(stream) = UnixStream::connect(&sock).await {
            return Ok(stream);
        }
    }
    bail!("timed out waiting for kaede daemon socket at {}", sock.display())
}

#[derive(Debug)]
enum TuiInput {
    Server(ServerEvent),
    ConnectionChanged {
        connected: bool,
        notice: Option<String>,
    },
}

enum PumpOutcome {
    Disconnected,
    Shutdown,
}

#[derive(Clone)]
struct ReconnectSpec {
    cfg: AgentConfig,
    paths: KaedePaths,
    ws_url: Option<String>,
    ws_token: String,
    autostart: bool,
    init_frame: ClientFrame,
}

fn update_tracked_session_from_frame(tracked_session: &Arc<Mutex<String>>, frame: &ClientFrame) {
    match frame {
        ClientFrame::Subscribe { session_id } if session_id != "__latest__" => {
            *tracked_session.lock().unwrap() = session_id.clone();
        }
        ClientFrame::Command {
            command: ControlCommand::SwitchSession { session_id },
            ..
        } => {
            *tracked_session.lock().unwrap() = session_id.clone();
        }
        _ => {}
    }
}

fn update_tracked_session_from_event(tracked_session: &Arc<Mutex<String>>, ev: &ServerEvent) {
    if let ServerEvent::Snapshot { session, .. } = ev {
        *tracked_session.lock().unwrap() = session.id.clone();
    }
}

fn subscription_frame_for_reconnect(
    tracked_session: &Arc<Mutex<String>>,
    init_frame: &ClientFrame,
) -> ClientFrame {
    let sid = tracked_session.lock().unwrap().clone();
    if sid.is_empty() {
        init_frame.clone()
    } else {
        ClientFrame::Subscribe { session_id: sid }
    }
}

async fn connect_unix_with_grace(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    autostart: bool,
    is_reconnect: bool,
) -> anyhow::Result<UnixStream> {
    if !is_reconnect {
        return connect_or_autostart(cfg, paths, autostart).await;
    }
    let sock = cfg
        .daemon
        .unix_socket
        .clone()
        .unwrap_or_else(|| paths.daemon_socket.clone());
    // Tras un reinicio controlado (systemd / watchdog), esperamos brevemente
    // al socket gestionado por el servicio antes de intentar autoarrancar uno nuevo.
    for _ in 0..12 {
        if let Ok(stream) = UnixStream::connect(&sock).await {
            return Ok(stream);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    connect_or_autostart(cfg, paths, autostart).await
}

enum DaemonTransport {
    Unix {
        lines: tokio::io::Lines<BufReader<tokio::net::unix::OwnedReadHalf>>,
        writer: tokio::net::unix::OwnedWriteHalf,
    },
    Ws {
        tx: futures::stream::SplitSink<
            tokio_tungstenite::WebSocketStream<
                tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
            >,
            WsMsg,
        >,
        rx: futures::stream::SplitStream<
            tokio_tungstenite::WebSocketStream<
                tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
            >,
        >,
    },
}

impl DaemonTransport {
    async fn connect(
        spec: &ReconnectSpec,
        sub_frame: &ClientFrame,
        is_reconnect: bool,
    ) -> anyhow::Result<Self> {
        let mut conn = if let Some(ref url) = spec.ws_url {
            let (mut ws_stream, _) = connect_async(url)
                .await
                .with_context(|| format!("failed to connect WebSocket {url}"))?;
            if !spec.ws_token.is_empty() {
                let raw = serde_json::to_string(&ClientFrame::Auth {
                    token: spec.ws_token.clone(),
                })?;
                ws_stream.send(WsMsg::Text(raw.into())).await?;
            }
            let (tx, rx) = ws_stream.split();
            Self::Ws { tx, rx }
        } else {
            let stream =
                connect_unix_with_grace(&spec.cfg, &spec.paths, spec.autostart, is_reconnect)
                    .await?;
            let (reader, writer) = stream.into_split();
            Self::Unix {
                lines: BufReader::new(reader).lines(),
                writer,
            }
        };
        if !conn.send_frame(sub_frame).await {
            bail!("failed to send initial subscription frame");
        }
        Ok(conn)
    }

    async fn send_frame(&mut self, frame: &ClientFrame) -> bool {
        let Ok(mut raw) = serde_json::to_string(frame) else {
            return true;
        };
        match self {
            Self::Unix { writer, .. } => {
                raw.push('\n');
                writer.write_all(raw.as_bytes()).await.is_ok()
            }
            Self::Ws { tx, .. } => tx.send(WsMsg::Text(raw.into())).await.is_ok(),
        }
    }

    /// Returns `None` when the underlying socket/WebSocket disconnects or errors.
    async fn next_event(&mut self) -> Option<Option<ServerEvent>> {
        match self {
            Self::Unix { lines, .. } => match lines.next_line().await {
                Ok(Some(line)) => Some(serde_json::from_str::<ServerEvent>(&line).ok()),
                Ok(None) | Err(_) => None,
            },
            Self::Ws { rx, .. } => loop {
                match rx.next().await {
                    Some(Ok(WsMsg::Text(raw))) => {
                        return Some(serde_json::from_str::<ServerEvent>(&raw).ok());
                    }
                    Some(Ok(WsMsg::Ping(_))) | Some(Ok(WsMsg::Pong(_))) => continue,
                    Some(Ok(WsMsg::Close(_))) | Some(Err(_)) | None => return None,
                    Some(Ok(_)) => continue,
                }
            },
        }
    }
}

async fn pump_transport(
    conn: &mut DaemonTransport,
    rx_out: &mut mpsc::UnboundedReceiver<ClientFrame>,
    tx_in: &mpsc::UnboundedSender<TuiInput>,
    tracked_session: &Arc<Mutex<String>>,
) -> PumpOutcome {
    loop {
        tokio::select! {
            maybe_frame = rx_out.recv() => {
                let Some(frame) = maybe_frame else {
                    return PumpOutcome::Shutdown;
                };
                update_tracked_session_from_frame(tracked_session, &frame);
                if !conn.send_frame(&frame).await {
                    return PumpOutcome::Disconnected;
                }
            }
            maybe_ev = conn.next_event() => {
                let Some(parsed) = maybe_ev else {
                    return PumpOutcome::Disconnected;
                };
                if let Some(ev) = parsed {
                    update_tracked_session_from_event(tracked_session, &ev);
                    if tx_in.send(TuiInput::Server(ev)).is_err() {
                        return PumpOutcome::Shutdown;
                    }
                }
            }
        }
    }
}

async fn run_transport_supervisor(
    mut conn: DaemonTransport,
    spec: ReconnectSpec,
    mut rx_out: mpsc::UnboundedReceiver<ClientFrame>,
    tx_in: mpsc::UnboundedSender<TuiInput>,
    tracked_session: Arc<Mutex<String>>,
) {
    loop {
        match pump_transport(&mut conn, &mut rx_out, &tx_in, &tracked_session).await {
            PumpOutcome::Shutdown => break,
            PumpOutcome::Disconnected => {
                if tx_in
                    .send(TuiInput::ConnectionChanged {
                        connected: false,
                        notice: Some("Conexión con el daemon perdida. Reconectando...".into()),
                    })
                    .is_err()
                {
                    break;
                }
                let mut attempt = 0u32;
                conn = loop {
                    let backoff_ms = match attempt {
                        0 => 350,
                        1..=4 => 700,
                        _ => 1500,
                    };
                    attempt = attempt.saturating_add(1);
                    let delay = tokio::time::sleep(Duration::from_millis(backoff_ms));
                    tokio::pin!(delay);
                    loop {
                        tokio::select! {
                            _ = &mut delay => break,
                            _ = tx_in.closed() => return,
                            maybe = rx_out.recv() => {
                                if maybe.is_none() {
                                    return;
                                }
                            }
                        }
                    }
                    let sub_frame =
                        subscription_frame_for_reconnect(&tracked_session, &spec.init_frame);
                    let conn_res = tokio::select! {
                        _ = tx_in.closed() => return,
                        res = DaemonTransport::connect(&spec, &sub_frame, true) => res,
                    };
                    if let Ok(next) = conn_res {
                        if tx_in
                            .send(TuiInput::ConnectionChanged {
                                connected: true,
                                notice: Some("Reconectado al daemon.".into()),
                            })
                            .is_err()
                        {
                            return;
                        }
                        break next;
                    }
                };
            }
        }
    }
}

pub async fn run_tui(cfg: &AgentConfig, paths: &KaedePaths, opts: TuiOptions) -> anyhow::Result<()> {
    let (tx_out, rx_out) = mpsc::unbounded_channel::<ClientFrame>();
    let (tx_in, mut rx_in) = mpsc::unbounded_channel::<TuiInput>();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    let (init_frame, initial_session) = match opts.startup {
        TuiStartup::Fresh => (
            ClientFrame::CreateSession {
                title: None,
                cwd: Some(cwd.clone()),
                model: opts.initial_model.clone(),
                channel: Some(ChannelKind::Tui),
            },
            String::new(),
        ),
        TuiStartup::Latest => (
            ClientFrame::Subscribe {
                session_id: "__latest__".to_string(),
            },
            "__latest__".to_string(),
        ),
        TuiStartup::Attach(id) => (
            ClientFrame::Subscribe {
                session_id: id.clone(),
            },
            id,
        ),
    };

    let tracked_session = Arc::new(Mutex::new(if initial_session == "__latest__" {
        String::new()
    } else {
        initial_session.clone()
    }));

    let ws_token = if opts.ws_url.is_some() {
        let env_map = cfg.load_env_map(paths);
        cfg.resolve_secret(&cfg.daemon.auth_token, &cfg.daemon.auth_token_env, &env_map)
    } else {
        String::new()
    };
    let spec = ReconnectSpec {
        cfg: cfg.clone(),
        paths: paths.clone(),
        ws_url: opts.ws_url,
        ws_token,
        autostart: opts.autostart,
        init_frame: init_frame.clone(),
    };
    let conn = DaemonTransport::connect(&spec, &init_frame, false).await?;
    tokio::spawn(run_transport_supervisor(
        conn,
        spec,
        rx_out,
        tx_in,
        Arc::clone(&tracked_session),
    ));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = tui_loop(
        &mut terminal,
        &tx_out,
        &mut rx_in,
        initial_session,
        cwd,
        paths.blobs_dir.clone(),
        opts.initial_prompt,
        opts.initial_mode,
        opts.initial_model,
        opts.context_window_tokens,
    )
    .await;

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    )?;
    terminal.show_cursor()?;
    res
}

fn switch_to_session(
    state: &mut TuiState,
    current_session: &mut String,
    tx_out: &mpsc::UnboundedSender<ClientFrame>,
    target_id: String,
) {
    if target_id.is_empty() || target_id == *current_session {
        state.picker = None;
        state.tasks_modal = None;
        return;
    }
    state.record_current_session(current_session);
    *current_session = target_id.clone();
    state.scroll_from_bottom = 0;
    state.picker = None;
    state.tasks_modal = None;
    let _ = tx_out.send(ClientFrame::Subscribe {
        session_id: target_id,
    });
}

#[allow(clippy::too_many_arguments)]
async fn tui_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    tx_out: &mpsc::UnboundedSender<ClientFrame>,
    rx_in: &mut mpsc::UnboundedReceiver<TuiInput>,
    mut current_session: String,
    cwd: String,
    blobs_dir: PathBuf,
    mut pending_initial_prompt: Option<String>,
    mut pending_mode: Option<SessionMode>,
    mut pending_model: Option<String>,
    context_window_tokens: u64,
) -> anyhow::Result<()> {
    let mut state = TuiState::new(context_window_tokens);
    let mut term_events = EventStream::new();
    let mut spinner_interval = tokio::time::interval(Duration::from_millis(90));
    let mut open_picker_next = false;
    let mut mouse_hits = MouseHitMap::default();

    loop {
        terminal.draw(|f| render_ui(f, &state, &current_session, &mut mouse_hits))?;

        tokio::select! {
            _ = spinner_interval.tick() => {
                if !state.connected
                    || state.running
                    || state.steps.iter().any(|s| s.status == StepStatus::InProgress)
                    || state.subagents.iter().any(|s| s.status == SubagentStatus::Running)
                    || state.background_tasks.iter().any(|j| j.running)
                    || !state.active_runs.is_empty()
                {
                    state.spinner_tick = state.spinner_tick.wrapping_add(1);
                }
            }
            Some(ev) = rx_in.recv() => {
                state.apply_tui_input(ev, &mut current_session, &mut open_picker_next);
                if state.connected && !current_session.is_empty() {
                    if let Some(m) = pending_mode.take() {
                        let _ = tx_out.send(ClientFrame::Command {
                            session_id: current_session.clone(),
                            command: ControlCommand::SetMode { mode: m },
                            channel: ChannelKind::Tui,
                        });
                    }
                    if let Some(mdl) = pending_model.take() {
                        let _ = tx_out.send(ClientFrame::Command {
                            session_id: current_session.clone(),
                            command: ControlCommand::SetModel { model: mdl },
                            channel: ChannelKind::Tui,
                        });
                    }
                    if let Some(p) = pending_initial_prompt.take() {
                        let (clean, images) = extract_at_images(&p, Path::new(&cwd));
                        let _ = tx_out.send(ClientFrame::SendMessage {
                            session_id: current_session.clone(),
                            text: clean,
                            images,
                            channel: ChannelKind::Tui,
                            cwd: Some(cwd.clone()),
                        });
                    }
                }
            }
            maybe_term = term_events.next() => {
                let Some(Ok(term_ev)) = maybe_term else {
                    break;
                };
                // Eventos de mouse: rueda (chat o modal activo) y clic izquierdo
                // para cambiar entre sesiones activas, abrir paneles y cerrar modales.
                if let Event::Mouse(m) = term_ev {
                    match m.kind {
                        MouseEventKind::ScrollUp => {
                            if let Some(ref mut dm) = state.diff_modal {
                                dm.scroll = dm.scroll.saturating_sub(3);
                            } else if let Some(ref mut picker) = state.picker {
                                picker.selected = picker.selected.saturating_sub(1);
                            } else if let Some(ref mut tm) = state.tasks_modal {
                                tm.cursor = tm.cursor.saturating_sub(1);
                            } else if let Some(ref mut qm) = state.question_modal {
                                qm.cursor = qm.cursor.saturating_sub(1);
                            } else if state.context_modal.is_none() {
                                state.scroll_from_bottom =
                                    state.scroll_from_bottom.saturating_add(3);
                            }
                        }
                        MouseEventKind::ScrollDown => {
                            if let Some(ref mut dm) = state.diff_modal {
                                dm.scroll = dm.scroll.saturating_add(3);
                            } else if let Some(ref mut picker) = state.picker {
                                let len = picker.filtered().len();
                                if picker.selected + 1 < len {
                                    picker.selected += 1;
                                }
                            } else if state.tasks_modal.is_some() {
                                let total = state.active_runs.len()
                                    + state.subagents.len()
                                    + state.background_tasks.len();
                                if let Some(ref mut tm) = state.tasks_modal
                                    && tm.cursor + 1 < total
                                {
                                    tm.cursor += 1;
                                }
                            } else if let Some(ref mut qm) = state.question_modal {
                                let opts_len = qm.question.questions[qm.q_idx].options.len();
                                if qm.cursor + 1 < opts_len {
                                    qm.cursor += 1;
                                }
                            } else if state.context_modal.is_none() {
                                state.scroll_from_bottom =
                                    state.scroll_from_bottom.saturating_sub(3);
                            }
                        }
                        MouseEventKind::Down(MouseButton::Left) => {
                            if let Some(action) = mouse_hits.hit(m.column, m.row) {
                                match action {
                                    MouseAction::SwitchSession(target_id) => {
                                        if state.connected {
                                            switch_to_session(
                                                &mut state,
                                                &mut current_session,
                                                tx_out,
                                                target_id,
                                            );
                                        }
                                    }
                                    MouseAction::AbortSession(sid) => {
                                        if state.connected {
                                            let _ = tx_out.send(ClientFrame::Command {
                                                session_id: sid,
                                                command: ControlCommand::Abort,
                                                channel: ChannelKind::Tui,
                                            });
                                        }
                                    }
                                    MouseAction::KillTask { kind, id } => {
                                        if state.connected && !current_session.is_empty() {
                                            let _ = tx_out.send(ClientFrame::KillTask {
                                                session_id: current_session.clone(),
                                                kind: kind.to_string(),
                                                id,
                                            });
                                        }
                                    }
                                    MouseAction::OpenTasksModal => {
                                        state.tasks_modal = Some(TasksModalState { cursor: 0 });
                                        if state.connected && !current_session.is_empty() {
                                            let _ = tx_out.send(ClientFrame::ListTasks {
                                                session_id: current_session.clone(),
                                            });
                                        }
                                    }
                                    MouseAction::OpenSessionPicker => {
                                        if state.connected {
                                            open_picker_next = true;
                                            let _ = tx_out.send(ClientFrame::ListSessions);
                                        }
                                    }
                                    MouseAction::OpenContextModal => {
                                        state.context_modal = Some(ContextModalState);
                                        if state.connected {
                                            let _ = tx_out.send(ClientFrame::Status);
                                        }
                                    }
                                    MouseAction::ToggleTasksPanel => {
                                        state.show_tasks_panel = !state.show_tasks_panel;
                                    }
                                    MouseAction::ToggleReasoning => {
                                        state.show_reasoning = !state.show_reasoning;
                                    }
                                    MouseAction::ToggleMode => {
                                        if state.connected && !current_session.is_empty() {
                                            let next_mode =
                                                match state.session.as_ref().map(|s| s.mode) {
                                                    Some(SessionMode::Plan) => SessionMode::Build,
                                                    _ => SessionMode::Plan,
                                                };
                                            let _ = tx_out.send(ClientFrame::Command {
                                                session_id: current_session.clone(),
                                                command: ControlCommand::SetMode {
                                                    mode: next_mode,
                                                },
                                                channel: ChannelKind::Tui,
                                            });
                                        }
                                    }
                                    MouseAction::CloseModal => {
                                        if state.picker.is_some() {
                                            state.picker = None;
                                        } else if state.tasks_modal.is_some() {
                                            state.tasks_modal = None;
                                        } else if state.diff_modal.is_some() {
                                            state.diff_modal = None;
                                        } else if state.context_modal.is_some() {
                                            state.context_modal = None;
                                        }
                                    }
                                    MouseAction::SelectQuestionOption(opt_idx) => {
                                        if let Some(ref mut qm) = state.question_modal {
                                            let opts_len =
                                                qm.question.questions[qm.q_idx].options.len();
                                            let multi =
                                                qm.question.questions[qm.q_idx].is_multi_select;
                                            if opt_idx < opts_len {
                                                qm.custom_mode = false;
                                                qm.cursor = opt_idx;
                                                let sel = &mut qm.selected[qm.q_idx];
                                                if multi {
                                                    if let Some(pos) =
                                                        sel.iter().position(|&x| x == opt_idx)
                                                    {
                                                        sel.remove(pos);
                                                    } else {
                                                        sel.push(opt_idx);
                                                    }
                                                } else {
                                                    *sel = vec![opt_idx];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
                if let Event::Paste(text) = term_ev {
                    // Bracketed paste: el terminal entrega el texto completo de una
                    // vez. Si son rutas de fichero, se adjuntan; si no, se inserta
                    // como texto normal en el composer.
                    // Con un modal abierto el composer no es el foco: se ignora.
                    if state.question_modal.is_some()
                        || state.context_modal.is_some()
                        || state.picker.is_some()
                        || state.diff_modal.is_some()
                        || state.tasks_modal.is_some()
                    {
                        continue;
                    }
                    let files = pasted_text_as_files(&text);
                    if !files.is_empty() {
                        let items: Vec<PendingAttachment> = files
                            .iter()
                            .filter_map(|p| pending_from_path(p))
                            .collect();
                        let added = state.add_attachments(items);
                        if added > 0 {
                            state.push(
                                EntryKind::Notice {
                                    level: "info".into(),
                                },
                                format!("Adjuntado(s) {added} archivo(s) desde el portapapeles."),
                            );
                        }
                    } else {
                        state.insert_pasted_text(&text);
                    }
                    continue;
                }
                if let Event::Key(key) = term_ev {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }

                    // Global Ctrl+C: interrupt active generation or double-press to exit.
                    if (key.code, key.modifiers) == (KeyCode::Char('c'), KeyModifiers::CONTROL) {
                        if state.connected && state.running {
                            let _ = tx_out.send(ClientFrame::Command {
                                session_id: current_session.clone(),
                                command: ControlCommand::Abort,
                                channel: ChannelKind::Tui,
                            });
                            state.last_ctrl_c = Some(Instant::now());
                            continue;
                        }
                        if state
                            .last_ctrl_c
                            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
                        {
                            break;
                        }
                        state.last_ctrl_c = Some(Instant::now());
                        state.push(
                            EntryKind::Notice {
                                level: "info".into(),
                            },
                            "Press Ctrl+C again to exit (or Ctrl+D / /exit).",
                        );
                        continue;
                    }

                    // Question modal takes highest priority.
                    if let Some(ref mut qm) = state.question_modal {
                        let cur_opts_len = qm.question.questions[qm.q_idx].options.len();
                        let multi = qm.question.questions[qm.q_idx].is_multi_select;
                        if qm.custom_mode {
                            match key.code {
                                KeyCode::Esc | KeyCode::Tab => qm.custom_mode = false,
                                KeyCode::Backspace => {
                                    qm.custom_text.pop();
                                }
                                KeyCode::Enter => {
                                    let qid = qm.question.id.clone();
                                    let answers = qm.selected.clone();
                                    let custom = (!qm.custom_text.trim().is_empty())
                                        .then(|| qm.custom_text.clone());
                                    state.question_modal = None;
                                    let _ = tx_out.send(ClientFrame::AnswerQuestion {
                                        session_id: current_session.clone(),
                                        question_id: qid,
                                        answers,
                                        custom_text: custom,
                                    });
                                }
                                KeyCode::Char(c) => qm.custom_text.push(c),
                                _ => {}
                            }
                            continue;
                        }
                        match key.code {
                            KeyCode::Up => qm.cursor = qm.cursor.saturating_sub(1),
                            KeyCode::Down => {
                                if qm.cursor + 1 < cur_opts_len {
                                    qm.cursor += 1;
                                }
                            }
                            KeyCode::Char(' ') => {
                                let sel = &mut qm.selected[qm.q_idx];
                                if multi {
                                    if let Some(pos) = sel.iter().position(|&x| x == qm.cursor) {
                                        sel.remove(pos);
                                    } else {
                                        sel.push(qm.cursor);
                                    }
                                } else {
                                    *sel = vec![qm.cursor];
                                }
                            }
                            KeyCode::Char(d @ '1'..='9') => {
                                let idx = (d as u8 - b'1') as usize;
                                if idx < cur_opts_len {
                                    qm.cursor = idx;
                                    let sel = &mut qm.selected[qm.q_idx];
                                    if multi {
                                        if let Some(pos) = sel.iter().position(|&x| x == idx) {
                                            sel.remove(pos);
                                        } else {
                                            sel.push(idx);
                                        }
                                    } else {
                                        *sel = vec![idx];
                                    }
                                }
                            }
                            KeyCode::Tab => qm.custom_mode = true,
                            KeyCode::Enter => {
                                if qm.selected[qm.q_idx].is_empty() && cur_opts_len > 0 {
                                    qm.selected[qm.q_idx] = vec![qm.cursor];
                                }
                                if qm.q_idx + 1 < qm.question.questions.len() {
                                    qm.q_idx += 1;
                                    qm.cursor = 0;
                                } else {
                                    let qid = qm.question.id.clone();
                                    let answers = qm.selected.clone();
                                    state.question_modal = None;
                                    let _ = tx_out.send(ClientFrame::AnswerQuestion {
                                        session_id: current_session.clone(),
                                        question_id: qid,
                                        answers,
                                        custom_text: None,
                                    });
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }

                    // Context modal handling
                    if state.context_modal.is_some() {
                        if matches!(key.code, KeyCode::Esc | KeyCode::Char('q')) {
                            state.context_modal = None;
                        }
                        continue;
                    }

                    // Diff modal handling
                    if let Some(ref mut dm) = state.diff_modal {
                        match key.code {
                            KeyCode::Esc | KeyCode::Char('q') => state.diff_modal = None,
                            KeyCode::Up => dm.scroll = dm.scroll.saturating_sub(2),
                            KeyCode::Down => dm.scroll = dm.scroll.saturating_add(2),
                            KeyCode::PageUp => dm.scroll = dm.scroll.saturating_sub(15),
                            KeyCode::PageDown => dm.scroll = dm.scroll.saturating_add(15),
                            _ => {}
                        }
                        continue;
                    }

                    // Tasks & Agents Manager modal handling
                    if state.tasks_modal.is_some() {
                        let run_ids: Vec<String> = state
                            .active_runs
                            .iter()
                            .map(|r| r.session_id.clone())
                            .collect();
                        let run_len = run_ids.len();
                        let total_items =
                            run_len + state.subagents.len() + state.background_tasks.len();
                        let mut close_modal = false;
                        let mut switch_target: Option<String> = None;
                        if let Some(ref mut tm) = state.tasks_modal {
                            match key.code {
                                KeyCode::Esc | KeyCode::Char('q') => close_modal = true,
                                KeyCode::Up => tm.cursor = tm.cursor.saturating_sub(1),
                                KeyCode::Down => {
                                    if tm.cursor + 1 < total_items {
                                        tm.cursor += 1;
                                    }
                                }
                                KeyCode::Enter => {
                                    if let Some(target_id) = run_ids.get(tm.cursor).cloned() {
                                        switch_target = Some(target_id);
                                        close_modal = true;
                                    }
                                }
                                KeyCode::Char('k') | KeyCode::Char('K') => {
                                    let idx = tm.cursor;
                                    if let Some(sid) = run_ids.get(idx).cloned() {
                                        let _ = tx_out.send(ClientFrame::Command {
                                            session_id: sid,
                                            command: ControlCommand::Abort,
                                            channel: ChannelKind::Tui,
                                        });
                                    } else {
                                        let sub_idx = idx.saturating_sub(run_len);
                                        if sub_idx < state.subagents.len() {
                                            let sub_id = state.subagents[sub_idx].id.clone();
                                            let _ = tx_out.send(ClientFrame::KillTask {
                                                session_id: current_session.clone(),
                                                kind: "subagent".to_string(),
                                                id: sub_id,
                                            });
                                        } else if sub_idx - state.subagents.len()
                                            < state.background_tasks.len()
                                        {
                                            let job_id = state.background_tasks
                                                [sub_idx - state.subagents.len()]
                                            .id
                                            .clone();
                                            let _ = tx_out.send(ClientFrame::KillTask {
                                                session_id: current_session.clone(),
                                                kind: "job".to_string(),
                                                id: job_id,
                                            });
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(target_id) = switch_target {
                            switch_to_session(&mut state, &mut current_session, tx_out, target_id);
                        } else if close_modal {
                            state.tasks_modal = None;
                        }
                        continue;
                    }

                    // `/resume` Session Picker modal handling
                    if state.picker.is_some() {
                        let filtered_ids: Vec<String> = state
                            .picker
                            .as_ref()
                            .map(|p| p.filtered().into_iter().map(|s| s.id.clone()).collect())
                            .unwrap_or_default();
                        let mut create_new = false;
                        let mut switch_target: Option<String> = None;
                        if let Some(ref mut picker) = state.picker {
                            match key.code {
                                KeyCode::Esc => state.picker = None,
                                KeyCode::Up => picker.selected = picker.selected.saturating_sub(1),
                                KeyCode::Down => {
                                    if picker.selected + 1 < filtered_ids.len() {
                                        picker.selected += 1;
                                    }
                                }
                                KeyCode::Backspace => {
                                    picker.filter.pop();
                                    picker.selected = 0;
                                }
                                KeyCode::Char('n') | KeyCode::Char('N')
                                    if picker.filter.is_empty() =>
                                {
                                    create_new = true;
                                }
                                KeyCode::Enter => {
                                    if let Some(target_id) =
                                        filtered_ids.get(picker.selected).cloned()
                                    {
                                        switch_target = Some(target_id);
                                    }
                                }
                                KeyCode::Char(c) => {
                                    picker.filter.push(c);
                                    picker.selected = 0;
                                }
                                _ => {}
                            }
                        }
                        if create_new {
                            state.record_current_session(&current_session);
                            state.scroll_from_bottom = 0;
                            state.picker = None;
                            let _ = tx_out.send(ClientFrame::CreateSession {
                                title: None,
                                cwd: Some(cwd.clone()),
                                model: None,
                                channel: Some(ChannelKind::Tui),
                            });
                        } else if let Some(target_id) = switch_target {
                            switch_to_session(&mut state, &mut current_session, tx_out, target_id);
                        }
                        continue;
                    }

                    // Main composer & Agy global/prompt shortcuts
                    let slash_matches = matching_slash_hints(&state.input);
                    match (key.code, key.modifiers) {
                        (KeyCode::Esc, _) => {
                            if state.connected && state.running {
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::Abort,
                                    channel: ChannelKind::Tui,
                                });
                            } else if !state.input.is_empty() {
                                state.clear_input();
                            } else if state
                                .last_esc
                                .is_some_and(|t| t.elapsed() < Duration::from_millis(600))
                            {
                                state.last_esc = None;
                                open_picker_next = true;
                                let _ = tx_out.send(ClientFrame::ListSessions);
                            } else {
                                state.last_esc = Some(Instant::now());
                            }
                        }
                        (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                            if state.input.is_empty() {
                                break;
                            } else {
                                state.delete_char_at_cursor();
                            }
                        }
                        (KeyCode::Char('l'), KeyModifiers::CONTROL) => {
                            let _ = terminal.clear();
                        }
                        (KeyCode::Char('r'), KeyModifiers::CONTROL)
                        | (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
                            state.show_reasoning = !state.show_reasoning;
                        }
                        (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
                            state.show_tasks_panel = !state.show_tasks_panel;
                        }
                        (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
                            open_picker_next = true;
                            let _ = tx_out.send(ClientFrame::ListSessions);
                        }
                        (KeyCode::Char('n'), KeyModifiers::CONTROL) => {
                            state.record_current_session(&current_session);
                            state.scroll_from_bottom = 0;
                            let _ = tx_out.send(ClientFrame::CreateSession {
                                title: None,
                                cwd: Some(cwd.clone()),
                                model: None,
                                channel: Some(ChannelKind::Tui),
                            });
                        }
                        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
                            let _ = tx_out.send(ClientFrame::Command {
                                session_id: current_session.clone(),
                                command: ControlCommand::Abort,
                                channel: ChannelKind::Tui,
                            });
                        }
                        (KeyCode::Char('a'), KeyModifiers::CONTROL) | (KeyCode::Home, _) => {
                            state.cursor = 0;
                        }
                        (KeyCode::Char('e'), KeyModifiers::CONTROL) | (KeyCode::End, _) => {
                            state.cursor = state.input.chars().count();
                        }
                        (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                            let byte_idx = char_to_byte_idx(&state.input, state.cursor);
                            state.input.replace_range(..byte_idx, "");
                            state.cursor = 0;
                        }
                        (KeyCode::Char('w'), KeyModifiers::CONTROL) => {
                            state.delete_prev_word();
                        }
                        (KeyCode::Char('v'), KeyModifiers::CONTROL) => {
                            if state.question_modal.is_some()
                                || state.picker.is_some()
                                || state.diff_modal.is_some()
                                || state.tasks_modal.is_some()
                                || state.context_modal.is_some()
                            {
                                continue;
                            }
                            // Ctrl+V unificado: imagen, ficheros o texto del portapapeles.
                            let payload = read_clipboard();
                            match payload {
                                ClipboardPayload::Image { .. } | ClipboardPayload::Files(_) => {
                                    let items = materialize_clipboard(payload, &blobs_dir);
                                    let added = state.add_attachments(items);
                                    if added > 0 {
                                        state.push(
                                            EntryKind::Notice {
                                                level: "info".into(),
                                            },
                                            format!(
                                                "Adjuntado(s) {added} archivo(s) desde el portapapeles."
                                            ),
                                        );
                                    } else {
                                        state.push(
                                            EntryKind::Notice {
                                                level: "warn".into(),
                                            },
                                            "No se pudo leer el portapapeles.",
                                        );
                                    }
                                }
                                ClipboardPayload::Text(text) => {
                                    let files = pasted_text_as_files(&text);
                                    if !files.is_empty() {
                                        let items: Vec<PendingAttachment> = files
                                            .iter()
                                            .filter_map(|p| pending_from_path(p))
                                            .collect();
                                        let added = state.add_attachments(items);
                                        if added > 0 {
                                            state.push(
                                                EntryKind::Notice {
                                                    level: "info".into(),
                                                },
                                                format!(
                                                    "Adjuntado(s) {added} archivo(s) desde el portapapeles."
                                                ),
                                            );
                                        }
                                    } else {
                                        state.insert_pasted_text(&text);
                                    }
                                }
                                ClipboardPayload::Empty => {
                                    state.push(
                                        EntryKind::Notice {
                                            level: "warn".into(),
                                        },
                                        "Portapapeles vacio o sin soporte (wl-paste/xclip).",
                                    );
                                }
                            }
                        }
                        (KeyCode::Left, _) => {
                            state.cursor = state.cursor.saturating_sub(1);
                        }
                        (KeyCode::Right, _) => {
                            let max_c = state.input.chars().count();
                            if state.cursor < max_c {
                                state.cursor += 1;
                            }
                        }
                        (KeyCode::BackTab, _) => {
                            if !current_session.is_empty() {
                                let next_mode = match state.session.as_ref().map(|s| s.mode) {
                                    Some(SessionMode::Plan) => SessionMode::Build,
                                    _ => SessionMode::Plan,
                                };
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode { mode: next_mode },
                                    channel: ChannelKind::Tui,
                                });
                            }
                        }
                        (KeyCode::Tab, KeyModifiers::NONE) => {
                            if !slash_matches.is_empty() {
                                if let Some((cmd, _)) = slash_matches.get(state.slash_idx) {
                                    let needs_arg = matches!(
                                        *cmd,
                                        "/resume" | "/plan" | "/mode" | "/cwd" | "/model" | "/reasoning" | "/rename" | "/route" | "/btw" | "/rewind"
                                    );
                                    state.set_input(if needs_arg {
                                        format!("{cmd} ")
                                    } else {
                                        (*cmd).to_string()
                                    });
                                }
                            } else if !current_session.is_empty() {
                                let next_mode = match state.session.as_ref().map(|s| s.mode) {
                                    Some(SessionMode::Plan) => SessionMode::Build,
                                    _ => SessionMode::Plan,
                                };
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode { mode: next_mode },
                                    channel: ChannelKind::Tui,
                                });
                            }
                        }
                        (KeyCode::Up, _) => {
                            if !slash_matches.is_empty() {
                                state.slash_idx = state.slash_idx.saturating_sub(1);
                            } else if !state.history.is_empty() {
                                let next_idx = match state.history_idx {
                                    None => state.history.len() - 1,
                                    Some(i) => i.saturating_sub(1),
                                };
                                state.history_idx = Some(next_idx);
                                state.set_input(state.history[next_idx].clone());
                            }
                        }
                        (KeyCode::Down, _) => {
                            if !slash_matches.is_empty() {
                                if state.slash_idx + 1 < slash_matches.len() {
                                    state.slash_idx += 1;
                                }
                            } else if let Some(idx) = state.history_idx {
                                if idx + 1 < state.history.len() {
                                    let next_idx = idx + 1;
                                    state.history_idx = Some(next_idx);
                                    state.set_input(state.history[next_idx].clone());
                                } else {
                                    state.clear_input();
                                }
                            }
                        }
                        (KeyCode::PageUp, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_add(6);
                        }
                        (KeyCode::PageDown, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_sub(6);
                        }
                        (KeyCode::Backspace, _) => {
                            if state.input.is_empty() && !state.attachments.is_empty() {
                                if let Some(removed) = state.pop_attachment() {
                                    state.push(
                                        EntryKind::Notice {
                                            level: "info".into(),
                                        },
                                        format!("Adjunto quitado: {}", removed.label),
                                    );
                                }
                            } else {
                                state.backspace_char();
                            }
                        }
                        (KeyCode::Delete, _) => {
                            state.delete_char_at_cursor();
                        }
                        (KeyCode::Enter, KeyModifiers::SHIFT)
                        | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
                            state.insert_char('\n');
                        }
                        (KeyCode::Enter, _) => {
                            let msg = state.input.trim().to_string();
                            if msg.is_empty() && state.attachments.is_empty() {
                                continue;
                            }
                            if state.history.last().is_none_or(|h| h != &msg) && !msg.is_empty() {
                                state.history.push(msg.clone());
                            }
                            if msg == "/quit" || msg == "/exit" {
                                break;
                            }
                            if msg == "/help" {
                                state.clear_input();
                                let help_text = SLASH_HINTS
                                    .iter()
                                    .map(|(k, v)| format!("{k:16} {v}"))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                state.push(
                                    EntryKind::Notice {
                                        level: "info".into(),
                                    },
                                    format!(
                                        "{help_text}\n\nShortcuts: Shift+Tab mode • Ctrl+S /resume picker • Ctrl+N clean session • Ctrl+O reasoning • Ctrl+T tasks • Ctrl+L clear view • Esc/Ctrl+X abort • Double Ctrl+C / Ctrl+D exit"
                                    ),
                                );
                                continue;
                            }
                            if msg == "/diff" {
                                state.clear_input();
                                let active_cwd = state
                                    .session
                                    .as_ref()
                                    .map(|s| s.cwd.as_str())
                                    .unwrap_or(cwd.as_str());
                                let diff_txt = collect_workspace_diff(active_cwd);
                                state.diff_modal = Some(DiffModalState {
                                    diff_text: diff_txt,
                                    scroll: 0,
                                });
                                continue;
                            }
                            if msg == "/copy" {
                                state.clear_input();
                                if let Some(last) = state.last_assistant_text() {
                                    let msg_out = match copy_to_clipboard(last) {
                                        Ok(tool) => format!("Copied latest response ({} chars) via {tool}", last.len()),
                                        Err(err) => format!("Clipboard unavailable: {err:#}"),
                                    };
                                    state.push(
                                        EntryKind::Notice {
                                            level: "info".into(),
                                        },
                                        msg_out,
                                    );
                                } else {
                                    state.push(
                                        EntryKind::Notice {
                                            level: "warn".into(),
                                        },
                                        "No assistant response yet to copy.",
                                    );
                                }
                                continue;
                            }
                            if !state.connected {
                                state.push(
                                    EntryKind::Notice {
                                        level: "warn".into(),
                                    },
                                    "Daemon desconectado. Mensaje y adjuntos conservados; espera la reconexión.",
                                );
                                continue;
                            }
                            if msg == "/resume" || msg == "/sessions" {
                                state.clear_input();
                                open_picker_next = true;
                                let _ = tx_out.send(ClientFrame::ListSessions);
                                continue;
                            }
                            if msg == "/tasks" || msg == "/agents" {
                                state.clear_input();
                                if !current_session.is_empty() {
                                    let _ = tx_out.send(ClientFrame::ListTasks {
                                        session_id: current_session.clone(),
                                    });
                                }
                                continue;
                            }
                            if msg == "/context" || msg == "/status" {
                                state.clear_input();
                                state.context_modal = Some(ContextModalState);
                                let _ = tx_out.send(ClientFrame::Status);
                                continue;
                            }
                            if let Some(btw_q) = msg.strip_prefix("/btw ") {
                                state.clear_input();
                                let q = btw_q.trim();
                                if !q.is_empty() && !current_session.is_empty() {
                                    let _ = tx_out.send(ClientFrame::Btw {
                                        session_id: current_session.clone(),
                                        prompt: q.to_string(),
                                    });
                                }
                                continue;
                            }
                            if let Some(plan_rest) = msg.strip_prefix("/plan") {
                                if current_session.is_empty() {
                                    state.push(
                                        EntryKind::Notice {
                                            level: "warn".into(),
                                        },
                                        "Connecting session... input preserved, try again in a moment.",
                                    );
                                    continue;
                                }
                                let trimmed_task = plan_rest.trim();
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode {
                                        mode: SessionMode::Plan,
                                    },
                                    channel: ChannelKind::Tui,
                                });
                                if !trimmed_task.is_empty() || !state.attachments.is_empty() {
                                    let pending = state.take_attachments();
                                    state.clear_input();
                                    let active_cwd = state
                                        .session
                                        .as_ref()
                                        .map(|s| s.cwd.clone())
                                        .unwrap_or_else(|| cwd.clone());
                                    let (clean_msg, mut images) =
                                        extract_at_images(trimmed_task, Path::new(&active_cwd));
                                    images.extend(pending);
                                    let _ = tx_out.send(ClientFrame::SendMessage {
                                        session_id: current_session.clone(),
                                        text: clean_msg,
                                        images,
                                        channel: ChannelKind::Tui,
                                        cwd: Some(active_cwd),
                                    });
                                } else {
                                    state.clear_input();
                                }
                                continue;
                            }
                            if let Some(cmd) = parse_tui_command(&msg, &mut current_session) {
                                state.clear_input();
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: cmd,
                                    channel: ChannelKind::Tui,
                                });
                                continue;
                            }
                            if current_session.is_empty() {
                                state.push(
                                    EntryKind::Notice {
                                        level: "warn".into(),
                                    },
                                    "Connecting session... input and attachments preserved, try again in a moment.",
                                );
                                continue;
                            }
                            let pending = state.take_attachments();
                            state.clear_input();
                            state.scroll_from_bottom = 0;
                            let active_cwd = state
                                .session
                                .as_ref()
                                .map(|s| s.cwd.clone())
                                .unwrap_or_else(|| cwd.clone());
                            let (clean_msg, mut images) =
                                extract_at_images(&msg, Path::new(&active_cwd));
                            images.extend(pending);
                            let _ = tx_out.send(ClientFrame::SendMessage {
                                session_id: current_session.clone(),
                                text: clean_msg,
                                images,
                                channel: ChannelKind::Tui,
                                cwd: Some(active_cwd),
                            });
                        }
                        (KeyCode::Char(c), mods) if !mods.contains(KeyModifiers::CONTROL) => {
                            state.insert_char(c);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
}

fn matching_slash_hints(input: &str) -> Vec<(&'static str, &'static str)> {
    if !input.starts_with('/') || input.contains(' ') || input.contains('\n') {
        return Vec::new();
    }
    SLASH_HINTS
        .iter()
        .copied()
        .filter(|(c, _)| c.starts_with(input))
        .take(7)
        .collect()
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

/// Hora local actual en formato `HH:MM`, para las burbujas del feed.
fn now_hhmm() -> String {
    chrono::Local::now().format("%H:%M").to_string()
}

/// Extrae `HH:MM` en hora local de un timestamp RFC3339.
///
/// Si el timestamp no se puede parsear se devuelve vacio: la burbuja
/// simplemente no muestra hora en vez de mostrar basura.
fn hhmm_from_rfc3339(ts: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(ts)
        .map(|dt| dt.with_timezone(&chrono::Local).format("%H:%M").to_string())
        .unwrap_or_default()
}

fn collect_workspace_diff(cwd: &str) -> String {
    let status = StdCommand::new("git")
        .args(["status", "--short"])
        .current_dir(cwd)
        .output();
    let diff = StdCommand::new("git")
        .args(["diff", "--no-color"])
        .current_dir(cwd)
        .output();
    let mut out = String::new();
    if let Ok(s) = status {
        let txt = String::from_utf8_lossy(&s.stdout).trim().to_string();
        if !txt.is_empty() {
            out.push_str("=== git status ===\n");
            out.push_str(&txt);
            out.push_str("\n\n");
        }
    }
    if let Ok(d) = diff {
        let txt = String::from_utf8_lossy(&d.stdout).trim().to_string();
        if !txt.is_empty() {
            out.push_str(&txt);
        }
    }
    if out.trim().is_empty() {
        "No modified tracked or untracked changes in workspace.".to_string()
    } else {
        out
    }
}

fn copy_to_clipboard(text: &str) -> anyhow::Result<&'static str> {
    for (bin, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("xsel", &["-b"][..]),
    ] {
        if let Ok(mut child) = StdCommand::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|st| st.success()) {
                return Ok(bin);
            }
        }
    }
    bail!("neither wl-copy, xclip, nor xsel succeeded")
}

/// Contenido relevante del portapapeles del sistema.
enum ClipboardPayload {
    Text(String),
    Files(Vec<PathBuf>),
    Image { bytes: Vec<u8>, mime: String },
    Empty,
}

/// Ejecuta un binario y devuelve stdout si termina con exito.
fn run_capture(bin: &str, args: &[&str]) -> Option<Vec<u8>> {
    run_capture_env(bin, args, &[])
}

/// Ejecuta un binario con variables de entorno extra y un timeout duro.
///
/// Sin timeout, un `wl-paste` colgado (portapapeles vacio o compositor
/// ocupado) congela el event loop del TUI y el usuario no ve nada al pulsar
/// Ctrl+V. Preferimos rendirnos y avisar antes que bloquear la interfaz.
fn run_capture_env(bin: &str, args: &[&str], envs: &[(&str, &str)]) -> Option<Vec<u8>> {
    use std::io::Read as _;

    let mut cmd = StdCommand::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().ok()?;

    let mut stdout = child.stdout.take()?;
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        let _ = tx.send(buf);
    });

    let deadline = Duration::from_millis(1500);
    match rx.recv_timeout(deadline) {
        Ok(buf) => {
            // El proceso ya cerro stdout; esperamos su codigo de salida.
            let status = child.wait().ok()?;
            if status.success() { Some(buf) } else { None }
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            None
        }
    }
}

/// Resuelve el socket Wayland real.
///
/// `WAYLAND_DISPLAY` puede venir vacio en sesiones lanzadas desde systemd o
/// desde un lanzador grafico, y entonces `wl-paste` cae al default
/// `wayland-0`, que puede no existir si el compositor usa otro nombre. Aqui se
/// busca el socket de verdad en `XDG_RUNTIME_DIR` y se devuelve el nombre a
/// exportar.
fn resolve_wayland_display() -> Option<String> {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);

    if let Some(current) = std::env::var_os("WAYLAND_DISPLAY") {
        let current = current.to_string_lossy().to_string();
        if !current.is_empty() {
            // Si es ruta absoluta o el socket existe, vale tal cual.
            let p = PathBuf::from(&current);
            if p.is_absolute() && p.exists() {
                return Some(current);
            }
            if let Some(ref dir) = runtime_dir
                && dir.join(&current).exists()
            {
                return Some(current);
            }
        }
    }

    // Escaneo: cualquier `wayland-*` que sea un socket.
    let dir = runtime_dir?;
    let mut candidates: Vec<String> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with("wayland-") || name.ends_with(".lock") {
                return None;
            }
            // Un socket real: el fichero existe y no es regular.
            let meta = e.metadata().ok()?;
            if meta.file_type().is_socket() {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// Lee el portapapeles unificado: imagenes, ficheros o texto.
///
/// Prioriza Wayland (`wl-paste`) cuando hay sesion Wayland y cae a X11
/// (`xclip`/`xsel`). El orden de preferencia es imagen > ficheros > texto para
/// que copiar una imagen desde un navegador o un capturador no se pierda como
/// texto vacio.
fn read_clipboard() -> ClipboardPayload {
    let wl_display = resolve_wayland_display();

    if let Some(ref display) = wl_display
        && let Some(payload) = read_clipboard_wl(display)
    {
        return payload;
    }
    if let Some(payload) = read_clipboard_x11() {
        return payload;
    }
    ClipboardPayload::Empty
}

fn read_clipboard_wl(display: &str) -> Option<ClipboardPayload> {
    let envs: [(&str, &str); 1] = [("WAYLAND_DISPLAY", display)];
    let wl = |args: &[&str]| run_capture_env("wl-paste", args, &envs);

    let types_raw = wl(&["--list-types"])?;
    let types = String::from_utf8_lossy(&types_raw).to_string();
    let has = |t: &str| types.lines().any(|l| l.trim() == t);

    if has("text/uri-list")
        && let Some(raw) = wl(&["--type", "text/uri-list", "--no-newline"])
    {
        let files = parse_uri_list(&String::from_utf8_lossy(&raw));
        if !files.is_empty() {
            return Some(ClipboardPayload::Files(files));
        }
    }

    for mime in ["image/png", "image/jpeg", "image/webp", "image/gif"] {
        if has(mime)
            && let Some(bytes) = wl(&["--type", mime, "--no-newline"])
            && !bytes.is_empty()
        {
            return Some(ClipboardPayload::Image {
                bytes,
                mime: mime.to_string(),
            });
        }
    }

    for mime in ["text/plain;charset=utf-8", "text/plain", "UTF8_STRING"] {
        if has(mime)
            && let Some(raw) = wl(&["--type", mime, "--no-newline"])
        {
            let text = String::from_utf8_lossy(&raw).to_string();
            if !text.is_empty() {
                return Some(ClipboardPayload::Text(text));
            }
        }
    }
    None
}

fn read_clipboard_x11() -> Option<ClipboardPayload> {
    let targets_raw = run_capture("xclip", &["-selection", "clipboard", "-o", "-t", "TARGETS"])?;
    let targets = String::from_utf8_lossy(&targets_raw).to_string();
    let has = |t: &str| targets.lines().any(|l| l.trim() == t);

    if has("text/uri-list")
        && let Some(raw) = run_capture(
            "xclip",
            &["-selection", "clipboard", "-o", "-t", "text/uri-list"],
        )
    {
        let files = parse_uri_list(&String::from_utf8_lossy(&raw));
        if !files.is_empty() {
            return Some(ClipboardPayload::Files(files));
        }
    }

    for mime in ["image/png", "image/jpeg", "image/webp", "image/gif"] {
        if has(mime)
            && let Some(bytes) =
                run_capture("xclip", &["-selection", "clipboard", "-o", "-t", mime])
            && !bytes.is_empty()
        {
            return Some(ClipboardPayload::Image {
                bytes,
                mime: mime.to_string(),
            });
        }
    }

    for mime in ["UTF8_STRING", "text/plain;charset=utf-8", "text/plain"] {
        if has(mime)
            && let Some(raw) =
                run_capture("xclip", &["-selection", "clipboard", "-o", "-t", mime])
        {
            let text = String::from_utf8_lossy(&raw).to_string();
            if !text.is_empty() {
                return Some(ClipboardPayload::Text(text));
            }
        }
    }
    None
}

/// Extrae rutas locales de un `text/uri-list` (`file:///ruta` por linea).
fn parse_uri_list(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let path = if let Some(rest) = line.strip_prefix("file://") {
            // `file:///home/x` -> `/home/x`; `file://host/x` se descarta.
            let rest = rest.trim_start_matches("localhost");
            percent_decode(rest)
        } else if line.starts_with('/') {
            line.to_string()
        } else {
            continue;
        };
        let p = PathBuf::from(path);
        if p.is_file() {
            out.push(p);
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// MIME aproximado a partir de la extension del fichero.
fn mime_from_ext(ext: &str) -> &'static str {
    match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "svg" => "image/svg+xml",
        "pdf" => "application/pdf",
        "zip" => "application/zip",
        "gz" | "tgz" => "application/gzip",
        "tar" => "application/x-tar",
        "7z" => "application/x-7z-compressed",
        "rar" => "application/vnd.rar",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "mp4" => "video/mp4",
        "mkv" => "video/x-matroska",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "avi" => "video/x-msvideo",
        "json" => "application/json",
        "toml" => "application/toml",
        "yaml" | "yml" => "application/yaml",
        "xml" => "application/xml",
        "csv" => "text/csv",
        "md" => "text/markdown",
        "txt" | "log" => "text/plain",
        "rs" | "py" | "js" | "ts" | "go" | "c" | "h" | "cpp" | "java" | "sh" => {
            "text/plain"
        }
        _ => "application/octet-stream",
    }
}

/// Construye un adjunto pendiente a partir de una ruta en disco.
fn pending_from_path(path: &Path) -> Option<PendingAttachment> {
    if !path.is_file() {
        return None;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mime = mime_from_ext(&ext).to_string();
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("archivo")
        .to_string();
    let size = std::fs::metadata(path).ok().map(|m| m.len());
    let attachment = ImageAttachment {
        source: path.display().to_string(),
        mime,
        caption: None,
        name: Some(label.clone()),
        size,
    };
    let preview = if attachment.is_raster_image() {
        build_preview(path)
    } else {
        None
    };
    Some(PendingAttachment {
        attachment,
        label,
        ext,
        preview,
    })
}

/// Guarda bytes de imagen del portapapeles en el directorio de blobs y devuelve
/// el adjunto listo para enviar.
fn pending_from_image_bytes(bytes: &[u8], mime: &str, blobs_dir: &Path) -> Option<PendingAttachment> {
    let ext = match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "png",
    };
    std::fs::create_dir_all(blobs_dir).ok()?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = blobs_dir.join(format!("clip-{stamp}.{ext}"));
    std::fs::write(&path, bytes).ok()?;
    let label = format!("clipboard.{ext}");
    let attachment = ImageAttachment {
        source: path.display().to_string(),
        mime: mime.to_string(),
        caption: None,
        name: Some(label.clone()),
        size: Some(bytes.len() as u64),
    };
    let preview = build_preview(&path);
    Some(PendingAttachment {
        attachment,
        label,
        ext: ext.to_string(),
        preview,
    })
}

/// Decodifica y reduce la imagen al tamano de la tarjeta de preview.
///
/// Se usa `Lanczos3` (y no `Triangle`) porque bajar una captura de 2560px a 16
/// columnas con un filtro barato la convierte en una mancha: con Lanczos los
/// bordes y el texto grande siguen siendo reconocibles. Los pixeles con alfa
/// se componen sobre el fondo oscuro del terminal para que un PNG transparente
/// no se vea como un rectangulo negro.
fn build_preview(path: &Path) -> Option<ImagePreview> {
    let img = image::open(path).ok()?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let target_w = ATTACH_PREVIEW_COLS as u32;
    let target_h = (ATTACH_PREVIEW_ROWS as u32) * 2;
    let scale = (target_w as f32 / w as f32).min(target_h as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, target_w);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, target_h);
    let resized = img
        .resize_exact(nw, nh, image::imageops::FilterType::Lanczos3)
        .to_rgba8();
    // Fondo del terminal (gris muy oscuro): asi una imagen con alfa se lee
    // igual que en un visor y no aparece como un bloque negro.
    const BG: [u8; 3] = [24, 24, 30];
    let mut pixels = Vec::with_capacity((nw * nh) as usize);
    for p in resized.pixels() {
        let a = p[3] as u32;
        let blend = |c: u8, bg: u8| -> u8 {
            (((c as u32 * a) + (bg as u32 * (255 - a))) / 255) as u8
        };
        pixels.push([
            blend(p[0], BG[0]),
            blend(p[1], BG[1]),
            blend(p[2], BG[2]),
            255,
        ]);
    }
    Some(ImagePreview {
        width: nw as u16,
        height: nh as u16,
        pixels,
    })
}

/// Convierte el contenido del portapapeles en adjuntos pendientes.
fn materialize_clipboard(payload: ClipboardPayload, blobs_dir: &Path) -> Vec<PendingAttachment> {
    match payload {
        ClipboardPayload::Files(paths) => paths
            .iter()
            .filter_map(|p| pending_from_path(p))
            .collect(),
        ClipboardPayload::Image { bytes, mime } => {
            pending_from_image_bytes(&bytes, &mime, blobs_dir)
                .into_iter()
                .collect()
        }
        ClipboardPayload::Text(_) | ClipboardPayload::Empty => Vec::new(),
    }
}

/// Detecta si un texto pegado es en realidad una lista de rutas de fichero
/// (algunos gestores de ficheros copian la ruta como texto plano).
fn pasted_text_as_files(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if ((line.starts_with('\'') && line.ends_with('\''))
            || (line.starts_with('"') && line.ends_with('"')))
            && line.len() >= 2
        {
            line = &line[1..line.len() - 1];
        }
        let candidate = if let Some(rest) = line.strip_prefix("file://") {
            PathBuf::from(percent_decode(rest.trim_start_matches("localhost")))
        } else {
            PathBuf::from(line)
        };
        if candidate.is_file() {
            out.push(candidate);
        } else {
            return Vec::new();
        }
    }
    out
}

fn extract_at_images(input: &str, cwd: &Path) -> (String, Vec<ImageAttachment>) {
    let mut images = Vec::new();
    let mut kept_tokens = Vec::new();
    for tok in input.split_whitespace() {
        if let Some(raw_path) = tok.strip_prefix('@') {
            let expanded = if let Some(rest) = raw_path.strip_prefix("~/") {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(rest))
                    .unwrap_or_else(|| std::path::PathBuf::from(raw_path))
            } else {
                let p = Path::new(raw_path);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    cwd.join(p)
                }
            };
            if expanded.is_file() {
                let ext = expanded
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if let Some(mime) = match ext.as_str() {
                    "png" => Some("image/png"),
                    "jpg" | "jpeg" => Some("image/jpeg"),
                    "webp" => Some("image/webp"),
                    "gif" => Some("image/gif"),
                    _ => None,
                } {
                    images.push(ImageAttachment {
                        source: expanded.display().to_string(),
                        mime: mime.to_string(),
                        caption: None,
                        name: expanded.file_name().and_then(|s| s.to_str()).map(str::to_string),
                        size: std::fs::metadata(&expanded).ok().map(|m| m.len()),
                    });
                    continue;
                }
            }
        }
        kept_tokens.push(tok);
    }
    let clean = if kept_tokens.is_empty() && !images.is_empty() {
        "Inspect the attached image.".to_string()
    } else {
        input.to_string()
    };
    (clean, images)
}

fn parse_tui_command(text: &str, current_session: &mut String) -> Option<ControlCommand> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");
    match cmd.as_str() {
        "/resume" | "/switch" | "/session" | "/attach" | "/bind" if !arg.is_empty() => {
            *current_session = arg.to_string();
            Some(ControlCommand::SwitchSession {
                session_id: arg.to_string(),
            })
        }
        "/new" | "/clear" => {
            let sid = if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            };
            if let Some(ref s) = sid {
                *current_session = s.clone();
            }
            Some(ControlCommand::NewSession {
                session_id: sid,
                cwd: None,
            })
        }
        "/rewind" | "/undo" => {
            let turns = arg.parse::<usize>().unwrap_or(1).max(1);
            Some(ControlCommand::Rewind { turns })
        }
        "/cwd" if !arg.is_empty() => Some(ControlCommand::SetCwd {
            cwd: arg.to_string(),
        }),
        "/model" if !arg.is_empty() => Some(ControlCommand::SetModel {
            model: arg.to_string(),
        }),
        "/reasoning" | "/effort" => Some(ControlCommand::SetReasoning {
            effort: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
        }),
        "/mode" => {
            let mode = match arg.to_lowercase().as_str() {
                "plan" | "readonly" | "ro" => SessionMode::Plan,
                "build" | "auto" | "rw" | "edit" => SessionMode::Build,
                _ => return None,
            };
            Some(ControlCommand::SetMode { mode })
        }
        "/rename" | "/title" if !arg.is_empty() => Some(ControlCommand::RenameSession {
            title: arg.to_string(),
        }),
        "/route" => {
            let route = match arg.to_lowercase().as_str() {
                "all" => RouteTarget::All,
                "origin" => RouteTarget::OriginPlusTui,
                "tui" | "mute" => RouteTarget::TuiOnly,
                "telegram" | "tg" => RouteTarget::Channels {
                    channels: vec![ChannelKind::Telegram, ChannelKind::Tui],
                },
                "discord" | "dc" => RouteTarget::Channels {
                    channels: vec![ChannelKind::Discord, ChannelKind::Tui],
                },
                "whatsapp" | "wa" => RouteTarget::Channels {
                    channels: vec![ChannelKind::WhatsApp, ChannelKind::Tui],
                },
                _ => return None,
            };
            Some(ControlCommand::SetRoute { route })
        }
        "/abort" | "/stop" => Some(ControlCommand::Abort),
        "/compact" => Some(ControlCommand::Compact),
        "/mcp" => Some(kaede_agentd::channels::parse_mcp_command(arg)),
        "/index" | "/codebase" => Some(ControlCommand::CodebaseIndex {
            path: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
        }),
        "/schedule" | "/schedules" | "/cron" => {
            let sub = arg.split_whitespace().next().unwrap_or("");
            match sub.to_lowercase().as_str() {
                "" | "list" => Some(ControlCommand::ScheduleList { all: false }),
                "all" => Some(ControlCommand::ScheduleList { all: true }),
                "cancel" | "rm" | "del" => {
                    let id = arg.split_whitespace().nth(1).unwrap_or("").to_string();
                    if id.is_empty() {
                        None
                    } else {
                        Some(ControlCommand::ScheduleCancel { id })
                    }
                }
                _ => Some(ControlCommand::ScheduleList { all: false }),
            }
        }
        _ => None,
    }
}

/// Calcula cuantas lineas visuales ocupa el texto del composer al ancho dado.
///
/// `str::lines().count()` solo cuenta los `\n` explicitos, asi que un parrafo
/// largo escrito sin Enter se salia de la caja y el usuario dejaba de ver lo
/// que estaba escribiendo. Aqui se simula el wrap por ancho de caracteres
/// (el composer usa `Wrap { trim: false }`, que corta por ancho de celda).
///
/// Se reserva 3 celdas de margen por linea para el prefijo ` › ` y el borde.
fn composer_visual_lines(input: &str, area_width: u16) -> u16 {
    // Ancho util: el bloque tiene 2 columnas de borde y el prefijo ocupa 3.
    let usable = area_width.saturating_sub(5).max(10) as usize;
    let mut total = 0usize;
    for line in input.split('\n') {
        // Ancho en celdas del terminal, no en chars: los emoji y los
        // caracteres CJK ocupan 2.
        let width: usize = line.chars().map(char_cell_width).sum();
        let wrapped = if width == 0 { 1 } else { width.div_ceil(usable) };
        total += wrapped;
    }
    // Minimo 1 linea, maximo 12 para no comerse el chat en pantallas pequenas.
    total.clamp(1, 12) as u16
}

/// Ancho en celdas de un caracter. Aproximacion suficiente para el wrap:
/// los rangos anchos conocidos (CJK, emoji, presentacion) cuentan 2.
fn char_cell_width(c: char) -> usize {
    let cp = c as u32;
    match cp {
        0x1100..=0x115F
        | 0x2E80..=0xA4CF
        | 0xAC00..=0xD7A3
        | 0xF900..=0xFAFF
        | 0xFE30..=0xFE6F
        | 0xFF00..=0xFF60
        | 0xFFE0..=0xFFE6
        | 0x1F300..=0x1F64F
        | 0x1F900..=0x1F9FF
        | 0x1F680..=0x1F6FF
        | 0x20000..=0x3FFFD => 2,
        _ => 1,
    }
}

fn render_ui(
    f: &mut ratatui::Frame,
    state: &TuiState,
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    hits.clear();
    let area = f.area();
    let slash_matches = if state.picker.is_none()
        && state.question_modal.is_none()
        && state.diff_modal.is_none()
        && state.tasks_modal.is_none()
    {
        matching_slash_hints(&state.input)
    } else {
        Vec::new()
    };

    let show_active_bar = state.should_show_active_bar(active_session);
    let active_bar_h = u16::from(show_active_bar);
    let input_lines = composer_visual_lines(&state.input, area.width);
    let attach_h = if state.attachments.is_empty() {
        0
    } else {
        ATTACH_CARD_H + 2
    };
    let avail_composer = area.height.saturating_sub(attach_h + active_bar_h + 9).max(3);
    let composer_h = (input_lines + 2).min(avail_composer);
    let has_bg_runs = !state.visible_background_runs(active_session).is_empty();
    let show_active_strip = !state.effective_steps().is_empty()
        || !state.subagents.is_empty()
        || !state.background_tasks.is_empty()
        || has_bg_runs
        || !state.active_runs.is_empty();

    let mut root_constraints = vec![Constraint::Length(2)];
    if show_active_bar {
        root_constraints.push(Constraint::Length(1));
    }
    root_constraints.push(Constraint::Min(6));
    if !slash_matches.is_empty() {
        root_constraints.push(Constraint::Length((slash_matches.len() + 2) as u16));
    }
    if attach_h > 0 {
        root_constraints.push(Constraint::Length(attach_h));
    }
    root_constraints.push(Constraint::Length(composer_h));
    root_constraints.push(Constraint::Length(1));

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints(root_constraints)
        .split(area);

    render_header(f, root[0], state, active_session, hits);

    let mut next_slot = 1usize;
    if show_active_bar {
        let tabs = state.active_switch_tabs(active_session);
        render_active_bar(f, root[next_slot], state, &tabs, hits);
        next_slot += 1;
    }

    let body_area = root[next_slot];
    next_slot += 1;
    let show_side_panel = state.show_tasks_panel && (show_active_strip || body_area.width >= 104);

    if show_side_panel && body_area.width >= 96 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(54), Constraint::Length(38)])
            .split(body_area);
        render_feed(f, cols[0], state);
        render_tasks_panel(f, cols[1], state, active_session, hits);
    } else if show_side_panel && show_active_strip {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(8), Constraint::Min(5)])
            .split(body_area);
        render_tasks_panel(f, rows[0], state, active_session, hits);
        render_feed(f, rows[1], state);
    } else {
        render_feed(f, body_area, state);
    }

    if !slash_matches.is_empty() {
        let items: Vec<ListItem> = slash_matches
            .iter()
            .enumerate()
            .map(|(idx, (cmd, desc))| {
                let is_sel = idx == state.slash_idx;
                let cmd_style = if is_sel {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {cmd:<14} "), cmd_style),
                    Span::styled(format!(" {desc}"), Style::default().fg(Color::Gray)),
                ]))
            })
            .collect();
        let popup = List::new(items).block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(" Commands (↑/↓ select • Tab complete) "),
        );
        f.render_widget(popup, root[next_slot]);
        next_slot += 1;
    }

    if attach_h > 0 {
        render_attachments(f, root[next_slot], state);
        next_slot += 1;
    }

    render_composer(f, root[next_slot], state);
    next_slot += 1;
    render_bottom_statusline(f, root[next_slot], state, active_session, hits);

    if state.context_modal.is_some() {
        render_context_modal(f, area, state, hits);
    }
    if let Some(ref picker) = state.picker {
        render_session_picker(f, area, picker, &state.active_runs, active_session, hits);
    }
    if let Some(ref dm) = state.diff_modal {
        render_diff_modal(f, area, dm, hits);
    }
    if let Some(ref tm) = state.tasks_modal {
        render_tasks_modal(f, area, state, tm, active_session, hits);
    }
    if let Some(ref qm) = state.question_modal {
        render_question_modal(f, area, qm, hits);
    }
}

fn render_close_button(f: &mut ratatui::Frame, popup_area: Rect, hits: &mut MouseHitMap) {
    if popup_area.width < 6 || popup_area.height < 2 {
        return;
    }
    let btn = Rect {
        x: popup_area.right().saturating_sub(4),
        y: popup_area.y,
        width: 3,
        height: 1,
    };
    f.render_widget(
        Paragraph::new(Span::styled(
            "×",
            Style::default()
                .fg(Color::LightRed)
                .add_modifier(Modifier::BOLD),
        ))
        .alignment(ratatui::layout::Alignment::Center),
        btn,
    );
    hits.push_modal(btn, MouseAction::CloseModal);
}

fn render_header(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let (mode_label, mode_color, cwd, model, title) = if let Some(ref s) = state.session {
        let m = match s.mode {
            SessionMode::Plan => ("Plan", Color::Magenta),
            SessionMode::Build => ("Build", Color::Cyan),
        };
        (
            m.0,
            m.1,
            s.cwd.as_str(),
            s.model.as_str(),
            s.title.as_str(),
        )
    } else {
        ("Build", Color::Cyan, ".", "...", "")
    };

    let status_span = if !state.connected {
        Span::styled(
            format!("{spin} reconnecting"),
            Style::default()
                .fg(Color::Red)
                .add_modifier(Modifier::BOLD),
        )
    } else if state.running {
        let what = state
            .active_tool
            .as_deref()
            .map(|t| format!("{spin} {}", short_tool_name(t)))
            .unwrap_or_else(|| format!("{spin} thinking"));
        Span::styled(
            what,
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled("● ready", Style::default().fg(Color::Green))
    };

    let dir_short = Path::new(cwd)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(cwd);

    let session_label = if !title.is_empty() && !title.ends_with(&format!("({active_session})")) {
        if active_session.is_empty() {
            title.to_string()
        } else {
            format!("{title} ({active_session})")
        }
    } else if !active_session.is_empty() {
        active_session.to_string()
    } else {
        "session".to_string()
    };

    let mut spans: Vec<(Span<'static>, Option<MouseAction>)> = vec![
        (
            Span::styled(
                " ✦ Kaede ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            None,
        ),
        (Span::styled("│ ", Style::default().fg(Color::DarkGray)), None),
        (
            Span::styled(
                dir_short.to_string(),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            None,
        ),
        (Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None),
        (Span::styled(model.to_string(), Style::default().fg(Color::Gray)), None),
        (Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None),
        (
            Span::styled(
                format!("[{mode_label}]"),
                Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
            ),
            Some(MouseAction::ToggleMode),
        ),
        (Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None),
        (status_span, None),
    ];
    if !session_label.is_empty() && session_label != dir_short {
        spans.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        let clipped_sess = clip_cells(&session_label, 34);
        spans.push((
            Span::styled(clipped_sess, Style::default().fg(Color::LightCyan)),
            Some(MouseAction::OpenSessionPicker),
        ));
    }
    let bg_runs = state.visible_background_runs(active_session);
    if !bg_runs.is_empty() {
        let bg_label = if bg_runs.len() == 1 && bg_runs[0].total_steps > 0 {
            let pct = (bg_runs[0].done_steps * 100) / bg_runs[0].total_steps.max(1);
            format!(
                " bg: {}/{} ({pct}%) ",
                bg_runs[0].done_steps, bg_runs[0].total_steps
            )
        } else {
            format!(" bg: {} active ", bg_runs.len())
        };
        spans.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        spans.push((
            Span::styled(
                bg_label,
                Style::default()
                    .fg(Color::White)
                    .bg(Color::Rgb(118, 42, 128))
                    .add_modifier(Modifier::BOLD),
            ),
            Some(MouseAction::OpenTasksModal),
        ));
    }

    let mut x = area.x;
    let mut rendered_spans: Vec<Span<'static>> = Vec::with_capacity(spans.len());
    for (span, action) in spans {
        let w = span.width() as u16;
        if let Some(act) = action
            && x < area.right()
            && w > 0
        {
            hits.push_base(
                Rect {
                    x,
                    y: area.y,
                    width: w.min(area.right().saturating_sub(x)),
                    height: 1,
                },
                act,
            );
        }
        x = x.saturating_add(w);
        rendered_spans.push(span);
    }

    let hdr = Paragraph::new(Line::from(rendered_spans)).block(
        Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(hdr, area);
}

fn render_active_bar(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    tabs: &[SessionTab],
    hits: &mut MouseHitMap,
) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let bar_bg = Color::Rgb(20, 24, 32);
    f.render_widget(
        Paragraph::new("").style(Style::default().bg(bar_bg)),
        area,
    );

    let all_label = " ≡ All ";
    let all_w = span_cell_width(all_label);
    let right_reserve = if area.width > all_w + 18 { all_w + 1 } else { 0 };
    let usable_right = area.right().saturating_sub(right_reserve);

    let mut x = area.x;
    let prefix = " Active ";
    let prefix_w = span_cell_width(prefix);
    if x + prefix_w < usable_right {
        f.render_widget(
            Paragraph::new(Span::styled(
                prefix,
                Style::default()
                    .fg(Color::DarkGray)
                    .bg(bar_bg)
                    .add_modifier(Modifier::BOLD),
            )),
            Rect {
                x,
                y: area.y,
                width: prefix_w,
                height: 1,
            },
        );
        x = x.saturating_add(prefix_w);
    }

    let mut hidden = 0usize;
    for (idx, tab) in tabs.iter().enumerate() {
        let (badge, ch_bg, _) = channel_badge(tab.channel);
        let mark = if tab.is_running {
            spin
        } else if tab.is_current {
            "●"
        } else {
            "○"
        };
        let progress = if tab.total_steps > 0 {
            format!(" {}/{}", tab.done_steps, tab.total_steps)
        } else {
            String::new()
        };
        let avail = usable_right.saturating_sub(x);
        // Reserve room for `[+N]` when there are more tabs after this one.
        let overflow_reserve = if idx + 1 < tabs.len() { 6 } else { 0 };
        let fixed_w = span_cell_width(&format!(" {mark} {badge} {progress} "));
        if avail <= fixed_w + 4 + overflow_reserve {
            hidden = tabs.len() - idx;
            break;
        }
        let max_title = (avail - fixed_w - overflow_reserve).min(22) as usize;
        let title_clip = clip_cells(&tab.title, max_title);
        let (bg, fg) = if tab.is_current {
            (Color::Rgb(34, 62, 82), Color::White)
        } else if tab.is_running {
            (ch_bg, Color::White)
        } else {
            (Color::Rgb(32, 36, 46), Color::Gray)
        };
        let pill_text = format!(" {mark} {badge} {title_clip}{progress} ");
        let pill_w = span_cell_width(&pill_text).min(usable_right.saturating_sub(x));
        let pill_rect = Rect {
            x,
            y: area.y,
            width: pill_w,
            height: 1,
        };
        let style = Style::default().fg(fg).bg(bg);
        let style = if tab.is_current || tab.is_running {
            style.add_modifier(Modifier::BOLD)
        } else {
            style
        };
        f.render_widget(Paragraph::new(Span::styled(pill_text, style)), pill_rect);
        hits.push_base(pill_rect, MouseAction::SwitchSession(tab.session_id.clone()));
        x = x.saturating_add(pill_w + 1);
    }

    if hidden > 0 && x < usable_right {
        let more_label = format!(" +{hidden} ");
        let more_w = span_cell_width(&more_label).min(usable_right.saturating_sub(x));
        let more_rect = Rect {
            x,
            y: area.y,
            width: more_w,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(Span::styled(
                more_label,
                Style::default()
                    .fg(Color::Yellow)
                    .bg(Color::Rgb(45, 40, 56))
                    .add_modifier(Modifier::BOLD),
            )),
            more_rect,
        );
        hits.push_base(more_rect, MouseAction::OpenTasksModal);
    }

    if right_reserve > 0 {
        let all_rect = Rect {
            x: area.right().saturating_sub(all_w),
            y: area.y,
            width: all_w,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(Span::styled(
                all_label,
                Style::default()
                    .fg(Color::LightCyan)
                    .bg(Color::Rgb(32, 40, 54))
                    .add_modifier(Modifier::BOLD),
            )),
            all_rect,
        );
        hits.push_base(all_rect, MouseAction::OpenSessionPicker);
    }
}

fn render_feed(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];

    if state.entries.is_empty() && state.live_text.is_empty() && state.live_reasoning.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  ✦ ", Style::default().fg(Color::Cyan)),
            Span::styled(
                "Clean session ready.",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "  /resume sessions & tasks · /diff review · /context window · /help",
                Style::default().fg(Color::DarkGray),
            ),
        ]));
    }

    let mut i = 0usize;
    let total_entries = state.entries.len();
    while i < total_entries {
        let entry = &state.entries[i];
        match &entry.kind {
            EntryKind::User {
                channel,
                attachments,
                time,
            } => {
                lines.push(Line::from(""));
                let (pill_label, pill_bg, msg_fg) = match channel {
                    ChannelKind::Telegram => (" TG ", Color::Rgb(24, 118, 180), Color::LightCyan),
                    ChannelKind::Discord => (" DC ", Color::Rgb(88, 101, 242), Color::LightBlue),
                    ChannelKind::WhatsApp => (" WA ", Color::Rgb(24, 138, 72), Color::LightGreen),
                    ChannelKind::Cron => (" CRON ", Color::Rgb(120, 72, 150), Color::LightMagenta),
                    ChannelKind::System | ChannelKind::Subagent => {
                        (" SYS ", Color::Rgb(95, 70, 40), Color::Yellow)
                    }
                    ChannelKind::Tui | ChannelKind::Cli => {
                        (" YOU ", Color::Rgb(42, 48, 60), Color::White)
                    }
                };
                let mut header = vec![
                    Span::styled(
                        pill_label,
                        Style::default()
                            .fg(Color::White)
                            .bg(pill_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(" "),
                ];
                if !time.is_empty() {
                    header.push(Span::styled(
                        format!("{time} "),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
                header.push(Span::styled(
                    entry.body.clone(),
                    Style::default()
                        .fg(msg_fg)
                        .add_modifier(Modifier::BOLD),
                ));
                lines.push(Line::from(header));
                // Adjuntos del mensaje: se listan bajo la burbuja para que se
                // vea exactamente con que se envio, no solo que "hubo algo".
                for name in attachments {
                    lines.push(Line::from(vec![
                        Span::styled("    📎 ", Style::default().fg(Color::Magenta)),
                        Span::styled(name.clone(), Style::default().fg(Color::Gray)),
                    ]));
                }
                i += 1;
            }
            EntryKind::Assistant => {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "◆ Kaede",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.extend(render_markdown(&entry.body));
                i += 1;
            }
            EntryKind::Interim => {
                // Mensaje intermedio del turno: se ve como una burbuja aparte,
                // igual que en Telegram, para que el progreso del agente sea
                // legible sin esperar al resultado final.
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "◆ Kaede",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.extend(render_markdown(&entry.body));
                i += 1;
            }
            EntryKind::Btw { question } => {
                lines.push(Line::from(""));
                lines.push(Line::from(vec![
                    Span::styled(
                        "  💬 /btw ",
                        Style::default()
                            .fg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(question.clone(), Style::default().fg(Color::Gray)),
                ]));
                lines.extend(render_markdown(&entry.body));
                i += 1;
            }
            EntryKind::Notice { level } => {
                let col = match level.as_str() {
                    "error" => Color::Red,
                    "warn" => Color::Yellow,
                    _ => Color::LightBlue,
                };
                for l in entry.body.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("  • ", Style::default().fg(col)),
                        Span::styled(l.to_string(), Style::default().fg(col)),
                    ]));
                }
                i += 1;
            }
            // Trajectory entries: Preflight, ToolStart, ToolResult, Reasoning, Usage
            EntryKind::Preflight
            | EntryKind::ToolStart { .. }
            | EntryKind::ToolResult { .. }
            | EntryKind::Reasoning
            | EntryKind::Usage => {
                let start = i;
                while i < total_entries
                    && matches!(
                        state.entries[i].kind,
                        EntryKind::Preflight
                            | EntryKind::ToolStart { .. }
                            | EntryKind::ToolResult { .. }
                            | EntryKind::Reasoning
                            | EntryKind::Usage
                    )
                {
                    i += 1;
                }
                let slice = &state.entries[start..i];
                let is_live_tail = state.running && i == total_entries;
                if state.show_reasoning {
                    render_expanded_trajectory(&mut lines, slice);
                } else {
                    render_compressed_trajectory(&mut lines, slice, &state.steps, is_live_tail, spin);
                }
            }
        }
    }

    if state.running && !state.live_reasoning.is_empty() && state.show_reasoning {
        for l in state.live_reasoning.lines() {
            lines.push(Line::from(vec![
                Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    l.to_string(),
                    Style::default()
                        .fg(Color::DarkGray)
                        .add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    }

    if !state.live_text.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!("{spin} Kaede"),
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
        lines.extend(render_markdown(&format!("{} ▉", state.live_text)));
    } else if state.running && state.active_tool.is_none() {
        let thinking_label = if !state.live_reasoning.is_empty() {
            format!("  {spin} Thinking (Ctrl+O to view)...")
        } else {
            format!("  {spin} Working...")
        };
        lines.push(Line::from(Span::styled(
            thinking_label,
            Style::default().fg(Color::Yellow),
        )));
    }

    let inner_height = area.height.saturating_sub(2);
    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let wrapped_lines: usize = lines
        .iter()
        .map(|l| l.width().div_ceil(inner_width).max(1))
        .sum();
    let scroll_y = (wrapped_lines as u16)
        .saturating_sub(inner_height)
        .saturating_sub(state.scroll_from_bottom);

    let feed = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
    f.render_widget(feed, area);
}

/// Window a flat slice centered on the active item without hiding real progress totals.
fn slice_window_by_status<T>(
    items: &[T],
    max_visible: usize,
    status_of: impl Fn(&T) -> StepStatus,
) -> (&[T], usize, usize) {
    let max_visible = max_visible.max(1);
    if items.len() <= max_visible {
        return (items, 0, 0);
    }
    let anchor = items
        .iter()
        .position(|s| status_of(s) == StepStatus::InProgress)
        .or_else(|| items.iter().position(|s| status_of(s) == StepStatus::Pending))
        .unwrap_or(items.len() - 1);
    let half = max_visible / 2;
    let mut start = anchor.saturating_sub(half);
    if start + max_visible > items.len() {
        start = items.len() - max_visible;
    }
    let end = start + max_visible;
    (&items[start..end], start, items.len() - end)
}

/// Recorta el checklist a una ventana legible centrada en el paso activo.
#[allow(dead_code)]
fn step_window(steps: &[StepItem], max_visible: usize) -> (&[StepItem], usize, usize) {
    slice_window_by_status(steps, max_visible, |s| s.status)
}

#[derive(Debug, Clone)]
struct TuiTreeRow {
    indent_prefix: String,
    title: String,
    status: StepStatus,
    depth: usize,
}

fn flatten_tui_tree_rows(steps: &[StepItem]) -> Vec<TuiTreeRow> {
    fn branch_open(item: &StepItem) -> bool {
        matches!(
            item.status,
            StepStatus::Pending | StepStatus::InProgress | StepStatus::Failed
        ) || item.subtasks.iter().any(branch_open)
    }

    fn count_sub_stats(item: &StepItem) -> (usize, usize) {
        let mut done = 0usize;
        let mut total = 0usize;
        for c in &item.subtasks {
            total += 1;
            if matches!(c.status, StepStatus::Done | StepStatus::Skipped) {
                done += 1;
            }
            let (cd, ct) = count_sub_stats(c);
            done += cd;
            total += ct;
        }
        (done, total)
    }

    fn walk(
        items: &[StepItem],
        ancestor_prefix: &str,
        num_prefix: &str,
        depth: usize,
        out: &mut Vec<TuiTreeRow>,
    ) {
        let count = items.len();
        for (idx, item) in items.iter().enumerate() {
            let is_last = idx + 1 == count;
            let num = if num_prefix.is_empty() {
                format!("{}", idx + 1)
            } else {
                format!("{num_prefix}.{}", idx + 1)
            };
            let (sd, st) = if item.subtasks.is_empty() {
                (0, 0)
            } else {
                count_sub_stats(item)
            };
            let suffix = if st > 0 { format!(" [{sd}/{st}]") } else { String::new() };
            let indent_prefix = if depth == 0 {
                format!(" {num}. ")
            } else {
                let conn = if is_last { "└─" } else { "├─" };
                format!(" {ancestor_prefix}{conn} ")
            };
            out.push(TuiTreeRow {
                indent_prefix,
                title: format!("{}{suffix}", item.title),
                status: item.status,
                depth,
            });

            // Collapse fully-completed root branches cleanly while expanding active/pending trees.
            if !item.subtasks.is_empty() && (depth > 0 || branch_open(item)) {
                let child_prefix = if depth == 0 {
                    "  ".to_string()
                } else if is_last {
                    format!("{ancestor_prefix}  ")
                } else {
                    format!("{ancestor_prefix}│ ")
                };
                let visible: Vec<&StepItem> = if branch_open(item) {
                    item.subtasks.iter().filter(|c| branch_open(c)).collect()
                } else {
                    item.subtasks.iter().collect()
                };
                let vis_len = visible.len();
                for (vi, child) in visible.into_iter().enumerate() {
                    let is_vlast = vi + 1 == vis_len;
                    let cnum = format!("{num}.{}", vi + 1);
                    walk_single(child, &child_prefix, &cnum, depth + 1, is_vlast, out);
                }
            }
        }
    }

    fn walk_single(
        item: &StepItem,
        ancestor_prefix: &str,
        num: &str,
        depth: usize,
        is_last: bool,
        out: &mut Vec<TuiTreeRow>,
    ) {
        let (sd, st) = if item.subtasks.is_empty() {
            (0, 0)
        } else {
            count_sub_stats(item)
        };
        let suffix = if st > 0 { format!(" [{sd}/{st}]") } else { String::new() };
        let conn = if is_last { "└─" } else { "├─" };
        out.push(TuiTreeRow {
            indent_prefix: format!(" {ancestor_prefix}{conn} "),
            title: format!("{}{suffix}", item.title),
            status: item.status,
            depth,
        });
        if !item.subtasks.is_empty() && branch_open(item) {
            let child_prefix = if is_last {
                format!("{ancestor_prefix}  ")
            } else {
                format!("{ancestor_prefix}│ ")
            };
            let visible: Vec<&StepItem> = item
                .subtasks
                .iter()
                .filter(|c| branch_open(c))
                .collect();
            let vis_len = visible.len();
            for (vi, child) in visible.into_iter().enumerate() {
                walk_single(
                    child,
                    &child_prefix,
                    &format!("{num}.{}", vi + 1),
                    depth + 1,
                    vi + 1 == vis_len,
                    out,
                );
            }
        }
    }

    let mut out = Vec::new();
    walk(steps, "", "", 0, &mut out);
    out
}

fn render_tasks_panel(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(" Active Tasks & Sessions ");
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let mut y = inner.y;
    let max_y = inner.bottom();

    let push_row = |f: &mut ratatui::Frame, y: &mut u16, line: Line<'static>| -> Option<Rect> {
        if *y >= max_y {
            return None;
        }
        let rect = Rect {
            x: inner.x,
            y: *y,
            width: inner.width,
            height: 1,
        };
        f.render_widget(Paragraph::new(line), rect);
        *y = y.saturating_add(1);
        Some(rect)
    };

    // Active daemon runs first so background TG/DC/CLI sessions are always one click away.
    if !state.active_runs.is_empty() && y < max_y {
        let header_line = Line::from(Span::styled(
            "Active Runs (click to switch)",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ));
        if let Some(r) = push_row(f, &mut y, header_line) {
            hits.push_base(r, MouseAction::OpenTasksModal);
        }

        let max_runs = if inner.height <= 8 { 3 } else { 8 };
        let shown = state.active_runs.len().min(max_runs);
        for run in state.active_runs.iter().take(shown) {
            if y >= max_y {
                break;
            }
            let is_cur = run.session_id == active_session;
            let (badge, ch_bg, _) = channel_badge(run.origin_channel);
            let progress = if run.total_steps > 0 {
                let pct = (run.done_steps * 100) / run.total_steps.max(1);
                format!("{}/{} ({pct}%)", run.done_steps, run.total_steps)
            } else if let Some(ref tool) = run.active_tool {
                short_tool_name(tool)
            } else {
                "running".to_string()
            };
            let prefix_w = badge.len() + progress.len() + 7;
            let max_title = (inner.width as usize).saturating_sub(prefix_w).max(6);
            let title_clip = clip_cells(&run.title, max_title);
            let marker = if is_cur { "▸" } else { spin };
            let row_bg = if is_cur {
                Color::Rgb(30, 52, 70)
            } else {
                Color::Reset
            };
            let row_line = Line::from(vec![
                Span::styled(
                    format!(" {marker} "),
                    Style::default()
                        .fg(if is_cur { Color::Cyan } else { Color::Magenta })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" {badge} "),
                    Style::default()
                        .fg(Color::White)
                        .bg(ch_bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" {title_clip}"),
                    Style::default()
                        .fg(Color::White)
                        .bg(row_bg)
                        .add_modifier(if is_cur {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::styled(
                    format!(" [{progress}]"),
                    Style::default().fg(Color::Yellow).bg(row_bg),
                ),
            ]);
            if let Some(r) = push_row(f, &mut y, row_line) {
                hits.push_base(r, MouseAction::SwitchSession(run.session_id.clone()));
            }
            if y < max_y {
                let sub_txt = run
                    .active_step_title
                    .as_deref()
                    .or(run.active_tool.as_deref());
                if let Some(sub) = sub_txt {
                    let sub_clip = clip_cells(sub, (inner.width as usize).saturating_sub(4));
                    let sub_line = Line::from(Span::styled(
                        format!("    {sub_clip}"),
                        Style::default().fg(Color::DarkGray).bg(row_bg),
                    ));
                    if let Some(r) = push_row(f, &mut y, sub_line) {
                        hits.push_base(r, MouseAction::SwitchSession(run.session_id.clone()));
                    }
                }
            }
        }
        if state.active_runs.len() > shown && y < max_y {
            let more = state.active_runs.len() - shown;
            if let Some(r) = push_row(
                f,
                &mut y,
                Line::from(Span::styled(
                    format!("  … +{more} more (click for /tasks)"),
                    Style::default().fg(Color::LightMagenta),
                )),
            ) {
                hits.push_base(r, MouseAction::OpenTasksModal);
            }
        }
        if y < max_y {
            let _ = push_row(f, &mut y, Line::from(""));
        }
    }

    // Live task title for the currently viewed session.
    if let Some(ref title) = state.live_task_title
        && y < max_y
    {
        let clip = clip_cells(title, (inner.width as usize).saturating_sub(4));
        let _ = push_row(
            f,
            &mut y,
            Line::from(vec![
                Span::styled(format!(" {spin} "), Style::default().fg(Color::Yellow)),
                Span::styled(
                    clip,
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
        );
        if y < max_y {
            let _ = push_row(f, &mut y, Line::from(""));
        }
    }

    let steps = state.effective_steps();
    if !steps.is_empty() && y < max_y {
        let stats = kaede_core::steps::tree_stats(steps);
        let total = stats.total;
        let done = stats.done;
        let pct = (done * 100) / total.max(1);
        let bar_w = inner.width.saturating_sub(14).clamp(6, 22) as usize;
        let filled = (done * bar_w) / total.max(1);
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(bar_w - filled));

        let _ = push_row(
            f,
            &mut y,
            Line::from(vec![
                Span::styled("[", Style::default().fg(Color::DarkGray)),
                Span::styled(bar, Style::default().fg(Color::Cyan)),
                Span::styled(
                    format!("] {done}/{total} ({pct}%)"),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
        );
        if stats.subtask_total > 0 && y < max_y {
            let _ = push_row(
                f,
                &mut y,
                Line::from(Span::styled(
                    format!(
                        " {}/{} principales · {}/{} subtareas",
                        stats.root_done, stats.root_total, stats.subtask_done, stats.subtask_total
                    ),
                    Style::default().fg(Color::DarkGray),
                )),
            );
        }
        if y < max_y {
            let _ = push_row(f, &mut y, Line::from(""));
        }

        let flat_rows = flatten_tui_tree_rows(steps);
        let dyn_window = (max_y.saturating_sub(y) as usize)
            .saturating_sub(2)
            .max(1)
            .min(STEP_WINDOW);
        let (window, hidden_before, hidden_after) =
            slice_window_by_status(&flat_rows, dyn_window, |r| r.status);
        if hidden_before > 0 && y < max_y {
            let _ = push_row(
                f,
                &mut y,
                Line::from(Span::styled(
                    format!("  … {hidden_before} nodo(s) anteriores"),
                    Style::default().fg(Color::DarkGray),
                )),
            );
        }
        for row in window {
            if y >= max_y {
                break;
            }
            let (icon, col, txt_style) = match row.status {
                StepStatus::Done => (
                    "✓".to_string(),
                    Color::Green,
                    Style::default().fg(Color::Gray),
                ),
                StepStatus::InProgress => (
                    spin.to_string(),
                    Color::Yellow,
                    if row.depth == 0 {
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default()
                            .fg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD)
                    },
                ),
                StepStatus::Pending => (
                    "○".to_string(),
                    Color::DarkGray,
                    Style::default().fg(if row.depth == 0 {
                        Color::Gray
                    } else {
                        Color::DarkGray
                    }),
                ),
                StepStatus::Skipped => (
                    "–".to_string(),
                    Color::DarkGray,
                    Style::default().fg(Color::DarkGray),
                ),
                StepStatus::Failed => (
                    "✗".to_string(),
                    Color::Red,
                    Style::default().fg(Color::Red),
                ),
            };
            let title_room = (inner.width as usize)
                .saturating_sub(span_cell_width(&row.indent_prefix) as usize + 2)
                .max(4);
            let _ = push_row(
                f,
                &mut y,
                Line::from(vec![
                    Span::styled(row.indent_prefix.clone(), Style::default().fg(Color::DarkGray)),
                    Span::styled(
                        format!("{icon} "),
                        Style::default().fg(col).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(clip_cells(&row.title, title_room), txt_style),
                ]),
            );
        }
        if hidden_after > 0 && y < max_y {
            if let Some(r) = push_row(
                f,
                &mut y,
                Line::from(Span::styled(
                    format!("  … {hidden_after} nodo(s) siguientes (/tasks)"),
                    Style::default().fg(Color::DarkGray),
                )),
            ) {
                hits.push_base(r, MouseAction::OpenTasksModal);
            }
        }
    }

    if !state.subagents.is_empty() && y < max_y {
        if y > inner.y {
            let _ = push_row(f, &mut y, Line::from(""));
        }
        if let Some(r) = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "Subagents",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
        ) {
            hits.push_base(r, MouseAction::OpenTasksModal);
        }
        for sub in state.subagents.iter().take(6) {
            if y >= max_y {
                break;
            }
            let (sym, col) = match sub.status {
                SubagentStatus::Running => (spin, Color::Yellow),
                SubagentStatus::Waiting | SubagentStatus::Completed => ("✓", Color::Green),
                SubagentStatus::Failed | SubagentStatus::Killed => ("✗", Color::Red),
            };
            let wt = if sub.workspace == "worktree" {
                " [wt]"
            } else {
                ""
            };
            let label = clip_cells(
                &format!("{} ({}){wt}", sub.role, sub.type_name),
                (inner.width as usize).saturating_sub(3),
            );
            if let Some(r) = push_row(
                f,
                &mut y,
                Line::from(vec![
                    Span::styled(format!(" {sym} "), Style::default().fg(col)),
                    Span::styled(label, Style::default().fg(Color::White)),
                ]),
            ) {
                hits.push_base(r, MouseAction::OpenTasksModal);
            }
        }
    }

    if !state.background_tasks.is_empty() && y < max_y {
        if y > inner.y {
            let _ = push_row(f, &mut y, Line::from(""));
        }
        if let Some(r) = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "Background Jobs",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
        ) {
            hits.push_base(r, MouseAction::OpenTasksModal);
        }
        for job in state.background_tasks.iter().take(6) {
            if y >= max_y {
                break;
            }
            let (sym, col, tag) = if job.running {
                (spin, Color::Yellow, format!("{}s", job.elapsed_secs))
            } else {
                let code = job.exit_code.unwrap_or(0);
                (
                    if code == 0 { "✓" } else { "✗" },
                    if code == 0 { Color::Green } else { Color::Red },
                    format!("exit={code}"),
                )
            };
            let cmd_preview = clip_cells(
                &job.command,
                (inner.width as usize).saturating_sub(tag.len() + 7).max(6),
            );
            if let Some(r) = push_row(
                f,
                &mut y,
                Line::from(vec![
                    Span::styled(format!(" {sym} "), Style::default().fg(col)),
                    Span::styled(cmd_preview, Style::default().fg(Color::White)),
                    Span::styled(format!(" ({tag})"), Style::default().fg(Color::DarkGray)),
                ]),
            ) {
                hits.push_base(r, MouseAction::OpenTasksModal);
            }
        }
    }

    if y == inner.y {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "No active steps or background jobs.",
                Style::default().fg(Color::DarkGray),
            )),
        );
        let _ = push_row(f, &mut y, Line::from(""));
        if let Some(r) = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "/tasks manager • /resume switch",
                Style::default().fg(Color::DarkGray),
            )),
        ) {
            hits.push_base(r, MouseAction::OpenSessionPicker);
        }
    }
}

/// Pinta la tira de adjuntos pendientes: una tarjeta por archivo con preview
/// de la imagen (bloques de color real) o icono, y el nombre en dim debajo.
fn render_attachments(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(format!(
            " Adjuntos ({}) — Backspace con el prompt vacio quita el ultimo ",
            state.attachments.len()
        ));
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let mut x = inner.x;
    for item in &state.attachments {
        if x >= inner.right() {
            break;
        }
        let card_w = attachment_card_width(item).min(inner.right() - x);
        let card = Rect {
            x,
            y: inner.y,
            width: card_w,
            height: ATTACH_CARD_H.min(inner.height),
        };
        render_attachment_card(f, card, item);
        x = x.saturating_add(card_w + 1);
    }
}

/// Ancho de tarjeta: el de la preview, ensanchado si el nombre no cabe, con
/// tope para que quepan varias tarjetas en pantalla.
fn attachment_card_width(item: &PendingAttachment) -> u16 {
    let label_w = item.label.chars().map(char_cell_width).sum::<usize>() as u16;
    ATTACH_CARD_W.max(label_w + 2).min(ATTACH_CARD_MAX_W)
}

fn render_attachment_card(f: &mut ratatui::Frame, area: Rect, item: &PendingAttachment) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::DarkGray));
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    // Zona de preview: filas superiores. La ultima fila del interior es el nombre.
    let name_row = inner.y + inner.height.saturating_sub(1);
    let preview_h = inner.height.saturating_sub(1);

    if let Some(ref preview) = item.preview {
        draw_image_preview(f.buffer_mut(), inner, preview_h, preview);
    } else {
        // Documento: icono centrado en la zona de preview.
        let icon = item.icon();
        let icon_w = char_cell_width(icon.chars().next().unwrap_or(' ')) as u16;
        let ix = inner.x + inner.width.saturating_sub(icon_w) / 2;
        let iy = inner.y + preview_h.saturating_sub(1) / 2;
        if preview_h > 0 {
            f.buffer_mut().set_stringn(
                ix,
                iy,
                icon,
                inner.width as usize,
                Style::default().fg(Color::Cyan),
            );
        }
    }

    // Nombre en la ultima fila, recortado al ancho de la tarjeta.
    let max_chars = inner.width as usize;
    let label: String = if item.label.chars().count() > max_chars && max_chars > 1 {
        let mut s: String = item.label.chars().take(max_chars - 1).collect();
        s.push('…');
        s
    } else {
        item.label.clone()
    };
    f.buffer_mut().set_stringn(
        inner.x,
        name_row,
        label,
        inner.width as usize,
        Style::default().fg(Color::Gray),
    );
}

/// Dibuja la miniatura RGBA usando medio bloque por celda (dos filas de pixeles
/// por fila de terminal) con color verdadero.
fn draw_image_preview(buf: &mut Buffer, area: Rect, max_rows: u16, preview: &ImagePreview) {
    if max_rows == 0 || preview.width == 0 || preview.height == 0 {
        return;
    }
    let cols = preview.width.min(area.width);
    let rows = preview.height.div_ceil(2).min(max_rows);
    let off_x = area.x + area.width.saturating_sub(cols) / 2;
    let off_y = area.y + max_rows.saturating_sub(rows) / 2;

    for row in 0..rows {
        for col in 0..cols {
            let top_y = row * 2;
            let bot_y = top_y + 1;
            let top = pixel_at(preview, col, top_y);
            let bot = pixel_at(preview, col, bot_y);
            let (symbol, fg, bg) = match (top, bot) {
                (Some(t), Some(b)) => (
                    "▀",
                    Color::Rgb(t[0], t[1], t[2]),
                    Color::Rgb(b[0], b[1], b[2]),
                ),
                (Some(t), None) => ("▀", Color::Rgb(t[0], t[1], t[2]), Color::Reset),
                (None, Some(b)) => ("▄", Color::Rgb(b[0], b[1], b[2]), Color::Reset),
                (None, None) => continue,
            };
            if let Some(cell) = buf.cell_mut((off_x + col, off_y + row)) {
                cell.set_symbol(symbol);
                cell.set_fg(fg);
                cell.set_bg(bg);
            }
        }
    }
}

fn pixel_at(preview: &ImagePreview, x: u16, y: u16) -> Option<[u8; 4]> {
    if x >= preview.width || y >= preview.height {
        return None;
    }
    let idx = (y as usize) * (preview.width as usize) + (x as usize);
    preview.pixels.get(idx).copied()
}

fn render_composer(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let border_col = if state.running {
        Color::Yellow
    } else {
        Color::Cyan
    };

    let chars: Vec<char> = state.input.chars().collect();
    let cur = state.cursor.min(chars.len());
    let before: String = chars[..cur].iter().collect();
    let after: String = chars[cur..].iter().collect();

    let raw_lines: Vec<Line<'static>> = if state.input.is_empty() {
        vec![Line::from(vec![
            Span::styled(
                " › ",
                Style::default()
                    .fg(border_col)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(border_col)),
            Span::styled(
                " Ask anything, Ctrl+V to attach images/files, @file or @image.png...",
                Style::default().fg(Color::DarkGray),
            ),
        ])]
    } else {
        let joined = format!("{before}▏{after}");
        joined
            .split('\n')
            .enumerate()
            .map(|(i, segment)| {
                let prefix = if i == 0 { " › " } else { "   " };
                Line::from(vec![
                    Span::styled(
                        prefix,
                        Style::default()
                            .fg(border_col)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(segment.to_string()),
                ])
            })
            .collect()
    };

    let composer = Paragraph::new(raw_lines)
        .wrap(Wrap { trim: false })
        // Si el texto supera el alto visible, se ancla al final para que el
        // cursor (que va al fondo) siga a la vista mientras se escribe.
        .scroll((composer_scroll_offset(&state.input, area.width, area.height), 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_col))
                .title(" Prompt (Shift+Tab mode • /resume • Ctrl+O reasoning • Ctrl+T tasks • /help) "),
        );
    f.render_widget(composer, area);
}

/// Desplazamiento vertical del composer para que el cursor quede visible.
///
/// Cuando el texto ocupa mas lineas que el alto disponible, hay que anclar la
/// vista al final; si no, el usuario escribe a ciegas fuera de la caja.
fn composer_scroll_offset(input: &str, area_width: u16, area_height: u16) -> u16 {
    let visible = area_height.saturating_sub(2).max(1);
    let total = composer_visual_lines(input, area_width);
    total.saturating_sub(visible)
}

fn render_bottom_statusline(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let mut parts: Vec<(Span<'static>, Option<MouseAction>)> = vec![(Span::raw(" "), None)];

    if !state.connected {
        parts.push((
            Span::styled(
                format!("{spin} RECONNECTING"),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            ),
            None,
        ));
    } else if state.running {
        let what = state
            .active_tool
            .as_deref()
            .map(|t| format!("{spin} {}", short_tool_name(t)))
            .unwrap_or_else(|| format!("{spin} WORKING"));
        parts.push((
            Span::styled(
                what,
                Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
            ),
            None,
        ));
    } else {
        parts.push((
            Span::styled(
                "● READY",
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ),
            None,
        ));
    }

    if let Some(ref s) = state.session {
        let max_ctx = state.context_window_tokens.max(1);
        let cache_pct = s.usage.last_cache_hit_ratio() * 100.0;
        let is_legacy = s.usage.last_context_tokens == 0 && s.usage.total_prompt_tokens() > 0;

        parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        if is_legacy {
            parts.push((
                Span::styled(
                    format!(
                        "prompt {} (cache {cache_pct:.1}%)",
                        format_tokens(s.usage.total_prompt_tokens())
                    ),
                    Style::default().fg(Color::LightCyan),
                ),
                Some(MouseAction::OpenContextModal),
            ));
        } else {
            let active_ctx = s.usage.last_context_tokens;
            let ctx_pct = ((active_ctx as f64 / max_ctx as f64) * 100.0).clamp(0.0, 100.0);
            let filled = if active_ctx == 0 {
                0usize
            } else {
                ((active_ctx as f64 / max_ctx as f64) * 8.0).round().clamp(1.0, 8.0) as usize
            };
            let bar = format!("{}{}", "█".repeat(filled), "░".repeat(8 - filled));
            let cache_note = if s.usage.last_prompt_tokens > 0 {
                format!(
                    " · cache {cache_pct:.1}%={}",
                    format_tokens(s.usage.last_cache_read_tokens)
                )
            } else {
                String::new()
            };
            parts.push((
                Span::styled(
                    format!(
                        "[{bar}] {}/{} ({ctx_pct:.1}%{cache_note})",
                        format_tokens(active_ctx),
                        format_tokens(max_ctx)
                    ),
                    Style::default().fg(if ctx_pct > 75.0 { Color::Yellow } else { Color::LightCyan }),
                ),
                Some(MouseAction::OpenContextModal),
            ));
        }
    }

    let steps = state.effective_steps();
    if !steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(steps);
        parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        parts.push((
            Span::styled(
                format!("steps {}/{}", stats.done, stats.total),
                Style::default().fg(Color::Cyan),
            ),
            Some(MouseAction::OpenTasksModal),
        ));
    }
    let running_subs = state
        .subagents
        .iter()
        .filter(|s| s.status == SubagentStatus::Running)
        .count();
    if running_subs > 0 {
        parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        parts.push((
            Span::styled(
                format!("{running_subs} subagent"),
                Style::default().fg(Color::Yellow),
            ),
            Some(MouseAction::OpenTasksModal),
        ));
    }
    let running_jobs = state
        .background_tasks
        .iter()
        .filter(|j| j.running)
        .count();
    if running_jobs > 0 {
        parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        parts.push((
            Span::styled(
                format!("{running_jobs} bg"),
                Style::default().fg(Color::Green),
            ),
            Some(MouseAction::OpenTasksModal),
        ));
    }
    let bg_sessions = state.visible_background_runs(active_session).len();
    if bg_sessions > 0 {
        parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
        parts.push((
            Span::styled(
                format!(
                    "{bg_sessions} bg session{}",
                    if bg_sessions == 1 { "" } else { "s" }
                ),
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            ),
            Some(MouseAction::OpenTasksModal),
        ));
    }

    let traj_hint = if state.show_reasoning {
        "^O collapse"
    } else {
        "^O details"
    };
    parts.push((Span::styled(" │ ", Style::default().fg(Color::DarkGray)), None));
    parts.push((
        Span::styled("/context", Style::default().fg(Color::DarkGray)),
        Some(MouseAction::OpenContextModal),
    ));
    parts.push((Span::styled(" · ", Style::default().fg(Color::DarkGray)), None));
    parts.push((
        Span::styled(traj_hint, Style::default().fg(Color::DarkGray)),
        Some(MouseAction::ToggleReasoning),
    ));
    parts.push((Span::styled(" · ", Style::default().fg(Color::DarkGray)), None));
    parts.push((
        Span::styled("^T", Style::default().fg(Color::DarkGray)),
        Some(MouseAction::ToggleTasksPanel),
    ));

    let mut x = area.x;
    let mut rendered: Vec<Span<'static>> = Vec::with_capacity(parts.len());
    for (span, action) in parts {
        let w = span.width() as u16;
        if let Some(act) = action
            && x < area.right()
            && w > 0
        {
            hits.push_base(
                Rect {
                    x,
                    y: area.y,
                    width: w.min(area.right().saturating_sub(x)),
                    height: 1,
                },
                act,
            );
        }
        x = x.saturating_add(w);
        rendered.push(span);
    }

    f.render_widget(Paragraph::new(Line::from(rendered)), area);
}

fn short_tool_name(name: &str) -> String {
    name.rsplit("__").next().unwrap_or(name).to_string()
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_bytes(b: usize) -> String {
    if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

/// Describe en lenguaje natural que hace un tool, para el checklist vivo.
///
/// Un paso es un resultado, nunca el mecanismo: el panel debe mostrar
/// "Compilar el proyecto", no "Ejecutar cargo build --release". Por eso los
/// comandos de shell se traducen a su intencion y, si no se reconocen, se
/// describen de forma generica sin arrastrar el comando ni el nombre del tool.
fn describe_tool_action(tool: &str, preview: &str) -> String {
    let brief = format_tool_arg_brief(tool, preview);
    let short: String = brief.chars().take(48).collect();
    let verb = match tool {
        "read_file" => "Revisar",
        "write_file" => "Crear",
        "edit_file" => "Modificar",
        "bash" => return describe_shell_intent(&brief),
        "grep_search" | "search_code" => "Buscar en el código",
        "find_files" => "Localizar archivos",
        "web_fetch" => "Consultar la web",
        "view_image" => "Inspeccionar la imagen",
        "memory_recall" => "Recuperar contexto de memoria",
        "memory_write" | "memory_update" => "Guardar aprendizaje en memoria",
        "memory_delete" => "Depurar memoria",
        "update_steps" => "Actualizar el plan",
        "invoke_subagent" | "parallel_tasks" => "Delegar trabajo en paralelo",
        "get_architecture" => "Analizar la arquitectura",
        "search_graph" => "Buscar en el grafo de código",
        "trace_path" => "Trazar el flujo de llamadas",
        "get_code_snippet" => "Leer la implementación",
        "query_graph" => "Consultar el grafo de código",
        "index_repository" => "Indexar el repositorio",
        "tool_search" => "Descubrir una capacidad",
        "tool_call_mcp" => "Usar una integración externa",
        "ask_question" => "Consultar al usuario",
        "send_media" => "Entregar un archivo",
        "sys_probe" => "Inspeccionar el sistema",
        "service_ctl" => "Revisar el servicio",
        "port_scan" => "Revisar puertos en escucha",
        "json_query" => "Consultar datos estructurados",
        "file_outline" => "Mapear la estructura del archivo",
        _ => "Ejecutar una acción",
    };
    if short.is_empty() {
        verb.to_string()
    } else {
        format!("{verb} {short}")
    }
}

/// Traduce un comando de shell a la intencion que representa.
///
/// Nunca devuelve el comando: un checklist con `cargo build` o `git status`
/// no describe progreso, describe teclas pulsadas.
fn describe_shell_intent(command: &str) -> String {
    let lower = command.to_lowercase();
    let first = lower
        .split_whitespace()
        .next()
        .unwrap_or("")
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    let has = |needle: &str| lower.contains(needle);
    let intent = match first.as_str() {
        "cargo" if has("build") || has("check") => "Compilar el proyecto",
        "cargo" if has("test") || has("nextest") => "Ejecutar las pruebas",
        "cargo" if has("clippy") || has("fmt") => "Revisar el estilo y los avisos",
        "cargo" if has("run") => "Ejecutar el binario",
        "cargo" => "Trabajar sobre el proyecto Rust",
        "git" if has("status") || has("diff") || has("log") => "Revisar el estado del repositorio",
        "git" if has("commit") => "Registrar los cambios",
        "git" if has("push") || has("pull") || has("fetch") => "Sincronizar el repositorio",
        "git" => "Operar sobre el repositorio",
        "systemctl" | "service" => "Gestionar el servicio",
        "journalctl" => "Revisar los registros del servicio",
        "npm" | "pnpm" | "yarn" | "bun" | "npx" => "Trabajar sobre el proyecto JavaScript",
        "python" | "python3" | "pip" | "pip3" | "uv" | "poetry" => "Trabajar sobre el proyecto Python",
        "go" => "Trabajar sobre el proyecto Go",
        "make" | "cmake" | "ninja" => "Construir el proyecto",
        "ls" | "find" | "tree" => "Localizar archivos",
        "cat" | "head" | "tail" | "less" => "Revisar el contenido de un archivo",
        "grep" | "rg" | "awk" | "sed" => "Buscar en el contenido",
        "curl" | "wget" => "Consultar un recurso remoto",
        "docker" | "podman" | "kubectl" => "Operar sobre contenedores",
        "adb" | "fastboot" => "Operar sobre el dispositivo Android",
        "pacman" | "yay" | "paru" | "apt" | "apt-get" | "dnf" => "Gestionar paquetes del sistema",
        "cp" | "mv" | "mkdir" | "rm" | "ln" | "install" => "Reorganizar archivos",
        "chmod" | "chown" => "Ajustar permisos",
        "ps" | "top" | "htop" | "pgrep" | "pkill" | "kill" => "Inspeccionar procesos",
        "df" | "du" | "lsblk" | "mount" => "Revisar el almacenamiento",
        "ip" | "ss" | "ping" | "nc" | "nmap" => "Revisar la red",
        "echo" | "printf" => "Comprobar un valor",
        _ => "Ejecutar una acción en la terminal",
    };
    intent.to_string()
}

fn format_tool_arg_brief(name: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(obj) = val.as_object()
    {
        for key in [
            "command",
            "path",
            "query",
            "pattern",
            "qualified_name",
            "url",
            "title",
            "tool",
            "server",
            "kind",
            "text",
        ] {
            if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                let single: String = v.split_whitespace().collect::<Vec<_>>().join(" ");
                let clipped: String = single.chars().take(180).collect();
                if !clipped.is_empty() {
                    return clipped;
                }
            }
        }
        if name == "update_steps"
            && let Some(n) = obj.get("steps").and_then(|v| v.as_array()).map(|a| a.len())
        {
            return format!("{n} steps");
        }
    }
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(64)
        .collect()
}

fn summarize_trajectory_counts(slice: &[UiEntry]) -> (usize, usize, Vec<(String, usize)>, bool) {
    let mut tool_counts: Vec<(String, usize)> = Vec::new();
    let mut completed_tools = 0usize;
    let mut started_tools = 0usize;
    let mut had_preflight = false;
    let mut failed = 0usize;

    for e in slice {
        match &e.kind {
            EntryKind::Preflight => had_preflight = true,
            EntryKind::ToolStart { name, .. } => {
                started_tools += 1;
                let short = short_tool_name(name);
                if let Some((_, c)) = tool_counts.iter_mut().find(|(k, _)| k == &short) {
                    *c += 1;
                } else {
                    tool_counts.push((short, 1));
                }
            }
            EntryKind::ToolResult { ok, .. } => {
                completed_tools += 1;
                if !*ok {
                    failed += 1;
                }
            }
            EntryKind::Reasoning
            | EntryKind::Usage
            | EntryKind::User { .. }
            | EntryKind::Assistant
            | EntryKind::Interim
            | EntryKind::Btw { .. }
            | EntryKind::Notice { .. } => {}
        }
    }
    let total = completed_tools.max(started_tools);
    (total, failed, tool_counts, had_preflight)
}

fn render_compressed_trajectory(
    lines: &mut Vec<Line<'static>>,
    slice: &[UiEntry],
    steps: &[StepItem],
    is_live_tail: bool,
    spin: &str,
) {
    let (total, failed, tool_counts, had_preflight) = summarize_trajectory_counts(slice);

    let mut summary_parts: Vec<String> = tool_counts
        .into_iter()
        .take(4)
        .map(|(k, c)| if c > 1 { format!("{k} ×{c}") } else { k })
        .collect();
    if had_preflight && summary_parts.len() < 4 {
        summary_parts.push("memory".to_string());
    }

    if is_live_tail {
        if let Some(info) = kaede_core::steps::active_node_info(steps) {
            let stats = kaede_core::steps::tree_stats(steps);
            let label = if let Some(parent) = info.parent_title {
                format!("{parent} › {}", info.title)
            } else {
                info.title
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  ◐ Step {} ({}/{}): ", info.path, stats.done, stats.total),
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                ),
                Span::styled(label, Style::default().fg(Color::White)),
            ]));
        }
        // Show compact progress of completed calls + full current active command.
        let mut active_call: Option<(&str, &str)> = None;
        for e in slice.iter().rev() {
            match &e.kind {
                EntryKind::ToolResult { .. } => break,
                EntryKind::ToolStart { name, .. } => {
                    active_call = Some((name.as_str(), e.body.as_str()));
                    break;
                }
                _ => {}
            }
        }
        let done_count = slice
            .iter()
            .filter(|e| matches!(e.kind, EntryKind::ToolResult { .. }))
            .count();
        if done_count > 0 {
            let detail = if summary_parts.is_empty() {
                String::new()
            } else {
                format!(" ({})", summary_parts.join(", "))
            };
            lines.push(Line::from(Span::styled(
                format!("  ✓ {done_count} completed{detail}"),
                Style::default().fg(Color::DarkGray),
            )));
        }
        if let Some((name, arg)) = active_call {
            let short = short_tool_name(name);
            let arg_text = if arg.is_empty() {
                String::new()
            } else {
                format!("  {arg}")
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {spin} {short}"),
                    Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
                ),
                Span::styled(arg_text, Style::default().fg(Color::Gray)),
            ]));
        }
        return;
    }

    if total > 0 || had_preflight {
        let count_text = if total == 1 {
            "1 step".to_string()
        } else if total > 1 {
            format!("{total} steps")
        } else {
            "memory".to_string()
        };
        let detail = if summary_parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", summary_parts.join(", "))
        };
        let mut spans = vec![
            Span::styled("  ▸ ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{count_text}{detail}"),
                Style::default().fg(Color::Gray),
            ),
        ];
        if failed > 0 {
            spans.push(Span::styled(
                format!(" · {failed} failed"),
                Style::default().fg(Color::Red),
            ));
        }
        spans.push(Span::styled(
            "  [Ctrl+O]",
            Style::default().fg(Color::DarkGray),
        ));
        lines.push(Line::from(spans));
    }

    // Preserve file edit diffs concisely even when tool trajectory is compressed.
    for e in slice {
        if let EntryKind::ToolResult { name, diff: Some(d), .. } = &e.kind {
            lines.push(Line::from(Span::styled(
                format!("    ✎ {}", short_tool_name(name)),
                Style::default().fg(Color::Cyan),
            )));
            lines.extend(render_diff(d));
        }
    }
}

fn render_expanded_trajectory(lines: &mut Vec<Line<'static>>, slice: &[UiEntry]) {
    let mut i = 0usize;
    while i < slice.len() {
        let entry = &slice[i];
        match &entry.kind {
            EntryKind::Preflight => {
                lines.push(Line::from(vec![
                    Span::styled("  ◈ memory ", Style::default().fg(Color::Magenta)),
                    Span::styled(entry.body.clone(), Style::default().fg(Color::DarkGray)),
                ]));
            }
            EntryKind::ToolStart { name, call_id } => {
                let short = short_tool_name(name);
                // Check if next/subsequent entry is the paired ToolResult for this call.
                let paired = slice[i + 1..].iter().find(|e| {
                    matches!(
                        &e.kind,
                        EntryKind::ToolResult { call_id: cid, .. } if cid == call_id && !cid.is_empty()
                    )
                });
                if paired.is_none() {
                    lines.push(Line::from(vec![
                        Span::styled("  • ", Style::default().fg(Color::Yellow)),
                        Span::styled(short, Style::default().fg(Color::Yellow)),
                        Span::styled(format!("  {}", entry.body), Style::default().fg(Color::DarkGray)),
                    ]));
                }
            }
            EntryKind::ToolResult {
                name,
                call_id,
                ok,
                diff,
            } => {
                let short = short_tool_name(name);
                let arg_hint = slice[..i]
                    .iter()
                    .rev()
                    .find_map(|e| match &e.kind {
                        EntryKind::ToolStart { call_id: cid, .. }
                            if cid == call_id && !cid.is_empty() =>
                        {
                            Some(e.body.as_str())
                        }
                        _ => None,
                    })
                    .unwrap_or("");
                let (sym, col) = if *ok {
                    ("✓", Color::Green)
                } else {
                    ("✗", Color::Red)
                };
                let mut row = vec![
                    Span::styled(format!("  {sym} "), Style::default().fg(col).add_modifier(Modifier::BOLD)),
                    Span::styled(short, Style::default().fg(Color::Gray)),
                ];
                if !arg_hint.is_empty() {
                    row.push(Span::styled(format!("  {arg_hint}"), Style::default().fg(Color::DarkGray)));
                }
                row.push(Span::styled(format!("  ({})", entry.body), Style::default().fg(Color::DarkGray)));
                lines.push(Line::from(row));
                if let Some(d) = diff {
                    lines.extend(render_diff(d));
                }
            }
            EntryKind::Reasoning => {
                for l in entry.body.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                        Span::styled(
                            l.to_string(),
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
            }
            EntryKind::Usage => {
                lines.push(Line::from(Span::styled(
                    format!("  ↳ {}", entry.body),
                    Style::default().fg(Color::DarkGray),
                )));
            }
            _ => {}
        }
        i += 1;
    }
}

fn render_context_modal(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    hits: &mut MouseHitMap,
) {
    let popup_area = centered_rect(76, 62, area);
    f.render_widget(Clear, popup_area);
    hits.set_modal(popup_area, true);

    let max_ctx = state.context_window_tokens.max(1);
    let mut lines = Vec::new();

    if let Some(ref s) = state.session {
        let is_legacy = s.usage.last_context_tokens == 0 && s.usage.total_prompt_tokens() > 0;
        let active_ctx = if is_legacy { 0 } else { s.usage.last_context_tokens };
        let free_ctx = max_ctx.saturating_sub(active_ctx);
        let pct = ((active_ctx as f64 / max_ctx as f64) * 100.0).clamp(0.0, 100.0);
        let filled_cells = if active_ctx == 0 {
            0usize
        } else {
            ((active_ctx as f64 / max_ctx as f64) * 50.0)
                .round()
                .clamp(1.0, 50.0) as usize
        };

        let ctx_header = if is_legacy {
            format!(
                "Context Window: await next turn ({} limit · legacy session billed {})",
                format_tokens(max_ctx),
                format_tokens(s.usage.total_prompt_tokens())
            )
        } else {
            format!(
                "Context Window: {} / {} ({pct:.1}%) · Free: {}",
                format_tokens(active_ctx),
                format_tokens(max_ctx),
                format_tokens(free_ctx)
            )
        };
        lines.push(Line::from(vec![Span::styled(
            ctx_header,
            Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
        )]));
        lines.push(Line::from(""));

        for row in 0..5 {
            let mut row_spans = vec![Span::raw("  ")];
            for col in 0..10 {
                let idx = row * 10 + col;
                if idx < filled_cells {
                    row_spans.push(Span::styled("◉ ", Style::default().fg(Color::Cyan)));
                } else {
                    row_spans.push(Span::styled("□ ", Style::default().fg(Color::DarkGray)));
                }
            }
            lines.push(Line::from(row_spans));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  Last step cache: ", Style::default().fg(Color::Gray)),
            Span::styled(
                format!(
                    "{:.1}% ({} / {})",
                    s.usage.last_cache_hit_ratio() * 100.0,
                    format_tokens(s.usage.last_cache_read_tokens),
                    format_tokens(s.usage.last_prompt_tokens)
                ),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::styled("  Session billed:  ", Style::default().fg(Color::Gray)),
            Span::raw(format!(
                "prompt={} (cached={} {:.1}% · new={}) · out={} · reasoning={}",
                format_tokens(s.usage.total_prompt_tokens()),
                format_tokens(s.usage.cache_read_tokens),
                s.usage.cache_hit_ratio() * 100.0,
                format_tokens(s.usage.input_tokens),
                format_tokens(s.usage.output_tokens),
                format_tokens(s.usage.reasoning_tokens),
            )),
        ]));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!(
                "  Session: {} · Model: {} · Mode: {} · Messages: {}",
                s.id,
                s.model,
                s.mode.as_str(),
                s.message_count
            ),
            Style::default().fg(Color::DarkGray),
        )));
        lines.push(Line::from(Span::styled(
            format!("  Workspace: {}", s.cwd),
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        lines.push(Line::from("  Connecting session..."));
    }

    let modal = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Context & Cache Telemetry (/context • q/Esc close) "),
        );
    f.render_widget(modal, popup_area);
    render_close_button(f, popup_area, hits);
}

fn render_session_picker(
    f: &mut ratatui::Frame,
    area: Rect,
    picker: &SessionPickerState,
    active_runs: &[ActiveRunInfo],
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    let popup_area = centered_rect(80, 68, area);
    f.render_widget(Clear, popup_area);
    hits.set_modal(popup_area, true);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(4),
        ])
        .split(popup_area);

    let filter_box = Paragraph::new(Line::from(vec![
        Span::styled(" /resume filter › ", Style::default().fg(Color::Cyan)),
        Span::raw(picker.filter.as_str()),
        Span::styled("▏", Style::default().fg(Color::Cyan)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::Cyan))
            .title(" Resume Session — click or Enter to switch (N new • Esc close) "),
    );
    f.render_widget(filter_box, rows[0]);
    render_close_button(f, rows[0], hits);

    let filtered = picker.filtered();
    let list_block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::DarkGray));
    let list_inner = list_block.inner(rows[1]);
    let viewport_h = list_inner.height as usize;
    let offset = picker_scroll_offset(picker.selected, filtered.len(), viewport_h);

    let items: Vec<ListItem> = filtered
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let is_sel = idx == picker.selected;
            let live_run = active_runs.iter().find(|r| r.session_id == s.id);
            let active_mark = if s.id == active_session { "* " } else { "  " };
            let run_span = if let Some(r) = live_run {
                let (badge, bg, _) = channel_badge(r.origin_channel);
                Span::styled(
                    format!(" {badge} "),
                    Style::default()
                        .fg(Color::White)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::raw("    ")
            };
            let task_tag = if s.steps.is_empty() {
                "-".to_string()
            } else {
                let stats = kaede_core::steps::tree_stats(&s.steps);
                let pct = (stats.done * 100) / stats.total.max(1);
                format!("{}/{} ({pct}%)", stats.done, stats.total)
            };
            let style = if is_sel {
                Style::default()
                    .bg(Color::Rgb(35, 58, 74))
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else if live_run.is_some() {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default().fg(Color::Gray)
            };
            ListItem::new(Line::from(vec![
                Span::styled(active_mark, style),
                run_span,
                Span::styled(
                    format!(
                        " {:<18} │ msgs={:<3} │ tasks={:<10} │ [{}] │ {}",
                        s.id,
                        s.message_count,
                        task_tag,
                        s.mode.as_str(),
                        s.title
                    ),
                    style,
                ),
            ]))
        })
        .collect();

    let mut list_state = ListState::default()
        .with_offset(offset)
        .with_selected(if filtered.is_empty() {
            None
        } else {
            Some(picker.selected.min(filtered.len() - 1))
        });
    let modal = List::new(items).block(list_block);
    f.render_stateful_widget(modal, rows[1], &mut list_state);

    for (vis_idx, s) in filtered.iter().skip(offset).take(viewport_h).enumerate() {
        let row_rect = Rect {
            x: list_inner.x,
            y: list_inner.y + vis_idx as u16,
            width: list_inner.width,
            height: 1,
        };
        hits.push_modal(row_rect, MouseAction::SwitchSession(s.id.clone()));
    }

    let preview_lines = if let Some(sel) = filtered.get(picker.selected) {
        let live_note = active_runs
            .iter()
            .find(|r| r.session_id == sel.id)
            .map(|r| {
                let tool = r
                    .active_tool
                    .as_deref()
                    .map(short_tool_name)
                    .unwrap_or_else(|| "thinking".into());
                format!(" │ LIVE ({:?}): tool={tool}", r.origin_channel)
            })
            .unwrap_or_default();
        let task_line = if sel.steps.is_empty() {
            "Tasks: none — Click or Enter attaches to this view cleanly.".to_string()
        } else {
            let summary: Vec<String> = sel
                .steps
                .iter()
                .take(4)
                .map(|st| format!("{} {}", st.status.symbol(), st.title))
                .collect();
            format!("Tasks: {}", summary.join(" · "))
        };
        vec![
            Line::from(Span::styled(
                format!("cwd: {}  (title: {}){live_note}", sel.cwd, sel.title),
                Style::default().fg(Color::Gray),
            )),
            Line::from(Span::styled(task_line, Style::default().fg(Color::Yellow))),
        ]
    } else {
        vec![Line::from(Span::styled(
            "No matching sessions.",
            Style::default().fg(Color::DarkGray),
        ))]
    };
    let preview = Paragraph::new(preview_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray))
            .title(" Selected Session "),
    );
    f.render_widget(preview, rows[2]);
}

fn render_diff_modal(
    f: &mut ratatui::Frame,
    area: Rect,
    dm: &DiffModalState,
    hits: &mut MouseHitMap,
) {
    let popup_area = centered_rect(86, 80, area);
    f.render_widget(Clear, popup_area);
    hits.set_modal(popup_area, true);
    let lines = render_diff(&dm.diff_text);
    let view = Paragraph::new(lines)
        .scroll((dm.scroll, 0))
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Workspace Diff (/diff • wheel/↑↓ scroll • q/Esc close) "),
        );
    f.render_widget(view, popup_area);
    render_close_button(f, popup_area, hits);
}

fn render_tasks_modal(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    tm: &TasksModalState,
    active_session: &str,
    hits: &mut MouseHitMap,
) {
    let popup_area = centered_rect(82, 70, area);
    f.render_widget(Clear, popup_area);
    hits.set_modal(popup_area, true);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Cyan))
        .title(" Tasks & Active Sessions (click row switch • [Stop/Kill] • q/Esc close) ");
    let inner = block.inner(popup_area);
    f.render_widget(block, popup_area);
    render_close_button(f, popup_area, hits);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let mut y = inner.y;
    let max_y = inner.bottom();
    let mut idx = 0usize;

    let push_row = |f: &mut ratatui::Frame, y: &mut u16, line: Line<'static>| -> Option<Rect> {
        if *y >= max_y {
            return None;
        }
        let rect = Rect {
            x: inner.x,
            y: *y,
            width: inner.width,
            height: 1,
        };
        f.render_widget(Paragraph::new(line), rect);
        *y = y.saturating_add(1);
        Some(rect)
    };

    let _ = push_row(
        f,
        &mut y,
        Line::from(Span::styled(
            "Active Sessions Across All Channels (click to switch • [Stop] abort)",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        )),
    );
    if state.active_runs.is_empty() {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "  (no live runs right now)",
                Style::default().fg(Color::DarkGray),
            )),
        );
    } else {
        for run in &state.active_runs {
            if y >= max_y {
                break;
            }
            let sel = idx == tm.cursor;
            let is_cur = run.session_id == active_session;
            let (badge, ch_bg, _) = channel_badge(run.origin_channel);
            let bg = if sel {
                Color::Rgb(35, 58, 74)
            } else if is_cur {
                Color::Rgb(26, 40, 52)
            } else {
                Color::Reset
            };
            let fg = if sel { Color::White } else { Color::Gray };
            let pct_str = if run.total_steps > 0 {
                let pct = (run.done_steps * 100) / run.total_steps.max(1);
                format!("{}/{} ({pct}%)", run.done_steps, run.total_steps)
            } else {
                "running".to_string()
            };
            let step_str = run
                .active_step_title
                .as_deref()
                .or(run.active_tool.as_deref())
                .unwrap_or("working");
            let stop_label = " ■ Stop ";
            let stop_w = span_cell_width(stop_label);
            let body_w = inner.width.saturating_sub(stop_w + 1);
            let mark = if is_cur { "▸" } else { spin };
            let body_text = clip_cells(
                &format!("{} ({}) • {pct_str} • {step_str}", run.title, run.session_id),
                body_w.saturating_sub(badge.len() as u16 + 6) as usize,
            );
            let row_rect = Rect {
                x: inner.x,
                y,
                width: body_w,
                height: 1,
            };
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(
                        format!(" {mark} "),
                        Style::default()
                            .fg(if is_cur { Color::Cyan } else { Color::Magenta })
                            .bg(bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!(" {badge} "),
                        Style::default()
                            .fg(Color::White)
                            .bg(ch_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!(" {body_text}"),
                        Style::default().fg(fg).bg(bg).add_modifier(if sel {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                    ),
                ]))
                .style(Style::default().bg(bg)),
                row_rect,
            );
            hits.push_modal(row_rect, MouseAction::SwitchSession(run.session_id.clone()));

            if inner.width > stop_w + 12 {
                let stop_rect = Rect {
                    x: inner.right().saturating_sub(stop_w),
                    y,
                    width: stop_w,
                    height: 1,
                };
                f.render_widget(
                    Paragraph::new(Span::styled(
                        stop_label,
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Rgb(145, 42, 48))
                            .add_modifier(Modifier::BOLD),
                    )),
                    stop_rect,
                );
                hits.push_modal(stop_rect, MouseAction::AbortSession(run.session_id.clone()));
            }
            y = y.saturating_add(1);
            idx += 1;
        }
    }

    if y < max_y {
        let _ = push_row(f, &mut y, Line::from(""));
    }
    if y < max_y {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "Subagents & Background Jobs (click [Kill] or press K)",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
        );
    }
    if state.subagents.is_empty() && state.background_tasks.is_empty() {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "  (none in current session)",
                Style::default().fg(Color::DarkGray),
            )),
        );
    }
    for sub in &state.subagents {
        if y >= max_y {
            break;
        }
        let sel = idx == tm.cursor;
        let bg = if sel {
            Color::Rgb(35, 58, 74)
        } else {
            Color::Reset
        };
        let kill_label = " × Kill ";
        let kill_w = span_cell_width(kill_label);
        let body_w = inner.width.saturating_sub(kill_w + 1);
        let label = clip_cells(
            &format!(
                "  [subagent] {} ({}) • {:?} • {} [{}]",
                sub.id, sub.role, sub.status, sub.workdir, sub.workspace
            ),
            body_w as usize,
        );
        let row_rect = Rect {
            x: inner.x,
            y,
            width: body_w,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(Span::styled(
                label,
                Style::default()
                    .fg(if sel { Color::White } else { Color::Gray })
                    .bg(bg),
            ))
            .style(Style::default().bg(bg)),
            row_rect,
        );
        if inner.width > kill_w + 12 {
            let kill_rect = Rect {
                x: inner.right().saturating_sub(kill_w),
                y,
                width: kill_w,
                height: 1,
            };
            f.render_widget(
                Paragraph::new(Span::styled(
                    kill_label,
                    Style::default()
                        .fg(Color::White)
                        .bg(Color::Rgb(145, 42, 48))
                        .add_modifier(Modifier::BOLD),
                )),
                kill_rect,
            );
            hits.push_modal(
                kill_rect,
                MouseAction::KillTask {
                    kind: "subagent",
                    id: sub.id.clone(),
                },
            );
        }
        y = y.saturating_add(1);
        idx += 1;
    }
    for job in &state.background_tasks {
        if y >= max_y {
            break;
        }
        let sel = idx == tm.cursor;
        let bg = if sel {
            Color::Rgb(35, 58, 74)
        } else {
            Color::Reset
        };
        let kill_label = " × Kill ";
        let kill_w = span_cell_width(kill_label);
        let body_w = inner.width.saturating_sub(kill_w + 1);
        let label = clip_cells(
            &format!(
                "  [job] {} • running={} ({}s) • {}",
                job.id, job.running, job.elapsed_secs, job.command
            ),
            body_w as usize,
        );
        let row_rect = Rect {
            x: inner.x,
            y,
            width: body_w,
            height: 1,
        };
        f.render_widget(
            Paragraph::new(Span::styled(
                label,
                Style::default()
                    .fg(if sel { Color::White } else { Color::Gray })
                    .bg(bg),
            ))
            .style(Style::default().bg(bg)),
            row_rect,
        );
        if inner.width > kill_w + 12 {
            let kill_rect = Rect {
                x: inner.right().saturating_sub(kill_w),
                y,
                width: kill_w,
                height: 1,
            };
            f.render_widget(
                Paragraph::new(Span::styled(
                    kill_label,
                    Style::default()
                        .fg(Color::White)
                        .bg(Color::Rgb(145, 42, 48))
                        .add_modifier(Modifier::BOLD),
                )),
                kill_rect,
            );
            hits.push_modal(
                kill_rect,
                MouseAction::KillTask {
                    kind: "job",
                    id: job.id.clone(),
                },
            );
        }
        y = y.saturating_add(1);
        idx += 1;
    }

    if y < max_y {
        let _ = push_row(f, &mut y, Line::from(""));
    }
    if y < max_y {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "Checklist Steps (current session)",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
        );
    }
    if state.steps.is_empty() {
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                "  (no active checklist)",
                Style::default().fg(Color::DarkGray),
            )),
        );
    } else {
        let stats = kaede_core::steps::tree_stats(&state.steps);
        let pct = (stats.done * 100) / stats.total.max(1);
        let _ = push_row(
            f,
            &mut y,
            Line::from(Span::styled(
                format!(
                    "  Progress: {}/{} ({pct}%) — {}/{} main, {}/{} subtasks",
                    stats.done,
                    stats.total,
                    stats.root_done,
                    stats.root_total,
                    stats.subtask_done,
                    stats.subtask_total
                ),
                Style::default().fg(Color::Gray),
            )),
        );
        let tree = kaede_core::steps::render_tree_lines(
            &state.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: false,
                show_ids: true,
                show_branch_counts: true,
                max_title_chars: 0,
                max_lines: None,
                max_chars: None,
            },
        );
        for line in tree.lines {
            if y >= max_y {
                break;
            }
            let _ = push_row(
                f,
                &mut y,
                Line::from(clip_cells(&format!("  {line}"), inner.width as usize)),
            );
        }
    }
}

fn render_question_modal(
    f: &mut ratatui::Frame,
    area: Rect,
    qm: &QuestionModalState,
    hits: &mut MouseHitMap,
) {
    let popup_area = centered_rect(70, 55, area);
    f.render_widget(Clear, popup_area);
    hits.set_modal(popup_area, false);

    let q = &qm.question.questions[qm.q_idx];
    let mut lines = Vec::new();
    if let Some(ref ctx) = qm.question.context
        && !ctx.trim().is_empty()
    {
        for l in ctx.trim().lines() {
            lines.push(Line::from(Span::styled(
                l.to_string(),
                Style::default().fg(Color::White),
            )));
        }
        lines.push(Line::from(""));
    }
    lines.extend([
        Line::from(Span::styled(
            format!(
                "{} ({}/{})",
                q.question,
                qm.q_idx + 1,
                qm.question.questions.len()
            ),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
    ]);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Yellow))
        .title(" Agent Question ");
    let inner = block.inner(popup_area);
    let inner_w = inner.width.max(1) as usize;
    let mut cur_y = inner.y.saturating_add(
        lines
            .iter()
            .map(|l| l.width().div_ceil(inner_w).max(1) as u16)
            .sum::<u16>(),
    );

    for (idx, opt) in q.options.iter().enumerate() {
        let is_checked = qm.selected[qm.q_idx].contains(&idx);
        let is_cursor = idx == qm.cursor && !qm.custom_mode;
        let marker = if q.is_multi_select {
            if is_checked { "[✓]" } else { "[ ]" }
        } else if is_checked {
            "(●)"
        } else {
            "( )"
        };
        let style = if is_cursor {
            Style::default()
                .fg(Color::White)
                .bg(Color::Rgb(35, 58, 74))
                .add_modifier(Modifier::BOLD)
        } else if is_checked {
            Style::default().fg(Color::Green)
        } else {
            Style::default().fg(Color::Gray)
        };
        let opt_line = Line::from(Span::styled(
            format!(" {marker} [{}] {opt}", idx + 1),
            style,
        ));
        let h = opt_line.width().div_ceil(inner_w).max(1) as u16;
        if cur_y < inner.bottom() {
            hits.push_modal(
                Rect {
                    x: inner.x,
                    y: cur_y,
                    width: inner.width,
                    height: h.min(inner.bottom().saturating_sub(cur_y)),
                },
                MouseAction::SelectQuestionOption(idx),
            );
        }
        cur_y = cur_y.saturating_add(h);
        lines.push(opt_line);
    }

    lines.push(Line::from(""));
    if qm.custom_mode {
        lines.push(Line::from(vec![
            Span::styled(" Custom answer › ", Style::default().fg(Color::Yellow)),
            Span::raw(qm.custom_text.clone()),
            Span::styled("▏", Style::default().fg(Color::Yellow)),
        ]));
    } else {
        lines.push(Line::from(Span::styled(
            " click/↑↓ move • 1-9/Space toggle • Tab custom answer • Enter submit",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let modal = Paragraph::new(lines).wrap(Wrap { trim: false }).block(block);
    f.render_widget(modal, popup_area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composer_grows_with_wrapped_text() {
        // Texto corto: una linea.
        assert_eq!(composer_visual_lines("hola", 80), 1);
        // Texto largo sin Enter: debe envolver y crecer, no quedarse en 1.
        let long = "a".repeat(300);
        let lines = composer_visual_lines(&long, 80);
        assert!(lines > 1, "el composer no crecio: {lines}");
        // Con saltos de linea explicitos tambien cuenta.
        assert_eq!(composer_visual_lines("a\nb\nc", 80), 3);
        // Techo de 12 para no comerse el chat.
        let huge = "a".repeat(5000);
        assert_eq!(composer_visual_lines(&huge, 80), 12);
    }

    #[test]
    fn composer_counts_wide_chars_as_two_cells() {
        // 40 caracteres CJK = 80 celdas, debe envolver en ancho 80.
        let cjk = "漢".repeat(40);
        assert!(composer_visual_lines(&cjk, 80) >= 2);
        // Los emoji tambien ocupan 2.
        assert_eq!(char_cell_width('漢'), 2);
        assert_eq!(char_cell_width('😀'), 2);
        assert_eq!(char_cell_width('a'), 1);
    }

    #[test]
    fn composer_scroll_anchors_to_bottom_when_overflowing() {
        let long = "a".repeat(2000);
        // Con alto 6 (4 visibles) y texto que ocupa 12, hay que desplazar 8.
        let off = composer_scroll_offset(&long, 80, 6);
        assert!(off > 0, "no se desplazo: {off}");
        // Texto corto: sin desplazamiento.
        assert_eq!(composer_scroll_offset("hola", 80, 6), 0);
    }

    #[test]
    fn parse_uri_list_extracts_local_files() {
        let dir = std::env::temp_dir().join(format!("kaede-uri-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("con espacio.txt");
        std::fs::write(&f, b"hola").unwrap();
        let uri = format!("file://{}\n", f.display().to_string().replace(' ', "%20"));
        let files = parse_uri_list(&uri);
        assert_eq!(files.len(), 1, "no se extrajo la ruta: {uri}");
        assert_eq!(files[0], f);
        // Una URI remota o inexistente se descarta.
        assert!(parse_uri_list("file://host/x\n").is_empty());
        assert!(parse_uri_list("https://example.com/a.png").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pasted_text_as_files_only_matches_real_paths() {
        let dir = std::env::temp_dir().join(format!("kaede-paste-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("doc.pdf");
        std::fs::write(&f, b"%PDF").unwrap();
        let files = pasted_text_as_files(&f.display().to_string());
        assert_eq!(files.len(), 1);
        let quoted_single = pasted_text_as_files(&format!("'{}'", f.display()));
        assert_eq!(quoted_single.len(), 1);
        let quoted_double = pasted_text_as_files(&format!("\"{}\"", f.display()));
        assert_eq!(quoted_double.len(), 1);
        // Texto normal no debe interpretarse como fichero.
        assert!(pasted_text_as_files("hola mundo").is_empty());
        assert!(pasted_text_as_files("/ruta/que/no/existe").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pending_from_path_builds_icon_and_preview() {
        let dir = std::env::temp_dir().join(format!("kaede-att-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Documento: sin preview, con icono y nombre.
        let pdf = dir.join("informe.pdf");
        std::fs::write(&pdf, b"%PDF-1.4").unwrap();
        let att = pending_from_path(&pdf).expect("adjunto pdf");
        assert!(att.preview.is_none());
        assert_eq!(att.label, "informe.pdf");
        assert_eq!(att.ext, "pdf");
        assert_eq!(att.icon(), "📕");
        assert_eq!(att.attachment.mime, "application/pdf");

        // Imagen: preview RGBA reducida al tamano de tarjeta.
        let png = dir.join("foto.png");
        let img = image::RgbaImage::from_pixel(64, 32, image::Rgba([255, 0, 0, 255]));
        img.save(&png).unwrap();
        let att = pending_from_path(&png).expect("adjunto png");
        let preview = att.preview.expect("preview de imagen");
        assert!(preview.width <= ATTACH_PREVIEW_COLS);
        assert!(preview.height <= ATTACH_PREVIEW_ROWS * 2);
        assert_eq!(preview.pixels.len(), (preview.width * preview.height) as usize);
        assert_eq!(preview.pixels[0], [255, 0, 0, 255]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pending_from_image_bytes_writes_blob_and_previews() {
        let dir = std::env::temp_dir().join(format!("kaede-blob-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut buf = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 255, 0, 255]))
            .write_to(&mut buf, image::ImageFormat::Png)
            .unwrap();
        let att = pending_from_image_bytes(buf.get_ref(), "image/png", &dir).expect("adjunto");
        assert_eq!(att.ext, "png");
        assert!(att.preview.is_some());
        assert!(Path::new(&att.attachment.source).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_attachments_dedupe_and_take() {
        let dir = std::env::temp_dir().join(format!("kaede-state-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.txt");
        std::fs::write(&f, b"x").unwrap();
        let mut state = TuiState::new(1024);
        let item = pending_from_path(&f).unwrap();
        assert_eq!(state.add_attachments(vec![item]), 1);
        // Duplicado por misma ruta: no se anade.
        let dup = pending_from_path(&f).unwrap();
        assert_eq!(state.add_attachments(vec![dup]), 0);
        assert_eq!(state.attachments.len(), 1);
        let taken = state.take_attachments();
        assert_eq!(taken.len(), 1);
        assert!(state.attachments.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn insert_pasted_text_normalizes_newlines_at_cursor() {
        let mut state = TuiState::new(1024);
        state.set_input("ab".to_string());
        state.cursor = 1;
        state.insert_pasted_text("X\r\nY");
        assert_eq!(state.input, "aX\nYb");
        assert_eq!(state.cursor, 4);
    }

    #[test]
    fn render_attachments_draws_preview_and_name() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let dir = std::env::temp_dir().join(format!("kaede-render-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("foto.png");
        image::RgbaImage::from_pixel(32, 16, image::Rgba([255, 0, 0, 255]))
            .save(&png)
            .unwrap();
        let pdf = dir.join("informe.pdf");
        std::fs::write(&pdf, b"%PDF").unwrap();

        let mut state = TuiState::new(1024);
        state.add_attachments(vec![
            pending_from_path(&png).unwrap(),
            pending_from_path(&pdf).unwrap(),
        ]);

        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut hits = MouseHitMap::default();
        term.draw(|f| render_ui(f, &state, "sess-1", &mut hits)).unwrap();
        let buf = term.backend().buffer().clone();
        let text: String = buf.content().iter().map(|c| c.symbol()).collect();

        // La tira de adjuntos aparece con su titulo y los dos nombres.
        assert!(text.contains("Adjuntos (2)"), "sin titulo de adjuntos");
        assert!(text.contains("foto.png"), "sin nombre de imagen");
        assert!(text.contains("informe.pdf"), "sin nombre de documento");
        // La imagen se pinta con medio bloque de color real.
        assert!(text.contains('▀'), "sin preview de imagen");
        // El documento usa su icono.
        assert!(text.contains('📕'), "sin icono de documento");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_wayland_display_finds_real_socket() {
        // Si hay sesion Wayland, la resolucion debe devolver un socket que
        // exista de verdad, aunque WAYLAND_DISPLAY venga vacio.
        let resolved = resolve_wayland_display();
        if let Some(ref d) = resolved {
            let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
            if let Some(dir) = dir {
                assert!(
                    dir.join(d).exists(),
                    "resolve_wayland_display devolvio {d} pero el socket no existe"
                );
            }
        }
    }

    #[test]
    fn run_capture_env_times_out_instead_of_hanging() {
        // Un comando que nunca termina no debe colgar el event loop.
        let start = Instant::now();
        let out = run_capture_env("sleep", &["30"], &[]);
        assert!(out.is_none(), "sleep 30 no deberia devolver salida");
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "run_capture_env bloqueo demasiado: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn describe_tool_action_uses_spanish_verbs() {
        assert_eq!(
            describe_tool_action("read_file", r#"{"path":"src/main.rs"}"#),
            "Revisar src/main.rs"
        );
        // Un paso es un resultado, no el comando: nunca se filtra el comando.
        let build = describe_tool_action("bash", r#"{"command":"cargo build --release"}"#);
        assert_eq!(build, "Compilar el proyecto");
        assert!(!build.contains("cargo"));
        assert_eq!(
            describe_tool_action("bash", r#"{"command":"git status -s"}"#),
            "Revisar el estado del repositorio"
        );
        assert_eq!(
            describe_tool_action("bash", r#"{"command":"systemctl --user restart kaede-agentd"}"#),
            "Gestionar el servicio"
        );
        // Tool desconocido: descripcion generica, sin nombre de tool ni comando.
        let unknown = describe_tool_action("custom_tool", r#"{"path":"x"}"#);
        assert!(!unknown.contains("custom_tool"), "got: {unknown}");
        assert!(unknown.starts_with("Ejecutar una acción"));
    }

    #[test]
    fn step_window_centers_on_active_step_and_keeps_totals() {
        let steps: Vec<StepItem> = (0..40)
            .map(|i| {
                StepItem::new(
                    format!("Paso {i}"),
                    if i == 25 {
                        StepStatus::InProgress
                    } else if i < 25 {
                        StepStatus::Done
                    } else {
                        StepStatus::Pending
                    },
                )
            })
            .collect();
        let (window, before, after) = step_window(&steps, 10);
        assert_eq!(window.len(), 10);
        assert!(before > 0 && after > 0);
        assert_eq!(before + window.len() + after, steps.len());
        assert!(
            window.iter().any(|s| s.status == StepStatus::InProgress),
            "la ventana debe incluir el paso activo"
        );
        // Plan corto: se muestra entero.
        let short = &steps[..5];
        let (w, b, a) = step_window(short, 10);
        assert_eq!((w.len(), b, a), (5, 0, 0));
    }

    #[test]
    fn panel_never_invents_a_checklist_from_tools() {
        // El panel solo muestra el plan que declara el modelo. Los tools no
        // generan pasos: eso convertia el checklist en un diario de acciones.
        let mut st = TuiState::new(1_048_576);
        for i in 0..30 {
            st.track_auto_step("read_file", &format!(r#"{{"path":"f{i}.rs"}}"#));
        }
        assert!(
            st.effective_steps().is_empty(),
            "los tools no deben inventar pasos: {:?}",
            st.effective_steps()
        );
        // Pero si se guarda la accion viva para la cabecera del panel.
        assert_eq!(st.live_task_title.as_deref(), Some("Revisar f0.rs"));
    }

    #[test]
    fn live_activity_title_tracks_first_tool_and_resets() {
        let mut st = TuiState::new(1_048_576);
        assert!(st.live_task_title.is_none());

        st.track_auto_step("read_file", r#"{"path":"a.rs"}"#);
        assert_eq!(st.live_task_title.as_deref(), Some("Revisar a.rs"));

        // El titulo vivo no cambia con el siguiente tool del mismo turno.
        st.track_auto_step("bash", r#"{"command":"ls"}"#);
        assert_eq!(st.live_task_title.as_deref(), Some("Revisar a.rs"));

        // El reset lo limpia al empezar turno.
        st.reset_auto_steps();
        assert!(st.live_task_title.is_none());
    }

    #[test]
    fn checklist_comes_only_from_the_model() {
        let mut st = TuiState::new(1_048_576);
        st.track_auto_step("read_file", r#"{"path":"a.rs"}"#);
        assert!(st.effective_steps().is_empty());
        // Si el modelo llama a update_steps, esos son los pasos.
        st.steps = vec![StepItem::new("Paso del modelo", StepStatus::InProgress)];
        assert_eq!(st.effective_steps().len(), 1);
        assert_eq!(st.effective_steps()[0].title, "Paso del modelo");
    }

    #[test]
    fn flatten_tui_tree_expands_open_subtasks_and_collapses_done_roots() {
        let steps = vec![
            StepItem::new("Fase inicial completada", StepStatus::Done),
            StepItem::with_subtasks(
                "App principal",
                StepStatus::InProgress,
                vec![
                    StepItem::new("Login", StepStatus::Done),
                    StepItem::new("Subtarea web", StepStatus::InProgress),
                ],
            ),
            StepItem::new("Desplegar app", StepStatus::Pending),
        ];
        let rows = flatten_tui_tree_rows(&steps);
        let text: Vec<String> = rows.iter().map(|r| format!("{}{}", r.indent_prefix, r.title)).collect();
        let joined = text.join("\n");
        assert!(joined.contains("1. Fase inicial completada"));
        assert!(joined.contains("2. App principal [1/2]"));
        assert!(joined.contains("└─ Subtarea web"));
        assert!(joined.contains("3. Desplegar app"));
        assert!(!joined.contains("Login"));
    }

    #[test]
    fn formats_tokens_and_tool_briefs() {
        assert_eq!(format_tokens(436), "436");
        assert_eq!(format_tokens(17_500), "17.5k");
        assert_eq!(format_tokens(1_048_576), "1.0M");
        assert_eq!(
            format_tool_arg_brief("bash", r#"{"command":"git status -s"}"#),
            "git status -s"
        );
        assert_eq!(
            format_tool_arg_brief("read_file", r#"{"path":"src/main.rs","start_line":1}"#),
            "src/main.rs"
        );
    }

    #[test]
    fn compressed_trajectory_summarizes_calls_and_failures() {
        let entries = vec![
            UiEntry {
                kind: EntryKind::Preflight,
                body: "400 chars".into(),
            },
            UiEntry {
                kind: EntryKind::ToolStart {
                    name: "memory_recall".into(),
                    call_id: "1".into(),
                },
                body: "memory-recall".into(),
            },
            UiEntry {
                kind: EntryKind::ToolResult {
                    name: "memory_recall".into(),
                    call_id: "1".into(),
                    ok: true,
                    diff: None,
                },
                body: "2.8 KB".into(),
            },
            UiEntry {
                kind: EntryKind::ToolStart {
                    name: "bash".into(),
                    call_id: "2".into(),
                },
                body: "git log".into(),
            },
            UiEntry {
                kind: EntryKind::ToolResult {
                    name: "bash".into(),
                    call_id: "2".into(),
                    ok: false,
                    diff: None,
                },
                body: "err (10 B)".into(),
            },
        ];
        let (total, failed, counts, preflight) = summarize_trajectory_counts(&entries);
        assert_eq!(total, 2);
        assert_eq!(failed, 1);
        assert!(preflight);
        assert_eq!(counts.len(), 2);
    }

    #[test]
    fn snapshot_hydrates_live_run_and_shows_all_channel_background_runs() {
        use kaede_core::protocol::{ActiveRunSnapshot, UsageMetrics};
        let mut st = TuiState::new(32_000);
        let mut current = String::new();
        let mut open_picker = false;

        let summary = SessionSummary {
            id: "s-cli-1".into(),
            title: "Task CLI".into(),
            cwd: "/tmp".into(),
            mode: SessionMode::Build,
            model: "m".into(),
            route: RouteTarget::All,
            steps: vec![],
            usage: UsageMetrics::default(),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            message_count: 1,
        };
        st.apply_event(
            ServerEvent::Snapshot {
                session: summary,
                messages: vec![],
                running: true,
                subagents: vec![],
                background_tasks: vec![],
                pending_question: None,
                active_run: Some(ActiveRunSnapshot {
                    run_id: "r1".into(),
                    started_at: "2026-01-01T00:00:00Z".into(),
                    origin_channel: Some(ChannelKind::Tui),
                    active_tool_name: Some("bash".into()),
                    active_tool_command: Some("cargo test".into()),
                    active_tool_started_at: Some("2026-01-01T00:00:05Z".into()),
                    live_text: "partial output".into(),
                    live_reasoning: "thinking".into(),
                    recent_actions: vec![],
                    tool_count: 1,
                    status_title: None,
                    retry_note: None,
                }),
                active_runs: vec![
                    ActiveRunInfo {
                        session_id: "s-cli-1".into(),
                        run_id: "r1".into(),
                        title: "Task CLI".into(),
                        origin_channel: ChannelKind::Tui,
                        active_channel: ChannelKind::Tui,
                        done_steps: 1,
                        total_steps: 2,
                        active_step_title: Some("Step".into()),
                        active_tool: Some("bash".into()),
                        started_at: "2026-01-01T00:00:00Z".into(),
                    },
                    ActiveRunInfo {
                        session_id: "s-cli-bg".into(),
                        run_id: "r2".into(),
                        title: "Other CLI".into(),
                        origin_channel: ChannelKind::Cli,
                        active_channel: ChannelKind::Cli,
                        done_steps: 0,
                        total_steps: 2,
                        active_step_title: None,
                        active_tool: None,
                        started_at: "2026-01-01T00:00:00Z".into(),
                    },
                    ActiveRunInfo {
                        session_id: "tg-active-1".into(),
                        run_id: "r3".into(),
                        title: "TG Task".into(),
                        origin_channel: ChannelKind::Telegram,
                        active_channel: ChannelKind::Telegram,
                        done_steps: 3,
                        total_steps: 4,
                        active_step_title: Some("Fixing updater".into()),
                        active_tool: Some("bash".into()),
                        started_at: "2026-01-01T00:00:00Z".into(),
                    },
                ],
            },
            &mut current,
            &mut open_picker,
        );

        assert_eq!(current, "s-cli-1");
        assert!(st.running);
        assert_eq!(st.active_tool.as_deref(), Some("bash"));
        assert_eq!(st.live_text, "partial output");
        assert_eq!(st.live_reasoning, "thinking");

        let bg = st.visible_background_runs(&current);
        assert_eq!(bg.len(), 2);
        assert_eq!(bg[0].session_id, "s-cli-bg");
        assert_eq!(bg[1].session_id, "tg-active-1");
        assert!(st.should_show_active_bar(&current));
    }

    #[test]
    fn mouse_hit_map_isolates_modals_and_switches_active_runs() {
        use kaede_core::protocol::UsageMetrics;
        use ratatui::backend::TestBackend;

        let mut st = TuiState::new(32_000);
        st.session = Some(SessionSummary {
            id: "cli-cur".into(),
            title: "Current".into(),
            cwd: "/home/maple".into(),
            mode: SessionMode::Build,
            model: "m".into(),
            route: RouteTarget::All,
            steps: vec![],
            usage: UsageMetrics::default(),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            message_count: 0,
        });
        st.active_runs = vec![ActiveRunInfo {
            session_id: "tg-live-1".into(),
            run_id: "run-tg".into(),
            title: "Maple Shell".into(),
            origin_channel: ChannelKind::Telegram,
            active_channel: ChannelKind::Telegram,
            done_steps: 2,
            total_steps: 4,
            active_step_title: Some("Check updater".into()),
            active_tool: Some("bash".into()),
            started_at: "2026-01-01T00:00:00Z".into(),
        }];

        let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
        let mut hits = MouseHitMap::default();
        term.draw(|f| render_ui(f, &st, "cli-cur", &mut hits)).unwrap();

        // Active bar (row 2) must expose a clickable tab for the Telegram run.
        let tab_rect = hits
            .base_zones
            .iter()
            .find(|z| {
                z.rect.y == 2 && z.action == MouseAction::SwitchSession("tg-live-1".into())
            })
            .expect("expected active bar tab for tg-live-1")
            .rect;
        assert_eq!(
            hits.hit(tab_rect.x, tab_rect.y),
            Some(MouseAction::SwitchSession("tg-live-1".into()))
        );

        // Side panel must also expose a clickable row for the Telegram run.
        let panel_rect = hits
            .base_zones
            .iter()
            .find(|z| {
                z.rect.y > 2 && z.action == MouseAction::SwitchSession("tg-live-1".into())
            })
            .expect("expected side panel row for tg-live-1")
            .rect;
        assert_eq!(
            hits.hit(panel_rect.x, panel_rect.y),
            Some(MouseAction::SwitchSession("tg-live-1".into()))
        );

        // Opening tasks modal isolates background zones and exposes row + Stop button.
        st.tasks_modal = Some(TasksModalState { cursor: 0 });
        term.draw(|f| render_ui(f, &st, "cli-cur", &mut hits)).unwrap();
        assert_eq!(
            hits.hit(tab_rect.x, tab_rect.y),
            Some(MouseAction::CloseModal)
        );
        let stop_zone = hits
            .modal_zones
            .iter()
            .find(|z| z.action == MouseAction::AbortSession("tg-live-1".into()))
            .expect("expected Stop button inside tasks modal");
        assert_eq!(
            hits.hit(stop_zone.rect.x, stop_zone.rect.y),
            Some(MouseAction::AbortSession("tg-live-1".into()))
        );
        let modal_switch = hits
            .modal_zones
            .iter()
            .find(|z| z.action == MouseAction::SwitchSession("tg-live-1".into()))
            .expect("expected Switch row inside tasks modal");
        assert_eq!(
            hits.hit(modal_switch.rect.x, modal_switch.rect.y),
            Some(MouseAction::SwitchSession("tg-live-1".into()))
        );

        // Session picker computes scroll offset and maps clicked rows accurately.
        st.tasks_modal = None;
        let sessions: Vec<SessionSummary> = (0..30)
            .map(|i| SessionSummary {
                id: format!("s-{i:02}"),
                title: format!("Session {i}"),
                cwd: "/tmp".into(),
                mode: SessionMode::Build,
                model: "m".into(),
                route: RouteTarget::All,
                steps: vec![],
                usage: UsageMetrics::default(),
                created_at: "2026-01-01T00:00:00Z".into(),
                updated_at: "2026-01-01T00:00:00Z".into(),
                message_count: i,
            })
            .collect();
        st.picker = Some(SessionPickerState {
            sessions,
            filter: String::new(),
            selected: 20,
        });
        term.draw(|f| render_ui(f, &st, "cli-cur", &mut hits)).unwrap();
        let s20_zone = hits
            .modal_zones
            .iter()
            .find(|z| z.action == MouseAction::SwitchSession("s-20".into()))
            .expect("selected session s-20 must be scrolled into view and clickable");
        assert_eq!(
            hits.hit(s20_zone.rect.x, s20_zone.rect.y),
            Some(MouseAction::SwitchSession("s-20".into()))
        );
    }

    #[test]
    fn active_switch_tabs_retains_visited_idle_session_for_one_click_return() {
        let mut st = TuiState::new(32_000);
        st.active_runs = vec![ActiveRunInfo {
            session_id: "tg-1".into(),
            run_id: "r1".into(),
            title: "Updater".into(),
            origin_channel: ChannelKind::Telegram,
            active_channel: ChannelKind::Telegram,
            done_steps: 1,
            total_steps: 3,
            active_step_title: None,
            active_tool: None,
            started_at: "2026-01-01T00:00:00Z".into(),
        }];
        st.record_visited_session("cli-origin", "maple", ChannelKind::Cli);
        let tabs = st.active_switch_tabs("tg-1");
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].session_id, "tg-1");
        assert!(tabs[0].is_current && tabs[0].is_running);
        assert_eq!(tabs[1].session_id, "cli-origin");
        assert!(!tabs[1].is_current && !tabs[1].is_running);
        assert!(st.should_show_active_bar("tg-1"));
    }

    #[test]
    fn disconnect_clears_transient_run_and_reconnect_snapshot_restores_notice() {
        use kaede_core::protocol::UsageMetrics;
        let mut st = TuiState::new(32_000);
        let mut current = "cli-1217-test".to_string();
        let mut open_picker = false;

        st.apply_tui_input(
            TuiInput::Server(ServerEvent::ToolStart {
                session_id: current.clone(),
                run_id: "r1".into(),
                call_id: "c1".into(),
                name: "bash".into(),
                preview: r#"{"command":"ls"}"#.into(),
            }),
            &mut current,
            &mut open_picker,
        );
        st.running = true;
        assert!(st.live_task_title.is_some());

        st.apply_tui_input(
            TuiInput::ConnectionChanged {
                connected: false,
                notice: Some("Conexión perdida".into()),
            },
            &mut current,
            &mut open_picker,
        );
        assert!(!st.connected);
        assert!(!st.running);
        assert!(st.active_tool.is_none());
        assert!(st.live_task_title.is_none());
        assert!(st.entries.iter().any(|e| e.body == "Conexión perdida"));

        st.apply_tui_input(
            TuiInput::ConnectionChanged {
                connected: true,
                notice: Some("Reconectado".into()),
            },
            &mut current,
            &mut open_picker,
        );
        assert!(st.connected);

        st.apply_tui_input(
            TuiInput::Server(ServerEvent::Snapshot {
                session: SessionSummary {
                    id: current.clone(),
                    title: "Test".into(),
                    cwd: "/tmp".into(),
                    mode: SessionMode::Build,
                    model: "m".into(),
                    route: RouteTarget::All,
                    steps: vec![],
                    usage: UsageMetrics::default(),
                    created_at: "2026-01-01T00:00:00Z".into(),
                    updated_at: "2026-01-01T00:00:00Z".into(),
                    message_count: 0,
                },
                messages: vec![],
                running: false,
                subagents: vec![],
                background_tasks: vec![],
                pending_question: None,
                active_run: None,
                active_runs: vec![],
            }),
            &mut current,
            &mut open_picker,
        );
        assert!(st.entries.iter().any(|e| e.body == "Reconectado"));
    }

    #[tokio::test]
    async fn unix_supervisor_reconnects_and_resubscribes_after_daemon_drop() {
        use kaede_core::protocol::UsageMetrics;
        use tokio::net::UnixListener;

        let dir = std::env::temp_dir().join(format!("kaede-tui-reconn-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let sock_path = dir.join("kaede.sock");
        let _ = std::fs::remove_file(&sock_path);

        let listener = UnixListener::bind(&sock_path).unwrap();
        let server_task = tokio::spawn(async move {
            let summary = SessionSummary {
                id: "cli-reconn-1".into(),
                title: "Reconn".into(),
                cwd: "/tmp".into(),
                mode: SessionMode::Build,
                model: "m".into(),
                route: RouteTarget::All,
                steps: vec![],
                usage: UsageMetrics::default(),
                created_at: "2026-01-01T00:00:00Z".into(),
                updated_at: "2026-01-01T00:00:00Z".into(),
                message_count: 0,
            };

            // First daemon connection: reply with Snapshot, then drop socket (simulate restart).
            let (s1, _) = listener.accept().await.unwrap();
            let (r1, mut w1) = s1.into_split();
            let mut l1 = BufReader::new(r1).lines();
            let first_req = l1.next_line().await.unwrap().unwrap();
            assert!(first_req.contains("create_session"));
            let snap1 = serde_json::to_string(&ServerEvent::Snapshot {
                session: summary.clone(),
                messages: vec![],
                running: true,
                subagents: vec![],
                background_tasks: vec![],
                pending_question: None,
                active_run: None,
                active_runs: vec![],
            })
            .unwrap();
            w1.write_all(format!("{snap1}\n").as_bytes()).await.unwrap();
            drop(w1);
            drop(l1);

            // Second daemon connection: must receive Subscribe for cli-reconn-1.
            let (s2, _) = listener.accept().await.unwrap();
            let (r2, mut w2) = s2.into_split();
            let mut l2 = BufReader::new(r2).lines();
            let second_req: ClientFrame =
                serde_json::from_str(&l2.next_line().await.unwrap().unwrap()).unwrap();
            match second_req {
                ClientFrame::Subscribe { session_id } => assert_eq!(session_id, "cli-reconn-1"),
                other => panic!("expected Subscribe, got {other:?}"),
            }
            let snap2 = serde_json::to_string(&ServerEvent::Snapshot {
                session: summary,
                messages: vec![],
                running: false,
                subagents: vec![],
                background_tasks: vec![],
                pending_question: None,
                active_run: None,
                active_runs: vec![],
            })
            .unwrap();
            w2.write_all(format!("{snap2}\n").as_bytes()).await.unwrap();
        });

        let mut cfg = AgentConfig::default();
        cfg.daemon.unix_socket = Some(sock_path.clone());
        let paths = KaedePaths::resolve().unwrap();
        let init_frame = ClientFrame::CreateSession {
            title: None,
            cwd: Some("/tmp".into()),
            model: None,
            channel: Some(ChannelKind::Tui),
        };
        let spec = ReconnectSpec {
            cfg,
            paths,
            ws_url: None,
            ws_token: String::new(),
            autostart: false,
            init_frame: init_frame.clone(),
        };
        let conn = DaemonTransport::connect(&spec, &init_frame, false).await.unwrap();
        let (tx_out, rx_out) = mpsc::unbounded_channel();
        let (tx_in, mut rx_in) = mpsc::unbounded_channel();
        let tracked = Arc::new(Mutex::new(String::new()));
        let sup = tokio::spawn(run_transport_supervisor(conn, spec, rx_out, tx_in, tracked));

        let mut saw_disconnected = false;
        let mut saw_reconnected = false;
        let mut saw_final_snapshot = false;
        let deadline = tokio::time::sleep(Duration::from_secs(5));
        tokio::pin!(deadline);
        while !(saw_disconnected && saw_reconnected && saw_final_snapshot) {
            tokio::select! {
                _ = &mut deadline => panic!("timed out waiting for reconnect events"),
                ev = rx_in.recv() => match ev.unwrap() {
                    TuiInput::ConnectionChanged { connected: false, .. } => saw_disconnected = true,
                    TuiInput::ConnectionChanged { connected: true, .. } => saw_reconnected = true,
                    TuiInput::Server(ServerEvent::Snapshot { running: false, .. }) if saw_reconnected => {
                        saw_final_snapshot = true;
                    }
                    _ => {}
                }
            }
        }
        drop(tx_out);
        drop(rx_in);
        let _ = sup.await;
        server_task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
