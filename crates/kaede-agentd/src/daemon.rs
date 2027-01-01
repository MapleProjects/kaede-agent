use crate::agent_guard::{
    TurnProgressMonitor, build_correction_directive, build_loop_break_message,
    build_turn_memory_gate,
};
use crate::channels::{
    clip_inline_preview, discord, extract_tool_command_preview, short_tool_name, telegram,
    whatsapp,
};
use crate::ws;
use anyhow::Context;
use async_trait::async_trait;
use chrono::{DateTime, Local, Utc};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    ActiveRunInfo, ActiveRunSnapshot, BackgroundTaskInfo, ChannelKind, ControlCommand,
    ImageAttachment, InterruptedSession, MediaDelivery, PendingQuestion, QuestionSpec,
    ServerEvent, SessionMode, SessionSummary, StepItem, StepStatus, StoredMessage, SubagentInfo,
    SubagentStatus, UsageMetrics,
};
use kaede_core::steps::{NormalizedSteps, StepCommand, TreeRenderOpts};
use kaede_core::store::{ScheduledJob, StateStore};
use kaede_llm::{
    ACTIVE_TURN_REASONING_MAX_CHARS, ApiToolCall, ApiToolFunction, CancelSignal, ChatMessage,
    CompletionRequest, CompletionResult, ContentPart, LlmClient, MessageContent,
    ModelReasoningCaps, REASONING_HISTORY_SENTINEL, StreamObserver, StreamOutcome,
    build_payload_with_reasoning_style, clip_reasoning_for_history, encode_image_attachment,
    is_reasoning_history_rejected, is_reasoning_param_error, normalize_reasoning_setting,
    normalized_reasoning_effort, reasoning_is_degenerate, types::ImageUrlRef,
};
use kaede_memory::{KaedeMemory, WorkflowSaveRequest, WriteRequest};
use kaede_tools::{
    AgentCallbacks, JobFinishedEvent, McpManager, ParallelTaskSpec, ToolExecutionContext,
    ToolPolicy, ToolRegistry, next_cron_epoch,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::{Mutex, Semaphore, broadcast, mpsc, oneshot};
use uuid::Uuid;

#[derive(Debug, Clone)]
struct SubagentDef {
    name: String,
    description: String,
    system_prompt: String,
    enable_write: bool,
    enable_mcp: bool,
    enable_subagents: bool,
}

struct SubagentRecord {
    info: SubagentInfo,
    messages: Vec<ChatMessage>,
    enable_write: bool,
    enable_mcp: bool,
    enable_subagents: bool,
    depth: usize,
    abort: Arc<AtomicBool>,
    worktree_repo: Option<PathBuf>,
    worktree_path: Option<PathBuf>,
}

/// Result of submitting a user turn to `DaemonApp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitOutcome {
    RanTurn(String),
    Steered { run_id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunPhase {
    Initializing,
    StreamingLlm,
    ExecutingTools,
}

#[derive(Debug, Clone)]
struct PendingSteerItem {
    text: String,
    images: Vec<ImageAttachment>,
    channel: ChannelKind,
    cwd_override: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct LiveRunState {
    live_text: String,
    live_reasoning: String,
    active_tool_name: Option<String>,
    active_tool_command: Option<String>,
    active_tool_started_at: Option<String>,
    recent_actions: Vec<(String, usize)>,
    tool_count: usize,
    status_title: Option<String>,
    retry_note: Option<String>,
}

fn push_capped_tail(buf: &mut String, delta: &str, max_chars: usize) {
    buf.push_str(delta);
    let count = buf.chars().count();
    if count > max_chars {
        let drop_n = count - max_chars;
        if let Some((idx, _)) = buf.char_indices().nth(drop_n) {
            buf.drain(..idx);
        }
    }
}

struct ActiveRunControl {
    run_id: String,
    origin_channel: ChannelKind,
    active_channel: std::sync::Mutex<ChannelKind>,
    started_at: String,
    phase: std::sync::Mutex<RunPhase>,
    pending_steer: std::sync::Mutex<Vec<PendingSteerItem>>,
    live: std::sync::Mutex<LiveRunState>,
    hard_abort: Arc<AtomicBool>,
    redirect_signal: CancelSignal,
    tool_yield_signal: CancelSignal,
    compacting: AtomicBool,
}

impl ActiveRunControl {
    fn new(run_id: String, origin_channel: ChannelKind, hard_abort: Arc<AtomicBool>) -> Self {
        Self {
            run_id,
            origin_channel,
            active_channel: std::sync::Mutex::new(origin_channel),
            started_at: Utc::now().to_rfc3339(),
            phase: std::sync::Mutex::new(RunPhase::Initializing),
            pending_steer: std::sync::Mutex::new(Vec::new()),
            live: std::sync::Mutex::new(LiveRunState::default()),
            hard_abort,
            redirect_signal: CancelSignal::new(),
            tool_yield_signal: CancelSignal::new(),
            compacting: AtomicBool::new(false),
        }
    }

    fn set_phase(&self, phase: RunPhase) {
        *self.phase.lock().unwrap() = phase;
    }

    fn phase(&self) -> RunPhase {
        *self.phase.lock().unwrap()
    }

    fn set_active_channel(&self, channel: ChannelKind) {
        *self.active_channel.lock().unwrap() = channel;
    }

    fn active_channel(&self) -> ChannelKind {
        *self.active_channel.lock().unwrap()
    }

    fn append_reasoning(&self, delta: &str) {
        let mut live = self.live.lock().unwrap();
        push_capped_tail(&mut live.live_reasoning, delta, 16_000);
    }

    fn append_text(&self, delta: &str) {
        let mut live = self.live.lock().unwrap();
        push_capped_tail(&mut live.live_text, delta, 32_000);
        live.status_title = None;
        live.retry_note = None;
    }

    fn set_notice(&self, title: &str, note: String) {
        let mut live = self.live.lock().unwrap();
        live.status_title = Some(title.to_string());
        live.retry_note = Some(note);
    }

    fn clear_step_buffers(&self) {
        let mut live = self.live.lock().unwrap();
        live.live_text.clear();
        live.live_reasoning.clear();
    }

    fn set_tool_start(&self, name: &str, preview: &str) {
        let cmd = extract_tool_command_preview(name, preview);
        let mut live = self.live.lock().unwrap();
        live.live_text.clear();
        live.active_tool_name = Some(name.to_string());
        live.active_tool_command = (!cmd.is_empty()).then_some(cmd);
        live.active_tool_started_at = Some(Utc::now().to_rfc3339());
        live.status_title = None;
        live.retry_note = None;
    }

    fn record_tool_result(&self, name: &str, ok: bool) {
        let short = short_tool_name(name);
        let label = if ok {
            format!("✓ {short}")
        } else {
            format!("✗ {short}")
        };
        let mut live = self.live.lock().unwrap();
        live.tool_count += 1;
        if let Some((_, c)) = live.recent_actions.iter_mut().find(|(k, _)| k == &label) {
            *c += 1;
        } else {
            live.recent_actions.push((label, 1));
        }
        live.active_tool_name = None;
        live.active_tool_command = None;
        live.active_tool_started_at = None;
    }

    fn snapshot(&self) -> ActiveRunSnapshot {
        let live = self.live.lock().unwrap();
        ActiveRunSnapshot {
            run_id: self.run_id.clone(),
            started_at: self.started_at.clone(),
            origin_channel: Some(self.origin_channel),
            active_tool_name: live.active_tool_name.clone(),
            active_tool_command: live.active_tool_command.clone(),
            active_tool_started_at: live.active_tool_started_at.clone(),
            live_text: live.live_text.clone(),
            live_reasoning: live.live_reasoning.clone(),
            recent_actions: live.recent_actions.clone(),
            tool_count: live.tool_count,
            status_title: live.status_title.clone(),
            retry_note: live.retry_note.clone(),
        }
    }

    fn enqueue_steer(&self, item: PendingSteerItem) {
        self.pending_steer.lock().unwrap().push(item);
    }

    fn has_pending_steer(&self) -> bool {
        !self.pending_steer.lock().unwrap().is_empty()
    }

    fn drain_steer(&self) -> Vec<PendingSteerItem> {
        std::mem::take(&mut *self.pending_steer.lock().unwrap())
    }
}

/// Ensures `active_runs` never leaks an entry even on early error returns.
struct ActiveRunGuard {
    app: Arc<DaemonApp>,
    session_id: String,
    run_id: String,
}

impl Drop for ActiveRunGuard {
    fn drop(&mut self) {
        let removed = {
            let mut map = self.app.active_runs.lock().unwrap();
            if map
                .get(&self.session_id)
                .is_some_and(|c| c.run_id == self.run_id)
            {
                map.remove(&self.session_id).is_some()
            } else {
                false
            }
        };
        if removed {
            self.app.emit_active_runs();
        }
    }
}

/// Per-question delivery outcome so permanently undeliverable prompts unblock
/// `ask_question` immediately instead of waiting silently for the 900s timeout.
#[derive(Debug, Default)]
struct QuestionDeliveryState {
    delivered: bool,
    failed_channels: Vec<ChannelKind>,
    fatal_error: Option<String>,
}

/// Shared central state of `kaede-agentd`.
pub struct DaemonApp {
    pub cfg: AgentConfig,
    pub paths: KaedePaths,
    pub store: StateStore,
    pub memory: Arc<KaedeMemory>,
    pub mcp: Arc<McpManager>,
    pub llm: Arc<LlmClient>,
    pub events: broadcast::Sender<ServerEvent>,
    session_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    abort_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    active_runs: Arc<std::sync::Mutex<HashMap<String, Arc<ActiveRunControl>>>>,
    /// `None` = sin tope de subagentes concurrentes (`max_concurrent_subagents = 0`).
    subagent_sem: Option<Arc<Semaphore>>,
    registry: Mutex<Option<Arc<ToolRegistry>>>,
    subagent_defs: Mutex<HashMap<String, SubagentDef>>,
    subagent_records: Mutex<HashMap<String, SubagentRecord>>,
    pending_questions: Mutex<HashMap<String, (PendingQuestion, oneshot::Sender<String>)>>,
    question_delivery: Mutex<HashMap<String, QuestionDeliveryState>>,
    /// Modelo activo global del agente. Un `/model` lo cambia para todas las
    /// sesiones y surte efecto en el siguiente request LLM, incluso a mitad de
    /// turno. Se persiste en `config.toml` (`[provider].model`).
    active_model: std::sync::RwLock<String>,
    /// Ajuste global de razonamiento (`auto`, `max`, `xhigh`, `high`, `medium`, `low`, `minimal`, `none`).
    /// `"auto"` selecciona dinámicamente el nivel más alto detectado en la API para el modelo activo.
    active_reasoning_effort: std::sync::RwLock<String>,
    /// Per-session workflow state for the current turn: whether a workflow was consulted
    /// (find/get/apply/none or preflight) and which workflow is bound to the checklist.
    workflow_turn: Mutex<HashMap<String, WorkflowTurnState>>,
}

/// One workflow materialized into the checklist, with the nodes it created.
///
/// A single turn can legitimately need several procedures at once ("unlock the
/// laptop" + "download this movie" are two different workflows), so bindings are
/// a list, not a single slot. Each binding keeps its own node ids and titles so
/// the post-task verdict and the `verify` clauses can be judged per workflow.
#[derive(Debug, Clone, Default)]
pub struct WorkflowBinding {
    pub id: String,
    pub revision: u64,
    /// Node ids created by `apply`, in workflow step order.
    pub nodes: Vec<String>,
    /// Titles of the nodes created by `apply`, in the same order. Node ids are
    /// reassigned sequentially (`t1`, `t2`, ...) whenever the checklist is replaced,
    /// so ids alone cannot tell a live binding from a stale one.
    pub titles: Vec<String>,
}

impl WorkflowBinding {
    /// How many of this binding's nodes still exist in `steps` (id AND title match).
    pub fn present_in(&self, steps: &[kaede_core::protocol::StepItem]) -> usize {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(idx, id)| {
                let want_title = self.titles.get(*idx);
                steps.iter().any(|s| {
                    s.id.as_deref() == Some(id.as_str()) && want_title.is_none_or(|t| &s.title == t)
                })
            })
            .count()
    }

    /// Count of this binding's nodes currently in `status`.
    pub fn count_in(
        &self,
        steps: &[kaede_core::protocol::StepItem],
        status: kaede_core::protocol::StepStatus,
    ) -> usize {
        self.nodes
            .iter()
            .filter(|id| {
                steps
                    .iter()
                    .any(|s| s.id.as_deref() == Some(id.as_str()) && s.status == status)
            })
            .count()
    }
}

/// Per-session workflow bookkeeping for the active turn.
#[derive(Debug, Clone, Default)]
pub struct WorkflowTurnState {
    pub consulted: bool,
    /// Every workflow materialized into the checklist this turn, in apply order.
    pub bindings: Vec<WorkflowBinding>,
    /// Candidate workflows surfaced by preflight this turn: (id, title). Used by the
    /// planning gate to tell the agent exactly which ids it can `apply`.
    pub candidates: Vec<(String, String)>,
}

impl WorkflowTurnState {
    /// Ids of every workflow in play, for rule injection and preflight exclusion.
    pub fn active_ids(&self) -> Vec<String> {
        self.bindings.iter().map(|b| b.id.clone()).collect()
    }

    /// The binding that owns `node_id`, if any.
    pub fn binding_for_node(&self, node_id: &str) -> Option<&WorkflowBinding> {
        self.bindings
            .iter()
            .find(|b| b.nodes.iter().any(|n| n == node_id))
    }

    /// Register (or refresh) a binding for a workflow applied this turn.
    pub fn bind(&mut self, binding: WorkflowBinding) {
        if let Some(existing) = self.bindings.iter_mut().find(|b| b.id == binding.id) {
            *existing = binding;
        } else {
            self.bindings.push(binding);
        }
    }

    /// Drop bindings whose nodes no longer exist in the checklist.
    pub fn drop_stale(&mut self, steps: &[kaede_core::protocol::StepItem]) {
        self.bindings.retain(|b| {
            b.nodes.is_empty() || b.present_in(steps) > 0
        });
    }
}

impl DaemonApp {
    pub async fn initialize(cfg: AgentConfig, paths: KaedePaths) -> anyhow::Result<Arc<Self>> {
        paths.ensure_dirs()?;
        let env_map = cfg.load_env_map(&paths);

        let default_cwd = std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| ".".to_string());
        let store = StateStore::open(&paths.state_db, &default_cwd, &cfg.provider.model)?;

        let qdrant_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
        let embed_key = cfg.resolve_secret(&cfg.memory.embed_api_key, &cfg.memory.embed_api_key_env, &env_map);
        let shared_embed = crate::embed_server::prepare_shared_local_embedder(&cfg).await;
        let memory = if let Some((_, ref local_emb)) = shared_embed {
            let mut m = KaedeMemory::open_with_embedder(
                cfg.memory.clone(),
                qdrant_key,
                local_emb.clone(),
            )?;
            let vault = kaede_memory::CredentialVault::open(&paths.vault_db, &paths.vault_key)?;
            m = m.with_vault(Arc::new(vault));
            Arc::new(m)
        } else {
            Arc::new(KaedeMemory::open_with_vault(
                cfg.memory.clone(),
                &paths.vault_db,
                &paths.vault_key,
                qdrant_key,
                embed_key,
            )?)
        };
        if let Some((addr, local_emb)) = shared_embed {
            crate::embed_server::spawn_embed_listener(
                addr,
                cfg.clone(),
                local_emb,
                Arc::clone(&memory),
            )
            .await;
        }
        if cfg.memory.enabled
            && let Err(err) = memory.ensure_ready().await
        {
            tracing::warn!(error = %err, "Kaede Memory backend (Qdrant) not ready at startup; native memory tools require Qdrant running");
        }

        let primary_key = cfg.resolve_secret(&cfg.provider.api_key, &cfg.provider.api_key_env, &env_map);
        let fallback_keys = cfg
            .provider
            .fallbacks
            .iter()
            .map(|fb| cfg.resolve_secret(&fb.api_key, &fb.api_key_env, &env_map))
            .collect();
        let llm = Arc::new(LlmClient::new_with_cache(
            &cfg.provider,
            primary_key,
            fallback_keys,
            cfg.cache.clone(),
            Some(paths.data_dir.join("response-cache.json")),
        )?);
        if let Ok(Some(raw_caps)) = store.get_kv(REASONING_CAPS_KV_KEY)
            && let Ok(map) =
                serde_json::from_str::<HashMap<String, ModelReasoningCaps>>(&raw_caps)
        {
            llm.load_reasoning_caps_map(map);
        }

        // El grafo de codigo es NATIVO: ya no se auto-descubre ni se arranca
        // codebase-memory-mcp. Si el usuario lo tiene configurado a mano en
        // [mcp.servers] se respeta, pero no se inyecta por nuestra cuenta.
        let effective_mcp = cfg.mcp.servers.clone();
        let mcp = Arc::new(McpManager::connect_all(&effective_mcp).await);
        let (events, _) = broadcast::channel(4096);

        let mut builtin_defs = HashMap::new();
        builtin_defs.insert(
            "self".to_string(),
            SubagentDef {
                name: "self".to_string(),
                description: "Full-capability coding subagent inheriting primary tools.".to_string(),
                system_prompt: "Execute the delegated engineering task thoroughly and return verified findings and changed files.".to_string(),
                enable_write: true,
                enable_mcp: true,
                enable_subagents: false,
            },
        );
        builtin_defs.insert(
            "research".to_string(),
            SubagentDef {
                name: "research".to_string(),
                description: "Read-only exploration subagent for codebase mapping, symbol tracing, and web research.".to_string(),
                system_prompt: "You are a read-only research subagent. Map relevant files, call paths, and evidence concisely without modifying files.".to_string(),
                enable_write: false,
                enable_mcp: true,
                enable_subagents: false,
            },
        );

        let initial_reasoning = normalize_reasoning_setting(&cfg.provider.reasoning_effort)
            .unwrap_or("auto")
            .to_string();
        let app = Arc::new(Self {
            subagent_sem: (cfg.daemon.max_concurrent_subagents > 0)
                .then(|| Arc::new(Semaphore::new(cfg.daemon.max_concurrent_subagents))),
            active_model: std::sync::RwLock::new(cfg.provider.model.clone()),
            active_reasoning_effort: std::sync::RwLock::new(initial_reasoning),
            workflow_turn: Mutex::new(HashMap::new()),
            cfg,
            paths,
            store,
            memory,
            mcp,
            llm,
            events,
            session_locks: Mutex::new(HashMap::new()),
            abort_flags: Mutex::new(HashMap::new()),
            active_runs: Arc::new(std::sync::Mutex::new(HashMap::new())),
            registry: Mutex::new(None),
            subagent_defs: Mutex::new(builtin_defs),
            subagent_records: Mutex::new(HashMap::new()),
            pending_questions: Mutex::new(HashMap::new()),
            question_delivery: Mutex::new(HashMap::new()),
        });

        let reg = Arc::new(ToolRegistry::new(
            app.cfg.clone(),
            Arc::clone(&app.memory),
            Arc::clone(&app.mcp),
            app.paths.blobs_dir.clone(),
            Some(Arc::clone(&app) as Arc<dyn AgentCallbacks>),
            app.paths.config_file.clone(),
        ));

        let (job_tx, mut job_rx) = mpsc::unbounded_channel::<JobFinishedEvent>();
        reg.jobs().set_exit_notifier(job_tx);

        // Persistencia de jobs: la salida va a fichero y los metadatos a JSON,
        // de forma que un reinicio del daemon no pierda las tareas en segundo
        // plano ni deje procesos huerfanos sin tracking.
        let jobs_dir = app.paths.blobs_dir.join("jobs");
        reg.jobs().set_jobs_dir(jobs_dir);
        let restored = reg.jobs().restore_persisted().await;
        if restored > 0 {
            tracing::info!(restored, "jobs en segundo plano re-adoptados tras reinicio");
        }

        *app.registry.lock().await = Some(reg);

        // Reactive background-job watcher: updates live UI and wakes idle root sessions.
        let watch_app = Arc::clone(&app);
        tokio::spawn(async move {
            while let Some(ev) = job_rx.recv().await {
                if let Some(ref sid) = ev.session_id {
                    let tasks = watch_app.list_background_tasks_for_session(sid).await;
                    watch_app.emit(ServerEvent::BackgroundTaskUpdated {
                        session_id: sid.clone(),
                        tasks,
                    });
                    watch_app.emit(ServerEvent::Notice {
                        session_id: sid.clone(),
                        level: if ev.exit_code == 0 { "info" } else { "warn" }.to_string(),
                        message: format!(
                            "Background job {} ('{}') exited with code {}",
                            ev.job_id, ev.command, ev.exit_code
                        ),
                    });
                    if !sid.contains(":sub:") && ev.exit_code != -9 {
                        let has_active_turn =
                            watch_app.active_runs.lock().unwrap().contains_key(sid);
                        if has_active_turn && watch_app.cfg.daemon.wait_for_background_jobs {
                            continue;
                        }
                        if !watch_app
                            .tool_registry()
                            .await
                            .jobs()
                            .try_claim_report(&ev.job_id)
                            .await
                        {
                            continue;
                        }
                        let wake_app = Arc::clone(&watch_app);
                        let sid_copy = sid.clone();
                        tokio::spawn(async move {
                            let wake_prompt = format!(
                                "[System Notification: Background job `{}` (`{}`) exited with code {}.\nTail output:\n{}\nReport relevant results concisely.]",
                                ev.job_id, ev.command, ev.exit_code, ev.output_tail
                            );
                            let _ = wake_app
                                .run_turn(&sid_copy, &wake_prompt, Vec::new(), ChannelKind::System, None)
                                .await;
                        });
                    }
                }
            }
        });

        Ok(app)
    }

    async fn tool_registry(&self) -> Arc<ToolRegistry> {
        self.registry
            .lock()
            .await
            .as_ref()
            .expect("registry initialized")
            .clone()
    }

    /// Handle al grafo nativo sin pasar por el registry async (para tareas en
    /// segundo plano que no deben bloquear el turno).
    fn tool_registry_handle(&self) -> Option<Arc<kaede_tools::CodebaseTools>> {
        // try_lock: si el registry esta ocupado, se omite el auto-indexado de
        // este turno en vez de esperar. Es best-effort.
        let guard = self.registry.try_lock().ok()?;
        guard.as_ref()?.codebase().cloned()
    }

    async fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        let mut map = self.session_locks.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn abort_flag(&self, session_id: &str) -> Arc<AtomicBool> {
        let mut map = self.abort_flags.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AtomicBool::new(false)))
            .clone()
    }

    pub async fn active_runs_count(&self) -> usize {
        let map = self.session_locks.lock().await;
        map.values().filter(|m| m.try_lock().is_err()).count()
    }

    pub async fn is_session_running(&self, session_id: &str) -> bool {
        let lock = self.session_lock(session_id).await;
        let running = lock.try_lock().is_err();
        running
    }

    pub fn emit(&self, event: ServerEvent) {
        let _ = self.events.send(event);
    }

    pub fn active_run_snapshot(&self, session_id: &str) -> Option<ActiveRunSnapshot> {
        let ctrl = self.active_runs.lock().unwrap().get(session_id).cloned();
        ctrl.map(|c| c.snapshot())
    }

    pub fn is_run_active(&self, session_id: &str, run_id: &str) -> bool {
        self.active_runs
            .lock()
            .unwrap()
            .get(session_id)
            .is_some_and(|c| c.run_id == run_id)
    }

    pub fn list_active_runs(&self) -> Vec<ActiveRunInfo> {
        let entries: Vec<(String, Arc<ActiveRunControl>)> = {
            let map = self.active_runs.lock().unwrap();
            map.iter()
                .map(|(sid, ctrl)| (sid.clone(), Arc::clone(ctrl)))
                .collect()
        };
        let mut out = Vec::with_capacity(entries.len());
        for (sid, ctrl) in entries {
            let sess = self.store.get_session(&sid).ok().flatten();
            let title = sess
                .as_ref()
                .map(|s| s.title.clone())
                .unwrap_or_else(|| sid.clone());
            let steps = sess.map(|s| s.steps).unwrap_or_default();
            let stats = kaede_core::steps::tree_stats(&steps);
            let total_steps = stats.total;
            let done_steps = stats.done;
            let active_step_title = kaede_core::steps::active_node_info(&steps).map(|info| {
                if let Some(parent) = info.parent_title {
                    format!("{parent} › {}", info.title)
                } else {
                    info.title
                }
            });
            let active_tool = ctrl.live.lock().unwrap().active_tool_name.clone();
            out.push(ActiveRunInfo {
                session_id: sid,
                run_id: ctrl.run_id.clone(),
                title,
                origin_channel: ctrl.origin_channel,
                active_channel: ctrl.active_channel(),
                done_steps,
                total_steps,
                active_step_title,
                active_tool,
                started_at: ctrl.started_at.clone(),
            });
        }
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    pub fn emit_active_runs(&self) {
        self.emit(ServerEvent::ActiveRunsUpdated {
            runs: self.list_active_runs(),
        });
    }

    /// Modelo activo global del agente (fuente de verdad para todos los turnos).
    pub fn active_model(&self) -> String {
        self.active_model
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| self.cfg.provider.model.clone())
    }

    /// Cambia el modelo activo global en caliente: aplica al siguiente request
    /// LLM de cualquier sesion (incluido el turno en curso), actualiza la
    /// columna `model` de todas las sesiones y persiste `[provider].model` en
    /// `config.toml` para que sobreviva reinicios.
    pub fn set_active_model(&self, model: &str) -> anyhow::Result<()> {
        let model = model.trim();
        if model.is_empty() {
            anyhow::bail!("model id cannot be empty");
        }
        if let Ok(mut guard) = self.active_model.write() {
            *guard = model.to_string();
        }
        self.store.update_all_sessions_model(model)?;
        let path = self.paths.config_file.clone();
        let mut disk = AgentConfig::load(&self.paths).unwrap_or_else(|_| self.cfg.clone());
        disk.provider.model = model.to_string();
        disk.save(&path)?;
        tracing::info!(model = %model, path = %path.display(), "active model switched (global, hot)");
        Ok(())
    }

    /// Ajuste global de razonamiento activo (`auto`, `max`, ..., `none`).
    pub fn active_reasoning_setting(&self) -> String {
        self.active_reasoning_effort
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "auto".to_string())
    }

    /// Cambia el ajuste global de razonamiento en caliente y lo persiste en `config.toml`.
    pub fn set_active_reasoning_effort(&self, raw: &str) -> anyhow::Result<String> {
        let Some(norm) = normalize_reasoning_setting(raw) else {
            anyhow::bail!(
                "invalid reasoning effort '{raw}'; expected auto, max, xhigh, high, medium, low, minimal, or none"
            );
        };
        if let Ok(mut guard) = self.active_reasoning_effort.write() {
            *guard = norm.to_string();
        }
        let path = self.paths.config_file.clone();
        let mut disk = AgentConfig::load(&self.paths).unwrap_or_else(|_| self.cfg.clone());
        disk.provider.reasoning_effort = norm.to_string();
        disk.save(&path)?;
        tracing::info!(reasoning_effort = %norm, path = %path.display(), "active reasoning effort switched (global, hot)");
        Ok(norm.to_string())
    }

    /// Garantiza capacidades de razonamiento detectadas para `model` (con TTL de 24 h).
    pub async fn ensure_reasoning_caps(&self, model: &str, force: bool) -> ModelReasoningCaps {
        let now = Utc::now().timestamp().max(0) as u64;
        if !force
            && let Some(cached) = self.llm.get_reasoning_caps(model)
        {
            let ttl = if cached.source == "fallback" {
                REASONING_FALLBACK_TTL_SECS
            } else {
                REASONING_CAPS_TTL_SECS
            };
            if !cached.is_stale(now, ttl) {
                return cached;
            }
        }
        let caps = self
            .llm
            .detect_reasoning_caps(model, self.cfg.provider.supports_reasoning)
            .await;
        if caps.source != "fallback" {
            let map = self.llm.export_reasoning_caps_map();
            if let Ok(raw) = serde_json::to_string(&map) {
                let _ = self.store.set_kv(REASONING_CAPS_KV_KEY, &raw);
            }
        }
        tracing::info!(
            model = %caps.model,
            supports = caps.supports_reasoning,
            style = ?caps.param_style,
            highest = ?caps.highest_effort,
            source = %caps.source,
            efforts = ?caps.supported_efforts,
            note = ?caps.note,
            "model reasoning capabilities detected"
        );
        caps
    }

    /// Esfuerzo de razonamiento efectivo (síncrono, desde caché) para `/health` y `/status`.
    pub fn current_effective_reasoning_sync(&self, model: &str) -> Option<String> {
        if !self.cfg.provider.supports_reasoning {
            return None;
        }
        let setting = self.active_reasoning_setting();
        if setting == "auto" {
            self.llm
                .get_reasoning_caps(model)
                .and_then(|c| c.highest_effort)
        } else {
            normalized_reasoning_effort(&setting).map(str::to_string)
        }
    }

    /// Resumen legible del estado global y de los modos detectados para el modelo activo.
    pub fn format_reasoning_status(&self, model: &str) -> String {
        let setting = self.active_reasoning_setting();
        let caps = self.llm.get_reasoning_caps(model);
        let eff = self
            .current_effective_reasoning_sync(model)
            .unwrap_or_else(|| "ninguno".to_string());
        let (modes, style, source, note) = match caps {
            Some(c) => (
                if c.supported_efforts.is_empty() {
                    "ninguno".to_string()
                } else {
                    c.supported_efforts.join(", ")
                },
                format!("{:?}", c.param_style).to_lowercase(),
                c.source,
                c.note.unwrap_or_default(),
            ),
            None => (
                "sin detectar".to_string(),
                "desconocido".to_string(),
                "pending".to_string(),
                String::new(),
            ),
        };
        let mut out = format!(
            "Modelo: {model}\nAjuste global: {setting}\nEsfuerzo efectivo: {eff}\nModos detectados: {modes}\nFormato API: {style} · Fuente: {source}"
        );
        if !note.is_empty() {
            out.push_str(&format!("\nNota: {note}"));
        }
        out
    }

    pub fn ensure_session(&self, session_id: &str, cwd: Option<&str>) -> anyhow::Result<SessionSummary> {
        let fallback_cwd = cwd
            .map(str::to_string)
            .or_else(|| {
                std::env::current_dir()
                    .ok()
                    .map(|p| p.display().to_string())
            })
            .unwrap_or_else(|| ".".to_string());
        let model = self.active_model();
        self.store
            .ensure_session(session_id, session_id, &fallback_cwd, &model)
    }

    /// Resolve a clean or pinned session for Telegram/WhatsApp peers without defaulting to stale `"main"`.
    pub fn resolve_peer_session(
        &self,
        channel: ChannelKind,
        peer_id: &str,
        default_setting: &str,
    ) -> anyhow::Result<String> {
        let prefix = match channel {
            ChannelKind::Telegram => "tg",
            ChannelKind::Discord => "dc",
            ChannelKind::WhatsApp => "wa",
            ChannelKind::Cli => "cli",
            _ => "s",
        };
        let idle_mins = self.cfg.daemon.fresh_session_idle_minutes as i64;
        if let Some(binding) = self.store.get_channel_binding_detail(channel, peer_id)?
            && self.store.get_session(&binding.session_id)?.is_some()
        {
            if binding.pinned || default_setting != "fresh" {
                let _ = self
                    .store
                    .set_channel_binding(channel, peer_id, &binding.session_id, binding.pinned);
                return Ok(binding.session_id);
            }
            if idle_mins > 0
                && let Ok(ts) = DateTime::parse_from_rfc3339(&binding.updated_at)
            {
                let elapsed_mins = (Utc::now() - ts.with_timezone(&Utc)).num_minutes();
                if elapsed_mins < idle_mins {
                    let _ = self.store.set_channel_binding(
                        channel,
                        peer_id,
                        &binding.session_id,
                        false,
                    );
                    return Ok(binding.session_id);
                }
            }
        }

        let fallback_cwd = std::env::current_dir()
            .ok()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ".".to_string());

        let sid = if default_setting == "fresh" || default_setting.trim().is_empty() {
            let s = self.store.create_fresh_session(
                prefix,
                None,
                &fallback_cwd,
                &self.active_model(),
            )?;
            self.emit(ServerEvent::SessionUpdated { session: s.clone() });
            s.id
        } else {
            let s = self.ensure_session(default_setting, None)?;
            s.id
        };
        self.store.set_channel_binding(channel, peer_id, &sid, false)?;
        Ok(sid)
    }

    pub async fn list_subagents_for_session(&self, parent_session_id: &str) -> Vec<SubagentInfo> {
        let guard = self.subagent_records.lock().await;
        let mut out: Vec<SubagentInfo> = guard
            .values()
            .filter(|r| r.info.parent_session_id == parent_session_id)
            .map(|r| r.info.clone())
            .collect();
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    pub async fn list_background_tasks_for_session(
        &self,
        session_id: &str,
    ) -> Vec<BackgroundTaskInfo> {
        self.tool_registry()
            .await
            .jobs()
            .list_infos(Some(session_id))
            .await
    }

    /// Espera a que terminen las tareas en segundo plano de la sesion.
    ///
    /// Devuelve `true` si habia tareas y ya terminaron, en cuyo caso el turno
    /// debe reabrirse para que el modelo lea sus salidas. Devuelve `false` si
    /// no habia nada que esperar.
    ///
    /// Mientras espera no se gastan tokens: solo se sondea el estado de los
    /// jobs y, cada `background_nudge_secs`, se emite un aviso de progreso para
    /// que el usuario sepa que el agente sigue vivo. El turno no termina hasta
    /// que el trabajo de fondo acaba, aunque tarde una hora.
    async fn await_background_jobs(
        &self,
        session_id: &str,
        run_id: &str,
        ctrl: &ActiveRunControl,
        final_text: &mut String,
    ) -> bool {
        let mut tasks = self.list_background_tasks_for_session(session_id).await;
        if tasks.iter().any(|t| t.running) {
            let max_wait = self.cfg.daemon.background_wait_max_secs;
            let nudge_every = self.cfg.daemon.background_nudge_secs;
            let started = std::time::Instant::now();
            let mut last_nudge = std::time::Instant::now();

            ctrl.set_phase(RunPhase::ExecutingTools);
            ctrl.set_notice(
                "Esperando tareas",
                format!(
                    "{} tarea(s) en segundo plano",
                    tasks.iter().filter(|t| t.running).count()
                ),
            );

            loop {
                tokio::time::sleep(Duration::from_millis(700)).await;

                // Stop waiting immediately on user abort or pending steer message.
                if ctrl.hard_abort.load(Ordering::SeqCst) || ctrl.has_pending_steer() {
                    return false;
                }

                tasks = self.list_background_tasks_for_session(session_id).await;
                let running: Vec<&BackgroundTaskInfo> =
                    tasks.iter().filter(|t| t.running).collect();
                if running.is_empty() {
                    break;
                }

                if max_wait > 0 && started.elapsed().as_secs() >= max_wait {
                    self.emit(ServerEvent::Notice {
                        session_id: session_id.to_string(),
                        level: "warn".to_string(),
                        message: format!(
                            "Se agoto la espera de {max_wait}s con {} tarea(s) aun en curso; el turno continua sin sus resultados.",
                            running.len()
                        ),
                    });
                    return false;
                }

                if nudge_every > 0 && last_nudge.elapsed().as_secs() >= nudge_every {
                    last_nudge = std::time::Instant::now();
                    let elapsed = started.elapsed().as_secs();
                    let names: Vec<String> = running
                        .iter()
                        .take(3)
                        .map(|t| {
                            let cmd: String = t.command.chars().take(40).collect();
                            cmd
                        })
                        .collect();
                    let msg = format!(
                        "Esperando {} tarea(s) en segundo plano ({elapsed}s): {}",
                        running.len(),
                        names.join(", ")
                    );
                    ctrl.set_notice("Esperando tareas", msg.clone());
                    self.emit(ServerEvent::Notice {
                        session_id: session_id.to_string(),
                        level: "info".to_string(),
                        message: msg,
                    });
                    self.emit(ServerEvent::BackgroundTaskUpdated {
                        session_id: session_id.to_string(),
                        tasks: tasks.clone(),
                    });
                }
            }
        }

        if ctrl.hard_abort.load(Ordering::SeqCst) || ctrl.has_pending_steer() {
            return false;
        }

        let finished = self
            .tool_registry()
            .await
            .jobs()
            .collect_unreported_finished(session_id)
            .await;
        if finished.is_empty() {
            return false;
        }

        let mut report = String::from(
            "[Tareas en segundo plano terminadas. Procesa estos resultados antes de responder.]\n",
        );
        for (job_id, command, code, tail) in finished.iter().take(8) {
            let cmd: String = command.chars().take(120).collect();
            report.push_str(&format!("\n- job `{job_id}` (`{cmd}`) exit={code}\n"));
            if !tail.trim().is_empty() {
                report.push_str(tail);
                report.push('\n');
            }
        }

        // Preserve prior partial text as a step message before resuming the turn.
        if !final_text.trim().is_empty() {
            let route = self
                .store
                .get_session(session_id)
                .ok()
                .flatten()
                .map(|s| s.route)
                .unwrap_or(kaede_core::protocol::RouteTarget::All);
            ctrl.clear_step_buffers();
            self.emit(ServerEvent::StepMessage {
                session_id: session_id.to_string(),
                run_id: run_id.to_string(),
                source_channel: ctrl.active_channel(),
                route,
                text: final_text.clone(),
                interim: false,
            });
        }

        let _ = self.store.append_message(
            session_id,
            "user",
            &report,
            "",
            &[],
            None,
            None,
            &[],
            None,
            ChannelKind::System,
        );
        final_text.clear();
        true
    }

    pub async fn kill_background_job(
        &self,
        session_id: &str,
        job_id: &str,
    ) -> anyhow::Result<String> {
        let msg = self.tool_registry().await.jobs().kill(job_id).await?;
        let tasks = self.list_background_tasks_for_session(session_id).await;
        self.emit(ServerEvent::BackgroundTaskUpdated {
            session_id: session_id.to_string(),
            tasks,
        });
        Ok(msg)
    }

    pub async fn get_pending_question(&self, session_id: &str) -> Option<PendingQuestion> {
        let guard = self.pending_questions.lock().await;
        guard
            .values()
            .find(|(q, _)| q.session_id == session_id)
            .map(|(q, _)| q.clone())
    }

    pub async fn mark_question_delivered(&self, question_id: &str) {
        let mut guard = self.question_delivery.lock().await;
        if let Some(st) = guard.get_mut(question_id) {
            st.delivered = true;
        }
    }

    pub async fn report_question_delivery_failure(
        &self,
        session_id: &str,
        question_id: &str,
        channel: ChannelKind,
        error: &str,
    ) {
        tracing::error!(
            session_id,
            question_id,
            channel = %channel,
            error = %error,
            "ask_question delivery failed"
        );
        self.emit(ServerEvent::Notice {
            session_id: session_id.to_string(),
            level: "warn".to_string(),
            message: format!("No se pudo entregar la pregunta por {channel}: {error}"),
        });

        let origin_channel = self
            .active_runs
            .lock()
            .unwrap()
            .get(session_id)
            .map(|c| c.origin_channel);

        let should_cancel = {
            let mut guard = self.question_delivery.lock().await;
            let Some(st) = guard.get_mut(question_id) else {
                return;
            };
            if !st.failed_channels.contains(&channel) {
                st.failed_channels.push(channel);
            }
            if st.delivered {
                false
            } else {
                let other_bound_exists = [
                    ChannelKind::Telegram,
                    ChannelKind::Discord,
                    ChannelKind::WhatsApp,
                ]
                .into_iter()
                .filter(|c| *c != channel && !st.failed_channels.contains(c))
                .any(|c| !crate::channels::resolve_bound_peers(self, c, session_id).is_empty());

                if !other_bound_exists && origin_channel == Some(channel) {
                    st.fatal_error = Some(format!(
                        "ask_question could not be delivered on {channel}: {error}"
                    ));
                    true
                } else {
                    false
                }
            }
        };

        if should_cancel {
            // Dropping `tx` wakes `ask_question` immediately so it returns the real error.
            let _ = self.pending_questions.lock().await.remove(question_id);
        }
    }

    pub async fn resolve_question(
        &self,
        session_id: &str,
        question_id: &str,
        answers: Vec<Vec<usize>>,
        custom_text: Option<String>,
    ) -> anyhow::Result<String> {
        let removed = self.pending_questions.lock().await.remove(question_id);
        let Some((pq, tx)) = removed else {
            anyhow::bail!("no active pending question with id '{question_id}'");
        };
        if pq.session_id != session_id {
            anyhow::bail!("question '{question_id}' belongs to session '{}'", pq.session_id);
        }
        self.question_delivery.lock().await.remove(question_id);
        let formatted = format_question_answers(&pq.questions, &answers, custom_text.as_deref());
        let _ = tx.send(formatted.clone());
        self.emit(ServerEvent::QuestionResolved {
            session_id: session_id.to_string(),
            question_id: question_id.to_string(),
            answer_summary: formatted.clone(),
        });
        Ok(formatted)
    }

    /// Execute a hot session control command from TUI, CLI, Telegram, or WhatsApp.
    pub async fn handle_command(
        self: &Arc<Self>,
        session_id: &str,
        command: ControlCommand,
        channel: ChannelKind,
    ) -> anyhow::Result<String> {
        match command {
            ControlCommand::SwitchSession { session_id: target } => {
                let s = self.ensure_session(&target, None)?;
                Ok(format!("Switched to session '{}' (cwd={})", s.id, s.cwd))
            }
            ControlCommand::NewSession { session_id: new_id, cwd } => {
                let prefix = match channel {
                    ChannelKind::Telegram => "tg",
                    ChannelKind::Discord => "dc",
                    ChannelKind::WhatsApp => "wa",
                    ChannelKind::Cli | ChannelKind::Tui => "cli",
                    _ => "s",
                };
                let fallback_cwd = cwd.unwrap_or_else(|| {
                    self.store
                        .get_session(session_id)
                        .ok()
                        .flatten()
                        .map(|s| s.cwd)
                        .or_else(|| std::env::current_dir().ok().map(|p| p.display().to_string()))
                        .unwrap_or_else(|| ".".to_string())
                });
                let s = if let Some(explicit_id) = new_id {
                    self.ensure_session(&explicit_id, Some(&fallback_cwd))?
                } else {
                    self.store.create_fresh_session(
                        prefix,
                        None,
                        &fallback_cwd,
                        &self.active_model(),
                    )?
                };
                self.emit(ServerEvent::SessionUpdated { session: s.clone() });
                Ok(format!("Created session '{}' (cwd={})", s.id, s.cwd))
            }
            ControlCommand::Rewind { turns } => {
                let _ = self.ensure_session(session_id, None)?;
                let (removed, preview) = self.store.rewind_session(session_id, turns)?;
                let s = self.ensure_session(session_id, None)?;
                let msgs = self.store.get_messages(session_id, Some(80))?;
                let subagents = self.list_subagents_for_session(session_id).await;
                let background_tasks = self.list_background_tasks_for_session(session_id).await;
                let pending_question = self.get_pending_question(session_id).await;
                self.emit(ServerEvent::Snapshot {
                    session: s,
                    messages: msgs,
                    running: self.is_session_running(session_id).await,
                    subagents,
                    background_tasks,
                    pending_question,
                    active_run: self.active_run_snapshot(session_id),
                    active_runs: self.list_active_runs(),
                });
                let tail = preview
                    .map(|p| format!(" (rolled back to \"{p}\")"))
                    .unwrap_or_default();
                Ok(format!("Rewound {removed} message(s){tail}"))
            }
            ControlCommand::SetRoute { route } => {
                let _ = self.ensure_session(session_id, None)?;
                self.store.update_session_route(session_id, &route)?;
                if let Some(s) = self.store.get_session(session_id)? {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                Ok(format!("Updated live route on '{session_id}' via {channel}"))
            }
            ControlCommand::SetCwd { cwd } => {
                let p = PathBuf::from(&cwd);
                if !p.is_dir() {
                    anyhow::bail!("directory does not exist: {cwd}");
                }
                let _ = self.ensure_session(session_id, None)?;
                self.store.update_session_cwd(session_id, &cwd)?;
                if let Some(s) = self.store.get_session(session_id)? {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                Ok(format!("Working directory set to {cwd}"))
            }
            ControlCommand::SetModel { model } => {
                // El modelo es global: un solo cambio afecta a todas las sesiones
                // y al turno en curso (se lee en cada request LLM).
                self.set_active_model(&model)?;
                let caps = self.ensure_reasoning_caps(&model, false).await;
                for s in self.store.list_sessions().unwrap_or_default() {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                let eff_note = caps
                    .highest_effort
                    .as_deref()
                    .map(|h| format!(", reasoning ceiling: {h}"))
                    .unwrap_or_default();
                Ok(format!(
                    "Active model set to {model} (global{eff_note}, setting={})",
                    self.active_reasoning_setting()
                ))
            }
            ControlCommand::SetReasoning { effort } => {
                let model = self.active_model();
                match effort.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    None | Some("status") | Some("show") => {
                        let _ = self.ensure_reasoning_caps(&model, false).await;
                        Ok(self.format_reasoning_status(&model))
                    }
                    Some("detect") | Some("refresh") | Some("probe") => {
                        let _ = self.ensure_reasoning_caps(&model, true).await;
                        Ok(self.format_reasoning_status(&model))
                    }
                    Some(raw) => {
                        let setting = self.set_active_reasoning_effort(raw)?;
                        let caps = self.ensure_reasoning_caps(&model, false).await;
                        let eff = if setting == "auto" {
                            caps.highest_effort.clone().unwrap_or_else(|| "ninguno".into())
                        } else {
                            setting.clone()
                        };
                        self.emit(ServerEvent::Notice {
                            session_id: String::new(),
                            level: "info".to_string(),
                            message: format!(
                                "Reasoning global cambiado a {setting} (efectivo en {model}: {eff})"
                            ),
                        });
                        Ok(self.format_reasoning_status(&model))
                    }
                }
            }
            ControlCommand::SetMode { mode } => {
                let _ = self.ensure_session(session_id, None)?;
                self.store.update_session_mode(session_id, mode)?;
                if let Some(s) = self.store.get_session(session_id)? {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                Ok(format!("Mode set to {}", mode.as_str()))
            }
            ControlCommand::RenameSession { title } => {
                let _ = self.ensure_session(session_id, None)?;
                self.store.update_session_title(session_id, &title)?;
                if let Some(s) = self.store.get_session(session_id)? {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                Ok(format!("Session renamed to '{title}'"))
            }
            ControlCommand::BindChannel { channel: ch, peer_id } => {
                self.store.set_channel_binding(ch, &peer_id, session_id, true)?;
                Ok(format!("Bound {ch}:{peer_id} to session '{session_id}'"))
            }
            ControlCommand::UnbindChannel { channel: ch, peer_id } => {
                self.store.remove_channel_binding(ch, &peer_id)?;
                Ok(format!("Unbound {ch}:{peer_id}"))
            }
            ControlCommand::AnswerQuestion {
                question_id,
                answers,
                custom_text,
            } => {
                self.resolve_question(session_id, &question_id, answers, custom_text)
                    .await
            }
            ControlCommand::Abort => {
                let flag = self.abort_flag(session_id).await;
                flag.store(true, Ordering::SeqCst);
                if let Some(ctrl) = self.active_runs.lock().unwrap().get(session_id).cloned() {
                    ctrl.hard_abort.store(true, Ordering::SeqCst);
                    ctrl.redirect_signal.trigger();
                    ctrl.tool_yield_signal.trigger();
                }
                self.emit(ServerEvent::Notice {
                    session_id: session_id.to_string(),
                    level: "warn".to_string(),
                    message: format!("Abort requested from {channel}"),
                });
                Ok("Abort signal sent".to_string())
            }
            ControlCommand::Compact => {
                let count = self.compact_session(session_id).await?;
                Ok(format!("Compacted {count} older messages"))
            }
            ControlCommand::McpList => Ok(self.mcp.render_status().await),
            ControlCommand::McpAdd {
                name,
                command,
                args,
                env,
                deferred,
                timeout_secs,
                persist,
            } => {
                let mut cfg = kaede_core::config::McpServerConfig {
                    command,
                    args,
                    env,
                    deferred: deferred.unwrap_or(true),
                    timeout_secs: timeout_secs.unwrap_or(120),
                    cwd: None,
                    disabled: false,
                };
                if cfg.timeout_secs == 0 {
                    cfg.timeout_secs = 120;
                }
                let tools = self.mcp.add_server(&name, cfg.clone()).await?;
                let mut msg = format!(
                    "MCP server '{name}' hotplugged with {tools} tool(s); available on the next turn."
                );
                if persist {
                    self.persist_mcp_server(&name, Some(cfg)).await?;
                    msg.push_str(" Persisted to config.toml.");
                }
                self.emit(ServerEvent::Notice {
                    session_id: session_id.to_string(),
                    level: "info".to_string(),
                    message: msg.clone(),
                });
                Ok(msg)
            }
            ControlCommand::McpRemove { name, persist } => {
                let removed = self.mcp.remove_server(&name).await;
                let mut msg = if removed {
                    format!("MCP server '{name}' removed; its tools are gone from the next turn.")
                } else {
                    format!("No MCP server named '{name}'.")
                };
                if persist {
                    self.persist_mcp_server(&name, None).await?;
                    msg.push_str(" Removed from config.toml.");
                }
                Ok(msg)
            }
            ControlCommand::McpReload { name } => {
                if name.trim().is_empty() {
                    Ok(self.mcp.reload_all(None).await?)
                } else {
                    let n = self.mcp.reload_server(&name).await?;
                    Ok(format!("MCP server '{name}' reconnected with {n} tool(s)."))
                }
            }
            ControlCommand::CodebaseIndex { path } => {
                let target = path.unwrap_or_else(|| {
                    self.store
                        .get_session(session_id)
                        .ok()
                        .flatten()
                        .map(|s| s.cwd)
                        .unwrap_or_else(|| ".".to_string())
                });
                if !is_safe_auto_index_repo(Path::new(&target)) {
                    anyhow::bail!(
                        "refusing to index '{target}': not a project root (no .git/Cargo.toml/package.json/pyproject.toml/go.mod marker). Pass an explicit project path."
                    );
                }
                let args = serde_json::json!({ "repo_path": target });
                let out = match self
                    .mcp
                    .call_direct(kaede_tools::mcp::CODEBASE_SERVER_NAME, "index_repository", args.clone())
                    .await
                {
                    Ok(text) => text,
                    Err(err) => {
                        let http = kaede_tools::codebase_call_http("index_repository", args).await;
                        match http {
                            Ok(text) => text,
                            Err(http_err) => format!(
                                "Indexing failed.\nMCP: {err}\nHTTP: {http_err}\n\n{}",
                                kaede_tools::codebase::recovery_hint()
                            ),
                        }
                    }
                };
                Ok(out)
            }
            ControlCommand::ScheduleList { all } => {
                let jobs = if all {
                    self.store.list_schedules()?
                } else {
                    self.store.list_active_schedules()?
                };
                if jobs.is_empty() {
                    return Ok(if all {
                        "No hay tareas programadas registradas.".to_string()
                    } else {
                        "No hay tareas programadas activas.".to_string()
                    });
                }
                let now = Utc::now().timestamp();
                let mut out = String::new();
                for job in &jobs {
                    let when = if job.state == kaede_core::store::ScheduleState::Running {
                        "en ejecución".to_string()
                    } else {
                        let delta = job.next_run_epoch - now;
                        if delta <= 0 {
                            format!("vencida hace {}", format_late_duration(-delta))
                        } else {
                            format!("en {}", format_late_duration(delta))
                        }
                    };
                    let cadence = if let Some(ref expr) = job.cron_expr {
                        format!("cron `{expr}`")
                    } else if let Some(iv) = job.interval_secs {
                        format!("cada {}", format_late_duration(iv))
                    } else {
                        "una vez".to_string()
                    };
                    out.push_str(&format!(
                        "{} `{}` · {} · {} · {}\n   sesión: {}\n   {}\n",
                        job.state.symbol(),
                        job.id,
                        job.state.as_str(),
                        cadence,
                        when,
                        job.session_id,
                        clip_error(&job.prompt)
                    ));
                    if let Some(ref err) = job.last_error {
                        out.push_str(&format!(
                            "   último error (intento {}): {}\n",
                            job.attempts,
                            clip_error(err)
                        ));
                    }
                    if job.runs > 0
                        && let Some(ref res) = job.last_result
                    {
                        out.push_str(&format!("   último resultado: {}\n", clip_error(res)));
                    }
                }
                Ok(out.trim_end().to_string())
            }
            ControlCommand::ScheduleCancel { id } => {
                if self.store.cancel_schedule(&id)? {
                    self.emit_schedules_updated();
                    Ok(format!("Tarea programada `{id}` cancelada."))
                } else {
                    Ok(format!(
                        "No hay ninguna tarea activa con id `{id}` (puede que ya terminó o nunca existió)."
                    ))
                }
            }
        }
    }

    /// Self-healing wrapper around tool execution.
    ///
    /// - MCP transport failures trigger a hotplug reconnect of the owning server and one retry.
    /// - Codebase graph tools auto-index the workspace when the project is unknown.
    async fn recover_tool_failure(
        &self,
        tool_name: &str,
        raw_args: &str,
        first: kaede_tools::ToolOutput,
        ctx: &ToolExecutionContext,
        registry: &Arc<ToolRegistry>,
    ) -> kaede_tools::ToolOutput {
        if first.ok {
            return first;
        }
        let lower = first.text.to_lowercase();
        let transport_dead = lower.contains("closed stdout")
            || lower.contains("not connected")
            || lower.contains("mcp timeout")
            || lower.contains("failed to write mcp request")
            || lower.contains("unknown mcp server")
            || lower.contains("response channel dropped");
        if transport_dead && self.cfg.mcp.auto_reconnect {
            let server = self
                .mcp
                .statuses()
                .await
                .into_iter()
                .find(|st| {
                    tool_name.starts_with(&format!("{}__", st.name.replace('-', "_")))
                        || (st.name == kaede_tools::mcp::CODEBASE_SERVER_NAME
                            && kaede_tools::is_codebase_tool(tool_name))
                })
                .map(|st| st.name);
            if let Some(server) = server {
                tracing::warn!(server = %server, tool = %tool_name, "MCP transport failure; hotplug reconnect + retry");
                if self.mcp.reload_server(&server).await.is_ok() {
                    let retry = registry.execute(tool_name, raw_args, ctx).await;
                    if retry.ok {
                        return retry;
                    }
                }
            }
        }

        // Auto-indexado NATIVO. Dos casos distintos:
        //
        // a) El proyecto del cwd no esta indexado -> se indexa el cwd.
        // b) El agente consulta OTRO proyecto (pasa `project` o una ruta) que
        //    no esta indexado -> se indexa ESE, no el cwd. Sin esto, consultar
        //    un repo complementario obligaba a indexarlo a mano.
        //
        // La deteccion es por subcadena normalizada (sin acentos) porque los
        // mensajes de error llevan tildes y comparar literal fallaba en
        // silencio: el auto-indexado nunca se disparaba.
        if self.cfg.mcp.auto_index
            && kaede_tools::is_native_codebase_tool(tool_name)
            && tool_name != "index_repository"
            && is_codebase_missing_project_error(&lower)
        {
            if let Some(cb) = registry.codebase() {
                // Objetivo: la ruta/proyecto que pidio el agente (subiendo hasta la raiz del repo), o el cwd.
                let raw_target = auto_index_target(raw_args, &ctx.cwd);
                let target = resolve_auto_index_root(&raw_target);
                if is_safe_auto_index_repo(&target) {
                    let repo = target.display().to_string();
                    tracing::info!(repo = %repo, tool = %tool_name, "grafo nativo: proyecto ausente, indexando");
                    let args = serde_json::json!({ "path": repo });
                    if let Ok(report) = cb.call("index_repository", &args, &ctx.cwd).await {
                        tracing::info!(
                            report = %report.lines().next().unwrap_or(""),
                            "auto-index completado"
                        );
                        // Reintento unico con el proyecto ya indexado.
                        let retry = registry.execute(tool_name, raw_args, ctx).await;
                        if retry.ok {
                            return retry;
                        }
                    }
                }
            }
        }
        first
    }

    /// Persist (or delete) one MCP server entry in `config.toml` without touching the rest of the file.
    async fn persist_mcp_server(
        &self,
        name: &str,
        cfg: Option<kaede_core::config::McpServerConfig>,
    ) -> anyhow::Result<()> {
        let path = self.paths.config_file.clone();
        let mut disk = AgentConfig::load(&self.paths).unwrap_or_else(|_| self.cfg.clone());
        match cfg {
            Some(c) => {
                disk.mcp.servers.insert(name.to_string(), c);
            }
            None => {
                disk.mcp.servers.remove(name);
            }
        }
        disk.save(&path)?;
        tracing::info!(server = %name, path = %path.display(), "MCP config persisted");
        Ok(())
    }

    /// Watch `config.toml` and hotplug MCP servers when the `[mcp.servers]` table changes.
    pub async fn watch_mcp_config(self: &Arc<Self>) {
        if !self.cfg.mcp.hotplug {
            tracing::info!("MCP config hotplug disabled");
            return;
        }
        let interval = Duration::from_secs(self.cfg.mcp.watch_interval_secs.max(1));
        let path = self.paths.config_file.clone();
        let mut last_stamp = file_stamp(&path);
        loop {
            tokio::time::sleep(interval).await;
            let stamp = file_stamp(&path);
            if stamp == last_stamp {
                continue;
            }
            last_stamp = stamp;
            let Ok(disk) = AgentConfig::load(&self.paths) else {
                tracing::warn!("config.toml changed but failed to parse; keeping current MCP set");
                continue;
            };
            // Modelo global: si alguien edita `[provider].model` en config.toml
            // (o lo persiste el propio daemon), se aplica en caliente.
            let disk_model = disk.provider.model.trim().to_string();
            if !disk_model.is_empty() && disk_model != self.active_model() {
                if let Ok(mut guard) = self.active_model.write() {
                    *guard = disk_model.clone();
                }
                let _ = self.store.update_all_sessions_model(&disk_model);
                tracing::info!(model = %disk_model, "active model hot-reloaded from config.toml");
                self.emit(ServerEvent::Notice {
                    session_id: String::new(),
                    level: "info".to_string(),
                    message: format!("Modelo activo cambiado a {disk_model} (global)"),
                });
                for s in self.store.list_sessions().unwrap_or_default() {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                let _ = self.ensure_reasoning_caps(&disk_model, false).await;
            }
            // Esfuerzo de razonamiento global: también se recarga en caliente.
            if let Some(disk_effort) = normalize_reasoning_setting(&disk.provider.reasoning_effort)
                && disk_effort != self.active_reasoning_setting()
            {
                if let Ok(mut guard) = self.active_reasoning_effort.write() {
                    *guard = disk_effort.to_string();
                }
                let cur_model = self.active_model();
                let eff = self
                    .current_effective_reasoning_sync(&cur_model)
                    .unwrap_or_else(|| "ninguno".to_string());
                tracing::info!(
                    reasoning_effort = %disk_effort,
                    effective = %eff,
                    model = %cur_model,
                    "active reasoning effort hot-reloaded from config.toml"
                );
                self.emit(ServerEvent::Notice {
                    session_id: String::new(),
                    level: "info".to_string(),
                    message: format!("Reasoning global cambiado a {disk_effort} (efectivo: {eff})"),
                });
            }
            match self.mcp.sync_with_config(&disk.mcp.servers).await {
                Ok(changes) if !changes.is_empty() => {
                    let summary = changes.join(", ");
                    tracing::info!(changes = %summary, "MCP hotplug applied from config.toml");
                    self.emit(ServerEvent::Notice {
                        session_id: String::new(),
                        level: "info".to_string(),
                        message: format!("MCP hotplug: {summary}"),
                    });
                }
                Ok(_) => {}
                Err(err) => tracing::warn!(error = %err, "MCP hotplug sync failed"),
            }
        }
    }

    /// Answer an out-of-band `/btw` question using a read-only snapshot without mutating history.
    pub async fn run_btw(&self, session_id: &str, question: &str) -> anyhow::Result<String> {
        let _session = self.ensure_session(session_id, None)?;
        let history = self.store.get_messages(session_id, Some(24))?;
        let sys = format!(
            "{}\n\n[Side Question (/btw): answer concisely using existing conversation context without editing files or calling tools.]",
            self.cfg.effective_system_prompt()
        );
        let mut api_msgs = self.build_api_messages(&sys, &history);
        api_msgs.push(ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(question.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
        let res = self
            .llm
            .complete_text(&self.active_model(), api_msgs, 0.2, 2048)
            .await?;
        let answer = res.content.trim().to_string();
        self.emit(ServerEvent::BtwReply {
            session_id: session_id.to_string(),
            question: question.to_string(),
            answer: answer.clone(),
        });
        Ok(answer)
    }

    async fn has_active_subagents(&self, parent_session_id: &str) -> bool {
        let guard = self.subagent_records.lock().await;
        guard.values().any(|r| {
            r.info.parent_session_id == parent_session_id
                && matches!(r.info.status, SubagentStatus::Running)
        })
    }

    /// Submit a user prompt from any surface: interrupts/steers an active turn immediately when busy.
    pub async fn submit_user_message(
        self: &Arc<Self>,
        session_id: &str,
        user_text: &str,
        images: Vec<ImageAttachment>,
        channel: ChannelKind,
        cwd_override: Option<String>,
    ) -> anyhow::Result<SubmitOutcome> {
        let active = {
            let runs = self.active_runs.lock().unwrap();
            runs.get(session_id)
                .filter(|c| !c.hard_abort.load(Ordering::SeqCst))
                .map(|c| {
                    c.enqueue_steer(PendingSteerItem {
                        text: user_text.to_string(),
                        images: images.clone(),
                        channel,
                        cwd_override: cwd_override.clone(),
                    });
                    Arc::clone(c)
                })
        };

        if let Some(ctrl) = active {
            let active_subs = self.has_active_subagents(session_id).await;
            let is_compacting = ctrl.compacting.load(Ordering::SeqCst);
            if !active_subs && !is_compacting {
                match ctrl.phase() {
                    RunPhase::Initializing | RunPhase::StreamingLlm => {
                        ctrl.redirect_signal.trigger();
                    }
                    RunPhase::ExecutingTools => {
                        ctrl.tool_yield_signal.trigger();
                    }
                }
            }
            let notice_msg = if active_subs || is_compacting {
                format!("Recibido ({channel}): se entregará en el siguiente paso sin cancelar subagentes.")
            } else {
                format!("Recibido ({channel}): redirigiendo turno en curso...")
            };
            ctrl.set_notice("Mensaje recibido", notice_msg.clone());
            self.emit(ServerEvent::Notice {
                session_id: session_id.to_string(),
                level: "info".to_string(),
                message: notice_msg,
            });
            return Ok(SubmitOutcome::Steered {
                run_id: ctrl.run_id.clone(),
            });
        }

        let res = self
            .run_turn(session_id, user_text, images, channel, cwd_override)
            .await?;
        Ok(SubmitOutcome::RanTurn(res))
    }

    /// Persist steered mid-turn user message(s) into history while keeping strict role alternation.
    async fn inject_steer_batch(
        &self,
        session_id: &str,
        run_id: &str,
        ctrl: &ActiveRunControl,
        partial_assistant: Option<&CompletionResult>,
        items: Vec<PendingSteerItem>,
        seen_tool_calls: &mut HashSet<String>,
    ) -> anyhow::Result<ChannelKind> {
        let steer_channel = items.last().map(|i| i.channel).unwrap_or(ChannelKind::Cli);
        let mut combined_parts = Vec::new();
        let mut combined_images = Vec::new();
        for item in items {
            if let Some(ref cwd) = item.cwd_override
                && PathBuf::from(cwd).is_dir()
            {
                let _ = self.store.update_session_cwd(session_id, cwd);
            }
            if !item.text.trim().is_empty() {
                combined_parts.push(item.text.trim().to_string());
            }
            combined_images.extend(item.images);
        }
        let mut combined_text = combined_parts.join("\n\n[Mensaje adicional]\n");
        if combined_text.is_empty() && !combined_images.is_empty() {
            combined_text = "Inspecciona la imagen adjunta.".to_string();
        }

        let last_role = self
            .store
            .get_messages(session_id, Some(1))?
            .pop()
            .map(|m| m.role);
        let partial_visible = partial_assistant
            .map(|p| p.content.trim())
            .filter(|s| !s.is_empty());

        match last_role.as_deref() {
            Some("user") => {
                // Keep strict alternation cleanly; never replay raw chain-of-thought.
                let placeholder = partial_visible
                    .unwrap_or("[Respuesta interrumpida por nuevo mensaje del usuario]");
                self.store.append_message(
                    session_id,
                    "assistant",
                    placeholder,
                    "",
                    &[],
                    None,
                    None,
                    &[],
                    None,
                    steer_channel,
                )?;
            }
            Some("tool") => {
                if let Some(vis) = partial_visible {
                    self.store.append_message(
                        session_id,
                        "assistant",
                        vis,
                        "",
                        &[],
                        None,
                        None,
                        &[],
                        None,
                        steer_channel,
                    )?;
                }
            }
            _ => {}
        }

        let project = self
            .store
            .get_session(session_id)
            .ok()
            .flatten()
            .and_then(|s| project_id_for_cwd(&s.cwd));
        let active_workflows: Vec<String> = {
            let st = self.workflow_turn.lock().await;
            st.get(session_id)
                .map(|s| s.active_ids())
                .unwrap_or_default()
        };
        let preflight = self
            .memory
            .preflight_with_workflows("user", &combined_text, project.as_deref(), &active_workflows)
            .await;
        let vault_hint = self.memory.vault_category_summary();
        let mut preflight_ctx = build_turn_memory_gate(
            &combined_text,
            preflight.as_ref(),
            vault_hint.as_deref(),
            !matches!(steer_channel, ChannelKind::System | ChannelKind::Subagent),
            self.cfg.memory.enabled,
        );
        if let Ok(Some(sess_now)) = self.store.get_session(session_id)
            && let Some(guard_note) = format_active_plan_guard(&sess_now.steps, true)
        {
            match &mut preflight_ctx {
                Some(ctx) => {
                    ctx.push('\n');
                    ctx.push_str(&guard_note);
                }
                None => preflight_ctx = Some(guard_note),
            }
        }
        // Several corrections can arrive back to back while the user remembers
        // extra points. They are already merged into one message above, so the
        // directive is built once for the whole batch: one checklist edit, no
        // extra turn per fragment.
        if let Ok(Some(sess_now)) = self.store.get_session(session_id)
            && let Some(correction) = build_correction_directive(
                &combined_text,
                kaede_core::steps::has_open_non_memory_nodes(&sess_now.steps),
            )
        {
            match &mut preflight_ctx {
                Some(ctx) => {
                    ctx.push('\n');
                    ctx.push_str(&correction);
                }
                None => preflight_ctx = Some(correction),
            }
        }
        if let Some(ref pf) = preflight {
            self.emit(ServerEvent::MemoryPreflight {
                session_id: session_id.to_string(),
                run_id: run_id.to_string(),
                top_score: pf.top_score,
                entities: pf.entities.clone(),
                injected_chars: pf.block.len(),
            });
        }

        self.store.append_message(
            session_id,
            "user",
            &combined_text,
            "",
            &[],
            None,
            None,
            &combined_images,
            preflight_ctx.as_deref(),
            steer_channel,
        )?;
        seen_tool_calls.clear();
        ctrl.redirect_signal.reset();
        ctrl.tool_yield_signal.reset();
        ctrl.set_active_channel(steer_channel);
        ctrl.clear_step_buffers();
        ctrl.set_notice("Redirigiendo", clip_inline_preview(&combined_text, 100));

        self.emit(ServerEvent::TurnRedirected {
            session_id: session_id.to_string(),
            run_id: run_id.to_string(),
            channel: steer_channel,
            user_text: combined_text,
            timestamp: Utc::now().to_rfc3339(),
            images: combined_images,
        });
        self.emit_active_runs();

        Ok(steer_channel)
    }

    /// Indexa el repo del cwd en segundo plano si aun no esta en el grafo.
    ///
    /// No bloquea el turno ni gasta una tool call: se lanza y se olvida. Si el
    /// agente nunca toca el grafo, el coste es un recorrido de directorios que
    /// termina en milisegundos porque el indexado es incremental.
    fn spawn_auto_index_if_needed(&self, cwd: &str) {
        if !self.cfg.mcp.auto_index {
            return;
        }
        let raw_path = PathBuf::from(cwd);
        let path = resolve_auto_index_root(&raw_path);
        if !is_safe_auto_index_repo(&path) {
            return;
        }
        let Some(cb) = self.tool_registry_handle() else {
            return;
        };
        let root_owned = path.display().to_string();
        tokio::spawn(async move {
            let args = serde_json::json!({ "path": root_owned });
            match cb.call("index_repository", &args, Path::new(&root_owned)).await {
                Ok(report) => {
                    let first = report.lines().next().unwrap_or("").to_string();
                    tracing::debug!(report = %first, "auto-index de sesion completado");
                }
                Err(err) => {
                    tracing::debug!(error = %err, "auto-index de sesion omitido");
                }
            }
        });
    }

    /// Handle a user turn from any surface, streaming real-time events to all subscribers.
    pub async fn run_turn(
        self: &Arc<Self>,
        session_id: &str,
        user_text: &str,
        images: Vec<ImageAttachment>,
        channel: ChannelKind,
        cwd_override: Option<String>,
    ) -> anyhow::Result<String> {
        let lock = self.session_lock(session_id).await;
        let _guard = lock.lock().await;

        let abort = self.abort_flag(session_id).await;
        abort.store(false, Ordering::SeqCst);

        let mut session = self.ensure_session(session_id, cwd_override.as_deref())?;
        if !matches!(channel, ChannelKind::System | ChannelKind::Subagent)
            && !user_text.trim().is_empty()
            && session.title.ends_with(&format!("({})", session.id))
            && let Some(auto_title) = derive_session_title(user_text)
        {
            let _ = self.store.update_session_title(session_id, &auto_title);
            session.title = auto_title;
            self.emit(ServerEvent::SessionUpdated {
                session: session.clone(),
            });
        }
        if let Some(ref c) = cwd_override
            && c != &session.cwd
            && PathBuf::from(c).is_dir()
        {
            self.store.update_session_cwd(session_id, c)?;
            session.cwd = c.clone();
        }

        let run_id = Uuid::new_v4().to_string()[..8].to_string();
        let ctrl = Arc::new(ActiveRunControl::new(
            run_id.clone(),
            channel,
            Arc::clone(&abort),
        ));
        self.active_runs
            .lock()
            .unwrap()
            .insert(session_id.to_string(), Arc::clone(&ctrl));
        let _active_guard = ActiveRunGuard {
            app: Arc::clone(self),
            session_id: session_id.to_string(),
            run_id: run_id.clone(),
        };

        self.emit(ServerEvent::TurnStart {
            session_id: session_id.to_string(),
            run_id: run_id.clone(),
            channel,
            user_text: user_text.to_string(),
            timestamp: Utc::now().to_rfc3339(),
            images: images.clone(),
        });
        self.emit_active_runs();

        let _ = self.store.repair_dangling_tool_calls(session_id);
        if self.store.tail_role(session_id).ok().flatten().as_deref() == Some("user") {
            let _ = self.store.append_message(
                session_id,
                "assistant",
                "[Turno previo interrumpido antes de completar respuesta.]",
                "",
                &[],
                None,
                None,
                &[],
                None,
                channel,
            );
        }
        let _ = self.store.mark_turn_in_progress(session_id, true);

        // Auto-indexado silencioso: si el cwd es un repo y aun no esta en el
        // grafo, se indexa en segundo plano. El agente no tiene que pedirlo ni
        // gastar una llamada en ello; cuando llegue a necesitar el grafo, ya
        // estara listo. Es incremental, asi que en sesiones posteriores cuesta
        // practicamente nada.
        self.spawn_auto_index_if_needed(&session.cwd);

        let is_human_turn = !matches!(channel, ChannelKind::System | ChannelKind::Subagent);
        let project = project_id_for_cwd(&session.cwd);
        // Workflows in play this turn: the one applied, if any. Their rules are
        // the only ones injected — there are no global rules.
        let active_workflows: Vec<String> = {
            let st = self.workflow_turn.lock().await;
            st.get(session_id)
                .map(|s| s.active_ids())
                .unwrap_or_default()
        };
        let preflight = self
            .memory
            .preflight_with_workflows("user", user_text, project.as_deref(), &active_workflows)
            .await;
        let vault_hint = self.memory.vault_category_summary();
        let mut matched_workflows = preflight
            .as_ref()
            .map(|p| p.matched_workflows.clone())
            .unwrap_or_default();
        let mut preflight_ctx = build_turn_memory_gate(
            user_text,
            preflight.as_ref(),
            vault_hint.as_deref(),
            is_human_turn,
            self.cfg.memory.enabled,
        );
        if is_human_turn
            && let Some(guard_note) = format_active_plan_guard(&session.steps, false)
        {
            match &mut preflight_ctx {
                Some(ctx) => {
                    ctx.push('\n');
                    ctx.push_str(&guard_note);
                }
                None => preflight_ctx = Some(guard_note),
            }
        }
        // A correction must become a checklist entry, not a paragraph. Without
        // this the agent acknowledges the fix and keeps executing the old plan.
        if is_human_turn
            && let Some(correction) = build_correction_directive(
                user_text,
                kaede_core::steps::has_open_non_memory_nodes(&session.steps),
            )
        {
            match &mut preflight_ctx {
                Some(ctx) => {
                    ctx.push('\n');
                    ctx.push_str(&correction);
                }
                None => preflight_ctx = Some(correction),
            }
        }
        if let Some(ref pf) = preflight {
            self.emit(ServerEvent::MemoryPreflight {
                session_id: session_id.to_string(),
                run_id: run_id.clone(),
                top_score: pf.top_score,
                entities: pf.entities.clone(),
                injected_chars: pf.block.len(),
            });
        }

        self.store.append_message(
            session_id,
            "user",
            user_text,
            "",
            &[],
            None,
            None,
            &images,
            preflight_ctx.as_deref(),
            channel,
        )?;

        let system_prompt = self.cfg.effective_system_prompt();
        let registry = self.tool_registry().await;
        let read_only_mode = session.mode == SessionMode::Plan;
        let tools = registry
            .tool_definitions_with_policy(ToolPolicy {
                depth: 0,
                read_only: read_only_mode,
                allow_mcp: true,
                allow_subagents: true,
            })
            .await;
        let cwd_path = PathBuf::from(&session.cwd);

        let mut turn_usage = UsageMetrics::default();
        let mut final_text: String;
        let mut collected_media: Vec<MediaDelivery> = Vec::new();
        // Reset the per-turn workflow state: consultation must happen inside THIS turn.
        // Preflight candidates are recorded but do NOT count as consulted: the agent must
        // explicitly `apply` one or declare `none`, otherwise the planning gate stays closed.
        {
            let mut st = self.workflow_turn.lock().await;
            let entry = st.entry(session_id.to_string()).or_default();
            entry.consulted = false;
            entry.bindings.clear();
            entry.candidates = matched_workflows
                .iter()
                .map(|w| (w.id.clone(), w.title.clone()))
                .collect();
        }
        let mut seen_tool_calls: HashSet<String> = HashSet::new();
        let mut monitor = TurnProgressMonitor::new(preflight.as_ref());
        let mut used_tools = false;
        let mut wrote_memory_this_turn = false;
        let mut checklist_touched_this_turn = false;
        let mut active_leaf_id = kaede_core::steps::active_non_memory_leaf_id(&session.steps);
        let mut work_tools_on_active_leaf = 0usize;
        let mut work_tools_before_plan = 0usize;
        let mut progress_epoch = 0usize;
        let mut last_audit_progress_epoch = 0usize;
        let mut step = 0usize;
        let mut active_channel = channel;
        const MAX_MEDIA_PER_TURN: usize = 16;
        // Un turno que termina sin texto visible ni tools es un fallo del
        // proveedor, no una respuesta. En vez de cerrar el turno con un
        // mensaje de error, se empuja al modelo a contestar. Bounded para no
        // entrar en bucle si el proveedor esta roto de verdad.
        const MAX_EMPTY_COMPLETION_RETRIES: usize = 2;
        const MAX_COMPLETION_AUDIT_NUDGES: usize = 3;
        let mut empty_retries = 0usize;
        let mut completion_audit_nudges = 0usize;
        // Workflow-review nudges are capped per TURN, not per progress epoch: the
        // checklist counter resets every time a leaf closes, which used to re-arm the
        // same "workflow not 100% exact" audit over and over (10 identical final
        // reports in one session). One review nudge per turn is enough.
        let mut wf_review_nudges = 0usize;
        let mut last_interim_step_text = String::new();

        loop {
            if self.cfg.daemon.max_turns > 0 && step >= self.cfg.daemon.max_turns {
                final_text = format!(
                    "Se alcanzó el límite configurado de {} pasos sin respuesta final.",
                    self.cfg.daemon.max_turns
                );
                break;
            }
            step += 1;
            if abort.load(Ordering::SeqCst) {
                final_text = "[Aborted by user]".to_string();
                break;
            }

            let ctx_limit = (self.cfg.prompt.context_window_tokens as f32
                * self.cfg.prompt.compact_threshold_ratio) as u64;
            if ctx_limit > 0 && turn_usage.active_context_tokens() > ctx_limit {
                ctrl.compacting.store(true, Ordering::SeqCst);
                let _ = self.compact_session(session_id).await;
                ctrl.compacting.store(false, Ordering::SeqCst);
            }

            let pre_items = ctrl.drain_steer();
            if !pre_items.is_empty() {
                active_channel = self
                    .inject_steer_batch(
                        session_id,
                        &run_id,
                        &ctrl,
                        None,
                        pre_items,
                        &mut seen_tool_calls,
                    )
                    .await?;
            }

            let history = self.store.get_messages(session_id, None)?;
            let current_cwd = self
                .store
                .get_session(session_id)?
                .map(|s| PathBuf::from(s.cwd))
                .unwrap_or_else(|| cwd_path.clone());
            let has_images = history.iter().any(|m| !m.images.is_empty());
            // Modelo global activo, releido en cada paso del turno: un `/model`
            // a mitad de turno aplica al siguiente request LLM sin reiniciar.
            let model_name = if has_images && !self.cfg.provider.vision_model.trim().is_empty() {
                self.cfg.provider.vision_model.clone()
            } else {
                self.active_model()
            };

            let mut req = self
                .prepare_bounded_request(session_id, &system_prompt, &model_name, &tools, &history)
                .await?;

            let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
            let events_tx = self.events.clone();
            let sid_clone = session_id.to_string();
            let rid_clone = run_id.clone();
            let ctrl_fwd = Arc::clone(&ctrl);
            let forwarder = tokio::spawn(async move {
                while let Some(ev) = obs_rx.recv().await {
                    match ev {
                        StreamObserver::Reasoning(delta) => {
                            ctrl_fwd.append_reasoning(&delta);
                            let _ = events_tx.send(ServerEvent::ReasoningDelta {
                                session_id: sid_clone.clone(),
                                run_id: rid_clone.clone(),
                                delta,
                            });
                        }
                        StreamObserver::Text(delta) => {
                            ctrl_fwd.append_text(&delta);
                            let _ = events_tx.send(ServerEvent::TextDelta {
                                session_id: sid_clone.clone(),
                                run_id: rid_clone.clone(),
                                delta,
                            });
                        }
                        StreamObserver::Retry {
                            attempt,
                            max_attempts,
                            wait_secs,
                            reason,
                        } => {
                            let msg = format_retry_notice(attempt, max_attempts, wait_secs, &reason);
                            ctrl_fwd.set_notice("Reconexión", msg.clone());
                            let _ = events_tx.send(ServerEvent::Notice {
                                session_id: sid_clone.clone(),
                                level: "warn".into(),
                                message: msg,
                            });
                        }
                    }
                }
            });

            ctrl.set_phase(RunPhase::StreamingLlm);
            let mut outcome = self
                .llm
                .stream_chat_with_cancel(&req, Some(obs_tx.clone()), Some(&ctrl.redirect_signal))
                .await;
            if let Err(ref err) = outcome
                && should_compact_and_clip_on_error(err, &req)
            {
                tracing::warn!(
                    session_id,
                    error = %err,
                    "LLM rejected oversized/invalid payload; auto-compacting, clipping oversized messages, and retrying once"
                );
                let _ = self.events.send(ServerEvent::Notice {
                    session_id: session_id.to_string(),
                    level: "warn".into(),
                    message: "Contexto pesado detectado (413), comprimiendo historial y reintentando"
                        .into(),
                });
                ctrl.compacting.store(true, Ordering::SeqCst);
                let _ = self.compact_session(session_id).await;
                ctrl.compacting.store(false, Ordering::SeqCst);

                let fresh_hist = self.store.get_messages(session_id, None)?;
                let effort = self.resolve_reasoning_effort(&model_name).await;
                let style = self.llm.reasoning_param_style(&model_name);
                let mut api_messages = self.build_api_messages_for_model(
                    &system_prompt,
                    &fresh_hist,
                    &model_name,
                    effort.as_deref(),
                    0,
                );
                let (before, after, clips) = fit_messages_to_payload_budget(
                    &mut api_messages,
                    &model_name,
                    &tools,
                    self.cfg.provider.temperature,
                    self.cfg.provider.max_tokens,
                    effort.as_deref(),
                    style,
                    RETRY_HTTP_PAYLOAD_BYTES,
                );
                if clips > 0 {
                    tracing::warn!(
                        session_id,
                        before_bytes = before,
                        after_bytes = after,
                        budget_bytes = RETRY_HTTP_PAYLOAD_BYTES,
                        clips,
                        "truncated oversized message text on 413 retry"
                    );
                }
                req = CompletionRequest {
                    model: model_name.clone(),
                    messages: api_messages,
                    tools: tools.clone(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                    reasoning_effort: effort,
                };
                outcome = self
                    .llm
                    .stream_chat_with_cancel(
                        &req,
                        Some(obs_tx.clone()),
                        Some(&ctrl.redirect_signal),
                    )
                    .await;
            }
            if let Err(ref err) = outcome
                && is_reasoning_param_error(&err.to_string())
            {
                tracing::warn!(
                    session_id,
                    model = %model_name,
                    error = %err,
                    "LLM rejected reasoning parameter; invalidating cache, re-detecting, and retrying once"
                );
                self.llm.invalidate_reasoning_caps(&model_name);
                let caps = self.ensure_reasoning_caps(&model_name, true).await;
                req.reasoning_effort = if self.active_reasoning_setting() == "auto" {
                    caps.highest_effort.clone()
                } else if caps.supports_reasoning {
                    let want = self.active_reasoning_setting();
                    if caps.supported_efforts.iter().any(|e| e == &want) {
                        Some(want)
                    } else {
                        caps.highest_effort.clone()
                    }
                } else {
                    None
                };
                outcome = self
                    .llm
                    .stream_chat_with_cancel(
                        &req,
                        Some(obs_tx.clone()),
                        Some(&ctrl.redirect_signal),
                    )
                    .await;
            }
            if let Err(ref err) = outcome
                && is_reasoning_history_rejected(&err.to_string())
                && !self.llm.strips_reasoning_history(&model_name)
            {
                tracing::warn!(
                    session_id,
                    model = %model_name,
                    error = %err,
                    "LLM rejected reasoning_content in assistant history; disabling history echo for this model and retrying once"
                );
                self.llm.mark_strip_reasoning_history(&model_name);
                let map = self.llm.export_reasoning_caps_map();
                if let Ok(raw) = serde_json::to_string(&map) {
                    let _ = self.store.set_kv(REASONING_CAPS_KV_KEY, &raw);
                }
                for msg in &mut req.messages {
                    if msg.role == "assistant" {
                        msg.reasoning_content = None;
                    }
                }
                outcome = self
                    .llm
                    .stream_chat_with_cancel(
                        &req,
                        Some(obs_tx.clone()),
                        Some(&ctrl.redirect_signal),
                    )
                    .await;
            }
            drop(obs_tx);
            let _ = forwarder.await;

            let completion = match outcome {
                Ok(StreamOutcome::Completed(res)) => res,
                Ok(StreamOutcome::Cancelled(partial)) => {
                    if abort.load(Ordering::SeqCst) {
                        final_text = "[Aborted by user]".to_string();
                        break;
                    }
                    let steered = ctrl.drain_steer();
                    if !steered.is_empty() {
                        active_channel = self
                            .inject_steer_batch(
                                session_id,
                                &run_id,
                                &ctrl,
                                Some(&partial),
                                steered,
                                &mut seen_tool_calls,
                            )
                            .await?;
                    } else {
                        ctrl.redirect_signal.reset();
                    }
                    continue;
                }
                Err(err) => {
                    let msg = format!("LLM error: {err:#}");
                    self.emit(ServerEvent::Error {
                        session_id: session_id.to_string(),
                        message: msg.clone(),
                    });
                    let _ = self.store.mark_turn_in_progress(session_id, false);
                    return Err(err);
                }
            };

            turn_usage.merge(&completion.usage);
            self.store.add_usage(session_id, &completion.usage)?;
            if let Ok(Some(updated)) = self.store.get_session(session_id) {
                self.emit(ServerEvent::SessionUpdated { session: updated });
            }

            self.store.append_message(
                session_id,
                "assistant",
                &completion.content,
                &completion.reasoning,
                &completion.tool_calls,
                None,
                None,
                &[],
                None,
                active_channel,
            )?;

            if completion.tool_calls.is_empty() {
                if !abort.load(Ordering::SeqCst) {
                    let leftover = ctrl.drain_steer();
                    if !leftover.is_empty() {
                        if !completion.content.trim().is_empty() {
                            let route = self
                                .store
                                .get_session(session_id)?
                                .map(|s| s.route)
                                .unwrap_or_else(|| session.route.clone());
                            ctrl.clear_step_buffers();
                            self.emit(ServerEvent::StepMessage {
                                session_id: session_id.to_string(),
                                run_id: run_id.clone(),
                                source_channel: active_channel,
                                route,
                                text: completion.content.clone(),
                                interim: false,
                            });
                        }
                        active_channel = self
                            .inject_steer_batch(
                                session_id,
                                &run_id,
                                &ctrl,
                                None,
                                leftover,
                                &mut seen_tool_calls,
                            )
                            .await?;
                        continue;
                    }
                }
                final_text = if completion.content.trim().is_empty() {
                    if empty_retries < MAX_EMPTY_COMPLETION_RETRIES {
                        empty_retries += 1;
                        let nudge = build_empty_completion_nudge(&completion, empty_retries);
                        let _ = self.store.append_message(
                            session_id,
                            "system",
                            &nudge,
                            "",
                            &[],
                            None,
                            None,
                            &[],
                            None,
                            ChannelKind::System,
                        );
                        self.emit(ServerEvent::Notice {
                            session_id: session_id.to_string(),
                            level: "warn".into(),
                            message: format!(
                                "El modelo no produjo respuesta visible; reintentando ({empty_retries}/{MAX_EMPTY_COMPLETION_RETRIES})."
                            ),
                        });
                        continue;
                    }
                    describe_empty_completion(&completion, step)
                } else {
                    empty_retries = 0;
                    completion.content
                };

                if self.cfg.daemon.wait_for_background_jobs {
                    let waited = self
                        .await_background_jobs(session_id, &run_id, &ctrl, &mut final_text)
                        .await;
                    if waited {
                        continue;
                    }
                }

                // A scheduled power step runs here, at the end of the turn, so
                // the plan is already saved: a reboot is closed on the next
                // boot, and a shutdown is closed by the runtime, never by the
                // agent. Both are detached, so the request outlives this
                // process and the turn is not killed mid-sentence.
                if !abort.load(Ordering::SeqCst) && !ctrl.has_pending_steer()
                    && let Ok(Some(sess_now)) = self.store.get_session(session_id)
                    && let Some((action, title, _id)) = due_power_step(&sess_now.steps, wrote_memory_this_turn)
                {
                    let verb = match action {
                        kaede_tools::power_tool::PowerAction::Reboot => "reboot",
                        kaede_tools::power_tool::PowerAction::Shutdown => "poweroff",
                    };
                    // Record the intent before dispatching, so a reboot that
                    // kills the process still leaves the evidence behind.
                    let mut patched = sess_now.steps.clone();
                    for step in &mut patched {
                        if step.title == title
                            && matches!(step.status, StepStatus::Pending | StepStatus::InProgress)
                        {
                            step.note = Some(format!(
                                "Solicitado: systemctl {verb} --no-block; se cierra al arrancar."
                            ));
                        }
                    }
                    let _ = self.persist_steps(session_id, &patched);
                    self.emit(ServerEvent::Notice {
                        session_id: session_id.to_string(),
                        level: "info".into(),
                        message: format!("Ejecutando el paso programado: {title}"),
                    });
                    let outcome = run_power_step(action, verb).await;
                    // The runtime owns the step: once the request is dispatched it
                    // closes it itself, so a shutdown that already went down is not
                    // fired again on the next boot and the agent never has to.
                    if outcome.contains("dispatched")
                        && let Ok(Some(sess_after)) = self.store.get_session(session_id)
                    {
                        let mut closed = sess_after.steps.clone();
                        for step in &mut closed {
                            if step.title == title
                                && matches!(
                                    step.status,
                                    StepStatus::Pending | StepStatus::InProgress
                                )
                            {
                                step.status = StepStatus::Done;
                                step.note = Some(format!(
                                    "Ejecutado por el runtime: systemctl {verb} --no-block."
                                ));
                            }
                        }
                        let _ = self.persist_steps(session_id, &closed);
                    }
                    final_text = format!("{final_text}\n\n[system_power] {outcome}");
                }

                // Auto-mark the checklist memory step if memory was persisted during this turn
                // and all non-memory tasks/subtasks are already completed, then perform a
                // bounded completion/memory audit before closing cleanly.
                if !abort.load(Ordering::SeqCst) && !ctrl.has_pending_steer() {
                    if let Ok(Some(sess_now)) = self.store.get_session(session_id) {
                        if wrote_memory_this_turn
                            && !sess_now.steps.is_empty()
                            && !kaede_core::steps::has_open_non_memory_nodes(&sess_now.steps)
                            && kaede_core::steps::has_pending_memory_step(&sess_now.steps)
                        {
                            let mut patched = sess_now.steps.clone();
                            for s in &mut patched {
                                if kaede_core::steps::is_memory_step(&s.title)
                                    && matches!(
                                        s.status,
                                        StepStatus::Pending | StepStatus::InProgress
                                    )
                                {
                                    s.status = StepStatus::Done;
                                }
                            }
                            let _ = self.persist_steps(session_id, &patched);
                        }
                    }

                    if progress_epoch > last_audit_progress_epoch {
                        completion_audit_nudges = 0;
                        last_audit_progress_epoch = progress_epoch;
                    }

                    if completion_audit_nudges < MAX_COMPLETION_AUDIT_NUDGES
                        && !matches!(channel, ChannelKind::System | ChannelKind::Subagent)
                    {
                        let current_steps = self
                            .store
                            .get_session(session_id)
                            .ok()
                            .flatten()
                            .map(|s| s.steps)
                            .unwrap_or_default();
                        let pending_nodes = kaede_core::steps::collect_pending_nodes(&current_steps);
                        let mem_pending = kaede_core::steps::has_pending_memory_step(&current_steps);
                        let has_in_progress = kaede_core::steps::has_any_in_progress(&current_steps);
                        let user_lower = user_text.to_lowercase();
                        let user_asked_memory = user_lower.contains("guarda en memoria")
                            || user_lower.contains("guardar en memoria")
                            || user_lower.contains("save to memory")
                            || user_lower.contains("store in memory")
                            || (user_lower.contains("memoria")
                                && (user_lower.contains("guard")
                                    || user_lower.contains("save")
                                    || user_lower.contains("finaliz")
                                    || user_lower.contains("termin")));

                        // The old `needs_wf_opt_nudge` fired on ANY preflight match, even when the
                        // workflow was never applied — that is what produced the endless
                        // "evaluate whether it was 100% exact" audits on unrelated tasks. The
                        // post-task verdict below replaces it: only an APPLIED workflow is judged.
                        let actionable_steps = kaede_core::steps::tree_stats(&current_steps)
                            .total
                            .saturating_sub(usize::from(mem_pending));
                        let suggest_wf_save = self.cfg.memory.enabled
                            && matched_workflows.is_empty()
                            && !monitor.wrote_workflow
                            && !monitor.wrote_memory
                            && (monitor.total_calls >= 6 || actionable_steps >= 4);

                        // ---- Post-task workflow verdict (deterministic, no LLM) ----
                        // 100% exact  -> confirm silently (verified_rev = revision), no edits.
                        // frictions   -> nudge `optimize` with what was learned.
                        // failed      -> nudge `optimize` (or `deprecate`).
                        let mut wf_review_note: Option<String> = None;
                        if self.cfg.memory.enabled {
                            let applied = {
                                let st = self.workflow_turn.lock().await;
                                st.get(session_id).cloned()
                            };
                            if let Some(state) = applied {
                                // Judge EVERY workflow in play, not just one: a turn can
                                // legitimately run several procedures at once.
                                let mut stale_ids: Vec<String> = Vec::new();
                                for binding in state.bindings.clone() {
                                    let wf_id = binding.id.clone();
                                    let total = binding.nodes.len();
                                    // Stale binding: if the checklist no longer holds ANY node
                                    // created by the applied workflow, the plan was replaced or
                                    // abandoned. Judging it would report "0/N pasos cerrados"
                                    // forever on a workflow that is no longer in play.
                                    let present = binding.present_in(&current_steps);
                                    let done = binding.count_in(
                                        &current_steps,
                                        kaede_core::protocol::StepStatus::Done,
                                    );
                                    let failed = binding.count_in(
                                        &current_steps,
                                        kaede_core::protocol::StepStatus::Failed,
                                    );
                                    let extra = kaede_core::steps::tree_stats(&current_steps)
                                        .total
                                        .saturating_sub(total);
                                    let clean = total > 0
                                        && done == total
                                        && failed == 0
                                        && extra == 0
                                        && monitor.failures_summary.is_empty();
                                    if clean {
                                        // Silent confirm: the happy path costs zero LLM calls and
                                        // never edits the workflow.
                                        let _ = self.memory.confirm_workflow(&wf_id).await;
                                    } else if total > 0 && present == 0 {
                                        // The checklist was replaced, so none of the workflow's
                                        // nodes exist anymore. Drop the binding instead of
                                        // nudging about a workflow that is no longer in play.
                                        stale_ids.push(wf_id);
                                    } else if total > 0 {
                                        let mut why = Vec::new();
                                        if done < total {
                                            why.push(format!("{}/{} pasos cerrados", done, total));
                                        }
                                        if failed > 0 {
                                            why.push(format!("{failed} paso(s) fallidos"));
                                        }
                                        if extra > 0 {
                                            why.push(format!("{extra} nodo(s) extra"));
                                        }
                                        if !monitor.failures_summary.is_empty() {
                                            why.push(format!(
                                                "fallos: {}",
                                                monitor.failures_summary.join("; ")
                                            ));
                                        }
                                        if wf_review_nudges < 1 {
                                            wf_review_nudges += 1;
                                            wf_review_note = Some(format!(
                                                "[workflow review] El workflow '{wf_id}' no se ejecutó 100% exacto ({}). \
                                                 Llama `workflow(action=\"optimize\", id=\"{wf_id}\", reason=\"...\", add_observations=[...], add_avoid=[...])` \
                                                 con lo aprendido, o `workflow(action=\"deprecate\", id=\"{wf_id}\", reason=\"...\")` si ya no aplica. \
                                                 No cambies los pasos si no hicieron falta.",
                                                why.join(", ")
                                            ));
                                        }
                                    }
                                }
                                if !stale_ids.is_empty() {
                                    let mut st = self.workflow_turn.lock().await;
                                    if let Some(entry) = st.get_mut(session_id) {
                                        entry.bindings.retain(|b| !stale_ids.contains(&b.id));
                                    }
                                }
                            }
                        }

                        let needs_nudge = (user_asked_memory && !wrote_memory_this_turn)
                            || wf_review_note.is_some()
                            || (!current_steps.is_empty()
                                && (has_in_progress
                                    || !pending_nodes.is_empty()
                                    || (checklist_touched_this_turn && mem_pending)
                                    || (mem_pending && (used_tools || user_asked_memory))));

                        if needs_nudge {
                            completion_audit_nudges += 1;
                            if !final_text.trim().is_empty() {
                                let route = self
                                    .store
                                    .get_session(session_id)?
                                    .map(|s| s.route)
                                    .unwrap_or_else(|| session.route.clone());
                                ctrl.clear_step_buffers();
                                self.emit(ServerEvent::StepMessage {
                                    session_id: session_id.to_string(),
                                    run_id: run_id.clone(),
                                    source_channel: active_channel,
                                    route,
                                    text: final_text.clone(),
                                    interim: false,
                                });
                            }
                            let mut parts = Vec::new();
                            if !pending_nodes.is_empty() {
                                let preview: Vec<String> = pending_nodes
                                    .iter()
                                    .take(8)
                                    .map(|n| format!("[{}] {}", n.id, n.title))
                                    .collect();
                                parts.push(format!(
                                    "Checklist tree still has {} unfinished task(s)/subtask(s): {}. Complete remaining parent/subtask work (do not abandon or skip unfinished main tasks) and update their status via `update_steps(action=\"update\", updates=[...])`.",
                                    pending_nodes.len(),
                                    preview.join(" | ")
                                ));
                            }
                            if let Some(note) = wf_review_note {
                                parts.push(note);
                            }
                            if (mem_pending || user_asked_memory) && !wrote_memory_this_turn {
                                if suggest_wf_save {
                                    parts.push(
                                        "If this multi-step task is repeatable, save its minimal verified sequence via `workflow(action=\"save\", ...)` (plus durable facts via `memory_write`), or mark the memory checklist step skipped if nothing durable remains."
                                            .to_string(),
                                    );
                                } else {
                                    parts.push(
                                        "Evaluate durable findings with memory_write/memory_update/credential (or mark the memory checklist step skipped if nothing durable remains) before concluding.".to_string()
                                    );
                                }
                            }
                            parts.push(
                                "After updating the checklist/memory, state clearly whether the task is finished and summarize what changed.".to_string()
                            );
                            let audit_msg =
                                format!("[System Completion Audit] {}", parts.join(" "));
                            let _ = self.store.append_message(
                                session_id,
                                "system",
                                &audit_msg,
                                "",
                                &[],
                                None,
                                None,
                                &[],
                                None,
                                ChannelKind::System,
                            );
                            continue;
                        }
                    } else if !matches!(channel, ChannelKind::System | ChannelKind::Subagent) {
                        let current_steps = self
                            .store
                            .get_session(session_id)
                            .ok()
                            .flatten()
                            .map(|s| s.steps)
                            .unwrap_or_default();
                        let pending_nodes = kaede_core::steps::collect_pending_nodes(&current_steps);
                        if !pending_nodes.is_empty() {
                            let preview: Vec<String> = pending_nodes
                                .iter()
                                .take(8)
                                .map(|n| format!("[{}] {}", n.id, n.title))
                                .collect();
                            final_text = format!(
                                "{} (turno cerrado con {} tarea(s) pendiente(s): {})",
                                final_text.trim(),
                                pending_nodes.len(),
                                preview.join(" | ")
                            );
                        }
                    }
                }

                // Atomically verify no new steer arrived while finishing checks before unregistering active_runs.
                let (leftover, removed_run) = {
                    let mut runs = self.active_runs.lock().unwrap();
                    let pending = ctrl.drain_steer();
                    if pending.is_empty() || abort.load(Ordering::SeqCst) {
                        let removed = if runs
                            .get(session_id)
                            .is_some_and(|c| c.run_id == ctrl.run_id)
                        {
                            runs.remove(session_id).is_some()
                        } else {
                            false
                        };
                        (Vec::new(), removed)
                    } else {
                        (pending, false)
                    }
                };
                if removed_run {
                    self.emit_active_runs();
                }
                if !leftover.is_empty() {
                    if !final_text.trim().is_empty() {
                        let route = self
                            .store
                            .get_session(session_id)?
                            .map(|s| s.route)
                            .unwrap_or_else(|| session.route.clone());
                        ctrl.clear_step_buffers();
                        self.emit(ServerEvent::StepMessage {
                            session_id: session_id.to_string(),
                            run_id: run_id.clone(),
                            source_channel: active_channel,
                            route,
                            text: final_text.clone(),
                            interim: false,
                        });
                    }
                    active_channel = self
                        .inject_steer_batch(
                            session_id,
                            &run_id,
                            &ctrl,
                            None,
                            leftover,
                            &mut seen_tool_calls,
                        )
                        .await?;
                    continue;
                }
                break;
            }

            let trimmed_step = completion.content.trim();
            if !trimmed_step.is_empty() && trimmed_step != last_interim_step_text {
                last_interim_step_text = trimmed_step.to_string();
                let route = self
                    .store
                    .get_session(session_id)?
                    .map(|s| s.route)
                    .unwrap_or_else(|| session.route.clone());
                ctrl.clear_step_buffers();
                self.emit(ServerEvent::StepMessage {
                    session_id: session_id.to_string(),
                    run_id: run_id.clone(),
                    source_channel: active_channel,
                    route,
                    text: completion.content.clone(),
                    interim: true,
                });
            } else if !trimmed_step.is_empty() {
                ctrl.clear_step_buffers();
            }

            used_tools = true;
            ctrl.set_phase(RunPhase::ExecutingTools);
            let mut batch_hints: Vec<String> = Vec::new();
            let mut mutated_memory_in_batch = false;
            let mut completed_leaf_in_batch = false;

            // Batch paralelo: si TODAS las llamadas del batch son de solo lectura o
            // shell independiente, se ejecutan a la vez. Cualquier tool que muta
            // estado del agente (checklist, memoria, vault, subagentes, sesion)
            // fuerza el modo serie para no romper el orden de los efectos.
            let parallel_batch = self.cfg.tools.parallel_tool_calls
                && completion.tool_calls.len() > 1
                && !abort.load(Ordering::SeqCst)
                && !ctrl.has_pending_steer()
                && batch_is_parallel_safe(
                    &completion
                        .tool_calls
                        .iter()
                        .map(|tc| tc.name.as_str())
                        .collect::<Vec<_>>(),
                );
            let mut precomputed: Vec<Option<kaede_tools::ToolOutput>> =
                vec![None; completion.tool_calls.len()];
            if parallel_batch {
                let mut futs = Vec::with_capacity(completion.tool_calls.len());
                for (idx, tc) in completion.tool_calls.iter().enumerate() {
                    let sig = format!("{}:{}", tc.name, tc.arguments);
                    if !seen_tool_calls.insert(sig) {
                        // Duplicado exacto: lo resuelve el bucle secuencial con su aviso.
                        continue;
                    }
                    let max_prev = if tc.name == "bash" { 320 } else { 200 };
                    let preview: String = tc.arguments.chars().take(max_prev).collect();
                    ctrl.set_tool_start(&tc.name, &preview);
                    self.emit(ServerEvent::ToolStart {
                        session_id: session_id.to_string(),
                        run_id: run_id.clone(),
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        preview,
                    });
                    let app = Arc::clone(self);
                    let registry = Arc::clone(&registry);
                    let name = tc.name.clone();
                    let args = tc.arguments.clone();
                    let exec_ctx = ToolExecutionContext {
                        session_id: session_id.to_string(),
                        cwd: current_cwd.clone(),
                        depth: 0,
                        read_only: read_only_mode,
                        allow_mcp: true,
                        allow_subagents: true,
                        cancel: Some(ctrl.tool_yield_signal.clone()),
                    };
                    futs.push(async move {
                        let first = registry.execute(&name, &args, &exec_ctx).await;
                        let out = app
                            .recover_tool_failure(&name, &args, first, &exec_ctx, &registry)
                            .await;
                        (idx, out)
                    });
                }
                if !futs.is_empty() {
                    self.emit_active_runs();
                    for (idx, out) in futures::future::join_all(futs).await {
                        precomputed[idx] = Some(out);
                    }
                }
            }

            for (idx, tc) in completion.tool_calls.iter().enumerate() {
                // Un resultado ya calculado en el batch paralelo se registra siempre:
                // la tool ya se ejecuto y su salida es la verdad, aunque un steer
                // haya llegado mientras corria.
                if abort.load(Ordering::SeqCst) || ctrl.has_pending_steer() {
                    if precomputed[idx].is_none() {
                        let reason = if abort.load(Ordering::SeqCst) {
                            "[Tool skipped: turn aborted by user]".to_string()
                        } else {
                            "[Tool skipped: user sent a new message mid-turn]".to_string()
                        };
                        self.emit(ServerEvent::ToolResult {
                            session_id: session_id.to_string(),
                            run_id: run_id.clone(),
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            ok: false,
                            preview: reason.clone(),
                            bytes: reason.len(),
                            diff: None,
                        });
                        self.store.append_message(
                            session_id,
                            "tool",
                            &reason,
                            "",
                            &[],
                            Some(&tc.id),
                            Some(&tc.name),
                            &[],
                            None,
                            active_channel,
                        )?;
                        continue;
                    }
                }
                let max_prev = if tc.name == "bash" { 320 } else { 200 };
                let preview: String = tc.arguments.chars().take(max_prev).collect();
                let is_precomputed = precomputed[idx].is_some();
                if !is_precomputed {
                    ctrl.set_tool_start(&tc.name, &preview);
                    self.emit(ServerEvent::ToolStart {
                        session_id: session_id.to_string(),
                        run_id: run_id.clone(),
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        preview,
                    });
                    self.emit_active_runs();
                }

                let sig = format!("{}:{}", tc.name, tc.arguments);
                // Dedup exists to stop the model re-issuing a call whose answer
                // it already has. A read of live state is never that: the same
                // `see` or `diag` legitimately returns a different screen, and
                // blocking it hides the change behind "Skipped duplicate".
                let skip_dedup = matches!(
                    tc.name.as_str(),
                    "update_steps"
                        | "ask_question"
                        | "manage_task"
                        | "send_message"
                        | "manage_subagents"
                        | "bash"
                        | "tool_call_mcp"
                        | "see"
                        | "ui_screen"
                        | "proc_inspect"
                        | "port_scan"
                        | "sys_probe"
                        | "web"
                        | "act"
                );
                let pre_update_snapshot = if tc.name == "update_steps" {
                    self.store
                        .get_session(session_id)
                        .ok()
                        .flatten()
                        .map(|s| s.steps)
                } else {
                    None
                };
                let mut pending_closed_leaf = false;
                let sequential_block = if tc.name == "update_steps"
                    && is_human_turn
                    && self.cfg.tools.strict_sequential
                    && let Some(ref before_steps) = pre_update_snapshot
                    && let Ok(parsed_args) = serde_json::from_str::<Value>(&tc.arguments)
                    && let Ok(cmd) = kaede_core::steps::StepCommand::from_json(&parsed_args)
                {
                    let policy = self.cfg.tools.step_policy();
                    let effective_work = if before_steps.is_empty() {
                        work_tools_before_plan
                    } else {
                        work_tools_on_active_leaf
                    };
                    match check_leaf_work_gate(
                        before_steps,
                        &cmd,
                        &policy,
                        effective_work,
                        completed_leaf_in_batch,
                    ) {
                        Ok(closes_leaf) => {
                            pending_closed_leaf = closes_leaf;
                            None
                        }
                        Err(msg) => Some(msg),
                    }
                } else {
                    None
                };
                let mut skipped_dup = false;
                let mut out = if let Some(msg) = sequential_block {
                    kaede_tools::ToolOutput {
                        text: msg,
                        ok: false,
                        media: Vec::new(),
                        images: Vec::new(),
                        diff: None,
                    }
                } else if tc.name == "send_media" && collected_media.len() >= MAX_MEDIA_PER_TURN {
                    kaede_tools::ToolOutput {
                        text: format!(
                            "Media delivery limit ({MAX_MEDIA_PER_TURN} per turn) reached. send_media only delivers files to the user; use view_image if you need to inspect an image yourself."
                        ),
                        ok: false,
                        media: Vec::new(),
                        images: Vec::new(),
                        diff: None,
                    }
                } else if let Some(pre) = precomputed[idx].take() {
                    pre
                } else if !skip_dedup && !seen_tool_calls.insert(sig) {
                    skipped_dup = true;
                    kaede_tools::ToolOutput {
                        text: format!(
                            "Skipped duplicate identical call to '{}'. Use prior tool output or vary parameters.",
                            tc.name
                        ),
                        ok: false,
                        media: Vec::new(),
                        images: Vec::new(),
                        diff: None,
                    }
                } else {
                    let exec_ctx = ToolExecutionContext {
                        session_id: session_id.to_string(),
                        cwd: current_cwd.clone(),
                        depth: 0,
                        read_only: read_only_mode,
                        allow_mcp: true,
                        allow_subagents: true,
                        cancel: Some(ctrl.tool_yield_signal.clone()),
                    };
                    let first = registry.execute(&tc.name, &tc.arguments, &exec_ctx).await;
                    self.recover_tool_failure(&tc.name, &tc.arguments, first, &exec_ctx, &registry)
                        .await
                };

                if out.ok {
                    let is_work_tool = !matches!(tc.name.as_str(), "update_steps" | "rename_session");
                    if is_work_tool {
                        if active_leaf_id.is_some() {
                            work_tools_on_active_leaf += 1;
                        } else {
                            work_tools_before_plan += 1;
                        }
                    }
                    match tc.name.as_str() {
                        "memory_write" | "memory_update" => {
                            wrote_memory_this_turn = true;
                            mutated_memory_in_batch = true;
                        }
                        "memory_delete" => {
                            mutated_memory_in_batch = true;
                        }
                        "workflow" => {
                            if serde_json::from_str::<Value>(&tc.arguments)
                                .ok()
                                .and_then(|v| v.get("action").and_then(|a| a.as_str()).map(|s| matches!(s, "save" | "optimize" | "record_run")))
                                .unwrap_or(false)
                            {
                                wrote_memory_this_turn = true;
                                mutated_memory_in_batch = true;
                            }
                        }
                        "credential" => {
                            if serde_json::from_str::<Value>(&tc.arguments)
                                .ok()
                                .and_then(|v| v.get("action").and_then(|a| a.as_str()).map(|s| matches!(s, "save" | "update" | "link" | "unlink" | "delete")))
                                .unwrap_or(false)
                            {
                                mutated_memory_in_batch = true;
                            }
                        }
                        "update_steps" => {
                            checklist_touched_this_turn = true;
                            let after_steps = self
                                .store
                                .get_session(session_id)
                                .ok()
                                .flatten()
                                .map(|s| s.steps)
                                .unwrap_or_default();
                            let before_empty = pre_update_snapshot
                                .as_ref()
                                .is_some_and(|s| s.is_empty());
                            let after_active =
                                kaede_core::steps::active_non_memory_leaf_id(&after_steps);
                            if pending_closed_leaf {
                                completed_leaf_in_batch = true;
                                work_tools_on_active_leaf = 0;
                                work_tools_before_plan = 0;
                                progress_epoch += 1;
                                active_leaf_id = after_active;
                            } else if before_empty && after_active.is_some() {
                                work_tools_on_active_leaf = work_tools_before_plan;
                                work_tools_before_plan = 0;
                                active_leaf_id = after_active;
                            } else if after_active != active_leaf_id {
                                work_tools_on_active_leaf = 0;
                                active_leaf_id = after_active;
                            }
                            if is_human_turn
                                && self.cfg.memory.enabled
                                && !monitor.workflow_consulted
                            {
                                let step_count = kaede_core::steps::tree_stats(&after_steps).total;
                                if step_count >= 3 {
                                    out.text.push_str(
                                        "\n[runtime] Workflows have not been consulted in this turn. \
                                         If this task relates to prior work or recurring flows, run `workflow(action=\"find\")` \
                                         and then `workflow(action=\"apply\", id=...)` or `workflow(action=\"none\", reason=...)`.",
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if skipped_dup {
                    monitor.observe_skipped_duplicate(&tc.name, &tc.arguments);
                } else if is_human_turn
                    && let Some(hint) = monitor.observe_tool(&tc.name, &tc.arguments, out.ok, &out.text)
                {
                    batch_hints.push(hint);
                }
                // Mirror the workflow consultation state into the daemon so the planning gate
                // (update_steps) can see it without re-parsing tool arguments.
                if is_human_turn && tc.name == "workflow" && out.ok {
                    let action = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                        .ok()
                        .and_then(|v| v.get("action").and_then(|a| a.as_str()).map(str::to_string))
                        .unwrap_or_default();
                    if matches!(action.as_str(), "find" | "get" | "apply" | "none" | "list") {
                        let mut st = self.workflow_turn.lock().await;
                        st.entry(session_id.to_string()).or_default().consulted = true;
                    }
                }
                collected_media.extend(out.media.clone());
                let res_preview: String = out.text.chars().take(160).collect();
                ctrl.record_tool_result(&tc.name, out.ok);
                self.emit(ServerEvent::ToolResult {
                    session_id: session_id.to_string(),
                    run_id: run_id.clone(),
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    ok: out.ok,
                    preview: res_preview,
                    bytes: out.text.len(),
                    diff: out.diff.clone(),
                });
                self.emit_active_runs();

                self.store.append_message(
                    session_id,
                    "tool",
                    &out.text,
                    "",
                    &[],
                    Some(&tc.id),
                    Some(&tc.name),
                    &out.images,
                    None,
                    active_channel,
                )?;
            }

            // Refresh the trailing preflight context immediately after mid-turn memory/workflow/vault
            // mutations so subsequent steps inside this turn see the live revision instead of stale text.
            if mutated_memory_in_batch
                && self.cfg.memory.enabled
                && let Some(latest_user) = self.store.latest_user_prompt(session_id)
            {
                let project = self
                    .store
                    .get_session(session_id)
                    .ok()
                    .flatten()
                    .and_then(|s| project_id_for_cwd(&s.cwd));
                let active_workflows: Vec<String> = {
                    let st = self.workflow_turn.lock().await;
                    st.get(session_id)
                        .map(|s| s.active_ids())
                        .unwrap_or_default()
                };
                let refreshed_pf = self
                    .memory
                    .preflight_with_workflows("user", &latest_user, project.as_deref(), &active_workflows)
                    .await;
                matched_workflows = refreshed_pf
                    .as_ref()
                    .map(|p| p.matched_workflows.clone())
                    .unwrap_or_default();
                {
                    let mut st = self.workflow_turn.lock().await;
                    let entry = st.entry(session_id.to_string()).or_default();
                    entry.candidates = matched_workflows
                        .iter()
                        .map(|w| (w.id.clone(), w.title.clone()))
                        .collect();
                }
                let vault_hint = self.memory.vault_category_summary();
                let refreshed_ctx = build_turn_memory_gate(
                    &latest_user,
                    refreshed_pf.as_ref(),
                    vault_hint.as_deref(),
                    is_human_turn,
                    true,
                );
                let _ = self
                    .store
                    .update_latest_preflight_context(session_id, refreshed_ctx.as_deref());
                monitor.consulted_memory = true;
            }

            if !abort.load(Ordering::SeqCst)
                && !ctrl.has_pending_steer()
                && let Some(hint) = batch_hints.pop()
            {
                let _ = self.store.append_message(
                    session_id,
                    "system",
                    &hint,
                    "",
                    &[],
                    None,
                    None,
                    &[],
                    None,
                    ChannelKind::System,
                );
            }

            // Hard loop break: interrupt the turn immediately without auto-continuing.
            if let Some(lb) = monitor.take_loop_break() {
                let msg = build_loop_break_message(&lb);
                let _ = self.store.append_message(
                    session_id,
                    "assistant",
                    &msg,
                    "",
                    &[],
                    None,
                    None,
                    &[],
                    None,
                    active_channel,
                );
                self.emit(ServerEvent::Notice {
                    session_id: session_id.to_string(),
                    level: "warn".into(),
                    message: format!(
                        "Bucle detectado ({}): '{}' repetido {} veces. Turno interrumpido.",
                        lb.kind, lb.signature, lb.repeats
                    ),
                });
                final_text = msg;
                break;
            }

            if !abort.load(Ordering::SeqCst) {
                let post_tool_steers = ctrl.drain_steer();
                if !post_tool_steers.is_empty() {
                    active_channel = self
                        .inject_steer_batch(
                            session_id,
                            &run_id,
                            &ctrl,
                            None,
                            post_tool_steers,
                            &mut seen_tool_calls,
                        )
                        .await?;
                }
            }
        }

        // Check context threshold against the latest API step's true window occupancy.
        let latest_ctx = turn_usage.active_context_tokens();
        let limit = (self.cfg.prompt.context_window_tokens as f32
            * self.cfg.prompt.compact_threshold_ratio) as u64;
        if limit > 0 && latest_ctx > limit {
            let _ = self.compact_session(session_id).await;
        }

        if abort.load(Ordering::SeqCst) {
            registry.jobs().mark_session_finished_reported(session_id).await;
            let _ = self.store.repair_dangling_tool_calls(session_id);
            if matches!(
                self.store.tail_role(session_id).ok().flatten().as_deref(),
                Some("user") | Some("tool")
            ) {
                let _ = self.store.append_message(
                    session_id,
                    "assistant",
                    "[Turno detenido por el usuario (/abort).]",
                    "",
                    &[],
                    None,
                    None,
                    &[],
                    None,
                    active_channel,
                );
            }
        }
        let _ = self.store.reset_resume_attempts(session_id);
        let _ = self.store.mark_turn_in_progress(session_id, false);
        self.prune_idle_session_state().await;

        if let Some(updated) = self.store.get_session(session_id)? {
            self.emit(ServerEvent::SessionUpdated {
                session: updated.clone(),
            });
            self.emit(ServerEvent::TurnComplete {
                session_id: session_id.to_string(),
                run_id: run_id.clone(),
                source_channel: active_channel,
                route: updated.route,
                final_text: final_text.clone(),
                media: collected_media,
                usage: turn_usage,
            });
        }

        // NOTE: matched workflows are NOT auto-counted as runs anymore. `workflow_runs` used to be
        // incremented for every candidate surfaced by preflight, whether it was used or not, which
        // made the counter meaningless. Usage is now confirmed explicitly via `workflow(confirm)`.

        if self.cfg.memory.enabled
            && self.cfg.memory.auto_learn
            && !(monitor.wrote_workflow && monitor.wrote_memory)
            && (used_tools || user_text.len() > 80)
        {
            let app_clone = Arc::clone(self);
            let user_copy = user_text.to_string();
            let reply_copy = final_text.clone();
            let sid_copy = session_id.to_string();
            let trace_copy = monitor.action_trace.clone();
            let fails_copy = monitor.failures_summary.clone();
            tokio::spawn(async move {
                if let Err(err) = app_clone
                    .extract_and_store_learnings(
                        &sid_copy,
                        &user_copy,
                        &reply_copy,
                        &trace_copy,
                        &fails_copy,
                    )
                    .await
                {
                    tracing::debug!(error = %err, "background auto_learn skipped");
                }
            });
        }

        Ok(final_text)
    }

    /// Reclaim idle per-session map entries so long-running daemons stay bounded.
    /// Locks/abort flags are removed only when `strong_count == 1` (no task holds a clone).
    async fn prune_idle_session_state(&self) {
        {
            let mut locks = self.session_locks.lock().await;
            if locks.len() > 64 {
                locks.retain(|_, v| Arc::strong_count(v) > 1);
            }
        }
        {
            let mut flags = self.abort_flags.lock().await;
            if flags.len() > 64 {
                flags.retain(|_, v| Arc::strong_count(v) > 1);
            }
        }
        {
            let mut wf = self.workflow_turn.lock().await;
            if wf.len() > 128 {
                let active_sids: HashSet<String> = self
                    .list_active_runs()
                    .into_iter()
                    .map(|r| r.session_id)
                    .collect();
                wf.retain(|sid, _| {
                    if active_sids.contains(sid) {
                        return true;
                    }
                    self.store
                        .get_session(sid)
                        .ok()
                        .flatten()
                        .is_some_and(|s| kaede_core::steps::has_open_non_memory_nodes(&s.steps))
                });
            }
        }
        {
            let mut subs = self.subagent_records.lock().await;
            const MAX_FINISHED_SUBAGENTS: usize = 64;
            let finished: Vec<(String, String)> = subs
                .iter()
                .filter(|(_, r)| matches!(r.info.status, SubagentStatus::Killed))
                .map(|(k, r)| {
                    let ts = r
                        .info
                        .finished_at
                        .clone()
                        .unwrap_or_else(|| r.info.started_at.clone());
                    (k.clone(), ts)
                })
                .collect();
            if finished.len() > MAX_FINISHED_SUBAGENTS {
                let mut sorted = finished;
                sorted.sort_by(|a, b| a.1.cmp(&b.1));
                let drop_n = sorted.len() - MAX_FINISHED_SUBAGENTS;
                for (id, _) in sorted.into_iter().take(drop_n) {
                    subs.remove(&id);
                }
            }
        }
    }

    fn flush_pending_tool_images(
        &self,
        out: &mut Vec<ChatMessage>,
        pending: &mut Vec<(String, ImageAttachment)>,
    ) {
        if pending.is_empty() {
            return;
        }
        if !self.cfg.provider.supports_vision {
            pending.clear();
            return;
        }
        let items = std::mem::take(pending);
        let sources: Vec<String> = items.iter().map(|(_, i)| i.label().to_string()).collect();
        let imgs: Vec<ImageAttachment> = items.into_iter().map(|(_, i)| i).collect();
        let header = format!(
            "Attached image(s) from tool output ({}):",
            sources.join(", ")
        );
        let content = self.encode_message_content(header, &imgs, true);
        out.push(ChatMessage {
            role: "user".to_string(),
            content: Some(content),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }

    fn encode_message_content(
        &self,
        text_body: String,
        images: &[ImageAttachment],
        inline_images: bool,
    ) -> MessageContent {
        if images.is_empty() || !self.cfg.provider.supports_vision {
            return MessageContent::Text(text_body);
        }
        // Only raster images can be inlined; documents/audio/video stay as local paths in the text.
        let raster: Vec<&ImageAttachment> = images.iter().filter(|i| i.is_raster_image()).collect();
        if raster.is_empty() {
            return MessageContent::Text(text_body);
        }
        if !inline_images {
            let names: Vec<&str> = raster.iter().map(|i| i.label()).collect();
            let note = format!(
                "[Earlier image(s) omitted from payload: {}. Re-read with view_image/read_file if needed.]",
                names.join(", ")
            );
            let combined = if text_body.trim().is_empty() {
                note
            } else {
                format!("{text_body}\n{note}")
            };
            return MessageContent::Text(combined);
        }
        let mut parts = Vec::new();
        if !text_body.trim().is_empty() {
            parts.push(ContentPart::Text { text: text_body });
        }
        for img in raster {
            match encode_image_attachment(img, self.cfg.prompt.vision_max_dim) {
                Ok(url) => parts.push(ContentPart::ImageUrl {
                    image_url: ImageUrlRef { url },
                }),
                Err(err) => {
                    parts.push(ContentPart::Text {
                        text: format!("[Failed to attach image {}: {err}]", img.source),
                    });
                }
            }
        }
        MessageContent::Parts(parts)
    }

    async fn resolve_reasoning_effort(&self, model: &str) -> Option<String> {
        if !self.cfg.provider.supports_reasoning {
            return None;
        }
        let setting = self.active_reasoning_setting();
        if setting == "auto" {
            let caps = self.ensure_reasoning_caps(model, false).await;
            return caps.highest_effort;
        }
        // Honor explicit user override, unless API metadata proved this model does not reason.
        if let Some(caps) = self.llm.get_reasoning_caps(model)
            && !caps.supports_reasoning
        {
            return None;
        }
        normalized_reasoning_effort(&setting).map(str::to_string)
    }

    async fn prepare_bounded_request(
        &self,
        session_id: &str,
        system_prompt: &str,
        model: &str,
        tools: &[kaede_llm::ToolDefinition],
        history: &[StoredMessage],
    ) -> anyhow::Result<CompletionRequest> {
        let effort = self.resolve_reasoning_effort(model).await;
        let style = self.llm.reasoning_param_style(model);
        for max_imgs in [2usize, 1usize, 0usize] {
            let msgs = self.build_api_messages_for_model(
                system_prompt,
                history,
                model,
                effort.as_deref(),
                max_imgs,
            );
            let bytes = measure_payload_bytes(
                model,
                &msgs,
                tools,
                self.cfg.provider.temperature,
                self.cfg.provider.max_tokens,
                effort.as_deref(),
                style,
            );
            if bytes <= MAX_HTTP_PAYLOAD_BYTES {
                return Ok(CompletionRequest {
                    model: model.to_string(),
                    messages: msgs,
                    tools: tools.to_vec(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                    reasoning_effort: effort,
                });
            }
        }

        let _ = self.compact_session(session_id).await;
        let fresh_hist = self.store.get_messages(session_id, None)?;
        for max_imgs in [1usize, 0usize] {
            let mut msgs = self.build_api_messages_for_model(
                system_prompt,
                &fresh_hist,
                model,
                effort.as_deref(),
                max_imgs,
            );
            let bytes = measure_payload_bytes(
                model,
                &msgs,
                tools,
                self.cfg.provider.temperature,
                self.cfg.provider.max_tokens,
                effort.as_deref(),
                style,
            );
            if bytes <= MAX_HTTP_PAYLOAD_BYTES {
                return Ok(CompletionRequest {
                    model: model.to_string(),
                    messages: msgs,
                    tools: tools.to_vec(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                    reasoning_effort: effort,
                });
            }
            if max_imgs == 0 {
                let (before, after, clips) = fit_messages_to_payload_budget(
                    &mut msgs,
                    model,
                    tools,
                    self.cfg.provider.temperature,
                    self.cfg.provider.max_tokens,
                    effort.as_deref(),
                    style,
                    MAX_HTTP_PAYLOAD_BYTES,
                );
                if clips > 0 {
                    tracing::warn!(
                        session_id,
                        before_bytes = before,
                        after_bytes = after,
                        budget_bytes = MAX_HTTP_PAYLOAD_BYTES,
                        clips,
                        "truncated oversized message text to fit HTTP payload budget"
                    );
                }
                return Ok(CompletionRequest {
                    model: model.to_string(),
                    messages: msgs,
                    tools: tools.to_vec(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                    reasoning_effort: effort,
                });
            }
        }
        unreachable!()
    }

    /// Compute the `reasoning_content` field to emit on a historical assistant message.
    ///
    /// Keeps genuine, non-degenerate, bounded CoT inside the active user turn for
    /// multi-step deduction, and uses a 1-space sentinel on older turns, empty legacy
    /// DB rows, or filtered degenerate loops so models like DeepSeek V4.1 Flash 1214
    /// never silently drop into non-reasoning mode. Returns `None` when reasoning is
    /// disabled or the provider previously rejected `reasoning_content` on input.
    fn assistant_reasoning_for_api(
        &self,
        model: &str,
        raw_reasoning: &str,
        in_active_turn: bool,
        reasoning_active: bool,
    ) -> Option<String> {
        if !reasoning_active || self.llm.strips_reasoning_history(model) {
            return None;
        }
        if in_active_turn {
            let trimmed = raw_reasoning.trim();
            if !trimmed.is_empty() && !reasoning_is_degenerate(trimmed) {
                return Some(clip_reasoning_for_history(
                    trimmed,
                    ACTIVE_TURN_REASONING_MAX_CHARS,
                ));
            }
        }
        Some(REASONING_HISTORY_SENTINEL.to_string())
    }

    fn build_api_messages(&self, system_prompt: &str, history: &[StoredMessage]) -> Vec<ChatMessage> {
        self.build_api_messages_with_image_limit(system_prompt, history, 2)
    }

    fn build_api_messages_with_image_limit(
        &self,
        system_prompt: &str,
        history: &[StoredMessage],
        max_inline_images: usize,
    ) -> Vec<ChatMessage> {
        let model = self.active_model();
        let effort = self.current_effective_reasoning_sync(&model);
        self.build_api_messages_for_model(
            system_prompt,
            history,
            &model,
            effort.as_deref(),
            max_inline_images,
        )
    }

    fn build_api_messages_for_model(
        &self,
        system_prompt: &str,
        history: &[StoredMessage],
        model: &str,
        reasoning_effort: Option<&str>,
        max_inline_images: usize,
    ) -> Vec<ChatMessage> {
        let reasoning_active = reasoning_effort
            .and_then(normalized_reasoning_effort)
            .is_some_and(|e| e != "none");
        let latest_user_idx = history.iter().rposition(|m| m.role == "user");
        let inline_threshold_idx = if max_inline_images == 0 {
            usize::MAX
        } else {
            history
                .iter()
                .enumerate()
                .filter(|(_, m)| (m.role == "user" || m.role == "tool") && !m.images.is_empty())
                .rev()
                .nth(max_inline_images - 1)
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let mut out = Vec::with_capacity(history.len() + 4);
        out.push(ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(system_prompt.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        let latest_preflight_idx = history.iter().rposition(|m| {
            m.role == "user"
                && m.preflight_context
                    .as_deref()
                    .is_some_and(|c| !c.trim().is_empty())
        });
        let latest_monitor_idx = history.iter().rposition(|m| {
            m.role == "system" && m.content.starts_with("[System Progress Monitor]")
        });

        let mut pending_tool_images: Vec<(String, ImageAttachment)> = Vec::new();
        for (idx, msg) in history.iter().enumerate() {
            if msg.role == "system"
                && msg.content.starts_with("[System Progress Monitor]")
                && Some(idx) != latest_monitor_idx
            {
                continue;
            }
            if msg.role == "tool" {
                let mut text_body = msg.content.clone();
                let raster: Vec<&ImageAttachment> =
                    msg.images.iter().filter(|i| i.is_raster_image()).collect();
                if !raster.is_empty() && self.cfg.provider.supports_vision {
                    if idx >= inline_threshold_idx {
                        for img in raster {
                            pending_tool_images.push((msg.tool_name.clone().unwrap_or_default(), img.clone()));
                        }
                    } else {
                        let names: Vec<&str> = raster.iter().map(|i| i.label()).collect();
                        text_body.push_str(&format!(
                            "\n[Earlier image(s) omitted from payload: {}. Re-read with view_image/read_file if needed.]",
                            names.join(", ")
                        ));
                    }
                }
                out.push(ChatMessage {
                    role: msg.role.clone(),
                    content: Some(MessageContent::Text(text_body)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: msg.tool_call_id.as_deref().map(collapse_repeated_call_id),
                    name: msg.tool_name.clone(),
                });
                continue;
            }

            // Flush any queued tool image attachments after the contiguous tool result block.
            self.flush_pending_tool_images(&mut out, &mut pending_tool_images);

            let text_body = msg.content.clone();

            let content = if msg.role == "user" && !msg.images.is_empty() {
                Some(self.encode_message_content(text_body, &msg.images, idx >= inline_threshold_idx))
            } else {
                Some(MessageContent::Text(text_body))
            };

            let api_tool_calls = if msg.tool_calls.is_empty() {
                None
            } else {
                Some(
                    msg.tool_calls
                        .iter()
                        .map(|tc| ApiToolCall {
                            id: collapse_repeated_call_id(&tc.id),
                            kind: "function".to_string(),
                            function: ApiToolFunction {
                                name: tc.name.clone(),
                                arguments: tc.arguments.clone(),
                            },
                        })
                        .collect(),
                )
            };

            let reasoning_content = if msg.role == "assistant" {
                let in_active_turn = latest_user_idx.is_some_and(|u| idx > u);
                self.assistant_reasoning_for_api(
                    model,
                    &msg.reasoning,
                    in_active_turn,
                    reasoning_active,
                )
            } else {
                None
            };

            out.push(ChatMessage {
                role: msg.role.clone(),
                content,
                reasoning_content,
                tool_calls: api_tool_calls,
                tool_call_id: msg.tool_call_id.as_deref().map(collapse_repeated_call_id),
                name: msg.tool_name.clone(),
            });

            // Anclar la memoria del turno justo despues del mensaje de usuario actual:
            // asi permanece estable como prefijo cacheable entre tool calls y nunca se
            // re-inyecta tras cada tool como si fuera una directiva nueva.
            if Some(idx) == latest_preflight_idx
                && let Some(ref pre) = msg.preflight_context
            {
                let text = if pre.starts_with("<kaede_memory") {
                    pre.clone()
                } else {
                    format!("<kaede_memory>\n{pre}\n</kaede_memory>")
                };
                out.push(ChatMessage {
                    role: "system".to_string(),
                    content: Some(MessageContent::Text(text)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            }
        }
        self.flush_pending_tool_images(&mut out, &mut pending_tool_images);

        ensure_matching_tool_responses(out)
    }

    /// Build the continuation prompt injected into a session that was cut off by a restart.
    fn build_resume_prompt(info: &InterruptedSession, attempt: u32, recent_actions: &[String]) -> String {
        let exe_meta = std::env::current_exe()
            .ok()
            .and_then(|p| std::fs::metadata(&p).ok().map(|m| (p, m)))
            .and_then(|(p, m)| {
                m.modified().ok().map(|t| {
                    let dt: DateTime<Local> = t.into();
                    format!("{} (compilado {})", p.display(), dt.format("%Y-%m-%d %H:%M:%S"))
                })
            })
            .unwrap_or_else(|| "kaede".to_string());

        let mut lines = Vec::new();
        lines.push("[Reinicio del daemon]".to_string());
        lines.push(format!(
            "El servicio kaede-agentd se reinició y esta reanudación ya corre dentro del nuevo proceso (PID={}, binario={}).",
            std::process::id(),
            exe_meta
        ));
        lines.push(format!(
            "Sesión: \"{}\" | CWD: {} | Motivo: {}.",
            info.title, info.cwd, info.reason
        ));
        lines.push(format!(
            "Último mensaje persistido: rol '{}' (sesión actualizada {}{}).",
            info.last_role,
            local_timestamp(&info.updated_at),
            if attempt > 1 {
                format!(", intento de reanudación #{attempt}")
            } else {
                String::new()
            }
        ));
        if !recent_actions.is_empty() {
            lines.push("Últimas acciones registradas antes del corte:".to_string());
            lines.extend(recent_actions.iter().cloned());
        }
        if !info.pending_steps.is_empty() {
            lines.push("Checklist pendiente:".to_string());
            let tree = kaede_core::steps::render_tree_lines(
                &info.pending_steps,
                &TreeRenderOpts {
                    pending_only: true,
                    show_ids: true,
                    show_branch_counts: true,
                    max_title_chars: 0,
                    max_lines: None,
                    max_chars: None,
                },
            );
            lines.extend(tree.lines);
        }
        lines.push(String::new());
        lines.push(
            "Retoma la tarea exactamente donde quedó sin repetir trabajo:".to_string(),
        );
        lines.push(
            "1. Si la herramienta cortada fue un reinicio/stop de kaede-agentd, este turno YA está dentro del nuevo proceso: NO vuelvas a reiniciar ni recompilar salvo que falte aplicar cambios nuevos."
                .to_string(),
        );
        lines.push(
            "2. Comprueba primero en un paso breve el estado real (git status, archivos, servicio o dispositivo) respecto a las últimas acciones listadas."
                .to_string(),
        );
        lines.push(
            "3. No repitas compilaciones, despliegues ni pruebas que ya hayan terminado antes del corte."
                .to_string(),
        );
        lines.push(
            "4. Actualiza el checklist con update_steps y continúa solo con los pasos que realmente faltan."
                .to_string(),
        );
        lines.join("\n")
    }

    /// Resume every session that was mid-flight when the daemon last stopped.
    ///
    /// Runs sequentially after a short delay so channel adapters can reconnect first.
    pub async fn resume_interrupted_sessions(self: &Arc<Self>) -> anyhow::Result<usize> {
        if !self.cfg.daemon.resume_on_start {
            tracing::info!("resume_on_start disabled; skipping interrupted-session recovery");
            return Ok(0);
        }
        let candidates = self
            .store
            .list_interrupted_sessions(self.cfg.daemon.resume_max_attempts)?;
        if candidates.is_empty() {
            tracing::info!("no interrupted sessions to resume");
            return Ok(0);
        }
        let total = candidates.len();
        let selected: Vec<InterruptedSession> = if self.cfg.daemon.resume_max_sessions == 0 {
            candidates
        } else {
            candidates
                .into_iter()
                .take(self.cfg.daemon.resume_max_sessions)
                .collect()
        };
        tracing::info!(
            found = total,
            resuming = selected.len(),
            "resuming interrupted sessions after restart"
        );

        let mut resumed = 0usize;
        for info in selected {
            if self.is_session_running(&info.session_id).await {
                tracing::info!(session = %info.session_id, "session already running; skipping resume");
                continue;
            }
            // A reboot step requested before the restart is complete once the
            // machine is back: close it here, from the persisted intent, so the
            // agent never has to remember it or mark it by hand.
            if let Ok(Some(sess)) = self.store.get_session(&info.session_id)
                && sess.steps.iter().any(|step| {
                    kaede_tools::power_tool::power_step(&step.title)
                        == Some(kaede_tools::power_tool::PowerAction::Reboot)
                        && step
                            .note
                            .as_deref()
                            .is_some_and(|n| n.starts_with("Solicitado:"))
                        && matches!(step.status, StepStatus::Pending | StepStatus::InProgress)
                })
            {
                let mut patched = sess.steps.clone();
                for step in &mut patched {
                    let is_reboot = kaede_tools::power_tool::power_step(&step.title)
                        == Some(kaede_tools::power_tool::PowerAction::Reboot);
                    let was_requested = step
                        .note
                        .as_deref()
                        .is_some_and(|n| n.starts_with("Solicitado:"));
                    if is_reboot
                        && was_requested
                        && matches!(step.status, StepStatus::Pending | StepStatus::InProgress)
                    {
                        step.status = StepStatus::Done;
                        step.note = Some(
                            "Reinicio completado: el equipo arrancó y el plan continuó.".to_string(),
                        );
                    }
                }
                match self.persist_steps(&info.session_id, &patched) {
                    Ok(()) => tracing::info!(
                        session = %info.session_id,
                        "reboot step closed after the machine came back"
                    ),
                    Err(err) => tracing::warn!(
                        session = %info.session_id,
                        error = %err,
                        "could not close the reboot step"
                    ),
                }
            }
            if let Ok(repaired) = self.store.repair_dangling_tool_calls(&info.session_id)
                && repaired > 0
            {
                tracing::info!(
                    session = %info.session_id,
                    repaired,
                    "repaired dangling tool calls before resume"
                );
            }
            let attempt = match self.store.bump_resume_attempts(&info.session_id) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(session = %info.session_id, error = %err, "failed to bump resume counter");
                    1
                }
            };
            let resume_ch = self
                .store
                .last_user_channel(&info.session_id)
                .ok()
                .flatten()
                .unwrap_or(ChannelKind::System);
            let recent_actions = self
                .store
                .recent_turn_actions(&info.session_id, 6)
                .unwrap_or_default();
            let prompt = Self::build_resume_prompt(&info, attempt, &recent_actions);
            self.emit(ServerEvent::Notice {
                session_id: info.session_id.clone(),
                level: "warn".to_string(),
                message: format!(
                    "Daemon reiniciado: reanudando sesión '{}' ({})",
                    info.title, info.reason
                ),
            });
            let app = Arc::clone(self);
            let sid = info.session_id.clone();
            let title = info.title.clone();
            // Se registra el arranque ANTES de esperar al turno. El log de
            // "resumed" solo se emitia cuando el turno entero terminaba, asi que
            // una reanudacion que duraba minutos parecia no haber ocurrido
            // nunca. Con este log el journal siempre muestra que arranco.
            tracing::info!(
                session = %sid,
                channel = %resume_ch,
                title = %title,
                attempt,
                "resuming interrupted session now"
            );
            tokio::spawn(async move {
                // NO se envuelve en `tokio::time::timeout`: `submit_user_message`
                // no retorna hasta que el turno ENTERO termina, asi que un timeout
                // aqui no detecta un cuelgue, mata el turno a mitad de camino.
                // Paso exactamente eso: el turno arrancaba bien, trabajaba 2 min y
                // el timeout lo abortaba dejando la tarea sin terminar.
                //
                // En su lugar se vigila el PROGRESO: un monitor aparte mira si la
                // sesion sigue escribiendo mensajes. Si se estanca, deja un aviso
                // en el log pero NO toca el turno (puede estar en un bash largo).
                let stall_secs = app.cfg.daemon.resume_stall_secs;
                let monitor = if stall_secs > 0 {
                    let app_w = Arc::clone(&app);
                    let sid_w = sid.clone();
                    Some(tokio::spawn(async move {
                        let mut last_seen = app_w
                            .store
                            .get_messages(&sid_w, Some(1))
                            .ok()
                            .and_then(|m| m.last().map(|x| x.id))
                            .unwrap_or(0);
                        let mut idle = 0u64;
                        loop {
                            tokio::time::sleep(Duration::from_secs(30)).await;
                            let now_id = app_w
                                .store
                                .get_messages(&sid_w, Some(1))
                                .ok()
                                .and_then(|m| m.last().map(|x| x.id))
                                .unwrap_or(last_seen);
                            if now_id != last_seen {
                                last_seen = now_id;
                                idle = 0;
                                continue;
                            }
                            idle += 30;
                            if idle >= stall_secs {
                                tracing::warn!(
                                    session = %sid_w,
                                    idle_secs = idle,
                                    "resumed session has produced no new messages; turn still alive"
                                );
                                idle = 0;
                            }
                        }
                    }))
                } else {
                    None
                };
                let outcome = app
                    .submit_user_message(&sid, &prompt, Vec::new(), resume_ch, None)
                    .await;
                if let Some(h) = monitor {
                    h.abort();
                }
                match outcome {
                    Ok(_) => tracing::info!(
                        session = %sid,
                        channel = %resume_ch,
                        "interrupted session resumed"
                    ),
                    Err(err) => tracing::warn!(
                        session = %sid,
                        channel = %resume_ch,
                        error = %err,
                        "failed to resume interrupted session"
                    ),
                }
            });
            resumed += 1;
            // Stagger starts so we do not open every session's LLM stream at once.
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        Ok(resumed)
    }

    pub async fn compact_session(&self, session_id: &str) -> anyhow::Result<usize> {
        let msgs = self.store.get_messages(session_id, None)?;
        let keep = self.cfg.prompt.keep_recent_messages.max(4);
        if msgs.len() <= keep + 2 {
            return Ok(0);
        }
        let older_slice = &msgs[..msgs.len() - keep];
        let transcript: String = older_slice
            .iter()
            .map(|m| {
                let snippet: String = m.content.chars().take(400).collect();
                format!("[{}] {}: {}", m.source_channel, m.role, snippet)
            })
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!(
            "Summarize the technical facts, file paths, decisions, and open tasks from this conversation excerpt concisely:\n\n{}",
            transcript.chars().take(24_000).collect::<String>()
        );
        let summary_res = self
            .llm
            .complete_text(
                &self.active_model(),
                vec![ChatMessage {
                    role: "user".into(),
                    content: Some(MessageContent::Text(prompt)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                0.1,
                1024,
            )
            .await?;

        self.store
            .compact_session_history(session_id, &summary_res.content, keep)
    }

    async fn extract_and_store_learnings(
        &self,
        session_id: &str,
        user_text: &str,
        assistant_text: &str,
        action_trace: &[String],
        failures_summary: &[String],
    ) -> anyhow::Result<()> {
        if assistant_text.trim().is_empty() || user_text.len() < 30 {
            return Ok(());
        }
        let learn_model = if self.cfg.memory.learn_model.trim().is_empty() {
            self.active_model()
        } else {
            self.cfg.memory.learn_model.clone()
        };
        let trace_block = if action_trace.is_empty() {
            String::new()
        } else {
            format!("\nTOOLS TRACE: {}", action_trace.join(" -> "))
        };
        let fail_block = if failures_summary.is_empty() {
            String::new()
        } else {
            format!("\nTOOL ERRORS SEEN: {}", failures_summary.join(" | "))
        };
        let prompt = format!(
            "Extract 0 to 2 durable technical facts, decisions, problems/fixes, or reusable workflows from this exchange. \
             Skip trivial chat or transient state. Never store passwords, tokens, or API keys in memory. Return ONLY a JSON array of objects with keys: \
             kind (fact|decision|problem|procedure|workflow|trace), summary, text, entities (array of strings), \
             and optionally for kind='workflow': steps (array of minimal atomic strings), trigger, avoid (array of strings).\n\n\
             USER: {}{trace_block}{fail_block}\nASSISTANT: {}",
            user_text.chars().take(1500).collect::<String>(),
            assistant_text.chars().take(2500).collect::<String>()
        );
        let res = self
            .llm
            .complete_text(
                &learn_model,
                vec![ChatMessage {
                    role: "user".into(),
                    content: Some(MessageContent::Text(prompt)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                0.1,
                800,
            )
            .await?;

        let trimmed = res.content.trim();
        let json_slice = trimmed
            .find('[')
            .and_then(|start| trimmed.rfind(']').map(|end| &trimmed[start..=end]))
            .unwrap_or("[]");
        let items: Vec<Value> = serde_json::from_str(json_slice).unwrap_or_default();
        for item in items.into_iter().take(2) {
            let kind = item
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("fact")
                .to_string();
            let summary = item
                .get("summary")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let entities: Vec<String> = item
                .get("entities")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if kind == "workflow" {
                let steps: Vec<String> = item
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let title = summary
                    .clone()
                    .unwrap_or_else(|| "Learned workflow".to_string());
                let trigger = item
                    .get("trigger")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                // Auto-learned workflows must be real, reusable procedures: at least 3 steps and
                // an explicit trigger (when the workflow applies). Without those they polluted the
                // collection with one-liners like ">-" or "Use get_code_snippet ...".
                if steps.len() >= 3 && !trigger.is_empty() {
                    let avoid: Vec<String> = item
                        .get("avoid")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let project = self
                        .store
                        .get_session(session_id)
                        .ok()
                        .flatten()
                        .and_then(|s| project_id_for_cwd(&s.cwd));
                    let scope = if project.is_some() {
                        "project".to_string()
                    } else {
                        "global".to_string()
                    };
                    let _ = self
                        .memory
                        .save_workflow(WorkflowSaveRequest {
                            title,
                            trigger,
                            steps,
                            observations: Vec::new(),
                            avoid,
                            entities,
                            tags: vec!["auto_learn".to_string()],
                            scope,
                            project,
                            reason: Some("Auto-learned from completed turn".to_string()),
                            source: Some(format!("session:{session_id}")),
                        })
                        .await;
                    continue;
                }
            }
            let Some(text) = item.get("text").and_then(|v| v.as_str()) else {
                continue;
            };
            if text.trim().len() < 20 {
                continue;
            }
            let _ = self
                .memory
                .write_node(WriteRequest {
                    kind,
                    text: text.to_string(),
                    summary,
                    scope: "global".to_string(),
                    project: None,
                    tags: vec!["auto_learn".to_string()],
                    entities,
                    links: Vec::new(),
                    supersedes_id: None,
                    source: Some(format!("session:{session_id}")),
                })
                .await;
        }
        Ok(())
    }
}

impl DaemonApp {
    async fn emit_subagent_state(&self, parent_session_id: &str) {
        let list = self.list_subagents_for_session(parent_session_id).await;
        self.emit(ServerEvent::SubagentUpdated {
            session_id: parent_session_id.to_string(),
            subagents: list,
        });
    }

    async fn run_subagent_loop(&self, sub_id: &str, model_override: Option<&str>) -> anyhow::Result<String> {
        let _permit = match self.subagent_sem.as_ref() {
            Some(sem) => Some(
                sem.acquire()
                    .await
                    .context("subagent semaphore closed")?,
            ),
            None => None,
        };

        let (parent_sid, workdir, enable_write, enable_mcp, enable_subagents, depth, abort) = {
            let guard = self.subagent_records.lock().await;
            let rec = guard.get(sub_id).with_context(|| format!("missing subagent '{sub_id}'"))?;
            (
                rec.info.parent_session_id.clone(),
                PathBuf::from(&rec.info.workdir),
                rec.enable_write,
                rec.enable_mcp,
                rec.enable_subagents,
                rec.depth,
                Arc::clone(&rec.abort),
            )
        };

        let registry = self.tool_registry().await;
        let tools = registry
            .tool_definitions_with_policy(ToolPolicy {
                depth,
                read_only: !enable_write,
                allow_mcp: enable_mcp,
                allow_subagents: enable_subagents && depth < 2,
            })
            .await;
        let model = model_override
            .map(str::to_string)
            .unwrap_or_else(|| self.active_model());

        let mut final_output = String::from("Subagent reached max iterations without final answer.");
        for _ in 0..120 {
            if abort.load(Ordering::SeqCst) {
                final_output = "[Subagent terminated]".to_string();
                break;
            }
            let mut msgs_snapshot = {
                let guard = self.subagent_records.lock().await;
                guard
                    .get(sub_id)
                    .map(|r| r.messages.clone())
                    .context("subagent removed during execution")?
            };
            let effort = self.resolve_reasoning_effort(&model).await;
            let style = self.llm.reasoning_param_style(&model);
            let reasoning_active = effort
                .as_deref()
                .and_then(normalized_reasoning_effort)
                .is_some_and(|e| e != "none");
            fit_messages_to_payload_budget(
                &mut msgs_snapshot,
                &model,
                &tools,
                self.cfg.provider.temperature,
                self.cfg.provider.max_tokens,
                effort.as_deref(),
                style,
                MAX_HTTP_PAYLOAD_BYTES,
            );

            let res = self
                .llm
                .stream_chat(
                    &CompletionRequest {
                        model: model.clone(),
                        messages: msgs_snapshot,
                        tools: tools.clone(),
                        temperature: self.cfg.provider.temperature,
                        max_tokens: self.cfg.provider.max_tokens,
                        reasoning_effort: effort,
                    },
                    None,
                )
                .await?;

            let api_calls = if res.tool_calls.is_empty() {
                None
            } else {
                Some(
                    res.tool_calls
                        .iter()
                        .map(|tc| ApiToolCall {
                            id: tc.id.clone(),
                            kind: "function".into(),
                            function: ApiToolFunction {
                                name: tc.name.clone(),
                                arguments: tc.arguments.clone(),
                            },
                        })
                        .collect(),
                )
            };
            let assistant_msg = ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text(res.content.clone())),
                reasoning_content: self.assistant_reasoning_for_api(
                    &model,
                    &res.reasoning,
                    true,
                    reasoning_active,
                ),
                tool_calls: api_calls,
                tool_call_id: None,
                name: None,
            };
            {
                let mut guard = self.subagent_records.lock().await;
                if let Some(rec) = guard.get_mut(sub_id) {
                    rec.messages.push(assistant_msg);
                }
            }

            if res.tool_calls.is_empty() {
                final_output = res.content;
                break;
            }

            let mut batch_images: Vec<(String, ImageAttachment)> = Vec::new();
            // Mismo criterio que el turno principal: un batch de solo lectura o
            // shell independiente corre en paralelo; si algo muta estado, en serie.
            let sub_parallel = self.cfg.tools.parallel_tool_calls
                && res.tool_calls.len() > 1
                && !abort.load(Ordering::SeqCst)
                && batch_is_parallel_safe(
                    &res.tool_calls
                        .iter()
                        .map(|tc| tc.name.as_str())
                        .collect::<Vec<_>>(),
                );
            let mut sub_outputs: Vec<Option<kaede_tools::ToolOutput>> =
                vec![None; res.tool_calls.len()];
            if sub_parallel {
                let mut futs = Vec::with_capacity(res.tool_calls.len());
                for (idx, tc) in res.tool_calls.iter().enumerate() {
                    let registry = Arc::clone(&registry);
                    let name = tc.name.clone();
                    let args = tc.arguments.clone();
                    let exec_ctx = ToolExecutionContext {
                        session_id: sub_id.to_string(),
                        cwd: workdir.clone(),
                        depth,
                        read_only: !enable_write,
                        allow_mcp: enable_mcp,
                        allow_subagents: enable_subagents && depth < 2,
                        cancel: None,
                    };
                    futs.push(async move {
                        let first = registry.execute(&name, &args, &exec_ctx).await;
                        let out = self
                            .recover_tool_failure(&name, &args, first, &exec_ctx, &registry)
                            .await;
                        (idx, out)
                    });
                }
                for (idx, out) in futures::future::join_all(futs).await {
                    sub_outputs[idx] = Some(out);
                }
            }
            for (idx, tc) in res.tool_calls.into_iter().enumerate() {
                if abort.load(Ordering::SeqCst) {
                    break;
                }
                let out = if let Some(pre) = sub_outputs[idx].take() {
                    pre
                } else {
                    let exec_ctx = ToolExecutionContext {
                        session_id: sub_id.to_string(),
                        cwd: workdir.clone(),
                        depth,
                        read_only: !enable_write,
                        allow_mcp: enable_mcp,
                        allow_subagents: enable_subagents && depth < 2,
                        cancel: None,
                    };
                    let first = registry.execute(&tc.name, &tc.arguments, &exec_ctx).await;
                    self.recover_tool_failure(&tc.name, &tc.arguments, first, &exec_ctx, &registry)
                        .await
                };
                for img in out.images {
                    batch_images.push((tc.name.clone(), img));
                }
                let tool_msg = ChatMessage {
                    role: "tool".into(),
                    content: Some(MessageContent::Text(out.text)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: Some(tc.id),
                    name: Some(tc.name),
                };
                let mut guard = self.subagent_records.lock().await;
                if let Some(rec) = guard.get_mut(sub_id) {
                    rec.messages.push(tool_msg);
                }
            }
            if !batch_images.is_empty() {
                let mut guard = self.subagent_records.lock().await;
                if let Some(rec) = guard.get_mut(sub_id) {
                    self.flush_pending_tool_images(&mut rec.messages, &mut batch_images);
                }
            }
        }

        let wt_info = {
            let mut guard = self.subagent_records.lock().await;
            let status = if abort.load(Ordering::SeqCst) {
                SubagentStatus::Killed
            } else {
                SubagentStatus::Waiting
            };
            let mut wt_meta = None;
            if let Some(rec) = guard.get_mut(sub_id) {
                rec.info.status = status;
                rec.info.finished_at = Some(Utc::now().to_rfc3339());
                rec.info.summary = Some(final_output.chars().take(240).collect());
                if let (Some(repo), Some(wt)) = (&rec.worktree_repo, &rec.worktree_path) {
                    wt_meta = Some((repo.clone(), wt.clone()));
                }
            }
            wt_meta
        };

        self.emit_subagent_state(&parent_sid).await;

        if let Some((repo, wt)) = wt_info {
            let wt_report = inspect_and_prune_worktree_if_clean(&repo, &wt).await;
            if !wt_report.is_empty() {
                return Ok(format!(
                    "[subagent_id={sub_id}]\n{final_output}\n\n[Worktree Status]\n{wt_report}"
                ));
            }
        }

        Ok(format!("[subagent_id={sub_id}]\n{final_output}"))
    }
}

/// Count non-memory nodes in a subtask subtree (used by the workflow gate).
fn count_non_memory_subtree(subtasks: &[StepItem]) -> usize {
    subtasks
        .iter()
        .map(|s| {
            let self_count = usize::from(!kaede_core::steps::is_memory_step(&s.title));
            self_count + count_non_memory_subtree(&s.subtasks)
        })
        .sum()
}

impl DaemonApp {
    fn persist_steps(&self, session_id: &str, steps: &[StepItem]) -> anyhow::Result<()> {
        // A finished plan is retired instead of being kept forever: leaving it
        // in place makes every later turn append to a list that no longer
        // describes the work, and the checklist grows without meaning.
        let steps = if plan_is_finished(steps) {
            &[][..]
        } else {
            steps
        };
        self.store.update_session_steps(session_id, steps)?;
        self.emit(ServerEvent::StepsUpdated {
            session_id: session_id.to_string(),
            steps: steps.to_vec(),
        });
        if let Some(updated) = self.store.get_session(session_id)? {
            self.emit(ServerEvent::SessionUpdated { session: updated });
        }
        self.emit_active_runs();
        Ok(())
    }
}

#[async_trait]
impl AgentCallbacks for DaemonApp {
    async fn update_steps(
        &self,
        session_id: &str,
        command: StepCommand,
    ) -> anyhow::Result<NormalizedSteps> {
        let policy = self.cfg.tools.step_policy();
        let existing = self
            .store
            .get_session(session_id)?
            .map(|s| s.steps)
            .unwrap_or_default();

        // Workflow gate: a brand-new plan with 3+ actionable nodes must first check whether a
        // saved workflow already solves this task. The command is rejected (not applied) until
        // the agent either consults workflows or declares that none applies.
        if let StepCommand::Set { ref steps } = command {
            let actionable = steps
                .iter()
                .map(|s| {
                    let self_count = usize::from(!kaede_core::steps::is_memory_step(&s.title));
                    self_count + count_non_memory_subtree(&s.subtasks)
                })
                .sum::<usize>();
            let (consulted, candidates) = self
                .workflow_turn
                .lock()
                .await
                .get(session_id)
                .map(|s| (s.consulted, s.candidates.clone()))
                .unwrap_or((false, Vec::new()));
            if actionable >= 3 && !consulted {
                let cand_block = if candidates.is_empty() {
                    String::new()
                } else {
                    let lines: Vec<String> = candidates
                        .iter()
                        .map(|(id, title)| format!("- '{title}' (id={id})"))
                        .collect();
                    format!("\nCandidatos que el preflight ya trajo:\n{}", lines.join("\n"))
                };
                anyhow::bail!(
                    "[workflow gate] Antes de fijar el plan: llama `workflow(action=\"find\", query=\"<resumen de la tarea>\")`. \
                     Si algún candidato aplica, `workflow(action=\"apply\", id=...)` materializa sus pasos en el checklist. \
                     Si ninguno aplica, `workflow(action=\"none\", reason=\"...\")` y continúa con tu plan.{cand_block}"
                );
            }
        }

        // Deterministic verification: when a node created by `workflow(apply)` is being closed as
        // `done`, run its `verify` clause BEFORE accepting the transition. A failing check rejects
        // the whole command; a passing one stamps the evidence into the closing note.
        let mut command = command;
        if let StepCommand::UpdateNodes { ref mut updates } = command {
            // A node can belong to ANY of the workflows applied this turn, so the
            // owning binding is resolved per node instead of assuming one workflow.
            let bindings = {
                let st = self.workflow_turn.lock().await;
                st.get(session_id)
                    .map(|s| s.bindings.clone())
                    .unwrap_or_default()
            };
            for patch in updates.iter_mut() {
                if patch.status != Some(kaede_core::protocol::StepStatus::Done) {
                    continue;
                }
                let Some(binding) = bindings
                    .iter()
                    .find(|b| b.nodes.iter().any(|n| n == &patch.target))
                else {
                    continue;
                };
                let wf_id = binding.id.clone();
                let applied_nodes = binding.nodes.clone();
                let verifies = self.memory.get_workflow_verifies(&wf_id).await.unwrap_or_default();
                let Some(idx) = applied_nodes.iter().position(|n| n == &patch.target) else {
                    continue;
                };
                let Some(Some(verify)) = verifies.get(idx) else {
                    continue;
                };
                match crate::verify::run_verify(verify).await {
                    Ok(()) => {
                        let tag = crate::verify::evidence_tag(verify);
                        let note = patch.note.clone().unwrap_or_default();
                        patch.note = Some(format!("[{tag}] {note}").trim().to_string());
                    }
                    Err(reason) => {
                        anyhow::bail!(
                            "[verify failed] Paso {} '{}': {}. Corrige el paso o, si el check del workflow está mal, `workflow(action=\"optimize\", id=\"{}\", reason=\"check obsoleto: ...\")`.",
                            idx + 1,
                            applied_nodes.get(idx).cloned().unwrap_or_default(),
                            reason,
                            wf_id
                        );
                    }
                }
            }
        }

        let normalized = kaede_core::steps::apply_step_command(existing, command, &policy)
            .map_err(|err| anyhow::anyhow!(err))?;
        self.persist_steps(session_id, &normalized.steps)?;
        Ok(normalized)
    }

    async fn apply_workflow(
        &self,
        session_id: &str,
        workflow_id: &str,
        parent_id: Option<&str>,
        prepend: bool,
    ) -> anyhow::Result<String> {
        let wf = self
            .memory
            .get_workflow(workflow_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("No workflow found with id '{workflow_id}'."))?;
        let steps: Vec<String> = wf
            .text
            .lines()
            .skip_while(|l| !l.trim_start().starts_with("Steps:"))
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.is_empty()
                    && !t.starts_with("Observations")
                    && !t.starts_with("Avoid")
            })
            .map(|l| {
                let t = l.trim();
                let t = t.split_once('.').map(|(_, r)| r.trim()).unwrap_or(t);
                t.to_string()
            })
            .filter(|s| !s.is_empty())
            .collect();
        if steps.is_empty() {
            anyhow::bail!("Workflow '{workflow_id}' has no steps to apply.");
        }
        let policy = self.cfg.tools.step_policy();
        let existing = self
            .store
            .get_session(session_id)?
            .map(|s| s.steps)
            .unwrap_or_default();
        let items: Vec<kaede_core::protocol::StepItem> = steps
            .iter()
            .map(|s| kaede_core::protocol::StepItem::new(s.clone(), kaede_core::protocol::StepStatus::Pending))
            .collect();

        // A workflow is a procedure for ONE step, not a replacement for the
        // whole plan. When a checklist already exists, its steps are nested
        // under the requested task (or the active one), so "step 4 is compiling
        // this app" expands into the compile sublist while the rest of the plan
        // stays intact. `prepend` puts the procedure at the FRONT of that task's
        // subtasks, which is how a workflow that must run first (unlock the
        // machine before anything else) gets scheduled ahead of the plan.
        let has_plan = kaede_core::steps::has_open_non_memory_nodes(&existing);
        let target_parent = match parent_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(pid) => Some(pid.to_string()),
            None => kaede_core::steps::active_node_info(&existing).map(|a| a.id),
        };
        let command = if has_plan {
            match target_parent {
                Some(pid) => StepCommand::AddSubtasks {
                    parent_id: Some(pid),
                    steps: items,
                    prepend,
                },
                None => StepCommand::Set { steps: items },
            }
        } else {
            StepCommand::Set { steps: items }
        };
        let nested = matches!(command, StepCommand::AddSubtasks { .. });
        let existing_ids: std::collections::HashSet<String> = {
            fn walk(items: &[kaede_core::protocol::StepItem], out: &mut std::collections::HashSet<String>) {
                for it in items {
                    if let Some(id) = it.id.clone() {
                        out.insert(id);
                    }
                    walk(&it.subtasks, out);
                }
            }
            let mut set = std::collections::HashSet::new();
            walk(&existing, &mut set);
            set
        };
        let normalized = kaede_core::steps::apply_step_command(existing, command, &policy)
            .map_err(|err| anyhow::anyhow!(err))?;
        self.persist_steps(session_id, &normalized.steps)?;
        // Only the nodes this apply created belong to the binding: the rest of the
        // tree was already there and must not be judged as part of this workflow.
        let mut node_ids: Vec<String> = Vec::new();
        let mut node_titles: Vec<String> = Vec::new();
        {
            fn walk(
                items: &[kaede_core::protocol::StepItem],
                existing_ids: &std::collections::HashSet<String>,
                ids: &mut Vec<String>,
                titles: &mut Vec<String>,
            ) {
                for it in items {
                    if let Some(id) = it.id.clone()
                        && !existing_ids.contains(&id)
                    {
                        ids.push(id);
                        titles.push(it.title.clone());
                    }
                    walk(&it.subtasks, existing_ids, ids, titles);
                }
            }
            walk(&normalized.steps, &existing_ids, &mut node_ids, &mut node_titles);
        }
        let mut state = self.workflow_turn.lock().await;
        let entry = state.entry(session_id.to_string()).or_default();
        entry.consulted = true;
        entry.bind(WorkflowBinding {
            id: wf.id.clone(),
            revision: wf.revision,
            nodes: node_ids,
            titles: node_titles,
        });
        let in_play = entry.bindings.len();
        Ok(format!(
            "Applied workflow '{}' (id={}, rev={}): {} steps materialized {} into the checklist.\n{} workflows now in play this turn.\n{}",
            wf.title,
            wf.id,
            wf.revision,
            steps.len(),
            if nested {
                if prepend {
                    "at the start of the target task's subtasks"
                } else {
                    "as subtasks of the target task"
                }
            } else {
                "as the checklist"
            },
            in_play,
            normalized.format_summary()
        ))
    }

    async fn workflow_consulted(&self, session_id: &str) -> bool {
        self.workflow_turn
            .lock()
            .await
            .get(session_id)
            .map(|s| s.consulted)
            .unwrap_or(false)
    }

    async fn mark_workflow_none(&self, session_id: &str, reason: &str) -> anyhow::Result<String> {
        let mut state = self.workflow_turn.lock().await;
        let entry = state.entry(session_id.to_string()).or_default();
        entry.consulted = true;
        Ok(format!(
            "No workflow applies this turn ({reason}). Continue with your own plan."
        ))
    }

    async fn ask_question(
        &self,
        session_id: &str,
        context: Option<String>,
        questions: Vec<QuestionSpec>,
    ) -> anyhow::Result<String> {
        let qid = Uuid::new_v4().to_string()[..8].to_string();
        let pq = PendingQuestion {
            id: qid.clone(),
            session_id: session_id.to_string(),
            context,
            questions,
            created_at: Utc::now().to_rfc3339(),
        };
        let (tx, rx) = oneshot::channel();
        self.question_delivery
            .lock()
            .await
            .insert(qid.clone(), QuestionDeliveryState::default());
        self.pending_questions
            .lock()
            .await
            .insert(qid.clone(), (pq.clone(), tx));
        self.emit(ServerEvent::QuestionPrompt {
            session_id: session_id.to_string(),
            question: pq,
        });

        let wait_res = tokio::time::timeout(Duration::from_secs(900), rx).await;
        self.pending_questions.lock().await.remove(&qid);
        let fatal_error = self
            .question_delivery
            .lock()
            .await
            .remove(&qid)
            .and_then(|st| st.fatal_error);
        match wait_res {
            Ok(Ok(answer)) => Ok(answer),
            Ok(Err(_)) => {
                if let Some(msg) = fatal_error {
                    anyhow::bail!(
                        "{msg}. Shorten the prompt or retry after resolving the delivery error; do not assume the user saw the question."
                    );
                }
                anyhow::bail!("question prompt cancelled")
            }
            Err(_) => anyhow::bail!("question prompt timed out after 900s without user reply"),
        }
    }

    async fn define_subagent(
        &self,
        name: &str,
        description: &str,
        system_prompt: &str,
        enable_write: bool,
        enable_mcp: bool,
        enable_subagents: bool,
    ) -> anyhow::Result<String> {
        let clean = name.trim().to_string();
        if clean.is_empty() {
            anyhow::bail!("subagent type name cannot be empty");
        }
        self.subagent_defs.lock().await.insert(
            clean.clone(),
            SubagentDef {
                name: clean.clone(),
                description: description.to_string(),
                system_prompt: system_prompt.to_string(),
                enable_write,
                enable_mcp,
                enable_subagents,
            },
        );
        Ok(format!(
            "Defined subagent type '{clean}' (write={enable_write}, mcp={enable_mcp}, nested={enable_subagents})"
        ))
    }

    async fn invoke_subagent(
        &self,
        parent_session_id: &str,
        type_name: &str,
        role: &str,
        prompt: &str,
        cwd: PathBuf,
        workspace: &str,
        model: Option<&str>,
        depth: usize,
    ) -> anyhow::Result<String> {
        let def = {
            let defs = self.subagent_defs.lock().await;
            defs.get(type_name)
                .or_else(|| defs.get("self"))
                .cloned()
                .context("no subagent definition available")?
        };

        let short_id = Uuid::new_v4().to_string()[..6].to_string();
        let sub_id = format!("{parent_session_id}:sub:{short_id}");

        let (workdir, wt_repo, wt_path) = if workspace == "worktree" {
            create_git_worktree(&cwd, &short_id).await?
        } else {
            (cwd, None, None)
        };

        let sys_prompt = format!(
            "{}\n\nSubagent Type: {} ({})\nSubagent Role: {}.\n{}\nReturn only verified findings, changed paths, and test outputs.",
            self.cfg.effective_system_prompt(),
            def.name,
            def.description,
            role,
            def.system_prompt
        );
        let init_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text(sys_prompt)),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text(prompt.to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];

        let info = SubagentInfo {
            id: sub_id.clone(),
            parent_session_id: parent_session_id.to_string(),
            session_id: sub_id.clone(),
            role: role.to_string(),
            type_name: def.name.clone(),
            status: SubagentStatus::Running,
            workspace: workspace.to_string(),
            workdir: workdir.display().to_string(),
            started_at: Utc::now().to_rfc3339(),
            finished_at: None,
            summary: None,
        };

        self.subagent_records.lock().await.insert(
            sub_id.clone(),
            SubagentRecord {
                info,
                messages: init_msgs,
                enable_write: def.enable_write,
                enable_mcp: def.enable_mcp,
                enable_subagents: def.enable_subagents,
                depth,
                abort: Arc::new(AtomicBool::new(false)),
                worktree_repo: wt_repo,
                worktree_path: wt_path,
            },
        );
        self.emit_subagent_state(parent_session_id).await;

        self.run_subagent_loop(&sub_id, model).await
    }

    async fn send_subagent_message(
        &self,
        recipient_id: &str,
        message: &str,
    ) -> anyhow::Result<String> {
        let parent_sid = {
            let mut guard = self.subagent_records.lock().await;
            let resolved_id = if guard.contains_key(recipient_id) {
                recipient_id.to_string()
            } else {
                guard
                    .values()
                    .find(|r| r.info.role.eq_ignore_ascii_case(recipient_id))
                    .map(|r| r.info.id.clone())
                    .with_context(|| format!("unknown subagent '{recipient_id}'"))?
            };
            let rec = guard.get_mut(&resolved_id).unwrap();
            rec.info.status = SubagentStatus::Running;
            rec.info.finished_at = None;
            rec.abort.store(false, Ordering::SeqCst);
            rec.messages.push(ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text(message.to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            (rec.info.parent_session_id.clone(), resolved_id)
        };
        self.emit_subagent_state(&parent_sid.0).await;
        self.run_subagent_loop(&parent_sid.1, None).await
    }

    async fn manage_subagents(
        &self,
        parent_session_id: &str,
        action: &str,
        ids: Vec<String>,
    ) -> anyhow::Result<String> {
        match action {
            "list" => {
                let list = self.list_subagents_for_session(parent_session_id).await;
                Ok(serde_json::to_string_pretty(&list)?)
            }
            "kill" | "kill_all" => {
                let mut to_prune: Vec<(PathBuf, PathBuf)> = Vec::new();
                let mut killed = Vec::new();
                {
                    let mut guard = self.subagent_records.lock().await;
                    for (id, rec) in guard.iter_mut() {
                        if rec.info.parent_session_id != parent_session_id {
                            continue;
                        }
                        if action == "kill" && !ids.iter().any(|x| x == id || x == &rec.info.role) {
                            continue;
                        }
                        rec.abort.store(true, Ordering::SeqCst);
                        rec.info.status = SubagentStatus::Killed;
                        rec.info.finished_at = Some(Utc::now().to_rfc3339());
                        killed.push(id.clone());
                        if let (Some(repo), Some(wt)) = (rec.worktree_repo.take(), rec.worktree_path.take()) {
                            to_prune.push((repo, wt));
                        }
                    }
                }
                for (repo, wt) in to_prune {
                    let _ = remove_git_worktree(&repo, &wt).await;
                }
                self.emit_subagent_state(parent_session_id).await;
                Ok(format!("Terminated {} subagent(s): {}", killed.len(), killed.join(", ")))
            }
            other => anyhow::bail!("unknown manage_subagents action '{other}'"),
        }
    }

    async fn parallel_tasks(
        &self,
        parent_session_id: &str,
        tasks: Vec<ParallelTaskSpec>,
        default_cwd: PathBuf,
        depth: usize,
    ) -> anyhow::Result<String> {
        let mut futs = Vec::with_capacity(tasks.len());
        for task in tasks {
            let cwd = task.cwd.unwrap_or_else(|| default_cwd.clone());
            let role = task.role.clone();
            let type_name = task.type_name.clone();
            let prompt = task.prompt.clone();
            let workspace = task.workspace.clone();
            futs.push(async move {
                let res = self
                    .invoke_subagent(
                        parent_session_id,
                        &type_name,
                        &role,
                        &prompt,
                        cwd,
                        &workspace,
                        None,
                        depth,
                    )
                    .await;
                (role, res)
            });
        }
        let results = futures::future::join_all(futs).await;
        let mut out = Vec::with_capacity(results.len());
        for (role, res) in results {
            match res {
                Ok(body) => out.push(format!("### Subagent: {role}\n{body}")),
                Err(err) => out.push(format!("### Subagent: {role} (FAILED)\n{err:#}")),
            }
        }
        Ok(out.join("\n\n"))
    }

    async fn schedule_job(
        &self,
        session_id: &str,
        prompt: &str,
        delay_secs: Option<i64>,
        interval_secs: Option<i64>,
        cron_expr: Option<String>,
        one_shot: bool,
    ) -> anyhow::Result<String> {
        let now = Utc::now().timestamp();
        let id = Uuid::new_v4().to_string()[..8].to_string();
        let (final_one_shot, next_run, interval, clean_cron) = if let Some(ref expr) = cron_expr {
            let next = next_cron_epoch(expr, now)?;
            (false, next, None, Some(expr.clone()))
        } else if let Some(iv) = interval_secs {
            let iv = iv.max(10);
            (false, now + delay_secs.unwrap_or(iv), Some(iv), None)
        } else {
            let d = delay_secs.unwrap_or(60).max(5);
            (one_shot || interval_secs.is_none(), now + d, None, None)
        };
        let job = ScheduledJob {
            id: id.clone(),
            session_id: session_id.to_string(),
            prompt: prompt.to_string(),
            interval_secs: interval,
            cron_expr: clean_cron,
            next_run_epoch: next_run,
            last_run_epoch: None,
            one_shot: final_one_shot,
            enabled: true,
            state: kaede_core::store::ScheduleState::Pending,
            attempts: 0,
            max_attempts: self.cfg.daemon.scheduler_max_attempts,
            last_error: None,
            claimed_at: None,
            created_at: now,
            last_result: None,
            runs: 0,
        };
        self.store.add_schedule(&job)?;
        self.emit_schedules_updated();
        Ok(format!(
            "Scheduled job id={id} for session '{session_id}' (next_epoch={next_run}, one_shot={final_one_shot})"
        ))
    }

    async fn list_schedules(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(&self.store.list_schedules()?)?)
    }

    async fn cancel_schedule(&self, id: &str) -> anyhow::Result<bool> {
        let canceled = self.store.cancel_schedule(id)?;
        if canceled {
            self.emit_schedules_updated();
        }
        Ok(canceled)
    }

    async fn rename_session(&self, session_id: &str, title: &str) -> anyhow::Result<String> {
        let clean: String = title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(80)
            .collect();
        if clean.is_empty() {
            anyhow::bail!("session title cannot be empty");
        }
        self.store.update_session_title(session_id, &clean)?;
        if let Some(updated) = self.store.get_session(session_id)? {
            self.emit(ServerEvent::SessionUpdated { session: updated });
        }
        self.emit_active_runs();
        Ok(format!("Session renamed to '{clean}'"))
    }

    async fn notify_background_tasks(&self, session_id: &str) {
        let tasks = self.list_background_tasks_for_session(session_id).await;
        self.emit(ServerEvent::BackgroundTaskUpdated {
            session_id: session_id.to_string(),
            tasks,
        });
    }
}

impl DaemonApp {
    /// Run one claimed job to completion, then record the outcome.
    ///
    /// The job was already moved to `running` by the atomic claim, so this is
    /// the only place that decides between `done` and a retry. Any error path
    /// (LLM down, network, panic in the turn) lands in `mark_schedule_failed`
    /// instead of silently dropping the job.
    pub async fn execute_scheduled_job(self: &Arc<Self>, job: ScheduledJob) {
        let now = Utc::now().timestamp();

        // Aviso de retraso: si el equipo estuvo apagado o el daemon caido, el
        // job se ejecuta tarde. Decirlo explicitamente evita que el usuario
        // interprete el resultado como si fuera del momento actual.
        let late_by = now - job.next_run_epoch;
        let late_warn = self.cfg.daemon.scheduler_late_warn_secs as i64;
        if late_warn > 0 && late_by > late_warn {
            let human = format_late_duration(late_by);
            self.emit(ServerEvent::Notice {
                session_id: job.session_id.clone(),
                level: "warn".to_string(),
                message: format!(
                    "La tarea programada `{}` se ejecuta con {human} de retraso (estaba prevista para {}).",
                    job.id,
                    format_epoch_local(job.next_run_epoch)
                ),
            });
        }

        // Si la sesión no tiene ningún canal vinculado, el resultado del turno
        // no llegaría a ninguna parte: solo quedaría en la base de datos. Se
        // avisa por el log y se conserva el texto en `last_result` para que
        // `/schedule` lo muestre.
        let has_binding = self
            .store
            .list_bindings_for_session(&job.session_id)
            .map(|b| !b.is_empty())
            .unwrap_or(false);
        if !has_binding {
            tracing::warn!(
                job_id = %job.id,
                session_id = %job.session_id,
                "scheduler: la sesion no tiene canal vinculado; el resultado solo quedara en la base de datos"
            );
        }

        let outcome = self
            .run_turn(
                &job.session_id,
                &job.prompt,
                Vec::new(),
                ChannelKind::Cron,
                None,
            )
            .await;

        let finished = Utc::now().timestamp();
        match outcome {
            Ok(text) => {
                let next_epoch = job
                    .cron_expr
                    .as_deref()
                    .and_then(|expr| next_cron_epoch(expr, finished).ok());
                if let Err(err) = self.store.mark_schedule_succeeded(
                    &job,
                    finished,
                    next_epoch,
                    Some(text.as_str()),
                ) {
                    tracing::warn!(job_id = %job.id, error = %err, "scheduler: no se pudo registrar el exito");
                }
                self.emit_schedules_updated();
            }
            Err(err) => {
                let msg = format!("{err:#}");
                tracing::warn!(job_id = %job.id, error = %msg, "scheduler: el turno programado fallo");
                let will_retry = self
                    .store
                    .mark_schedule_failed(&job, finished, &msg)
                    .unwrap_or(false);
                let notice = if will_retry {
                    format!(
                        "La tarea programada `{}` fallo (intento {}/{}): {}. Se reintentara automaticamente.",
                        job.id,
                        job.attempts + 1,
                        job.max_attempts,
                        clip_error(&msg)
                    )
                } else {
                    format!(
                        "La tarea programada `{}` fallo definitivamente tras {} intento(s): {}. No se reintentara.",
                        job.id,
                        job.attempts + 1,
                        clip_error(&msg)
                    )
                };
                self.emit(ServerEvent::Notice {
                    session_id: job.session_id.clone(),
                    level: "error".to_string(),
                    message: notice,
                });
                self.emit_schedules_updated();
            }
        }
    }

    /// Broadcast the current schedule list so every attached UI can render it.
    pub fn emit_schedules_updated(&self) {
        if let Ok(jobs) = self.store.list_active_schedules() {
            self.emit(ServerEvent::SchedulesUpdated { jobs });
        }
    }
}

fn derive_session_title(prompt: &str) -> Option<String> {
    let single = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = single.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut clipped = String::new();
    for ch in trimmed.chars().take(44) {
        clipped.push(ch);
    }
    if trimmed.chars().count() > 44 {
        if let Some(last_sp) = clipped.rfind(' ')
            && last_sp > 16
        {
            clipped.truncate(last_sp);
        }
        clipped.push('…');
    }
    Some(clipped)
}

/// Human-readable duration for late-run warnings ("3 días 4 h", "12 min").
fn format_late_duration(secs: i64) -> String {
    let secs = secs.max(0);
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let mins = (secs % 3_600) / 60;
    if days > 0 {
        if hours > 0 {
            format!("{days} día(s) {hours} h")
        } else {
            format!("{days} día(s)")
        }
    } else if hours > 0 {
        format!("{hours} h {mins} min")
    } else {
        format!("{mins} min")
    }
}

/// Local-time rendering of an epoch, used in scheduler notices.
fn format_epoch_local(epoch: i64) -> String {
    use chrono::TimeZone;
    match chrono::Local.timestamp_opt(epoch, 0).single() {
        Some(dt) => dt.format("%d-%m-%Y %H:%M").to_string(),
        None => epoch.to_string(),
    }
}

/// Keep scheduler error notices short enough for a chat bubble.
fn clip_error(msg: &str) -> String {
    let single = msg.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = single.chars().take(180).collect();
    if single.chars().count() > 180 {
        out.push('…');
    }
    out
}

/// Cheap change detector for `config.toml` (mtime + size).
fn file_stamp(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Some((mtime, meta.len()))
}
fn format_question_answers(
    questions: &[QuestionSpec],
    answers: &[Vec<usize>],
    custom_text: Option<&str>,
) -> String {
    if let Some(custom) = custom_text.map(str::trim).filter(|s| !s.is_empty()) && answers.is_empty() {
        return format!("User custom reply: {custom}");
    }
    let mut lines = Vec::new();
    for (qi, q) in questions.iter().enumerate() {
        let chosen: Vec<String> = answers
            .get(qi)
            .into_iter()
            .flatten()
            .filter_map(|&idx| q.options.get(idx).cloned())
            .collect();
        if !chosen.is_empty() {
            lines.push(format!("- {}: {}", q.question, chosen.join(", ")));
        }
    }
    if let Some(custom) = custom_text.map(str::trim).filter(|s| !s.is_empty()) {
        lines.push(format!("Additional note: {custom}"));
    }
    if lines.is_empty() {
        "User submitted empty response.".to_string()
    } else {
        lines.join("\n")
    }
}

const MAX_HTTP_PAYLOAD_BYTES: usize = 1_500_000;
const RETRY_HTTP_PAYLOAD_BYTES: usize = 800_000;
const REASONING_CAPS_KV_KEY: &str = "reasoning_caps_v1";
const REASONING_CAPS_TTL_SECS: u64 = 86_400;
const REASONING_FALLBACK_TTL_SECS: u64 = 60;

fn clip_middle_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let omitted = s.len().saturating_sub(max_bytes);
    let note = format!(
        "\n\n[... output truncated to fit HTTP payload budget: omitted {omitted} of {} bytes ...]\n\n",
        s.len()
    );
    if max_bytes <= note.len() + 64 {
        let mut end = max_bytes.min(s.len());
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        return s[..end].to_string();
    }
    let keep = max_bytes - note.len();
    let head_target = keep / 3;
    let tail_target = keep - head_target;
    let mut head_end = head_target.min(s.len());
    while !s.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = s.len().saturating_sub(tail_target);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    format!("{}{note}{}", &s[..head_end], &s[tail_start..])
}

fn cap_message_text(msg: &mut ChatMessage, max_bytes: usize) -> bool {
    let mut changed = false;
    match &mut msg.content {
        Some(MessageContent::Text(text)) if text.len() > max_bytes => {
            *text = clip_middle_utf8(text, max_bytes);
            changed = true;
        }
        Some(MessageContent::Parts(parts)) => {
            for part in parts {
                if let ContentPart::Text { text } = part
                    && text.len() > max_bytes
                {
                    *text = clip_middle_utf8(text, max_bytes);
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

fn fit_messages_to_payload_budget(
    messages: &mut [ChatMessage],
    model: &str,
    tools: &[kaede_llm::ToolDefinition],
    temperature: f32,
    max_tokens: u32,
    reasoning_effort: Option<&str>,
    style: kaede_llm::ReasoningParamStyle,
    budget_bytes: usize,
) -> (usize, usize, usize) {
    let before = measure_payload_bytes(
        model,
        messages,
        tools,
        temperature,
        max_tokens,
        reasoning_effort,
        style,
    );
    if before <= budget_bytes {
        return (before, before, 0);
    }
    let mut clips = 0usize;
    let mut current = before;
    // Collapse verbose active-turn reasoning_content to the 1-space sentinel first
    // so we reclaim payload bytes before sacrificing any tool output.
    let mut collapsed_reasoning = false;
    for msg in messages.iter_mut() {
        if msg.role == "assistant"
            && let Some(rc) = msg.reasoning_content.as_deref()
            && rc.len() > REASONING_HISTORY_SENTINEL.len()
        {
            msg.reasoning_content = Some(REASONING_HISTORY_SENTINEL.to_string());
            collapsed_reasoning = true;
            clips += 1;
        }
    }
    if collapsed_reasoning {
        current = measure_payload_bytes(
            model,
            messages,
            tools,
            temperature,
            max_tokens,
            reasoning_effort,
            style,
        );
        if current <= budget_bytes {
            return (before, current, clips);
        }
    }
    for cap in [512_000usize, 128_000, 32_000, 8_000, 2_000, 512] {
        let mut any = false;
        for msg in messages.iter_mut() {
            if msg.role == "tool" && cap_message_text(msg, cap) {
                any = true;
                clips += 1;
            }
        }
        if any {
            current = measure_payload_bytes(
                model,
                messages,
                tools,
                temperature,
                max_tokens,
                reasoning_effort,
                style,
            );
            if current <= budget_bytes {
                return (before, current, clips);
            }
        }
    }
    for cap in [512_000usize, 128_000, 32_000, 8_000, 2_000, 512] {
        let mut any = false;
        for msg in messages.iter_mut() {
            if msg.role != "system" && msg.role != "tool" && cap_message_text(msg, cap) {
                any = true;
                clips += 1;
            }
        }
        if any {
            current = measure_payload_bytes(
                model,
                messages,
                tools,
                temperature,
                max_tokens,
                reasoning_effort,
                style,
            );
            if current <= budget_bytes {
                return (before, current, clips);
            }
        }
    }
    (before, current, clips)
}

fn measure_payload_bytes(
    model: &str,
    messages: &[ChatMessage],
    tools: &[kaede_llm::ToolDefinition],
    temperature: f32,
    max_tokens: u32,
    reasoning_effort: Option<&str>,
    style: kaede_llm::ReasoningParamStyle,
) -> usize {
    let payload = build_payload_with_reasoning_style(
        model,
        messages,
        tools,
        temperature,
        max_tokens,
        reasoning_effort,
        style,
    );
    serde_json::to_vec(&payload).map(|v| v.len()).unwrap_or(0)
}

fn is_payload_too_large_error(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("413") || s.contains("payload too large") || s.contains("request entity too large")
}

fn should_compact_and_clip_on_error(err: &anyhow::Error, req: &CompletionRequest) -> bool {
    if is_payload_too_large_error(err) {
        return true;
    }
    let s = err.to_string().to_lowercase();
    let explicit_ctx = s.contains("context length")
        || s.contains("context_length_exceeded")
        || s.contains("maximum context")
        || s.contains("too many tokens")
        || s.contains("prompt is too long");
    if explicit_ctx {
        return true;
    }
    let route_reject = s.contains("request_rejected") || s.contains("every route");
    if !route_reject {
        return false;
    }
    let mut total_bytes = 0usize;
    let mut has_huge_tool = false;
    for msg in &req.messages {
        let len = match &msg.content {
            Some(MessageContent::Text(t)) => t.len(),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text { text } => text.len(),
                    ContentPart::ImageUrl { image_url } => image_url.url.len(),
                })
                .sum(),
            None => 0,
        };
        total_bytes = total_bytes.saturating_add(len);
        if msg.role == "tool" && len > 100_000 {
            has_huge_tool = true;
        }
    }
    has_huge_tool || total_bytes > 500_000
}

/// Normaliza texto para comparaciones robustas: minúsculas y sin acentos.
///
/// Los mensajes de error del grafo llevan tildes ("no está indexado") y las
/// comparaciones literales fallaban en silencio, dejando el auto-indexado
/// muerto sin que nadie se diera cuenta.
fn normalize_for_match(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| match c {
            'á' | 'à' | 'ä' | 'â' => 'a',
            'é' | 'è' | 'ë' | 'ê' => 'e',
            'í' | 'ì' | 'ï' | 'î' => 'i',
            'ó' | 'ò' | 'ö' | 'ô' => 'o',
            'ú' | 'ù' | 'ü' | 'û' => 'u',
            'ñ' => 'n',
            c => c,
        })
        .collect()
}

/// True si el error indica que el proyecto no está indexado.
fn is_codebase_missing_project_error(lower_text: &str) -> bool {
    let n = normalize_for_match(lower_text);
    n.contains("no hay proyecto indexado")
        || n.contains("no esta indexado")
        || n.contains("no pude determinar el proyecto")
        || (n.contains("no encontre") && n.contains("en el grafo"))
        || (n.contains("no encontrado") && n.contains("en el grafo"))
        || n.contains("not indexed")
}

/// Decide qué ruta indexar cuando falta un proyecto.
///
/// Prioridad:
/// 1. `path` del propio tool call (soporta `~/` y rutas relativas; si apunta a un fichero o subdirectorio, sube al padre).
/// 2. `project` como ruta existente.
/// 3. El cwd de la sesión.
fn auto_index_target(raw_args: &str, cwd: &Path) -> PathBuf {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw_args) {
        for key in ["path", "repo_path", "project"] {
            if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                let s = s.trim();
                if s.is_empty() {
                    continue;
                }
                let p = kaede_tools::native::resolve_path(s, cwd);
                if p.is_dir() {
                    return p;
                }
                if p.is_file()
                    && let Some(parent) = p.parent()
                {
                    return parent.to_path_buf();
                }
            }
        }
    }
    cwd.to_path_buf()
}

/// Walks up ancestors looking for a safe repo root (`.git` preferred, or project markers like `pubspec.yaml` / `Cargo.toml`)
/// so querying inside a subcrate or subdirectory indexes the enclosing repo root rather than creating a shadow index.
fn resolve_auto_index_root(dir: &Path) -> PathBuf {
    if !dir.join(".git").exists()
        && let Some(git_root) = dir
            .ancestors()
            .skip(1)
            .take(6)
            .find(|parent| parent.join(".git").exists() && is_safe_auto_index_repo(parent))
    {
        return git_root.to_path_buf();
    }
    for ancestor in dir.ancestors().take(6) {
        if is_safe_auto_index_repo(ancestor) {
            return ancestor.to_path_buf();
        }
    }
    dir.to_path_buf()
}

/// Derives a stable project id (the repo root directory name) for a session cwd, or `None` when
/// the cwd is not inside a real project. Used to scope auto-learned workflows to their project.
fn project_id_for_cwd(cwd: &str) -> Option<String> {
    let dir = Path::new(cwd);
    let root = resolve_auto_index_root(dir);
    if !is_safe_auto_index_repo(&root) {
        return None;
    }
    root.file_name()
        .map(|n| n.to_string_lossy().trim().to_string())
        .filter(|n| !n.is_empty())
}

/// Prevents accidental multi-gigabyte auto-indexing of `$HOME`, `/` or `/tmp`.
fn is_safe_auto_index_repo(dir: &Path) -> bool {
    if dir == Path::new("/") || dir == Path::new("/tmp") || dir == Path::new("/home") {
        return false;
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
        && dir == home
    {
        return false;
    }
    // Never auto-index a directory that merely contains other projects: require a real
    // project marker AND a bounded number of top-level entries (guards against $HOME).
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok()).count(),
        Err(_) => return false,
    };
    if entries > 400 {
        return false;
    }
    [
        ".git",
        "Cargo.toml",
        "package.json",
        "pyproject.toml",
        "go.mod",
        "pubspec.yaml",
        "CMakeLists.txt",
        "Makefile",
        "build.gradle",
        "build.gradle.kts",
        "pom.xml",
        "deno.json",
    ]
    .iter()
    .any(|marker| dir.join(marker).exists())
}

/// Guarantees every `assistant.tool_calls` entry has a matching `tool` message immediately after it.
fn ensure_matching_tool_responses(msgs: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut fixed = Vec::with_capacity(msgs.len());
    let mut idx = 0usize;
    while idx < msgs.len() {
        let msg = msgs[idx].clone();
        if msg.role == "assistant"
            && let Some(ref calls) = msg.tool_calls
            && !calls.is_empty()
        {
            fixed.push(msg.clone());
            idx += 1;
            let mut answered = HashSet::new();
            while idx < msgs.len() && msgs[idx].role == "tool" {
                if let Some(ref id) = msgs[idx].tool_call_id {
                    answered.insert(id.clone());
                }
                fixed.push(msgs[idx].clone());
                idx += 1;
            }
            for call in calls {
                if !answered.contains(&call.id) {
                    fixed.push(ChatMessage {
                        role: "tool".to_string(),
                        content: Some(MessageContent::Text(format!(
                            "[Tool call '{}' interrupted before response; verify real state.]",
                            call.function.name
                        ))),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: Some(call.id.clone()),
                        name: Some(call.function.name.clone()),
                    });
                }
            }
        } else {
            fixed.push(msg);
            idx += 1;
        }
    }
    fixed
}

/// Formatea un timestamp RFC3339 en hora local del usuario.
///
/// El prompt de reanudación mostraba la hora en UTC crudo, así que un reinicio
/// a las 16:29 locales aparecía como "21:29 UTC" y el usuario no reconocía su
/// propia sesión. Si el timestamp no parsea se devuelve tal cual: mejor mostrar
/// el valor original que inventar una hora.
fn local_timestamp(raw: &str) -> String {
    match DateTime::parse_from_rfc3339(raw) {
        Ok(dt) => dt
            .with_timezone(&Local)
            .format("%Y-%m-%d %H:%M:%S")
            .to_string(),
        Err(_) => raw.to_string(),
    }
}

/// Empuja al modelo a emitir una respuesta visible cuando devolvio un turno
/// vacio (sin texto y sin tools).
///
/// Se inyecta como mensaje de sistema para que el modelo sepa exactamente que
/// fallo y que se espera de el, en vez de recibir un "sin respuesta visible"
/// que el usuario no puede accionar.
fn build_empty_completion_nudge(completion: &kaede_llm::CompletionResult, attempt: usize) -> String {
    let finish = completion.finish_reason.trim();
    let reasoning_chars = completion.reasoning.chars().count();
    let mut out = String::from(
        "[kaede] Tu respuesta anterior llego vacia: no emitiste texto visible ni llamadas a herramientas.\n",
    );
    out.push_str(&format!(
        "Diagnostico: finish_reason={} · razonamiento={} caracteres · tokens de salida={} · intento {}.\n",
        if finish.is_empty() { "(vacio)" } else { finish },
        reasoning_chars,
        completion.usage.output_tokens,
        attempt
    ));
    if finish == "degenerate_reasoning" {
        out.push_str(
            "Causa: entraste en un bucle de razonamiento repitiendo las mismas frases.\n",
        );
    } else if finish == "length" {
        out.push_str("Causa: se agoto el presupuesto de salida antes de escribir contenido.\n");
    } else if reasoning_chars > 2_000 {
        out.push_str("Causa probable: el razonamiento consumio el presupuesto de salida.\n");
    }
    out.push_str(
        "Ahora responde de forma DIRECTA y VISIBLE: escribe el texto de la respuesta o llama a la herramienta necesaria. No vuelvas a razonar en circulos ni repitas el plan; actua.",
    );
    out
}

/// Collapses repeated tool call IDs caused by legacy SSE delta concatenation bug.
/// Explica por que un turno acabo sin texto visible, en vez de devolver una
/// cadena vacia que el canal traduce a "no se genero ninguna respuesta".
///
/// El caso tipico es un modelo que se queda razonando en bucle hasta agotar
/// `max_tokens`: `content` vacio, `reasoning` enorme y `finish_reason` de
/// longitud. Sin este diagnostico el usuario solo ve un mensaje generico y no
/// hay forma de saber que paso.
fn describe_empty_completion(completion: &kaede_llm::CompletionResult, step: usize) -> String {
    let reasoning_chars = completion.reasoning.chars().count();
    let finish = completion.finish_reason.trim();
    let mut lines = vec!["El turno terminó sin respuesta visible.".to_string()];
    lines.push(format!(
        "Paso {step} · finish_reason: {} · razonamiento: {} caracteres · tokens de salida: {}",
        if finish.is_empty() { "(vacío)" } else { finish },
        reasoning_chars,
        completion.usage.output_tokens
    ));
    if finish == "degenerate_reasoning" {
        lines.push(
            "Causa: el modelo entró en un bucle de razonamiento (repite las mismas frases) y agotó el presupuesto de salida sin emitir texto ni llamar herramientas. El turno se cortó automáticamente."
                .to_string(),
        );
        lines.push(
            "Sugerencia: reformula el pedido en pasos más pequeños, o pide explícitamente que empiece a escribir el archivo en vez de planificarlo."
                .to_string(),
        );
    } else if finish == "length" {
        lines.push(
            "Causa: se agotó max_tokens antes de producir contenido. Sube max_tokens o divide la tarea."
                .to_string(),
        );
    } else if reasoning_chars > 2_000 {
        lines.push(
            "Causa probable: el razonamiento consumió el presupuesto de salida. Reduce el alcance del pedido."
                .to_string(),
        );
    } else {
        lines.push(
            "Causa: el proveedor devolvió una respuesta vacía. Reintenta o cambia de modelo."
                .to_string(),
        );
    }
    lines.join("\n")
}

fn collapse_repeated_call_id(id: &str) -> String {
    if id.len() <= 64 || !id.is_ascii() {
        return id.to_string();
    }
    let bytes = id.as_bytes();
    for unit in 12..=(bytes.len() / 2).min(96) {
        if !bytes.len().is_multiple_of(unit) {
            continue;
        }
        let pattern = &bytes[..unit];
        if bytes.chunks_exact(unit).all(|c| c == pattern) {
            return id[..unit].to_string();
        }
    }
    id.to_string()
}

async fn create_git_worktree(
    cwd: &Path,
    tag: &str,
) -> anyhow::Result<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
    let top = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(cwd)
        .output()
        .await;
    let Ok(out) = top else {
        return Ok((cwd.to_path_buf(), None, None));
    };
    if !out.status.success() {
        return Ok((cwd.to_path_buf(), None, None));
    }
    let repo_root = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let wt_dir = std::env::temp_dir().join(format!("kaede-wt-{tag}"));
    let add = Command::new("git")
        .args(["worktree", "add", "--detach", &wt_dir.display().to_string(), "HEAD"])
        .current_dir(&repo_root)
        .output()
        .await?;
    if !add.status.success() {
        let err = String::from_utf8_lossy(&add.stderr);
        anyhow::bail!("git worktree add failed: {err}");
    }
    Ok((wt_dir.clone(), Some(repo_root), Some(wt_dir)))
}

async fn inspect_and_prune_worktree_if_clean(repo: &Path, wt: &Path) -> String {
    let status = Command::new("git")
        .args(["status", "--short"])
        .current_dir(wt)
        .output()
        .await;
    let Ok(out) = status else {
        return String::new();
    };
    let short = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if short.is_empty() {
        let _ = remove_git_worktree(repo, wt).await;
        return String::new();
    }
    format!(
        "Isolated worktree preserved at {} with changes:\n{short}",
        wt.display()
    )
}

async fn remove_git_worktree(repo: &Path, wt: &Path) -> anyhow::Result<()> {
    let _ = Command::new("git")
        .args(["worktree", "remove", "--force", &wt.display().to_string()])
        .current_dir(repo)
        .output()
        .await;
    Ok(())
}

/// Start the daemon servers (TCP WebSocket, Unix socket, scheduler, Telegram, WhatsApp).
pub async fn run_daemon(cfg: AgentConfig, paths: KaedePaths) -> anyhow::Result<()> {
    let app = DaemonApp::initialize(cfg, paths).await?;
    let env_map = app.cfg.load_env_map(&app.paths);

    // Spawn scheduler worker.
    //
    // El ciclo es: recuperar huerfanos -> reclamar vencidos -> ejecutar. El
    // claim es atomico en SQLite, asi que dos workers nunca corren el mismo
    // job. El estado solo pasa a `done`/`pending` DESPUES de que el turno
    // termina: si el daemon muere a mitad, el job queda en `running` y la
    // pasada de recuperacion lo devuelve a la cola en vez de perderlo.
    {
        let sched_app = Arc::clone(&app);
        tokio::spawn(async move {
            let poll = Duration::from_secs(sched_app.cfg.daemon.scheduler_poll_secs.max(1));
            let stale = sched_app.cfg.daemon.scheduler_stale_claim_secs as i64;
            let keep_days = sched_app.cfg.daemon.scheduler_keep_days;
            let mut last_prune = 0i64;

            // Primera pasada inmediata al arrancar: si el equipo estuvo apagado,
            // los jobs vencidos se ejecutan ya, no en el siguiente tick.
            loop {
                let now = Utc::now().timestamp();

                // 1. Huerfanos de un daemon que murio a mitad de turno.
                match sched_app.store.reclaim_orphan_schedules(now, stale) {
                    Ok(orphans) if !orphans.is_empty() => {
                        tracing::warn!(
                            count = orphans.len(),
                            "scheduler: jobs reclamados por un daemon muerto devueltos a la cola"
                        );
                        for job in &orphans {
                            sched_app.emit(ServerEvent::Notice {
                                session_id: job.session_id.clone(),
                                level: "warn".to_string(),
                                message: format!(
                                    "La tarea programada `{}` se interrumpio (el daemon se detuvo a mitad). Se reintentara.",
                                    job.id
                                ),
                            });
                        }
                    }
                    Ok(_) => {}
                    Err(err) => tracing::warn!(error = %err, "scheduler: fallo la recuperacion de huerfanos"),
                }

                // 2. Reclamar y ejecutar los vencidos.
                match sched_app.store.claim_due_schedules(now) {
                    Ok(due) => {
                        for job in due {
                            let run_app = Arc::clone(&sched_app);
                            tokio::spawn(async move {
                                run_app.execute_scheduled_job(job).await;
                            });
                        }
                    }
                    Err(err) => tracing::warn!(error = %err, "scheduler: fallo el claim de jobs vencidos"),
                }

                // 3. Poda diaria de jobs terminados.
                if now - last_prune > 86_400 {
                    last_prune = now;
                    match sched_app.store.prune_schedules(now, keep_days) {
                        Ok(n) if n > 0 => {
                            tracing::info!(removed = n, "scheduler: jobs terminados podados")
                        }
                        Ok(_) => {}
                        Err(err) => tracing::warn!(error = %err, "scheduler: fallo la poda"),
                    }
                }

                tokio::time::sleep(poll).await;
            }
        });
    }

    // Spawn Telegram channel if enabled and configured.
    if app.cfg.channels.telegram.enabled {
        let tg_token = app.cfg.resolve_secret(
            &app.cfg.channels.telegram.bot_token,
            &app.cfg.channels.telegram.bot_token_env,
            &env_map,
        );
        if tg_token.is_empty() {
            tracing::warn!("Telegram enabled in config, but no bot token found");
        } else {
            let tg_app = Arc::clone(&app);
            tokio::spawn(async move {
                telegram::run_telegram_adapter(tg_app, tg_token).await;
            });
        }
    }

    // Spawn Discord Gateway channel if enabled and configured.
    if app.cfg.channels.discord.enabled {
        let dc_token = app.cfg.resolve_secret(
            &app.cfg.channels.discord.bot_token,
            &app.cfg.channels.discord.bot_token_env,
            &env_map,
        );
        if dc_token.is_empty() {
            tracing::warn!("Discord enabled in config, but no bot token found");
        } else {
            let dc_app = Arc::clone(&app);
            tokio::spawn(async move {
                discord::run_discord_adapter(dc_app, dc_token).await;
            });
        }
    }

    // Spawn WhatsApp bridge adapter if enabled.
    if app.cfg.channels.whatsapp.enabled {
        let wa_app = Arc::clone(&app);
        tokio::spawn(async move {
            whatsapp::run_whatsapp_adapter(wa_app).await;
        });
    }

    // Hotplug MCP servers when config.toml changes (no restart required).
    {
        let watch_app = Arc::clone(&app);
        tokio::spawn(async move {
            watch_app.watch_mcp_config().await;
        });
    }

    // Dynamically detect reasoning modes for the active model immediately on startup.
    {
        let probe_app = Arc::clone(&app);
        tokio::spawn(async move {
            let model = probe_app.active_model();
            let _ = probe_app.ensure_reasoning_caps(&model, false).await;
        });
    }

    // Recover sessions that were mid-flight when the daemon last stopped.
    if app.cfg.daemon.resume_on_start {
        let resume_app = Arc::clone(&app);
        let delay = app.cfg.daemon.resume_delay_secs;
        tokio::spawn(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
            if let Err(err) = resume_app.resume_interrupted_sessions().await {
                tracing::warn!(error = %err, "interrupted-session recovery failed");
            }
        });
    }

    ws::serve(app).await
}

fn format_retry_notice(attempt: u32, max_attempts: u32, wait_secs: u64, reason: &str) -> String {
    if max_attempts == 0 {
        format!("Reintentando proveedor (intento #{attempt}) en {wait_secs}s: {reason}")
    } else {
        format!("Reintentando proveedor ({attempt}/{max_attempts}) en {wait_secs}s: {reason}")
    }
}

fn check_leaf_work_gate(
    before_steps: &[StepItem],
    cmd: &StepCommand,
    policy: &kaede_core::steps::StepPolicy,
    work_tools_on_active_leaf: usize,
    completed_leaf_in_batch: bool,
) -> Result<bool, String> {
    let Ok(preview) = kaede_core::steps::apply_step_command(before_steps.to_vec(), cmd.clone(), policy)
    else {
        return Ok(false);
    };
    let newly_done = kaede_core::steps::newly_done_non_memory_leaves(before_steps, &preview.steps);
    if newly_done.is_empty() {
        return Ok(false);
    }
    if completed_leaf_in_batch {
        return Err(
            "[sequential guard] Only one leaf step can be closed per turn batch. Execute and verify the next active leaf first before closing it."
                .to_string(),
        );
    }
    if work_tools_on_active_leaf == 0 {
        let (id, title) = &newly_done[0];
        return Err(format!(
            "[sequential guard] Cannot close leaf [{id}] '{title}' without executing at least one work/verification tool while it is active. Inspect, implement, or verify this step thoroughly before marking it done."
        ));
    }
    Ok(true)
}

/// Fire a scheduled power step, once the plan has reached it.
///
/// The command is detached from the daemon's cgroup with `--no-block`, so the
/// turn is not killed by its own shutdown request and systemd keeps the job
/// after this process dies. The step is deliberately NOT marked done here: a
/// reboot step is closed on the next boot, and a shutdown step is closed by the
/// runtime that ran it, never by the agent.
async fn run_power_step(action: kaede_tools::power_tool::PowerAction, verb: &str) -> String {
    let args: Vec<String> = vec![format!("{verb}"), "--no-block".to_string()];
    let mut cmd = kaede_tools::detach::program_command("systemctl", &args);
    let result = cmd.stdin(std::process::Stdio::null()).output().await;
    match result {
        Ok(out) if out.status.success() => format!("systemctl {verb} --no-block dispatched"),
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            tracing::warn!(action = action.verb(), error = %err, "power step failed");
            format!("systemctl {verb} failed: {err}")
        }
        Err(err) => {
            tracing::warn!(action = action.verb(), error = %err, "power step could not run");
            format!("systemctl {verb} could not run: {err}")
        }
    }
}

/// The power step the plan has reached, if any.
///
/// Power steps are runtime-owned: the agent never closes them, so readiness is
/// decided here from the work plan alone. A reboot fires once everything
/// ordered before it is closed; a shutdown fires once the whole work plan is
/// closed. The trailing memory step is NOT a precondition: memory is persisted
/// automatically, and demanding it would block the shutdown on a step the agent
/// does not have to close by hand.
fn due_power_step(
    steps: &[StepItem],
    _memory_written: bool,
) -> Option<(kaede_tools::power_tool::PowerAction, String, Option<String>)> {
    for step in steps {
        let Some(action) = kaede_tools::power_tool::power_step(&step.title) else {
            continue;
        };
        let open = matches!(step.status, StepStatus::Pending | StepStatus::InProgress);
        if !open {
            continue;
        }
        if kaede_core::steps::power_step_ready(steps, &step.title) {
            return Some((action, step.title.clone(), step.id.clone()));
        }
    }
    None
}

/// Whether every task in the plan is closed, so the checklist can be retired.
///
/// An empty plan is not "finished": it is simply absent, and clearing it again
/// would emit a pointless update on every turn. Pending power steps and the
/// trailing memory step also keep the plan alive: retiring the checklist while
/// the memory step is still open wipes `steps_json` right as `update_steps`
/// tells the agent to close it, causing `no active checklist exists yet` on the
/// next call.
fn plan_is_finished(steps: &[StepItem]) -> bool {
    !steps.is_empty()
        && !kaede_core::steps::has_open_non_memory_nodes(steps)
        && !kaede_core::steps::has_pending_power_step(steps)
        && !kaede_core::steps::has_pending_memory_step(steps)
}

fn format_active_plan_guard(steps: &[StepItem], is_steer: bool) -> Option<String> {
    if !kaede_core::steps::has_open_non_memory_nodes(steps) {
        return None;
    }
    let tree = kaede_core::steps::render_tree_lines(
        steps,
        &TreeRenderOpts {
            pending_only: true,
            show_ids: true,
            show_branch_counts: true,
            max_title_chars: 76,
            max_lines: Some(24),
            max_chars: Some(1500),
        },
    );
    let focus_line = kaede_core::steps::active_node_info(steps)
        .map(|a| format!("\nActive focus: [{}] '{}'", a.id, a.title))
        .unwrap_or_default();
    let reason = if is_steer {
        "Mid-turn redirection arrived while the active main checklist tree still has unfinished work."
    } else {
        "This session still has unfinished main checklist tasks from an ongoing plan."
    };
    Some(format!(
        "<kaede_active_plan_guard>\n{reason}{focus_line}\n{}\n\
         Rule: Do NOT overwrite or discard these main tasks via a flat `update_steps(steps=[...])` replacement. \
         Because you see the full plan, clarify/edit future steps with `action=\"update\"`, nest urgent detours via `action=\"add_subtasks\"` (`prepend=true` to handle them first), or append independent work via `action=\"add_tasks\"`. \
         Work strictly one leaf at a time with a concrete verification `note` on closure, then resume and finish the parent/main tasks.\n\
         </kaede_active_plan_guard>",
        tree.lines.join("\n")
    ))
}

/// Tools whose execution has no ordering dependency on the rest of the batch:
/// pure reads, network reads, and independent shell commands. Anything that
/// mutates agent state (checklist, memory, vault, subagents, session, files)
/// stays out so the sequential path keeps its effect ordering.
const PARALLEL_SAFE_TOOLS: &[&str] = &[
    "read_file",
    "view_image",
    "list_dir",
    "find_files",
    "grep_search",
    "file_outline",
    "get_code_snippet",
    "search_graph",
    "trace_path",
    "get_architecture",
    "index_status",
    "list_projects",
    "json_query",
    "web_fetch",
    "web_search",
    "sys_probe",
    "port_scan",
    "proc_inspect",
    "service_ctl",
    "bash",
    "see",
    "act",
    "web",
    "ui_screen",
];

/// A batch runs concurrently only when every call in it is parallel-safe.
fn batch_is_parallel_safe(names: &[&str]) -> bool {
    !names.is_empty() && names.iter().all(|n| PARALLEL_SAFE_TOOLS.contains(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_paths(root: &Path) -> KaedePaths {
        KaedePaths {
            config_dir: root.join("cfg"),
            data_dir: root.join("data"),
            config_file: root.join("cfg/config.toml"),
            env_file: root.join("cfg/.env"),
            state_db: root.join("data/state.db"),
            vault_db: root.join("data/vault.db"),
            vault_key: root.join("cfg/vault.key"),
            daemon_socket: root.join("data/kaede.sock"),
            blobs_dir: root.join("data/blobs"),
            wa_data_dir: root.join("data/wa"),
            wa_bridge_socket: root.join("data/wa.sock"),
        }
    }

    #[test]
    fn auto_index_guard_rejects_home_and_accepts_project_roots() {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        assert!(!is_safe_auto_index_repo(Path::new("/")));
        assert!(!is_safe_auto_index_repo(Path::new("/tmp")));
        if !home.as_os_str().is_empty() {
            assert!(!is_safe_auto_index_repo(&home));
        }
        let tmp = std::env::temp_dir().join(format!("kaede-guard-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        assert!(!is_safe_auto_index_repo(&tmp));
        std::fs::write(tmp.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        assert!(is_safe_auto_index_repo(&tmp));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn empty_completion_reports_real_cause_instead_of_blank() {
        let res = kaede_llm::CompletionResult {
            finish_reason: "degenerate_reasoning".to_string(),
            reasoning: "x".repeat(28_000),
            usage: kaede_core::protocol::UsageMetrics {
                output_tokens: 66_642,
                ..Default::default()
            },
            ..Default::default()
        };
        let msg = describe_empty_completion(&res, 7);
        assert!(msg.contains("bucle de razonamiento"));
        assert!(msg.contains("66642"));
        assert!(msg.contains("Paso 7"));

        let len = kaede_llm::CompletionResult {
            finish_reason: "length".to_string(),
            ..Default::default()
        };
        assert!(describe_empty_completion(&len, 1).contains("max_tokens"));

        let blank = kaede_llm::CompletionResult::default();
        assert!(describe_empty_completion(&blank, 1).contains("respuesta vacía"));
    }

    #[test]
    fn collapse_repeated_call_id_shrinks_legacy_bloat() {
        let unit = "call_00_DG0rBGmd3kDyaXJK8TGE4433";
        let bloated = unit.repeat(180);
        assert_eq!(collapse_repeated_call_id(&bloated), unit);
        let normal = "call_aeb4d01b5c90481293a3dabc";
        assert_eq!(collapse_repeated_call_id(normal), normal);
    }

    #[test]
    fn detects_413_payload_too_large_errors() {
        let err = anyhow::anyhow!(
            "provider cheaperinference returned 413 Payload Too Large: FUNCTION_PAYLOAD_TOO_LARGE"
        );
        assert!(is_payload_too_large_error(&err));
        assert!(!is_payload_too_large_error(&anyhow::anyhow!("503 Service Unavailable")));
    }

    #[test]
    fn fit_messages_truncates_oversized_tool_output_with_utf8_safety() {
        let huge_tool = "línea logcat áéíóú\n".repeat(250_000);
        let small_tool = "dumpsys ok".repeat(10_000);
        let mut msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some(MessageContent::Text("sys prompt".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text(huge_tool)),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
                name: Some("tool_call_mcp".to_string()),
            },
            ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text(small_tool.clone())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_2".to_string()),
                name: Some("tool_call_mcp".to_string()),
            },
        ];
        let (before, after, clips) = fit_messages_to_payload_budget(
            &mut msgs,
            "deepseek-v4.1-flash",
            &[],
            0.2,
            1024,
            None,
            kaede_llm::ReasoningParamStyle::Nested,
            MAX_HTTP_PAYLOAD_BYTES,
        );
        assert!(before > MAX_HTTP_PAYLOAD_BYTES);
        assert!(after <= MAX_HTTP_PAYLOAD_BYTES);
        assert_eq!(clips, 1);
        match &msgs[1].content {
            Some(MessageContent::Text(t)) => {
                assert!(t.contains("output truncated to fit HTTP payload budget"));
            }
            _ => panic!("expected text tool content"),
        }
        match &msgs[2].content {
            Some(MessageContent::Text(t)) => assert_eq!(t, &small_tool),
            _ => panic!("expected untouched small tool content"),
        }
    }

    #[test]
    fn resume_prompt_shows_local_time_not_raw_utc() {
        // El prompt mostraba la hora en UTC crudo: un reinicio a las 16:29
        // locales aparecia como "21:29 UTC" y el usuario no reconocia su sesion.
        let raw = "2026-12-17T21:29:50.079606396+00:00";
        let shown = local_timestamp(raw);
        assert!(!shown.contains('T'), "no debe quedar el formato RFC3339: {shown}");
        assert!(!shown.contains("UTC"), "no debe decir UTC: {shown}");
        assert!(!shown.contains("+00:00"), "no debe llevar offset: {shown}");
        // La hora mostrada debe ser la local, no la UTC.
        let expected = DateTime::parse_from_rfc3339(raw)
            .unwrap()
            .with_timezone(&Local)
            .format("%Y-%m-%d %H:%M:%S")
            .to_string();
        assert_eq!(shown, expected);
        // Un valor no parseable se devuelve intacto en vez de inventar una hora.
        assert_eq!(local_timestamp("no-es-fecha"), "no-es-fecha");
    }

    #[tokio::test]
    async fn parallel_tool_batch_runs_concurrently() {
        use kaede_core::config::AgentConfig;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Mock LLM: primer request devuelve DOS bash independientes de 1s cada uno;
        // segundo request responde texto final.
        let req_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let req_counter_srv = Arc::clone(&req_counter);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = req_counter_srv.fetch_add(1, Ordering::SeqCst) + 1;
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let _ = sock.read(&mut buf).await.unwrap_or(0);
                    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(headers.as_bytes()).await;
                    let frame = if n == 1 {
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"action\\\":\\\"run\\\",\\\"command\\\":\\\"sleep 1 && echo A\\\"}\"}},{\"index\":1,\"id\":\"call_b\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"action\\\":\\\"run\\\",\\\"command\\\":\\\"sleep 1 && echo B\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string()
                    } else {
                        "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string()
                    };
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-parallel-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "mock-model".to_string();
        // Skip live reasoning probe against the scripted SSE-only mock server.
        cfg.provider.reasoning_effort = "high".to_string();
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;
        cfg.daemon.wait_for_background_jobs = false;
        assert!(cfg.tools.parallel_tool_calls, "parallel_tool_calls debe estar activo por defecto");

        let paths = test_paths(&root);
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();

        let started = std::time::Instant::now();
        app.run_turn("s-par", "run two sleeps", Vec::new(), ChannelKind::Cli, None)
            .await
            .unwrap();
        let elapsed = started.elapsed();

        // Dos sleeps de 1s en serie tardarian >2s; en paralelo rondan 1s.
        assert!(
            elapsed < Duration::from_millis(1900),
            "el batch deberia correr en paralelo, tardo {elapsed:?}"
        );

        let msgs = app.store.get_messages("s-par", None).unwrap();
        let tool_msgs: Vec<&str> = msgs
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(tool_msgs.len(), 2, "ambas tools deben tener resultado");
        assert!(tool_msgs[0].contains('A'), "orden preservado: A primero");
        assert!(tool_msgs[1].contains('B'), "orden preservado: B segundo");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn set_model_is_global_and_applies_to_next_llm_request() {
        use kaede_core::config::AgentConfig;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Mock LLM que registra el campo `model` de cada request.
        let seen_models: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_models);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let seen = Arc::clone(&seen_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let read_len = sock.read(&mut buf).await.unwrap_or(0);
                    let req_raw = String::from_utf8_lossy(&buf[..read_len]).to_string();
                    if let Some(pos) = req_raw.find("\"model\":\"") {
                        let rest = &req_raw[pos + 9..];
                        if let Some(end) = rest.find('"') {
                            seen.lock().unwrap().push(rest[..end].to_string());
                        }
                    }
                    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(headers.as_bytes()).await;
                    let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-model-test-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "model-a".to_string();
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;
        let paths = test_paths(&root);
        let app = DaemonApp::initialize(cfg, paths.clone()).await.unwrap();

        // Dos sesiones preexistentes con el modelo viejo.
        app.store
            .ensure_session("s-one", "One", "/tmp", "model-a")
            .unwrap();
        app.store
            .ensure_session("s-two", "Two", "/tmp", "model-a")
            .unwrap();

        // Primer turno con model-a.
        app.run_turn("s-one", "hola", Vec::new(), ChannelKind::Cli, None)
            .await
            .unwrap();

        // Cambio global en caliente.
        app.handle_command(
            "s-one",
            kaede_core::protocol::ControlCommand::SetModel {
                model: "model-b".to_string(),
            },
            ChannelKind::Cli,
        )
        .await
        .unwrap();

        assert_eq!(app.active_model(), "model-b");
        // Todas las sesiones, no solo la activa.
        assert_eq!(app.store.get_session("s-one").unwrap().unwrap().model, "model-b");
        assert_eq!(app.store.get_session("s-two").unwrap().unwrap().model, "model-b");
        // Persistido en config.toml.
        let disk = AgentConfig::load(&paths).unwrap();
        assert_eq!(disk.provider.model, "model-b");

        // El siguiente turno de OTRA sesion usa ya el modelo nuevo.
        app.run_turn("s-two", "hola", Vec::new(), ChannelKind::Cli, None)
            .await
            .unwrap();

        let models = seen_models.lock().unwrap().clone();
        assert_eq!(models.first().map(String::as_str), Some("model-a"));
        assert_eq!(models.last().map(String::as_str), Some("model-b"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn set_reasoning_is_global_hot_and_auto_picks_highest() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let seen_efforts: Arc<std::sync::Mutex<Vec<Option<String>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_efforts);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let seen = Arc::clone(&seen_srv);
                tokio::spawn(async move {
                    let mut raw_bytes = Vec::new();
                    let mut chunk = [0u8; 8192];
                    loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw_bytes.extend_from_slice(&chunk[..n]);
                        if let Some(hdr_end) = raw_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw_bytes[..hdr_end]);
                            let content_len: usize = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if raw_bytes.len() >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    let raw = String::from_utf8_lossy(&raw_bytes).to_string();
                    if raw.starts_with("GET /models") {
                        let body = serde_json::json!({
                            "data": [{
                                "id": "m-auto",
                                "capabilities": { "reasoning": true },
                                "supported_parameters": { "/v1/chat/completions": ["reasoning"] }
                            }]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if raw.contains("\"stream\":false") {
                        // Probe: accept max directly!
                        let body = serde_json::json!({"choices":[{"message":{"content":"ok"}}]}).to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        if let Some(pos) = raw.find("\r\n\r\n") {
                            let body_str = &raw[pos + 4..];
                            let eff = serde_json::from_str::<Value>(body_str)
                                .ok()
                                .and_then(|v| {
                                    v.get("reasoning")
                                        .and_then(|r| r.get("effort"))
                                        .and_then(Value::as_str)
                                        .map(str::to_string)
                                });
                            seen.lock().unwrap().push(eff);
                        }
                        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(headers.as_bytes()).await;
                        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let _ = sock.write_all(frame.as_bytes()).await;
                    }
                    let _ = sock.flush().await;
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-reasoning-test-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "m-auto".to_string();
        cfg.provider.reasoning_effort = "".to_string(); // default -> auto (highest)
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;
        let paths = test_paths(&root);
        let app = DaemonApp::initialize(cfg, paths.clone()).await.unwrap();
        app.store.ensure_session("r-one", "One", "/tmp", "m-auto").unwrap();
        app.store.ensure_session("r-two", "Two", "/tmp", "m-auto").unwrap();

        // First turn in auto mode dynamically picks `max`.
        app.run_turn("r-one", "hola", Vec::new(), ChannelKind::Cli, None).await.unwrap();
        assert_eq!(app.active_reasoning_setting(), "auto");
        assert_eq!(app.current_effective_reasoning_sync("m-auto").as_deref(), Some("max"));

        // Global hot override to `low` persists and applies immediately to other sessions.
        let reply = app
            .handle_command(
                "r-one",
                kaede_core::protocol::ControlCommand::SetReasoning {
                    effort: Some("low".into()),
                },
                ChannelKind::Cli,
            )
            .await
            .unwrap();
        assert!(reply.contains("Ajuste global: low"), "{reply}");
        assert_eq!(AgentConfig::load(&paths).unwrap().provider.reasoning_effort, "low");

        app.run_turn("r-two", "hola dos", Vec::new(), ChannelKind::Cli, None).await.unwrap();
        let efforts = seen_efforts.lock().unwrap().clone();
        assert_eq!(efforts, vec![Some("max".into()), Some("low".into())]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn submit_user_message_interrupts_active_llm_stream_and_steers_immediately() {
        use kaede_core::config::AgentConfig;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let req_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let req_counter_srv = Arc::clone(&req_counter);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = req_counter_srv.fetch_add(1, Ordering::SeqCst) + 1;
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let read_len = sock.read(&mut buf).await.unwrap_or(0);
                    let req_raw = String::from_utf8_lossy(&buf[..read_len]).to_string();
                    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(headers.as_bytes()).await;
                    if n == 1 {
                        // First request hangs after one partial token to simulate a long active generation.
                        let _ = sock
                            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"Working on old task \"}}]}\n\n")
                            .await;
                        let _ = sock.flush().await;
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    } else {
                        let reply = if req_raw.contains("SWITCH TARGET TO B") {
                            "Switched cleanly to B."
                        } else {
                            "Did not see steer!"
                        };
                        let frame = format!(
                            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{reply}\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
                        );
                        let _ = sock.write_all(frame.as_bytes()).await;
                        let _ = sock.flush().await;
                    }
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-steer-test-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "mock-model".to_string();
        cfg.provider.reasoning_effort = "high".to_string();
        cfg.provider.timeout_secs = 30;
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;

        let paths = test_paths(&root);

        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let mut ev_rx = app.events.subscribe();

        let app_turn = Arc::clone(&app);
        let turn_handle = tokio::spawn(async move {
            app_turn
                .submit_user_message(
                    "s-steer",
                    "Start long task A",
                    Vec::new(),
                    ChannelKind::Telegram,
                    None,
                )
                .await
                .unwrap()
        });

        // Wait until first SSE delta proves the first HTTP LLM call is actively streaming.
        while let Ok(ev) = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv()).await {
            if let Ok(ServerEvent::TextDelta { .. }) = ev {
                break;
            }
        }

        let started = std::time::Instant::now();
        let outcome = app
            .submit_user_message(
                "s-steer",
                "SWITCH TARGET TO B",
                Vec::new(),
                ChannelKind::Telegram,
                None,
            )
            .await
            .unwrap();
        assert!(matches!(outcome, SubmitOutcome::Steered { .. }));
        assert!(started.elapsed() < Duration::from_secs(2));

        let turn_res = tokio::time::timeout(Duration::from_secs(5), turn_handle)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            turn_res,
            SubmitOutcome::RanTurn("Switched cleanly to B.".to_string())
        );

        // Verify persisted role alternation: user -> assistant -> user -> assistant.
        let msgs = app.store.get_messages("s-steer", None).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["user", "assistant", "user", "assistant"]);
        assert_eq!(msgs[0].content, "Start long task A");
        assert_eq!(msgs[1].content, "Working on old task");
        assert_eq!(msgs[2].content, "SWITCH TARGET TO B");
        assert_eq!(msgs[3].content, "Switched cleanly to B.");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn submit_user_message_yields_foreground_bash_and_skips_queued_tools() {
        use kaede_core::config::AgentConfig;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let req_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let req_counter_srv = Arc::clone(&req_counter);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = req_counter_srv.fetch_add(1, Ordering::SeqCst) + 1;
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let read_len = sock.read(&mut buf).await.unwrap_or(0);
                    let req_raw = String::from_utf8_lossy(&buf[..read_len]).to_string();
                    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(headers.as_bytes()).await;
                    let frame = if n == 1 {
                        // Emit two queued tool calls: long sleep bash + second bash that should be skipped.
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_bash_1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"action\\\":\\\"run\\\",\\\"command\\\":\\\"echo started && sleep 20\\\"}\"}},{\"index\":1,\"id\":\"call_bash_2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"action\\\":\\\"run\\\",\\\"command\\\":\\\"echo second\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string()
                    } else {
                        let saw_steer = req_raw.contains("STOP SLEEP DO Y INSTEAD")
                            && req_raw.contains("yielded to background");
                        let reply = if saw_steer {
                            "Yielded and pivoted to Y."
                        } else {
                            "Missing steer or yield!"
                        };
                        format!(
                            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{reply}\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
                        )
                    };
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-tool-yield-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "mock-model".to_string();
        cfg.provider.reasoning_effort = "high".to_string();
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;
        // Este test verifica el yield de un bash en foreground; la espera de
        // jobs en segundo plano bloquearia el turno y no es lo que se prueba.
        cfg.daemon.wait_for_background_jobs = false;

        let paths = test_paths(&root);

        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let mut ev_rx = app.events.subscribe();

        let app_turn = Arc::clone(&app);
        let turn_handle = tokio::spawn(async move {
            app_turn
                .submit_user_message(
                    "s-yield",
                    "Run slow shell task",
                    Vec::new(),
                    ChannelKind::Telegram,
                    None,
                )
                .await
                .unwrap()
        });

        while let Ok(ev) = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv()).await {
            if let Ok(ServerEvent::ToolStart { .. }) = ev {
                tokio::time::sleep(Duration::from_millis(120)).await;
                break;
            }
        }

        let started = std::time::Instant::now();
        let outcome = app
            .submit_user_message(
                "s-yield",
                "STOP SLEEP DO Y INSTEAD",
                Vec::new(),
                ChannelKind::Telegram,
                None,
            )
            .await
            .unwrap();
        assert!(matches!(outcome, SubmitOutcome::Steered { .. }));

        let turn_res = tokio::time::timeout(Duration::from_secs(5), turn_handle)
            .await
            .unwrap()
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(
            turn_res,
            SubmitOutcome::RanTurn("Yielded and pivoted to Y.".to_string())
        );

        let msgs = app.store.get_messages("s-yield", None).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["user", "assistant", "tool", "tool", "user", "assistant"]);
        // Con `parallel_tool_calls` activo los dos bash del batch arrancan a la vez,
        // asi que el segundo ya se ejecuto cuando llega el steer. Lo que sigue
        // siendo obligatorio es que el primero ceda a background y que el turno
        // pivote al mensaje del usuario.
        assert!(msgs[2].content.contains("yielded to background"));
        assert_eq!(msgs[4].content, "STOP SLEEP DO Y INSTEAD");

        // Clean up backgrounded sleep process.
        for job in app.list_background_tasks_for_session("s-yield").await {
            let _ = app.kill_background_job("s-yield", &job.id).await;
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn resume_interrupted_sessions_repairs_dangling_calls_and_preserves_channel() {
        use kaede_core::config::AgentConfig;
        use kaede_core::protocol::ToolCallRecord;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let has_tool_fix = req.contains("call_cut_1")
                        && req.contains("\"role\":\"tool\"")
                        && req.contains("[Reinicio del daemon]");
                    let reply = if has_tool_fix {
                        "Resumed cleanly after restart."
                    } else {
                        "Missing repaired tool row!"
                    };
                    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let frame = format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{reply}\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
                    );
                    let _ = sock.write_all(headers.as_bytes()).await;
                    let _ = sock.write_all(frame.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let root = std::env::temp_dir().join(format!("kaede-resume-e2e-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.base_url = format!("http://{addr}");
        cfg.provider.api_key = "test-key".to_string();
        cfg.provider.model = "mock-model".to_string();
        cfg.channels.telegram.enabled = false;
        cfg.channels.whatsapp.enabled = false;

        let app = DaemonApp::initialize(cfg, test_paths(&root)).await.unwrap();
        app.store.ensure_session("tg-cut", "Cut Task", &root.display().to_string(), "mock-model").unwrap();
        app.store
            .append_message("tg-cut", "user", "haz deploy", "", &[], None, None, &[], None, ChannelKind::Telegram)
            .unwrap();
        app.store
            .append_message(
                "tg-cut",
                "assistant",
                "",
                "",
                &[ToolCallRecord {
                    id: "call_cut_1".to_string(),
                    name: "bash".to_string(),
                    arguments: "{\"command\":\"systemctl --user stop\"}".to_string(),
                }],
                None,
                None,
                &[],
                None,
                ChannelKind::Telegram,
            )
            .unwrap();
        app.store.mark_turn_in_progress("tg-cut", true).unwrap();

        // Interactive TUI session (cli-*) must also resume; one-shot CLI must stay excluded.
        app.store.ensure_session("cli-tui-cut", "TUI Task", &root.display().to_string(), "mock-model").unwrap();
        app.store
            .append_message("cli-tui-cut", "user", "sigue TUI", "", &[], None, None, &[], None, ChannelKind::Tui)
            .unwrap();
        app.store
            .append_message(
                "cli-tui-cut",
                "assistant",
                "",
                "",
                &[ToolCallRecord {
                    id: "call_cut_1".to_string(),
                    name: "bash".to_string(),
                    arguments: "{\"command\":\"kaede restart\"}".to_string(),
                }],
                None,
                None,
                &[],
                None,
                ChannelKind::Tui,
            )
            .unwrap();
        app.store.mark_turn_in_progress("cli-tui-cut", true).unwrap();

        app.store.ensure_session("cli-shot-cut", "CLI Shot", &root.display().to_string(), "mock-model").unwrap();
        app.store
            .append_message("cli-shot-cut", "user", "ping", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        app.store.mark_turn_in_progress("cli-shot-cut", true).unwrap();

        let mut ev_rx = app.events.subscribe();
        let resumed = app.resume_interrupted_sessions().await.unwrap();
        assert_eq!(resumed, 2);

        let mut complete_tg = None;
        let mut complete_tui = None;
        while let Ok(ev) = tokio::time::timeout(Duration::from_secs(6), ev_rx.recv()).await {
            if let Ok(ServerEvent::TurnComplete {
                session_id,
                source_channel,
                final_text,
                ..
            }) = ev
            {
                if session_id == "tg-cut" {
                    assert_eq!(final_text, "Resumed cleanly after restart.");
                    complete_tg = Some(source_channel);
                } else if session_id == "cli-tui-cut" {
                    assert_eq!(final_text, "Resumed cleanly after restart.");
                    complete_tui = Some(source_channel);
                }
                if complete_tg.is_some() && complete_tui.is_some() {
                    break;
                }
            }
        }
        assert_eq!(complete_tg, Some(ChannelKind::Telegram));
        assert_eq!(complete_tui, Some(ChannelKind::Tui));
        let msgs = app.store.get_messages("tg-cut", None).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["user", "assistant", "tool", "user", "assistant"]);
        // Only the excluded one-shot cli session remains untouched.
        assert!(app.store.list_interrupted_sessions(3).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refuses_auto_index_on_home_and_root() {
        assert!(!is_safe_auto_index_repo(Path::new("/")));
        assert!(!is_safe_auto_index_repo(Path::new("/tmp")));
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            assert!(!is_safe_auto_index_repo(&home));
        }
        assert!(is_safe_auto_index_repo(Path::new(env!("CARGO_MANIFEST_DIR"))));
    }

    #[tokio::test]
    async fn strict_channel_isolation_ignores_home_fallbacks_and_resolves_only_bound_peers() {
        let root = std::env::temp_dir().join(format!("kaede-iso-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.channels.telegram.home_chat_id = Some(1000000001);
        cfg.channels.discord.home_channel_id = "dc-home".to_string();
        cfg.channels.whatsapp.home_jid = "51999@s.whatsapp.net".to_string();

        let app = DaemonApp::initialize(cfg, test_paths(&root)).await.unwrap();
        let _ = app.store.set_kv("discord_home_channel", "dc-home");
        app.store
            .ensure_session("cli-s1", "CLI Task", &root.display().to_string(), "m")
            .unwrap();
        app.store
            .ensure_session("tg-s1", "TG Task", &root.display().to_string(), "m")
            .unwrap();
        app.store
            .set_channel_binding(ChannelKind::Telegram, "1000000001", "tg-s1", true)
            .unwrap();

        assert!(crate::channels::resolve_bound_peers(&app, ChannelKind::Telegram, "cli-s1").is_empty());
        assert!(crate::channels::resolve_bound_peers(&app, ChannelKind::Discord, "cli-s1").is_empty());
        assert!(crate::channels::resolve_bound_peers(&app, ChannelKind::WhatsApp, "cli-s1").is_empty());

        assert_eq!(
            crate::channels::resolve_bound_peers(&app, ChannelKind::Telegram, "tg-s1"),
            vec!["1000000001".to_string()]
        );
        assert!(crate::channels::resolve_bound_peers(&app, ChannelKind::Discord, "tg-s1").is_empty());

        // Simulate explicit /resume cli-s1 on Telegram
        assert_eq!(
            crate::channels::resolve_session_target_arg(&app, "cli-s1").unwrap(),
            "cli-s1"
        );
        assert!(crate::channels::resolve_session_target_arg(&app, "no-existe").is_err());
        assert!(app.store.get_session("no-existe").unwrap().is_none());

        app.store
            .set_channel_binding(ChannelKind::Telegram, "1000000001", "cli-s1", true)
            .unwrap();
        assert_eq!(
            crate::channels::resolve_bound_peers(&app, ChannelKind::Telegram, "cli-s1"),
            vec!["1000000001".to_string()]
        );
        assert!(crate::channels::resolve_bound_peers(&app, ChannelKind::Telegram, "tg-s1").is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn switch_session_is_non_interrupting_and_does_not_broadcast_global_snapshot() {
        let root = std::env::temp_dir().join(format!("kaede-live-resume-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        let app = DaemonApp::initialize(cfg, test_paths(&root)).await.unwrap();
        app.store
            .ensure_session("cli-live", "CLI Live", &root.display().to_string(), "m")
            .unwrap();
        app.store
            .ensure_session("tg-other", "TG Other", &root.display().to_string(), "m")
            .unwrap();

        let ctrl = Arc::new(ActiveRunControl::new(
            "run-live-1".to_string(),
            ChannelKind::Tui,
            Arc::new(AtomicBool::new(false)),
        ));
        *ctrl.live.lock().unwrap() = LiveRunState {
            active_tool_name: Some("bash".to_string()),
            active_tool_command: Some("cargo test".to_string()),
            active_tool_started_at: Some(chrono::Utc::now().to_rfc3339()),
            live_text: "50% complete".to_string(),
            live_reasoning: String::new(),
            recent_actions: vec![("✓ read".to_string(), 2)],
            tool_count: 2,
            status_title: None,
            retry_note: None,
        };
        app.active_runs
            .lock()
            .unwrap()
            .insert("cli-live".to_string(), ctrl);

        let mut ev_rx = app.events.subscribe();
        let _ = app
            .handle_command(
                "tg-other",
                ControlCommand::SwitchSession {
                    session_id: "cli-live".to_string(),
                },
                ChannelKind::Telegram,
            )
            .await
            .unwrap();

        while let Ok(ev) = ev_rx.try_recv() {
            assert!(
                !matches!(ev, ServerEvent::Snapshot { .. }),
                "SwitchSession must never broadcast global Snapshot"
            );
        }

        let snap = app.active_run_snapshot("cli-live").unwrap();
        assert_eq!(snap.run_id, "run-live-1");
        assert_eq!(snap.live_text, "50% complete");
        assert_eq!(snap.tool_count, 2);
        assert!(app.is_run_active("cli-live", "run-live-1"));

        let runs = app.list_active_runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].session_id, "cli-live");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn daemon_update_steps_enforces_subtasks_and_active_plan_guard() {
        let root = std::env::temp_dir().join(format!("kaede-steps-guard-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let cfg = AgentConfig::default();
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let sid = "guard-sess";
        let _ = app.store.ensure_session(sid, "Guard test", "/tmp", "test-model").unwrap();
        // The planning gate requires a workflow consultation before a 3+ node plan.
        app.mark_workflow_none(sid, "test: no workflow applies").await.unwrap();

        let mut arch_done = StepItem::new("Diseñar arquitectura de la app", StepStatus::Done);
        arch_done.note = Some("Esquema modular y contratos RPC confirmados".into());
        let first = app
            .update_steps(
                sid,
                StepCommand::Set {
                    steps: vec![
                        arch_done,
                        StepItem::new("Implementar módulo de pagos", StepStatus::InProgress),
                        StepItem::new("Ejecutar pruebas end-to-end", StepStatus::Pending),
                    ],
                },
            )
            .await
            .unwrap();
        assert_eq!(first.steps.len(), 4);

        let guard = format_active_plan_guard(&first.steps, true).unwrap();
        assert!(guard.contains("t2"));
        assert!(guard.contains("add_subtasks"));

        // Overwriting main plan mid-steer must fail cleanly.
        let err = app
            .update_steps(
                sid,
                StepCommand::Set {
                    steps: vec![StepItem::new("Revisar página web ajena", StepStatus::InProgress)],
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Refused destructive overwrite"), "err: {err}");

        // Nesting the website check as subtasks preserves main tasks.
        let nested = app
            .update_steps(
                sid,
                StepCommand::AddSubtasks {
                    parent_id: None,
                    steps: vec![
                        StepItem::new("Inspeccionar página web solicitada", StepStatus::InProgress),
                        StepItem::new("Resumir hallazgos al usuario", StepStatus::Pending),
                    ],
                    prepend: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(nested.steps.len(), 4);
        // Three subtasks: the two added, plus the resume subtask that keeps
        // t2's own objective alive now that t2 stopped being a leaf.
        assert_eq!(nested.steps[1].subtasks.len(), 3);
        assert_eq!(
            nested.steps[1].subtasks[2].title,
            "Implementar módulo de pagos",
            "the parent's objective must survive as a trailing resume subtask"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn workflow_gate_rejects_plan_until_explicit_consultation() {
        let root = std::env::temp_dir().join(format!("kaede-wf-gate-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let cfg = AgentConfig::default();
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let sid = "wf-gate-sess";
        let _ = app.store.ensure_session(sid, "Gate test", "/tmp", "test-model").unwrap();

        // Preflight candidates recorded, but NOT consulted: the gate must still reject.
        {
            let mut st = app.workflow_turn.lock().await;
            let entry = st.entry(sid.to_string()).or_default();
            entry.consulted = false;
            entry.candidates = vec![("wf-1".to_string(), "Desbloquear laptop".to_string())];
        }
        let plan = || StepCommand::Set {
            steps: vec![
                StepItem::new("Diagnosticar sesión gráfica activa", StepStatus::InProgress),
                StepItem::new("Copiar xauth del greeter", StepStatus::Pending),
                StepItem::new("Verificar sesión Hyprland", StepStatus::Pending),
            ],
        };
        let err = app.update_steps(sid, plan()).await.unwrap_err().to_string();
        assert!(err.contains("[workflow gate]"), "err: {err}");
        assert!(err.contains("wf-1"), "gate must list preflight candidates: {err}");

        // Declaring `none` opens the gate.
        app.mark_workflow_none(sid, "test: no workflow applies").await.unwrap();
        let ok = app.update_steps(sid, plan()).await.unwrap();
        assert!(ok.steps.len() >= 3, "plan applied: {:?}", ok.steps.len());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn several_workflows_can_be_in_play_at_once() {
        // A single request can need two procedures at the same time (unlock the
        // machine AND fetch a file). Both must materialize their own steps and
        // keep their own binding, instead of the second apply overwriting the first.
        let root = std::env::temp_dir().join(format!("kaede-wf-multi-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let cfg = AgentConfig::default();
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let sid = "wf-multi-sess";
        let _ = app.store.ensure_session(sid, "Multi test", "/tmp", "test-model").unwrap();

        // Two bindings registered for the same turn.
        {
            let mut st = app.workflow_turn.lock().await;
            let entry = st.entry(sid.to_string()).or_default();
            entry.consulted = true;
            entry.bind(WorkflowBinding {
                id: "wf-unlock".to_string(),
                revision: 1,
                nodes: vec!["t1".into(), "t2".into()],
                titles: vec!["Desbloquear laptop".into(), "Verificar Hyprland".into()],
            });
            entry.bind(WorkflowBinding {
                id: "wf-movie".to_string(),
                revision: 2,
                nodes: vec!["t3".into(), "t4".into()],
                titles: vec!["Buscar ficha".into(), "Descargar versión".into()],
            });
            assert_eq!(entry.bindings.len(), 2, "both workflows stay in play");
            assert_eq!(entry.active_ids(), vec!["wf-unlock", "wf-movie"]);
            assert_eq!(
                entry.binding_for_node("t3").map(|b| b.id.as_str()),
                Some("wf-movie"),
                "a node resolves to the workflow that created it"
            );
        }

        // Re-applying the same workflow refreshes its binding instead of duplicating it.
        {
            let mut st = app.workflow_turn.lock().await;
            let entry = st.entry(sid.to_string()).or_default();
            entry.bind(WorkflowBinding {
                id: "wf-unlock".to_string(),
                revision: 3,
                nodes: vec!["t1".into()],
                titles: vec!["Desbloquear laptop".into()],
            });
            assert_eq!(entry.bindings.len(), 2, "re-apply must not duplicate the binding");
            assert_eq!(entry.bindings[0].revision, 3, "revision is refreshed");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn stale_workflow_binding_is_dropped_when_the_checklist_is_replaced() {
        // Regression: a workflow applied to a checklist that was later replaced used to
        // keep its binding forever, so the post-task verdict reported "0/N pasos cerrados"
        // on every turn end. That produced 10 identical final reports in one session.
        let root = std::env::temp_dir().join(format!("kaede-wf-stale-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let cfg = AgentConfig::default();
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let sid = "wf-stale-sess";
        let _ = app.store.ensure_session(sid, "Stale test", "/tmp", "test-model").unwrap();

        // The workflow was applied: 3 nodes with ids t1..t3 and their titles.
        {
            let mut st = app.workflow_turn.lock().await;
            let entry = st.entry(sid.to_string()).or_default();
            entry.consulted = true;
            entry.bind(WorkflowBinding {
                id: "wf-stale".to_string(),
                revision: 1,
                nodes: vec!["t1".into(), "t2".into(), "t3".into()],
                titles: vec![
                    "Paso del workflow A".to_string(),
                    "Paso del workflow B".to_string(),
                    "Paso del workflow C".to_string(),
                ],
            });
        }

        // The agent replaces the checklist with an unrelated plan. Ids are reassigned
        // sequentially, so t1..t3 exist again — but with different titles.
        app.mark_workflow_none(sid, "test: plan replaced").await.unwrap();
        app.update_steps(
            sid,
            StepCommand::Set {
                steps: vec![
                    StepItem::new("Buscar ofertas", StepStatus::InProgress),
                    StepItem::new("Filtrar por nivel", StepStatus::Pending),
                    StepItem::new("Registrar postulaciones", StepStatus::Pending),
                ],
            },
        )
        .await
        .unwrap();

        // A node counts as present only when id AND title match, so the binding is stale.
        let steps = app.store.get_session(sid).unwrap().unwrap().steps;
        let state = app.workflow_turn.lock().await.get(sid).cloned().unwrap();
        let present = state.bindings[0].present_in(&steps);
        assert_eq!(present, 0, "replaced checklist must not match the old workflow nodes");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn preflight_context_anchors_after_user_turn_not_after_tools() {
        let root = std::env::temp_dir().join(format!("kaede-preflight-anchor-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let cfg = AgentConfig::default();
        let app = DaemonApp::initialize(cfg, paths).await.unwrap();
        let sid = "anchor-sess";
        let _ = app.store.ensure_session(sid, "Anchor test", "/tmp", "test-model").unwrap();

        app.store
            .append_message(
                sid,
                "user",
                "Arreglar el monitor de recursos",
                "",
                &[],
                None,
                None,
                &[],
                Some("<kaede_memory>\n1. [fact 0.9] Dato relevante\n</kaede_memory>"),
                ChannelKind::Telegram,
            )
            .unwrap();
        app.store
            .append_message(
                sid,
                "assistant",
                "Voy a revisar.",
                "",
                &[kaede_core::protocol::ToolCallRecord {
                    id: "call_1".into(),
                    name: "read_file".into(),
                    arguments: "{}".into(),
                }],
                None,
                None,
                &[],
                None,
                ChannelKind::Telegram,
            )
            .unwrap();
        app.store
            .append_message(
                sid,
                "tool",
                "file content",
                "",
                &[],
                Some("call_1"),
                Some("read_file"),
                &[],
                None,
                ChannelKind::Telegram,
            )
            .unwrap();

        let history = app.store.get_messages(sid, None).unwrap();
        let msgs = app.build_api_messages_with_image_limit("SYS", &history, 1);
        // Expected order: [system(SYS), user, system(preflight), assistant(tool_call), tool(result)]
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[2].role, "system");
        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[4].role, "tool");
        assert_eq!(msgs.len(), 5, "preflight must not be repeated after tool output");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn retry_notice_handles_infinite_and_bounded_modes() {
        let inf = format_retry_notice(4, 0, 15, "dns error");
        assert!(inf.contains("intento #4"), "got: {inf}");
        assert!(!inf.contains("/0"), "got: {inf}");

        let bounded = format_retry_notice(2, 6, 5, "timeout");
        assert!(bounded.contains("(2/6)"), "got: {bounded}");
    }

    #[tokio::test]
    async fn reasoning_history_hybrid_preserves_active_turn_and_sentinels_older_turns() {
        let root = std::env::temp_dir().join(format!("kaede-rc-hist-{}", Uuid::new_v4()));
        let mut cfg = AgentConfig::default();
        cfg.memory.enabled = false;
        cfg.provider.model = "deepseek-v4.1-flash-1214".to_string();
        let app = DaemonApp::initialize(cfg, test_paths(&root)).await.unwrap();
        let sid = "rc-hist-test";
        app.store
            .ensure_session(sid, "RC", &root.display().to_string(), "deepseek-v4.1-flash-1214")
            .unwrap();

        // Older completed turn with verbose reasoning -> collapses to sentinel " ".
        app.store
            .append_message(sid, "user", "turno 1", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        app.store
            .append_message(
                sid,
                "assistant",
                "ok 1",
                "Razonamiento viejo que no debe inflar el historial.",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::Cli,
            )
            .unwrap();

        // Active user turn with: (a) empty legacy row, (b) genuine reasoning,
        // (c) oversized reasoning (>4000 chars), (d) degenerate loop reasoning.
        app.store
            .append_message(sid, "user", "turno 2", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        app.store
            .append_message(sid, "assistant", "sin cot", "", &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        app.store
            .append_message(
                sid,
                "assistant",
                "con cot",
                "Analizando dependencias antes de editar Cargo.toml.",
                &[],
                None,
                None,
                &[],
                None,
                ChannelKind::Cli,
            )
            .unwrap();
        let oversized = format!("PLAN-INICIO-{}DECISION-FINAL", "a".repeat(5_500));
        app.store
            .append_message(sid, "assistant", "largo", &oversized, &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();
        let degenerate = "Let me check again.\n".repeat(300);
        assert!(reasoning_is_degenerate(&degenerate));
        app.store
            .append_message(sid, "assistant", "bucle", &degenerate, &[], None, None, &[], None, ChannelKind::Cli)
            .unwrap();

        let history = app.store.get_messages(sid, None).unwrap();
        let msgs = app.build_api_messages_for_model(
            "SYS",
            &history,
            "deepseek-v4.1-flash-1214",
            Some("max"),
            1,
        );
        let asst: Vec<Option<&str>> = msgs
            .iter()
            .filter(|m| m.role == "assistant")
            .map(|m| m.reasoning_content.as_deref())
            .collect();
        assert_eq!(asst.len(), 5);
        assert_eq!(asst[0], Some(REASONING_HISTORY_SENTINEL), "older turn collapses to sentinel");
        assert_eq!(asst[1], Some(REASONING_HISTORY_SENTINEL), "legacy empty row rescued by sentinel");
        assert_eq!(asst[2], Some("Analizando dependencias antes de editar Cargo.toml."));
        let clipped = asst[3].expect("oversized active turn kept clipped");
        assert!(clipped.chars().count() <= ACTIVE_TURN_REASONING_MAX_CHARS);
        assert!(clipped.starts_with("PLAN-INICIO-"));
        assert!(clipped.ends_with("DECISION-FINAL"));
        assert_eq!(asst[4], Some(REASONING_HISTORY_SENTINEL), "degenerate CoT replaced by sentinel");

        // Disabled effort (`none` or `None`) omits `reasoning_content` completely.
        let off = app.build_api_messages_for_model(
            "SYS",
            &history,
            "deepseek-v4.1-flash-1214",
            Some("none"),
            1,
        );
        assert!(off.iter().all(|m| m.reasoning_content.is_none()));

        // Strict provider rejection flag omits `reasoning_content` for that model only.
        app.llm.mark_strip_reasoning_history("deepseek-v4.1-flash-1214");
        let stripped = app.build_api_messages_for_model(
            "SYS",
            &history,
            "deepseek-v4.1-flash-1214",
            Some("max"),
            1,
        );
        assert!(stripped.iter().all(|m| m.reasoning_content.is_none()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fit_messages_collapses_reasoning_before_clipping_tools() {
        let mut msgs = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(MessageContent::Text("ok".to_string())),
                reasoning_content: Some("r".repeat(4_000)),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text("tool-output-preserved".repeat(20))),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("c1".to_string()),
                name: Some("bash".to_string()),
            },
        ];
        let original_tool = serde_json::to_value(&msgs[1].content).unwrap();
        let (_, after, clips) = fit_messages_to_payload_budget(
            &mut msgs,
            "m",
            &[],
            0.2,
            1024,
            Some("max"),
            kaede_llm::ReasoningParamStyle::Nested,
            1_200,
        );
        assert!(clips >= 1);
        assert!(after <= 1_200);
        assert_eq!(msgs[0].reasoning_content.as_deref(), Some(REASONING_HISTORY_SENTINEL));
        assert_eq!(serde_json::to_value(&msgs[1].content).unwrap(), original_tool);
    }

    #[test]
    fn route_reject_triggers_compact_only_when_payload_is_bloated() {
        let small = CompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text("hola".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            tools: Vec::new(),
            temperature: 0.2,
            max_tokens: 1024,
            reasoning_effort: Some("max".to_string()),
        };
        let reject_err = anyhow::anyhow!(
            "provider cheaperinference returned SSE error: status=400 (code=request_rejected): Every route rejected"
        );
        assert!(!should_compact_and_clip_on_error(&reject_err, &small));

        let mut huge = small.clone();
        huge.messages.push(ChatMessage {
            role: "tool".to_string(),
            content: Some(MessageContent::Text("<html>".repeat(30_000))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("c1".to_string()),
            name: Some("web_fetch".to_string()),
        });
        assert!(should_compact_and_clip_on_error(&reject_err, &huge));

        let ctx_err = anyhow::anyhow!("context_length_exceeded: maximum context length");
        assert!(should_compact_and_clip_on_error(&ctx_err, &small));
    }

    #[test]
    fn sequential_work_gate_blocks_rubber_stamping_and_double_batch_close() {
        let policy = kaede_core::steps::StepPolicy::default();
        let initial = kaede_core::steps::apply_step_command(
            Vec::new(),
            StepCommand::Set {
                steps: vec![
                    StepItem::new("Implementar validación principal", StepStatus::InProgress),
                    StepItem::new("Verificar comportamiento final", StepStatus::Pending),
                ],
            },
            &policy,
        )
        .unwrap()
        .steps;

        let close_t1 = StepCommand::UpdateNodes {
            updates: vec![kaede_core::steps::NodePatch {
                target: "t1".into(),
                title: None,
                status: Some(StepStatus::Done),
                note: Some("Validación agregada y compilada sin errores".into()),
                subtasks: None,
                add_subtasks: Vec::new(),
                prepend_subtasks: false,
            }],
        };

        let zero_work = check_leaf_work_gate(&initial, &close_t1, &policy, 0, false).unwrap_err();
        assert!(zero_work.contains("at least one work/verification tool"), "got: {zero_work}");

        let double_batch =
            check_leaf_work_gate(&initial, &close_t1, &policy, 2, true).unwrap_err();
        assert!(double_batch.contains("per turn batch"), "got: {double_batch}");

        assert!(check_leaf_work_gate(&initial, &close_t1, &policy, 1, false).unwrap());
    }

    #[tokio::test]
    async fn plan_stays_alive_until_trailing_memory_step_closes() {
        let root = std::env::temp_dir().join(format!("kaede-mem-retire-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let app = DaemonApp::initialize(AgentConfig::default(), paths).await.unwrap();
        let sid = "mem-retire-sess";
        let _ = app.store.ensure_session(sid, "Mem retire", "/tmp", "test-model").unwrap();
        app.mark_workflow_none(sid, "test: no workflow").await.unwrap();

        let mut s1 = StepItem::new("Implementar módulo de caché exacto", StepStatus::Done);
        s1.note = Some("cache.rs creado y compilado sin errores".into());
        let s2 = StepItem::new("Ejecutar pruebas del módulo de caché", StepStatus::InProgress);
        let mem = StepItem::new(
            "Guardar en Kaede Memory la decisión del caché",
            StepStatus::Pending,
        );
        app.update_steps(
            sid,
            StepCommand::Set {
                steps: vec![s1, s2, mem],
            },
        )
        .await
        .unwrap();

        // Closing the last non-memory step must NOT retire the checklist while the
        // trailing memory step is still pending.
        let after_work = app
            .update_steps(
                sid,
                StepCommand::UpdateNodes {
                    updates: vec![kaede_core::steps::NodePatch {
                        target: "t2".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        note: Some("18 tests en verde en kaede-llm".into()),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    }],
                },
            )
            .await
            .unwrap();
        assert!(!plan_is_finished(&after_work.steps));
        let persisted = app.store.get_session(sid).unwrap().unwrap().steps;
        assert!(
            !persisted.is_empty(),
            "checklist must remain persisted while trailing memory step is pending"
        );
        assert!(kaede_core::steps::has_pending_memory_step(&persisted));

        // Closing the memory step must succeed and then retire the finished plan.
        let mem_id = persisted
            .iter()
            .find(|s| kaede_core::steps::is_memory_step(&s.title))
            .and_then(|s| s.id.clone())
            .expect("trailing memory step must keep its id");
        let after_mem = app
            .update_steps(
                sid,
                StepCommand::UpdateNodes {
                    updates: vec![kaede_core::steps::NodePatch {
                        target: mem_id,
                        title: None,
                        status: Some(StepStatus::Done),
                        note: Some("Guardado en Kaede Memory con id de prueba".into()),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    }],
                },
            )
            .await
            .unwrap();
        assert!(plan_is_finished(&after_mem.steps));
        let retired = app.store.get_session(sid).unwrap().unwrap().steps;
        assert!(retired.is_empty(), "finished plan must retire once memory step closes");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parallel_batch_requires_every_call_to_be_parallel_safe() {
        assert!(batch_is_parallel_safe(&["read_file", "grep_search", "bash"]));
        assert!(batch_is_parallel_safe(&["list_dir", "web_fetch"]));
        // Una sola tool que muta estado degrada el batch entero a serie.
        assert!(!batch_is_parallel_safe(&["read_file", "update_steps"]));
        assert!(!batch_is_parallel_safe(&["bash", "memory_write"]));
        assert!(!batch_is_parallel_safe(&["edit_file", "read_file"]));
        assert!(!batch_is_parallel_safe(&[]));
    }

    #[tokio::test]
    async fn question_delivery_failure_unblocks_origin_channel_immediately() {
        let root = std::env::temp_dir().join(format!("kaede-qfail-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let app = DaemonApp::initialize(AgentConfig::default(), paths).await.unwrap();
        let sid = "tg-qfail-sess";
        let _ = app.store.ensure_session(sid, "QFail", "/tmp", "test-model").unwrap();
        app.store
            .set_channel_binding(ChannelKind::Telegram, "12345", sid, true)
            .unwrap();

        let ctrl = Arc::new(ActiveRunControl::new(
            "r1".into(),
            ChannelKind::Telegram,
            Arc::new(AtomicBool::new(false)),
        ));
        app.active_runs.lock().unwrap().insert(sid.to_string(), ctrl);

        let ask_app = Arc::clone(&app);
        let task = tokio::spawn(async move {
            ask_app
                .ask_question(
                    sid,
                    Some("ctx".into()),
                    vec![QuestionSpec {
                        question: "Continuar?".into(),
                        options: vec!["Sí".into(), "No".into()],
                        is_multi_select: false,
                    }],
                )
                .await
        });

        let qid = loop {
            if let Some(pq) = app.get_pending_question(sid).await {
                break pq.id;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        };

        app.report_question_delivery_failure(
            sid,
            &qid,
            ChannelKind::Telegram,
            "400 Bad Request: message is too long",
        )
        .await;

        let res = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("ask_question must unblock immediately on fatal delivery failure")
            .unwrap();
        let msg = res.unwrap_err().to_string();
        assert!(msg.contains("message is too long"), "got: {msg}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn question_delivery_failure_does_not_cancel_already_delivered_prompt() {
        let root = std::env::temp_dir().join(format!("kaede-qfail-ok-{}", Uuid::new_v4()));
        let paths = test_paths(&root);
        let app = DaemonApp::initialize(AgentConfig::default(), paths).await.unwrap();
        let sid = "tg-qok-sess";
        let _ = app.store.ensure_session(sid, "QOk", "/tmp", "test-model").unwrap();
        let ctrl = Arc::new(ActiveRunControl::new(
            "r2".into(),
            ChannelKind::Telegram,
            Arc::new(AtomicBool::new(false)),
        ));
        app.active_runs.lock().unwrap().insert(sid.to_string(), ctrl);

        let ask_app = Arc::clone(&app);
        let task = tokio::spawn(async move {
            ask_app
                .ask_question(
                    sid,
                    Some("ctx".into()),
                    vec![QuestionSpec {
                        question: "Ok?".into(),
                        options: vec!["Sí".into(), "No".into()],
                        is_multi_select: false,
                    }],
                )
                .await
        });

        let qid = loop {
            if let Some(pq) = app.get_pending_question(sid).await {
                break pq.id;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        };

        app.mark_question_delivered(&qid).await;
        app.report_question_delivery_failure(sid, &qid, ChannelKind::Telegram, "late error")
            .await;
        assert!(app.get_pending_question(sid).await.is_some());

        let answer = app
            .resolve_question(sid, &qid, vec![vec![0]], None)
            .await
            .unwrap();
        assert!(answer.contains("Sí"));
        assert_eq!(task.await.unwrap().unwrap(), answer);

        let _ = std::fs::remove_dir_all(&root);
    }
}
