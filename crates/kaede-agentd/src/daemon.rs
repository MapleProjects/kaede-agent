use crate::channels::{telegram, whatsapp};
use crate::ws;
use anyhow::Context;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    BackgroundTaskInfo, ChannelKind, ControlCommand, ImageAttachment, MediaDelivery,
    PendingQuestion, QuestionSpec, ServerEvent, SessionMode, SessionSummary, StepItem,
    StoredMessage, SubagentInfo, SubagentStatus, UsageMetrics,
};
use kaede_core::store::{ScheduledJob, StateStore};
use kaede_llm::{
    ApiToolCall, ApiToolFunction, ChatMessage, CompletionRequest, ContentPart, LlmClient,
    MessageContent, StreamObserver, build_payload, encode_image_attachment, types::ImageUrlRef,
};
use kaede_memory::{KaedeMemory, WriteRequest};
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
    subagent_sem: Arc<Semaphore>,
    registry: Mutex<Option<Arc<ToolRegistry>>>,
    subagent_defs: Mutex<HashMap<String, SubagentDef>>,
    subagent_records: Mutex<HashMap<String, SubagentRecord>>,
    pending_questions: Mutex<HashMap<String, (PendingQuestion, oneshot::Sender<String>)>>,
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
        let memory = Arc::new(KaedeMemory::open(
            cfg.memory.clone(),
            &paths.memory_db,
            qdrant_key,
            embed_key,
        )?);
        if cfg.memory.enabled
            && let Err(err) = memory.ensure_ready().await
        {
            tracing::warn!(error = %err, "Kaede Memory backend not ready at startup; will retry lazily");
        }

        let primary_key = cfg.resolve_secret(&cfg.provider.api_key, &cfg.provider.api_key_env, &env_map);
        let fallback_keys = cfg
            .provider
            .fallbacks
            .iter()
            .map(|fb| cfg.resolve_secret(&fb.api_key, &fb.api_key_env, &env_map))
            .collect();
        let llm = Arc::new(LlmClient::new(&cfg.provider, primary_key, fallback_keys)?);

        let mut effective_mcp = cfg.mcp.servers.clone();
        if !effective_mcp.contains_key(kaede_tools::mcp::CODEBASE_SERVER_NAME)
            && let Some(cmd) = discover_codebase_memory_bin(&paths)
        {
            effective_mcp.insert(
                kaede_tools::mcp::CODEBASE_SERVER_NAME.to_string(),
                kaede_core::config::McpServerConfig {
                    command: cmd,
                    args: vec!["serve".to_string()],
                    env: Default::default(),
                    deferred: false,
                    timeout_secs: 120,
                },
            );
        }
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

        let app = Arc::new(Self {
            subagent_sem: Arc::new(Semaphore::new(cfg.daemon.max_concurrent_subagents.max(1))),
            cfg,
            paths,
            store,
            memory,
            mcp,
            llm,
            events,
            session_locks: Mutex::new(HashMap::new()),
            abort_flags: Mutex::new(HashMap::new()),
            registry: Mutex::new(None),
            subagent_defs: Mutex::new(builtin_defs),
            subagent_records: Mutex::new(HashMap::new()),
            pending_questions: Mutex::new(HashMap::new()),
        });

        let reg = Arc::new(ToolRegistry::new(
            app.cfg.clone(),
            Arc::clone(&app.memory),
            Arc::clone(&app.mcp),
            app.paths.blobs_dir.clone(),
            Some(Arc::clone(&app) as Arc<dyn AgentCallbacks>),
        ));

        let (job_tx, mut job_rx) = mpsc::unbounded_channel::<JobFinishedEvent>();
        reg.jobs().set_exit_notifier(job_tx);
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

    pub fn ensure_session(&self, session_id: &str, cwd: Option<&str>) -> anyhow::Result<SessionSummary> {
        let fallback_cwd = cwd
            .map(str::to_string)
            .or_else(|| {
                std::env::current_dir()
                    .ok()
                    .map(|p| p.display().to_string())
            })
            .unwrap_or_else(|| ".".to_string());
        self.store
            .ensure_session(session_id, session_id, &fallback_cwd, &self.cfg.provider.model)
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
                &self.cfg.provider.model,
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
                let msgs = self.store.get_messages(&target, Some(80))?;
                let running = self.is_session_running(&target).await;
                let subagents = self.list_subagents_for_session(&target).await;
                let background_tasks = self.list_background_tasks_for_session(&target).await;
                let pending_question = self.get_pending_question(&target).await;
                self.emit(ServerEvent::Snapshot {
                    session: s.clone(),
                    messages: msgs,
                    running,
                    subagents,
                    background_tasks,
                    pending_question,
                });
                Ok(format!("Switched to session '{}' (cwd={})", s.id, s.cwd))
            }
            ControlCommand::NewSession { session_id: new_id, cwd } => {
                let prefix = match channel {
                    ChannelKind::Telegram => "tg",
                    ChannelKind::WhatsApp => "wa",
                    ChannelKind::Cli => "cli",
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
                        &self.cfg.provider.model,
                    )?
                };
                self.emit(ServerEvent::SessionUpdated { session: s.clone() });
                self.emit(ServerEvent::Snapshot {
                    session: s.clone(),
                    messages: Vec::new(),
                    running: false,
                    subagents: Vec::new(),
                    background_tasks: Vec::new(),
                    pending_question: None,
                });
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
                let _ = self.ensure_session(session_id, None)?;
                self.store.update_session_model(session_id, &model)?;
                if let Some(s) = self.store.get_session(session_id)? {
                    self.emit(ServerEvent::SessionUpdated { session: s });
                }
                Ok(format!("Model set to {model}"))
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
        }
    }

    /// Answer an out-of-band `/btw` question using a read-only snapshot without mutating history.
    pub async fn run_btw(&self, session_id: &str, question: &str) -> anyhow::Result<String> {
        let session = self.ensure_session(session_id, None)?;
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
            .complete_text(&session.model, api_msgs, 0.2, 2048)
            .await?;
        let answer = res.content.trim().to_string();
        self.emit(ServerEvent::BtwReply {
            session_id: session_id.to_string(),
            question: question.to_string(),
            answer: answer.clone(),
        });
        Ok(answer)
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
        self.emit(ServerEvent::TurnStart {
            session_id: session_id.to_string(),
            run_id: run_id.clone(),
            channel,
            user_text: user_text.to_string(),
            timestamp: Utc::now().to_rfc3339(),
        });

        let preflight = self.memory.preflight("user", user_text).await;
        let preflight_ctx = preflight.as_ref().map(|p| p.block.clone());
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
        let tools = registry.tool_definitions_with_policy(ToolPolicy {
            depth: 0,
            read_only: read_only_mode,
            allow_mcp: true,
            allow_subagents: true,
        });
        let cwd_path = PathBuf::from(&session.cwd);

        let mut turn_usage = UsageMetrics::default();
        let final_text: String;
        let mut collected_media: Vec<MediaDelivery> = Vec::new();
        let mut seen_tool_calls: HashSet<String> = HashSet::new();
        let mut used_tools = false;
        let mut step = 0usize;
        const MAX_MEDIA_PER_TURN: usize = 16;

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

            let history = self.store.get_messages(session_id, None)?;
            let has_images = history.iter().any(|m| !m.images.is_empty());
            let model_name = if has_images && !self.cfg.provider.vision_model.trim().is_empty() {
                self.cfg.provider.vision_model.clone()
            } else {
                session.model.clone()
            };

            let mut req = self.prepare_bounded_request(
                session_id,
                &system_prompt,
                &model_name,
                &tools,
                &history,
            ).await?;

            let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
            let events_tx = self.events.clone();
            let sid_clone = session_id.to_string();
            let rid_clone = run_id.clone();
            let forwarder = tokio::spawn(async move {
                while let Some(ev) = obs_rx.recv().await {
                    match ev {
                        StreamObserver::Reasoning(delta) => {
                            let _ = events_tx.send(ServerEvent::ReasoningDelta {
                                session_id: sid_clone.clone(),
                                run_id: rid_clone.clone(),
                                delta,
                            });
                        }
                        StreamObserver::Text(delta) => {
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
                            let _ = events_tx.send(ServerEvent::Notice {
                                session_id: sid_clone.clone(),
                                level: "warn".into(),
                                message: format!(
                                    "Reintentando proveedor ({attempt}/{max_attempts}) en {wait_secs}s: {reason}"
                                ),
                            });
                        }
                    }
                }
            });

            let mut completion = self.llm.stream_chat(&req, Some(obs_tx.clone())).await;
            if let Err(ref err) = completion
                && is_payload_too_large_error(err)
            {
                tracing::warn!(session_id, "LLM returned 413 Payload Too Large; auto-compacting and stripping older images");
                let _ = self.events.send(ServerEvent::Notice {
                    session_id: session_id.to_string(),
                    level: "warn".into(),
                    message: "Contexto pesado detectado (413), comprimiendo historial y reintentando".into(),
                });
                let _ = self.compact_session(session_id).await;
                let fresh_hist = self.store.get_messages(session_id, None)?;
                let api_messages = self.build_api_messages_with_image_limit(&system_prompt, &fresh_hist, 0);
                req = CompletionRequest {
                    model: model_name.clone(),
                    messages: api_messages,
                    tools: tools.clone(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                };
                completion = self.llm.stream_chat(&req, Some(obs_tx.clone())).await;
            }
            drop(obs_tx);
            let _ = forwarder.await;

            let completion = match completion {
                Ok(res) => res,
                Err(err) => {
                    let msg = format!("LLM error: {err:#}");
                    self.emit(ServerEvent::Error {
                        session_id: session_id.to_string(),
                        message: msg.clone(),
                    });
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
                channel,
            )?;

            if completion.tool_calls.is_empty() {
                final_text = completion.content;
                break;
            }

            if !completion.content.trim().is_empty() {
                let route = self
                    .store
                    .get_session(session_id)?
                    .map(|s| s.route)
                    .unwrap_or_else(|| session.route.clone());
                self.emit(ServerEvent::StepMessage {
                    session_id: session_id.to_string(),
                    run_id: run_id.clone(),
                    source_channel: channel,
                    route,
                    text: completion.content.clone(),
                });
            }

            used_tools = true;
            for tc in &completion.tool_calls {
                if abort.load(Ordering::SeqCst) {
                    break;
                }
                let max_prev = if tc.name == "bash" { 320 } else { 200 };
                let preview: String = tc.arguments.chars().take(max_prev).collect();
                self.emit(ServerEvent::ToolStart {
                    session_id: session_id.to_string(),
                    run_id: run_id.clone(),
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    preview,
                });

                let sig = format!("{}:{}", tc.name, tc.arguments);
                let skip_dedup = matches!(
                    tc.name.as_str(),
                    "update_steps"
                        | "ask_question"
                        | "manage_task"
                        | "send_message"
                        | "manage_subagents"
                        | "bash"
                );
                let out = if tc.name == "send_media" && collected_media.len() >= MAX_MEDIA_PER_TURN {
                    kaede_tools::ToolOutput {
                        text: format!(
                            "Media delivery limit ({MAX_MEDIA_PER_TURN} per turn) reached. send_media only delivers files to the user; use view_image if you need to inspect an image yourself."
                        ),
                        ok: false,
                        media: Vec::new(),
                        images: Vec::new(),
                        diff: None,
                    }
                } else if !skip_dedup && !seen_tool_calls.insert(sig) {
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
                    registry
                        .execute(
                            &tc.name,
                            &tc.arguments,
                            &ToolExecutionContext {
                                session_id: session_id.to_string(),
                                cwd: cwd_path.clone(),
                                depth: 0,
                                read_only: read_only_mode,
                                allow_mcp: true,
                                allow_subagents: true,
                            },
                        )
                        .await
                };

                collected_media.extend(out.media.clone());
                let res_preview: String = out.text.chars().take(160).collect();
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
                    channel,
                )?;
            }
        }

        // Check context threshold against the latest API step's true window occupancy.
        let latest_ctx = turn_usage.active_context_tokens();
        let limit = (self.cfg.prompt.context_window_tokens as f32
            * self.cfg.prompt.compact_threshold_ratio) as u64;
        if limit > 0 && latest_ctx > limit {
            let _ = self.compact_session(session_id).await;
        }

        if let Some(updated) = self.store.get_session(session_id)? {
            self.emit(ServerEvent::SessionUpdated {
                session: updated.clone(),
            });
            self.emit(ServerEvent::TurnComplete {
                session_id: session_id.to_string(),
                run_id: run_id.clone(),
                source_channel: channel,
                route: updated.route,
                final_text: final_text.clone(),
                media: collected_media,
                usage: turn_usage,
            });
        }

        if self.cfg.memory.enabled && self.cfg.memory.auto_learn && (used_tools || user_text.len() > 80)
        {
            let app_clone = Arc::clone(self);
            let user_copy = user_text.to_string();
            let reply_copy = final_text.clone();
            let sid_copy = session_id.to_string();
            tokio::spawn(async move {
                if let Err(err) = app_clone
                    .extract_and_store_learnings(&sid_copy, &user_copy, &reply_copy)
                    .await
                {
                    tracing::debug!(error = %err, "background auto_learn skipped");
                }
            });
        }

        Ok(final_text)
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
        let sources: Vec<String> = items.iter().map(|(_, i)| i.source.clone()).collect();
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
        if !inline_images {
            let names: Vec<&str> = images.iter().map(|i| i.source.as_str()).collect();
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
        for img in images {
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

    async fn prepare_bounded_request(
        &self,
        session_id: &str,
        system_prompt: &str,
        model: &str,
        tools: &[kaede_llm::ToolDefinition],
        history: &[StoredMessage],
    ) -> anyhow::Result<CompletionRequest> {
        const MAX_HTTP_PAYLOAD_BYTES: usize = 3_200_000;
        for max_imgs in [2usize, 1usize, 0usize] {
            let msgs = self.build_api_messages_with_image_limit(system_prompt, history, max_imgs);
            let bytes = measure_payload_bytes(
                model,
                &msgs,
                tools,
                self.cfg.provider.temperature,
                self.cfg.provider.max_tokens,
            );
            if bytes <= MAX_HTTP_PAYLOAD_BYTES {
                return Ok(CompletionRequest {
                    model: model.to_string(),
                    messages: msgs,
                    tools: tools.to_vec(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                });
            }
        }

        let _ = self.compact_session(session_id).await;
        let fresh_hist = self.store.get_messages(session_id, None)?;
        for max_imgs in [1usize, 0usize] {
            let msgs =
                self.build_api_messages_with_image_limit(system_prompt, &fresh_hist, max_imgs);
            let bytes = measure_payload_bytes(
                model,
                &msgs,
                tools,
                self.cfg.provider.temperature,
                self.cfg.provider.max_tokens,
            );
            if bytes <= MAX_HTTP_PAYLOAD_BYTES || max_imgs == 0 {
                return Ok(CompletionRequest {
                    model: model.to_string(),
                    messages: msgs,
                    tools: tools.to_vec(),
                    temperature: self.cfg.provider.temperature,
                    max_tokens: self.cfg.provider.max_tokens,
                });
            }
        }
        unreachable!()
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
        let last_user_idx = history.iter().rposition(|m| m.role == "user").unwrap_or(0);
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

        let mut pending_tool_images: Vec<(String, ImageAttachment)> = Vec::new();
        for (idx, msg) in history.iter().enumerate() {
            if msg.role == "tool" {
                let mut text_body = msg.content.clone();
                if !msg.images.is_empty() && self.cfg.provider.supports_vision {
                    if idx >= inline_threshold_idx {
                        for img in &msg.images {
                            pending_tool_images.push((msg.tool_name.clone().unwrap_or_default(), img.clone()));
                        }
                    } else {
                        let names: Vec<&str> = msg.images.iter().map(|i| i.source.as_str()).collect();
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

            // Flush any queued tool image attachments after the contiguous tool result block (OpenCode pattern).
            self.flush_pending_tool_images(&mut out, &mut pending_tool_images);

            let text_body = match (&msg.preflight_context, msg.role.as_str()) {
                (Some(ctx), "user") if !ctx.is_empty() => {
                    format!("<kaede_memory>\n{ctx}\n</kaede_memory>\n\n{}", msg.content)
                }
                _ => msg.content.clone(),
            };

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

            out.push(ChatMessage {
                role: msg.role.clone(),
                content,
                reasoning_content: if idx > last_user_idx && !msg.reasoning.is_empty() {
                    Some(msg.reasoning.clone())
                } else {
                    None
                },
                tool_calls: api_tool_calls,
                tool_call_id: msg.tool_call_id.as_deref().map(collapse_repeated_call_id),
                name: msg.tool_name.clone(),
            });
        }
        self.flush_pending_tool_images(&mut out, &mut pending_tool_images);
        out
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
                &self.cfg.provider.model,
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
    ) -> anyhow::Result<()> {
        if assistant_text.trim().is_empty() || user_text.len() < 30 {
            return Ok(());
        }
        let learn_model = if self.cfg.memory.learn_model.trim().is_empty() {
            self.cfg.provider.model.clone()
        } else {
            self.cfg.memory.learn_model.clone()
        };
        let prompt = format!(
            "Extract 0 to 2 durable technical facts, decisions, problems/fixes, or reusable procedures from this exchange. \
             Skip trivial chat or transient state. Return ONLY a JSON array of objects with keys: kind (fact|decision|problem|procedure|trace), summary, text, entities (array of strings).\n\n\
             USER: {}\nASSISTANT: {}",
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
                700,
            )
            .await?;

        let trimmed = res.content.trim();
        let json_slice = trimmed
            .find('[')
            .and_then(|start| trimmed.rfind(']').map(|end| &trimmed[start..=end]))
            .unwrap_or("[]");
        let items: Vec<Value> = serde_json::from_str(json_slice).unwrap_or_default();
        for item in items.into_iter().take(2) {
            let Some(text) = item.get("text").and_then(|v| v.as_str()) else {
                continue;
            };
            if text.trim().len() < 20 {
                continue;
            }
            let kind = item
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("fact")
                .to_string();
            let summary = item
                .get("summary")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let entities = item
                .get("entities")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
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
        let _permit = self
            .subagent_sem
            .acquire()
            .await
            .context("subagent semaphore closed")?;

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
        let tools = registry.tool_definitions_with_policy(ToolPolicy {
            depth,
            read_only: !enable_write,
            allow_mcp: enable_mcp,
            allow_subagents: enable_subagents && depth < 2,
        });
        let model = model_override
            .map(str::to_string)
            .unwrap_or_else(|| self.cfg.provider.model.clone());

        let mut final_output = String::from("Subagent reached max iterations without final answer.");
        for _ in 0..120 {
            if abort.load(Ordering::SeqCst) {
                final_output = "[Subagent terminated]".to_string();
                break;
            }
            let msgs_snapshot = {
                let guard = self.subagent_records.lock().await;
                guard
                    .get(sub_id)
                    .map(|r| r.messages.clone())
                    .context("subagent removed during execution")?
            };

            let res = self
                .llm
                .stream_chat(
                    &CompletionRequest {
                        model: model.clone(),
                        messages: msgs_snapshot,
                        tools: tools.clone(),
                        temperature: self.cfg.provider.temperature,
                        max_tokens: self.cfg.provider.max_tokens.min(4096),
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
                reasoning_content: if res.reasoning.is_empty() {
                    None
                } else {
                    Some(res.reasoning.clone())
                },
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
            for tc in res.tool_calls {
                if abort.load(Ordering::SeqCst) {
                    break;
                }
                let out = registry
                    .execute(
                        &tc.name,
                        &tc.arguments,
                        &ToolExecutionContext {
                            session_id: sub_id.to_string(),
                            cwd: workdir.clone(),
                            depth,
                            read_only: !enable_write,
                            allow_mcp: enable_mcp,
                            allow_subagents: enable_subagents && depth < 2,
                        },
                    )
                    .await;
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

#[async_trait]
impl AgentCallbacks for DaemonApp {
    async fn update_steps(
        &self,
        session_id: &str,
        steps: Vec<StepItem>,
    ) -> anyhow::Result<String> {
        self.store.update_session_steps(session_id, &steps)?;
        self.emit(ServerEvent::StepsUpdated {
            session_id: session_id.to_string(),
            steps: steps.clone(),
        });
        if let Some(updated) = self.store.get_session(session_id)? {
            self.emit(ServerEvent::SessionUpdated { session: updated });
        }
        let done = steps
            .iter()
            .filter(|s| matches!(s.status, kaede_core::protocol::StepStatus::Done))
            .count();
        Ok(format!("Updated {} checklist steps ({done}/{} done)", steps.len(), steps.len()))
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
        match wait_res {
            Ok(Ok(answer)) => Ok(answer),
            Ok(Err(_)) => anyhow::bail!("question prompt cancelled"),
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
        };
        self.store.add_schedule(&job)?;
        Ok(format!(
            "Scheduled job id={id} for session '{session_id}' (next_epoch={next_run}, one_shot={final_one_shot})"
        ))
    }

    async fn list_schedules(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(&self.store.list_schedules()?)?)
    }

    async fn cancel_schedule(&self, id: &str) -> anyhow::Result<bool> {
        self.store.cancel_schedule(id)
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

fn discover_codebase_memory_bin(paths: &KaedePaths) -> Option<String> {
    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join(kaede_tools::mcp::CODEBASE_SERVER_NAME);
            if candidate.is_file() {
                return Some(candidate.display().to_string());
            }
        }
    }
    if let Some(local_bin) = paths.config_dir.parent().and_then(|c| c.parent()).map(|h| h.join(".local/bin").join(kaede_tools::mcp::CODEBASE_SERVER_NAME))
        && local_bin.is_file()
    {
        return Some(local_bin.display().to_string());
    }
    None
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

fn measure_payload_bytes(
    model: &str,
    messages: &[ChatMessage],
    tools: &[kaede_llm::ToolDefinition],
    temperature: f32,
    max_tokens: u32,
) -> usize {
    let payload = build_payload(model, messages, tools, temperature, max_tokens);
    serde_json::to_vec(&payload).map(|v| v.len()).unwrap_or(0)
}

fn is_payload_too_large_error(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("413") || s.contains("payload too large") || s.contains("request entity too large")
}

/// Collapses repeated tool call IDs caused by legacy SSE delta concatenation bug.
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
    {
        let sched_app = Arc::clone(&app);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(5)).await;
                let now = Utc::now().timestamp();
                if let Ok(due) = sched_app.store.due_schedules(now) {
                    for job in due {
                        let next_epoch = job
                            .cron_expr
                            .as_deref()
                            .and_then(|expr| next_cron_epoch(expr, now).ok());
                        let _ = sched_app.store.mark_schedule_ran(&job, now, next_epoch);
                        let run_app = Arc::clone(&sched_app);
                        tokio::spawn(async move {
                            let _ = run_app
                                .run_turn(
                                    &job.session_id,
                                    &job.prompt,
                                    Vec::new(),
                                    ChannelKind::Cron,
                                    None,
                                )
                                .await;
                        });
                    }
                }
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

    // Spawn WhatsApp bridge adapter if enabled.
    if app.cfg.channels.whatsapp.enabled {
        let wa_app = Arc::clone(&app);
        tokio::spawn(async move {
            whatsapp::run_whatsapp_adapter(wa_app).await;
        });
    }

    ws::serve(app).await
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
