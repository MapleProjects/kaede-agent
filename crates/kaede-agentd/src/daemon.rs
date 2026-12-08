use crate::channels::{telegram, whatsapp};
use crate::ws;
use anyhow::Context;
use async_trait::async_trait;
use chrono::Utc;
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    ChannelKind, ControlCommand, ImageAttachment, MediaDelivery, ServerEvent, SessionSummary,
    StoredMessage, UsageMetrics,
};
use kaede_core::store::{ScheduledJob, StateStore};
use kaede_llm::{
    ApiToolCall, ApiToolFunction, ChatMessage, CompletionRequest, ContentPart, LlmClient,
    MessageContent, StreamObserver, encode_image_attachment, types::ImageUrlRef,
};
use kaede_memory::{KaedeMemory, WriteRequest};
use kaede_tools::{AgentCallbacks, McpManager, ToolExecutionContext, ToolRegistry};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex, Semaphore, broadcast, mpsc};
use uuid::Uuid;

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

        let mcp = Arc::new(McpManager::connect_all(&cfg.mcp.servers).await);
        let (events, _) = broadcast::channel(1024);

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
        });

        let reg = Arc::new(ToolRegistry::new(
            app.cfg.clone(),
            Arc::clone(&app.memory),
            Arc::clone(&app.mcp),
            app.paths.blobs_dir.clone(),
            Some(Arc::clone(&app) as Arc<dyn AgentCallbacks>),
        ));
        *app.registry.lock().await = Some(reg);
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
                self.emit(ServerEvent::Snapshot {
                    session: s.clone(),
                    messages: msgs,
                    running,
                });
                Ok(format!("Switched to session '{}' (cwd={})", s.id, s.cwd))
            }
            ControlCommand::NewSession { session_id: new_id, cwd } => {
                let id = new_id.unwrap_or_else(|| format!("s-{}", &Uuid::new_v4().to_string()[..8]));
                let s = self.ensure_session(&id, cwd.as_deref())?;
                self.emit(ServerEvent::SessionUpdated { session: s.clone() });
                Ok(format!("Created session '{}' (cwd={})", s.id, s.cwd))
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
        let tools = registry.tool_definitions(0);
        let cwd_path = PathBuf::from(&session.cwd);

        let mut turn_usage = UsageMetrics::default();
        let mut final_text = String::new();
        let mut collected_media: Vec<MediaDelivery> = Vec::new();
        let mut seen_tool_calls: HashSet<String> = HashSet::new();
        let mut used_tools = false;

        for _step in 0..self.cfg.daemon.max_turns.max(1) {
            if abort.load(Ordering::SeqCst) {
                final_text = "[Aborted by user]".to_string();
                break;
            }

            let history = self.store.get_messages(session_id, None)?;
            let api_messages = self.build_api_messages(&system_prompt, &history);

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
                    }
                }
            });

            let has_images = history.iter().any(|m| !m.images.is_empty());
            let model_name = if has_images && !self.cfg.provider.vision_model.trim().is_empty() {
                self.cfg.provider.vision_model.clone()
            } else {
                session.model.clone()
            };

            let req = CompletionRequest {
                model: model_name,
                messages: api_messages,
                tools: tools.clone(),
                temperature: self.cfg.provider.temperature,
                max_tokens: self.cfg.provider.max_tokens,
            };

            let completion = self.llm.stream_chat(&req, Some(obs_tx)).await;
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

            used_tools = true;
            for tc in &completion.tool_calls {
                if abort.load(Ordering::SeqCst) {
                    break;
                }
                let preview: String = tc.arguments.chars().take(160).collect();
                self.emit(ServerEvent::ToolStart {
                    session_id: session_id.to_string(),
                    run_id: run_id.clone(),
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    preview,
                });

                let sig = format!("{}:{}", tc.name, tc.arguments);
                let out = if !seen_tool_calls.insert(sig) {
                    kaede_tools::ToolOutput {
                        text: format!(
                            "Skipped duplicate identical call to '{}'. Use prior tool output or vary parameters.",
                            tc.name
                        ),
                        ok: false,
                        media: Vec::new(),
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
                });

                self.store.append_message(
                    session_id,
                    "tool",
                    &out.text,
                    "",
                    &[],
                    Some(&tc.id),
                    Some(&tc.name),
                    &[],
                    None,
                    channel,
                )?;
            }
        }

        self.store.add_usage(session_id, &turn_usage)?;

        // Check context threshold and compact only when nearing context window limit.
        let latest_ctx = turn_usage.input_tokens + turn_usage.cache_read_tokens;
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

    fn build_api_messages(&self, system_prompt: &str, history: &[StoredMessage]) -> Vec<ChatMessage> {
        let last_user_idx = history.iter().rposition(|m| m.role == "user").unwrap_or(0);
        let mut out = Vec::with_capacity(history.len() + 1);
        out.push(ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(system_prompt.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        for (idx, msg) in history.iter().enumerate() {
            let text_body = match (&msg.preflight_context, msg.role.as_str()) {
                (Some(ctx), "user") if !ctx.is_empty() => {
                    format!("<kaede_memory>\n{ctx}\n</kaede_memory>\n\n{}", msg.content)
                }
                _ => msg.content.clone(),
            };

            let content = if msg.role == "user" && !msg.images.is_empty() && self.cfg.provider.supports_vision
            {
                let mut parts = Vec::new();
                if !text_body.trim().is_empty() {
                    parts.push(ContentPart::Text { text: text_body });
                }
                for img in &msg.images {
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
                Some(MessageContent::Parts(parts))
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
                            id: tc.id.clone(),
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
                tool_call_id: msg.tool_call_id.clone(),
                name: msg.tool_name.clone(),
            });
        }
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

#[async_trait]
impl AgentCallbacks for DaemonApp {
    async fn spawn_subagent(
        &self,
        parent_session_id: &str,
        role: &str,
        prompt: &str,
        cwd: PathBuf,
        depth: usize,
    ) -> anyhow::Result<String> {
        let _permit = self
            .subagent_sem
            .acquire()
            .await
            .context("subagent semaphore closed")?;

        let sub_id = format!("{}:sub:{}", parent_session_id, &Uuid::new_v4().to_string()[..6]);
        let registry = self.tool_registry().await;
        let tools = registry.tool_definitions(depth);
        let mut messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text(format!(
                    "{}\n\nSubagent Role: {role}. Execute the task concisely and return only the verified findings.",
                    self.cfg.effective_system_prompt()
                ))),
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

        for _ in 0..30 {
            let res = self
                .llm
                .stream_chat(
                    &CompletionRequest {
                        model: self.cfg.provider.model.clone(),
                        messages: messages.clone(),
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
            messages.push(ChatMessage {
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
            });
            if res.tool_calls.is_empty() {
                return Ok(res.content);
            }
            for tc in res.tool_calls {
                let out = registry
                    .execute(
                        &tc.name,
                        &tc.arguments,
                        &ToolExecutionContext {
                            session_id: sub_id.clone(),
                            cwd: cwd.clone(),
                            depth,
                        },
                    )
                    .await;
                messages.push(ChatMessage {
                    role: "tool".into(),
                    content: Some(MessageContent::Text(out.text)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: Some(tc.id),
                    name: Some(tc.name),
                });
            }
        }
        Ok("Subagent reached max iterations without final answer.".to_string())
    }

    async fn schedule_job(
        &self,
        session_id: &str,
        prompt: &str,
        delay_secs: Option<i64>,
        interval_secs: Option<i64>,
    ) -> anyhow::Result<String> {
        let now = Utc::now().timestamp();
        let id = Uuid::new_v4().to_string()[..8].to_string();
        let (one_shot, next_run, interval) = if let Some(iv) = interval_secs {
            let iv = iv.max(10);
            (false, now + delay_secs.unwrap_or(iv), Some(iv))
        } else {
            let d = delay_secs.unwrap_or(60).max(5);
            (true, now + d, None)
        };
        let job = ScheduledJob {
            id: id.clone(),
            session_id: session_id.to_string(),
            prompt: prompt.to_string(),
            interval_secs: interval,
            next_run_epoch: next_run,
            last_run_epoch: None,
            one_shot,
            enabled: true,
        };
        self.store.add_schedule(&job)?;
        Ok(format!(
            "Scheduled job id={id} for session '{session_id}' (next_epoch={next_run}, one_shot={one_shot})"
        ))
    }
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
                        let _ = sched_app.store.mark_schedule_ran(&job, now);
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
