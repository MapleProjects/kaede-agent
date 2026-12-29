mod markdown;
mod mcp_memory;
mod setup;
mod tui;

use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use kaede_agentd::{DaemonApp, run_daemon};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{ChannelKind, ClientFrame, ImageAttachment, ServerEvent, SessionMode};
use kaede_core::store::StateStore;
use kaede_memory::{
    CredentialSaveRequest, CredentialUpdateRequest, DeleteRequest, KaedeMemory, RecallRequest,
    WriteRequest,
};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::Command;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing_subscriber::EnvFilter;
use tui::{TuiOptions, TuiStartup};

#[derive(Parser)]
#[command(name = "kaede", version, about = "Kaede Agent CLI, TUI, and daemon")]
struct Cli {
    /// Continue the most recent conversation instead of starting a clean session
    #[arg(short = 'c', long = "continue")]
    continue_latest: bool,
    /// Resume a previous session by ID
    #[arg(short = 'r', long = "resume", visible_alias = "conversation", short_alias = 's', alias = "session")]
    resume: Option<String>,
    /// Start an interactive TUI session and immediately send an initial prompt
    #[arg(short = 'i', long = "prompt-interactive")]
    prompt_interactive: Option<String>,
    /// Run a single prompt non-interactively and print the response
    #[arg(short = 'p', long = "print", alias = "prompt")]
    print_prompt: Option<String>,
    /// Initial execution mode (build | auto | plan)
    #[arg(long)]
    mode: Option<String>,
    /// Override model for the current session
    #[arg(long)]
    model: Option<String>,
    /// Add workspace directory hints (repeatable)
    #[arg(long = "add-dir")]
    add_dir: Vec<String>,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Attach interactive TUI to a shared session (use --latest to resume the newest one)
    Attach {
        #[arg(default_value = "main")]
        session: String,
        #[arg(long)]
        latest: bool,
        #[arg(long)]
        ws: Option<String>,
        #[arg(long)]
        no_autostart: bool,
    },
    /// Manage saved sessions (list or compact)
    Conversations {
        #[command(subcommand)]
        action: ConversationsCmd,
    },
    /// Send a one-shot prompt and print the response (starts clean unless --resume or -c is passed)
    Ask {
        prompt: String,
        #[arg(short = 'r', long = "resume", short_alias = 's', alias = "session")]
        session: Option<String>,
        #[arg(short = 'c', long = "continue")]
        continue_latest: bool,
        #[arg(short, long)]
        image: Vec<String>,
        #[arg(long)]
        standalone: bool,
    },
    /// Run the central kaede-agentd daemon in foreground
    Daemon,
    /// Initialize portable configuration, .env template, Qdrant + Jina memory stack, encrypted vault, and systemd units
    Init {
        #[arg(long)]
        force: bool,
        #[arg(long)]
        non_interactive: bool,
        /// Auto-register `kaede memory mcp` in detected external coding agents (Claude Code, Codex, Antigravity)
        #[arg(long)]
        setup_mcp: bool,
    },
    /// Safely deploy/restart kaede-agentd outside the caller cgroup (via systemd-run)
    Restart {
        #[arg(long)]
        bin: Option<PathBuf>,
    },
    /// External supervisor loop that keeps kaede-agentd running even after accidental stops or hangs
    Watchdog {
        #[arg(long, default_value_t = 10)]
        interval_secs: u64,
    },
    /// Query or maintain embedded Kaede Memory & Workflows directly
    Memory {
        #[command(subcommand)]
        action: MemoryCmd,
    },
    /// Manage encrypted accounts, passwords, and API keys in the Credential Vault Tree
    Vault {
        #[command(subcommand)]
        action: VaultCmd,
    },
    /// Discord bot check, intent verification, and invite URL helper
    Discord {
        #[command(subcommand)]
        action: DiscordCmd,
    },
    /// WhatsApp Multi-Device pairing helper
    Whatsapp {
        #[command(subcommand)]
        action: WhatsappCmd,
    },
    /// Verify connectivity to Qdrant, embedder, LLM provider, MCP servers, and channels
    Doctor,
    /// Inspect or hotplug MCP servers on the running daemon (no restart needed)
    Mcp {
        #[command(subcommand)]
        action: McpCmd,
    },
}

#[derive(Subcommand)]
enum McpCmd {
    /// List MCP servers with live connection status and tool counts
    List,
    /// Hotplug a new MCP server into the running daemon
    Add {
        name: String,
        command: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
        /// Expose tools eagerly instead of behind tool_search
        #[arg(long)]
        eager: bool,
        /// Do not write the server into config.toml
        #[arg(long)]
        no_persist: bool,
    },
    /// Remove an MCP server from the running daemon
    Remove {
        name: String,
        #[arg(long)]
        no_persist: bool,
    },
    /// Reconnect one server (or every server when NAME is omitted)
    Reload { name: Option<String> },
}

#[derive(Subcommand)]
enum MemoryCmd {
    Recall {
        query: String,
        #[arg(long, default_value_t = 5)]
        limit: usize,
        #[arg(long, default_value_t = 3000)]
        max_chars: usize,
    },
    Write {
        kind: String,
        text: String,
        #[arg(long)]
        summary: Option<String>,
        #[arg(long, value_delimiter = ',')]
        entities: Vec<String>,
    },
    Delete {
        point_id: String,
    },
    Compact {
        #[arg(long)]
        dry_run: bool,
    },
    Workflows {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    Stats,
    /// Run MCP stdio server sharing Qdrant Kaede Memory with external agents (Claude Code, Codex, Antigravity)
    Mcp {
        #[arg(long)]
        read_only: bool,
    },
    /// Run foreground localhost FastEmbed HTTP service (/embed, /recall, /health)
    Service,
    /// Verify and auto-install Qdrant vector DB + Jina FastEmbed model if missing
    Install,
    /// Register `kaede memory mcp` in detected external coding agents
    SetupMcp,
}

#[derive(Subcommand)]
enum VaultCmd {
    /// Render the hierarchical credential vault tree (secrets masked)
    Tree {
        #[arg(long)]
        category: Option<String>,
    },
    /// Search credentials by query, category, service, or linked workflow/memory ID
    Find {
        query: Option<String>,
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        service: Option<String>,
        #[arg(long)]
        linked_id: Option<String>,
    },
    /// Add or update an encrypted credential in the vault and memory index
    Add {
        #[arg(long)]
        service: String,
        #[arg(long)]
        secret: String,
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        label: Option<String>,
        #[arg(long, default_value = "account")]
        kind: String,
        #[arg(long)]
        username: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        notes: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        link: Vec<String>,
    },
    /// Decrypt and display one credential by ID
    Get { id: String },
    /// Edit metadata, tags, links, or rotate secret on an existing credential
    Update {
        id: String,
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        username: Option<String>,
        #[arg(long)]
        secret: Option<String>,
        #[arg(long)]
        notes: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Option<Vec<String>>,
    },
    /// Link an existing credential to a workflow or memory ID
    Link { id: String, target_id: String },
    /// Delete a credential from vault and memory index
    Delete { id: String },
}

#[derive(Subcommand)]
enum DiscordCmd {
    /// Verify bot token, Message Content Intent, owner user ID, and print invite link
    Check {
        /// Optional bot token override (defaults to config / DISCORD_BOT_TOKEN env)
        #[arg(long)]
        token: Option<String>,
    },
}

#[derive(Subcommand)]
enum WhatsappCmd {
    Pair,
}

#[derive(Subcommand)]
enum ConversationsCmd {
    /// List stored sessions
    List,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let cli = Cli::parse();

    // Keep TUI stdout clean from background tracing logs unless running daemon/doctor.
    let quiet_logs = matches!(
        cli.command,
        None | Some(Commands::Attach { .. })
            | Some(Commands::Ask { .. })
            | Some(Commands::Memory {
                action: MemoryCmd::Mcp { .. }
            })
    );
    if !quiet_logs {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }

    let paths = KaedePaths::resolve()?;
    let cfg = AgentConfig::load(&paths)?;

    let parsed_mode = cli.mode.as_deref().map(|m| match m.to_lowercase().as_str() {
        "plan" => SessionMode::Plan,
        _ => SessionMode::Build,
    });
    let add_dir_note = if cli.add_dir.is_empty() {
        None
    } else {
        Some(format!(
            "[Additional workspace directories: {}]",
            cli.add_dir.join(", ")
        ))
    };

    if let Some(prompt) = cli.print_prompt {
        let full_prompt = match add_dir_note {
            Some(ref note) => format!("{note}\n{prompt}"),
            None => prompt,
        };
        return cmd_ask(
            cfg,
            paths,
            cli.resume,
            cli.continue_latest,
            full_prompt,
            Vec::new(),
            false,
        )
        .await;
    }

    match cli.command {
        None => {
            ensure_provider_configured(&cfg, &paths)?;
            let startup = if let Some(s) = cli.resume {
                TuiStartup::Attach(s)
            } else if cli.continue_latest {
                TuiStartup::Latest
            } else {
                TuiStartup::Fresh
            };
            let initial_prompt = match (cli.prompt_interactive, add_dir_note) {
                (Some(p), Some(note)) => Some(format!("{note}\n{p}")),
                (Some(p), None) => Some(p),
                (None, _) => None,
            };
            tui::run_tui(
                &cfg,
                &paths,
                TuiOptions {
                    startup,
                    ws_url: None,
                    autostart: true,
                    initial_prompt,
                    initial_mode: parsed_mode,
                    initial_model: cli.model,
                    context_window_tokens: cfg.prompt.context_window_tokens as u64,
                },
            )
            .await
        }
        Some(Commands::Attach {
            session,
            latest,
            ws,
            no_autostart,
        }) => {
            let startup = if latest {
                TuiStartup::Latest
            } else {
                TuiStartup::Attach(session)
            };
            tui::run_tui(
                &cfg,
                &paths,
                TuiOptions {
                    startup,
                    ws_url: ws,
                    autostart: !no_autostart,
                    initial_prompt: cli.prompt_interactive,
                    initial_mode: parsed_mode,
                    initial_model: cli.model,
                    context_window_tokens: cfg.prompt.context_window_tokens as u64,
                },
            )
            .await
        }
        Some(Commands::Conversations { action }) => match action {
            ConversationsCmd::List => {
                let cwd = std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| ".".to_string());
                let store = StateStore::open(&paths.state_db, &cwd, &cfg.provider.model)?;
                for s in store.list_sessions()? {
                    println!(
                        "{:<22} | msgs={:<3} | mode={:<5} | {} ({})",
                        s.id,
                        s.message_count,
                        s.mode.as_str(),
                        s.title,
                        s.cwd
                    );
                }
                Ok(())
            }
        },
        Some(Commands::Daemon) => run_daemon(cfg, paths).await,
        Some(Commands::Init {
            force,
            non_interactive,
            setup_mcp,
        }) => cmd_init(&paths, force, non_interactive, setup_mcp).await,
        Some(Commands::Restart { bin }) => cmd_restart(bin.as_deref()),
        Some(Commands::Watchdog { interval_secs }) => cmd_watchdog(&cfg, interval_secs).await,
        Some(Commands::Ask {
            prompt,
            session,
            continue_latest,
            image,
            standalone,
        }) => {
            ensure_provider_configured(&cfg, &paths)?;
            cmd_ask(cfg, paths, session, continue_latest, prompt, image, standalone).await
        }
        Some(Commands::Memory { action }) => cmd_memory(&cfg, &paths, action).await,
        Some(Commands::Vault { action }) => cmd_vault(&cfg, &paths, action).await,
        Some(Commands::Discord { action }) => cmd_discord(&cfg, &paths, action).await,
        Some(Commands::Whatsapp { action }) => cmd_whatsapp(&cfg, &paths, action),
        Some(Commands::Doctor) => cmd_doctor(&cfg, &paths).await,
        Some(Commands::Mcp { action }) => cmd_mcp(&cfg, &paths, action).await,
    }
}

async fn cmd_ask(
    cfg: AgentConfig,
    paths: KaedePaths,
    session_opt: Option<String>,
    continue_latest: bool,
    prompt: String,
    image_paths: Vec<String>,
    standalone: bool,
) -> anyhow::Result<()> {
    let images: Vec<ImageAttachment> = image_paths
        .into_iter()
        .map(|source| ImageAttachment {
            name: std::path::Path::new(&source)
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_string),
            size: std::fs::metadata(&source).ok().map(|m| m.len()),
            source,
            mime: "image/jpeg".to_string(),
            caption: None,
        })
        .collect();

    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    if standalone {
        let app = DaemonApp::initialize(cfg, paths).await?;
        let target_sid = if let Some(s) = session_opt {
            s
        } else if continue_latest {
            app.store
                .get_latest_session()?
                .map(|s| s.id)
                .unwrap_or_else(|| "main".to_string())
        } else {
            app.store
                .create_fresh_session("cli", None, &cwd, &app.cfg.provider.model)?
                .id
        };
        let reply = app
            .run_turn(&target_sid, &prompt, images, ChannelKind::Cli, Some(cwd))
            .await?;
        println!("{reply}");
        return Ok(());
    }

    let stream = tui::connect_or_autostart(&cfg, &paths, true).await?;
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();

    let session = if let Some(s) = session_opt {
        let sub = ClientFrame::Subscribe {
            session_id: s.clone(),
        };
        writer
            .write_all(format!("{}\n", serde_json::to_string(&sub)?).as_bytes())
            .await?;
        s
    } else if continue_latest {
        let sub = ClientFrame::Subscribe {
            session_id: "__latest__".to_string(),
        };
        writer
            .write_all(format!("{}\n", serde_json::to_string(&sub)?).as_bytes())
            .await?;
        wait_snapshot_session_id(&mut lines, false).await?
    } else {
        let create = ClientFrame::CreateSession {
            title: None,
            cwd: Some(cwd.clone()),
            model: None,
            channel: Some(ChannelKind::Cli),
        };
        writer
            .write_all(format!("{}\n", serde_json::to_string(&create)?).as_bytes())
            .await?;
        wait_snapshot_session_id(&mut lines, true).await?
    };

    let frame = ClientFrame::SendMessage {
        session_id: session.clone(),
        text: prompt,
        images,
        channel: ChannelKind::Cli,
        cwd: Some(cwd),
    };
    writer
        .write_all(format!("{}\n", serde_json::to_string(&frame)?).as_bytes())
        .await?;

    let mut streamed = false;
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(ev) = serde_json::from_str::<ServerEvent>(&line) else {
            continue;
        };
        match ev {
            ServerEvent::TextDelta { session_id, delta, .. } if session_id == session => {
                print!("{delta}");
                use std::io::Write;
                let _ = std::io::stdout().flush();
                streamed = true;
            }
            ServerEvent::TurnRedirected {
                session_id,
                channel,
                user_text,
                ..
            } if session_id == session => {
                println!("\n[{channel}] {user_text}");
                streamed = false;
            }
            ServerEvent::StepMessage {
                session_id, text, ..
            } if session_id == session => {
                if !streamed && !text.trim().is_empty() {
                    println!("{text}");
                } else {
                    println!();
                }
                streamed = false;
            }
            ServerEvent::TurnComplete {
                session_id,
                final_text,
                usage,
                ..
            } if session_id == session => {
                if !streamed && !final_text.is_empty() {
                    println!("{final_text}");
                } else {
                    println!();
                }
                eprintln!(
                    "[session={session} | prompt={} (cached={} {:.1}%, new={}) | ctx={} | out={}]",
                    usage.total_prompt_tokens(),
                    usage.cache_read_tokens,
                    usage.cache_hit_ratio() * 100.0,
                    usage.input_tokens,
                    usage.active_context_tokens(),
                    usage.output_tokens
                );
                break;
            }
            ServerEvent::Error {
                session_id,
                message,
            } if session_id == session => {
                bail!("{message}");
            }
            _ => {}
        }
    }
    Ok(())
}

async fn wait_snapshot_session_id(
    lines: &mut tokio::io::Lines<BufReader<tokio::net::unix::OwnedReadHalf>>,
    require_fresh: bool,
) -> anyhow::Result<String> {
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(ev) = serde_json::from_str::<ServerEvent>(&line) else {
            continue;
        };
        if let ServerEvent::Snapshot { session, .. } = ev {
            let _ = require_fresh;
            return Ok(session.id);
        }
    }
    bail!("daemon closed stream before snapshot")
}

fn is_local_provider(base_url: &str) -> bool {
    let lower = base_url.to_lowercase();
    lower.contains("127.0.0.1") || lower.contains("localhost") || lower.contains("::1")
}

fn ensure_provider_configured(cfg: &AgentConfig, paths: &KaedePaths) -> anyhow::Result<()> {
    if is_local_provider(&cfg.provider.base_url) || !cfg.provider.fallbacks.is_empty() {
        return Ok(());
    }
    let env_map = cfg.load_env_map(paths);
    let key = cfg.resolve_secret(&cfg.provider.api_key, &cfg.provider.api_key_env, &env_map);
    if key.is_empty() {
        bail!(
            "No LLM API key configured for '{}' ({}). Run `kaede init` or set {}=... in {}",
            cfg.provider.name,
            cfg.provider.base_url,
            cfg.provider.api_key_env,
            paths.env_file.display()
        );
    }
    Ok(())
}

fn prompt_line(label: &str) -> String {
    use std::io::Write;
    print!("{label}");
    let _ = std::io::stdout().flush();
    let mut buf = String::new();
    let _ = std::io::stdin().read_line(&mut buf);
    buf.trim().to_string()
}

fn upsert_env_var(env_path: &std::path::Path, key: &str, value: &str) -> anyhow::Result<()> {
    let existing = std::fs::read_to_string(env_path).unwrap_or_default();
    let mut lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for line in existing.lines() {
        if let Some((k, _)) = line.trim().strip_prefix("export ").unwrap_or(line.trim()).split_once('=')
            && k.trim() == key
        {
            lines.push(format!("{key}={value}"));
            replaced = true;
        } else {
            lines.push(line.to_string());
        }
    }
    if !replaced {
        lines.push(format!("{key}={value}"));
    }
    std::fs::write(env_path, format!("{}\n", lines.join("\n")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(env_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

async fn cmd_init(
    paths: &KaedePaths,
    force: bool,
    non_interactive: bool,
    setup_mcp: bool,
) -> anyhow::Result<()> {
    paths.ensure_dirs()?;
    let interactive = !non_interactive && std::io::stdin().is_terminal();

    if !paths.env_file.exists() {
        let env_template = "# Kaede Agent secrets\n\
            KAEDE_LLM_API_KEY=\n\
            TELEGRAM_BOT_TOKEN=\n\
            DISCORD_BOT_TOKEN=\n\
            KAEDE_BACKEND_API_KEY=\n";
        std::fs::write(&paths.env_file, env_template)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&paths.env_file, std::fs::Permissions::from_mode(0o600));
        }
        println!("Created secrets template at {}", paths.env_file.display());
    }

    let effective_cfg = if paths.config_file.exists() && !force {
        println!(
            "Config already exists at {} (pass --force to overwrite)",
            paths.config_file.display()
        );
        AgentConfig::load(paths)?
    } else {
        let mut cfg = AgentConfig::default();

        if interactive {
            println!("\n=== Kaede Agent Setup ===");
            println!("Select your LLM provider:");
            println!("  1) OpenAI (https://api.openai.com/v1)");
            println!("  2) DeepSeek (https://api.deepseek.com/v1)");
            println!("  3) OpenRouter (https://openrouter.ai/api/v1)");
            println!("  4) Ollama local (http://127.0.0.1:11434/v1)");
            println!("  5) Custom OpenAI-compatible URL");
            println!("  6) Keep default ({} / {})", cfg.provider.name, cfg.provider.model);
            let choice = prompt_line("Choice [1-6, Enter=6]: ");
            match choice.as_str() {
                "1" => {
                    cfg.provider.name = "openai".to_string();
                    cfg.provider.base_url = "https://api.openai.com/v1".to_string();
                    cfg.provider.model = "gpt-4o-mini".to_string();
                }
                "2" => {
                    cfg.provider.name = "deepseek".to_string();
                    cfg.provider.base_url = "https://api.deepseek.com/v1".to_string();
                    cfg.provider.model = "deepseek-chat".to_string();
                }
                "3" => {
                    cfg.provider.name = "openrouter".to_string();
                    cfg.provider.base_url = "https://openrouter.ai/api/v1".to_string();
                    cfg.provider.model = "deepseek/deepseek-chat".to_string();
                }
                "4" => {
                    cfg.provider.name = "ollama".to_string();
                    cfg.provider.base_url = "http://127.0.0.1:11434/v1".to_string();
                    cfg.provider.model = "qwen2.5:14b".to_string();
                }
                "5" => {
                    let name = prompt_line("Provider name [custom]: ");
                    if !name.is_empty() {
                        cfg.provider.name = name;
                    }
                    let url = prompt_line("Base URL (e.g. https://api.example.com/v1): ");
                    if !url.is_empty() {
                        cfg.provider.base_url = url;
                    }
                }
                _ => {}
            }
            if matches!(choice.as_str(), "1" | "2" | "3" | "4" | "5") {
                let model_in = prompt_line(&format!("Model [{}]: ", cfg.provider.model));
                if !model_in.is_empty() {
                    cfg.provider.model = model_in;
                }
            }
            if !is_local_provider(&cfg.provider.base_url) {
                let api_key_in = prompt_line(&format!(
                    "API key for {} (stored in {}, Enter to skip): ",
                    cfg.provider.name,
                    paths.env_file.display()
                ));
                if !api_key_in.is_empty() {
                    upsert_env_var(&paths.env_file, &cfg.provider.api_key_env, &api_key_in)?;
                }
            }
        }

        cfg.save(&paths.config_file)?;
        println!(
            "Wrote {} (provider={}, model={}, memory={}+{})",
            paths.config_file.display(),
            cfg.provider.name,
            cfg.provider.model,
            cfg.memory.backend,
            cfg.memory.embed_provider
        );
        cfg
    };

    // Initialize encrypted credential vault file and master key with strict 0600 permissions.
    match kaede_memory::CredentialVault::open(&paths.vault_db, &paths.vault_key) {
        Ok(_) => println!("Initialized encrypted credential vault at {}", paths.vault_db.display()),
        Err(err) => println!("Note: could not initialize credential vault: {err:#}"),
    }

    // Verify and auto-install single Qdrant + FastEmbed Jina stack unless explicitly skipped.
    if std::env::var_os("KAEDE_OFFLINE").is_none() {
        // Modelos del OCR nativo (detección + reconocimiento de texto). Van al
        // directorio de datos del agente, no al sistema: así `ui_mouse
        // action=click_text` funciona sin instalar tesseract ni nada externo.
        match kaede_tools::ocr::warm_up() {
            Ok(dir) => println!("OCR nativo listo (modelos en {})", dir.display()),
            Err(err) => println!("Note: could not prepare native OCR models: {err:#}"),
        }

        if let Err(err) = setup::ensure_memory_stack(&effective_cfg.memory, paths).await {
            println!("Note: Kaede Memory stack check failed: {err:#}");
        } else {
            let env_map = effective_cfg.load_env_map(paths);
            let q_key = effective_cfg.resolve_secret(
                &effective_cfg.memory.qdrant_api_key,
                &effective_cfg.memory.qdrant_api_key_env,
                &env_map,
            );
            let e_key = effective_cfg.resolve_secret(
                &effective_cfg.memory.embed_api_key,
                &effective_cfg.memory.embed_api_key_env,
                &env_map,
            );
            if let Ok(mem) = KaedeMemory::open_with_vault(
                effective_cfg.memory.clone(),
                &paths.vault_db,
                &paths.vault_key,
                q_key,
                e_key,
            ) && let Err(err) = mem.ensure_ready().await
            {
                println!("Note: Qdrant collection init deferred: {err:#}");
            }
        }
    }

    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "kaede".to_string());

    // Optionally expose shared Kaede Memory via MCP for external agents (Claude Code, Codex, Antigravity).
    let pending_mcp = setup::inspect_external_mcp_clients()
        .into_iter()
        .filter(|s| !s.configured)
        .collect::<Vec<_>>();
    let apply_mcp = if setup_mcp {
        true
    } else if interactive && !pending_mcp.is_empty() {
        let names = pending_mcp
            .iter()
            .map(|s| s.agent_name)
            .collect::<Vec<_>>()
            .join(", ");
        let ans = prompt_line(&format!(
            "Configure shared `kaede memory mcp` for detected external agents ({names})? [Y/n]: "
        ));
        ans.is_empty() || matches!(ans.to_ascii_lowercase().as_str(), "y" | "yes" | "s" | "si" | "sí")
    } else {
        false
    };
    if apply_mcp {
        match setup::configure_external_mcp_clients(&exe) {
            Ok(actions) => {
                for a in actions {
                    println!("  MCP: {a}");
                }
            }
            Err(err) => println!("Note: external MCP setup skipped: {err:#}"),
        }
    }

    // Do not overwrite user's live systemd units when running inside an isolated KAEDE_HOME sandbox.
    if std::env::var_os("KAEDE_HOME").is_none()
        && let Some(cfg_dir) = dirs_systemd_user()
    {
        std::fs::create_dir_all(&cfg_dir)?;
        let unit_path = cfg_dir.join("kaede-agentd.service");
        let unit = build_systemd_user_unit(&exe);
        std::fs::write(&unit_path, unit)?;
        println!("Installed systemd user unit template at {}", unit_path.display());

        let watchdog_path = cfg_dir.join("kaede-watchdog.service");
        let watchdog_unit = build_watchdog_systemd_unit(&exe);
        std::fs::write(&watchdog_path, watchdog_unit)?;
        println!("Installed systemd watchdog unit at {}", watchdog_path.display());

        let reload_ok = Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status()
            .is_ok_and(|s| s.success());
        let enable_ok = reload_ok
            && Command::new("systemctl")
                .args(["--user", "enable", "kaede-agentd.service", "kaede-watchdog.service"])
                .status()
                .is_ok_and(|s| s.success());
        if enable_ok {
            let _ = Command::new("systemctl")
                .args(["--user", "start", "kaede-watchdog.service"])
                .status();
            println!("Enabled kaede-agentd.service and kaede-watchdog.service in systemd user manager");
        }
        if reload_ok
            && let Ok(user) = std::env::var("USER")
            && !user.trim().is_empty()
        {
            match Command::new("loginctl")
                .args(["enable-linger", user.trim()])
                .status()
            {
                Ok(s) if s.success() => {
                    println!("Enabled systemd lingering for user '{}' (starts at boot before login)", user.trim());
                }
                Ok(_) | Err(_) => {
                    println!("Note: run `loginctl enable-linger {}` if pre-login boot persistence is needed", user.trim());
                }
            }
        }
    }

    println!("\nNext: run `kaede doctor` to check setup, then `kaede` to start.");
    Ok(())
}

fn build_systemd_user_unit(exe: &str) -> String {
    format!(
        "[Unit]\n\
         Description=Kaede Agent Daemon\n\
         After=network-online.target qdrant.service kaede-qdrant.service\n\
         \n\
         [Service]\n\
         Type=simple\n\
         Environment=PATH=%h/.local/bin:%h/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/bin\n\
         ExecStart={exe} daemon\n\
         Restart=always\n\
         RestartSec=3\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    )
}

fn build_watchdog_systemd_unit(exe: &str) -> String {
    format!(
        "[Unit]\n\
         Description=Kaede Agent External Watchdog\n\
         After=default.target\n\
         \n\
         [Service]\n\
         Type=simple\n\
         Environment=PATH=%h/.local/bin:%h/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/bin\n\
         ExecStart={exe} watchdog --interval-secs 10\n\
         Restart=always\n\
         RestartSec=5\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    )
}

fn shell_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\"'\"'"))
}

/// Atomically install an optional binary and restart `kaede-agentd` from a detached systemd transient unit.
fn cmd_restart(bin_path: Option<&std::path::Path>) -> anyhow::Result<()> {
    let mut script_parts = Vec::new();
    if let Some(src) = bin_path {
        if !src.is_file() {
            bail!("binary does not exist: {}", src.display());
        }
        let target = std::env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME is not set")?
            .join(".local/bin/kaede");
        script_parts.push(format!(
            "install -m 755 {} {}",
            shell_quote(&src.display().to_string()),
            shell_quote(&target.display().to_string())
        ));
    }
    script_parts.push("systemctl --user restart kaede-agentd.service".to_string());
    let script = script_parts.join(" && ");

    let unit_name = format!(
        "kaede-self-restart-{}-{}",
        std::process::id(),
        chrono::Utc::now().timestamp_millis().rem_euclid(100_000)
    );
    let sd_run = Command::new("systemd-run")
        .args([
            "--user",
            "--unit",
            &unit_name,
            "--collect",
            "--property=Type=oneshot",
            "sh",
            "-c",
            &script,
        ])
        .status();

    match sd_run {
        Ok(s) if s.success() => {
            println!("Dispatched detached restart unit {unit_name}");
            Ok(())
        }
        _ => {
            let st = Command::new("sh")
                .args(["-c", &script])
                .status()
                .context("failed to execute fallback restart command")?;
            if !st.success() {
                bail!("restart command failed with {st}");
            }
            println!("Restarted kaede-agentd.service");
            Ok(())
        }
    }
}

fn systemctl_user_stdout(args: &[&str]) -> Option<String> {
    let out = Command::new("systemctl").arg("--user").args(args).output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn service_is_enabled_for_watchdog() -> bool {
    matches!(
        systemctl_user_stdout(&["is-enabled", "kaede-agentd.service"]).as_deref(),
        Some("enabled" | "enabled-runtime" | "static" | "indirect")
    )
}

/// Independent supervisor loop that starts stopped `kaede-agentd` and restarts wedged daemons.
async fn cmd_watchdog(cfg: &AgentConfig, interval_secs: u64) -> anyhow::Result<()> {
    let poll = std::time::Duration::from_secs(interval_secs.max(3));
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .build()?;
    let health_url = format!("http://{}/health", cfg.daemon.bind);
    let mut unhealthy_streak = 0u32;

    tracing::info!(
        interval_secs = poll.as_secs(),
        health_url = %health_url,
        "kaede-watchdog started"
    );

    loop {
        if !service_is_enabled_for_watchdog() {
            unhealthy_streak = 0;
            tokio::time::sleep(poll).await;
            continue;
        }

        let state = systemctl_user_stdout(&["is-active", "kaede-agentd.service"])
            .unwrap_or_else(|| "unknown".to_string());
        match state.as_str() {
            "activating" | "deactivating" | "reloading" => {
                unhealthy_streak = 0;
            }
            "inactive" | "failed" | "unknown" => {
                unhealthy_streak = 0;
                // Wait 6s so intentional `systemctl stop && cp && start` chains finish untouched.
                tokio::time::sleep(std::time::Duration::from_secs(6)).await;
                let recheck = systemctl_user_stdout(&["is-active", "kaede-agentd.service"])
                    .unwrap_or_else(|| "unknown".to_string());
                if matches!(recheck.as_str(), "inactive" | "failed" | "unknown") {
                    tracing::warn!(state = %recheck, "kaede-agentd is down; starting via watchdog");
                    let _ = Command::new("systemctl")
                        .args(["--user", "start", "kaede-agentd.service"])
                        .status();
                }
            }
            "active" => {
                let healthy = http
                    .get(&health_url)
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success());
                if healthy {
                    unhealthy_streak = 0;
                } else {
                    unhealthy_streak += 1;
                    tracing::warn!(
                        streak = unhealthy_streak,
                        "kaede-agentd active in systemd but /health check failed"
                    );
                    if unhealthy_streak >= 3 {
                        unhealthy_streak = 0;
                        tracing::error!("kaede-agentd unresponsive after 3 probes; restarting");
                        let _ = Command::new("systemctl")
                            .args(["--user", "restart", "kaede-agentd.service"])
                            .status();
                    }
                }
            }
            _ => {}
        }

        tokio::time::sleep(poll).await;
    }
}

fn dirs_systemd_user() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".config/systemd/user"))
}

async fn cmd_memory(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    action: MemoryCmd,
) -> anyhow::Result<()> {
    match action {
        MemoryCmd::Mcp { read_only } => {
            return mcp_memory::run_mcp_stdio(cfg, paths, read_only).await;
        }
        MemoryCmd::Service => {
            return kaede_agentd::embed_server::run_standalone_embed_service(
                cfg.clone(),
                paths.clone(),
            )
            .await;
        }
        MemoryCmd::Install => {
            return setup::ensure_memory_stack(&cfg.memory, paths).await;
        }
        MemoryCmd::SetupMcp => {
            let exe = std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "kaede".to_string());
            let actions = setup::configure_external_mcp_clients(&exe)?;
            if actions.is_empty() {
                println!("No supported external coding agents found (~/.claude.json, ~/.codex/config.toml, ~/.gemini/config/mcp_config.json, ~/.config/opencode/opencode.jsonc).");
            } else {
                for a in actions {
                    println!("{a}");
                }
            }
            return Ok(());
        }
        _ => {}
    }

    let env_map = cfg.load_env_map(paths);
    let q_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
    let e_key = cfg.resolve_secret(&cfg.memory.embed_api_key, &cfg.memory.embed_api_key_env, &env_map);
    let mem = KaedeMemory::open_with_vault(
        cfg.memory.clone(),
        &paths.vault_db,
        &paths.vault_key,
        q_key,
        e_key,
    )?;

    match action {
        MemoryCmd::Mcp { .. } | MemoryCmd::Service | MemoryCmd::Install | MemoryCmd::SetupMcp => unreachable!(),
        MemoryCmd::Recall {
            query,
            limit,
            max_chars,
        } => {
            let out = mem
                .recall(&RecallRequest {
                    query: Some(query),
                    limit,
                    max_chars,
                    ..Default::default()
                })
                .await?;
            println!("{out}");
        }
        MemoryCmd::Write {
            kind,
            text,
            summary,
            entities,
        } => {
            let res = mem
                .write_node(WriteRequest {
                    kind,
                    text,
                    summary,
                    scope: "global".into(),
                    project: None,
                    tags: Vec::new(),
                    entities,
                    links: Vec::new(),
                    supersedes_id: None,
                    source: Some("cli".into()),
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        MemoryCmd::Delete { point_id } => {
            let hits = mem
                .delete_nodes(DeleteRequest {
                    point_id: Some(point_id),
                    query: None,
                    limit: 1,
                    score_threshold: None,
                    dry_run: false,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&hits)?);
        }
        MemoryCmd::Compact { dry_run } => {
            let pairs = mem.compact_offline(dry_run).await?;
            println!("Found {} pair(s) (dry_run={dry_run})", pairs.len());
            for (old, new_id, sim, reason) in pairs {
                println!("  {old} -> {new_id} (sim={sim:.4}, {reason})");
            }
        }
        MemoryCmd::Workflows { limit } => {
            let list = mem.list_workflows(limit).await?;
            if list.is_empty() {
                println!("No saved workflows yet.");
            } else {
                for w in list {
                    println!(
                        "{} [{}] {} | steps={} rev={} runs={}",
                        w.id, w.kind, w.title, w.steps_count, w.revision, w.runs
                    );
                }
            }
        }
        MemoryCmd::Stats => {
            let st = mem.stats().await?;
            println!("{}", serde_json::to_string_pretty(&st)?);
        }
    }
    Ok(())
}

async fn cmd_vault(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    action: VaultCmd,
) -> anyhow::Result<()> {
    let env_map = cfg.load_env_map(paths);
    let q_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
    let e_key = cfg.resolve_secret(&cfg.memory.embed_api_key, &cfg.memory.embed_api_key_env, &env_map);
    let mem = KaedeMemory::open_with_vault(
        cfg.memory.clone(),
        &paths.vault_db,
        &paths.vault_key,
        q_key,
        e_key,
    )?;

    match action {
        VaultCmd::Tree { category } => {
            println!("{}", mem.credential_tree(category.as_deref())?);
        }
        VaultCmd::Find {
            query,
            category,
            service,
            linked_id,
        } => {
            let list = mem.find_credentials(
                query.as_deref(),
                category.as_deref(),
                service.as_deref(),
                linked_id.as_deref(),
                50,
            )?;
            println!("{}", serde_json::to_string_pretty(&list)?);
        }
        VaultCmd::Add {
            service,
            secret,
            category,
            label,
            kind,
            username,
            url,
            notes,
            tags,
            link,
        } => {
            let saved = mem
                .save_credential(CredentialSaveRequest {
                    id: None,
                    category,
                    service,
                    label,
                    kind: Some(kind),
                    username,
                    secret,
                    url,
                    notes,
                    tags,
                    entities: Vec::new(),
                    linked_ids: link,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&saved)?);
        }
        VaultCmd::Get { id } => match mem.get_credential_secret(&id)? {
            Some(sec) => println!("{}", serde_json::to_string_pretty(&sec)?),
            None => bail!("No credential found with id '{id}'"),
        },
        VaultCmd::Update {
            id,
            label,
            username,
            secret,
            notes,
            tags,
        } => match mem
            .update_credential(CredentialUpdateRequest {
                id: id.clone(),
                category: None,
                service: None,
                label,
                kind: None,
                username,
                secret,
                url: None,
                notes,
                tags,
                entities: None,
                linked_ids: None,
            })
            .await?
        {
            Some(updated) => println!("{}", serde_json::to_string_pretty(&updated)?),
            None => bail!("No credential found with id '{id}'"),
        },
        VaultCmd::Link { id, target_id } => {
            if mem.link_credential(&id, &target_id).await? {
                println!("Linked {id} -> {target_id}");
            } else {
                bail!("No credential found with id '{id}'");
            }
        }
        VaultCmd::Delete { id } => {
            if mem.delete_credential(&id).await? {
                println!("Deleted credential {id}");
            } else {
                bail!("No credential found with id '{id}'");
            }
        }
    }
    Ok(())
}

async fn cmd_discord(cfg: &AgentConfig, paths: &KaedePaths, action: DiscordCmd) -> anyhow::Result<()> {
    match action {
        DiscordCmd::Check { token } => {
            let env_map = cfg.load_env_map(paths);
            let resolved = token
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| {
                    cfg.resolve_secret(
                        &cfg.channels.discord.bot_token,
                        &cfg.channels.discord.bot_token_env,
                        &env_map,
                    )
                });
            if resolved.is_empty() {
                bail!(
                    "Missing Discord bot token. Set DISCORD_BOT_TOKEN in {} or pass --token",
                    paths.env_file.display()
                );
            }
            let http = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()?;
            let info = kaede_agentd::channels::discord::inspect_bot_application(&http, &resolved).await?;
            println!("Discord Bot: {} (app_id={})", info.bot_name, info.app_id);
            println!("Message Content Intent: {}", if info.message_content_intent { "ON" } else { "OFF (REQUIRED in Developer Portal -> Bot)" });
            println!("Server Members Intent: {}", if info.server_members_intent { "ON" } else { "OFF (optional when using numeric allowed_users)" });
            if let Some(cnt) = info.guild_count {
                println!("Servers joined: {cnt}");
            }
            if let Some(ref oid) = info.owner_id {
                let oname = info.owner_name.as_deref().unwrap_or(oid.as_str());
                println!("Application owner: @{oname} (user_id={oid}) -> put [\"{oid}\"] in [channels.discord].allowed_users");
            }
            println!("Invite URL: {}", info.invite_url());
            println!("Bot settings: https://discord.com/developers/applications/{}/bot", info.app_id);
            if cfg.channels.discord.allowed_users.is_empty() {
                println!("WARNING: [channels.discord].allowed_users is empty -> fail-closed mode rejects all Discord messages");
            }
        }
    }
    Ok(())
}

fn cmd_whatsapp(cfg: &AgentConfig, paths: &KaedePaths, action: WhatsappCmd) -> anyhow::Result<()> {
    match action {
        WhatsappCmd::Pair => {
            paths.ensure_dirs()?;
            let bridge = kaede_agentd::channels::whatsapp::resolve_bridge_bin(
                &cfg.channels.whatsapp.bridge_bin,
            );
            let status = Command::new(&bridge)
                .args([
                    "--pair",
                    "--db",
                    &paths.wa_data_dir.join("whatsmeow.db").display().to_string(),
                ])
                .status()
                .with_context(|| format!("failed to launch WhatsApp bridge '{bridge}'"))?;
            if !status.success() {
                bail!("WhatsApp bridge exited with {status}");
            }
        }
    }
    Ok(())
}

/// Send one control command to the running daemon and return its textual reply.
async fn send_control_command(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    command: kaede_core::protocol::ControlCommand,
) -> anyhow::Result<String> {
    let stream = tui::connect_or_autostart(cfg, paths, true).await?;
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();
    let frame = ClientFrame::Command {
        session_id: "__latest__".to_string(),
        command,
        channel: ChannelKind::Cli,
    };
    writer
        .write_all(format!("{}\n", serde_json::to_string(&frame)?).as_bytes())
        .await?;
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(180);
    while tokio::time::Instant::now() < deadline {
        let next = tokio::time::timeout(std::time::Duration::from_secs(30), lines.next_line()).await;
        let Ok(Ok(Some(line))) = next else {
            continue;
        };
        let Ok(ev) = serde_json::from_str::<ServerEvent>(&line) else {
            continue;
        };
        match ev {
            ServerEvent::Notice { message, .. } => return Ok(message),
            _ => {}
        }
    }
    anyhow::bail!("daemon did not answer the MCP command in time")
}

async fn cmd_mcp(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    action: McpCmd,
) -> anyhow::Result<()> {
    let command = match action {
        McpCmd::List => kaede_core::protocol::ControlCommand::McpList,
        McpCmd::Add {
            name,
            command,
            args,
            eager,
            no_persist,
        } => kaede_core::protocol::ControlCommand::McpAdd {
            name,
            command,
            args,
            env: Default::default(),
            deferred: Some(!eager),
            timeout_secs: None,
            persist: !no_persist,
        },
        McpCmd::Remove { name, no_persist } => kaede_core::protocol::ControlCommand::McpRemove {
            name,
            persist: !no_persist,
        },
        McpCmd::Reload { name } => kaede_core::protocol::ControlCommand::McpReload {
            name: name.unwrap_or_default(),
        },
    };
    let reply = send_control_command(cfg, paths, command).await?;
    println!("{reply}");
    Ok(())
}

async fn cmd_doctor(cfg: &AgentConfig, paths: &KaedePaths) -> anyhow::Result<()> {
    let env_map = cfg.load_env_map(paths);
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .build()?;

    println!("Config: {} (exists={})", paths.config_file.display(), paths.config_file.exists());
    println!("Data dir: {}", paths.data_dir.display());
    println!("Provider: {} ({}) model={}", cfg.provider.name, cfg.provider.base_url, cfg.provider.model);

    let llm_key = cfg.resolve_secret(&cfg.provider.api_key, &cfg.provider.api_key_env, &env_map);
    println!(
        "LLM API key configured: {}",
        if is_local_provider(&cfg.provider.base_url) {
            "not required (local endpoint)".to_string()
        } else {
            (!llm_key.is_empty()).to_string()
        }
    );

    let q_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
    let e_key = cfg.resolve_secret(&cfg.memory.embed_api_key, &cfg.memory.embed_api_key_env, &env_map);
    match KaedeMemory::open_with_vault(
        cfg.memory.clone(),
        &paths.vault_db,
        &paths.vault_key,
        q_key,
        e_key,
    ) {
        Ok(mem) => {
            let qdrant_ok = setup::probe_url_ok(&setup::qdrant_collections_url(&cfg.memory.qdrant_url), 800).await;
            println!("Qdrant ({}): {}", cfg.memory.qdrant_url, if qdrant_ok { "OK" } else { "DOWN" });
            match mem.stats().await {
                Ok(st) => println!(
                    "Kaede Memory: OK (backend={}, embed={}, collection={}, points={}, entities={})",
                    st.backend, cfg.memory.embed_provider, st.collection, st.total_points, st.entities_count
                ),
                Err(err) => println!("Kaede Memory: ERROR ({err:#})"),
            }
            let cached = kaede_memory::embeddings::find_cached_snapshot(
                &kaede_memory::embeddings::fastembed_cache_root(),
                &cfg.memory.embed_model,
            );
            println!(
                "FastEmbed Model ({}): {}",
                cfg.memory.embed_model,
                cached
                    .as_ref()
                    .map(|p| format!("cached ({})", p.display()))
                    .unwrap_or_else(|| "not cached yet (run `kaede memory install`)".to_string())
            );
            match mem.find_credentials(None, None, None, None, 100) {
                Ok(creds) => println!(
                    "Credential Vault: OK (entries={}, key_present={})",
                    creds.len(),
                    paths.vault_key.exists()
                ),
                Err(err) => println!("Credential Vault: ERROR ({err:#})"),
            }
        }
        Err(err) => println!("Kaede Memory / Vault init ERROR: {err:#}"),
    }
    println!("Built-in Tools: native memory_* + workflow + credential (direct to Qdrant+KaedeMemory), codebase graph, web_search, web_fetch");
    for st in setup::inspect_external_mcp_clients() {
        println!(
            "External Agent MCP ({}): {}",
            st.agent_name,
            if st.configured {
                format!("configured ({})", st.server_name.as_deref().unwrap_or("mcp"))
            } else {
                format!("not configured in {} (run `kaede memory setup-mcp`)", st.config_path.display())
            }
        );
    }

    let daemon_sock = cfg
        .daemon
        .unix_socket
        .clone()
        .unwrap_or_else(|| paths.daemon_socket.clone());
    println!("Daemon socket exists: {} ({})", daemon_sock.exists(), daemon_sock.display());
    if let Ok(r) = http.get(format!("http://{}/health", cfg.daemon.bind)).send().await {
        println!("Daemon HTTP health: {}", r.status());
    }
    if cfg.mcp.servers.is_empty() {
        println!("Global MCP servers: none");
    } else {
        let names: Vec<String> = cfg
            .mcp
            .servers
            .iter()
            .map(|(k, v)| format!("{k}({})", if v.deferred { "deferred" } else { "eager" }))
            .collect();
        println!("Global MCP servers ({}): {}", names.len(), names.join(", "));
    }

    let tg_key = cfg.resolve_secret(
        &cfg.channels.telegram.bot_token,
        &cfg.channels.telegram.bot_token_env,
        &env_map,
    );
    println!(
        "Telegram: enabled={}, token_present={}",
        cfg.channels.telegram.enabled,
        !tg_key.is_empty()
    );
    let dc_key = cfg.resolve_secret(
        &cfg.channels.discord.bot_token,
        &cfg.channels.discord.bot_token_env,
        &env_map,
    );
    let dc_users = cfg.channels.discord.allowed_users.len();
    println!(
        "Discord: enabled={}, token_present={}, allowed_users={}",
        cfg.channels.discord.enabled,
        !dc_key.is_empty(),
        dc_users
    );
    if !dc_key.is_empty() {
        match kaede_agentd::channels::discord::inspect_bot_application(&http, &dc_key).await {
            Ok(info) => {
                println!(
                    "  bot='{}' app_id={} message_content_intent={} owner_id={}",
                    info.bot_name,
                    info.app_id,
                    info.message_content_intent,
                    info.owner_id.as_deref().unwrap_or("-")
                );
            }
            Err(err) => println!("  Discord API check error: {err:#}"),
        }
    }
    let wa_bin = kaede_agentd::channels::whatsapp::resolve_bridge_bin(&cfg.channels.whatsapp.bridge_bin);
    println!(
        "WhatsApp: enabled={}, bridge_bin={}",
        cfg.channels.whatsapp.enabled, wa_bin
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn systemd_user_unit_includes_local_bin_path_and_default_target() {
        let unit = build_systemd_user_unit("/opt/kaede/bin/kaede");
        assert!(unit.contains("Environment=PATH=%h/.local/bin:%h/.cargo/bin:"));
        assert!(unit.contains("ExecStart=/opt/kaede/bin/kaede daemon"));
        assert!(unit.contains("WantedBy=default.target"));

        let wd = build_watchdog_systemd_unit("/opt/kaede/bin/kaede");
        assert!(wd.contains("ExecStart=/opt/kaede/bin/kaede watchdog --interval-secs 10"));
        assert!(wd.contains("WantedBy=default.target"));
    }
}
