use anyhow::{Context, bail};
use chrono::{DateTime, Datelike, Local, TimeZone, Timelike, Utc};
use ignore::WalkBuilder;
use kaede_core::protocol::BackgroundTaskInfo;
use kaede_llm::CancelSignal;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, mpsc};
use tokio::task::JoinHandle;
use uuid::Uuid;

/// Notification emitted when a background shell task terminates.
#[derive(Debug, Clone)]
pub struct JobFinishedEvent {
    pub job_id: String,
    pub session_id: Option<String>,
    pub command: String,
    pub cwd: String,
    pub exit_code: i32,
    pub output_tail: String,
}

struct JobEntry {
    session_id: Option<String>,
    command: String,
    cwd: String,
    started_at: DateTime<Utc>,
    output: Arc<Mutex<String>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    stdin: Option<ChildStdin>,
    child: Option<Child>,
    /// PID del proceso bash. Se persiste para poder re-adoptarlo tras un
    /// reinicio del daemon (el Child de tokio no sobrevive al proceso padre).
    pid: Option<u32>,
    /// Fichero donde se vuelca la salida. A diferencia de un pipe, sobrevive
    /// al reinicio del daemon: el hijo sigue escribiendo aunque el padre muera.
    log_path: Option<PathBuf>,
    /// Fichero JSON con los metadatos del job, para re-adoptarlo al arrancar.
    persist_path: Option<PathBuf>,
    /// Whether `poll_finished` has already emitted `JobFinishedEvent`.
    exit_emitted: bool,
    /// Whether a turn/caller has already consumed or killed this finished job.
    reported_to_turn: bool,
}

/// Manages background shell processes with stdin interaction and exit notifications.
#[derive(Clone, Default)]
pub struct JobManager {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
    watcher_running: Arc<AtomicBool>,
    exit_tx: Arc<std::sync::Mutex<Option<mpsc::UnboundedSender<JobFinishedEvent>>>>,
    /// Directorio donde se persisten los jobs (log + metadatos). Vacio = sin
    /// persistencia (tests y subagentes efimeros).
    jobs_dir: Arc<std::sync::Mutex<Option<PathBuf>>>,
}

impl JobManager {
    pub fn set_exit_notifier(&self, tx: mpsc::UnboundedSender<JobFinishedEvent>) {
        *self.exit_tx.lock().unwrap() = Some(tx);
    }

    /// Activa la persistencia en disco. Los jobs lanzados a partir de aqui
    /// escriben su salida a un fichero y guardan metadatos para poder
    /// re-adoptarlos si el daemon se reinicia.
    pub fn set_jobs_dir(&self, dir: PathBuf) {
        let _ = std::fs::create_dir_all(&dir);
        *self.jobs_dir.lock().unwrap() = Some(dir);
    }

    fn jobs_dir(&self) -> Option<PathBuf> {
        self.jobs_dir.lock().unwrap().clone()
    }

    pub async fn spawn(&self, command: &str, cwd: &Path) -> anyhow::Result<String> {
        self.spawn_for_session(command, cwd, None).await
    }

    pub async fn spawn_for_session(
        &self,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
    ) -> anyhow::Result<String> {
        let job_id = Uuid::new_v4().to_string()[..8].to_string();

        // Con persistencia activa, la salida va a un fichero en vez de a un
        // pipe. Un pipe muere con el proceso padre: si el daemon se reinicia,
        // el hijo recibe SIGPIPE y se pierde la salida. Un fichero sobrevive.
        let (log_path, persist_path) = match self.jobs_dir() {
            Some(dir) => {
                let log = dir.join(format!("{job_id}.log"));
                let meta = dir.join(format!("{job_id}.json"));
                (Some(log), Some(meta))
            }
            None => (None, None),
        };

        // El job debe sobrevivir a un reinicio del daemon. `setsid` NO basta:
        // systemd usa KillMode=control-group y mata todo el cgroup del
        // servicio, incluidos los procesos con sesion propia. La unica forma
        // de sacarlo es lanzarlo en su PROPIO cgroup con `systemd-run --scope`,
        // que lo registra como unidad transitoria independiente.
        let mut cmd = crate::detach::shell_command(command);
        cmd.current_dir(cwd).stdin(Stdio::piped());

        let out = Arc::new(Mutex::new(String::new()));
        let mut child = if let Some(ref log) = log_path {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log)
                .context("no se pudo abrir el log del job")?;
            let file_err = file.try_clone().context("no se pudo clonar el log")?;
            cmd.stdout(Stdio::from(file))
                .stderr(Stdio::from(file_err))
                .spawn()
                .context("failed to spawn background command")?
        } else {
            cmd.stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context("failed to spawn background command")?
        };

        // Sin fichero, se leen los pipes como antes.
        if log_path.is_none() {
            let _ = attach_child_output_readers(&mut child, Arc::clone(&out));
        }

        let pid = child.id();
        self.adopt_running_child_with(
            child,
            out,
            command,
            cwd,
            session_id,
            Some(job_id),
            pid,
            log_path,
            persist_path,
        )
        .await
    }

    /// Register an already-running child process into the background job registry without killing it.
    pub async fn adopt_running_child(
        &self,
        child: Child,
        output: Arc<Mutex<String>>,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
    ) -> anyhow::Result<String> {
        let pid = child.id();
        self.adopt_running_child_with(
            child, output, command, cwd, session_id, None, pid, None, None,
        )
        .await
    }

    /// Variante completa de adopcion, con job_id y rutas de persistencia.
    #[allow(clippy::too_many_arguments)]
    async fn adopt_running_child_with(
        &self,
        mut child: Child,
        output: Arc<Mutex<String>>,
        command: &str,
        cwd: &Path,
        session_id: Option<&str>,
        job_id: Option<String>,
        pid: Option<u32>,
        log_path: Option<PathBuf>,
        persist_path: Option<PathBuf>,
    ) -> anyhow::Result<String> {
        let stdin = child.stdin.take();
        let code = Arc::new(Mutex::new(None));
        let job_id = job_id.unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_string());
        let started_at = Utc::now();

        self.jobs.lock().await.insert(
            job_id.clone(),
            JobEntry {
                session_id: session_id.map(str::to_string),
                command: command.to_string(),
                cwd: cwd.display().to_string(),
                started_at,
                output,
                exit_code: code,
                stdin,
                child: Some(child),
                pid,
                log_path: log_path.clone(),
                persist_path: persist_path.clone(),
                exit_emitted: false,
                reported_to_turn: false,
            },
        );

        // Metadatos en disco para poder re-adoptar tras un reinicio.
        if let Some(ref meta) = persist_path {
            let record = json!({
                "job_id": job_id,
                "pid": pid,
                "session_id": session_id,
                "command": command,
                "cwd": cwd.display().to_string(),
                "started_at": started_at.to_rfc3339(),
                "log_path": log_path.as_ref().map(|p| p.display().to_string()),
            });
            let _ = std::fs::write(meta, serde_json::to_string_pretty(&record).unwrap_or_default());
        }

        self.ensure_watcher();
        Ok(job_id)
    }

    /// Re-adopta los jobs que sobrevivieron a un reinicio del daemon.
    ///
    /// Lee los metadatos persistidos, comprueba con `kill(pid, 0)` si el
    /// proceso sigue vivo y, si es asi, lo registra de nuevo leyendo su salida
    /// del fichero de log. Los que ya terminaron se marcan con su exit code
    /// desconocido y se dejan consultables.
    pub async fn restore_persisted(&self) -> usize {
        let Some(dir) = self.jobs_dir() else {
            return 0;
        };
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return 0;
        };

        let mut restored = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let Some(job_id) = rec.get("job_id").and_then(|v| v.as_str()) else {
                continue;
            };
            let pid = rec.get("pid").and_then(|v| v.as_u64()).map(|p| p as u32);
            let command = rec.get("command").and_then(|v| v.as_str()).unwrap_or("");
            let cwd = rec.get("cwd").and_then(|v| v.as_str()).unwrap_or("/");
            let session_id = rec.get("session_id").and_then(|v| v.as_str());
            let log_path = rec
                .get("log_path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let started_at = rec
                .get("started_at")
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(Utc::now);

            let alive = pid.map(process_alive).unwrap_or(false);

            // Cargar la salida ya escrita en el log.
            let existing = log_path
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .unwrap_or_default();
            let out = Arc::new(Mutex::new(existing));
            let code = Arc::new(Mutex::new(if alive { None } else { Some(-1) }));

            self.jobs.lock().await.insert(
                job_id.to_string(),
                JobEntry {
                    session_id: session_id.map(str::to_string),
                    command: command.to_string(),
                    cwd: cwd.to_string(),
                    started_at,
                    output: out,
                    exit_code: code,
                    stdin: None,
                    // Sin Child: el proceso no es hijo nuestro tras el reinicio.
                    // Se vigila por PID en poll_finished.
                    child: None,
                    pid,
                    log_path,
                    persist_path: Some(path.clone()),
                    exit_emitted: !alive,
                    reported_to_turn: !alive,
                },
            );
            restored += 1;
            tracing::info!(
                job_id = %job_id,
                pid = ?pid,
                alive,
                "job re-adoptado tras reinicio"
            );
        }

        if restored > 0 {
            self.ensure_watcher();
        }
        restored
    }

    fn ensure_watcher(&self) {
        if self
            .watcher_running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let mgr = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(350)).await;
                let (finished, has_running) = mgr.poll_finished().await;
                if let Some(tx) = mgr.exit_tx.lock().unwrap().clone() {
                    for ev in finished {
                        let _ = tx.send(ev);
                    }
                }
                if !has_running {
                    mgr.watcher_running.store(false, Ordering::SeqCst);
                    break;
                }
            }
        });
    }

    async fn poll_finished(&self) -> (Vec<JobFinishedEvent>, bool) {
        let mut jobs = self.jobs.lock().await;
        let mut finished = Vec::new();
        let mut any_running = false;

        for (id, entry) in jobs.iter_mut() {
            // Job con Child vivo (lanzado en este proceso).
            if let Some(ref mut ch) = entry.child {
                match ch.try_wait() {
                    Ok(Some(status)) => {
                        let (c, sig_note) = format_exit_note(status);
                        *entry.exit_code.lock().await = Some(c);
                        entry.child = None;
                        entry.stdin = None;
                        if let Some(note) = sig_note {
                            let mut guard = entry.output.lock().await;
                            if !guard.contains(&note) {
                                if !guard.is_empty() && !guard.ends_with('\n') {
                                    guard.push('\n');
                                }
                                guard.push('[');
                                guard.push_str(&note);
                                guard.push(']');
                            }
                        }
                        if !entry.exit_emitted {
                            entry.exit_emitted = true;
                            let out = entry.output.lock().await.clone();
                            finished.push(JobFinishedEvent {
                                job_id: id.clone(),
                                session_id: entry.session_id.clone(),
                                command: entry.command.clone(),
                                cwd: entry.cwd.clone(),
                                exit_code: c,
                                output_tail: tail_chars(&out, 2000),
                            });
                        }
                        cleanup_job_files(entry);
                    }
                    Ok(None) => {
                        any_running = true;
                    }
                    Err(_) => {
                        entry.child = None;
                        entry.stdin = None;
                    }
                }
                continue;
            }

            // If status() or list_infos() reaped the Child first, still emit JobFinishedEvent once.
            if let Some(c) = *entry.exit_code.lock().await {
                if !entry.exit_emitted {
                    entry.exit_emitted = true;
                    let out = entry.output.lock().await.clone();
                    finished.push(JobFinishedEvent {
                        job_id: id.clone(),
                        session_id: entry.session_id.clone(),
                        command: entry.command.clone(),
                        cwd: entry.cwd.clone(),
                        exit_code: c,
                        output_tail: tail_chars(&out, 2000),
                    });
                    cleanup_job_files(entry);
                }
                continue;
            }

            // Job re-adoptado tras un reinicio: no hay Child, se vigila el PID.
            if let Some(pid) = entry.pid {
                if process_alive(pid) {
                    any_running = true;
                    // Refrescar la salida desde el fichero de log.
                    if let Some(ref log) = entry.log_path
                        && let Ok(text) = std::fs::read_to_string(log)
                    {
                        let mut guard = entry.output.lock().await;
                        *guard = text;
                    }
                } else {
                    // El proceso termino mientras no estabamos: recoger salida
                    // final y marcar exit code desconocido (-1).
                    if let Some(ref log) = entry.log_path
                        && let Ok(text) = std::fs::read_to_string(log)
                    {
                        let mut guard = entry.output.lock().await;
                        *guard = text;
                    }
                    *entry.exit_code.lock().await = Some(-1);
                    if !entry.exit_emitted {
                        entry.exit_emitted = true;
                        let out = entry.output.lock().await.clone();
                        finished.push(JobFinishedEvent {
                            job_id: id.clone(),
                            session_id: entry.session_id.clone(),
                            command: entry.command.clone(),
                            cwd: entry.cwd.clone(),
                            exit_code: -1,
                            output_tail: tail_chars(&out, 2000),
                        });
                    }
                    cleanup_job_files(entry);
                }
            }
        }
        (finished, any_running)
    }

    pub async fn status(&self, job_id: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        if let Some(ref mut ch) = entry.child
            && let Ok(Some(status)) = ch.try_wait()
        {
            let (c, sig_note) = format_exit_note(status);
            *entry.exit_code.lock().await = Some(c);
            entry.child = None;
            entry.stdin = None;
            if let Some(note) = sig_note {
                let mut guard = entry.output.lock().await;
                if !guard.contains(&note) {
                    if !guard.is_empty() && !guard.ends_with('\n') {
                        guard.push('\n');
                    }
                    guard.push('[');
                    guard.push_str(&note);
                    guard.push(']');
                }
            }
        } else if entry.child.is_none()
            && entry.exit_code.lock().await.is_none()
            && let Some(pid) = entry.pid
        {
            if let Some(ref log) = entry.log_path
                && let Ok(text) = std::fs::read_to_string(log)
            {
                *entry.output.lock().await = text;
            }
            if !process_alive(pid) {
                *entry.exit_code.lock().await = Some(-1);
            }
        }
        let code = *entry.exit_code.lock().await;
        if code.is_some() {
            entry.reported_to_turn = true;
        }
        let out = entry.output.lock().await.clone();
        let tail = tail_chars(&out, 4000);
        let elapsed_secs = (Utc::now() - entry.started_at).num_seconds().max(0) as u64;
        Ok(json!({
            "job_id": job_id,
            "running": code.is_none(),
            "exit_code": code,
            "elapsed_secs": elapsed_secs,
            "cwd": entry.cwd,
            "command": entry.command,
            "output_tail": tail
        })
        .to_string())
    }

    pub async fn send_input(&self, job_id: &str, input: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        let stdin = entry
            .stdin
            .as_mut()
            .context("background job stdin is closed or job has exited")?;
        stdin
            .write_all(input.as_bytes())
            .await
            .context("failed to write stdin to background job")?;
        stdin.flush().await.ok();
        Ok(format!("Delivered {} bytes to job {job_id} stdin", input.len()))
    }

    pub async fn list(&self) -> String {
        let items: Vec<Value> = self
            .list_infos(None)
            .await
            .into_iter()
            .map(|info| {
                json!({
                    "job_id": info.id,
                    "running": info.running,
                    "exit_code": info.exit_code,
                    "elapsed_secs": info.elapsed_secs,
                    "command": info.command
                })
            })
            .collect();
        Value::Array(items).to_string()
    }

    pub async fn list_infos(&self, session_filter: Option<&str>) -> Vec<BackgroundTaskInfo> {
        let mut jobs = self.jobs.lock().await;
        let mut items = Vec::new();
        for (id, entry) in jobs.iter_mut() {
            if let Some(ref mut ch) = entry.child
                && let Ok(Some(status)) = ch.try_wait()
            {
                let (c, sig_note) = format_exit_note(status);
                *entry.exit_code.lock().await = Some(c);
                entry.child = None;
                entry.stdin = None;
                if let Some(note) = sig_note {
                    let mut guard = entry.output.lock().await;
                    if !guard.contains(&note) {
                        if !guard.is_empty() && !guard.ends_with('\n') {
                            guard.push('\n');
                        }
                        guard.push('[');
                        guard.push_str(&note);
                        guard.push(']');
                    }
                }
            }
            if let Some(filter) = session_filter
                && entry.session_id.as_deref() != Some(filter)
            {
                continue;
            }
            let code = *entry.exit_code.lock().await;
            let elapsed_secs = (Utc::now() - entry.started_at).num_seconds().max(0) as u64;
            items.push(BackgroundTaskInfo {
                id: id.clone(),
                session_id: entry.session_id.clone(),
                command: entry.command.clone(),
                cwd: entry.cwd.clone(),
                running: code.is_none(),
                exit_code: code,
                started_at: entry.started_at.to_rfc3339(),
                elapsed_secs,
            });
        }
        items.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        items
    }

    /// Atomically claim delivery of a finished job for a wake turn so duplicate wakeups never happen.
    pub async fn try_claim_report(&self, job_id: &str) -> bool {
        let mut jobs = self.jobs.lock().await;
        let Some(entry) = jobs.get_mut(job_id) else {
            return false;
        };
        if entry.reported_to_turn {
            return false;
        }
        entry.reported_to_turn = true;
        true
    }

    /// Collect all finished jobs for `session_id` not yet reported to a turn and mark them reported.
    pub async fn collect_unreported_finished(
        &self,
        session_id: &str,
    ) -> Vec<(String, String, i32, String)> {
        let mut jobs = self.jobs.lock().await;
        let mut results = Vec::new();
        for (id, entry) in jobs.iter_mut() {
            if entry.session_id.as_deref() != Some(session_id) || entry.reported_to_turn {
                continue;
            }
            if let Some(ref mut ch) = entry.child
                && let Ok(Some(status)) = ch.try_wait()
            {
                let (c, sig_note) = format_exit_note(status);
                *entry.exit_code.lock().await = Some(c);
                entry.child = None;
                entry.stdin = None;
                if let Some(note) = sig_note {
                    let mut guard = entry.output.lock().await;
                    if !guard.contains(&note) {
                        if !guard.is_empty() && !guard.ends_with('\n') {
                            guard.push('\n');
                        }
                        guard.push('[');
                        guard.push_str(&note);
                        guard.push(']');
                    }
                }
            }
            let Some(code) = *entry.exit_code.lock().await else {
                continue;
            };
            entry.reported_to_turn = true;
            if code == -9 {
                continue;
            }
            let out = entry.output.lock().await.clone();
            results.push((id.clone(), entry.command.clone(), code, tail_chars(&out, 4000)));
        }
        results
    }

    /// Mark finished jobs for `session_id` reported (e.g. when a turn is explicitly aborted).
    pub async fn mark_session_finished_reported(&self, session_id: &str) {
        let mut jobs = self.jobs.lock().await;
        for entry in jobs.values_mut() {
            if entry.session_id.as_deref() == Some(session_id)
                && entry.exit_code.lock().await.is_some()
            {
                entry.reported_to_turn = true;
            }
        }
    }

    pub async fn kill(&self, job_id: &str) -> anyhow::Result<String> {
        let (child_pid, mut child_handle, adopted_pid) = {
            let mut jobs = self.jobs.lock().await;
            let entry = jobs
                .get_mut(job_id)
                .with_context(|| format!("unknown job_id '{job_id}'"))?;

            if let Some(ch) = entry.child.take() {
                entry.stdin = None;
                let pid = ch.id().or(entry.pid);
                *entry.exit_code.lock().await = Some(-9);
                entry.reported_to_turn = true;
                entry.exit_emitted = true;
                cleanup_job_files(entry);
                (pid, Some(ch), None)
            } else if let Some(pid) = entry.pid
                && process_alive(pid)
            {
                *entry.exit_code.lock().await = Some(-9);
                entry.reported_to_turn = true;
                entry.exit_emitted = true;
                cleanup_job_files(entry);
                (None, None, Some(pid))
            } else {
                return Ok(format!("Background job {job_id} already finished"));
            }
        };

        if let Some(mut ch) = child_handle.take() {
            if let Some(pid) = child_pid {
                let _ = tokio::task::spawn_blocking(move || crate::detach::terminate_tree(pid)).await;
            }
            let _ = ch.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), ch.wait()).await;
            return Ok(match child_pid {
                Some(pid) => format!("Killed background job {job_id} (pid {pid})"),
                None => format!("Killed background job {job_id}"),
            });
        }

        if let Some(pid) = adopted_pid {
            let killed = tokio::task::spawn_blocking(move || kill_process_tree(pid))
                .await
                .unwrap_or(false);
            if killed {
                return Ok(format!("Killed background job {job_id} (pid {pid})"));
            }
            anyhow::bail!("no se pudo matar el job {job_id} (pid {pid})");
        }

        Ok(format!("Background job {job_id} already finished"))
    }
}

fn format_exit_note(status: std::process::ExitStatus) -> (i32, Option<String>) {
    if let Some(code) = status.code() {
        return (code, None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            let name = match sig {
                1 => "SIGHUP",
                2 => "SIGINT",
                3 => "SIGQUIT",
                9 => "SIGKILL",
                11 => "SIGSEGV",
                13 => "SIGPIPE",
                14 => "SIGALRM",
                15 => "SIGTERM",
                _ => "SIGNAL",
            };
            return (
                -1,
                Some(format!("process terminated by signal {sig} ({name})")),
            );
        }
    }
    (
        -1,
        Some("process terminated abnormally without exit code".to_string()),
    )
}

fn attach_child_output_readers(
    child: &mut Child,
    out: Arc<Mutex<String>>,
) -> (Option<JoinHandle<()>>, Option<JoinHandle<()>>) {
    let stdout_task = child
        .stdout
        .take()
        .map(|stdout| spawn_pipe_reader(stdout, Arc::clone(&out)));
    let stderr_task = child
        .stderr
        .take()
        .map(|stderr| spawn_pipe_reader(stderr, out));
    (stdout_task, stderr_task)
}

fn spawn_pipe_reader<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    out: Arc<Mutex<String>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut buf = [0u8; 4096];
        while let Ok(n) = reader.read(&mut buf).await {
            if n == 0 {
                break;
            }
            let text = sanitize_tool_output(&buf[..n]);
            if text.is_empty() {
                continue;
            }
            let mut guard = out.lock().await;
            guard.push_str(&text);
        }
    })
}

/// Convierte bytes crudos de un pipe en texto apto para el contexto del modelo.
///
/// Un `cat` de un binario (ELF, imagen, .deb) metia 259 KB de basura en el
/// historial y desestabilizaba el turno. Aqui se corta en el primer NUL, se
/// descartan los caracteres de control y se eliminan las secuencias ANSI.
pub fn sanitize_tool_output(raw: &[u8]) -> String {
    // Un NUL es la senal mas fiable de contenido binario: cortar ahi.
    let slice = match raw.iter().position(|b| *b == 0) {
        Some(idx) => &raw[..idx],
        None => raw,
    };
    let text = String::from_utf8_lossy(slice);
    strip_ansi_and_control(&text)
}

fn strip_ansi_and_control(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => {
                // CSI: ESC [ ... letra final. OSC: ESC ] ... BEL/ST.
                match chars.peek() {
                    Some('[') => {
                        chars.next();
                        for n in chars.by_ref() {
                            if ('@'..='~').contains(&n) {
                                break;
                            }
                        }
                    }
                    Some(']') => {
                        chars.next();
                        for n in chars.by_ref() {
                            if n == '\u{7}' || n == '\u{1b}' {
                                break;
                            }
                        }
                    }
                    _ => {
                        chars.next();
                    }
                }
            }
            '\n' | '\t' => out.push(c),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {}
            c => out.push(c),
        }
    }
    out
}

/// Sin tope: la salida completa del comando llega al modelo. El contexto de
/// deepseek-v4.1 es de 1M tokens, así que recortar por presupuesto solo perdía
/// información. Se conserva la función para no romper la API pública.
pub fn clip_for_model(text: &str) -> String {
    text.to_string()
}

/// Mata un proceso y sus hijos.
///
/// Primero intenta `systemctl --user stop` sobre la unidad transitoria del
/// scope (los jobs se lanzan con `systemd-run --scope`, asi que systemd sabe
/// cual es). Si no hay unidad, envia SIGTERM al grupo y luego SIGKILL.
fn kill_process_tree(pid: u32) -> bool {
    // Intentar por unidad de systemd: el scope se llama run-p<pid>-i<inv>.scope
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Ok(cgroup) = std::fs::read_to_string(format!("/proc/{name}/cgroup")) else {
                continue;
            };
            if cgroup.contains(&format!("run-p{pid}-")) {
                if let Some(unit) = cgroup
                    .split('/')
                    .next_back()
                    .map(|s| s.trim().to_string())
                    .filter(|s| s.ends_with(".scope"))
                {
                    let _ = std::process::Command::new("systemctl")
                        .args(["--user", "stop", &unit])
                        .output();
                    return true;
                }
            }
        }
    }

    // Fallback: SIGTERM al grupo, luego SIGKILL.
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &format!("-{pid}")])
        .output();
    std::thread::sleep(std::time::Duration::from_millis(300));
    if process_alive(pid) {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .output();
    }
    !process_alive(pid)
}

/// True si el proceso con ese PID sigue vivo.
///
/// Se usa `kill(pid, 0)`, que no envia ninguna senal: solo comprueba
/// permisos y existencia. Es la forma portable de sondear sin libc.
fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // /proc/<pid> existe solo mientras el proceso vive (o es zombie).
    let proc_dir = format!("/proc/{pid}");
    if !std::path::Path::new(&proc_dir).exists() {
        return false;
    }
    // Descartar zombies: el estado esta en /proc/<pid>/stat, campo 3.
    if let Ok(stat) = std::fs::read_to_string(format!("{proc_dir}/stat"))
        && let Some(rest) = stat.rsplit_once(')')
    {
        let state = rest.1.trim().chars().next().unwrap_or(' ');
        return state != 'Z';
    }
    true
}

/// Borra los ficheros de persistencia de un job terminado.
///
/// El log se conserva un rato por si el agente quiere releerlo; los metadatos
/// se borran para que no se re-adopte un job ya cerrado en el proximo arranque.
fn cleanup_job_files(entry: &JobEntry) {
    if let Some(ref meta) = entry.persist_path {
        let _ = std::fs::remove_file(meta);
    }
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    text.chars()
        .rev()
        .take(max_chars)
        .collect::<String>()
        .chars()
        .rev()
        .collect()
}

pub fn resolve_path(raw: &str, cwd: &Path) -> PathBuf {
    let expanded = if raw == "~" {
        dirs_home().unwrap_or_else(|| PathBuf::from(raw))
    } else if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = dirs_home() {
            home.join(rest)
        } else {
            PathBuf::from(raw)
        }
    } else {
        PathBuf::from(raw)
    };
    if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    }
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

pub fn read_file_lines(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> anyhow::Result<String> {
    read_file_range(path, start_line, end_line, None)
}

/// Read bounded line ranges (or trailing `tail_lines`) from a text file with directory and binary diagnostics.
pub fn read_file_range(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
    tail_lines: Option<usize>,
) -> anyhow::Result<String> {
    if path.is_dir() {
        bail!(
            "'{}' is a directory, not a file. Use `list_dir` to inspect its entries.",
            path.display()
        );
    }
    if !path.exists() {
        bail!("file not found: {}", path.display());
    }
    let bytes = read_file_bytes_bounded(path, MAX_READ_FILE_BYTES)?;
    let raw = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => {
            let kind = sniff_binary_kind(&bytes, path);
            bail!(
                "Binary/non-UTF8 file ({} bytes, detected: {kind}) at {}. Use view_image for images or inspect with specialized tools.",
                bytes.len(),
                path.display()
            );
        }
    };
    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return Ok(format!("{} is empty (0 lines)", path.display()));
    }

    let (start, end) = if let Some(tail) = tail_lines
        && start_line.is_none()
        && end_line.is_none()
    {
        let n = tail.max(1);
        (lines.len().saturating_sub(n) + 1, lines.len())
    } else {
        let s = start_line.unwrap_or(1).max(1);
        // Sin tope por defecto: si no se pasa `end_line`, se lee hasta el final del
        // archivo. El contexto del modelo es de 1M tokens, así que recortar a 400
        // líneas solo obligaba a pedir el resto en una segunda llamada.
        let e = end_line.unwrap_or(lines.len()).min(lines.len());
        (s, e)
    };

    if start > lines.len() {
        bail!(
            "start_line {start} exceeds file length ({} lines). Use start_line <= {} or pass tail_lines.",
            lines.len(),
            lines.len()
        );
    }
    if end < start {
        bail!("end_line ({end}) cannot be less than start_line ({start})");
    }
    let mut out = Vec::with_capacity(end.saturating_sub(start) + 2);
    out.push(format!(
        "Showing lines {start}-{end} of {} ({})",
        lines.len(),
        path.display()
    ));
    for idx in start..=end {
        out.push(format!("{idx}: {}", lines[idx - 1]));
    }
    Ok(out.join("\n"))
}

fn sniff_binary_kind(bytes: &[u8], path: &Path) -> String {
    if bytes.starts_with(&[0x7f, b'E', b'L', b'F']) {
        return "ELF executable/library".to_string();
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        return "PNG image".to_string();
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return "JPEG image".to_string();
    }
    if bytes.starts_with(b"%PDF-") {
        return "PDF document".to_string();
    }
    if bytes.starts_with(b"SQLite format 3\0") {
        return "SQLite database".to_string();
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return "ZIP/archive".to_string();
    }
    if bytes.starts_with(b"\0asm") {
        return "WebAssembly binary".to_string();
    }
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| format!("{ext} binary"))
        .unwrap_or_else(|| "binary".to_string())
}

/// Atomic edit operation for `edit_file`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditOp {
    pub target: String,
    pub replacement: String,
    #[serde(default)]
    pub replace_all: bool,
}

#[derive(Debug, Clone)]
pub struct EditResult {
    pub summary: String,
    pub diff: String,
}

pub fn write_file_content(path: &Path, content: &str, append: bool) -> anyhow::Result<String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if append {
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        f.write_all(content.as_bytes())?;
        Ok(format!("Appended {} bytes to {}", content.len(), path.display()))
    } else {
        fs::write(path, content)?;
        Ok(format!("Wrote {} bytes to {}", content.len(), path.display()))
    }
}

pub fn edit_file_exact(
    path: &Path,
    target: &str,
    replacement: &str,
    replace_all: bool,
) -> anyhow::Result<EditResult> {
    edit_file_multi(
        path,
        &[EditOp {
            target: target.to_string(),
            replacement: replacement.to_string(),
            replace_all,
        }],
    )
}

/// Apply one or more non-overlapping edits atomically against the current file contents and return a unified diff.
pub fn edit_file_multi(path: &Path, edits: &[EditOp]) -> anyhow::Result<EditResult> {
    if edits.is_empty() {
        bail!("edits list cannot be empty");
    }
    let raw = read_text_bounded(path, MAX_EDIT_FILE_BYTES)?;

    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut total_replaced = 0usize;

    for (idx, op) in edits.iter().enumerate() {
        if op.target.is_empty() {
            bail!("edit #{idx} has empty target");
        }
        let matches: Vec<(usize, &str)> = raw.match_indices(&op.target).collect();
        if matches.is_empty() {
            let diag = diagnose_missing_target(&raw, &op.target);
            bail!(
                "target text #{} not found in {}{diag}",
                idx + 1,
                path.display()
            );
        }
        if matches.len() > 1 && !op.replace_all {
            bail!(
                "target #{} matched {} times in {}; provide more context or set replace_all=true",
                idx + 1,
                matches.len(),
                path.display()
            );
        }
        for (start, m) in matches {
            spans.push((start, start + m.len(), op.replacement.as_str()));
            total_replaced += 1;
        }
    }

    spans.sort_by_key(|(s, e, _)| (*s, *e));
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            bail!(
                "overlapping edit targets detected near byte {} in {}",
                w[1].0,
                path.display()
            );
        }
    }

    let mut updated = String::with_capacity(raw.len());
    let mut cursor = 0usize;
    for (start, end, repl) in spans {
        updated.push_str(&raw[cursor..start]);
        updated.push_str(repl);
        cursor = end;
    }
    updated.push_str(&raw[cursor..]);

    fs::write(path, &updated)?;
    let diff = generate_unified_diff(&raw, &updated, &path.display().to_string());
    Ok(EditResult {
        summary: format!(
            "Edited {} ({total_replaced} replacement(s) across {} edit(s))",
            path.display(),
            edits.len()
        ),
        diff,
    })
}

fn diagnose_missing_target(raw: &str, target: &str) -> String {
    let raw_lf = raw.replace("\r\n", "\n");
    let target_lf = target.replace("\r\n", "\n");
    if raw_lf.contains(&target_lf) {
        return " (line endings differ: file uses CRLF/LF differently than target)".to_string();
    }
    let Some(anchor) = target_lf.lines().map(str::trim).find(|l| l.len() >= 4) else {
        return String::new();
    };
    let mut hints = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.trim().contains(anchor) || anchor.contains(line.trim()) && line.trim().len() >= 6 {
            let clipped: String = line.chars().take(100).collect();
            hints.push(format!("line {}: {}", idx + 1, clipped));
            if hints.len() >= 3 {
                break;
            }
        }
    }
    if hints.is_empty() {
        " (anchor line not present; re-read target lines with read_file)".to_string()
    } else {
        format!(
            " (hint: check whitespace/exact indentation; candidate matches: {})",
            hints.join(" | ")
        )
    }
}

/// Generate a compact unified diff for display in TUI and tool results.
pub fn generate_unified_diff(before: &str, after: &str, label: &str) -> String {
    if before == after {
        return String::new();
    }
    let a: Vec<&str> = before.lines().collect();
    let b: Vec<&str> = after.lines().collect();

    // Trim common prefix and suffix to keep LCS fast and focused.
    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut a_end = a.len();
    let mut b_end = b.len();
    while a_end > prefix && b_end > prefix && a[a_end - 1] == b[b_end - 1] {
        a_end -= 1;
        b_end -= 1;
    }

    #[derive(Clone, Copy)]
    enum Op<'a> {
        Eq(usize, &'a str),
        Del(&'a str),
        Add(&'a str),
    }

    let mut ops: Vec<Op<'_>> = Vec::new();
    for (idx, line) in a[..prefix].iter().enumerate() {
        ops.push(Op::Eq(idx + 1, line));
    }

    let mid_a = &a[prefix..a_end];
    let mid_b = &b[prefix..b_end];
    if mid_a.len() * mid_b.len() <= 250_000 {
        let m = mid_a.len();
        let n = mid_b.len();
        let mut dp = vec![vec![0u32; n + 1]; m + 1];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i][j] = if mid_a[i] == mid_b[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < m && j < n {
            if mid_a[i] == mid_b[j] {
                ops.push(Op::Eq(prefix + i + 1, mid_a[i]));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push(Op::Del(mid_a[i]));
                i += 1;
            } else {
                ops.push(Op::Add(mid_b[j]));
                j += 1;
            }
        }
        while i < m {
            ops.push(Op::Del(mid_a[i]));
            i += 1;
        }
        while j < n {
            ops.push(Op::Add(mid_b[j]));
            j += 1;
        }
    } else {
        for line in mid_a {
            ops.push(Op::Del(line));
        }
        for line in mid_b {
            ops.push(Op::Add(line));
        }
    }

    for (offset, line) in a[a_end..].iter().enumerate() {
        ops.push(Op::Eq(a_end + offset + 1, line));
    }

    let changed_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, op)| match op {
            Op::Del(_) | Op::Add(_) => Some(idx),
            Op::Eq(_, _) => None,
        })
        .collect();
    if changed_indices.is_empty() {
        return String::new();
    }

    let ctx = 2usize;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in changed_indices {
        let s = idx.saturating_sub(ctx);
        let e = (idx + ctx + 1).min(ops.len());
        if let Some(last) = ranges.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            ranges.push((s, e));
        }
    }

    let mut out = vec![format!("--- a/{label}"), format!("+++ b/{label}")];
    for (s, e) in ranges {
        let start_line = ops[s..]
            .iter()
            .find_map(|o| match o {
                Op::Eq(l, _) => Some(*l),
                _ => None,
            })
            .unwrap_or(prefix + 1);
        let old_count = ops[s..e]
            .iter()
            .filter(|o| matches!(o, Op::Eq(_, _) | Op::Del(_)))
            .count();
        let new_count = ops[s..e]
            .iter()
            .filter(|o| matches!(o, Op::Eq(_, _) | Op::Add(_)))
            .count();
        out.push(format!("@@ -{start_line},{old_count} +{start_line},{new_count} @@"));
        for op in &ops[s..e] {
            match op {
                Op::Eq(_, l) => out.push(format!(" {l}")),
                Op::Del(l) => out.push(format!("-{l}")),
                Op::Add(l) => out.push(format!("+{l}")),
            }
        }
    }
    out.join("\n")
}

/// Compute the next local epoch matching a standard 5-field cron expression (`m h dom mon dow`).
pub fn next_cron_epoch(expr: &str, after_epoch: i64) -> anyhow::Result<i64> {
    let fields: Vec<&str> = expr.split_whitespace().collect();
    if fields.len() != 5 {
        bail!("cron expression must have 5 fields (min hour dom month dow), got '{}'", expr);
    }
    let mins = parse_cron_field(fields[0], 0, 59)?;
    let hours = parse_cron_field(fields[1], 0, 23)?;
    let doms = parse_cron_field(fields[2], 1, 31)?;
    let months = parse_cron_field(fields[3], 1, 12)?;
    let dows = parse_cron_field(fields[4], 0, 6)?;

    let mut candidate = after_epoch - (after_epoch % 60) + 60;
    let limit = candidate + 366 * 86_400;
    while candidate <= limit {
        if let Some(dt) = Local.timestamp_opt(candidate, 0).single() {
            let m = dt.minute() as u32;
            let h = dt.hour() as u32;
            let dom = dt.day();
            let mon = dt.month();
            let dow = dt.weekday().num_days_from_sunday();
            if mins.contains(&m)
                && hours.contains(&h)
                && doms.contains(&dom)
                && months.contains(&mon)
                && dows.contains(&dow)
            {
                return Ok(candidate);
            }
        }
        candidate += 60;
    }
    bail!("no cron match within 366 days for '{expr}'")
}

fn parse_cron_field(spec: &str, min: u32, max: u32) -> anyhow::Result<Vec<u32>> {
    let mut vals = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        let (range_part, step) = if let Some((r, s)) = part.split_once('/') {
            let st: u32 = s.parse().with_context(|| format!("invalid cron step '{s}'"))?;
            if st == 0 {
                bail!("cron step cannot be 0");
            }
            (r, st)
        } else {
            (part, 1)
        };

        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let sa: u32 = a.parse().with_context(|| format!("invalid cron value '{a}'"))?;
            let sb: u32 = b.parse().with_context(|| format!("invalid cron value '{b}'"))?;
            if sa < min || sb > max || sa > sb {
                bail!("cron range '{range_part}' out of bounds {min}-{max}");
            }
            (sa, sb)
        } else {
            let v: u32 = range_part
                .parse()
                .with_context(|| format!("invalid cron value '{range_part}'"))?;
            let normalized = if max == 6 && v == 7 { 0 } else { v };
            if normalized < min || normalized > max {
                bail!("cron value '{normalized}' out of bounds {min}-{max}");
            }
            (normalized, normalized)
        };

        let mut cur = start;
        while cur <= end {
            if !vals.contains(&cur) {
                vals.push(cur);
            }
            cur += step;
        }
    }
    if vals.is_empty() {
        bail!("empty cron field '{spec}'");
    }
    Ok(vals)
}

#[derive(Debug, Clone)]
pub struct FindFilesOptions {
    pub pattern: Option<String>,
    pub limit: usize,
    pub max_depth: Option<usize>,
    pub kind: String,
}

impl Default for FindFilesOptions {
    fn default() -> Self {
        Self {
            pattern: None,
            limit: 150,
            max_depth: None,
            kind: "file".to_string(),
        }
    }
}

pub fn find_files_in_dir(root: &Path, pattern: Option<&str>, limit: usize) -> anyhow::Result<String> {
    find_files_with_options(
        root,
        &FindFilesOptions {
            pattern: pattern.map(str::to_string),
            limit,
            ..Default::default()
        },
    )
}

const MAX_GREP_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_READ_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_EDIT_FILE_BYTES: u64 = 64 * 1024 * 1024;
const READ_CHUNK_BYTES: usize = 64 * 1024;
pub const DEFAULT_SEARCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Read a regular file into memory up to `max_bytes` without loading oversized files or special devices.
pub(crate) fn read_file_bytes_bounded(path: &Path, max_bytes: u64) -> anyhow::Result<Vec<u8>> {
    let meta = fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    if !meta.is_file() {
        bail!("'{}' is not a regular file", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "refusing to read file larger than {} MiB ({} bytes): {}",
            max_bytes / (1024 * 1024),
            meta.len(),
            path.display()
        );
    }
    let file = fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let open_meta = file
        .metadata()
        .with_context(|| format!("failed to stat {}", path.display()))?;
    if !open_meta.is_file() {
        bail!("'{}' is not a regular file", path.display());
    }
    if open_meta.len() > max_bytes {
        bail!(
            "refusing to read file larger than {} MiB ({} bytes): {}",
            max_bytes / (1024 * 1024),
            open_meta.len(),
            path.display()
        );
    }
    let mut reader = file.take(max_bytes + 1);
    let mut buf = Vec::with_capacity((open_meta.len() as usize).min(READ_CHUNK_BYTES));
    let mut chunk = [0u8; READ_CHUNK_BYTES];
    loop {
        let n = reader
            .read(&mut chunk)
            .with_context(|| format!("failed to read {}", path.display()))?;
        if n == 0 {
            break;
        }
        if (buf.len() + n) as u64 > max_bytes {
            bail!(
                "refusing to read file larger than {} MiB: {}",
                max_bytes / (1024 * 1024),
                path.display()
            );
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

/// Read a regular UTF-8 text file up to `max_bytes`.
pub(crate) fn read_text_bounded(path: &Path, max_bytes: u64) -> anyhow::Result<String> {
    let bytes = read_file_bytes_bounded(path, max_bytes)?;
    String::from_utf8(bytes)
        .with_context(|| format!("file is not valid UTF-8: {}", path.display()))
}

pub(crate) fn broad_root_skip_depth(root: &Path) -> Option<usize> {
    let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    if canon == Path::new("/") {
        return Some(3);
    }
    if canon == Path::new("/home") {
        return Some(2);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let home_path = PathBuf::from(home);
        let home_canon = fs::canonicalize(&home_path).unwrap_or(home_path);
        if canon == home_canon {
            return Some(1);
        }
    }
    None
}

pub(crate) fn is_broad_root_heavy_dir(name: &str, depth: usize, root_is_fs_root: bool) -> bool {
    if root_is_fs_root
        && depth == 1
        && matches!(name, "proc" | "sys" | "dev" | "run" | "mnt" | "media")
    {
        return true;
    }
    matches!(
        name,
        ".local"
            | ".cache"
            | ".cargo"
            | ".rustup"
            | ".npm"
            | ".bun"
            | ".gradle"
            | ".m2"
            | ".steam"
            | ".var"
            | ".wine"
            | ".android"
            | ".docker"
            | ".podman"
            | ".Trash"
            | "Downloads"
            | "Descargas"
            | "Videos"
            | "Vídeos"
            | "Music"
            | "Música"
            | "Games"
            | "VirtualMachines"
            | "snap"
            | "flatpak"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchAbort {
    Cancelled,
    TimedOut,
}

pub(crate) fn check_search_abort(
    cancel: Option<&CancelSignal>,
    deadline: Option<Instant>,
) -> Option<SearchAbort> {
    if cancel.is_some_and(CancelSignal::is_cancelled) {
        return Some(SearchAbort::Cancelled);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Some(SearchAbort::TimedOut);
    }
    None
}

enum FileReadSkip {
    TooLarge(u64),
    Binary,
    NonUtf8,
    Aborted(SearchAbort),
    Io,
}

fn read_text_file_bounded(
    path: &Path,
    max_bytes: u64,
    cancel: Option<&CancelSignal>,
    deadline: Option<Instant>,
) -> Result<String, FileReadSkip> {
    let meta = fs::metadata(path).map_err(|_| FileReadSkip::Io)?;
    if !meta.is_file() {
        return Err(FileReadSkip::Io);
    }
    if meta.len() > max_bytes {
        return Err(FileReadSkip::TooLarge(meta.len()));
    }
    let file = fs::File::open(path).map_err(|_| FileReadSkip::Io)?;
    let open_meta = file.metadata().map_err(|_| FileReadSkip::Io)?;
    if !open_meta.is_file() {
        return Err(FileReadSkip::Io);
    }
    if open_meta.len() > max_bytes {
        return Err(FileReadSkip::TooLarge(open_meta.len()));
    }

    let mut reader = file.take(max_bytes + 1);
    let mut buf = Vec::with_capacity((open_meta.len() as usize).min(READ_CHUNK_BYTES));
    let mut chunk = [0u8; READ_CHUNK_BYTES];

    loop {
        if let Some(reason) = check_search_abort(cancel, deadline) {
            return Err(FileReadSkip::Aborted(reason));
        }
        let n = reader.read(&mut chunk).map_err(|_| FileReadSkip::Io)?;
        if n == 0 {
            break;
        }
        if chunk[..n].contains(&0) {
            return Err(FileReadSkip::Binary);
        }
        if (buf.len() + n) as u64 > max_bytes {
            return Err(FileReadSkip::TooLarge((buf.len() + n) as u64));
        }
        buf.extend_from_slice(&chunk[..n]);
    }

    String::from_utf8(buf).map_err(|_| FileReadSkip::NonUtf8)
}

/// Find files or directories cleanly, supporting globs (`*.dart`) and regex patterns, max_depth, and kind filtering.
pub fn find_files_with_options(root: &Path, opts: &FindFilesOptions) -> anyhow::Result<String> {
    find_files_with_guard(root, opts, None, None)
}

/// Same as `find_files_with_options`, with cooperative cancellation and timeout.
pub fn find_files_with_cancel(
    root: &Path,
    opts: &FindFilesOptions,
    cancel: Option<&CancelSignal>,
    timeout: Duration,
) -> anyhow::Result<String> {
    find_files_with_guard(root, opts, cancel, Some(Instant::now() + timeout))
}

fn find_files_with_guard(
    root: &Path,
    opts: &FindFilesOptions,
    cancel: Option<&CancelSignal>,
    deadline: Option<Instant>,
) -> anyhow::Result<String> {
    if !root.exists() {
        bail!("find_files path does not exist: {}", root.display());
    }
    let matcher = opts
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(compile_flexible_pattern)
        .transpose()
        .context("invalid search pattern")?;

    let limit = opts.limit.max(1);
    let skip_depth = broad_root_skip_depth(root);
    let root_is_fs_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf()) == Path::new("/");
    let skipped_dirs = Arc::new(AtomicUsize::new(0));
    let skipped_dirs_cb = Arc::clone(&skipped_dirs);

    let mut results = Vec::new();
    let mut builder = WalkBuilder::new(root);
    builder.hidden(false).filter_entry(move |e| {
        if e.depth() == 0 {
            return true;
        }
        let name = e.file_name().to_string_lossy();
        if crate::codebase_engine::is_ignored_dir(&name) {
            return false;
        }
        if let Some(max_d) = skip_depth
            && e.depth() <= max_d
            && e.file_type().is_some_and(|t| t.is_dir())
            && is_broad_root_heavy_dir(&name, e.depth(), root_is_fs_root)
        {
            skipped_dirs_cb.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    });
    if let Some(depth) = opts.max_depth {
        builder.max_depth(Some(depth.max(1)));
    }

    let mut truncated = false;
    let mut aborted = None;
    for entry in builder.build().flatten() {
        if let Some(reason) = check_search_abort(cancel, deadline) {
            aborted = Some(reason);
            break;
        }
        if entry.depth() == 0 {
            continue;
        }
        let is_file = entry.file_type().is_some_and(|t| t.is_file());
        let is_dir = entry.file_type().is_some_and(|t| t.is_dir());
        let matched_kind = match opts.kind.as_str() {
            "dir" => is_dir,
            "all" => is_file || is_dir,
            _ => is_file,
        };
        if !matched_kind {
            continue;
        }
        let path_str = entry.path().display().to_string();
        if matcher.as_ref().is_none_or(|re| re.is_match(&path_str)) {
            if results.len() >= limit {
                truncated = true;
                break;
            }
            results.push(if is_dir { format!("{path_str}/") } else { path_str });
        }
    }

    if aborted == Some(SearchAbort::Cancelled) {
        bail!("find_files cancelled before completing");
    }
    let skipped = skipped_dirs.load(Ordering::Relaxed);
    if results.is_empty() {
        if aborted == Some(SearchAbort::TimedOut) {
            bail!(
                "find_files timed out before finding matches under {}; narrow `path`, `pattern`, or `max_depth`",
                root.display()
            );
        }
        let mut msg = "No matching paths found.".to_string();
        if skipped > 0 {
            msg.push_str(&format!(
                " [Skipped {skipped} heavy dir(s) under broad root; pass a narrower path to search inside them]"
            ));
        }
        return Ok(msg);
    }
    if aborted == Some(SearchAbort::TimedOut) {
        results.push(
            "[Search timed out before finishing; narrow `path`, `pattern`, or `max_depth`]"
                .to_string(),
        );
    } else if truncated {
        results.push(format!(
            "[Reached limit={limit}; narrow with `path`, `pattern`, or `max_depth`]"
        ));
    }
    if skipped > 0 {
        results.push(format!(
            "[Skipped {skipped} heavy dir(s) under broad root; pass a narrower path to search inside them]"
        ));
    }
    Ok(results.join("\n"))
}

fn compile_flexible_pattern(pat: &str) -> anyhow::Result<Regex> {
    let looks_like_glob = pat.contains('*')
        && !pat.contains(".*")
        && !pat.contains('[')
        && !pat.contains('(')
        && !pat.contains('^')
        && !pat.contains('$')
        && !pat.contains('|')
        && !pat.contains('\\')
        && !pat.contains('+');
    if looks_like_glob {
        let mut rx = String::from("(?i)");
        for ch in pat.chars() {
            match ch {
                '*' => rx.push_str("[^/]*"),
                '?' => rx.push_str("[^/]"),
                other => rx.push_str(&regex::escape(&other.to_string())),
            }
        }
        if !pat.contains('/') {
            rx = format!("{rx}$");
        }
        return Regex::new(&rx).map_err(Into::into);
    }
    Regex::new(pat).map_err(Into::into)
}

#[derive(Debug, Clone)]
pub struct GrepOptions {
    pub pattern: String,
    pub is_regex: bool,
    pub case_insensitive: bool,
    pub limit: usize,
    pub context_lines: usize,
    pub file_pattern: Option<String>,
    pub tail: bool,
}

impl Default for GrepOptions {
    fn default() -> Self {
        Self {
            pattern: String::new(),
            is_regex: false,
            case_insensitive: false,
            limit: 100,
            context_lines: 0,
            file_pattern: None,
            tail: false,
        }
    }
}

pub fn grep_in_dir(
    root: &Path,
    pattern: &str,
    is_regex: bool,
    limit: usize,
) -> anyhow::Result<String> {
    grep_search_with_options(
        root,
        &GrepOptions {
            pattern: pattern.to_string(),
            is_regex,
            limit,
            ..Default::default()
        },
    )
}

pub fn grep_search_with_options(root: &Path, opts: &GrepOptions) -> anyhow::Result<String> {
    grep_search_with_guard(root, opts, None, None)
}

/// Same as `grep_search_with_options`, with cooperative cancellation and timeout.
pub fn grep_search_with_cancel(
    root: &Path,
    opts: &GrepOptions,
    cancel: Option<&CancelSignal>,
    timeout: Duration,
) -> anyhow::Result<String> {
    grep_search_with_guard(root, opts, cancel, Some(Instant::now() + timeout))
}

fn grep_search_with_guard(
    root: &Path,
    opts: &GrepOptions,
    cancel: Option<&CancelSignal>,
    deadline: Option<Instant>,
) -> anyhow::Result<String> {
    if !root.exists() {
        bail!("grep path does not exist: {}", root.display());
    }
    let out = grep_search_once(root, opts, cancel, deadline)?;
    // Literal search that finds nothing on a pattern which clearly looks like a regex
    // (`a|b`, `fn .*foo`, `\bword\b`, `[abc]`) is almost always a forgotten `regex: true`.
    // Retry once as regex instead of making the caller burn a second call.
    if out.starts_with("No matches found.") && !opts.is_regex && looks_like_regex(&opts.pattern) {
        if check_search_abort(cancel, deadline).is_some() {
            return Ok(out);
        }
        let mut retry = opts.clone();
        retry.is_regex = true;
        if let Ok(as_regex) = grep_search_once(root, &retry, cancel, deadline)
            && !as_regex.starts_with("No matches found.")
        {
            return Ok(format!(
                "[auto-regex: literal pattern '{}' had no matches; retried as regex]\n{as_regex}",
                opts.pattern
            ));
        }
    }
    Ok(out)
}

/// Heuristic: does this literal pattern contain regex syntax that a user almost certainly
/// meant as a regex? Conservative on purpose so plain text with dots/parens is not retried.
fn looks_like_regex(pattern: &str) -> bool {
    if pattern.contains('|') || pattern.contains(".*") || pattern.contains(".+") {
        return true;
    }
    if pattern.contains("\\b") || pattern.contains("\\d") || pattern.contains("\\w") || pattern.contains("\\s") {
        return true;
    }
    if pattern.contains('[') && pattern.contains(']') {
        return true;
    }
    if pattern.starts_with('^') || pattern.ends_with('$') {
        return true;
    }
    false
}

fn grep_search_once(
    root: &Path,
    opts: &GrepOptions,
    cancel: Option<&CancelSignal>,
    deadline: Option<Instant>,
) -> anyhow::Result<String> {
    let regex_src = if opts.is_regex {
        opts.pattern.clone()
    } else {
        regex::escape(&opts.pattern)
    };
    let compiled = RegexBuilder::new(&regex_src)
        .case_insensitive(opts.case_insensitive)
        .build()
        .context("invalid regex")?;

    let limit = opts.limit.max(1);
    let ctx = opts.context_lines.min(10);
    let mut hits: VecDeque<String> = VecDeque::with_capacity(limit + 1);
    let mut total_matches = 0usize;
    let mut capped_early = false;
    let mut skipped_large = 0usize;
    let mut skipped_binary = 0usize;
    let mut aborted: Option<SearchAbort> = None;
    let single_file = root.is_file();

    enum FileStep {
        Continue,
        LimitReached,
        Aborted(SearchAbort),
    }

    let mut search_file = |file_path: &Path| -> Result<FileStep, anyhow::Error> {
        if let Some(reason) = check_search_abort(cancel, deadline) {
            return Ok(FileStep::Aborted(reason));
        }
        if let Some(ref pat) = opts.file_pattern
            && !matches_file_pattern(file_path, root, pat)
        {
            return Ok(FileStep::Continue);
        }
        let content = match read_text_file_bounded(file_path, MAX_GREP_FILE_BYTES, cancel, deadline)
        {
            Ok(text) => text,
            Err(FileReadSkip::TooLarge(size)) => {
                if single_file {
                    bail!(
                        "refusing to grep file larger than {} MiB ({size} bytes): {}",
                        MAX_GREP_FILE_BYTES / (1024 * 1024),
                        file_path.display()
                    );
                }
                skipped_large += 1;
                return Ok(FileStep::Continue);
            }
            Err(FileReadSkip::Binary) => {
                skipped_binary += 1;
                return Ok(FileStep::Continue);
            }
            Err(FileReadSkip::Aborted(reason)) => {
                return Ok(FileStep::Aborted(reason));
            }
            Err(FileReadSkip::NonUtf8 | FileReadSkip::Io) => return Ok(FileStep::Continue),
        };
        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            return Ok(FileStep::Continue);
        }
        let matched_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| compiled.is_match(l).then_some(i))
            .collect();
        if matched_indices.is_empty() {
            return Ok(FileStep::Continue);
        }

        if ctx == 0 {
            for idx in matched_indices {
                total_matches += 1;
                let clipped: String = lines[idx].chars().take(240).collect();
                let entry = format!("{}:{}: {}", file_path.display(), idx + 1, clipped);
                if opts.tail {
                    if hits.len() == limit {
                        hits.pop_front();
                    }
                    hits.push_back(entry);
                } else if hits.len() < limit {
                    hits.push_back(entry);
                } else {
                    return Ok(FileStep::LimitReached);
                }
            }
            return Ok(FileStep::Continue);
        }

        // Format context groups for this file cleanly without overlapping duplicates.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &m in &matched_indices {
            let s = m.saturating_sub(ctx);
            let e = (m + ctx).min(lines.len() - 1);
            if let Some(last) = ranges.last_mut()
                && s <= last.1 + 1
            {
                last.1 = last.1.max(e);
            } else {
                ranges.push((s, e));
            }
        }
        for (s, e) in ranges {
            let mut block = Vec::with_capacity(e - s + 1);
            for line_idx in s..=e {
                let sep = if matched_indices.binary_search(&line_idx).is_ok() {
                    total_matches += 1;
                    ':'
                } else {
                    '-'
                };
                let clipped: String = lines[line_idx].chars().take(240).collect();
                block.push(format!("{}:{}{} {}", file_path.display(), line_idx + 1, sep, clipped));
            }
            let block_str = block.join("\n");
            if opts.tail {
                if hits.len() == limit {
                    hits.pop_front();
                }
                hits.push_back(block_str);
            } else if hits.len() < limit {
                hits.push_back(block_str);
            } else {
                return Ok(FileStep::LimitReached);
            }
        }
        Ok(FileStep::Continue)
    };

    let skipped_dirs = Arc::new(AtomicUsize::new(0));
    if single_file {
        match search_file(root)? {
            FileStep::Continue => {}
            FileStep::LimitReached => capped_early = true,
            FileStep::Aborted(reason) => aborted = Some(reason),
        }
    } else {
        let skip_depth = broad_root_skip_depth(root);
        let root_is_fs_root =
            fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf()) == Path::new("/");
        let skipped_dirs_cb = Arc::clone(&skipped_dirs);
        for entry in WalkBuilder::new(root)
            .hidden(false)
            .filter_entry(move |e| {
                if e.depth() == 0 {
                    return true;
                }
                let name = e.file_name().to_string_lossy();
                if crate::codebase_engine::is_ignored_dir(&name) {
                    return false;
                }
                if let Some(max_d) = skip_depth
                    && e.depth() <= max_d
                    && e.file_type().is_some_and(|t| t.is_dir())
                    && is_broad_root_heavy_dir(&name, e.depth(), root_is_fs_root)
                {
                    skipped_dirs_cb.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                true
            })
            .build()
            .flatten()
        {
            if let Some(reason) = check_search_abort(cancel, deadline) {
                aborted = Some(reason);
                break;
            }
            if !entry.file_type().is_some_and(|t| t.is_file()) {
                continue;
            }
            match search_file(entry.path())? {
                FileStep::Continue => {}
                FileStep::LimitReached if !opts.tail => {
                    capped_early = true;
                    break;
                }
                FileStep::LimitReached => {}
                FileStep::Aborted(reason) => {
                    aborted = Some(reason);
                    break;
                }
            }
        }
    }

    if aborted == Some(SearchAbort::Cancelled) {
        bail!("grep_search cancelled before completing");
    }

    let skipped_d = skipped_dirs.load(Ordering::Relaxed);
    let mut skip_parts = Vec::new();
    if skipped_d > 0 {
        skip_parts.push(format!("{skipped_d} heavy dir(s)"));
    }
    if skipped_large > 0 {
        skip_parts.push(format!(
            "{skipped_large} large file(s) (>{} MiB)",
            MAX_GREP_FILE_BYTES / (1024 * 1024)
        ));
    }
    if skipped_binary > 0 {
        skip_parts.push(format!("{skipped_binary} binary file(s)"));
    }

    if hits.is_empty() {
        if aborted == Some(SearchAbort::TimedOut) {
            bail!(
                "grep_search timed out before finding matches under {}; narrow `path` or `file_pattern`",
                root.display()
            );
        }
        if single_file && skipped_binary > 0 {
            return Ok(format!("Skipped binary file: {}", root.display()));
        }
        let mut msg = "No matches found.".to_string();
        if !skip_parts.is_empty() {
            msg.push_str(&format!(
                " [Skipped {}; narrow `path` to target a specific directory]",
                skip_parts.join(", ")
            ));
        }
        return Ok(msg);
    }

    let sep = if ctx > 0 { "\n--\n" } else { "\n" };
    let mut out = hits.iter().cloned().collect::<Vec<_>>().join(sep);
    if aborted == Some(SearchAbort::TimedOut) {
        out.push_str("\n\n[Search timed out before finishing; narrow path/file_pattern]");
    } else if opts.tail && total_matches > hits.len() {
        out.push_str(&format!(
            "\n\n[Showing last {} of {total_matches} matches]",
            hits.len()
        ));
    } else if capped_early {
        out.push_str(&format!(
            "\n\n[Reached limit={limit} matches (more matches exist); narrow path/file_pattern or increase limit]"
        ));
    }
    if !skip_parts.is_empty() {
        out.push_str(&format!(
            "\n[Skipped {}; narrow `path` to target a specific directory]",
            skip_parts.join(", ")
        ));
    }
    Ok(out)
}

fn matches_file_pattern(file: &Path, root: &Path, pattern: &str) -> bool {
    let target = if pattern.contains('/') {
        file.strip_prefix(root)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| file.to_string_lossy().into_owned())
    } else {
        file.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string()
    };
    glob_match(pattern, &target)
}

fn glob_match(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') && !pattern.contains('?') {
        return text.contains(pattern);
    }
    let mut regex_pat = String::from("^");
    for ch in pattern.chars() {
        match ch {
            '*' => regex_pat.push_str(".*"),
            '?' => regex_pat.push('.'),
            other => regex_pat.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex_pat.push('$');
    Regex::new(&regex_pat).is_ok_and(|re| re.is_match(text))
}

pub async fn run_bash_foreground(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
) -> anyhow::Result<String> {
    let (out, _) = run_bash_foreground_interruptible(
        command,
        cwd,
        timeout_secs,
        None,
        &JobManager::default(),
        None,
    )
    .await?;
    Ok(out)
}

/// Run a foreground bash command that cleanly yields into `JobManager` if `cancel` triggers mid-execution.
pub async fn run_bash_foreground_interruptible(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
    cancel: Option<&CancelSignal>,
    jobs: &JobManager,
    session_id: Option<&str>,
) -> anyhow::Result<(String, bool)> {
    let mut cmd = build_foreground_bash_command(command);
    let mut child = cmd
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to execute bash")?;

    let pid = child.id();
    let out = Arc::new(Mutex::new(String::new()));
    let (stdout_task, stderr_task) = attach_child_output_readers(&mut child, Arc::clone(&out));
    let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs.max(1)));
    tokio::pin!(timeout);

    if let Some(sig) = cancel {
        tokio::select! {
            biased;
            _ = sig.cancelled() => {
                let job_id = jobs
                    .adopt_running_child(child, Arc::clone(&out), command, cwd, session_id)
                    .await?;
                let partial = tail_chars(&out.lock().await, 4000);
                return Ok((
                    format!(
                        "Foreground command yielded to background job_id={job_id} due to user interruption.\nOutput so far:\n{partial}"
                    ),
                    true,
                ));
            }
            wait_res = child.wait() => {
                let status = wait_res?;
                drain_reader_handles(stdout_task, stderr_task).await;
                let (code, sig_note) = format_exit_note(status);
                let text = format_completed_output_with_note(code, sig_note.as_deref(), &out.lock().await);
                return Ok((text, false));
            }
            _ = &mut timeout => {
                return Err(handle_bash_timeout(pid, &mut child, stdout_task, stderr_task, &out, timeout_secs).await);
            }
        }
    } else {
        tokio::select! {
            wait_res = child.wait() => {
                let status = wait_res?;
                drain_reader_handles(stdout_task, stderr_task).await;
                let (code, sig_note) = format_exit_note(status);
                let text = format_completed_output_with_note(code, sig_note.as_deref(), &out.lock().await);
                Ok((text, false))
            }
            _ = &mut timeout => {
                Err(handle_bash_timeout(pid, &mut child, stdout_task, stderr_task, &out, timeout_secs).await)
            }
        }
    }
}

async fn handle_bash_timeout(
    pid: Option<u32>,
    child: &mut Child,
    stdout_task: Option<JoinHandle<()>>,
    stderr_task: Option<JoinHandle<()>>,
    out: &Arc<Mutex<String>>,
    timeout_secs: u64,
) -> anyhow::Error {
    if let Some(p) = pid {
        let _ = tokio::task::spawn_blocking(move || crate::detach::terminate_tree(p)).await;
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(300), child.wait()).await;
    drain_reader_handles(stdout_task, stderr_task).await;
    let partial = tail_chars(&out.lock().await, 4000);
    if partial.trim().is_empty() {
        anyhow::anyhow!("command timed out after {timeout_secs}s (no output captured)")
    } else {
        anyhow::anyhow!(
            "command timed out after {timeout_secs}s\nPartial output before timeout:\n{partial}"
        )
    }
}

fn build_foreground_bash_command(command: &str) -> Command {
    // Todo comando corre aislado del ciclo de vida del agente: si el daemon se
    // reinicia o lo matan, el comando lanzado sigue vivo. Ver `detach`.
    crate::detach::shell_command(command)
}

async fn drain_reader_handles(stdout: Option<JoinHandle<()>>, stderr: Option<JoinHandle<()>>) {
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        if let Some(h) = stdout {
            let _ = h.await;
        }
        if let Some(h) = stderr {
            let _ = h.await;
        }
    })
    .await;
}

fn format_completed_output_with_note(
    code: i32,
    signal_note: Option<&str>,
    combined_stream: &str,
) -> String {
    let mut combined = match signal_note {
        Some(note) => format!("exit_code: {code} ({note})\n"),
        None => format!("exit_code: {code}\n"),
    };
    if !combined_stream.trim().is_empty() {
        combined.push_str(&clip_for_model(combined_stream));
    }
    combined
}

pub use crate::web::{WebFetchOptions, web_fetch_url, web_fetch_with_options, web_search};

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn background_job_persists_output_to_file_and_survives_restart() {
        let dir = std::env::temp_dir().join(format!("kaede-jobs-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mgr = JobManager::default();
        mgr.set_jobs_dir(dir.clone());

        // Job que escribe y termina rapido.
        let job_id = mgr
            .spawn_for_session("echo persist-test-output", Path::new("/tmp"), Some("s1"))
            .await
            .unwrap();

        // El log debe existir en disco con la salida.
        let log = dir.join(format!("{job_id}.log"));
        assert!(log.exists(), "no se creo el log del job");
        let meta = dir.join(format!("{job_id}.json"));
        assert!(meta.exists(), "no se crearon los metadatos del job");

        // Esperar a que termine y se limpie el JSON.
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if !meta.exists() {
                break;
            }
        }
        let content = std::fs::read_to_string(&log).unwrap_or_default();
        assert!(
            content.contains("persist-test-output"),
            "el log no tiene la salida: {content:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn restore_persisted_readopts_live_job() {
        let dir = std::env::temp_dir().join(format!("kaede-restore-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Simular un job que sobrevivio: proceso vivo + metadatos + log.
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let job_id = "restore1";
        let log = dir.join(format!("{job_id}.log"));
        std::fs::write(&log, "salida previa\n").unwrap();
        let meta = dir.join(format!("{job_id}.json"));
        std::fs::write(
            &meta,
            serde_json::json!({
                "job_id": job_id,
                "pid": pid,
                "session_id": "s1",
                "command": "sleep 30",
                "cwd": "/tmp",
                "started_at": Utc::now().to_rfc3339(),
                "log_path": log.display().to_string(),
            })
            .to_string(),
        )
        .unwrap();

        let mgr = JobManager::default();
        mgr.set_jobs_dir(dir.clone());
        let restored = mgr.restore_persisted().await;
        assert_eq!(restored, 1, "deberia re-adoptar 1 job");

        // El job debe aparecer como running y con la salida previa cargada.
        let status = mgr.status(job_id).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&status).unwrap();
        assert_eq!(v["running"], true, "el job vivo debe reportarse running");
        assert!(
            v["output_tail"].as_str().unwrap_or("").contains("salida previa"),
            "no cargo la salida del log: {status}"
        );

        let _ = child.kill().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_alive_detects_self_and_rejects_bogus_pid() {
        assert!(process_alive(std::process::id()), "el propio proceso debe estar vivo");
        assert!(!process_alive(0));
        // PID altisimo: casi seguro inexistente.
        assert!(!process_alive(4_000_000));
    }

    #[test]
    fn sanitize_cuts_binary_at_first_nul() {
        // Un ELF real empieza con \x7fELF y tiene NUL en el byte 7.
        let mut elf = b"\x7fELF\x02\x01\x01\x00".to_vec();
        elf.extend_from_slice(&[0u8; 512]);
        elf.extend_from_slice(b"basura posterior");
        let out = sanitize_tool_output(&elf);
        assert!(!out.contains("basura posterior"));
        assert!(out.len() < 16, "salida inesperadamente larga: {out:?}");
    }

    #[test]
    fn sanitize_strips_ansi_and_control_but_keeps_text() {
        let raw = b"\x1b[31mrojo\x1b[0m normal\ttab\x07bell\nlinea2";
        let out = sanitize_tool_output(raw);
        // El BEL se elimina, por eso "tab" y "bell" quedan pegados.
        assert_eq!(out, "rojo normal\ttabbell\nlinea2");
    }

    #[test]
    fn sanitize_keeps_plain_utf8_intact() {
        let raw = "acentos: ñ á é · 日本語\n".as_bytes();
        assert_eq!(sanitize_tool_output(raw), "acentos: ñ á é · 日本語\n");
    }

    #[test]
    fn clip_for_model_keeps_head_and_tail_under_budget() {
        // Sin tope: la salida completa llega al modelo, sin recorte por el medio.
        let big = "A".repeat(10_000) + &"B".repeat(10_000) + &"C".repeat(10_000);
        let clipped = clip_for_model(&big);
        assert_eq!(clipped.chars().count(), big.chars().count());
        assert!(clipped.starts_with("AAAA"));
        assert!(clipped.ends_with("CCCC"));
        assert!(!clipped.contains("caracteres omitidos"));
    }

    #[test]
    fn clip_for_model_is_noop_below_budget() {
        let small = "hola".to_string();
        assert_eq!(clip_for_model(&small), small);
    }

    #[test]
    fn edit_and_read_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("kaede-edit-{}.txt", Uuid::new_v4()));
        write_file_content(&tmp, "alpha\nbeta\ngamma\ndelta\n", false).unwrap();
        let single = edit_file_exact(&tmp, "beta", "BETA", false).unwrap();
        assert!(single.diff.contains("-beta"));
        assert!(single.diff.contains("+BETA"));

        let multi = edit_file_multi(
            &tmp,
            &[
                EditOp {
                    target: "alpha".to_string(),
                    replacement: "ALPHA".to_string(),
                    replace_all: false,
                },
                EditOp {
                    target: "delta".to_string(),
                    replacement: "DELTA".to_string(),
                    replace_all: false,
                },
            ],
        )
        .unwrap();
        assert!(multi.diff.contains("-alpha"));
        assert!(multi.diff.contains("+DELTA"));

        let read = read_file_lines(&tmp, Some(1), Some(4)).unwrap();
        assert!(read.contains("1: ALPHA"));
        assert!(read.contains("2: BETA"));
        assert!(read.contains("4: DELTA"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cron_parser_computes_next_slot() {
        let base = 1_700_000_000i64;
        let next = next_cron_epoch("*/15 * * * *", base).unwrap();
        assert!(next > base && next <= base + 900);
        assert_eq!(Local.timestamp_opt(next, 0).single().unwrap().minute() % 15, 0);
    }

    #[test]
    fn every_bash_command_is_isolated_from_the_agent() {
        // Ya no hay comandos "especiales": todos corren aislados del ciclo de
        // vida del agente, sea cual sea el comando.
        for cmd in [
            "systemctl --user stop kaede-agentd && sleep 1 && systemctl --user start kaede-agentd",
            "kaede restart --bin target/release/kaede",
            "cargo test --workspace",
            "sleep 30",
        ] {
            let built = build_foreground_bash_command(cmd);
            let program = built.as_std().get_program().to_string_lossy().to_string();
            match crate::detach::isolation() {
                crate::detach::Isolation::SystemdScope => {
                    assert!(
                        program.ends_with("systemd-run"),
                        "'{cmd}' deberia correr en su propio scope, corre con {program}"
                    );
                }
                crate::detach::Isolation::Direct => {
                    assert_eq!(program, "bash", "sin systemd debe correr bash directo");
                }
            }
        }
    }

    #[test]
    fn read_file_range_supports_tail_and_diagnoses_dirs_and_binary() {
        let dir = std::env::temp_dir().join(format!("kaede-rf-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let dir_err = read_file_range(&dir, None, None, None).unwrap_err().to_string();
        assert!(dir_err.contains("list_dir"), "{dir_err}");

        let txt = dir.join("lines.txt");
        write_file_content(&txt, "l1\nl2\nl3\nl4\nl5\n", false).unwrap();
        let tail = read_file_range(&txt, None, None, Some(2)).unwrap();
        assert!(tail.contains("Showing lines 4-5"), "{tail}");
        assert!(tail.contains("5: l5"), "{tail}");

        let bin = dir.join("bin.dat");
        std::fs::write(&bin, [0x7f, b'E', b'L', b'F', 0xff, 0x00]).unwrap();
        let bin_err = read_file_range(&bin, None, None, None).unwrap_err().to_string();
        assert!(bin_err.contains("ELF"), "{bin_err}");

        // Sin end_line se lee el archivo completo: no hay tope de 400 líneas.
        let big = dir.join("big.txt");
        let body: String = (1..=900).map(|i| format!("linea {i}\n")).collect();
        write_file_content(&big, &body, false).unwrap();
        let full = read_file_range(&big, None, None, None).unwrap();
        assert!(full.contains("Showing lines 1-900 of 900"), "{full}");
        assert!(full.contains("900: linea 900"), "{full}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_search_options_supports_context_ci_glob_and_tail() {
        let dir = std::env::temp_dir().join(format!("kaede-grep-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let rs_file = dir.join("sample.rs");
        let txt_file = dir.join("notes.txt");
        write_file_content(
            &rs_file,
            "before_one\nTARGET_HIT_1\nafter_one\nmid\nTarget_Hit_2\nlast\n",
            false,
        )
        .unwrap();
        write_file_content(&txt_file, "TARGET_HIT_TXT\n", false).unwrap();

        let res = grep_search_with_options(
            &dir,
            &GrepOptions {
                pattern: "target_hit".to_string(),
                is_regex: false,
                case_insensitive: true,
                limit: 1,
                context_lines: 1,
                file_pattern: Some("*.rs".to_string()),
                tail: true,
            },
        )
        .unwrap();
        assert!(!res.contains("notes.txt"), "{res}");
        assert!(res.contains("5: Target_Hit_2"), "{res}");
        assert!(res.contains("4- mid"), "{res}");
        assert!(res.contains("6- last"), "{res}");
        assert!(res.contains("Showing last 1 of 2"), "{res}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_search_retries_regex_like_literal_as_regex() {
        let dir = std::env::temp_dir().join(format!("kaede-grep-regex-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let rs_file = dir.join("sample.rs");
        write_file_content(&rs_file, "fn alpha() {}\nfn beta() {}\n", false).unwrap();

        // Literal search for a regex-shaped pattern finds nothing, so it must auto-retry as regex.
        let res = grep_search_with_options(
            &dir,
            &GrepOptions {
                pattern: "fn (alpha|beta)".to_string(),
                is_regex: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.contains("auto-regex"), "{res}");
        assert!(res.contains("fn alpha()"), "{res}");
        assert!(res.contains("fn beta()"), "{res}");

        // A plain literal with no regex syntax must NOT be retried.
        let plain = grep_search_with_options(
            &dir,
            &GrepOptions {
                pattern: "gamma".to_string(),
                is_regex: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plain, "No matches found.");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bash_timeout_preserves_partial_output_and_signal_note() {
        let err = run_bash_foreground("echo before-hang && sleep 10", Path::new("/tmp"), 1)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("before-hang"), "{err}");

        let killed = run_bash_foreground("kill -TERM $$", Path::new("/tmp"), 5)
            .await
            .unwrap();
        assert!(killed.contains("SIGTERM") || killed.contains("exit_code:"), "{killed}");
    }

    #[test]
    fn resolve_path_and_find_files_handle_tilde_and_globs() {
        assert!(resolve_path("~", Path::new("/tmp")).is_absolute());
        let dir = std::env::temp_dir().join(format!("kaede-ff-{}", Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        write_file_content(&dir.join("a.dart"), "void main() {}", false).unwrap();
        write_file_content(&dir.join("sub/b.dart"), "void sub() {}", false).unwrap();
        write_file_content(&dir.join("sub/c.txt"), "text", false).unwrap();

        let darts = find_files_with_options(
            &dir,
            &FindFilesOptions {
                pattern: Some("*.dart".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(darts.contains("a.dart") && darts.contains("b.dart"), "{darts}");
        assert!(!darts.contains("c.txt"), "{darts}");

        let dirs_only = find_files_with_options(
            &dir,
            &FindFilesOptions {
                kind: "dir".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(dirs_only.contains("sub/"), "{dirs_only}");
        assert!(!dirs_only.contains("a.dart"), "{dirs_only}");

        assert!(grep_in_dir(&dir.join("missing_dir"), "foo", false, 10).is_err());
        assert!(read_file_range(&dir.join("a.dart"), Some(5), Some(1), None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_search_skips_binary_and_large_files_and_honors_cancel() {
        let dir = std::env::temp_dir().join(format!("kaede-grep-guard-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let text_file = dir.join("ok.txt");
        let bin_file = dir.join("blob.bin");
        write_file_content(&text_file, "needle here\n", false).unwrap();
        std::fs::write(&bin_file, b"needle\0binary\x01data").unwrap();

        let res = grep_search_with_options(
            &dir,
            &GrepOptions {
                pattern: "needle".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.contains("ok.txt:1: needle here"), "{res}");
        assert!(!res.contains("blob.bin"), "{res}");
        assert!(res.contains("1 binary file(s)"), "{res}");

        let single_bin = grep_search_with_options(
            &bin_file,
            &GrepOptions {
                pattern: "needle".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(single_bin.contains("Skipped binary file"), "{single_bin}");

        let huge_file = dir.join("huge.txt");
        let f = std::fs::File::create(&huge_file).unwrap();
        f.set_len(MAX_GREP_FILE_BYTES + 1).unwrap();
        drop(f);

        let dir_with_huge = grep_search_with_options(
            &dir,
            &GrepOptions {
                pattern: "needle".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(dir_with_huge.contains("1 large file(s)"), "{dir_with_huge}");

        let single_huge = grep_search_with_options(
            &huge_file,
            &GrepOptions {
                pattern: "needle".to_string(),
                ..Default::default()
            },
        );
        assert!(single_huge.is_err());

        let cancel = CancelSignal::new();
        cancel.trigger();
        let cancelled = grep_search_with_cancel(
            &dir,
            &GrepOptions {
                pattern: "needle".to_string(),
                ..Default::default()
            },
            Some(&cancel),
            Duration::from_secs(5),
        );
        assert!(
            cancelled.unwrap_err().to_string().contains("cancelled"),
            "expected cancelled error"
        );

        let cancelled_ff = find_files_with_cancel(
            &dir,
            &FindFilesOptions::default(),
            Some(&cancel),
            Duration::from_secs(5),
        );
        assert!(
            cancelled_ff.unwrap_err().to_string().contains("cancelled"),
            "expected cancelled find_files error"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn broad_root_filter_protects_home_without_blocking_explicit_subdir() {
        assert_eq!(broad_root_skip_depth(Path::new("/")), Some(3));
        assert_eq!(broad_root_skip_depth(Path::new("/home")), Some(2));
        if let Ok(home) = std::env::var("HOME") {
            assert_eq!(broad_root_skip_depth(Path::new(&home)), Some(1));
        }
        assert!(is_broad_root_heavy_dir(".local", 1, false));
        assert!(is_broad_root_heavy_dir("VirtualMachines", 1, false));
        assert!(is_broad_root_heavy_dir("proc", 1, true));
        assert!(!is_broad_root_heavy_dir("proc", 1, false));
        assert!(!is_broad_root_heavy_dir("Documentos", 1, false));
    }
}
