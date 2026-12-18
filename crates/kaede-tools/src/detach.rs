//! Process isolation for everything the agent launches.
//!
//! The agent must never be the reason a launched process dies. When the daemon
//! is restarted (or killed), systemd tears down its whole control group, so any
//! child sharing that cgroup dies with it. `setsid` is not enough: it detaches
//! the session but keeps the cgroup.
//!
//! The only reliable escape is to give the child its own transient scope with
//! `systemd-run --user --scope`, which registers it as an independent unit.
//! Verified behaviour of that wrapper: it preserves stdin/stdout/stderr, the
//! working directory, the environment and the exit code, and the child survives
//! a `kill -9` of its parent.
//!
//! When systemd is unavailable (containers, CI) there is no cgroup teardown to
//! escape from: children are reparented to init and already outlive the agent,
//! so a direct spawn is correct there.

use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::process::Command;

/// Absolute path of `systemd-run`, the only wrapper that escapes the cgroup.
const SYSTEMD_RUN: &str = "/usr/bin/systemd-run";

/// How a child process is isolated from the agent's own lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isolation {
    /// Own transient systemd scope: survives the agent's cgroup being killed.
    SystemdScope,
    /// No systemd available: a direct spawn already outlives the agent because
    /// there is no cgroup teardown to escape.
    Direct,
}

/// Isolation strategy for this host, probed once and cached.
pub fn isolation() -> Isolation {
    static CACHE: OnceLock<Isolation> = OnceLock::new();
    *CACHE.get_or_init(probe_isolation)
}

fn probe_isolation() -> Isolation {
    if Path::new(SYSTEMD_RUN).is_file() && systemd_scope_works() {
        Isolation::SystemdScope
    } else {
        Isolation::Direct
    }
}

/// True when a transient user scope can actually be created.
///
/// A scope needs a running user manager, so without `XDG_RUNTIME_DIR` there is
/// no bus to talk to and the probe is skipped instead of failing loudly.
fn systemd_scope_works() -> bool {
    if std::env::var_os("XDG_RUNTIME_DIR").is_none() {
        return false;
    }
    matches!(
        std::process::Command::new(SYSTEMD_RUN)
            .args(["--user", "--scope", "--quiet", "--collect", "--", "true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status(),
        Ok(status) if status.success()
    )
}

/// Build a command that runs `program args...` isolated from the agent.
///
/// The returned command keeps the caller's stdio, cwd and environment, so it is
/// a drop-in replacement for `Command::new(program)`.
pub fn program_command(program: &str, args: &[String]) -> Command {
    match isolation() {
        Isolation::SystemdScope => {
            let mut cmd = Command::new(SYSTEMD_RUN);
            cmd.args(["--user", "--scope", "--quiet", "--collect", "--", program]);
            cmd.args(args);
            cmd
        }
        Isolation::Direct => {
            let mut cmd = Command::new(program);
            cmd.args(args);
            cmd
        }
    }
}

/// Build a command that runs a shell line isolated from the agent.
pub fn shell_command(command: &str) -> Command {
    program_command("bash", &["-lc".to_string(), command.to_string()])
}

/// Terminate a process and everything it spawned.
///
/// When the process lives in its own transient scope, stopping the unit is the
/// only way to reach its grandchildren: killing the direct child leaves them
/// running. Falls back to signalling the process group.
pub fn terminate_tree(pid: u32) -> bool {
    if let Some(unit) = scope_unit_of(pid) {
        let stopped = std::process::Command::new("systemctl")
            .args(["--user", "stop", &unit])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if matches!(stopped, Ok(s) if s.success()) {
            return true;
        }
    }
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &format!("-{pid}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    std::thread::sleep(std::time::Duration::from_millis(300));
    if process_alive(pid) {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    !process_alive(pid)
}

/// Transient scope unit that owns `pid`, if any.
///
/// The unit name is read from `/proc/<pid>/cgroup`; a process launched with
/// `systemd-run --scope` carries its own `run-*.scope` entry there.
///
/// `systemd-run` moves itself into the new scope a few milliseconds after the
/// spawn returns, so an immediate read still shows the parent's cgroup. The
/// lookup retries briefly (bounded) instead of reporting a false negative,
/// which would make `terminate_tree` miss the scope and leak grandchildren.
pub fn scope_unit_of(pid: u32) -> Option<String> {
    const ATTEMPTS: usize = 20;
    const STEP: std::time::Duration = std::time::Duration::from_millis(25);
    for attempt in 0..ATTEMPTS {
        if let Some(unit) = read_scope_unit(pid) {
            return Some(unit);
        }
        if attempt + 1 < ATTEMPTS {
            std::thread::sleep(STEP);
        }
    }
    None
}

fn read_scope_unit(pid: u32) -> Option<String> {
    let cgroup = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    cgroup
        .lines()
        .filter_map(|line| line.rsplit('/').next())
        .map(str::trim)
        .find(|unit| unit.ends_with(".scope") && unit.starts_with("run-"))
        .map(str::to_string)
}

/// True if the process with that PID is still alive.
///
/// Uses `kill(pid, 0)`, which sends no signal: it only checks existence and
/// permissions. This is the portable way to probe without libc.
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolation_is_detected_without_panicking() {
        // En un host con systemd debe resolver a scope; en un contenedor a
        // Direct. Lo que importa es que la deteccion no explote ni bloquee.
        let iso = isolation();
        assert!(matches!(iso, Isolation::SystemdScope | Isolation::Direct));
    }

    #[test]
    fn shell_command_preserves_exit_code_and_output() {
        // El wrapper no debe alterar el contrato del comando: mismo stdout,
        // mismo codigo de salida.
        let rt = tokio::runtime::Runtime::new().unwrap();
        let out = rt.block_on(async {
            shell_command("echo hola; exit 7")
                .stdin(Stdio::null())
                .output()
                .await
                .unwrap()
        });
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hola");
        assert_eq!(out.status.code(), Some(7));
    }

    #[test]
    fn shell_command_preserves_working_directory() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let dir = std::env::temp_dir();
        let out = rt.block_on(async {
            shell_command("pwd")
                .current_dir(&dir)
                .stdin(Stdio::null())
                .output()
                .await
                .unwrap()
        });
        let printed = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(
            std::fs::canonicalize(&printed).unwrap(),
            std::fs::canonicalize(&dir).unwrap()
        );
    }

    #[test]
    fn shell_command_preserves_environment() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let out = rt.block_on(async {
            shell_command("echo $KAEDE_DETACH_PROBE")
                .env("KAEDE_DETACH_PROBE", "valor-123")
                .stdin(Stdio::null())
                .output()
                .await
                .unwrap()
        });
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "valor-123"
        );
    }

    #[test]
    fn scope_unit_is_reported_for_a_scoped_child() {
        if isolation() != Isolation::SystemdScope {
            return;
        }
        let rt = tokio::runtime::Runtime::new().unwrap();
        let mut child = rt
            .block_on(async {
                shell_command("sleep 5")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            })
            .unwrap();
        let pid = child.id().unwrap();
        // El hijo vive en su propio scope, no en el cgroup del test.
        let unit = scope_unit_of(pid);
        assert!(
            unit.is_some(),
            "el hijo deberia tener su propio scope, pid={pid}"
        );
        let _ = terminate_tree(pid);
        let _ = rt.block_on(async { child.wait().await });
    }

    #[test]
    fn terminate_tree_kills_the_whole_scope() {
        if isolation() != Isolation::SystemdScope {
            return;
        }
        let rt = tokio::runtime::Runtime::new().unwrap();
        let mut child = rt
            .block_on(async {
                shell_command("sleep 30 & sleep 30")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            })
            .unwrap();
        let pid = child.id().unwrap();
        assert!(terminate_tree(pid), "no se pudo terminar el arbol");
        let _ = rt.block_on(async { child.wait().await });
        assert!(!process_alive(pid));
    }
}
