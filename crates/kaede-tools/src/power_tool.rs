//! Native scheduling of machine power actions as checklist steps.
//!
//! A reboot or a shutdown is not a tool call that returns: it ends the turn.
//! Scheduling it as a checklist step is what makes it safe, because the plan
//! survives the restart and the daemon resumes exactly where it stopped.
//!
//! Rules enforced here:
//! - `reboot` may sit anywhere in the plan, since the work continues after it.
//! - `shutdown` may only be the LAST step, after the memory evaluation, because
//!   nothing runs after the machine goes down.
//! - The agent never marks these steps done: the runtime does, when it actually
//!   executes them.

use anyhow::{Result, bail};
use serde_json::{Value, json};

/// Marker carried in the step title so the runtime can recognise a power step.
pub const POWER_MARKER: &str = "[power]";

/// What the scheduled step asks the machine to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerAction {
    Reboot,
    Shutdown,
}

impl PowerAction {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "reboot" | "restart" | "reiniciar" | "reinicio" => Ok(Self::Reboot),
            "shutdown" | "poweroff" | "apagar" | "apagado" => Ok(Self::Shutdown),
            other => bail!(
                "unknown power action '{other}'; use 'reboot' or 'shutdown'"
            ),
        }
    }

    pub fn verb(self) -> &'static str {
        match self {
            Self::Reboot => "reboot",
            Self::Shutdown => "shutdown",
        }
    }

    /// The step title this action is scheduled under.
    pub fn step_title(self) -> String {
        match self {
            Self::Reboot => format!("{POWER_MARKER} Reiniciar el equipo y continuar el plan"),
            Self::Shutdown => format!("{POWER_MARKER} Apagar el equipo al terminar"),
        }
    }
}

/// Whether a step title is a scheduled power action, and which one.
pub fn power_step(title: &str) -> Option<PowerAction> {
    if !title.contains(POWER_MARKER) {
        return None;
    }
    let lower = title.to_lowercase();
    if lower.contains("apagar") || lower.contains("shutdown") || lower.contains("poweroff") {
        Some(PowerAction::Shutdown)
    } else {
        Some(PowerAction::Reboot)
    }
}

/// Tool definition exposed to the model.
pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "system_power",
        "Programa un reinicio o un apagado como PASO del checklist, en vez de ejecutarlo ahora. \
         El reinicio puede ir en cualquier punto: al llegar a ese paso la máquina se reinicia y el \
         plan continúa solo al arrancar. El apagado solo puede ser el ÚLTIMO paso del trabajo, \
         porque no queda nada por ejecutar. Ese paso es del runtime: NO lo marques completado, no \
         lo muevas y no lo reescribas; el runtime lo ejecuta y lo cierra solo. Lo único que puedes \
         hacer con él es cancelarlo (status `skipped` o action='remove') si el usuario ya no lo \
         quiere. Los comandos directos de apagado o reinicio por bash están bloqueados.",
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["reboot", "shutdown"],
                    "description": "reboot en cualquier posición; shutdown solo al final."
                },
                "reason": {
                    "type": "string",
                    "description": "Por qué hace falta el reinicio o el apagado (queda en el paso)."
                },
                "after_id": {
                    "type": "string",
                    "description": "Solo para reboot: id del paso tras el cual debe ir. Por defecto, al final del trabajo abierto."
                }
            },
            "required": ["action"]
        }),
    )
}

/// Validate that a shutdown is being placed where it can actually run.
///
/// `open_steps_after` is how many non-memory, non-power steps would still be
/// open after the insertion point. A shutdown with work left behind would
/// silently drop that work, so it is refused instead.
pub fn validate_placement(action: PowerAction, open_steps_after: usize) -> Result<()> {
    if action == PowerAction::Shutdown && open_steps_after > 0 {
        bail!(
            "a shutdown can only be the last step: {open_steps_after} task(s) would still be open \
             after it and would never run. Finish them first, or schedule a 'reboot' instead, \
             which resumes the plan after the machine comes back."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_actions_and_their_aliases() {
        assert_eq!(PowerAction::parse("reboot").unwrap(), PowerAction::Reboot);
        assert_eq!(PowerAction::parse("reiniciar").unwrap(), PowerAction::Reboot);
        assert_eq!(PowerAction::parse("shutdown").unwrap(), PowerAction::Shutdown);
        assert_eq!(PowerAction::parse("apagar").unwrap(), PowerAction::Shutdown);
        assert!(PowerAction::parse("sleep").is_err());
    }

    #[test]
    fn step_titles_round_trip() {
        for action in [PowerAction::Reboot, PowerAction::Shutdown] {
            let title = action.step_title();
            assert_eq!(power_step(&title), Some(action), "{title}");
        }
        assert_eq!(power_step("Compilar el proyecto"), None);
    }

    #[test]
    fn shutdown_is_refused_while_work_remains() {
        assert!(validate_placement(PowerAction::Shutdown, 0).is_ok());
        let err = validate_placement(PowerAction::Shutdown, 2).unwrap_err();
        assert!(err.to_string().contains("last step"), "{err}");
        // A reboot may leave work behind: the plan resumes after it.
        assert!(validate_placement(PowerAction::Reboot, 5).is_ok());
    }
}
