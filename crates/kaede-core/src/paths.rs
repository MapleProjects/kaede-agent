use anyhow::Context;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Portable XDG-compliant directory layout for Kaede Agent.
#[derive(Debug, Clone)]
pub struct KaedePaths {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub config_file: PathBuf,
    pub env_file: PathBuf,
    pub state_db: PathBuf,
    pub vault_db: PathBuf,
    pub vault_key: PathBuf,
    pub daemon_socket: PathBuf,
    pub wa_bridge_socket: PathBuf,
    pub wa_data_dir: PathBuf,
    pub blobs_dir: PathBuf,
}

impl KaedePaths {
    /// Resolve paths from `KAEDE_HOME` / `KAEDE_CONFIG_DIR` / `KAEDE_DATA_DIR` or XDG defaults.
    pub fn resolve() -> anyhow::Result<Self> {
        let base_home = std::env::var_os("KAEDE_HOME").map(PathBuf::from);
        let config_dir = if let Some(dir) = std::env::var_os("KAEDE_CONFIG_DIR") {
            PathBuf::from(dir)
        } else if let Some(ref home) = base_home {
            home.join("config")
        } else {
            dirs::config_dir()
                .context("could not resolve user config directory")?
                .join("kaede-agent")
        };

        let data_dir = if let Some(dir) = std::env::var_os("KAEDE_DATA_DIR") {
            PathBuf::from(dir)
        } else if let Some(ref home) = base_home {
            home.join("data")
        } else {
            dirs::data_local_dir()
                .context("could not resolve user local data directory")?
                .join("kaede-agent")
        };

        let config_file = std::env::var_os("KAEDE_CONFIG")
            .map(PathBuf::from)
            .unwrap_or_else(|| config_dir.join("config.toml"));
        let env_file = config_dir.join(".env");

        Ok(Self {
            state_db: data_dir.join("state.db"),
            vault_db: data_dir.join("vault.db"),
            vault_key: config_dir.join("vault.key"),
            daemon_socket: data_dir.join("kaede.sock"),
            wa_bridge_socket: data_dir.join("wa-bridge.sock"),
            wa_data_dir: data_dir.join("whatsapp"),
            blobs_dir: data_dir.join("blobs"),
            config_dir,
            data_dir,
            config_file,
            env_file,
        })
    }

    /// Ensure config and data directories exist on disk.
    pub fn ensure_dirs(&self) -> anyhow::Result<()> {
        for dir in [
            &self.config_dir,
            &self.data_dir,
            &self.wa_data_dir,
            &self.blobs_dir,
        ] {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create directory {}", dir.display()))?;
        }
        Ok(())
    }
}

/// Parse a `.env` file, keeping the last non-empty assignment when keys repeat.
pub fn parse_env_file(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return map;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cleaned = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((key, val)) = cleaned.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = val.trim();
        if ((val.starts_with('"') && val.ends_with('"'))
            || (val.starts_with('\'') && val.ends_with('\'')))
            && val.len() >= 2
        {
            val = &val[1..val.len() - 1];
        }
        // Keep existing non-empty value if a later duplicate is empty.
        if !val.is_empty() {
            map.insert(key.to_string(), val.to_string());
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::parse_env_file;
    use std::io::Write;
    use uuid::Uuid;

    #[test]
    fn env_parser_handles_duplicates_and_quotes() {
        let tmp = std::env::temp_dir().join(format!("kaede-env-{}.env", Uuid::new_v4()));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            writeln!(f, "# comment").unwrap();
            writeln!(f, "TELEGRAM_BOT_TOKEN=").unwrap();
            writeln!(f, "export TELEGRAM_BOT_TOKEN=\"123:abc\"").unwrap();
            writeln!(f, "TELEGRAM_BOT_TOKEN=").unwrap();
            writeln!(f, "KAEDE_LLM_API_KEY='secret-key'").unwrap();
        }
        let parsed = parse_env_file(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(parsed.get("TELEGRAM_BOT_TOKEN").unwrap(), "123:abc");
        assert_eq!(parsed.get("KAEDE_LLM_API_KEY").unwrap(), "secret-key");
    }
}
