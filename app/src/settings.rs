//! What the app remembers on this computer, in a small text file.

use crate::kind::ModelKind;
use eframe::egui::ThemePreference;
use std::path::{Path, PathBuf};
use std::{env, fs, io};

const FOLDER: &str = "ml-regression";
const FILE: &str = "settings.txt";
/// How many files are remembered.
const RECENT_FILES: usize = 5;

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The name of the user, for the home screen. It can be empty.
    pub name: String,
    pub theme: ThemePreference,
    /// Whether the graphs and the start of the app move.
    pub animations: bool,
    /// The last model used.
    pub kind: ModelKind,
    /// The last folder opened.
    pub folder: Option<PathBuf>,
    /// Whether the files used are remembered.
    pub remember_files: bool,
    /// The last files used, the newest first.
    pub recent: Vec<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            name: String::new(),
            theme: ThemePreference::System,
            animations: true,
            kind: ModelKind::default(),
            folder: None,
            remember_files: true,
            recent: Vec::new(),
        }
    }
}

impl Settings {
    /// Reads the settings. Without a file, or for lines that are not known, the
    /// default is used.
    pub fn load(folder: &Path) -> Self {
        Self::parse(&fs::read_to_string(folder.join(FILE)).unwrap_or_default())
    }

    pub fn save(&self, folder: &Path) -> io::Result<()> {
        fs::create_dir_all(folder)?;
        fs::write(folder.join(FILE), self.to_text())
    }

    /// Puts a file first in the list, if files are remembered.
    pub fn remember(&mut self, file: &Path) {
        if self.remember_files {
            self.forget(file);
            self.recent.insert(0, file.to_path_buf());
            self.recent.truncate(RECENT_FILES);
        }
    }

    pub fn forget(&mut self, file: &Path) {
        self.recent.retain(|recent| recent != file);
    }

    /// One setting per line: its name, a space and its value.
    fn to_text(&self) -> String {
        let theme = match self.theme {
            ThemePreference::System => "system",
            ThemePreference::Light => "light",
            ThemePreference::Dark => "dark",
        };
        let kind = match self.kind {
            ModelKind::Linear => "linear",
            ModelKind::MultipleLinear => "multiple-linear",
            ModelKind::Polynomial => "polynomial",
            ModelKind::Logistic => "logistic",
            ModelKind::Multiclass => "multiclass",
        };
        let mut lines = vec![format!("theme {theme}"), format!("model {kind}")];
        let mut add_path = |name: &str, path: &PathBuf| {
            // A path with a line break cannot be written on one line.
            if let Some(path) = path.to_str().filter(|path| !path.contains(['\n', '\r'])) {
                lines.push(format!("{name} {path}"));
            }
        };
        self.folder.iter().for_each(|path| add_path("folder", path));
        self.recent.iter().for_each(|path| add_path("file", path));
        lines.push(format!("remember-files {}", self.remember_files));
        lines.push(format!("animations {}", self.animations));
        // The name has to stay on one line.
        let name = self.name.split_whitespace().collect::<Vec<_>>().join(" ");
        if !name.is_empty() {
            lines.push(format!("name {name}"));
        }
        lines.join("\n") + "\n"
    }

    fn parse(text: &str) -> Self {
        let mut settings = Self::default();
        for (name, value) in text.lines().filter_map(|line| line.split_once(' ')) {
            match (name, value) {
                ("theme", "light") => settings.theme = ThemePreference::Light,
                ("theme", "dark") => settings.theme = ThemePreference::Dark,
                ("model", "multiple-linear") => settings.kind = ModelKind::MultipleLinear,
                ("model", "polynomial") => settings.kind = ModelKind::Polynomial,
                ("model", "logistic") => settings.kind = ModelKind::Logistic,
                ("model", "multiclass") => settings.kind = ModelKind::Multiclass,
                ("animations", "false") => settings.animations = false,
                ("name", name) => settings.name = name.to_string(),
                ("folder", path) => settings.folder = Some(PathBuf::from(path)),
                ("file", path) => settings.recent.push(PathBuf::from(path)),
                ("remember-files", "false") => settings.remember_files = false,
                _ => {}
            }
        }
        settings.recent.truncate(RECENT_FILES);
        settings
    }
}

/// The folder for the settings, which is different on each system.
pub fn folder() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        env::home_dir().map(|home| home.join("Library/Application Support"))
    } else {
        env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env::home_dir().map(|home| home.join(".config")))
    };
    Some(base?.join(FOLDER))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_was_saved() {
        let folder = env::temp_dir().join(format!("ml-regression-settings-{}", std::process::id()));
        assert_eq!(Settings::load(&folder), Settings::default());
        let settings = Settings {
            name: "Zoë Martin".to_string(),
            theme: ThemePreference::Dark,
            animations: false,
            kind: ModelKind::Logistic,
            folder: Some(PathBuf::from("/home/me/My data")),
            remember_files: false,
            recent: vec![
                PathBuf::from("/a b.csv"),
                PathBuf::from("C:\\données\\c.csv"),
            ],
        };
        settings.save(&folder).unwrap();
        let loaded = Settings::load(&folder);
        fs::remove_dir_all(&folder).unwrap();
        assert_eq!(loaded, settings);
    }

    #[test]
    fn ignores_lines_that_are_not_known() {
        let settings =
            Settings::parse("theme purple\nsomething\nnew-setting 1\n\nmodel multiple-linear");
        let expected = Settings {
            kind: ModelKind::MultipleLinear,
            ..Settings::default()
        };
        assert_eq!(settings, expected);
    }

    #[test]
    fn remembers_the_last_files() {
        let mut settings = Settings::default();
        for i in 0..7 {
            settings.remember(Path::new(&format!("{i}.csv")));
        }
        settings.remember(Path::new("4.csv"));
        let expected = ["4.csv", "6.csv", "5.csv", "3.csv", "2.csv"].map(PathBuf::from);
        assert_eq!(settings.recent, expected);
        settings.forget(Path::new("6.csv"));
        assert_eq!(settings.recent.len(), 4);

        settings.remember_files = false;
        settings.remember(Path::new("new.csv"));
        assert_eq!(settings.recent.len(), 4);
    }
}
