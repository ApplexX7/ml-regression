//! The windows of the system to open and save files.

use rfd::FileDialog;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// WSL has no windows to choose files, so the app uses its own list of files
/// there, and saves in the folder of that list.
static AVAILABLE: LazyLock<bool> = LazyLock::new(|| {
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    !is_wsl(&kernel)
});

fn is_wsl(kernel: &str) -> bool {
    kernel.to_lowercase().contains("microsoft")
}

pub fn available() -> bool {
    *AVAILABLE
}

/// Asks for a data file. `None` if the user cancels.
pub fn open_data(folder: &Path) -> Option<PathBuf> {
    FileDialog::new()
        .set_title("Choose your data file")
        .set_directory(folder)
        .add_filter("Data", &["csv", "tsv", "txt"])
        .add_filter("All files", &["*"])
        .pick_file()
}

/// Asks for a saved model. `None` if the user cancels.
pub fn open_model(folder: &Path, name: &str) -> Option<PathBuf> {
    if !available() {
        return Some(folder.join(name));
    }
    FileDialog::new()
        .set_title("Choose a saved model")
        .set_directory(folder)
        .add_filter("Model", &["csv"])
        .pick_file()
}

/// Asks where to save a file. `None` if the user cancels.
pub fn save(folder: &Path, name: &str, kind: &str) -> Option<PathBuf> {
    if !available() {
        return Some(folder.join(name));
    }
    let extension = Path::new(name).extension()?.to_str()?;
    let path = FileDialog::new()
        .set_title(format!("Save the {}", kind.to_lowercase()))
        .set_directory(folder)
        .set_file_name(name)
        .add_filter(kind, &[extension])
        .save_file()?;
    // Some systems leave out the extension if the user does not type it.
    Some(if path.extension().is_none() {
        path.with_extension(extension)
    } else {
        path
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_wsl() {
        assert!(is_wsl("5.15.167.4-microsoft-standard-WSL2"));
        assert!(!is_wsl("6.17.0-8-generic"));
        assert!(!is_wsl(""));
    }
}
