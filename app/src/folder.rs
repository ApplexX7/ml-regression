//! Lists the folders and the data files of a folder.

use std::path::{Path, PathBuf};
use std::{fs, io};

const EXTENSIONS: [&str; 3] = ["csv", "tsv", "txt"];

#[derive(Default)]
pub struct Folder {
    pub path: PathBuf,
    pub folders: Vec<PathBuf>,
    /// Only the files that can contain data.
    pub files: Vec<PathBuf>,
}

impl Folder {
    /// Reads a folder. Hidden files and folders are left out.
    pub fn read(path: &Path) -> io::Result<Self> {
        let mut folder = Self {
            path: path.to_path_buf(),
            ..Self::default()
        };
        for entry in fs::read_dir(path)? {
            let path = entry?.path();
            if name(&path).starts_with('.') {
                continue;
            }
            if path.is_dir() {
                folder.folders.push(path);
            } else if is_data_file(&path) {
                folder.files.push(path);
            }
        }
        folder.folders.sort_by_key(|path| name(path).to_lowercase());
        folder.files.sort_by_key(|path| name(path).to_lowercase());
        Ok(folder)
    }
}

/// The last part of a path.
pub fn name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

fn is_data_file(path: &Path) -> bool {
    let extension = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    EXTENSIONS.contains(&extension.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_folders_and_data_files() {
        let path =
            std::env::temp_dir().join(format!("ml-regression-folder-{}", std::process::id()));
        fs::create_dir_all(path.join("sub")).unwrap();
        fs::create_dir_all(path.join(".hidden")).unwrap();
        for file in ["b.csv", "A.CSV", "notes.txt", "image.png", ".secret.csv"] {
            fs::write(path.join(file), "").unwrap();
        }
        let folder = Folder::read(&path).unwrap();
        fs::remove_dir_all(&path).unwrap();

        let names = |paths: &[PathBuf]| paths.iter().map(|p| name(p)).collect::<Vec<_>>();
        assert_eq!(names(&folder.folders), ["sub"]);
        assert_eq!(names(&folder.files), ["A.CSV", "b.csv", "notes.txt"]);
        assert!(Folder::read(&path).is_err());
    }
}
