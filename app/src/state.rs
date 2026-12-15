//! What the app knows and what it can do. Nothing here is about the screen, so
//! everything can be tested without opening a window.

use ml_regression::{csv_columns, read_csv};
use std::path::Path;

/// Opened automatically if it exists.
const DEFAULT_DATASET: &str = "data.csv";

/// The text in the bar at the bottom of the window.
#[derive(Default)]
pub struct Message {
    pub text: String,
    pub is_error: bool,
}

pub struct State {
    /// The text of the file field. It can differ from the opened file.
    pub path: String,
    /// The file that the columns and the data come from.
    opened: String,
    /// Names of the columns that contain only numbers.
    pub columns: Vec<String>,
    pub x_column: String,
    pub y_column: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Changes each time other data is loaded, so the graph can adapt its view.
    pub data_version: u64,
    pub message: Message,
}

impl State {
    /// Starts with `data.csv` if it exists, or without data.
    pub fn new() -> Self {
        let mut state = Self::empty();
        if Path::new(DEFAULT_DATASET).exists() {
            state.open();
        }
        state
    }

    fn empty() -> Self {
        Self {
            path: DEFAULT_DATASET.to_string(),
            opened: String::new(),
            columns: Vec::new(),
            x_column: String::new(),
            y_column: String::new(),
            x: Vec::new(),
            y: Vec::new(),
            data_version: 0,
            message: Message {
                text: "Open a CSV file to start".to_string(),
                is_error: false,
            },
        }
    }

    /// Opens the file of the file field and chooses its first two columns.
    /// If it cannot be used, the current data stays.
    pub fn open(&mut self) {
        let path = self.path.trim().to_string();
        let names = match csv_columns(&path) {
            Ok(names) => names,
            Err(e) => return self.error(format!("Cannot open {path}: {e}")),
        };
        // A column can be used if all its values can be read as numbers.
        let (numbers, others): (Vec<_>, Vec<_>) = names
            .into_iter()
            .partition(|name| read_csv(&path, name, name).is_ok());
        let [x, y, ..] = numbers.as_slice() else {
            return self.error(format!(
                "Cannot use {path}: it needs at least 2 columns that contain only numbers"
            ));
        };

        self.x_column = x.clone();
        self.y_column = y.clone();
        self.columns = numbers;
        self.opened = path;
        self.load_columns();
        if !others.is_empty() && !self.message.is_error {
            self.message.text +=
                &format!(". Hidden columns, not only numbers: {}", others.join(", "));
        }
    }

    /// Reads the chosen columns. A model trained on other data is forgotten.
    pub fn load_columns(&mut self) {
        match read_csv(&self.opened, &self.x_column, &self.y_column) {
            Ok((x, y)) => {
                self.info(format!("Opened {}: {} rows", self.opened, x.len()));
                self.x = x;
                self.y = y;
                self.data_version += 1;
            }
            Err(e) => self.error(format!("Cannot read {}: {e}", self.opened)),
        }
    }

    fn info(&mut self, text: String) {
        self.message = Message {
            text,
            is_error: false,
        };
    }

    fn error(&mut self, text: String) {
        self.message = Message {
            text,
            is_error: true,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::{env, process};

    /// A temporary file, deleted at the end of the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, content: &str) -> Self {
            let path = env::temp_dir().join(format!("ml-regression-app-{}-{name}", process::id()));
            std::fs::write(&path, content).unwrap();
            Self(path)
        }

        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn open(file: &TempFile) -> State {
        let mut state = State::empty();
        state.path = file.path().to_string();
        state.open();
        state
    }

    #[test]
    fn opens_a_file_and_hides_text_columns() {
        let file = TempFile::new("open.csv", "city,size,price\nParis,30,100\nLyon,50,160\n");
        let state = open(&file);
        assert_eq!(state.columns, ["size", "price"]);
        assert_eq!(
            (state.x_column.as_str(), state.y_column.as_str()),
            ("size", "price")
        );
        assert_eq!((state.x, state.y), (vec![30.0, 50.0], vec![100.0, 160.0]));
        assert!(!state.message.is_error);
        assert!(state.message.text.contains("2 rows") && state.message.text.contains("city"));
    }

    #[test]
    fn keeps_the_data_if_another_file_cannot_be_used() {
        let file = TempFile::new("keep.csv", "a,b\n1,2\n3,4\n");
        let text = TempFile::new("text.csv", "name,age\nAnna,30\n");
        let mut state = open(&file);
        for path in ["does-not-exist.csv", text.path(), ""] {
            state.path = path.to_string();
            state.open();
            assert!(state.message.is_error, "{path}");
            assert_eq!(state.columns, ["a", "b"]);
            assert_eq!(state.x, [1.0, 3.0]);
        }
        // Changing a column still uses the opened file, not the file field.
        state.x_column = "b".to_string();
        state.load_columns();
        assert!(!state.message.is_error);
        assert_eq!(state.x, [2.0, 4.0]);
    }
}
