//! What the app knows and what it can do. Nothing here is about the screen, so
//! everything can be tested without opening a window.

use ml_regression::{Model, Plot, Trainer, csv_columns, read_csv};
use std::fs;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

/// Opened automatically if it exists.
const DEFAULT_DATASET: &str = "data.csv";

/// Where the model is saved. The car price programs use the same file.
pub const THETA_FILE: &str = "theta.csv";

/// Where the graph is exported.
pub const PLOT_FILE: &str = "plot.svg";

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
    pub learning_rate: f64,
    pub iterations: usize,
    /// `None` as long as the model is not trained.
    pub model: Option<Model>,
    /// Receives the result of the training that runs in the background.
    training: Option<Receiver<Result<Model, ml_regression::Error>>>,
    /// The text of the prediction field.
    pub input: String,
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
            learning_rate: 0.1,
            iterations: 10_000,
            model: None,
            training: None,
            input: String::new(),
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
                self.model = None;
                self.training = None;
            }
            Err(e) => self.error(format!("Cannot read {}: {e}", self.opened)),
        }
    }

    /// Starts the training in the background, so the window does not freeze.
    /// [`State::update`] receives the result.
    pub fn train(&mut self) {
        let trainer = Trainer::new()
            .learning_rate(self.learning_rate)
            .iterations(self.iterations);
        let (x, y) = (self.x.clone(), self.y.clone());
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            // Sending fails if the result is not needed anymore.
            let _ = sender.send(trainer.fit(&x, &y));
        });
        self.training = Some(receiver);
        self.info("Training...".to_string());
    }

    pub fn is_training(&self) -> bool {
        self.training.is_some()
    }

    /// Takes the result of the training, if it is finished.
    pub fn update(&mut self) {
        let Some(receiver) = &self.training else {
            return;
        };
        let result = match receiver.try_recv() {
            Ok(result) => result.map_err(|e| e.to_string()),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("the training stopped".to_string()),
        };
        self.training = None;
        match result {
            Ok(model) => {
                self.model = Some(model);
                self.info(format!("Trained on {} rows", self.x.len()));
            }
            Err(e) => self.error(format!("Cannot train: {e}")),
        }
    }

    /// Goes back to an untrained model.
    pub fn reset(&mut self) {
        self.model = None;
        self.training = None;
        self.info("The model is not trained".to_string());
    }

    /// The R² score, if the model is trained and the score can be computed.
    pub fn r_squared(&self) -> Option<f64> {
        self.model?.r_squared(&self.x, &self.y).ok()
    }

    /// The square root of the mean squared error: an error in the unit of `y`.
    pub fn typical_error(&self) -> Option<f64> {
        let mse = self.model?.mean_squared_error(&self.x, &self.y).ok()?;
        Some(mse.sqrt())
    }

    /// Both ends of the regression line, if the model is trained.
    pub fn line(&self) -> Option<[[f64; 2]; 2]> {
        let model = self.model?;
        let min = self.x.iter().copied().reduce(f64::min)?;
        let max = self.x.iter().copied().reduce(f64::max)?;
        Some([min, max].map(|x| [x, model.estimate(x)]))
    }

    /// The point `[x, estimate]` for the number in the prediction field, or
    /// `None` if it is not a number. Before training, the estimate is 0.
    pub fn prediction(&self) -> Option<[f64; 2]> {
        let x: f64 = self.input.trim().parse().ok()?;
        let y = self.model.unwrap_or_default().estimate(x);
        (x.is_finite() && y.is_finite()).then_some([x, y])
    }

    pub fn save_model(&mut self, path: &str) {
        let Some(model) = self.model else {
            return self.error("Train the model before saving it".to_string());
        };
        match model.save(path) {
            Ok(()) => self.info(format!("Model saved to {path}")),
            Err(e) => self.error(format!("Cannot save {path}: {e}")),
        }
    }

    pub fn load_model(&mut self, path: &str) {
        match Model::load(path) {
            Ok(model) => {
                self.model = Some(model);
                self.training = None;
                self.info(format!("Model loaded from {path}"));
            }
            Err(e) => self.error(format!("Cannot load {path}: {e}")),
        }
    }

    /// Saves the graph as an image, with the line if the model is trained.
    pub fn export_plot(&mut self, path: &str) {
        let svg = Plot::new()
            .title(format!("{} by {}", self.y_column, self.x_column))
            .x_label(&self.x_column)
            .y_label(&self.y_column)
            .to_svg(&self.x, &self.y, self.model.as_ref());
        let result = svg
            .map_err(|e| e.to_string())
            .and_then(|svg| fs::write(path, svg).map_err(|e| e.to_string()));
        match result {
            Ok(()) => self.info(format!("Graph exported to {path}")),
            Err(e) => self.error(format!("Cannot export {path}: {e}")),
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

    /// y = 1 + 2x
    const LINE: &str = "x,y\n1,3\n2,5\n4,9\n";

    fn train(state: &mut State) {
        state.train();
        while state.is_training() {
            state.update();
            thread::yield_now();
        }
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

    #[test]
    fn trains_and_resets() {
        let file = TempFile::new("train.csv", LINE);
        let mut state = open(&file);
        train(&mut state);
        let model = state.model.unwrap();
        assert!((model.theta0 - 1.0).abs() < 1e-9 && (model.theta1 - 2.0).abs() < 1e-9);
        state.reset();
        assert!(state.model.is_none());
    }

    #[test]
    fn explains_why_training_failed() {
        let file = TempFile::new("fail.csv", LINE);
        let mut state = open(&file);
        for rate in [0.0, 100.0] {
            state.learning_rate = rate;
            train(&mut state);
            assert!(state.message.is_error && state.model.is_none(), "{rate}");
        }
        // Without data.
        let mut state = State::empty();
        train(&mut state);
        assert!(state.message.is_error);
    }

    #[test]
    fn forgets_the_model_when_the_data_changes() {
        let file = TempFile::new("forget.csv", LINE);
        let mut state = open(&file);
        train(&mut state);
        state.load_columns();
        assert!(state.model.is_none());
        // The result of a training on the old data is ignored too.
        state.train();
        state.load_columns();
        assert!(!state.is_training());
        state.update();
        assert!(state.model.is_none());
    }

    #[test]
    fn measures_precision_only_after_training() {
        let file = TempFile::new("precision.csv", LINE);
        let mut state = open(&file);
        assert_eq!((state.r_squared(), state.typical_error()), (None, None));
        train(&mut state);
        assert!(state.r_squared().unwrap() > 0.999_999);
        assert!(state.typical_error().unwrap() < 1e-6);
    }

    #[test]
    fn the_line_goes_from_the_lowest_to_the_highest_x() {
        let file = TempFile::new("line.csv", "x,y\n4,0\n1,0\n2,0\n");
        let mut state = open(&file);
        assert_eq!(state.line(), None);
        state.model = Some(Model {
            theta0: 1.0,
            theta1: 2.0,
        });
        assert_eq!(state.line(), Some([[1.0, 3.0], [4.0, 9.0]]));
    }

    #[test]
    fn predicts_numbers_only() {
        let mut state = State::empty();
        state.input = " 10 ".to_string();
        assert_eq!(state.prediction(), Some([10.0, 0.0]));
        state.model = Some(Model {
            theta0: 1.0,
            theta1: 2.0,
        });
        assert_eq!(state.prediction(), Some([10.0, 21.0]));
        for input in ["", "abc", "NaN", "inf"] {
            state.input = input.to_string();
            assert_eq!(state.prediction(), None, "{input}");
        }
    }

    #[test]
    fn saves_and_loads_the_model() {
        let file = TempFile::new("model.csv", "");
        let mut state = State::empty();
        state.save_model(file.path());
        assert!(state.message.is_error);

        let model = Model {
            theta0: 1.5,
            theta1: -0.1,
        };
        state.model = Some(model);
        state.save_model(file.path());
        state.reset();
        state.load_model(file.path());
        assert_eq!(state.model, Some(model));

        state.load_model("does-not-exist.csv");
        assert!(state.message.is_error);
        assert_eq!(state.model, Some(model));
    }

    #[test]
    fn exports_the_graph() {
        let file = TempFile::new("export.csv", "size,price\n1,3\n2,5\n4,9\n");
        let image = TempFile::new("export.svg", "");
        let mut state = open(&file);
        train(&mut state);
        state.export_plot(image.path());
        assert!(!state.message.is_error);
        let svg = std::fs::read_to_string(image.path()).unwrap();
        assert!(svg.contains("price by size") && svg.contains("Regression line"));

        let mut empty = State::empty();
        empty.export_plot(image.path());
        assert!(empty.message.is_error);
    }
}
