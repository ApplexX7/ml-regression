//! What the app knows and what it can do. Nothing here is about the screen, so
//! everything can be tested without opening a window.

use crate::folder::Folder;
use crate::table::Table;
use ml_regression::{Model, Plot, Trainer};
use std::env;
use std::fs;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

/// Where the model is saved. The car price programs use the same file.
pub const THETA_FILE: &str = "theta.csv";

/// Where the graph is exported.
pub const PLOT_FILE: &str = "plot.svg";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    /// Choose the data.
    Start,
    /// Choose and name X and Y.
    Columns,
    /// Train, predict and see the graph.
    Work,
}

/// The text in the bar at the bottom of the window.
#[derive(Default)]
pub struct Message {
    pub text: String,
    pub is_error: bool,
}

pub struct State {
    pub screen: Screen,
    /// The folder shown on the start screen.
    pub folder: Folder,
    /// The text of the field for pasted data.
    pub pasted: String,
    /// All the columns of the data.
    pub table: Table,
    /// Where the data comes from, such as the name of the file.
    pub source: String,
    /// The chosen columns, as positions in the table.
    pub x_index: usize,
    pub y_index: usize,

    pub x_column: String,
    pub y_column: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Changes each time other data is used, so the graph can adapt its view.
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
    /// Starts by asking for data, in the folder where the app was started.
    pub fn new() -> Self {
        let mut state = Self::empty();
        match env::current_dir() {
            Ok(folder) => state.open_folder(&folder),
            Err(e) => state.error(format!("Cannot open the current folder: {e}")),
        }
        state
    }

    fn empty() -> Self {
        Self {
            screen: Screen::Start,
            folder: Folder::default(),
            pasted: String::new(),
            table: Table::default(),
            source: String::new(),
            x_index: 0,
            y_index: 1,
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
                text: "Choose a file or paste your data to start".to_string(),
                is_error: false,
            },
        }
    }

    /// Shows another folder. If it cannot be read, the current one stays.
    pub fn open_folder(&mut self, path: &Path) {
        match Folder::read(path) {
            Ok(folder) => self.folder = folder,
            Err(e) => self.error(format!("Cannot open {}: {e}", path.display())),
        }
    }

    pub fn open_file(&mut self, path: &Path) {
        let name = path.file_name().unwrap_or(path.as_os_str());
        let name = name.to_string_lossy().to_string();
        match fs::read(path) {
            // In files that are not UTF-8, the numbers can still be read.
            Ok(bytes) => self.load(&String::from_utf8_lossy(&bytes), &name),
            Err(e) => self.error(format!("Cannot open {name}: {e}")),
        }
    }

    pub fn use_pasted(&mut self) {
        let text = self.pasted.clone();
        self.load(&text, "pasted data");
    }

    /// Reads the data and forgets the previous one. If the new data cannot be
    /// used, nothing changes.
    fn load(&mut self, text: &str, source: &str) {
        match Table::parse(text) {
            Ok(table) => self.table = table,
            Err(e) => return self.error(format!("Cannot use {source}: {e}")),
        }
        self.source = source.to_string();
        (self.x_index, self.y_index) = (0, 1);
        (self.x, self.y) = (Vec::new(), Vec::new());
        self.model = None;
        self.training = None;
        self.show_columns();
    }

    pub fn show_start(&mut self) {
        self.screen = Screen::Start;
        self.info("Choose other data".to_string());
    }

    pub fn show_columns(&mut self) {
        self.screen = Screen::Columns;
        let mut text = format!("Read {} rows from {}", self.table.len(), self.source);
        if !self.table.hidden.is_empty() {
            text += ". Hidden, because they are not only numbers: ";
            text += &self.table.hidden.join(", ");
        }
        self.info(text);
    }

    /// Uses the chosen columns. The model is forgotten if the numbers change,
    /// but not if only the names change.
    pub fn use_columns(&mut self) {
        let (x, y) = (
            &self.table.columns[self.x_index],
            &self.table.columns[self.y_index],
        );
        let name = |name: &str, default: &str| match name.trim() {
            "" => default.to_string(),
            name => name.to_string(),
        };
        self.x_column = name(&x.name, "X");
        self.y_column = name(&y.name, "Y");
        if x.values != self.x || y.values != self.y {
            self.x = x.values.clone();
            self.y = y.values.clone();
            self.data_version += 1;
            self.model = None;
            self.training = None;
        }
        self.screen = Screen::Work;
        self.info(format!("{} rows from {}", self.table.len(), self.source));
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
    use std::process;

    /// y = 1 + 2x
    const LINE: &str = "x,y\n1,3\n2,5\n4,9\n";

    /// A temporary file, deleted at the end of the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, content: &[u8]) -> Self {
            let name = format!("ml-regression-app-{}-{name}", process::id());
            let path = std::env::temp_dir().join(name);
            fs::write(&path, content).unwrap();
            Self(path)
        }

        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn with_data(text: &str) -> State {
        let mut state = State::empty();
        state.load(text, "test");
        assert!(!state.message.is_error, "{}", state.message.text);
        state.use_columns();
        state
    }

    fn train(state: &mut State) {
        state.train();
        while state.is_training() {
            state.update();
            thread::yield_now();
        }
    }

    #[test]
    fn opens_a_file() {
        // The é is not UTF-8, as in files from old programs.
        let file = TempFile::new(
            "open.csv",
            b"cit\xe9,size,price\nParis,30,100\nLyon,50,160\n",
        );
        let mut state = State::empty();
        state.open_file(&file.0);
        assert!(!state.message.is_error);
        assert_eq!(state.screen, Screen::Columns);
        assert!(state.message.text.contains("2 rows") && state.message.text.contains("Paris"));
        state.use_columns();
        assert_eq!(state.screen, Screen::Work);
        assert_eq!(
            (state.x_column.as_str(), state.y_column.as_str()),
            ("size", "price")
        );
        assert_eq!((state.x, state.y), (vec![30.0, 50.0], vec![100.0, 160.0]));
    }

    #[test]
    fn keeps_the_data_if_the_new_data_cannot_be_used() {
        let mut state = with_data(LINE);
        train(&mut state);
        state.open_file(Path::new("does-not-exist.csv"));
        assert!(state.message.is_error);
        state.load("name,age\nAnna,30\nTom,40\n", "test");
        assert!(state.message.is_error);
        assert_eq!(state.x, [1.0, 2.0, 4.0]);
        assert!(state.model.is_some());
    }

    #[test]
    fn chooses_and_renames_columns() {
        let mut state = with_data("a,b,c\n1,2,5\n3,4,6\n");
        train(&mut state);
        // New names do not change the numbers, so the model stays.
        state.table.columns[0].name = " km ".to_string();
        state.table.columns[1].name = " ".to_string();
        state.use_columns();
        assert_eq!(
            (state.x_column.as_str(), state.y_column.as_str()),
            ("km", "Y")
        );
        assert!(state.model.is_some());
        // Another column needs a new training.
        state.y_index = 2;
        state.use_columns();
        assert_eq!(state.y, [5.0, 6.0]);
        assert!(state.model.is_none());
    }

    #[test]
    fn keeps_the_folder_if_another_one_cannot_be_read() {
        let mut state = State::empty();
        state.open_folder(&std::env::temp_dir());
        state.open_folder(Path::new("does-not-exist"));
        assert!(state.message.is_error);
        assert_eq!(state.folder.path, std::env::temp_dir());
    }

    #[test]
    fn uses_pasted_data_like_a_file() {
        let mut state = State::empty();
        state.pasted = "km\tprice\n10\t500\n20\t400\n".to_string();
        state.use_pasted();
        assert_eq!(state.screen, Screen::Columns);
        state.use_columns();
        assert_eq!((state.x, state.y), (vec![10.0, 20.0], vec![500.0, 400.0]));

        let mut empty = State::empty();
        empty.use_pasted();
        assert!(empty.message.is_error);
        assert_eq!(empty.screen, Screen::Start);
    }

    #[test]
    fn trains_and_resets() {
        let mut state = with_data(LINE);
        train(&mut state);
        let model = state.model.unwrap();
        assert!((model.theta0 - 1.0).abs() < 1e-9 && (model.theta1 - 2.0).abs() < 1e-9);
        state.reset();
        assert!(state.model.is_none());
    }

    #[test]
    fn explains_why_training_failed() {
        let mut state = with_data(LINE);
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
        let mut state = with_data(LINE);
        train(&mut state);
        state.load(LINE, "test");
        assert!(state.model.is_none());
        // The result of a training on the old data is ignored too.
        state.use_columns();
        state.train();
        state.load(LINE, "test");
        assert!(!state.is_training());
        state.update();
        assert!(state.model.is_none());
    }

    #[test]
    fn measures_precision_only_after_training() {
        let mut state = with_data(LINE);
        assert_eq!((state.r_squared(), state.typical_error()), (None, None));
        train(&mut state);
        assert!(state.r_squared().unwrap() > 0.999_999);
        assert!(state.typical_error().unwrap() < 1e-6);
    }

    #[test]
    fn the_line_goes_from_the_lowest_to_the_highest_x() {
        let mut state = with_data("x,y\n4,0\n1,0\n2,0\n");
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
        let file = TempFile::new("model.csv", b"");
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
        let image = TempFile::new("export.svg", b"");
        let mut state = with_data("size,price\n1,3\n2,5\n4,9\n");
        train(&mut state);
        state.export_plot(image.path());
        assert!(!state.message.is_error);
        let svg = fs::read_to_string(image.path()).unwrap();
        assert!(svg.contains("price by size") && svg.contains("Regression line"));

        let mut empty = State::empty();
        empty.export_plot(image.path());
        assert!(empty.message.is_error);
    }
}
