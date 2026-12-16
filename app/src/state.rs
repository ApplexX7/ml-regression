//! What the app knows and what it can do. Nothing here is about the screen, so
//! everything can be tested without opening a window.

use crate::folder::Folder;
use crate::kind::ModelKind;
use crate::settings::Settings;
use crate::table::{Column, Table};
use ml_regression::{Error, Loss, Model, MultiModel, Plot, Trainer};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

/// The name offered for the model. The car price programs use the same one.
pub const THETA_FILE: &str = "theta.csv";

/// The name offered for the graph.
pub const PLOT_FILE: &str = "plot.svg";

/// The name of the copy of the pasted data.
const PASTED_FILE: &str = "pasted data.csv";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    /// Choose the model.
    Home,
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
    /// What is remembered for the next time.
    pub settings: Settings,
    /// Where pasted data is kept, next to the settings.
    pasted_file: Option<PathBuf>,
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
    pub kind: ModelKind,
    /// With several inputs: whether each column of the table is an input.
    pub selected: Vec<bool>,
    pub y_index: usize,

    /// The names of the inputs.
    pub x_columns: Vec<String>,
    pub y_column: String,
    /// The inputs of each row, in the same order as the names.
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// Changes each time other data is used, so the graph can adapt its view.
    pub data_version: u64,

    pub learning_rate: f64,
    pub iterations: usize,
    /// `None` as long as the model is not trained.
    /// A model with one input is a straight line.
    pub model: Option<MultiModel>,
    /// How the errors of the model are measured.
    pub loss: Loss,
    /// Receives the result of the training that runs in the background.
    training: Option<Receiver<Result<MultiModel, Error>>>,
    /// The texts of the prediction fields, one for each input.
    pub inputs: Vec<String>,
    pub message: Message,
}

impl State {
    /// Starts by asking for a model. The list of files shows the last folder
    /// used, or the home folder.
    pub fn new(settings: Settings, settings_folder: Option<&Path>) -> Self {
        let mut state = Self::empty();
        state.pasted_file = settings_folder.map(|folder| folder.join(PASTED_FILE));
        state.kind = settings.kind;
        let last = settings.folder.clone().filter(|folder| folder.is_dir());
        state.settings = settings;
        if let Some(folder) = last.or_else(env::home_dir) {
            state.open_folder(&folder);
        }
        state
    }

    fn empty() -> Self {
        Self {
            screen: Screen::Home,
            settings: Settings::default(),
            pasted_file: None,
            folder: Folder::default(),
            pasted: String::new(),
            table: Table::default(),
            source: String::new(),
            x_index: 0,
            kind: ModelKind::default(),
            selected: Vec::new(),
            y_index: 1,
            x_columns: Vec::new(),
            y_column: String::new(),
            x: Vec::new(),
            y: Vec::new(),
            data_version: 0,
            learning_rate: 0.1,
            iterations: 10_000,
            model: None,
            loss: Loss::default(),
            training: None,
            inputs: Vec::new(),
            message: Message {
                text: "Choose a model to start".to_string(),
                is_error: false,
            },
        }
    }

    /// Shows another folder. If it cannot be read, the current one stays.
    pub fn open_folder(&mut self, path: &Path) {
        match Folder::read(path) {
            Ok(folder) => {
                self.folder = folder;
                self.settings.folder = Some(path.to_path_buf());
            }
            Err(e) => self.error(format!("Cannot open {}: {e}", path.display())),
        }
    }

    pub fn open_file(&mut self, path: &Path) {
        let name = path.file_name().unwrap_or(path.as_os_str());
        let name = name.to_string_lossy().to_string();
        match fs::read(path) {
            // In files that are not UTF-8, the numbers can still be read.
            Ok(bytes) => {
                if self.load(&String::from_utf8_lossy(&bytes), &name) {
                    self.settings.remember(path);
                }
            }
            Err(e) => {
                self.settings.forget(path);
                self.error(format!("Cannot open {name}: {e}"));
            }
        }
    }

    pub fn use_pasted(&mut self) {
        let text = self.pasted.clone();
        if self.load(&text, "pasted data")
            && self.settings.remember_files
            && let Some(file) = &self.pasted_file
            && fs::write(file, text).is_ok()
        {
            self.settings.remember(file);
        }
    }

    /// Empties the list of files, and deletes the copy of the pasted data. The
    /// files of the user stay.
    pub fn forget_files(&mut self) {
        self.settings.recent.clear();
        if let Some(file) = &self.pasted_file {
            // It fails if there is no copy.
            let _ = fs::remove_file(file);
        }
    }

    /// Reads the data and forgets the previous one. If the new data cannot be
    /// used, nothing changes. Returns whether it can be used.
    fn load(&mut self, text: &str, source: &str) -> bool {
        match Table::parse(text) {
            Ok(table) => self.table = table,
            Err(e) => {
                self.error(format!("Cannot use {source}: {e}"));
                return false;
            }
        }
        self.source = source.to_string();
        // The value to predict is often the last one.
        let last = self.table.columns.len() - 1;
        (self.x_index, self.y_index) = (0, last);
        self.selected = vec![true; last + 1];
        (self.x, self.y) = (Vec::new(), Vec::new());
        self.model = None;
        self.training = None;
        self.show_columns();
        true
    }

    pub fn show_home(&mut self) {
        self.screen = Screen::Home;
        self.info("Choose a model".to_string());
    }

    pub fn choose_model(&mut self, kind: ModelKind) {
        self.kind = kind;
        self.settings.kind = kind;
        self.show_start();
    }

    pub fn show_start(&mut self) {
        self.screen = Screen::Start;
        self.info("Choose a file or paste your data".to_string());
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

    /// The positions of the inputs in the table.
    fn chosen_inputs(&self) -> Vec<usize> {
        if !self.kind.has_several_inputs() {
            return vec![self.x_index];
        }
        let columns = 0..self.table.columns.len();
        columns
            .filter(|&i| self.selected[i] && i != self.y_index)
            .collect()
    }

    /// Why the chosen columns cannot be used, if there is a problem.
    pub fn columns_problem(&self) -> Option<&'static str> {
        let several = self.kind.has_several_inputs();
        if several && self.table.columns.len() < 3 {
            Some("Your data has only 2 columns of numbers. Choose Linear regression.")
        } else if several && self.chosen_inputs().len() < 2 {
            Some("Choose at least 2 inputs")
        } else if !several && self.x_index == self.y_index {
            Some("X and Y must be different columns")
        } else {
            None
        }
    }

    pub fn show_work(&mut self) {
        self.screen = Screen::Work;
        self.info(format!("{} rows from {}", self.x.len(), self.source));
    }

    /// Uses the chosen columns. The model is forgotten if the numbers change,
    /// but not if only the names change.
    pub fn use_columns(&mut self) {
        self.settings.kind = self.kind;
        let chosen = self.chosen_inputs();
        let columns = &self.table.columns;
        let x: Vec<Vec<f64>> = (0..self.table.len())
            .map(|row| chosen.iter().map(|&i| columns[i].values[row]).collect())
            .collect();
        let y = &columns[self.y_index];

        let name = |column: &Column, default: &str| match column.name.trim() {
            "" => default.to_string(),
            name => name.to_string(),
        };
        self.x_columns = chosen.iter().map(|&i| name(&columns[i], "X")).collect();
        self.y_column = name(y, "Y");
        if x != self.x || y.values != self.y {
            self.inputs = vec![String::new(); chosen.len()];
            self.x = x;
            self.y = y.values.clone();
            self.data_version += 1;
            self.model = None;
            self.training = None;
        }
        self.show_work();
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
            let _ = sender.send(trainer.fit_multi(&x, &y));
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
            Ok(Err(Error::ConstantInput { index })) => Err(format!(
                "{} has the same value in every row",
                self.x_columns[index]
            )),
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
        self.model.as_ref()?.r_squared(&self.x, &self.y).ok()
    }

    /// The chosen loss, if the model is trained.
    pub fn loss(&self) -> Option<f64> {
        self.model.as_ref()?.loss(self.loss, &self.x, &self.y).ok()
    }

    /// The trained model as a straight line, if it has one input.
    fn single_model(&self) -> Option<Model> {
        let model = self.model.as_ref()?;
        match model.thetas[..] {
            [theta1] => Some(Model {
                theta0: model.theta0,
                theta1,
            }),
            _ => None,
        }
    }

    /// The first input of each row.
    pub fn first_input(&self) -> Vec<f64> {
        self.x.iter().map(|row| row[0]).collect()
    }

    /// Both ends of the regression line, if the model is trained and has one
    /// input.
    pub fn line(&self) -> Option<[[f64; 2]; 2]> {
        let model = self.single_model()?;
        let (min, max) = limits(&self.first_input())?;
        Some([min, max].map(|x| [x, model.estimate(x)]))
    }

    pub fn has_several_inputs(&self) -> bool {
        self.x_columns.len() > 1
    }

    /// The point `[real y, estimated y]` of each row, if the model is trained.
    pub fn comparison(&self) -> Option<Vec<[f64; 2]>> {
        let model = self.model.as_ref()?;
        let rows = self.x.iter().zip(&self.y);
        rows.map(|(x, &y)| Some([y, model.estimate(x).ok()?]))
            .collect()
    }

    /// Both ends of the line where the estimate is equal to the real value.
    pub fn perfect_line(&self) -> Option<[[f64; 2]; 2]> {
        let (min, max) = limits(&self.y)?;
        Some([[min, min], [max, max]])
    }

    /// The estimate for the numbers in the prediction fields, or `None` if one
    /// of them is not a number. Before training, the estimate is 0.
    pub fn prediction(&self) -> Option<f64> {
        if self.inputs.is_empty() {
            return None;
        }
        let x: Vec<f64> = self
            .inputs
            .iter()
            .map(|text| number(text))
            .collect::<Option<_>>()?;
        let y = match &self.model {
            Some(model) => model.estimate(&x).ok()?,
            None => 0.0,
        };
        y.is_finite().then_some(y)
    }

    /// The prediction as a point on the graph, if the model is trained and has
    /// one input.
    pub fn predicted_point(&self) -> Option<[f64; 2]> {
        self.single_model()?;
        Some([number(&self.inputs[0])?, self.prediction()?])
    }

    pub fn save_model(&mut self, path: &Path) {
        let Some(model) = &self.model else {
            return self.error("Train the model before saving it".to_string());
        };
        match model.save(path) {
            Ok(()) => self.info(format!("Model saved to {}", path.display())),
            Err(e) => self.error(format!("Cannot save {}: {e}", path.display())),
        }
    }

    pub fn load_model(&mut self, path: &Path) {
        match MultiModel::load(path) {
            Ok(model) if model.thetas.len() != self.x_columns.len() => self.error(format!(
                "Cannot use {}: the number of inputs is {}, but you chose {}",
                path.display(),
                model.thetas.len(),
                self.x_columns.len()
            )),
            Ok(model) => {
                self.model = Some(model);
                self.training = None;
                self.info(format!("Model loaded from {}", path.display()));
            }
            Err(e) => self.error(format!("Cannot load {}: {e}", path.display())),
        }
    }

    /// Saves the graph as an image. With one input, it has the line if the model
    /// is trained. With several inputs, it compares the estimates with the data.
    pub fn export_plot(&mut self, path: &Path) {
        let y_column = &self.y_column;
        let svg = if self.has_several_inputs() {
            let Some(points) = self.comparison() else {
                return self.error("Train the model before exporting the graph".to_string());
            };
            let (real, estimated): (Vec<_>, Vec<_>) = points.iter().map(|&[x, y]| (x, y)).unzip();
            Plot::new()
                .title(format!("Estimated and real {y_column}"))
                .x_label(format!("Real {y_column}"))
                .y_label(format!("Estimated {y_column}"))
                .to_svg(&real, &estimated, None)
        } else {
            let x_column = self.x_columns.join(", ");
            Plot::new()
                .title(format!("{y_column} by {x_column}"))
                .x_label(x_column)
                .y_label(y_column)
                .to_svg(&self.first_input(), &self.y, self.single_model().as_ref())
        };
        let result = svg
            .map_err(|e| e.to_string())
            .and_then(|svg| fs::write(path, svg).map_err(|e| e.to_string()));
        match result {
            Ok(()) => self.info(format!("Graph exported to {}", path.display())),
            Err(e) => self.error(format!("Cannot export {}: {e}", path.display())),
        }
    }

    pub fn info(&mut self, text: String) {
        self.message = Message {
            text,
            is_error: false,
        };
    }

    pub fn error(&mut self, text: String) {
        self.message = Message {
            text,
            is_error: true,
        };
    }
}

/// The number in a text field.
pub fn number(text: &str) -> Option<f64> {
    text.trim()
        .parse()
        .ok()
        .filter(|value: &f64| value.is_finite())
}

/// The lowest and the highest value.
fn limits(values: &[f64]) -> Option<(f64, f64)> {
    let min = values.iter().copied().reduce(f64::min)?;
    let max = values.iter().copied().reduce(f64::max)?;
    Some((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;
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
            (state.x_columns[0].as_str(), state.y_column.as_str()),
            ("size", "price")
        );
        assert_eq!(
            (state.x, state.y),
            (vec![vec![30.0], vec![50.0]], vec![100.0, 160.0])
        );
    }

    #[test]
    fn keeps_the_data_if_the_new_data_cannot_be_used() {
        let mut state = with_data(LINE);
        train(&mut state);
        state.open_file(Path::new("does-not-exist.csv"));
        assert!(state.message.is_error);
        state.load("name,age\nAnna,30\nTom,40\n", "test");
        assert!(state.message.is_error);
        assert_eq!(state.x, [[1.0], [2.0], [4.0]]);
        assert!(state.model.is_some());
    }

    #[test]
    fn chooses_and_renames_columns() {
        let mut state = with_data("a,b,c\n1,2,5\n3,4,6\n");
        state.y_index = 1;
        state.use_columns();
        train(&mut state);
        // New names do not change the numbers, so the model stays.
        state.table.columns[0].name = " km ".to_string();
        state.table.columns[1].name = " ".to_string();
        state.use_columns();
        assert_eq!(
            (state.x_columns[0].as_str(), state.y_column.as_str()),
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
        assert_eq!(
            (state.x, state.y),
            (vec![vec![10.0], vec![20.0]], vec![500.0, 400.0])
        );

        let mut empty = State::empty();
        empty.use_pasted();
        assert!(empty.message.is_error);
        assert_eq!(empty.screen, Screen::Home);
    }

    #[test]
    fn trains_and_resets() {
        let mut state = with_data(LINE);
        train(&mut state);
        let model = state.model.clone().unwrap();
        assert!((model.theta0 - 1.0).abs() < 1e-9 && (model.thetas[0] - 2.0).abs() < 1e-9);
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
        assert_eq!((state.r_squared(), state.loss()), (None, None));
        train(&mut state);
        assert!(state.r_squared().unwrap() > 0.999_999);
        assert!(state.loss().unwrap() < 1e-6);
    }

    #[test]
    fn the_line_goes_from_the_lowest_to_the_highest_x() {
        let mut state = with_data("x,y\n4,0\n1,0\n2,0\n");
        assert_eq!(state.line(), None);
        state.model = Some(MultiModel {
            theta0: 1.0,
            thetas: vec![2.0],
        });
        assert_eq!(state.line(), Some([[1.0, 3.0], [4.0, 9.0]]));
    }

    #[test]
    fn predicts_numbers_only() {
        let mut state = with_data(LINE);
        state.inputs[0] = " 10 ".to_string();
        assert_eq!(state.prediction(), Some(0.0));
        assert_eq!(state.predicted_point(), None);
        state.model = Some(MultiModel {
            theta0: 1.0,
            thetas: vec![2.0],
        });
        assert_eq!(state.prediction(), Some(21.0));
        assert_eq!(state.predicted_point(), Some([10.0, 21.0]));
        for input in ["", "abc", "NaN", "inf"] {
            state.inputs[0] = input.to_string();
            assert_eq!(state.prediction(), None, "{input}");
        }
        assert_eq!(State::empty().prediction(), None);
    }

    #[test]
    fn names_the_input_that_never_changes() {
        let mut state = with_data("km,price\n5,1\n5,2\n");
        train(&mut state);
        assert!(state.message.is_error && state.message.text.contains("km has the same value"));
    }

    #[test]
    fn saves_and_loads_the_model() {
        let file = TempFile::new("model.csv", b"");
        let mut state = with_data(LINE);
        state.save_model(&file.0);
        assert!(state.message.is_error);

        let model = MultiModel {
            theta0: 1.5,
            thetas: vec![-0.1],
        };
        state.model = Some(model.clone());
        state.save_model(&file.0);
        state.reset();
        state.load_model(&file.0);
        assert_eq!(state.model, Some(model.clone()));

        // A model with another number of inputs cannot be used.
        fs::write(&file.0, "1,2,3").unwrap();
        for path in [Path::new("does-not-exist.csv"), &file.0] {
            state.load_model(path);
            assert!(state.message.is_error);
            assert_eq!(state.model, Some(model.clone()));
        }
    }

    #[test]
    fn exports_the_graph() {
        let image = TempFile::new("export.svg", b"");
        let mut state = with_data("size,price\n1,3\n2,5\n4,9\n");
        train(&mut state);
        state.export_plot(&image.0);
        assert!(!state.message.is_error);
        let svg = fs::read_to_string(&image.0).unwrap();
        assert!(svg.contains("price by size") && svg.contains("Regression line"));

        let mut empty = State::empty();
        empty.export_plot(&image.0);
        assert!(empty.message.is_error);
    }

    #[test]
    fn compares_estimates_with_real_values() {
        let image = TempFile::new("comparison.svg", b"");
        let mut state = State::empty();
        state.x_columns = vec!["a".to_string(), "b".to_string()];
        state.y_column = "price".to_string();
        state.x = vec![vec![1.0, 1.0], vec![2.0, 3.0]];
        state.y = vec![10.0, 20.0];
        assert_eq!(state.comparison(), None);
        state.export_plot(&image.0);
        assert!(state.message.is_error);

        state.model = Some(MultiModel {
            theta0: 1.0,
            thetas: vec![2.0, 4.0],
        });
        assert_eq!(state.comparison(), Some(vec![[10.0, 7.0], [20.0, 17.0]]));
        assert_eq!(state.perfect_line(), Some([[10.0, 10.0], [20.0, 20.0]]));
        // These only make sense with one input.
        assert_eq!((state.line(), state.predicted_point()), (None, None));
        state.export_plot(&image.0);
        let svg = fs::read_to_string(&image.0).unwrap();
        assert!(svg.contains("Estimated price") && svg.contains("Real price"));
    }

    #[test]
    fn learns_from_several_inputs() {
        // price = 1000 - 2 * km - 50 * age
        let text = "km,age,price\n10,1,930\n20,5,710\n40,2,820\n80,9,390\n";
        let mut state = State::empty();
        state.kind = ModelKind::MultipleLinear;
        state.load(text, "test");
        state.use_columns();
        assert_eq!(state.x_columns, ["km", "age"]);
        assert_eq!(state.x[1], [20.0, 5.0]);
        train(&mut state);
        assert!(state.r_squared().unwrap() > 0.999_999);

        state.inputs[0] = "30".to_string();
        assert_eq!(state.prediction(), None);
        state.inputs[1] = "4".to_string();
        assert!((state.prediction().unwrap() - 740.0).abs() < 1e-6);
    }

    #[test]
    fn explains_which_columns_cannot_be_used() {
        let mut state = with_data("a,b,c\n1,2,5\n3,4,6\n");
        assert_eq!(state.columns_problem(), None);
        state.x_index = state.y_index;
        assert!(state.columns_problem().unwrap().contains("different"));
        state.kind = ModelKind::MultipleLinear;
        assert_eq!(state.columns_problem(), None);
        state.selected[0] = false;
        assert!(
            state
                .columns_problem()
                .unwrap()
                .contains("at least 2 inputs")
        );

        state.load(LINE, "test");
        assert!(state.columns_problem().unwrap().contains("only 2 columns"));
    }

    #[test]
    fn calculates_the_chosen_loss() {
        let mut state = with_data("x,y\n1,3\n2,4\n3,9\n");
        // Estimates are 3, 5 and 7; errors are 0, 1 and -2.
        state.model = Some(MultiModel {
            theta0: 1.0,
            thetas: vec![2.0],
        });
        assert_eq!(state.loss(), Some((5.0_f64 / 3.0).sqrt()));
        for (loss, expected) in [(Loss::L1, 3.0), (Loss::Mae, 1.0), (Loss::L2, 5.0)] {
            state.loss = loss;
            assert_eq!(state.loss(), Some(expected), "{loss}");
        }
        // The choice stays with a new training.
        train(&mut state);
        assert_eq!(state.loss, Loss::L2);
    }

    #[test]
    fn remembers_files_that_can_be_used() {
        let good = TempFile::new("good.csv", LINE.as_bytes());
        let bad = TempFile::new("bad.csv", b"no numbers");
        let copy = TempFile::new("copy.csv", b"");
        let mut state = State::empty();
        state.pasted_file = Some(copy.0.clone());
        state.open_file(&bad.0);
        assert!(state.settings.recent.is_empty());
        state.open_file(&good.0);
        state.pasted = LINE.to_string();
        state.use_pasted();
        assert_eq!(state.settings.recent, [copy.0.clone(), good.0.clone()]);
        assert_eq!(fs::read_to_string(&copy.0).unwrap(), LINE);

        // A file that was deleted leaves the list.
        fs::remove_file(&good.0).unwrap();
        state.open_file(&good.0);
        assert!(state.message.is_error);
        assert_eq!(state.settings.recent, std::slice::from_ref(&copy.0));

        state.forget_files();
        assert!(state.settings.recent.is_empty() && !copy.0.exists());
        // Nothing is kept if the user does not want it.
        state.settings.remember_files = false;
        state.use_pasted();
        assert!(state.settings.recent.is_empty() && !copy.0.exists());
    }

    #[test]
    fn remembers_the_last_model_used() {
        let mut state = State::empty();
        state.choose_model(ModelKind::Linear);
        state.load("a,b,c\n1,2,5\n3,4,6\n", "test");
        // The model can still change on the screen of the columns.
        state.kind = ModelKind::MultipleLinear;
        state.use_columns();
        assert_eq!(state.settings.kind, ModelKind::MultipleLinear);
    }
}
