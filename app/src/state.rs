//! What the app knows and what it can do. Nothing here is about the screen, so
//! everything can be tested without opening a window.

use crate::fitted::{
    Check, Fitted, Job, Moment, Outcome, PARTS, SEARCHED_DEGREES, best_degree, first_columns,
};
use crate::folder::Folder;
use crate::kind::{ModelKind, Task};
use crate::settings::Settings;
use crate::table::Table;
use ml_regression::{ConfusionMatrix, Error, Loss, Losses, Plot, Scores, Split, Trainer};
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

/// A test needs some rows for both parts.
const ROWS_FOR_A_TEST: usize = 5;
/// With fewer rows in the test, the score depends a lot on luck.
const ROWS_FOR_A_GOOD_TEST: usize = 10;
/// More points than this make a graph slow, and cover each other.
const MOST_POINTS: usize = 3000;
/// How many straight pieces make the curve of logistic regression.
const CURVE_PIECES: u32 = 200;
/// The highest degree of a curve that the library can train.
pub const HIGHEST_DEGREE: usize = 20;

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
    /// The name, the look and what is remembered.
    Settings,
}

/// The graphs of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    /// The line or the curve, or the estimates if there are several inputs.
    Model,
    /// The loss of each step.
    Loss,
    /// How much each input counts.
    Inputs,
}

impl Tab {
    pub const ALL: [Self; 3] = [Self::Model, Self::Loss, Self::Inputs];

    pub fn name(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Loss => "Loss",
            Self::Inputs => "Inputs",
        }
    }
}

/// What the test on new data tells about the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Good,
    Overfitting,
    TooSimple,
}

impl Verdict {
    pub fn text(self) -> &'static str {
        match self {
            Self::Good => "Good: almost the same on new data.",
            Self::Overfitting => {
                "Overfitting: much worse on new data. Try more rows, fewer inputs or \
                 regularization."
            }
            Self::TooSimple => {
                "Too simple: not good on either. Try other inputs, or another model."
            }
        }
    }
}

/// Rows with a name for the graphs.
pub struct Part<'a> {
    pub name: &'static str,
    pub x: &'a [Vec<f64>],
    pub y: &'a [f64],
}

impl<'a> Part<'a> {
    /// The rows to draw: all of them, or some from everywhere if there are too many.
    pub fn drawn(&self) -> impl Iterator<Item = (&'a Vec<f64>, f64)> + use<'a> {
        let gap = self.y.len().div_ceil(MOST_POINTS).max(1);
        self.x.iter().zip(self.y.iter().copied()).step_by(gap)
    }
}

/// Everything about the trained model that takes time to calculate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Summary {
    /// For the training data, and for new data if there was a test.
    pub scores: Vec<Option<f64>>,
    pub losses: Vec<Option<f64>>,
    pub verdict: Option<Verdict>,
    /// The right and wrong answers of a logistic regression.
    pub answers: Option<ConfusionMatrix>,
    /// How much each input counts, the most important one first.
    pub effects: Vec<(String, f64)>,
}

/// The text in the bar at the bottom of the window.
#[derive(Default)]
pub struct Message {
    pub text: String,
    pub is_error: bool,
}

/// Receives the scores of a test with 5 parts.
type Checking = Receiver<Result<Vec<(usize, Scores)>, Error>>;

/// The result of a test with 5 parts.
#[derive(Debug, Clone, PartialEq)]
pub struct Checked {
    /// The scores on new data of each degree, or of the model.
    pub scores: Vec<(usize, Scores)>,
    /// The degree that was chosen, after a search for the best one.
    pub best: Option<usize>,
    /// The scores are accuracies for yes and no, and losses otherwise.
    pub task: Task,
    pub loss: Loss,
}

pub struct State {
    pub screen: Screen,
    /// The screen to go back to after the settings.
    pub back: Screen,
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
    /// For logistic regression: the column with the answers, as a position in the
    /// answers of the table, and which of its two words means yes.
    pub answer_index: usize,
    pub yes_index: usize,

    /// What the data in use is for.
    pub task: Task,
    /// The words for no and yes, in this order.
    pub words: [String; 2],
    /// The names of the inputs.
    pub x_columns: Vec<String>,
    pub y_column: String,
    /// The inputs of each row, in the same order as the names.
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// Changes each time other data is used, so the graph can adapt its view.
    pub data_version: u64,

    pub learning_rate: f64,
    /// Logistic regression can calculate the best learning rate itself.
    pub automatic_rate: bool,
    pub iterations: usize,
    pub regularization: f64,
    /// The degree of a curve: 1 is a line, 2 bends once.
    pub degree: usize,
    /// Whether some rows are kept to test the model on new data.
    pub test: bool,
    /// `None` as long as the model is not trained.
    pub model: Option<Fitted>,
    /// Changes with the model, so the graph can start its animation.
    pub model_version: u64,
    /// The loss of each step. A loaded model has none.
    pub losses: Option<Losses>,
    /// The two parts of the data, if the model was tested on new data.
    pub split: Option<Split<Vec<f64>>>,
    /// The model during the training, for the animation.
    moments: Vec<Moment>,
    /// The last summary, with the version of its model and its loss.
    summary: Option<(u64, Loss, Summary)>,
    pub tab: Tab,
    /// How the errors of the model are measured.
    pub loss: Loss,
    /// Receives the result of the training that runs in the background.
    training: Option<Receiver<Result<Outcome, Error>>>,
    /// The result of the last test with 5 parts.
    pub checked: Option<Checked>,
    /// Receives the result of the test with 5 parts that runs in the background, and
    /// whether it searches for the best degree.
    checking: Option<(Checking, bool)>,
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
            back: Screen::Home,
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
            answer_index: 0,
            yes_index: 1,
            task: Task::Number,
            words: [String::new(), String::new()],
            x_columns: Vec::new(),
            y_column: String::new(),
            x: Vec::new(),
            y: Vec::new(),
            data_version: 0,
            learning_rate: 0.1,
            automatic_rate: true,
            iterations: 10_000,
            regularization: 0.0,
            degree: 2,
            test: false,
            model: None,
            model_version: 0,
            losses: None,
            split: None,
            moments: Vec::new(),
            summary: None,
            tab: Tab::Model,
            loss: Loss::default(),
            training: None,
            checked: None,
            checking: None,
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

    /// Uses the example of the chosen model. It is not a file of the user, so it is not
    /// remembered, and the text in the field stays.
    pub fn use_example(&mut self) {
        self.load(self.kind.example(), "the example");
    }

    /// Starts or stops to remember files.
    pub fn remember_files(&mut self, remember: bool) {
        if self.settings.remember_files && !remember {
            self.forget_files();
        }
        self.settings.remember_files = remember;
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
        self.choose_answers(self.table.answers.len().saturating_sub(1));
        (self.x, self.y) = (Vec::new(), Vec::new());
        self.forget_model();
        self.show_columns();
        true
    }

    /// Uses this column for yes and no, and guesses which word means yes.
    pub fn choose_answers(&mut self, index: usize) {
        self.answer_index = index;
        let answers = self.table.answers.get(index);
        self.yes_index = answers.map_or(1, |answers| answers.likely_yes());
    }

    pub fn show_settings(&mut self) {
        self.back = self.screen;
        self.screen = Screen::Settings;
        self.info("Your settings are saved on this computer only".to_string());
    }

    /// Goes back to where the settings were opened.
    pub fn close_settings(&mut self) {
        match self.back {
            Screen::Start => self.show_start(),
            Screen::Columns => self.show_columns(),
            Screen::Work => self.show_work(),
            Screen::Home | Screen::Settings => self.show_home(),
        }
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
        // Logistic regression can use columns with two words.
        let is_answer = |hidden: &String| {
            let mut answers = self.table.answers.iter().filter(|a| a.column.is_none());
            self.kind == ModelKind::Logistic
                && answers.any(|a| hidden.starts_with(&format!("{} (", a.name)))
        };
        let hidden = self.table.hidden.iter().filter(|h| !is_answer(h));
        let hidden: Vec<&str> = hidden.map(String::as_str).collect();
        if !hidden.is_empty() {
            text += ". Hidden, because they are not only numbers: ";
            text += &hidden.join(", ");
        }
        self.info(text);
    }

    /// The position of the column to predict, if it is one of the columns of numbers.
    pub fn y_position(&self) -> Option<usize> {
        match self.kind {
            ModelKind::Logistic => self.table.answers.get(self.answer_index)?.column,
            _ => Some(self.y_index),
        }
    }

    /// The positions of the inputs in the table.
    fn chosen_inputs(&self) -> Vec<usize> {
        if !self.kind.can_have_several_inputs() {
            return vec![self.x_index];
        }
        let y = self.y_position();
        let columns = 0..self.table.columns.len();
        columns
            .filter(|&i| self.selected[i] && Some(i) != y)
            .collect()
    }

    /// Why the chosen columns cannot be used, if there is a problem.
    pub fn columns_problem(&self) -> Option<&'static str> {
        let columns = self.table.columns.len();
        let inputs = self.chosen_inputs().len();
        match self.kind {
            ModelKind::Logistic if self.table.answers.is_empty() => {
                Some("No column has exactly 2 different answers, such as yes and no")
            }
            ModelKind::Logistic if inputs == 0 => Some("Choose at least 1 input"),
            ModelKind::Logistic => None,
            _ if columns < 2 => {
                Some("Your data has only 1 column of numbers. Choose Logistic regression.")
            }
            ModelKind::Linear | ModelKind::Polynomial if self.x_index == self.y_index => {
                Some("X and Y must be different columns")
            }
            ModelKind::MultipleLinear if columns < 3 => {
                Some("Your data has only 2 columns of numbers. Choose Linear regression.")
            }
            ModelKind::MultipleLinear if inputs < 2 => Some("Choose at least 2 inputs"),
            _ => None,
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
        let task = self.kind.task();
        let (y, y_name) = if task == Task::YesNo {
            let answers = &self.table.answers[self.answer_index];
            let is_yes = |&second: &bool| f64::from(usize::from(second) == self.yes_index);
            let words = [1 - self.yes_index, self.yes_index].map(|i| answers.words[i].clone());
            // Nobody wants to read that the answer is 1.
            self.words = match words.each_ref().map(String::as_str) {
                ["0", "1"] => ["no", "yes"].map(str::to_string),
                _ => words,
            };
            (answers.second.iter().map(is_yes).collect(), &answers.name)
        } else {
            let column = &columns[self.y_index];
            (column.values.clone(), &column.name)
        };

        let name = |name: &str, default: &str| match name.trim() {
            "" => default.to_string(),
            name => name.to_string(),
        };
        self.y_column = name(y_name, "Y");
        self.x_columns = chosen
            .iter()
            .map(|&i| name(&columns[i].name, "X"))
            .collect();
        if x != self.x || y != self.y || task != self.task {
            self.inputs = vec![String::new(); chosen.len()];
            self.x = x;
            self.y = y;
            self.task = task;
            self.data_version += 1;
            self.tab = Tab::Model;
            self.forget_checks();
            self.forget_model();
        }
        self.show_work();
    }

    fn forget_model(&mut self) {
        self.model = None;
        self.losses = None;
        self.split = None;
        self.moments = Vec::new();
        self.training = None;
        self.model_version += 1;
    }

    /// Whether there are enough rows to keep some for a test.
    pub fn can_test(&self) -> bool {
        self.x.len() >= ROWS_FOR_A_TEST
    }

    /// Starts the training in the background, so the window does not freeze.
    /// [`State::update`] receives the result.
    fn forget_checks(&mut self) {
        self.checked = None;
        self.checking = None;
    }

    /// An error if an input has the same value in every row. The library gives such an
    /// input no effect: the app says so instead.
    fn check_inputs(&mut self) -> bool {
        let constant = (0..self.x_columns.len())
            .find(|&i| self.x.len() > 1 && self.x.iter().all(|row| row[i] == self.x[0][i]));
        if let Some(index) = constant {
            let text = format!("{} has the same value in every row", self.x_columns[index]);
            self.error(text);
        }
        constant.is_none()
    }

    /// A trainer with the chosen settings.
    fn trainer(&self) -> Trainer {
        let trainer = Trainer::new()
            .iterations(self.iterations)
            .regularization(self.regularization);
        match self.task.chooses_rate() && self.automatic_rate {
            true => trainer,
            false => trainer.learning_rate(self.learning_rate),
        }
    }

    pub fn train(&mut self) {
        if !self.check_inputs() {
            return;
        }
        let job = Job {
            trainer: self.trainer(),
            task: self.task,
            degree: self.degree,
            x: self.x.clone(),
            y: self.y.clone(),
            test: self.test && self.can_test(),
            animate: self.settings.animations,
        };
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            // Sending fails if the result is not needed anymore.
            let _ = sender.send(job.run());
        });
        self.training = Some(receiver);
        self.info("Training...".to_string());
    }

    /// Whether a training or a test runs in the background.
    pub fn is_training(&self) -> bool {
        self.training.is_some() || self.checking.is_some()
    }

    /// Whether there are enough rows for a test with 5 parts.
    pub fn can_check(&self) -> bool {
        self.x.len() >= 2 * PARTS
    }

    /// Tests the model 5 times, each time on other rows, in the background. With `search`,
    /// it tries the degrees of a curve from 1 to 10, then trains the best one with all
    /// the rows.
    pub fn check(&mut self, search: bool) {
        if !self.check_inputs() {
            return;
        }
        let degrees = match search {
            true => (1..=SEARCHED_DEGREES).collect(),
            false => vec![self.degree],
        };
        let check = Check {
            trainer: self.trainer(),
            task: self.task,
            degrees,
            loss: self.loss,
            x: self.x.clone(),
            y: self.y.clone(),
        };
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let _ = sender.send(check.run());
        });
        self.checking = Some((receiver, search));
        self.info(match search {
            true => format!("Trying the degrees from 1 to {SEARCHED_DEGREES}..."),
            false => format!("Testing {PARTS} times..."),
        });
    }

    /// Takes the result of the test with 5 parts, if it is finished.
    fn update_check(&mut self) {
        let Some((receiver, search)) = &self.checking else {
            return;
        };
        let search = *search;
        let result = match receiver.try_recv() {
            Ok(result) => result.map_err(|e| e.to_string()),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("the test stopped".to_string()),
        };
        self.checking = None;
        let scores = match result {
            Ok(scores) => scores,
            Err(e) => return self.error(format!("Cannot test: {e}")),
        };
        let best = if search { best_degree(&scores) } else { None };
        self.checked = Some(Checked {
            scores,
            best,
            task: self.task,
            loss: self.loss,
        });
        match best {
            Some(degree) => {
                self.degree = degree;
                self.train();
            }
            None if search => self.error("No degree gives a score".to_string()),
            None => self.info(format!("Tested {PARTS} times, each time on other rows")),
        }
    }

    /// Takes the result of the training, if it is finished.
    pub fn update(&mut self) {
        self.update_check();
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
            Ok(outcome) => {
                self.forget_model();
                let text = match &outcome.split {
                    Some(split) => format!(
                        "Trained on {} rows, and tested on {} other rows",
                        split.train_x.len(),
                        split.test_x.len()
                    ),
                    None => format!("Trained on {} rows", self.x.len()),
                };
                self.model = Some(outcome.model);
                self.losses = Some(outcome.losses);
                self.split = outcome.split;
                self.moments = outcome.moments;
                self.info(text);
            }
            Err(e) => self.error(format!("Cannot train: {e}")),
        }
    }

    /// Goes back to an untrained model.
    pub fn reset(&mut self) {
        self.forget_model();
        self.forget_checks();
        self.tab = Tab::Model;
        self.info("The model is not trained".to_string());
    }

    /// The training data, and the new data if there was a test.
    pub fn parts(&self) -> Vec<Part<'_>> {
        match &self.split {
            Some(split) => vec![
                Part {
                    name: "Training data",
                    x: &split.train_x,
                    y: &split.train_y,
                },
                Part {
                    name: "New data",
                    x: &split.test_x,
                    y: &split.test_y,
                },
            ],
            None => vec![Part {
                name: "Data",
                x: &self.x,
                y: &self.y,
            }],
        }
    }

    /// The R² score or the share of correct answers, for each part of the data.
    pub fn scores(&self) -> Vec<Option<f64>> {
        let model = self.model.as_ref();
        let score = |part: Part| model?.score(part.x, part.y);
        self.parts().into_iter().map(score).collect()
    }

    /// The chosen loss or the log loss, for each part of the data.
    pub fn part_losses(&self) -> Vec<Option<f64>> {
        let model = self.model.as_ref();
        let loss = |part: Part| model?.loss(self.loss, part.x, part.y);
        self.parts().into_iter().map(loss).collect()
    }

    /// The results to show. They are only calculated again for another model or another
    /// loss, because this takes time with many rows.
    pub fn summary(&mut self) -> Summary {
        if let Some((version, loss, summary)) = &self.summary
            && (*version, *loss) == (self.model_version, self.loss)
        {
            return summary.clone();
        }
        let effects = self.effects().unwrap_or_default();
        let summary = Summary {
            scores: self.scores(),
            losses: self.part_losses(),
            verdict: self.verdict(),
            answers: self.model.as_ref().and_then(|model| self.answers(model)),
            effects: effects
                .into_iter()
                .map(|(n, e)| (n.to_string(), e))
                .collect(),
        };
        self.summary = Some((self.model_version, self.loss, summary.clone()));
        summary
    }

    /// How many rows are drawn on the graph, and how many there are, if not all of them
    /// are drawn.
    pub fn drawn_rows(&self) -> Option<(usize, usize)> {
        let parts = self.parts();
        let drawn = parts.iter().map(|part| part.drawn().count()).sum();
        let all = parts.iter().map(|part| part.y.len()).sum();
        (drawn < all).then_some((drawn, all))
    }

    /// What the test tells, if there was one.
    pub fn verdict(&self) -> Option<Verdict> {
        let split = self.split.as_ref()?;
        let [Some(train), Some(test)] = self.scores()[..] else {
            return None;
        };
        // Always giving the most common answer is not better than a guess.
        let guess = if self.yes_no() {
            let yes = split.train_y.iter().sum::<f64>() / split.train_y.len() as f64;
            yes.max(1.0 - yes)
        } else {
            0.0
        };
        Some(if train < guess + 0.3 * (1.0 - guess) {
            Verdict::TooSimple
        } else if train - test > 0.1 {
            Verdict::Overfitting
        } else {
            Verdict::Good
        })
    }

    /// A warning if the test is too small to trust it.
    pub fn small_test(&self) -> Option<String> {
        let rows = self.split.as_ref()?.test_x.len();
        (rows < ROWS_FOR_A_GOOD_TEST)
            .then(|| format!("Only {rows} rows in the test, so this can be luck."))
    }

    /// The right and wrong answers, on new data if there was a test.
    pub fn answers(&self, model: &Fitted) -> Option<ConfusionMatrix> {
        let part = self.parts().pop()?;
        model.answers(part.x, part.y)
    }

    /// The model at a moment of its training, from 0 (before) to 1 (the end), and the
    /// step. A loaded model has no steps.
    pub fn model_at(&self, time: f32) -> Option<(Option<usize>, Fitted)> {
        let model = self.model.as_ref()?;
        let last = self.moments.last().map(|moment| moment.step);
        if time >= 1.0 {
            return Some((last, model.clone()));
        }
        if self.moments.len() < 2 {
            let start = Fitted::untrained(model.task(), model.thetas().len());
            return Some((None, start.towards(model, f64::from(time))));
        }
        // The first steps change the most, so they get more time.
        let part = f64::from(time.max(0.0)).powf(1.7);
        let place = part * (self.moments.len() - 1) as f64;
        let index = place as usize;
        let (a, b) = (&self.moments[index], &self.moments[index + 1]);
        Some((Some(a.step), a.model.towards(&b.model, place.fract())))
    }

    /// The first input of each row.
    pub fn first_input(&self) -> Vec<f64> {
        self.x.iter().map(|row| row[0]).collect()
    }

    /// The line or the curve of a model, if it has one input.
    pub fn curve(&self, model: &Fitted) -> Option<Vec<[f64; 2]>> {
        if self.x_columns.len() != 1 {
            return None;
        }
        let (min, max) = limits(&self.first_input())?;
        let pieces = match model.task() {
            Task::Number => 1,
            Task::Curve | Task::YesNo => CURVE_PIECES,
        };
        let x = (0..=pieces).map(|i| min + (max - min) * f64::from(i) / f64::from(pieces));
        let rows: Vec<Vec<f64>> = x.map(|x| vec![x]).collect();
        let points = rows.iter().zip(model.values(rows.iter())?);
        Some(points.map(|(row, y)| [row[0], y]).collect())
    }

    /// theta0 and the other thetas, all 0 before training. A curve gives the number
    /// before each power of x, which is easier to read than its own thetas.
    pub fn theta_values(&self) -> Vec<f64> {
        match (&self.model, self.task) {
            (Some(Fitted::Polynomial(model)), _) => model.coefficients(),
            (Some(model), _) => [model.theta0()]
                .into_iter()
                .chain(model.thetas().iter().copied())
                .collect(),
            (None, Task::Curve) => vec![0.0; self.degree + 1],
            (None, _) => vec![0.0; self.x_columns.len() + 1],
        }
    }

    /// Whether the data in use is for yes and no.
    pub fn yes_no(&self) -> bool {
        self.task == Task::YesNo
    }

    pub fn has_several_inputs(&self) -> bool {
        self.x_columns.len() > 1
    }

    /// The point `[real y, estimated y]` of each row to draw.
    pub fn comparison(part: &Part, model: &Fitted) -> Option<Vec<[f64; 2]>> {
        let estimates = model.values(part.drawn().map(|(x, _)| x))?;
        let real = part.drawn().map(|(_, y)| y);
        Some(real.zip(estimates).map(|(y, e)| [y, e]).collect())
    }

    /// Both ends of the line where the estimate is equal to the real value.
    pub fn perfect_line(&self) -> Option<[[f64; 2]; 2]> {
        let (min, max) = limits(&self.y)?;
        Some([[min, min], [max, max]])
    }

    /// How much each input counts, the most important one first.
    pub fn effects(&self) -> Option<Vec<(&str, f64)>> {
        let part = &self.parts()[0];
        let effects = self.model.as_ref()?.effects(part.x)?;
        let names = self.x_columns.iter().map(String::as_str);
        let mut effects: Vec<_> = names.zip(effects).collect();
        effects.sort_by(|(_, a), (_, b)| b.abs().total_cmp(&a.abs()));
        Some(effects)
    }

    /// Whether there is something to see on a graph.
    pub fn has_graph(&self, tab: Tab) -> bool {
        match tab {
            Tab::Model => !self.has_several_inputs() || self.model.is_some(),
            Tab::Loss => self.losses.as_ref().is_some_and(|l| l.train.len() > 1),
            Tab::Inputs => self.has_several_inputs() && self.model.is_some(),
        }
    }

    /// The estimate for the numbers in the prediction fields, or `None` if one
    /// of them is not a number. Before training, the estimate is 0. For logistic
    /// regression, it is the probability of yes.
    pub fn prediction(&self) -> Option<f64> {
        if self.inputs.is_empty() {
            return None;
        }
        let x: Vec<f64> = self
            .inputs
            .iter()
            .map(|text| number(text))
            .collect::<Option<_>>()?;
        match &self.model {
            Some(model) => model.values([x].iter())?.pop(),
            None => Some(0.0),
        }
    }

    /// The prediction as a point on the graph, if the model is trained and has
    /// one input.
    pub fn predicted_point(&self) -> Option<[f64; 2]> {
        if self.model.is_none() || self.inputs.len() != 1 {
            return None;
        }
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
        match Fitted::load(path, self.task) {
            Ok(model) if model.inputs() != self.x_columns.len() => self.error(format!(
                "Cannot use {}: the number of inputs is {}, but you chose {}",
                path.display(),
                model.inputs(),
                self.x_columns.len()
            )),
            Ok(model) => {
                self.forget_model();
                self.tab = Tab::Model;
                self.model = Some(model);
                self.info(format!("Model loaded from {}", path.display()));
            }
            Err(e) => self.error(format!("Cannot load {}: {e}", path.display())),
        }
    }

    /// Saves the graph of the current tab as an image.
    pub fn export_plot(&mut self, path: &Path) {
        let result = match self.svg() {
            None => Err("there is no graph yet".to_string()),
            Some(Err(e)) => Err(e.to_string()),
            Some(Ok(svg)) => fs::write(path, svg).map_err(|e| e.to_string()),
        };
        match result {
            Ok(()) => self.info(format!("Graph exported to {}", path.display())),
            Err(e) => self.error(format!("Cannot export {}: {e}", path.display())),
        }
    }

    /// The graph of the current tab as an SVG image.
    fn svg(&self) -> Option<Result<String, Error>> {
        if !self.has_graph(self.tab) {
            return None;
        }
        let y = &self.y_column;
        let x = self.x_columns.join(", ");
        let model = self.model.as_ref();
        Some(match self.tab {
            Tab::Loss => {
                let losses = self.losses.as_ref()?;
                let name = match self.yes_no() {
                    true => "Log loss",
                    false => "Mean squared error",
                };
                let plot = Plot::new().title("Loss during training").y_label(name);
                match losses.test.is_empty() {
                    true => plot.loss_to_svg(&losses.train),
                    false => plot.test_loss_to_svg(losses),
                }
            }
            Tab::Inputs => {
                let (names, effects): (Vec<_>, Vec<_>) = self.effects()?.into_iter().unzip();
                Plot::new()
                    .title(format!("What counts for {y}"))
                    .effects_to_svg(&names, &effects)
            }
            Tab::Model if self.yes_no() && self.has_several_inputs() => {
                let part = self.parts().pop()?;
                let matrix = self.answers(model?)?;
                Ok(answers_svg(&matrix, &self.words, part.name))
            }
            Tab::Model if self.yes_no() => Plot::new()
                .title(format!("{y} by {x}"))
                .x_label(x)
                .y_label(format!("Probability of {}", self.words[1]))
                .logistic_to_svg(&self.x, &self.y, model.and_then(Fitted::as_logistic)),
            Tab::Model if self.task == Task::Curve => {
                let plot = Plot::new()
                    .title(format!("{y} by {x}"))
                    .x_label(x)
                    .y_label(y);
                match (model.and_then(Fitted::as_polynomial), &self.split) {
                    (Some(model), Some(split)) => {
                        plot.polynomial_test_to_svg(&first_columns(split), model)
                    }
                    (Some(model), None) => {
                        plot.polynomial_to_svg(&self.first_input(), &self.y, model)
                    }
                    (None, _) => plot.to_svg(&self.first_input(), &self.y, None),
                }
            }
            Tab::Model if self.has_several_inputs() => {
                let plot = Plot::new()
                    .title(format!("Estimated and real {y}"))
                    .x_label(format!("Real {y}"))
                    .y_label(format!("Estimated {y}"));
                match &self.split {
                    Some(split) => plot.multi_test_to_svg(split, model?.as_linear()?),
                    None => plot.multi_to_svg(&self.x, &self.y, model?.as_linear()?),
                }
            }
            Tab::Model => {
                let line = model.map(|model| ml_regression::Model {
                    theta0: model.theta0(),
                    theta1: model.thetas()[0],
                });
                Plot::new()
                    .title(format!("{y} by {x}"))
                    .x_label(x)
                    .y_label(y)
                    .to_svg(&self.first_input(), &self.y, line.as_ref())
            }
        })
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

/// A picture of the right and wrong answers: what is real on the left, and what the
/// model says above.
fn answers_svg(matrix: &ConfusionMatrix, [no, yes]: &[String; 2], part: &str) -> String {
    let safe = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let (no, yes) = (safe(no), safe(yes));
    let text = |x: i32, y: i32, size: i32, color: &str, text: &str| {
        format!(
            "<text x=\"{x}\" y=\"{y}\" font-size=\"{size}\" fill=\"{color}\" \
             text-anchor=\"middle\" font-family=\"sans-serif\">{text}</text>\n"
        )
    };
    let mut svg = String::from(
        "<svg width=\"640\" height=\"460\" viewBox=\"0 0 640 460\" \
         xmlns=\"http://www.w3.org/2000/svg\">\n\
         <rect width=\"640\" height=\"460\" fill=\"#FFFFFF\"/>\n",
    );
    svg += &text(
        320,
        40,
        24,
        "#191919",
        &format!("Right and wrong answers: {part}"),
    );
    let cells = [
        (0, 0, matrix.true_yes, "right", "#257DE0"),
        (1, 0, matrix.false_no, "wrong", "#C4511A"),
        (0, 1, matrix.false_yes, "wrong", "#C4511A"),
        (1, 1, matrix.true_no, "right", "#257DE0"),
    ];
    for (column, row, count, meaning, color) in cells {
        let (x, y) = (170 + column * 220, 110 + row * 160);
        svg += &format!(
            "<rect x=\"{x}\" y=\"{y}\" width=\"210\" height=\"150\" rx=\"10\" fill=\"{color}\"/>\n"
        );
        svg += &text(x + 105, y + 80, 40, "#FFFFFF", &count.to_string());
        svg += &text(x + 105, y + 110, 14, "#FFFFFF", meaning);
    }
    for (i, word) in (0..).zip([&yes, &no]) {
        svg += &text(
            275 + i * 220,
            98,
            14,
            "#666666",
            &format!("Model says {word}"),
        );
        svg += &text(88, 190 + i * 160, 14, "#666666", &format!("Really {word}"));
    }
    svg + "</svg>\n"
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

    /// A model for numbers.
    fn model(theta0: f64, thetas: &[f64]) -> Option<Fitted> {
        Some(Fitted::Linear(ml_regression::MultiModel {
            theta0,
            thetas: thetas.to_vec(),
        }))
    }

    fn line(state: &State) -> Option<Vec<[f64; 2]>> {
        state.curve(state.model.as_ref()?)
    }

    fn comparison(state: &State) -> Option<Vec<[f64; 2]>> {
        State::comparison(&state.parts()[0], state.model.as_ref()?)
    }

    fn train(state: &mut State) {
        state.train();
        wait(state);
    }

    /// Waits until the training or the test in the background is finished.
    fn wait(state: &mut State) {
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
        assert!((model.theta0() - 1.0).abs() < 1e-9 && (model.thetas()[0] - 2.0).abs() < 1e-9);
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
        assert_eq!((state.scores()[0], state.part_losses()[0]), (None, None));
        train(&mut state);
        assert!(state.scores()[0].unwrap() > 0.999_999);
        assert!(state.part_losses()[0].unwrap() < 1e-6);
    }

    #[test]
    fn the_line_goes_from_the_lowest_to_the_highest_x() {
        let mut state = with_data("x,y\n4,0\n1,0\n2,0\n");
        assert_eq!(line(&state), None);
        state.model = model(1.0, &[2.0]);
        assert_eq!(line(&state), Some(vec![[1.0, 3.0], [4.0, 9.0]]));
    }

    #[test]
    fn predicts_numbers_only() {
        let mut state = with_data(LINE);
        state.inputs[0] = " 10 ".to_string();
        assert_eq!(state.prediction(), Some(0.0));
        assert_eq!(state.predicted_point(), None);
        state.model = model(1.0, &[2.0]);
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

        let expected = model(1.5, &[-0.1]);
        state.model = expected.clone();
        state.save_model(&file.0);
        state.reset();
        state.load_model(&file.0);
        assert_eq!(state.model, expected.clone());

        // A model with another number of inputs cannot be used.
        fs::write(&file.0, "1,2,3").unwrap();
        for path in [Path::new("does-not-exist.csv"), &file.0] {
            state.load_model(path);
            assert!(state.message.is_error);
            assert_eq!(state.model, expected.clone());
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
        assert_eq!(comparison(&state), None);
        state.export_plot(&image.0);
        assert!(state.message.is_error);

        state.model = model(1.0, &[2.0, 4.0]);
        assert_eq!(comparison(&state), Some(vec![[10.0, 7.0], [20.0, 17.0]]));
        assert_eq!(state.perfect_line(), Some([[10.0, 10.0], [20.0, 20.0]]));
        // These only make sense with one input.
        assert_eq!((line(&state), state.predicted_point()), (None, None));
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
        assert!(state.scores()[0].unwrap() > 0.999_999);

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
        state.model = model(1.0, &[2.0]);
        assert_eq!(state.part_losses()[0], Some((5.0_f64 / 3.0).sqrt()));
        for (loss, expected) in [(Loss::L1, 3.0), (Loss::Mae, 1.0), (Loss::L2, 5.0)] {
            state.loss = loss;
            assert_eq!(state.part_losses()[0], Some(expected), "{loss}");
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

    const SHOP: &str = "visits,minutes,bought\n1,3,no\n2,12,no\n3,4,no\n3,15,Yes\n6,8,yes\n\
                        7,5,no\n8,10,yes\n9,2,yes\n";

    fn shop(inputs: usize) -> State {
        let mut state = State::empty();
        state.kind = ModelKind::Logistic;
        state.pasted = SHOP.to_string();
        state.use_pasted();
        state.selected[1] = inputs > 1;
        state.use_columns();
        state
    }

    #[test]
    fn answers_yes_or_no_from_text() {
        let mut state = shop(2);
        assert!(state.yes_no() && state.words == ["no", "Yes"]);
        assert_eq!(state.y, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
        assert_eq!(state.x_columns, ["visits", "minutes"]);
        train(&mut state);
        state.inputs = vec!["9".to_string(), "12".to_string()];
        let before = state.prediction().unwrap();
        assert!(before > 0.9);

        // The other word means yes: the probability turns around.
        state.show_columns();
        state.yes_index = 0;
        state.use_columns();
        assert!(state.model.is_none() && state.words == ["Yes", "no"]);
        train(&mut state);
        state.inputs = vec!["9".to_string(), "12".to_string()];
        assert!((state.prediction().unwrap() + before - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_answer_is_not_an_input() {
        let mut state = State::empty();
        state.kind = ModelKind::Logistic;
        state.pasted = "age,smoker,sick\n20,0,0\n30,1,1\n40,0,1\n50,1,0\n".to_string();
        state.use_pasted();
        state.use_columns();
        assert_eq!(state.x_columns, ["age", "smoker"]);
        assert_eq!(state.y_column, "sick");
        assert_eq!(state.words, ["no", "yes"]);
        // The same numbers for another model: the old one is forgotten.
        train(&mut state);
        state.kind = ModelKind::MultipleLinear;
        state.use_columns();
        assert!(state.model.is_none() && !state.yes_no());
    }

    #[test]
    fn explains_what_logistic_regression_needs() {
        let mut state = State::empty();
        state.pasted = "a,b\n1,5\n2,6\n3,7\n".to_string();
        state.use_pasted();
        state.kind = ModelKind::Logistic;
        assert!(state.columns_problem().unwrap().contains("2 different"));
        state.pasted = "a,b\n1,yes\n2,no\n3,no\n".to_string();
        state.use_pasted();
        assert_eq!(state.columns_problem(), None);
        state.selected[0] = false;
        assert!(state.columns_problem().unwrap().contains("at least 1"));
        for kind in [ModelKind::Linear, ModelKind::MultipleLinear] {
            state.kind = kind;
            assert!(state.columns_problem().unwrap().contains("only 1 column"));
        }
    }

    /// Rows with many inputs that are only noise, except the first one.
    fn noisy(rows: u32, inputs: u32) -> State {
        let noise = |i: u32| (f64::from(i) * 12.9898).sin() * 43758.5453 % 1.0;
        let mut state = State::empty();
        state.x = (0..rows)
            .map(|row| (0..inputs).map(|i| noise(row * 64 + i)).collect())
            .collect();
        let y = state.x.iter().enumerate();
        state.y = y
            .map(|(row, x)| 3.0 * x[0] + 0.8 * noise(row as u32 * 64 + 63))
            .collect();
        state.x_columns = (1..=inputs).map(|i| format!("input {i}")).collect();
        state
    }

    #[test]
    fn tells_if_the_model_is_good_on_new_data() {
        let mut state = noisy(400, 2);
        train(&mut state);
        assert_eq!((state.verdict(), state.scores().len()), (None, 1));

        state.test = true;
        train(&mut state);
        assert_eq!(state.verdict(), Some(Verdict::Good));
        assert_eq!((state.scores().len(), state.small_test()), (2, None));
        assert!(state.message.text.contains("320 rows, and tested on 80"));

        let mut state = noisy(24, 15);
        state.test = true;
        train(&mut state);
        assert_eq!(state.verdict(), Some(Verdict::Overfitting));
        assert!(state.small_test().unwrap().contains("5 rows"));

        // y has nothing to do with the inputs.
        let mut state = noisy(400, 2);
        state.y = (0..400).map(|row| f64::from(row % 2)).collect();
        state.test = true;
        train(&mut state);
        assert_eq!(state.verdict(), Some(Verdict::TooSimple));

        // With very few rows, all of them are for training.
        let mut state = with_data(LINE);
        state.test = true;
        train(&mut state);
        assert!(state.model.is_some() && state.split.is_none());
    }

    #[test]
    fn shows_the_model_during_the_training() {
        let mut state = shop(1);
        assert_eq!(state.model_at(0.5), None);
        train(&mut state);
        let (step, model) = state.model_at(0.0).unwrap();
        assert_eq!((step, model), (Some(0), Fitted::untrained(Task::YesNo, 1)));
        let (step, model) = state.model_at(1.0).unwrap();
        assert_eq!(Some(model.clone()), state.model);
        assert_eq!(step, state.losses.as_ref().map(|l| l.train.len() - 1));
        let curve = state.curve(&model).unwrap();
        assert!(curve.len() > 100 && curve.is_sorted_by(|a, b| a[1] < b[1]));
        for i in 0..=100 {
            assert!(state.model_at(i as f32 / 100.0).is_some());
        }

        // A loaded model has no steps, but it can still move.
        state.forget_model();
        state.model = Some(model);
        assert_eq!(state.model_at(0.5).unwrap().0, None);
    }

    #[test]
    fn exports_the_graph_of_each_tab() {
        let image = TempFile::new("tabs.svg", b"");
        for (inputs, test, tab, expected) in [
            (1, false, Tab::Model, "Probability of Yes"),
            (2, false, Tab::Model, "Right and wrong answers: Data"),
            (2, true, Tab::Model, "Right and wrong answers: New data"),
            (2, false, Tab::Loss, "Log loss"),
            (2, true, Tab::Loss, "New data"),
            (2, false, Tab::Inputs, "What counts for bought"),
        ] {
            let mut state = shop(inputs);
            assert!(!state.has_graph(Tab::Loss) && !state.has_graph(Tab::Inputs));
            state.test = test;
            train(&mut state);
            state.tab = tab;
            state.export_plot(&image.0);
            assert!(!state.message.is_error, "{}", state.message.text);
            let svg = fs::read_to_string(&image.0).unwrap();
            assert!(svg.contains(expected), "{expected}");
        }
    }

    #[test]
    fn a_model_for_yes_and_no_is_saved_and_loaded() {
        let file = TempFile::new("logistic.csv", b"");
        let mut state = shop(2);
        train(&mut state);
        let expected = state.model.clone();
        state.save_model(&file.0);
        state.reset();
        state.load_model(&file.0);
        assert_eq!(state.model, expected);
        assert!(!state.has_graph(Tab::Loss) && state.has_graph(Tab::Inputs));
        // It cannot be used to estimate a number.
        let mut numbers = noisy(10, 2);
        numbers.load_model(&file.0);
        assert!(numbers.message.is_error);
    }

    #[test]
    fn large_data_is_drawn_with_fewer_points() {
        let mut state = noisy(10_000, 2);
        state.test = true;
        train(&mut state);
        let (drawn, all) = state.drawn_rows().unwrap();
        assert!(all == 10_000 && drawn <= 2 * MOST_POINTS && drawn > MOST_POINTS);
        assert_eq!(noisy(50, 2).drawn_rows(), None);
    }

    #[test]
    fn the_summary_follows_the_model_and_the_loss() {
        let mut state = noisy(50, 2);
        assert_eq!(state.summary().scores, [None]);
        train(&mut state);
        let rmse = state.summary();
        assert!(rmse.scores[0].is_some() && rmse.effects.len() == 2);
        assert_eq!(rmse.effects[0].0, "input 1");
        state.loss = Loss::L2;
        assert_ne!(state.summary().losses, rmse.losses);
        state.reset();
        assert_eq!(state.summary().scores, [None]);
    }

    #[test]
    fn each_model_can_learn_from_its_example() {
        for (kind, inputs) in ModelKind::ALL.into_iter().zip([1, 3, 1, 2]) {
            let mut state = State::empty();
            state.kind = kind;
            state.pasted = "my own text".to_string();
            state.use_example();
            assert_eq!(state.pasted, "my own text");
            assert!(state.settings.recent.is_empty());
            assert_eq!(state.columns_problem(), None);
            state.use_columns();
            train(&mut state);
            assert!(state.model.is_some(), "{}", state.message.text);
            assert_eq!(state.x_columns.len(), inputs);
            // A perfect score would not show what a normal result looks like.
            let score = state.scores()[0].unwrap();
            assert!((0.6..0.9999).contains(&score), "{kind:?}: {score}");
        }
    }

    #[test]
    fn the_settings_go_back_to_the_same_screen() {
        let mut state = with_data(LINE);
        train(&mut state);
        state.show_settings();
        assert_eq!(state.screen, Screen::Settings);
        state.close_settings();
        assert!(state.screen == Screen::Work && state.model.is_some());
    }

    #[test]
    fn trains_a_curve() {
        let mut state = with_data("speed,fuel\n30,7.1\n50,5.6\n70,5.2\n90,5.9\n110,7.3\n130,9.4\n");
        state.kind = ModelKind::Polynomial;
        state.use_columns();
        assert_eq!(state.task, Task::Curve);
        assert_eq!(state.theta_values(), [0.0; 3]);
        train(&mut state);
        assert!(!state.message.is_error, "{}", state.message.text);
        let values = state.theta_values();
        assert_eq!(values.len(), 3);
        // The fuel use goes down, then up again.
        assert!(values[1] < 0.0 && values[2] > 0.0, "{values:?}");
        assert!(state.scores()[0].unwrap() > 0.95);
        let curve = state.curve(state.model.as_ref().unwrap()).unwrap();
        assert_eq!(curve.len() as u32, CURVE_PIECES + 1);
        assert!(state.svg().unwrap().unwrap().contains("<svg"));

        // A curve is a different model than a line, on the same data.
        state.kind = ModelKind::Linear;
        state.use_columns();
        assert!(state.model.is_none() && state.task == Task::Number);
    }

    #[test]
    fn saves_and_loads_a_curve() {
        let file = TempFile::new("curve.csv", b"");
        let mut state = with_data(LINE);
        state.kind = ModelKind::Polynomial;
        state.use_columns();
        state.degree = 2;
        train(&mut state);
        let model = state.model.clone();
        state.save_model(&file.0);
        state.reset();
        state.load_model(&file.0);
        assert!(!state.message.is_error, "{}", state.message.text);
        assert_eq!(state.model, model);

        // A line cannot read a curve.
        state.kind = ModelKind::Linear;
        state.use_columns();
        state.load_model(&file.0);
        assert!(state.message.is_error && state.model.is_none());
    }

    #[test]
    fn says_which_degrees_are_possible() {
        let mut state = with_data("x,y\n1,2\n2,3\n3,5\n");
        state.kind = ModelKind::Polynomial;
        state.use_columns();
        state.degree = 5;
        train(&mut state);
        assert!(state.message.is_error && state.message.text.contains("from 1 to 2"));
    }

    /// Twelve speeds and the fuel use of a car.
    const FUEL: &str = "speed,fuel\n30,7.1\n40,6.3\n50,5.6\n60,5.3\n70,5.2\n80,5.4\n\
                        90,5.9\n100,6.4\n110,7.3\n120,8.2\n130,9.4\n140,10.6\n";

    #[test]
    fn tests_5_times() {
        let mut state = with_data(FUEL);
        assert!(state.can_check());
        state.check(false);
        wait(&mut state);
        assert!(!state.message.is_error, "{}", state.message.text);
        let checked = state.checked.clone().unwrap();
        assert_eq!((checked.scores.len(), checked.best), (1, None));
        assert_eq!(checked.scores[0].1.values.len(), PARTS);
        assert_eq!(checked.loss, Loss::Rmse);
        assert!(state.model.is_none());
        let line = checked.scores[0].1.mean();

        // A curve is much better for this data.
        state.kind = ModelKind::Polynomial;
        state.use_columns();
        state.check(false);
        wait(&mut state);
        let curve = state.checked.clone().unwrap().scores[0].1.mean();
        assert!(curve < line / 2.0, "{curve} {line}");

        state.reset();
        assert!(state.checked.is_none());
        assert!(!with_data(LINE).can_check());
    }

    #[test]
    fn finds_the_best_degree_and_trains_it() {
        let mut state = with_data(FUEL);
        state.kind = ModelKind::Polynomial;
        state.use_columns();
        state.degree = 7;
        state.check(true);
        wait(&mut state);
        assert!(!state.message.is_error, "{}", state.message.text);
        let checked = state.checked.clone().unwrap();
        assert!(checked.scores.len() > 2);
        assert_eq!(Some(state.degree), checked.best);
        assert!((2..=4).contains(&state.degree), "{checked:?}");
        // Then the best degree learns from all the rows.
        assert_eq!(state.model.as_ref().unwrap().thetas().len(), state.degree);
        assert!(state.message.text.contains("Trained on 12 rows"));

        // Other data needs another test.
        state.load("x,y\n1,2\n2,3\n3,5\n4,4\n", "other");
        state.use_columns();
        assert!(state.checked.is_none());
    }

    #[test]
    fn tests_yes_or_no_with_both_answers_in_each_part() {
        let mut state = with_data(
            "visits,bought\n1,no\n2,no\n3,no\n4,no\n5,no\n6,yes\n\
                                   7,no\n8,yes\n9,yes\n10,yes\n11,yes\n12,yes\n",
        );
        state.kind = ModelKind::Logistic;
        state.use_columns();
        state.check(false);
        wait(&mut state);
        assert!(!state.message.is_error, "{}", state.message.text);
        let checked = state.checked.unwrap();
        assert_eq!(checked.task, Task::YesNo);
        assert!(checked.scores[0].1.mean() > 0.6);
    }
}
