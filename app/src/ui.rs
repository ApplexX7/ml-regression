//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::graphs::{Graphs, cut, number};
use crate::kind::Task;
use crate::settings::Settings;
use crate::splash::Splash;
use crate::state::{self, HIGHEST_DEGREE, Screen, State, Summary, THETA_FILE, Verdict};
use crate::{columns, dialogs, groups, home, preferences, screenshot, settings, start, theme};
use eframe::egui::{
    self, Align, Align2, Button, CentralPanel, ColorImage, ComboBox, Context, DragValue, Grid,
    Label, Layout, Panel, RichText, ScrollArea, Slider, TextEdit, Ui, Window,
};
use ml_regression::Loss;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;

const HELP: [(&str, &str); 14] = [
    (
        "What is this?",
        "This app learns from your data, then makes predictions. Linear regression predicts a \
         number, such as a price, from one value. Multiple linear regression uses several values. \
         Polynomial regression draws a curve through one value. Logistic regression answers yes \
         or no, with a probability. Multi-class logistic regression chooses one group out of \
         several, such as the kind of a flower.",
    ),
    (
        "1. Choose a model and your data",
        "Choose a model on the home screen, then a file, or paste your data. The first line can \
         contain the names of the columns. Write decimals with a point: 1234.5",
    ),
    (
        "2. Choose the columns",
        "X is the number you know, and Y is what you want to predict. With several inputs, check \
         all the numbers you know. For logistic regression, Y needs exactly 2 different answers, \
         such as yes and no, or 1 and 0. Choose the one that means yes. For multi-class \
         logistic regression, Y needs 3 to 20 different answers, such as the kinds of a flower.",
    ),
    (
        "3. Train",
        "Press Train to learn from your data. If training fails, try a smaller learning rate. \
         Reset forgets the result.",
    ),
    (
        "4. Check the result",
        "R² tells how good the estimates are: 1 is perfect, 0 is no better than always answering \
         the average. For logistic regression, the accuracy is the share of right answers. The \
         loss measures the errors: lower is better, and 0 is perfect.",
    ),
    (
        "Is the model good on new data?",
        "A model can learn your rows by heart, and then be bad on new ones. This is called \
         overfitting. Check Test on new data: the app keeps 20% of the rows, trains without them, \
         and compares both scores. Uncheck it at the end to learn from all the rows.",
    ),
    (
        "Test 5 times",
        "One test on new data can be lucky. Test 5 times cuts the rows into 5 parts, and trains \
         5 times: each time without one part, then checks the model on it. You see the mean \
         score, and how much it changes from part to part. This is called cross-validation. For \
         a curve, Find the best degree does this for each degree from 1 to 10.",
    ),
    (
        "Regularization",
        "It keeps the model simple, which helps if you have few rows and many inputs. 0 turns it \
         off. Try 0.01, 0.1 and 1 with Test on new data, and keep the best one.",
    ),
    (
        "Degree of the curve",
        "Polynomial regression draws a curve. A degree of 1 is a straight line, 2 bends once, 3 \
         bends twice. A high degree follows your rows closely, and often their noise too. Try \
         several degrees with Test on new data, and keep the best one.",
    ),
    (
        "Which loss?",
        "RMSE is a good choice: it is in the unit of Y, and large errors count more. Choose MAE \
         if a few extreme values should not count too much. MSE is what training lowers. L1 and \
         L2 are totals, so they grow with the number of rows. The loss only measures the result: \
         it does not change the line.",
    ),
    (
        "5. Predict",
        "Type what you know to get the estimated Y, or the answer and its probability. Estimates \
         far away from your data are less reliable.",
    ),
    (
        "The graphs",
        "Model shows the line or the curve, the estimates next to the real values, or the right \
         and wrong answers. Loss shows how the errors went down during the training: if the line \
         of new data goes up again, the model is overfitting. Inputs shows how much each input \
         counts. Play again repeats the animation.",
    ),
    (
        "Settings",
        "Your name, light or dark, the animations, and whether the last files are remembered.",
    ),
    (
        "What is remembered",
        "Your settings, the last model, the last folder and the list of recent files, on this \
         computer only. Pasted data is copied too. Turn this off in the settings.",
    ),
];

pub struct App {
    state: State,
    /// The settings as they are in the file.
    saved_settings: Settings,
    settings_folder: Option<PathBuf>,
    help_is_open: bool,
    splash: Splash,
    graphs: Graphs,
    /// Receives the picture of the window, after a click on Screenshot.
    screenshot: Option<Receiver<Arc<ColorImage>>>,
}

impl App {
    pub fn new(ctx: &Context) -> Self {
        let settings_folder = settings::folder();
        let settings = settings_folder
            .as_deref()
            .map(Settings::load)
            .unwrap_or_default();
        ctx.set_theme(settings.theme);
        Self {
            state: State::new(settings.clone(), settings_folder.as_deref()),
            splash: Splash::new(settings.animations),
            graphs: Graphs::default(),
            saved_settings: settings,
            settings_folder,
            help_is_open: false,
            screenshot: None,
        }
    }

    /// Saves the settings when they change. The app also works if that fails,
    /// so there is no message.
    fn save_settings(&mut self) {
        if self.state.settings != self.saved_settings {
            self.saved_settings = self.state.settings.clone();
            if let Some(folder) = &self.settings_folder {
                let _ = self.saved_settings.save(folder);
            }
        }
    }

    fn top_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            theme::brand(ui);
            ui.add_space(8.0);
            let screen = self.state.screen;
            if screen != Screen::Home && ui.button("Home").clicked() {
                self.state.show_home();
            }
            if matches!(screen, Screen::Columns | Screen::Work) && ui.button("New data").clicked() {
                self.state.show_start();
            }
            if screen == Screen::Work && ui.button("Columns").clicked() {
                self.state.show_columns();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Help").clicked() {
                    self.help_is_open = !self.help_is_open;
                }
                if self.state.screen != Screen::Settings && ui.button("Settings").clicked() {
                    self.state.show_settings();
                }
                if ui.button("Screenshot").clicked() {
                    self.screenshot = Some(screenshot::take(ui.ctx()));
                }
                if self.state.screen == Screen::Work {
                    let State {
                        source,
                        x_columns,
                        y_column,
                        ..
                    } = &self.state;
                    let text = format!("{source}: {y_column} by {}", x_columns.join(", "));
                    // It uses the space that the buttons leave.
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.add(Label::new(text).truncate());
                    });
                }
            });
        });
    }

    /// Saves the picture of the window, if there is a new one.
    fn save_screenshot(&mut self) {
        let Some(Ok(picture)) = self.screenshot.as_ref().map(Receiver::try_recv) else {
            return;
        };
        self.screenshot = None;
        let Some(path) = dialogs::save(&self.state.folder.path, screenshot::FILE, "Picture") else {
            return;
        };
        match screenshot::save(&picture, &path) {
            Ok(()) => self
                .state
                .info(format!("Screenshot saved to {}", path.display())),
            Err(e) => self
                .state
                .error(format!("Cannot save {}: {e}", path.display())),
        }
    }

    fn message_bar(&self, ui: &mut Ui) {
        let message = &self.state.message;
        if message.is_error {
            ui.colored_label(ui.visuals().error_fg_color, &message.text);
        } else {
            ui.label(&message.text);
        }
    }

    fn training(&mut self, ui: &mut Ui) {
        let state = &mut self.state;
        Grid::new("training").num_columns(2).show(ui, |ui| {
            ui.label("Learning rate");
            ui.horizontal(|ui| {
                if state.task.chooses_rate() {
                    ui.checkbox(&mut state.automatic_rate, "Automatic");
                }
                if !(state.task.chooses_rate() && state.automatic_rate) {
                    ui.add(
                        DragValue::new(&mut state.learning_rate)
                            .speed(0.01)
                            .range(0.0..=10.0)
                            .max_decimals(6),
                    );
                }
            });
            ui.end_row();
            if state.task == Task::Curve {
                ui.label("Degree");
                ui.add(Slider::new(&mut state.degree, 1..=HIGHEST_DEGREE))
                    .on_hover_text(
                        "How much the curve can bend: 1 is a straight line, 2 bends once.",
                    );
                ui.end_row();
            }
            ui.label("Iterations");
            ui.add(
                DragValue::new(&mut state.iterations)
                    .speed(100.0)
                    .range(1..=10_000_000),
            );
            ui.end_row();
            ui.label("Regularization");
            ui.add(
                DragValue::new(&mut state.regularization)
                    .speed(0.01)
                    .range(0.0..=1000.0)
                    .max_decimals(6),
            )
            .on_hover_text("Keeps the model simple, against overfitting. 0 turns it off.");
            ui.end_row();
        });
        let can_test = state.can_test();
        ui.add_enabled_ui(can_test, |ui| {
            ui.checkbox(&mut state.test, "Test on new data")
                .on_hover_text(
                    "Keeps 20% of the rows, trains without them, then checks if the model is also \
                     good on them.",
                )
                .on_disabled_hover_text("This needs at least 5 rows");
        });

        ui.horizontal(|ui| {
            let can_train = !self.state.x.is_empty() && !self.state.is_training();
            if theme::main_button(ui, can_train, "Train") {
                self.state.train();
            }
            let can_reset = self.state.model.is_some() || self.state.is_training();
            if ui.add_enabled(can_reset, Button::new("Reset")).clicked() {
                self.state.reset();
            }
            if self.state.is_training() {
                ui.spinner();
            }
        });
        self.tests(ui);
    }

    /// The tests with 5 parts: a score that does not depend on one lucky test.
    fn tests(&mut self, ui: &mut Ui) {
        let state = &mut self.state;
        let enabled = state.can_check() && !state.is_training();
        ui.horizontal(|ui| {
            let test = ui
                .add_enabled(enabled, Button::new("Test 5 times"))
                .on_hover_text(
                    "Cuts the rows into 5 parts, then trains 5 times: each time without one \
                     part, and checks the model on it.",
                )
                .on_disabled_hover_text("This needs at least 10 rows");
            if test.clicked() {
                state.check(false);
            }
            if state.task == Task::Curve {
                let search = ui
                    .add_enabled(enabled, Button::new("Find the best degree"))
                    .on_hover_text(
                        "Tests the degrees from 1 to 10 in 5 parts each, chooses the simplest \
                         one that is almost the best, and trains it with all the rows.",
                    )
                    .on_disabled_hover_text("This needs at least 10 rows");
                if search.clicked() {
                    state.check(true);
                }
            }
        });
        let Some(checked) = &state.checked else {
            return;
        };
        let score = |scores: &ml_regression::Scores| match checked.task {
            Task::YesNo | Task::Groups => format!(
                "{:.1}% ± {:.1}%",
                scores.mean() * 100.0,
                scores.deviation() * 100.0
            ),
            Task::Number | Task::Curve => {
                format!(
                    "{} ± {}",
                    rounded(scores.mean()),
                    rounded(scores.deviation())
                )
            }
        };
        let name = match checked.task {
            Task::YesNo | Task::Groups => "Accuracy".to_string(),
            Task::Number | Task::Curve => checked.loss.to_string(),
        };
        match (&checked.scores[..], checked.best) {
            ([(_, scores)], None) => {
                ui.label(format!("On new data, 5 times: {name} {}", score(scores)));
            }
            (all, best) => {
                ui.label(format!("{name} on new data, 5 times:"));
                Grid::new("degrees").num_columns(2).show(ui, |ui| {
                    for (degree, scores) in all {
                        let text = format!("Degree {degree}");
                        match Some(*degree) == best {
                            true => ui.strong(format!("{text}, chosen")),
                            false => ui.label(text),
                        };
                        ui.monospace(score(scores));
                        ui.end_row();
                    }
                });
            }
        }
        let better = match checked.task {
            Task::YesNo | Task::Groups => "Higher is better",
            Task::Number | Task::Curve => "Lower is better",
        };
        ui.weak(format!(
            "{better}. The ± tells how much it changes from part to part."
        ));
    }

    fn result(&mut self, ui: &mut Ui) {
        let summary = self.state.summary();
        let state = &self.state;
        let score = if state.task.classifies() {
            "Accuracy"
        } else {
            "R² score"
        };
        let scores = &summary.scores;
        let logistic = state.task.classifies();
        let optional = |value: Option<f64>| value.map_or("-".to_string(), number);
        let percent = |value: Option<f64>| match value {
            Some(value) if logistic => format!("{:.1}%", value * 100.0),
            value => optional(value),
        };
        Grid::new("result").num_columns(3).show(ui, |ui| {
            if scores.len() > 1 {
                ui.label("");
                ui.weak("Training");
                ui.weak("New data");
                ui.end_row();
            }
            ui.label(score);
            for &value in scores {
                ui.monospace(percent(value));
            }
            ui.end_row();
            if logistic {
                ui.label("Log loss");
                for &value in &summary.losses {
                    ui.monospace(optional(value));
                }
                ui.end_row();
            }
        });
        match state.task {
            Task::YesNo => self.mistakes(ui, &summary),
            Task::Groups => {}
            Task::Number | Task::Curve => self.loss(ui, &summary),
        }
        self.verdict(ui, &summary);

        ui.add_space(4.0);
        let state = &self.state;
        if state.task == Task::Groups {
            return groups::thetas(ui, state);
        }
        Grid::new("thetas").num_columns(2).show(ui, |ui| {
            for (i, theta) in state.theta_values().into_iter().enumerate() {
                let name = match (i, state.task) {
                    (0, _) => "theta0".to_string(),
                    // The number before x, x^2, x^3...
                    (1, Task::Curve) => format!("theta1 ({})", short(&state.x_columns[0])),
                    (i, Task::Curve) => format!("theta{i} ({}^{i})", short(&state.x_columns[0])),
                    (i, _) => format!("theta{i} ({})", short(&state.x_columns[i - 1])),
                };
                ui.label(name);
                ui.monospace(number(theta));
                ui.end_row();
            }
        });
    }

    /// The two kinds of mistakes of a logistic regression.
    fn mistakes(&self, ui: &mut Ui, summary: &Summary) {
        let state = &self.state;
        let Some(matrix) = summary.answers else {
            return;
        };
        let yes = cut(&state.words[1], 12);
        let on = match state.split {
            Some(_) => "On new data: ",
            None => "",
        };
        ui.label(format!(
            "{on}{} wrong {yes}, {} missed {yes}",
            matrix.false_yes, matrix.false_no
        ));
    }

    /// Whether the model is good on new data, in simple words.
    fn verdict(&self, ui: &mut Ui, summary: &Summary) {
        let state = &self.state;
        if state.model.is_none() {
            return;
        }
        if let Some(verdict) = summary.verdict {
            let color = match verdict {
                Verdict::Good => theme::strong_color(ui),
                _ => ui.visuals().error_fg_color,
            };
            ui.label(RichText::new(verdict.text()).strong().color(color));
        }
        if let Some(warning) = state.small_test() {
            ui.weak(warning);
        }
        if state.split.is_none() && state.can_test() {
            ui.weak("Is it also good on rows it has never seen? Check Test on new data.");
        }
    }

    /// A menu to choose the loss, with its value and what it means.
    fn loss(&mut self, ui: &mut Ui, summary: &Summary) {
        let values = &summary.losses;
        let chosen = &mut self.state.loss;
        ui.horizontal(|ui| {
            ui.label("Loss");
            ComboBox::from_id_salt("loss")
                .width(84.0)
                .selected_text(chosen.to_string())
                .show_ui(ui, |ui| {
                    for &loss in Loss::ALL {
                        let text = format!("{loss}: {}", loss_name(loss));
                        ui.selectable_value(chosen, loss, text);
                    }
                });
            if let [value] = values[..] {
                ui.monospace(value.map_or("-".to_string(), number));
            }
        });
        if let [train, test] = values[..] {
            let text = |value: Option<f64>| value.map_or("-".to_string(), number);
            Grid::new("losses").num_columns(2).show(ui, |ui| {
                for (name, value) in [("Training", train), ("New data", test)] {
                    ui.weak(name);
                    ui.monospace(text(value));
                    ui.end_row();
                }
            });
        }
        ui.label(RichText::new(loss_meaning(*chosen)).weak());
    }

    fn prediction(&mut self, ui: &mut Ui) {
        let State {
            x_columns, inputs, ..
        } = &mut self.state;
        Grid::new("prediction").num_columns(2).show(ui, |ui| {
            for (column, input) in x_columns.iter().zip(inputs) {
                ui.label(short(column));
                ui.add(TextEdit::singleline(input).desired_width(110.0));
                ui.end_row();
            }
        });

        let state = &self.state;
        let is_empty = |text: &String| text.trim().is_empty();
        let wrong = state
            .x_columns
            .iter()
            .zip(&state.inputs)
            .find(|(_, text)| !is_empty(text) && state::number(text).is_none());
        if let Some((column, _)) = wrong {
            let text = format!("{} is not a number", short(column));
            ui.colored_label(ui.visuals().error_fg_color, text);
        } else if state.inputs.iter().any(is_empty) {
            ui.label("Type a value in each field");
        } else if state.task.classifies() && state.model.is_none() {
            ui.label("Train the model to get an answer");
        } else if state.task == Task::Groups {
            groups::prediction(ui, state);
        } else if let Some(y) = state.prediction() {
            let name = short(&state.y_column);
            let [no, yes] = &state.words;
            let text = match (state.yes_no(), y >= 0.5) {
                (false, _) => format!("{name} = {}", number(y)),
                (true, true) => format!("{name}: {}", cut(yes, 14)),
                (true, false) => format!("{name}: {}", cut(no, 14)),
            };
            ui.label(RichText::new(text).strong().size(18.0));
            if state.yes_no() {
                ui.label(format!("Chance of {}: {}", cut(yes, 14), chance(y)));
            }
            if state.model.is_none() {
                ui.label("Train the model to get a real estimate");
            }
        }
    }

    fn files(&mut self, ui: &mut Ui) {
        let folder = self.state.folder.path.clone();
        ui.horizontal(|ui| {
            let trained = self.state.model.is_some();
            if ui.add_enabled(trained, Button::new("Save model")).clicked()
                && let Some(path) = dialogs::save(&folder, THETA_FILE, "Model")
            {
                self.state.save_model(&path);
            }
            if ui.button("Load model").clicked()
                && let Some(path) = dialogs::open_model(&folder, THETA_FILE)
            {
                self.state.load_model(&path);
            }
        });
    }

    /// The screen to train, predict and see the graph.
    fn work(&mut self, ui: &mut Ui) {
        Panel::left("controls")
            .resizable(false)
            .exact_size(290.0)
            .show(ui, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    theme::card(ui, "Training", |ui| self.training(ui));
                    theme::card(ui, "Result", |ui| self.result(ui));
                    theme::card(ui, "Prediction", |ui| self.prediction(ui));
                    theme::card(ui, "Files", |ui| self.files(ui));
                });
            });
        CentralPanel::default().show(ui, |ui| {
            self.graphs.show(ui, &mut self.state);
        });
    }

    /// The window that explains the app.
    fn help(&mut self, ui: &mut Ui) {
        // Leaves room for the title and the bars of the app.
        let max_height = ui.ctx().content_rect().height() - 120.0;
        Window::new("Help")
            .open(&mut self.help_is_open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ScrollArea::vertical()
                    .max_height(max_height)
                    .show(ui, |ui| {
                        for (title, text) in HELP {
                            ui.strong(title);
                            ui.label(text);
                            ui.add_space(8.0);
                        }
                        ui.strong("Good to know");
                        ui.label(
                            "Drag the graph to move it, hold Ctrl and scroll to zoom, double-click to see \
                             everything. Screenshot saves a picture of the window.",
                        );
                        ui.add_space(8.0);
                        ui.weak(concat!("ML Regression ", env!("CARGO_PKG_VERSION")));
                    });
            });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.state.update();
        self.save_screenshot();
        self.save_settings();
        if self.state.is_training() {
            // Look again soon, even if the user does nothing.
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        if !self.splash.show(ui) {
            return;
        }
        Panel::top("top").show(ui, |ui| self.top_bar(ui));
        Panel::bottom("message").show(ui, |ui| self.message_bar(ui));
        match self.state.screen {
            Screen::Home => {
                CentralPanel::default().show(ui, |ui| home::show(ui, &mut self.state));
            }
            Screen::Start => {
                CentralPanel::default().show(ui, |ui| start::show(ui, &mut self.state));
            }
            Screen::Columns => {
                CentralPanel::default().show(ui, |ui| columns::show(ui, &mut self.state));
            }
            Screen::Work => self.work(ui),
            Screen::Settings => {
                CentralPanel::default().show(ui, |ui| preferences::show(ui, &mut self.state));
            }
        }
        self.help(ui);
    }
}

fn loss_name(loss: Loss) -> &'static str {
    match loss {
        Loss::L1 => "sum of the errors",
        Loss::Mae => "average error",
        Loss::L2 => "sum of the squared errors",
        Loss::Mse => "average squared error",
        Loss::Rmse => "square root of the MSE",
        _ => "",
    }
}

/// What the number means, for people who do not know the losses.
fn loss_meaning(loss: Loss) -> &'static str {
    match loss {
        Loss::L1 => "All the errors added together, in the unit of Y.",
        Loss::Mae => "The average error, in the unit of Y.",
        Loss::L2 => "All the squared errors added together. Large errors count much more.",
        Loss::Mse => "The average squared error. Large errors count much more.",
        Loss::Rmse => "A typical error, in the unit of Y. Large errors count more.",
        _ => "",
    }
}

/// A column name that fits in the panel.
/// A number with 3 significant digits, such as 0.0805 or 1.47: a score that changes
/// from part to part has no more meaningful digits.
fn rounded(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return number(value);
    }
    let decimals = (2.0 - value.abs().log10().floor()).max(0.0) as usize;
    format!("{value:.decimals$}")
}

fn short(name: &str) -> String {
    cut(name, 14)
}

/// A probability. The model is never completely sure, so it does not say 0% or 100%.
fn chance(probability: f64) -> String {
    match probability * 100.0 {
        percent if percent < 0.1 => "less than 0.1%".to_string(),
        percent if percent > 99.9 => "more than 99.9%".to_string(),
        percent => format!("{percent:.1}%"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_loss_is_explained() {
        for &loss in Loss::ALL {
            assert!(
                !loss_name(loss).is_empty() && !loss_meaning(loss).is_empty(),
                "{loss}"
            );
        }
    }

    #[test]
    fn the_model_is_never_completely_sure() {
        assert_eq!(chance(0.873), "87.3%");
        assert_eq!(chance(0.0), "less than 0.1%");
        assert_eq!(chance(0.99999), "more than 99.9%");
    }

    #[test]
    fn rounds_to_3_digits() {
        assert_eq!(rounded(0.0805446), "0.0805");
        assert_eq!(rounded(1.4739), "1.47");
        assert_eq!(rounded(2.59792), "2.60");
        assert_eq!(rounded(1234.6), "1235");
        assert_eq!(rounded(-0.4316), "-0.432");
        assert_eq!(rounded(0.0), "0");
    }
}
