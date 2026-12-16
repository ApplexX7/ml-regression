//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::settings::Settings;
use crate::splash::Splash;
use crate::state::{self, PLOT_FILE, Screen, State, THETA_FILE};
use crate::{columns, dialogs, home, screenshot, settings, start, theme};
use eframe::egui::{
    self, Align, Align2, Button, CentralPanel, Color32, ColorImage, ComboBox, Context, DragValue,
    Grid, Layout, Panel, RichText, ScrollArea, TextEdit, ThemePreference, Ui, Window,
};
use egui_plot::{Corner, GridInput, GridMark, Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use ml_regression::Loss;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;

const HELP: [(&str, &str); 9] = [
    (
        "What is this?",
        "This app learns how one number depends on others, such as a price on a size, then \
         makes predictions. This is called linear regression. Linear \
         regression uses one value, and multiple linear regression uses several.",
    ),
    (
        "1. Choose a model and your data",
        "Choose a model on the home screen, then a file, or paste your data. You need at least 2 columns of numbers and \
         2 rows. The first line can contain the names of the columns. Write decimals with \
         a point: 1234.5",
    ),
    (
        "2. Choose the columns",
        "X is the number you know. With multiple linear regression, check all the numbers \
         you know. Y is the number to predict. You can change the names.",
    ),
    (
        "3. Train",
        "Press Train to learn from your data. If training fails, try a smaller learning rate. \
         Reset forgets the result.",
    ),
    (
        "4. Check the result",
        "R² tells how good the estimates are: 1 is perfect, 0 is no better than always answering \
         the average. The loss measures the errors: lower is better, and 0 is perfect.",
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
        "Type what you know to get the estimated Y. Estimates far away from your data are \
         less reliable.",
    ),
    (
        "The graph",
        "With one input: your data and the line. With several inputs: the estimates and the \
         real values. The closer the points are to the line, the better.",
    ),
    (
        "What is remembered",
        "The theme, the last model, the last folder and the list of recent files, on this \
         computer only. Pasted data is copied too. Turn this off with Remember, in the list of \
         recent files.",
    ),
];

pub struct App {
    state: State,
    /// The settings as they are in the file.
    saved_settings: Settings,
    settings_folder: Option<PathBuf>,
    help_is_open: bool,
    splash: Splash,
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
            saved_settings: settings,
            settings_folder,
            help_is_open: false,
            splash: Splash::default(),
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
            if self.state.screen == Screen::Work {
                if ui.button("Columns").clicked() {
                    self.state.show_columns();
                }
                let State {
                    source,
                    x_columns,
                    y_column,
                    ..
                } = &self.state;
                ui.label(format!("{source}: {y_column} by {}", x_columns.join(", ")));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Help").clicked() {
                    self.help_is_open = !self.help_is_open;
                }
                ui.menu_button("Theme", |ui| {
                    let chosen = &mut self.state.settings.theme;
                    for (theme, name) in [
                        (ThemePreference::System, "Same as the computer"),
                        (ThemePreference::Light, "Light"),
                        (ThemePreference::Dark, "Dark"),
                    ] {
                        if ui.selectable_value(chosen, theme, name).clicked() {
                            ui.ctx().set_theme(theme);
                            ui.close();
                        }
                    }
                });
                if ui.button("Screenshot").clicked() {
                    self.screenshot = Some(screenshot::take(ui.ctx()));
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
        Grid::new("training").num_columns(2).show(ui, |ui| {
            ui.label("Learning rate");
            ui.add(
                DragValue::new(&mut self.state.learning_rate)
                    .speed(0.01)
                    .range(0.0..=10.0)
                    .max_decimals(6),
            );
            ui.end_row();
            ui.label("Iterations");
            ui.add(
                DragValue::new(&mut self.state.iterations)
                    .speed(100.0)
                    .range(1..=10_000_000),
            );
            ui.end_row();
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
    }

    fn result(&mut self, ui: &mut Ui) {
        let state = &self.state;
        let mut rows = Vec::new();
        // Before training, all thetas are 0.
        let theta0 = state.model.as_ref().map_or(0.0, |model| model.theta0);
        rows.push(("theta0".to_string(), number(theta0)));
        for (i, column) in state.x_columns.iter().enumerate() {
            let theta = state.model.as_ref().map_or(0.0, |model| model.thetas[i]);
            rows.push((format!("theta{} ({})", i + 1, short(column)), number(theta)));
        }
        let optional = |value: Option<f64>| value.map_or("-".to_string(), number);
        rows.push(("R² score".to_string(), optional(state.r_squared())));

        Grid::new("result").num_columns(2).show(ui, |ui| {
            for (name, value) in rows {
                ui.label(name);
                ui.monospace(value);
                ui.end_row();
            }
        });
        self.loss(ui);
    }

    /// A menu to choose the loss, with its value and what it means.
    fn loss(&mut self, ui: &mut Ui) {
        let value = self.state.loss().map_or("-".to_string(), number);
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
            ui.monospace(value);
        });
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
        } else if let Some(y) = state.prediction() {
            let text = format!("{} = {}", short(&state.y_column), number(y));
            ui.label(RichText::new(text).strong().size(18.0));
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
        let has_graph = !self.state.has_several_inputs() || self.state.model.is_some();
        if ui
            .add_enabled(has_graph, Button::new("Export graph as SVG"))
            .clicked()
            && let Some(path) = dialogs::save(&folder, PLOT_FILE, "Graph")
        {
            self.state.export_plot(&path);
        }
    }

    fn graph(&self, ui: &mut Ui) {
        let state = &self.state;
        let colors = Colors::new(ui.visuals().dark_mode);
        let points: PlotPoints = state
            .x
            .iter()
            .zip(&state.y)
            .map(|(x, &y)| [x[0], y])
            .collect();
        let line = state.line();
        let prediction = state.predicted_point();

        // A new name for each dataset makes the graph fit the new data.
        Plot::new(format!("graph {}", state.data_version))
            .x_axis_label(state.x_columns.join(", "))
            .y_axis_label(state.y_column.as_str())
            .x_grid_spacer(grid)
            .y_grid_spacer(grid)
            .grid_color(ui.visuals().widgets.noninteractive.bg_stroke.color)
            .legend(Legend::default())
            .show(ui, |plot| {
                if let Some(line) = line {
                    plot.line(
                        Line::new("Regression line", line.to_vec())
                            .width(3.0)
                            .color(colors.line),
                    );
                }
                plot.points(Points::new("Data", points).radius(5.0).color(colors.data));
                if let Some(point) = prediction {
                    plot.points(
                        Points::new("Prediction", vec![point])
                            .shape(MarkerShape::Diamond)
                            .radius(8.0)
                            .color(colors.prediction),
                    );
                }
            });
    }

    /// Several inputs cannot be drawn as a line, so this graph compares the
    /// estimates with the real values.
    fn comparison(&self, ui: &mut Ui) {
        let state = &self.state;
        let (Some(points), Some(line)) = (state.comparison(), state.perfect_line()) else {
            let text = "Press Train to compare the estimates with the real values";
            ui.centered_and_justified(|ui| ui.label(text));
            return;
        };
        let colors = Colors::new(ui.visuals().dark_mode);
        Plot::new(format!("comparison {}", state.data_version))
            .x_axis_label(format!("Real {}", state.y_column))
            .y_axis_label(format!("Estimated {}", state.y_column))
            .x_grid_spacer(grid)
            .y_grid_spacer(grid)
            .grid_color(ui.visuals().widgets.noninteractive.bg_stroke.color)
            .legend(Legend::default().position(Corner::LeftTop))
            .show(ui, |plot| {
                plot.line(
                    Line::new("Perfect estimate", line.to_vec())
                        .width(3.0)
                        .color(colors.line),
                );
                plot.points(Points::new("Data", points).radius(5.0).color(colors.data));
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
            if self.state.has_several_inputs() {
                self.comparison(ui);
            } else {
                self.graph(ui);
            }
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
        }
        self.help(ui);
    }
}

/// The colors of the graph. They stay different for colorblind people.
struct Colors {
    data: Color32,
    line: Color32,
    prediction: Color32,
}

impl Colors {
    fn new(dark_mode: bool) -> Self {
        if dark_mode {
            Self {
                data: Color32::from_rgb(51, 140, 237),
                line: Color32::from_rgb(250, 204, 21),
                prediction: Color32::from_rgb(0, 168, 136),
            }
        } else {
            Self {
                data: Color32::from_rgb(37, 125, 224),
                line: Color32::from_rgb(217, 145, 0),
                prediction: Color32::from_rgb(0, 184, 148),
            }
        }
    }
}

/// Places 4 to 8 grid lines on round numbers, each with its value on the axis.
fn grid(input: GridInput) -> Vec<GridMark> {
    let (min, max) = input.bounds;
    let step_size = round_step((max - min) / 8.0);
    let first = (min / step_size).ceil();
    (0..=8)
        .map(|i| (first + f64::from(i)) * step_size)
        .take_while(|&value| value <= max)
        .map(|value| GridMark { value, step_size })
        .collect()
}

/// The next number of the form 1, 2 or 5 times a power of 10.
fn round_step(min_step: f64) -> f64 {
    let power = 10_f64.powf(min_step.log10().floor());
    let factor = [1.0, 2.0, 5.0]
        .into_iter()
        .find(|factor| factor * power >= min_step)
        .unwrap_or(10.0);
    factor * power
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
fn short(name: &str) -> String {
    if name.chars().count() <= 14 {
        return name.to_string();
    }
    let start: String = name.chars().take(13).collect();
    format!("{start}…")
}

/// A number with about 6 significant digits.
fn number(value: f64) -> String {
    let size = value.abs();
    if size == 0.0 {
        "0".to_string()
    } else if (1e-6..1e12).contains(&size) {
        let decimals = (5.0 - size.log10().floor()).max(0.0) as usize;
        format!("{value:.decimals$}")
    } else {
        format!("{value:.4e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_lines_are_on_round_numbers() {
        let values = |min, max| -> Vec<f64> {
            let input = GridInput {
                bounds: (min, max),
                base_step_size: 1.0,
            };
            grid(input).iter().map(|mark| mark.value).collect()
        };
        assert_eq!(
            values(8_000.0, 147_000.0),
            [20e3, 40e3, 60e3, 80e3, 100e3, 120e3, 140e3]
        );
        assert_eq!(values(-1.0, 1.0), [-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert_eq!(values(0.0, 8.0).len(), 9);
    }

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
    fn long_names_are_cut() {
        assert_eq!(short("km"), "km");
        assert_eq!(short("température extérieure"), "température e…");
    }

    #[test]
    fn numbers_keep_their_important_digits() {
        assert_eq!(number(8499.59964), "8499.60");
        assert_eq!(number(-0.021448963), "-0.0214490");
        assert_eq!(number(1_234_567.8), "1234568");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(1.5e-9), "1.5000e-9");
    }
}
