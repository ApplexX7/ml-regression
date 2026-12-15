//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::state::{PLOT_FILE, Screen, State, THETA_FILE};
use crate::{columns, start};
use eframe::egui::{
    self, Align, Align2, Button, CentralPanel, Color32, DragValue, Grid, Layout, Panel, RichText,
    TextEdit, Theme, Ui, Window,
};
use egui_plot::{GridInput, GridMark, Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use std::time::Duration;

const HELP: [(&str, &str); 6] = [
    (
        "What is this?",
        "This app learns how one number depends on another, such as a price on a size. \
         It draws the straight line that is closest to your data, then uses it to make \
         predictions. This is called linear regression.",
    ),
    (
        "1. Choose your data",
        "Choose a file, or paste your data. You need at least 2 columns of numbers and \
         2 rows. The first line can contain the names of the columns. Write decimals with \
         a point: 1234.5",
    ),
    (
        "2. Choose X and Y",
        "X is the number you know, Y is the number to predict. You can change their names.",
    ),
    (
        "3. Train",
        "Press Train to find the line. If training fails, try a smaller learning rate. \
         Reset forgets the line.",
    ),
    (
        "4. Check the result",
        "R² tells how well the line fits: 1 is perfect, 0 is no better than always answering \
         the average. The typical error is in the same unit as Y.",
    ),
    (
        "5. Predict",
        "Type a value of X to get the estimated Y, also shown as a point on the graph. \
         Estimates far away from your data are less reliable.",
    ),
];

pub struct App {
    state: State,
    help_is_open: bool,
}

impl App {
    pub fn new() -> Self {
        Self {
            state: State::new(),
            help_is_open: false,
        }
    }

    fn top_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.state.screen != Screen::Start && ui.button("New data").clicked() {
                self.state.show_start();
            }
            if self.state.screen == Screen::Work {
                if ui.button("Columns").clicked() {
                    self.state.show_columns();
                }
                let State {
                    source,
                    x_column,
                    y_column,
                    ..
                } = &self.state;
                ui.label(format!("{source}: {y_column} by {x_column}"));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Help").clicked() {
                    self.help_is_open = !self.help_is_open;
                }
                let (text, theme) = if ui.visuals().dark_mode {
                    ("Light mode", Theme::Light)
                } else {
                    ("Dark mode", Theme::Dark)
                };
                if ui.button(text).clicked() {
                    ui.ctx().set_theme(theme);
                }
            });
        });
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
        ui.heading("Training");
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
            if ui.add_enabled(can_train, Button::new("Train")).clicked() {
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

    fn result(&self, ui: &mut Ui) {
        ui.heading("Result");
        // Before training, both thetas are 0.
        let model = self.state.model.unwrap_or_default();
        let optional = |value: Option<f64>| value.map_or("-".to_string(), number);
        Grid::new("result").num_columns(2).show(ui, |ui| {
            for (name, value) in [
                ("theta0", number(model.theta0)),
                ("theta1", number(model.theta1)),
                ("R² score", optional(self.state.r_squared())),
                ("Typical error", optional(self.state.typical_error())),
            ] {
                ui.label(name);
                ui.monospace(value);
                ui.end_row();
            }
        });
    }

    fn prediction(&mut self, ui: &mut Ui) {
        ui.heading("Prediction");
        ui.horizontal(|ui| {
            ui.label(&self.state.x_column);
            ui.add(TextEdit::singleline(&mut self.state.input).desired_width(120.0));
        });
        if let Some([_, y]) = self.state.prediction() {
            let text = format!("{} = {}", self.state.y_column, number(y));
            ui.label(RichText::new(text).strong().size(18.0));
            if self.state.model.is_none() {
                ui.label("Train the model to get a real estimate");
            }
        } else if self.state.input.trim().is_empty() {
            ui.label("Type a value to get an estimate");
        } else {
            ui.colored_label(ui.visuals().error_fg_color, "This is not a number");
        }
    }

    fn files(&mut self, ui: &mut Ui) {
        ui.heading("Files");
        ui.horizontal(|ui| {
            let trained = self.state.model.is_some();
            if ui.add_enabled(trained, Button::new("Save model")).clicked() {
                self.state.save_model(THETA_FILE);
            }
            if ui.button("Load model").clicked() {
                self.state.load_model(THETA_FILE);
            }
        });
        let has_data = !self.state.x.is_empty();
        if ui
            .add_enabled(has_data, Button::new("Export graph as SVG"))
            .clicked()
        {
            self.state.export_plot(PLOT_FILE);
        }
    }

    fn graph(&self, ui: &mut Ui) {
        let state = &self.state;
        let colors = Colors::new(ui.visuals().dark_mode);
        let points: PlotPoints = state
            .x
            .iter()
            .zip(&state.y)
            .map(|(&x, &y)| [x, y])
            .collect();
        let line = state.line();
        let prediction = state.prediction().filter(|_| state.model.is_some());

        // A new name for each dataset makes the graph fit the new data.
        Plot::new(format!("graph {}", state.data_version))
            .x_axis_label(state.x_column.as_str())
            .y_axis_label(state.y_column.as_str())
            .x_grid_spacer(grid)
            .y_grid_spacer(grid)
            .legend(Legend::default())
            .show(ui, |plot| {
                plot.points(Points::new("Data", points).radius(4.0).color(colors.data));
                if let Some(line) = line {
                    plot.line(
                        Line::new("Regression line", line.to_vec())
                            .width(2.0)
                            .color(colors.line),
                    );
                }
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

    /// The screen to train, predict and see the graph.
    fn work(&mut self, ui: &mut Ui) {
        Panel::left("controls")
            .resizable(false)
            .exact_size(250.0)
            .show(ui, |ui| {
                self.training(ui);
                ui.separator();
                self.result(ui);
                ui.separator();
                self.prediction(ui);
                ui.separator();
                self.files(ui);
            });
        CentralPanel::default().show(ui, |ui| self.graph(ui));
    }

    /// The window that explains the app.
    fn help(&mut self, ui: &mut Ui) {
        Window::new("Help")
            .open(&mut self.help_is_open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                for (title, text) in HELP {
                    ui.strong(title);
                    ui.label(text);
                    ui.add_space(8.0);
                }
                ui.strong("Good to know");
                ui.label(format!(
                    "Save model and Load model use {THETA_FILE}, and the graph is exported to \
                     {PLOT_FILE}, in the folder where the app was started. Drag the graph to \
                     move it, hold Ctrl and scroll to zoom, double-click to see everything."
                ));
                ui.add_space(8.0);
                ui.weak(concat!("ML Regression ", env!("CARGO_PKG_VERSION")));
            });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.state.update();
        if self.state.is_training() {
            // Look again soon, even if the user does nothing.
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        Panel::top("top").show(ui, |ui| self.top_bar(ui));
        Panel::bottom("message").show(ui, |ui| self.message_bar(ui));
        match self.state.screen {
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
                line: Color32::from_rgb(231, 102, 36),
                prediction: Color32::from_rgb(0, 168, 136),
            }
        } else {
            Self {
                data: Color32::from_rgb(37, 125, 224),
                line: Color32::from_rgb(244, 114, 48),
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
    fn numbers_keep_their_important_digits() {
        assert_eq!(number(8499.59964), "8499.60");
        assert_eq!(number(-0.021448963), "-0.0214490");
        assert_eq!(number(1_234_567.8), "1234568");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(1.5e-9), "1.5000e-9");
    }
}
