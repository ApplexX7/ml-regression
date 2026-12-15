//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::state::{PLOT_FILE, State, THETA_FILE};
use eframe::egui::{
    self, Button, CentralPanel, Color32, ComboBox, DragValue, Grid, Panel, RichText, TextEdit, Ui,
};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use std::time::Duration;

pub struct App {
    state: State,
}

impl App {
    pub fn new() -> Self {
        Self {
            state: State::new(),
        }
    }

    fn file_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label("File");
            let field = ui.add(TextEdit::singleline(&mut self.state.path).desired_width(300.0));
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if ui.button("Open").clicked() || enter {
                self.state.open();
            }

            ui.separator();
            let columns = self.state.columns.clone();
            let x_changed = column_menu(ui, "X", &columns, &mut self.state.x_column);
            let y_changed = column_menu(ui, "Y", &columns, &mut self.state.y_column);
            if x_changed || y_changed {
                self.state.load_columns();
            }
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
        Panel::top("file").show(ui, |ui| self.file_bar(ui));
        Panel::bottom("message").show(ui, |ui| self.message_bar(ui));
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

/// A menu to choose a column. Returns whether the choice changed.
fn column_menu(ui: &mut Ui, label: &str, columns: &[String], selected: &mut String) -> bool {
    let before = selected.clone();
    ui.label(label);
    ComboBox::from_id_salt(label)
        .selected_text(selected.as_str())
        .show_ui(ui, |ui| {
            for column in columns {
                ui.selectable_value(selected, column.clone(), column.as_str());
            }
        });
    *selected != before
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
    fn numbers_keep_their_important_digits() {
        assert_eq!(number(8499.59964), "8499.60");
        assert_eq!(number(-0.021448963), "-0.0214490");
        assert_eq!(number(1_234_567.8), "1234568");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(1.5e-9), "1.5000e-9");
    }
}
