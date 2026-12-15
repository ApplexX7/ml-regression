//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::state::State;
use eframe::egui::{self, CentralPanel, Color32, ComboBox, Panel, TextEdit, Ui};
use egui_plot::{Legend, Plot, PlotPoints, Points};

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

    fn graph(&self, ui: &mut Ui) {
        let state = &self.state;
        let colors = Colors::new(ui.visuals().dark_mode);
        let points: PlotPoints = state
            .x
            .iter()
            .zip(&state.y)
            .map(|(&x, &y)| [x, y])
            .collect();

        // A new name for each dataset makes the graph fit the new data.
        Plot::new(format!("graph {}", state.data_version))
            .x_axis_label(state.x_column.as_str())
            .y_axis_label(state.y_column.as_str())
            .legend(Legend::default())
            .show(ui, |plot| {
                plot.points(Points::new("Data", points).radius(4.0).color(colors.data));
            });
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        Panel::top("file").show(ui, |ui| self.file_bar(ui));
        Panel::bottom("message").show(ui, |ui| self.message_bar(ui));
        CentralPanel::default().show(ui, |ui| self.graph(ui));
    }
}

/// The colors of the graph. They stay different for colorblind people.
struct Colors {
    data: Color32,
}

impl Colors {
    fn new(dark_mode: bool) -> Self {
        if dark_mode {
            Self {
                data: Color32::from_rgb(51, 140, 237),
            }
        } else {
            Self {
                data: Color32::from_rgb(37, 125, 224),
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
