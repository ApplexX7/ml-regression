//! What is on the screen. The actions behind the buttons are in `state.rs`.

use crate::state::State;
use eframe::egui::{self, CentralPanel, ComboBox, Panel, TextEdit, Ui};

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
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        Panel::top("file").show(ui, |ui| self.file_bar(ui));
        Panel::bottom("message").show(ui, |ui| self.message_bar(ui));
        CentralPanel::default().show(ui, |ui| {
            ui.label(format!(
                "{} by {}",
                self.state.y_column, self.state.x_column
            ));
        });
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
