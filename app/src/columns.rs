//! The second screen: choose and name X and Y.

use crate::state::State;
use crate::table::Table;
use eframe::egui::{Button, ComboBox, Grid, ScrollArea, TextEdit, Ui};

/// How many rows are shown, to check that the data was read correctly.
const PREVIEW_ROWS: usize = 10;

pub fn show(ui: &mut Ui, state: &mut State) {
    ui.add_space(16.0);
    ui.heading("What do you want to predict?");
    ui.label("Choose the two columns to use. You can also change their names.");
    ui.add_space(16.0);

    Grid::new("columns")
        .num_columns(4)
        .spacing([16.0, 12.0])
        .show(ui, |ui| {
            ui.strong("X");
            ui.label("What you know, such as km, age or size");
            choose(ui, "x", &mut state.table, &mut state.x_index);
            ui.end_row();
            ui.strong("Y");
            ui.label("What you want to predict, such as price");
            choose(ui, "y", &mut state.table, &mut state.y_index);
            ui.end_row();
        });
    ui.add_space(16.0);

    let different = state.x_index != state.y_index;
    ui.horizontal(|ui| {
        if ui.add_enabled(different, Button::new("Continue")).clicked() {
            state.use_columns();
        }
        if !different {
            ui.colored_label(
                ui.visuals().error_fg_color,
                "X and Y must be different columns",
            );
        }
    });
    ui.add_space(16.0);
    preview(ui, &state.table);
}

/// A menu to choose a column, and a field to change its name.
fn choose(ui: &mut Ui, id: &str, table: &mut Table, index: &mut usize) {
    ComboBox::from_id_salt(id)
        .width(160.0)
        .selected_text(table.columns[*index].name.as_str())
        .show_ui(ui, |ui| {
            for (i, column) in table.columns.iter().enumerate() {
                ui.selectable_value(index, i, column.name.as_str());
            }
        });
    ui.horizontal(|ui| {
        ui.label("Name");
        ui.add(TextEdit::singleline(&mut table.columns[*index].name).desired_width(160.0));
    });
}

fn preview(ui: &mut Ui, table: &Table) {
    ui.strong("Your data");
    ScrollArea::both().auto_shrink(false).show(ui, |ui| {
        Grid::new("preview")
            .striped(true)
            .spacing([24.0, 6.0])
            .show(ui, |ui| {
                for column in &table.columns {
                    ui.strong(&column.name);
                }
                ui.end_row();
                for row in 0..table.len().min(PREVIEW_ROWS) {
                    for column in &table.columns {
                        ui.label(column.values[row].to_string());
                    }
                    ui.end_row();
                }
            });
        if table.len() > PREVIEW_ROWS {
            ui.weak(format!("and {} more rows", table.len() - PREVIEW_ROWS));
        }
    });
}
