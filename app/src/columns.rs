//! The third screen: choose and name X and Y.

use crate::graphs::cut;
use crate::kind::ModelKind;
use crate::start::choose_kind;
use crate::state::State;
use crate::table::Table;
use crate::theme;
use eframe::egui::{ComboBox, Grid, ScrollArea, TextEdit, Ui};

/// How many rows are shown, to check that the data was read correctly.
const PREVIEW_ROWS: usize = 10;

pub fn show(ui: &mut Ui, state: &mut State) {
    ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        ui.add_space(8.0);
        theme::card(ui, "Choose a model", |ui| {
            let before = state.kind;
            choose_kind(ui, &mut state.kind);
            if state.kind != before {
                // The problems of the other model are gone.
                state.show_columns();
            }
        });
        ui.add_space(8.0);
        theme::card(ui, "Choose the columns", |ui| choose_columns(ui, state));
        ui.add_space(8.0);
        theme::card(ui, "Your data", |ui| preview(ui, &state.table));
    });
}

fn choose_columns(ui: &mut Ui, state: &mut State) {
    ui.label("You can also change their names.");
    ui.add_space(8.0);
    Grid::new("columns")
        .num_columns(4)
        .spacing([16.0, 12.0])
        .show(ui, |ui| {
            if state.kind == ModelKind::Logistic {
                choose_answers(ui, state);
                return;
            }
            if !state.kind.can_have_several_inputs() {
                ui.strong("X");
                ui.label("What you know, such as km, age or size");
                choose(ui, "x", &mut state.table, &mut state.x_index);
                ui.end_row();
            }
            ui.strong("Y");
            ui.label("What you want to predict, such as price");
            choose(ui, "y", &mut state.table, &mut state.y_index);
            ui.end_row();
        });
    if state.kind.can_have_several_inputs() {
        ui.add_space(8.0);
        choose_inputs(ui, state);
    }
    ui.add_space(12.0);

    let problem = state.columns_problem();
    ui.horizontal(|ui| {
        if theme::main_button(ui, problem.is_none(), "Continue") {
            state.use_columns();
        }
        if let Some(problem) = problem {
            ui.colored_label(ui.visuals().error_fg_color, problem);
        }
    });
}

/// The column with the answers, and which one means yes.
fn choose_answers(ui: &mut Ui, state: &mut State) {
    let Some(answers) = state.table.answers.get_mut(state.answer_index) else {
        ui.strong("Y");
        ui.label(
            "What you want to predict. It needs exactly 2 different answers, such as yes and no",
        );
        ui.end_row();
        return;
    };
    let mut index = state.answer_index;
    ui.strong("Y");
    ui.label("The answer to predict, such as bought");
    let mut name = answers.name.clone();
    ComboBox::from_id_salt("answers")
        .width(160.0)
        .selected_text(name.as_str())
        .show_ui(ui, |ui| {
            for (i, answers) in state.table.answers.iter().enumerate() {
                ui.selectable_value(&mut index, i, answers.name.as_str());
            }
        });
    ui.horizontal(|ui| {
        ui.label("Name");
        ui.add(TextEdit::singleline(&mut name).desired_width(160.0));
    });
    ui.end_row();
    state.table.answers[state.answer_index].name = name;
    if index != state.answer_index {
        state.choose_answers(index);
    }

    ui.strong("Yes");
    ui.label("Which answer means yes");
    ui.horizontal(|ui| {
        let words = &state.table.answers[state.answer_index].words;
        for (i, word) in words.iter().enumerate() {
            ui.selectable_value(&mut state.yes_index, i, cut(word, 16));
        }
    });
    ui.end_row();
}

/// A check box and a name for each column, except the one to predict.
fn choose_inputs(ui: &mut Ui, state: &mut State) {
    ui.strong("Inputs: what you know, such as km, age or size");
    let y = state.y_position();
    let columns = state.table.columns.iter_mut().zip(&mut state.selected);
    Grid::new("inputs").num_columns(2).show(ui, |ui| {
        for (i, (column, selected)) in columns.enumerate() {
            if Some(i) != y {
                ui.checkbox(selected, "Use");
                ui.add(TextEdit::singleline(&mut column.name).desired_width(160.0));
                ui.end_row();
            }
        }
    });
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
    // The answers that are numbers are already in the columns.
    let answers = table.answers.iter();
    let texts: Vec<_> = answers.filter(|a| a.column.is_none()).collect();
    ScrollArea::horizontal().show(ui, |ui| {
        Grid::new("preview")
            .striped(true)
            .spacing([24.0, 6.0])
            .show(ui, |ui| {
                for column in &table.columns {
                    ui.strong(&column.name);
                }
                for answers in &texts {
                    ui.strong(&answers.name);
                }
                ui.end_row();
                for row in 0..table.len().min(PREVIEW_ROWS) {
                    for column in &table.columns {
                        ui.label(column.values[row].to_string());
                    }
                    for answers in &texts {
                        ui.label(&answers.words[usize::from(answers.second[row])]);
                    }
                    ui.end_row();
                }
            });
        if table.len() > PREVIEW_ROWS {
            ui.weak(format!("and {} more rows", table.len() - PREVIEW_ROWS));
        }
    });
}
