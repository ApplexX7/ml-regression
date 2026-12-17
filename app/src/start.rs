//! The second screen: choose the data.

use crate::dialogs;
use crate::folder::name;
use crate::kind::ModelKind;
use crate::state::State;
use crate::theme;
use eframe::egui::{ScrollArea, TextEdit, Ui};
use std::env;
use std::path::{Path, PathBuf};

/// In WSL, the files of Windows are here.
const WINDOWS_FILES: &str = "/mnt/c/Users";

pub fn show(ui: &mut Ui, state: &mut State) {
    ui.add_space(8.0);
    theme::card(ui, state.kind.name(), |ui| {
        ui.label(state.kind.description());
        if !state.table.columns.is_empty() {
            let text = format!("Use {} again", state.source);
            if ui.button(text).clicked() {
                state.show_columns();
            }
        }
    });
    ui.add_space(8.0);
    ui.columns(2, |columns| {
        theme::card(&mut columns[0], "Choose your data file", |ui| {
            choose_file(ui, state);
        });
        theme::card(&mut columns[1], "Or paste your data", |ui| paste(ui, state));
    });
}

/// Asks which model to use.
pub fn choose_kind(ui: &mut Ui, chosen: &mut ModelKind) {
    ui.horizontal(|ui| {
        for kind in ModelKind::ALL {
            if theme::choice(ui, *chosen == kind, kind.name()) {
                *chosen = kind;
            }
        }
    });
    ui.label(chosen.description());
}

fn choose_file(ui: &mut Ui, state: &mut State) {
    ui.label("Files that end with .csv, .tsv or .txt");
    ui.add_space(8.0);

    // Opened after the list is drawn, because this changes the list.
    let mut open_folder: Option<PathBuf> = None;
    let mut open_file: Option<PathBuf> = None;

    recent_files(ui, state, &mut open_file);
    if dialogs::available()
        && theme::main_button(ui, true, "Browse...")
        && let Some(path) = dialogs::open_data(&state.folder.path)
    {
        open_file = Some(path);
    }
    ui.horizontal(|ui| {
        if let Some(parent) = state.folder.path.parent()
            && ui.button("Up").clicked()
        {
            open_folder = Some(parent.to_path_buf());
        }
        if let Some(home) = env::home_dir()
            && ui.button("Home folder").clicked()
        {
            open_folder = Some(home);
        }
        if Path::new(WINDOWS_FILES).exists() && ui.button("Windows files").clicked() {
            open_folder = Some(PathBuf::from(WINDOWS_FILES));
        }
    });
    ui.weak(state.folder.path.display().to_string());
    ui.add_space(4.0);

    ScrollArea::vertical()
        .id_salt("files")
        .auto_shrink(false)
        .show(ui, |ui| {
            for path in &state.folder.files {
                if ui.button(name(path)).clicked() {
                    open_file = Some(path.clone());
                }
            }
            if state.folder.files.is_empty() {
                ui.label("There are no data files in this folder");
            }
            if !state.folder.folders.is_empty() {
                ui.add_space(8.0);
                ui.weak("Folders");
            }
            for path in &state.folder.folders {
                if ui.button(format!("{}/", name(path))).clicked() {
                    open_folder = Some(path.clone());
                }
            }
        });

    if let Some(path) = open_folder {
        state.open_folder(&path);
    }
    if let Some(path) = open_file {
        state.open_file(&path);
    }
}

fn paste(ui: &mut Ui, state: &mut State) {
    ui.label("One line per row. You can copy cells from a spreadsheet.");
    ui.add_space(8.0);
    let example = format!(
        "For example, to predict {}:\n\n{}",
        state.kind.example_goal(),
        state.kind.example()
    );
    let has_text = !state.pasted.trim().is_empty();
    ui.horizontal(|ui| {
        if theme::main_button(ui, has_text, "Use this data") {
            state.use_pasted();
        }
        if theme::choice(ui, false, "Try this example") {
            state.use_example();
        }
    });
    ui.add_space(4.0);
    ScrollArea::vertical()
        .id_salt("pasted")
        .auto_shrink(false)
        .show(ui, |ui| {
            ui.add(
                TextEdit::multiline(&mut state.pasted)
                    .hint_text(example)
                    .desired_rows(18)
                    .desired_width(f32::INFINITY),
            );
        });
}

/// The last files used, and whether to remember them.
fn recent_files(ui: &mut Ui, state: &mut State, open_file: &mut Option<PathBuf>) {
    let mut remember = state.settings.remember_files;
    ui.horizontal(|ui| {
        ui.strong("Recent files");
        ui.checkbox(&mut remember, "Remember");
        if !state.settings.recent.is_empty() && ui.button("Forget all").clicked() {
            state.forget_files();
        }
    });
    state.remember_files(remember);
    ui.horizontal_wrapped(|ui| {
        for path in &state.settings.recent {
            let button = ui
                .button(name(path))
                .on_hover_text(path.display().to_string());
            if button.clicked() {
                *open_file = Some(path.clone());
            }
        }
        if state.settings.recent.is_empty() {
            ui.weak(if remember {
                "None yet"
            } else {
                "Files are not remembered"
            });
        }
    });
    ui.add_space(8.0);
}
