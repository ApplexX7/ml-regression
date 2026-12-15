//! The first screen: choose the data.

use crate::folder::name;
use crate::state::State;
use crate::theme;
use eframe::egui::{ScrollArea, TextEdit, Ui};
use std::env;
use std::path::{Path, PathBuf};

/// In WSL, the files of Windows are here.
const WINDOWS_FILES: &str = "/mnt/c/Users";

const EXAMPLE: &str = "For example:\n\nkm, price\n15000, 9100\n32000, 8300\n48000, 8200";

pub fn show(ui: &mut Ui, state: &mut State) {
    ui.add_space(16.0);
    ui.vertical_centered(|ui| {
        theme::welcome(ui, "ML Regression");
        ui.label("Learn from your data and make predictions, without writing code.");
        if !state.x.is_empty() && ui.button("Back to the graph").clicked() {
            state.show_work();
        }
    });
    ui.add_space(16.0);
    theme::card(ui, "What do you predict from?", |ui| {
        choose_kind(ui, &mut state.several);
    });
    ui.add_space(8.0);
    ui.columns(2, |columns| {
        theme::card(&mut columns[0], "Choose your data file", |ui| {
            choose_file(ui, state);
        });
        theme::card(&mut columns[1], "Or paste your data", |ui| paste(ui, state));
    });
}

/// Asks whether to predict from one number or from several.
pub fn choose_kind(ui: &mut Ui, several: &mut bool) {
    ui.horizontal(|ui| {
        if theme::choice(ui, !*several, "One input") {
            *several = false;
        }
        if theme::choice(ui, *several, "Several inputs") {
            *several = true;
        }
    });
    ui.label(if *several {
        "For example, the price of a car from its km, its age and its power"
    } else {
        "For example, the price of a car from its km"
    });
}

fn choose_file(ui: &mut Ui, state: &mut State) {
    ui.label("Files that end with .csv, .tsv or .txt");
    ui.add_space(8.0);

    // Opened after the list is drawn, because this changes the list.
    let mut open_folder: Option<PathBuf> = None;
    let mut open_file: Option<PathBuf> = None;

    ui.horizontal(|ui| {
        if let Some(parent) = state.folder.path.parent()
            && ui.button("Up").clicked()
        {
            open_folder = Some(parent.to_path_buf());
        }
        if let Some(home) = env::home_dir()
            && ui.button("Home").clicked()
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
    let has_text = !state.pasted.trim().is_empty();
    if theme::main_button(ui, has_text, "Use this data") {
        state.use_pasted();
    }
    ui.add_space(4.0);
    ScrollArea::vertical()
        .id_salt("pasted")
        .auto_shrink(false)
        .show(ui, |ui| {
            ui.add(
                TextEdit::multiline(&mut state.pasted)
                    .hint_text(EXAMPLE)
                    .desired_rows(18)
                    .desired_width(f32::INFINITY),
            );
        });
}
