//! The first screen: choose the data.

use crate::folder::name;
use crate::state::State;
use eframe::egui::{ScrollArea, Ui};
use std::env;
use std::path::{Path, PathBuf};

/// In WSL, the files of Windows are here.
const WINDOWS_FILES: &str = "/mnt/c/Users";

pub fn show(ui: &mut Ui, state: &mut State) {
    ui.add_space(16.0);
    ui.vertical_centered(|ui| {
        ui.heading("ML Regression");
        ui.label("Learn from your data and make predictions, without writing code.");
        if !state.x.is_empty() && ui.button("Back to the graph").clicked() {
            state.use_columns();
        }
    });
    ui.add_space(16.0);
    choose_file(ui, state);
}

fn choose_file(ui: &mut Ui, state: &mut State) {
    ui.heading("Choose your data file");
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
