//! A window to train machine learning models on any CSV file, without writing code.

// Without this, Windows opens a terminal behind the window. Debug builds keep it,
// to show error messages.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod animation;
mod columns;
mod dialogs;
mod fitted;
mod folder;
mod graphs;
mod groups;
mod home;
mod icon;
mod kind;
mod preferences;
mod screenshot;
mod settings;
mod splash;
mod start;
mod state;
mod table;
mod theme;
mod ui;

use eframe::egui::ViewportBuilder;

/// The name of the app for the system, which uses it to find the icon.
const APP_ID: &str = "ml-regression-app";
const ICON: &[u8] = include_bytes!("../icons/256x256.png");

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(ICON).expect("the icon is a valid PNG");
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_app_id(APP_ID)
            .with_icon(icon)
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([800.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ML Regression",
        options,
        Box::new(|context| {
            theme::apply(&context.egui_ctx);
            Ok(Box::new(ui::App::new(&context.egui_ctx)))
        }),
    )
}
