//! A window to explore linear regression on any CSV file.

mod columns;
mod folder;
mod start;
mod state;
mod table;
mod theme;
mod ui;

use eframe::egui::ViewportBuilder;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([800.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ML Regression",
        options,
        Box::new(|context| {
            theme::apply(&context.egui_ctx);
            Ok(Box::new(ui::App::new()))
        }),
    )
}
