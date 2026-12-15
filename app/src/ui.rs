//! What is on the screen. The actions behind the buttons are in `state.rs`.

use eframe::egui::{CentralPanel, Ui};

#[derive(Default)]
pub struct App;

impl App {
    pub fn new() -> Self {
        Self
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        CentralPanel::default().show(ui, |ui| {
            ui.heading("ML Regression");
        });
    }
}
