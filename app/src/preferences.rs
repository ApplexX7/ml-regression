//! The screen for the settings: the name, the look and what is remembered.

use crate::state::State;
use crate::theme;
use eframe::egui::{RichText, ScrollArea, TextEdit, ThemePreference, Ui};

/// Longer names do not fit on the home screen.
const NAME_LENGTH: usize = 40;

pub fn show(ui: &mut Ui, state: &mut State) {
    ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            theme::title(ui, "Settings");
            ui.add_space(8.0);
            if theme::main_button(ui, true, "Done") {
                state.close_settings();
            }
        });
        ui.add_space(8.0);

        theme::card(ui, "You", |ui| {
            ui.horizontal(|ui| {
                ui.label("Your name");
                ui.add(
                    TextEdit::singleline(&mut state.settings.name)
                        .hint_text("Optional")
                        .char_limit(NAME_LENGTH)
                        .desired_width(220.0),
                );
            });
            ui.label(RichText::new("The app uses it to greet you on the home screen.").weak());
        });
        ui.add_space(8.0);

        theme::card(ui, "Look", |ui| {
            ui.horizontal(|ui| {
                for (theme, name) in [
                    (ThemePreference::System, "Same as the computer"),
                    (ThemePreference::Light, "Light"),
                    (ThemePreference::Dark, "Dark"),
                ] {
                    if theme::choice(ui, state.settings.theme == theme, name) {
                        state.settings.theme = theme;
                        ui.ctx().set_theme(theme);
                    }
                }
            });
        });
        ui.add_space(8.0);

        theme::card(ui, "Animations", |ui| {
            ui.checkbox(&mut state.settings.animations, "Show animations");
            let text = "The graphs draw themselves and show how the model learns, and the icon \
                        moves when the app opens. Without animations, everything shows at once.";
            ui.label(RichText::new(text).weak());
        });
        ui.add_space(8.0);

        theme::card(ui, "Files", |ui| {
            let mut remember = state.settings.remember_files;
            ui.checkbox(&mut remember, "Remember the last files");
            state.remember_files(remember);
            let can_forget = !state.settings.recent.is_empty();
            ui.add_enabled_ui(can_forget, |ui| {
                if ui.button("Forget all").clicked() {
                    state.forget_files();
                }
            });
            let text =
                "The app remembers where your files are. It only copies data that you paste.";
            ui.label(RichText::new(text).weak());
        });
        ui.add_space(8.0);
        ui.weak(concat!("ML Regression ", env!("CARGO_PKG_VERSION")));
    });
}
