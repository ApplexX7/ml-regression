//! The look of the app: yellow, with a dark and a light mode.

use crate::icon;
use eframe::egui::{
    Button, Color32, Context, CornerRadius, FontId, Frame, RichText, Sense, Stroke, Style,
    TextStyle, Theme, Ui,
};

pub const YELLOW: Color32 = Color32::from_rgb(250, 204, 21);
/// Text on yellow. White or gray would be hard to read there.
pub const INK: Color32 = Color32::from_rgb(28, 25, 14);

struct Palette {
    background: Color32,
    card: Color32,
    /// The background of the graph.
    graph: Color32,
    field: Color32,
    button: Color32,
    hovered: Color32,
    border: Color32,
    text: Color32,
    /// Titles and the text of buttons.
    strong: Color32,
    error: Color32,
}

const DARK: Palette = Palette {
    background: Color32::from_rgb(20, 18, 12),
    card: Color32::from_rgb(31, 28, 18),
    graph: Color32::from_rgb(13, 12, 8),
    field: Color32::from_rgb(13, 12, 8),
    button: Color32::from_rgb(56, 50, 32),
    hovered: Color32::from_rgb(78, 69, 40),
    border: Color32::from_rgb(66, 59, 38),
    text: Color32::from_rgb(205, 199, 180),
    strong: Color32::from_rgb(250, 246, 232),
    error: Color32::from_rgb(255, 138, 128),
};

const LIGHT: Palette = Palette {
    background: Color32::from_rgb(255, 251, 235),
    card: Color32::from_rgb(255, 254, 249),
    graph: Color32::WHITE,
    field: Color32::from_rgb(249, 243, 221),
    button: Color32::from_rgb(253, 240, 190),
    hovered: Color32::from_rgb(252, 229, 140),
    border: Color32::from_rgb(236, 220, 165),
    text: Color32::from_rgb(82, 74, 48),
    strong: INK,
    error: Color32::from_rgb(185, 28, 28),
};

/// Sets the colors of both modes.
pub fn apply(ctx: &Context) {
    ctx.style_mut_of(Theme::Dark, |style| set(style, &DARK));
    ctx.style_mut_of(Theme::Light, |style| set(style, &LIGHT));
}

fn set(style: &mut Style, colors: &Palette) {
    for (text_style, size) in [
        (TextStyle::Body, 14.0),
        (TextStyle::Button, 14.0),
        (TextStyle::Heading, 18.0),
    ] {
        style
            .text_styles
            .insert(text_style, FontId::proportional(size));
    }
    style.spacing.button_padding = [10.0, 4.0].into();
    style.spacing.interact_size.y = 26.0;

    let visuals = &mut style.visuals;
    visuals.panel_fill = colors.background;
    visuals.window_fill = colors.background;
    visuals.window_stroke = Stroke::new(1.0, colors.border);
    visuals.extreme_bg_color = colors.graph;
    visuals.text_edit_bg_color = Some(colors.field);
    visuals.faint_bg_color = colors.button.gamma_multiply(0.4);
    visuals.error_fg_color = colors.error;
    visuals.selection.bg_fill = YELLOW;
    visuals.selection.stroke = Stroke::new(1.0, INK);

    let widgets = &mut visuals.widgets;
    widgets.noninteractive.bg_stroke = Stroke::new(1.0, colors.border);
    widgets.noninteractive.fg_stroke = Stroke::new(1.0, colors.text);
    for widget in [&mut widgets.inactive, &mut widgets.open] {
        widget.bg_fill = colors.button;
        widget.weak_bg_fill = colors.button;
        widget.fg_stroke = Stroke::new(1.0, colors.strong);
    }
    for widget in [&mut widgets.hovered, &mut widgets.active] {
        widget.bg_fill = colors.hovered;
        widget.weak_bg_fill = colors.hovered;
        widget.bg_stroke = Stroke::new(1.0, YELLOW);
        widget.fg_stroke = Stroke::new(1.5, colors.strong);
    }
    for widget in [
        &mut widgets.inactive,
        &mut widgets.open,
        &mut widgets.hovered,
        &mut widgets.active,
    ] {
        widget.corner_radius = CornerRadius::same(8);
    }
}

/// The main button of a screen, in yellow. Returns whether it was clicked.
pub fn main_button(ui: &mut Ui, enabled: bool, text: &str) -> bool {
    let text = RichText::new(text).strong().color(INK);
    let button = Button::new(text).fill(YELLOW).min_size([96.0, 30.0].into());
    ui.add_enabled(enabled, button).clicked()
}

/// A title with a yellow mark.
pub fn title(ui: &mut Ui, text: &str) {
    ui.horizontal(|ui| {
        let (mark, _) = ui.allocate_exact_size([4.0, 18.0].into(), Sense::hover());
        ui.painter().rect_filled(mark, 2.0, YELLOW);
        ui.label(RichText::new(text).heading().strong());
    });
}

/// A box with a title, as wide as possible.
pub fn card<R>(ui: &mut Ui, text: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    let colors = palette(ui);
    Frame::new()
        .fill(colors.card)
        .stroke(Stroke::new(1.0, colors.border))
        .corner_radius(10.0)
        .inner_margin(12.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            title(ui, text);
            ui.add_space(4.0);
            add_contents(ui)
        })
        .inner
}

/// One of several choices: yellow if it is the chosen one. Returns whether it
/// was clicked.
pub fn choice(ui: &mut Ui, chosen: bool, text: &str) -> bool {
    let button = Button::new(text)
        .selected(chosen)
        .min_size([130.0, 30.0].into());
    ui.add(button).clicked()
}

/// The icon and the name of the app.
pub fn brand(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size([20.0, 20.0].into(), Sense::hover());
    icon::paint(ui.painter(), rect, icon::COMPLETE);
    ui.strong("ML Regression");
}

/// The large title of the start screen, with a yellow line below it.
pub fn welcome(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(34.0).strong());
    let (line, _) = ui.allocate_exact_size([72.0, 4.0].into(), Sense::hover());
    ui.painter().rect_filled(line, 2.0, YELLOW);
    ui.add_space(6.0);
}

fn palette(ui: &Ui) -> &'static Palette {
    if ui.visuals().dark_mode {
        &DARK
    } else {
        &LIGHT
    }
}

pub fn card_color(ui: &Ui) -> Color32 {
    palette(ui).card
}

/// The yellow of lines and points, darker in light mode to stay visible on
/// white.
pub fn line_color(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode {
        YELLOW
    } else {
        Color32::from_rgb(217, 145, 0)
    }
}

pub fn border_color(ui: &Ui) -> Color32 {
    palette(ui).border
}

pub fn strong_color(ui: &Ui) -> Color32 {
    palette(ui).strong
}
