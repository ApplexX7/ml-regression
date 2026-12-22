//! The home screen: choose a model.

use crate::kind::ModelKind;
use crate::state::State;
use crate::theme;
use eframe::egui::{
    Color32, CursorIcon, Frame, Painter, Rect, RichText, Role, ScrollArea, Sense, Shape, Stroke,
    Ui, WidgetInfo, pos2,
};

pub fn show(ui: &mut Ui, state: &mut State) {
    // A small window cannot show all the cards at once.
    ScrollArea::vertical()
        .auto_shrink(false)
        .show(ui, |ui| cards(ui, state));
}

fn cards(ui: &mut Ui, state: &mut State) {
    ui.add_space(ui.available_height() * 0.08);
    ui.vertical_centered(|ui| {
        theme::welcome(ui, "ML Regression");
        let name = state.settings.name.trim();
        if !name.is_empty() {
            ui.label(RichText::new(format!("Hello, {name}!")).size(18.0).strong());
        }
        ui.label("Learn from your data and make predictions, without writing code.");
    });
    ui.add_space(32.0);
    theme::title(ui, "Choose a model");
    ui.add_space(8.0);
    // At most 3 cards in a row, and rows of the same length if possible.
    let rows = ModelKind::ALL.len().div_ceil(3);
    let per_row = ModelKind::ALL.len().div_ceil(rows);
    for (row, kinds) in ModelKind::ALL.chunks(per_row).enumerate() {
        if row > 0 {
            ui.add_space(8.0);
        }
        ui.columns(per_row, |columns| {
            for (ui, &kind) in columns.iter_mut().zip(kinds) {
                if model_card(ui, kind, rows) {
                    state.choose_model(kind);
                }
            }
        });
    }
}

/// A card that works like a large button. With several rows, the pictures are
/// smaller. Returns whether it was clicked.
fn model_card(ui: &mut Ui, kind: ModelKind, rows: usize) -> bool {
    ui.style_mut().interaction.selectable_labels = false;
    let mut frame = Frame::new()
        .fill(theme::card_color(ui))
        .stroke(Stroke::new(1.0, theme::border_color(ui)))
        .corner_radius(12.0)
        .inner_margin(16.0)
        .begin(ui);
    {
        let ui = &mut frame.content_ui;
        let height = if rows > 1 { 80.0 } else { 130.0 };
        let (rect, _) =
            ui.allocate_exact_size([ui.available_width(), height].into(), Sense::hover());
        ui.painter()
            .rect_filled(rect, 8.0, ui.visuals().extreme_bg_color);
        let painter = ui.painter().with_clip_rect(rect);
        draw(&painter, rect.shrink(18.0), kind, theme::line_color(ui));
        ui.add_space(8.0);
        ui.label(RichText::new(kind.name()).heading().strong());
        // Room for the longest text, so all the cards have the same height. Cards in
        // several rows are wider, so their texts need fewer lines.
        ui.scope(|ui| {
            ui.set_min_height(if rows > 1 { 54.0 } else { 72.0 });
            ui.label(kind.description());
        });
    }
    let response = frame.allocate_space(ui).interact(Sense::click());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, kind.name()));
    if response.hovered() || response.has_focus() {
        frame.frame.stroke = Stroke::new(2.0, theme::YELLOW);
    }
    frame.paint(ui);
    response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

/// A small picture of what the model does.
fn draw(painter: &Painter, rect: Rect, kind: ModelKind, yellow: Color32) {
    let at = |x: f32, y: f32| {
        pos2(
            rect.left() + x * rect.width(),
            rect.top() + y * rect.height(),
        )
    };
    let blue = Color32::from_rgb(51, 140, 237);
    let line = Stroke::new(3.0, yellow);
    match kind {
        ModelKind::Linear => {
            painter.line_segment([at(0.05, 0.05), at(0.95, 0.95)], line);
            for (x, y) in [
                (0.12, 0.2),
                (0.28, 0.12),
                (0.4, 0.5),
                (0.58, 0.45),
                (0.72, 0.84),
                (0.88, 0.8),
            ] {
                painter.circle_filled(at(x, y), 5.0, blue);
            }
        }
        ModelKind::MultipleLinear => {
            for y in [0.05, 0.5, 0.95] {
                painter.line_segment([at(0.25, y), at(0.75, 0.5)], line);
                painter.circle_filled(at(0.25, y), 6.0, blue);
            }
            painter.circle_filled(at(0.75, 0.5), 13.0, yellow);
        }
        ModelKind::Polynomial => {
            let curve = (0..=40).map(|i| {
                let x = i as f32 / 40.0;
                at(x, 0.1 + 3.2 * (x - 0.5) * (x - 0.5))
            });
            painter.add(Shape::line(curve.collect(), line));
            for (x, y) in [
                (0.08, 0.6),
                (0.22, 0.42),
                (0.38, 0.1),
                (0.55, 0.18),
                (0.7, 0.2),
                (0.84, 0.52),
                (0.94, 0.7),
            ] {
                painter.circle_filled(at(x, y), 5.0, blue);
            }
        }
        ModelKind::Multiclass => {
            // Three groups of points, each in its own area.
            let colors = [blue, yellow, Color32::from_rgb(0x00, 0xb8, 0x94)];
            let border = Stroke::new(2.0, yellow.gamma_multiply(0.6));
            painter.line_segment([at(0.36, 0.0), at(0.3, 1.0)], border);
            painter.line_segment([at(0.66, 0.0), at(0.74, 1.0)], border);
            let points = [
                [(0.08, 0.3), (0.18, 0.7), (0.24, 0.2), (0.12, 0.85)],
                [(0.45, 0.25), (0.52, 0.75), (0.58, 0.4), (0.48, 0.55)],
                [(0.8, 0.2), (0.88, 0.6), (0.94, 0.3), (0.84, 0.9)],
            ];
            for (group, color) in points.iter().zip(colors) {
                for &(x, y) in group {
                    painter.circle_filled(at(x, y), 5.0, color);
                }
            }
        }
        ModelKind::Logistic => {
            let curve = (0..=40).map(|i| {
                let x = i as f32 / 40.0;
                at(x, 0.95 - 0.9 / (1.0 + (-(x - 0.5) * 12.0).exp()))
            });
            painter.add(Shape::line(curve.collect(), line));
            for (x, y) in [
                (0.06, 0.95),
                (0.2, 0.95),
                (0.36, 0.95),
                (0.56, 0.95),
                (0.44, 0.05),
                (0.66, 0.05),
                (0.8, 0.05),
                (0.94, 0.05),
            ] {
                painter.circle_filled(at(x, y), 5.0, blue);
            }
        }
    }
}
