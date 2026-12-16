//! The home screen: choose a model.

use crate::kind::ModelKind;
use crate::state::State;
use crate::theme;
use eframe::egui::{
    Color32, CursorIcon, Frame, Painter, Rect, RichText, Role, Sense, Stroke, Ui, WidgetInfo, pos2,
};

pub fn show(ui: &mut Ui, state: &mut State) {
    ui.add_space(ui.available_height() * 0.08);
    ui.vertical_centered(|ui| {
        theme::welcome(ui, "ML Regression");
        ui.label("Learn from your data and make predictions, without writing code.");
    });
    ui.add_space(32.0);
    theme::title(ui, "Choose a model");
    ui.add_space(8.0);
    ui.columns(ModelKind::ALL.len(), |columns| {
        for (ui, kind) in columns.iter_mut().zip(ModelKind::ALL) {
            if model_card(ui, kind) {
                state.choose_model(kind);
            }
        }
    });
}

/// A card that works like a large button. Returns whether it was clicked.
fn model_card(ui: &mut Ui, kind: ModelKind) -> bool {
    ui.style_mut().interaction.selectable_labels = false;
    let mut frame = Frame::new()
        .fill(theme::card_color(ui))
        .stroke(Stroke::new(1.0, theme::border_color(ui)))
        .corner_radius(12.0)
        .inner_margin(16.0)
        .begin(ui);
    {
        let ui = &mut frame.content_ui;
        let (rect, _) =
            ui.allocate_exact_size([ui.available_width(), 130.0].into(), Sense::hover());
        ui.painter()
            .rect_filled(rect, 8.0, ui.visuals().extreme_bg_color);
        let painter = ui.painter().with_clip_rect(rect);
        draw(&painter, rect.shrink(18.0), kind, theme::line_color(ui));
        ui.add_space(8.0);
        ui.label(RichText::new(kind.name()).heading().strong());
        // Room for two lines in each card, so all the cards have the same height.
        ui.scope(|ui| {
            ui.set_min_height(36.0);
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
    }
}
