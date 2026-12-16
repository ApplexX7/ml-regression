//! Draws the icon of the app, complete or in the middle of its animation. It is
//! the same drawing as `icons/icon.svg`.

use crate::theme::{INK, YELLOW};
use eframe::egui::{Color32, Painter, Pos2, Rect, Stroke, pos2, vec2};

const BLUE: Color32 = Color32::from_rgb(29, 95, 194);
/// The coordinates below are those of a square of this size.
const SIZE: f32 = 512.0;
const AXES: [(f32, f32); 3] = [(112.0, 100.0), (112.0, 400.0), (412.0, 400.0)];
const LINE: [(f32, f32); 2] = [(184.0, 330.0), (396.0, 148.0)];
const POINTS: [(f32, f32); 4] = [
    (206.0, 226.0),
    (268.0, 318.0),
    (312.0, 140.0),
    (392.0, 226.0),
];

/// How much of each part is visible, from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parts {
    pub tile: f32,
    pub points: [f32; POINTS.len()],
    pub line: f32,
}

pub const COMPLETE: Parts = Parts {
    tile: 1.0,
    points: [1.0; POINTS.len()],
    line: 1.0,
};

pub fn paint(painter: &Painter, rect: Rect, parts: Parts) {
    // The whole icon grows from its center.
    let rect = Rect::from_center_size(rect.center(), rect.size() * parts.tile);
    let scale = rect.width() / SIZE;
    let at = |(x, y): (f32, f32)| rect.min + vec2(x, y) * scale;
    painter.rect_filled(rect, 116.0 * scale, YELLOW);

    let axes = AXES.map(at);
    thick_line(painter, axes[0], axes[1], 32.0 * scale);
    thick_line(painter, axes[1], axes[2], 32.0 * scale);
    if parts.line > 0.0 {
        let [start, end] = LINE.map(at);
        thick_line(
            painter,
            start,
            start + (end - start) * parts.line,
            40.0 * scale,
        );
    }
    for (point, size) in POINTS.into_iter().zip(parts.points) {
        painter.circle_filled(at(point), 29.0 * scale * size, BLUE);
    }
}

/// A line with round ends.
fn thick_line(painter: &Painter, start: Pos2, end: Pos2, width: f32) {
    painter.line_segment([start, end], Stroke::new(width, INK));
    for end in [start, end] {
        // The soft edge of a line is inside its width, but outside for a circle.
        painter.circle_filled(pos2(end.x, end.y), width / 2.0 - 0.5, INK);
    }
}
