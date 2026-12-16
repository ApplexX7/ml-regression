//! The short animation when the app opens: the icon appears, its line draws
//! itself, then the home screen shows.

use crate::icon::{self, Parts};
use crate::theme;
use eframe::egui::{Align2, Event, FontId, Id, LayerId, Order, Rect, Ui, vec2};

/// In seconds. After `FADE`, the home screen starts to show.
const FADE: f64 = 1.4;
const END: f64 = 1.75;

#[derive(Default)]
pub struct Splash {
    start: Option<f64>,
    finished: bool,
}

impl Splash {
    /// Draws the animation over the window. Returns whether the rest of the app
    /// must be drawn. A click or a key skips the animation.
    pub fn show(&mut self, ui: &mut Ui) -> bool {
        if self.finished {
            return true;
        }
        let (now, skip) = ui.input(|input| {
            let pressed = |event: &Event| {
                matches!(
                    event,
                    Event::PointerButton { pressed: true, .. } | Event::Key { pressed: true, .. }
                )
            };
            (input.time, input.events.iter().any(pressed))
        });
        let time = now - *self.start.get_or_insert(now);
        if skip || time >= END {
            self.finished = true;
            ui.ctx().request_repaint();
            return true;
        }

        let screen = ui.ctx().content_rect();
        let layer = LayerId::new(Order::Foreground, Id::unique("splash"));
        let mut painter = ui.ctx().layer_painter(layer);
        painter.set_opacity(1.0 - progress(time, FADE, END));
        painter.rect_filled(screen, 0.0, ui.visuals().panel_fill);
        let center = screen.center() - vec2(0.0, 30.0);
        icon::paint(
            &painter,
            Rect::from_center_size(center, vec2(180.0, 180.0)),
            parts(time),
        );
        painter.text(
            center + vec2(0.0, 130.0),
            Align2::CENTER_CENTER,
            "ML Regression",
            FontId::proportional(28.0),
            theme::strong_color(ui).gamma_multiply(progress(time, 0.85, 1.1)),
        );
        ui.ctx().request_repaint();
        time >= FADE
    }
}

/// What is visible of the icon at a time.
fn parts(time: f64) -> Parts {
    Parts {
        tile: pop(progress(time, 0.0, 0.35)),
        points: [0.0, 1.0, 2.0, 3.0].map(|i| {
            let start = 0.3 + i * 0.07;
            pop(progress(time, start, start + 0.25))
        }),
        line: ease(progress(time, 0.6, 1.05)),
    }
}

/// 0 before the start, 1 after the end, and in between during the movement.
fn progress(time: f64, start: f64, end: f64) -> f32 {
    ((time - start) / (end - start)).clamp(0.0, 1.0) as f32
}

/// Starts fast and ends slowly.
fn ease(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(3)
}

/// Like [`ease`], but goes a little too far before it comes back.
fn pop(t: f32) -> f32 {
    let t = t - 1.0;
    1.0 + 2.7 * t.powi(3) + 1.7 * t.powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_icon_is_complete_before_the_fade() {
        let first = parts(0.0);
        assert!(first.tile.abs() < 1e-6 && first.line == 0.0);
        let last = parts(FADE);
        assert_eq!(last, icon::COMPLETE);
    }

    #[test]
    fn movements_start_at_0_and_end_at_1() {
        for movement in [ease, pop] {
            assert!(movement(0.0).abs() < 1e-5);
            assert!((movement(1.0) - 1.0).abs() < 1e-5);
            assert!((0..=100).all(|i| (-0.01..1.2).contains(&movement(i as f32 / 100.0))));
        }
    }
}
