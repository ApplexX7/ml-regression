//! How things move. Used by the opening animation and the graphs.

use eframe::egui::Ui;

/// Something that plays once, then stays at its end. It plays again when it shows
/// something else.
#[derive(Default)]
pub struct Animation {
    /// What is shown, and the time when it started.
    started: Option<(String, f64)>,
}

impl Animation {
    /// How far the animation of `what` is, from 0 to 1. It lasts some seconds.
    pub fn progress(&mut self, ui: &Ui, what: &str, seconds: f64) -> f32 {
        let now = ui.input(|input| input.time);
        let part = self.at(what, seconds, now);
        if part < 1.0 {
            ui.ctx().request_repaint();
        }
        part
    }

    fn at(&mut self, what: &str, seconds: f64, now: f64) -> f32 {
        let start = match &self.started {
            Some((shown, start)) if shown == what => *start,
            _ => {
                self.started = Some((what.to_string(), now));
                now
            }
        };
        progress(now, start, start + seconds)
    }

    pub fn play_again(&mut self) {
        self.started = None;
    }
}

/// 0 before the start, 1 after the end, and in between during the movement.
pub fn progress(time: f64, start: f64, end: f64) -> f32 {
    ((time - start) / (end - start)).clamp(0.0, 1.0) as f32
}

/// Starts fast and ends slowly.
pub fn ease(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(3)
}

/// Like [`ease`], but goes a little too far before it comes back.
pub fn pop(t: f32) -> f32 {
    let t = t - 1.0;
    1.0 + 2.7 * t.powi(3) + 1.7 * t.powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movements_start_at_0_and_end_at_1() {
        for movement in [ease, pop] {
            assert!(movement(0.0).abs() < 1e-5);
            assert!((movement(1.0) - 1.0).abs() < 1e-5);
            assert!((0..=100).all(|i| (-0.01..1.2).contains(&movement(i as f32 / 100.0))));
        }
    }

    #[test]
    fn plays_once_for_each_thing() {
        let mut animation = Animation::default();
        assert_eq!(animation.at("line", 2.0, 10.0), 0.0);
        assert_eq!(animation.at("line", 2.0, 11.0), 0.5);
        assert_eq!(animation.at("line", 2.0, 20.0), 1.0);
        assert_eq!(animation.at("bars", 2.0, 21.0), 0.0);
        assert_eq!(animation.at("bars", 2.0, 23.0), 1.0);
        animation.play_again();
        assert_eq!(animation.at("bars", 2.0, 30.0), 0.0);
    }
}
