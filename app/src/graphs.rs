//! The graphs of a model. They draw themselves, so that the user sees how the model
//! learns.

use crate::animation::{Animation, ease, progress};
use crate::dialogs;
use crate::kind::Task;
use crate::state::{PLOT_FILE, State, Tab};
use crate::theme;
use eframe::egui::{
    Align, Align2, Button, Color32, FontId, Layout, Rect, RichText, ScrollArea, Sense, Ui, pos2,
    vec2,
};
use egui_plot::{
    Corner, GridInput, GridMark, HLine, Legend, Line, LineStyle, MarkerShape, Plot, PlotBounds,
    PlotPoints, PlotUi, Points,
};

/// How long the animations last, in seconds.
const DATA: f64 = 0.9;
const TRAINING: f64 = 3.0;
const LOSS: f64 = 1.8;
const BARS: f64 = 1.1;

/// The free space around the data, as a part of its size.
const MARGIN: f64 = 0.05;
/// More points than pixels would only be slow.
const LOSS_POINTS: usize = 800;

#[derive(Default)]
pub struct Graphs {
    /// The points of new data.
    data: Animation,
    /// The model, in the current tab.
    model: Animation,
    /// Whether the app sets the view of the graph, because something moves.
    moving: bool,
}

impl Graphs {
    pub fn show(&mut self, ui: &mut Ui, state: &mut State) {
        if !state.has_graph(state.tab) {
            state.tab = Tab::Model;
        }
        let on = state.settings.animations;
        let seconds = match state.tab {
            Tab::Model => TRAINING,
            Tab::Loss => LOSS,
            Tab::Inputs => BARS,
        };
        let shown = format!("{} {:?}", state.model_version, state.tab);
        let time = match on && state.model.is_some() {
            true => self.model.progress(ui, &shown, seconds),
            false => 1.0,
        };

        ui.horizontal(|ui| {
            for tab in Tab::ALL {
                let button = Button::new(tab.name()).selected(state.tab == tab);
                if ui.add_enabled(state.has_graph(tab), button).clicked() {
                    state.tab = tab;
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let can_export = state.has_graph(state.tab);
                let export = Button::new("Save graph");
                if ui
                    .add_enabled(can_export, export)
                    .on_hover_text("As an SVG image, which stays sharp at any size")
                    .clicked()
                    && let Some(path) = dialogs::save(&state.folder.path, PLOT_FILE, "Graph")
                {
                    state.export_plot(&path);
                }
                if state.model.is_some() && on {
                    if ui.button("Play again").clicked() {
                        self.model.play_again();
                    }
                    if state.tab == Tab::Model
                        && let Some((Some(step), _)) = state.model_at(time)
                    {
                        ui.label(format!("Step {step}"));
                    }
                }
            });
        });
        if state.tab == Tab::Model
            && state.shows_points()
            && let Some((drawn, all)) = state.drawn_rows()
        {
            ui.weak(format!("The graph shows {drawn} of the {all} rows"));
        }
        ui.add_space(4.0);

        match state.tab {
            Tab::Loss => self.loss(ui, state, time),
            Tab::Inputs => inputs(ui, state, time),
            Tab::Model if state.task == Task::Groups => self.groups(ui, state, time),
            Tab::Model if !state.has_several_inputs() => {
                let data = match on {
                    true => {
                        let data = format!("{}", state.data_version);
                        self.data.progress(ui, &data, DATA)
                    }
                    false => 1.0,
                };
                self.curve(ui, state, data, time);
            }
            Tab::Model if state.model.is_none() => {
                let text = match state.yes_no() {
                    true => "Press Train to see the right and wrong answers",
                    false => "Press Train to compare the estimates with the real values",
                };
                ui.centered_and_justified(|ui| ui.label(text));
            }
            Tab::Model if state.yes_no() => answers(ui, state, time),
            Tab::Model => self.comparison(ui, state, time),
        }
    }

    /// Keeps the view still as long as something moves. Without this, the axes would
    /// follow the line.
    pub(crate) fn set_view(
        &mut self,
        plot: &mut PlotUi<'_>,
        moving: bool,
        view: Option<PlotBounds>,
    ) {
        if let (true, Some(view)) = (moving, view) {
            plot.set_plot_bounds(view);
        } else if self.moving {
            plot.set_auto_bounds(true);
        }
        self.moving = moving;
    }

    /// The data and the line or the S-curve, for one input.
    fn curve(&mut self, ui: &mut Ui, state: &State, data: f32, time: f32) {
        let colors = Colors::new(ui.visuals().dark_mode);
        let model = state.model_at(time).map(|(_, model)| model);
        let curve = model.and_then(|model| state.curve(&model));
        let end = state.model.as_ref().and_then(|model| state.curve(model));
        let finished = time >= 1.0;
        let prediction = state.predicted_point().filter(|_| finished);

        let all: Vec<[f64; 2]> = state
            .parts()
            .iter()
            .flat_map(|part| part.drawn().map(|(x, y)| [x[0], y]))
            .chain(end.into_iter().flatten())
            .collect();
        let view = view(&all);
        // The points appear from left to right.
        let limit = view.map_or(f64::INFINITY, |view| {
            view.min()[0] + view.width() * f64::from(data)
        });

        let y_name = match state.yes_no() {
            true => format!("Probability of {}", state.words[1]),
            false => state.y_column.clone(),
        };
        let legend = match state.yes_no() {
            true => Legend::default().position(Corner::RightBottom),
            false => Legend::default(),
        };
        // A new name for each dataset makes the graph fit the new data.
        let mut plot = plot(ui, format!("graph {}", state.data_version))
            .x_axis_label(state.x_columns.join(", "))
            .y_axis_label(y_name)
            .legend(legend);
        if state.yes_no() {
            plot = plot.y_axis_formatter(|mark, _| match (-0.001..1.001).contains(&mark.value) {
                true => format!("{:.0}%", mark.value * 100.0),
                false => String::new(),
            });
        }
        plot.show(ui, |plot| {
            self.set_view(plot, data < 1.0 || !finished, view);
            if state.yes_no() && curve.is_some() {
                plot.hline(
                    HLine::new("Limit of 50%", 0.5)
                        .style(LineStyle::dashed_loose())
                        .color(colors.limit),
                );
            }
            if let Some(curve) = curve {
                let name = match state.task {
                    Task::Number => "Regression line",
                    Task::Curve => "Regression curve",
                    Task::YesNo | Task::Groups => "Probability",
                };
                plot.line(Line::new(name, curve).width(3.0).color(colors.line));
            }
            for (part, color) in state.parts().iter().zip(colors.parts()) {
                let points = part.drawn().map(|(x, y)| [x[0], y]);
                let points: PlotPoints = points.filter(|point| point[0] <= limit).collect();
                plot.points(Points::new(part.name, points).radius(5.0).color(color));
            }
            if let Some(point) = prediction {
                plot.points(
                    Points::new("Prediction", vec![point])
                        .shape(MarkerShape::Diamond)
                        .radius(8.0)
                        .color(colors.prediction),
                );
            }
        });
    }

    /// Several inputs cannot be drawn as a line, so this graph compares the estimates
    /// with the real values.
    fn comparison(&mut self, ui: &mut Ui, state: &State, time: f32) {
        let (Some((_, model)), Some(end), Some(line)) =
            (state.model_at(time), &state.model, state.perfect_line())
        else {
            return;
        };
        let parts = state.parts();
        let end = parts.iter().filter_map(|part| State::comparison(part, end));
        let all: Vec<[f64; 2]> = end.flatten().chain(line).collect();
        let colors = Colors::new(ui.visuals().dark_mode);
        plot(ui, format!("comparison {}", state.data_version))
            .x_axis_label(format!("Real {}", state.y_column))
            .y_axis_label(format!("Estimated {}", state.y_column))
            .legend(Legend::default().position(Corner::LeftTop))
            .show(ui, |plot| {
                self.set_view(plot, time < 1.0, view(&all));
                plot.line(
                    Line::new("Perfect estimate", line.to_vec())
                        .width(3.0)
                        .color(colors.line),
                );
                for (part, color) in parts.iter().zip(colors.parts()) {
                    let points = State::comparison(part, &model).unwrap_or_default();
                    plot.points(Points::new(part.name, points).radius(5.0).color(color));
                }
            });
    }

    /// The loss of each step, on the training data and on new data.
    fn loss(&mut self, ui: &mut Ui, state: &State, time: f32) {
        let Some(losses) = &state.losses else {
            return;
        };
        let steps = losses.train.len() - 1;
        let tested = !losses.test.is_empty();
        let highest = losses.train.iter().chain(&losses.test).copied();
        let mut highest = highest.fold(0.0, f64::max);
        if tested {
            // The end has to be visible: this is where overfitting shows.
            let end = losses.train[steps].max(losses.test[steps]);
            highest = highest.min((end * 4.0).max(highest * 1e-6));
        }
        let view = view(&[[0.0, 0.0], [steps as f64, highest]]);
        let last = steps as f64 * f64::from(ease(time));

        let colors = Colors::new(ui.visuals().dark_mode);
        let mut curves = vec![("Training data", &losses.train)];
        if tested {
            curves.push(("New data", &losses.test));
        }
        plot(ui, format!("loss {}", state.model_version))
            .include_y(0.0)
            .x_axis_label("Step")
            .y_axis_label(match state.task.classifies() {
                true => "Log loss",
                false => "Mean squared error",
            })
            .legend(Legend::default())
            .show(ui, |plot| {
                self.set_view(plot, time < 1.0, view);
                for ((name, losses), color) in curves.into_iter().zip(colors.parts()) {
                    let curve = loss_curve(losses, highest, last);
                    let end = curve.last().copied();
                    plot.line(Line::new(name, curve).width(3.0).color(color));
                    if let Some(end) = end {
                        plot.points(Points::new(name, vec![end]).radius(5.0).color(color));
                    }
                }
            });
    }
}

/// The right and wrong answers of a logistic regression with several inputs. The
/// numbers change while the model learns.
fn answers(ui: &mut Ui, state: &State, time: f32) {
    let Some(matrix) = state
        .model_at(time)
        .and_then(|(_, model)| state.answers(&model))
    else {
        return;
    };
    let [no, yes] = &state.words;
    let total = matrix.true_yes + matrix.true_no + matrix.false_yes + matrix.false_no;
    let on = match state.split {
        Some(_) => format!("On {total} rows of new data, which the model has never seen"),
        None => format!("On all the {total} rows"),
    };
    ui.vertical_centered(|ui| ui.label(on));

    let (space, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
    let names = vec2(110.0, 30.0);
    let size = vec2(
        (space.width() - names.x - 24.0).min(560.0),
        (space.height() - names.y - 24.0).min(380.0),
    );
    let corner = space.center() - (size + names) / 2.0 + names;
    let cell = size / 2.0;
    let colors = Colors::new(ui.visuals().dark_mode);
    let painter = ui.painter().with_clip_rect(space);
    let text_color = ui.visuals().text_color();
    for (i, word) in [yes, no].into_iter().enumerate() {
        let i = i as f32;
        let above = pos2(corner.x + cell.x * (i + 0.5), corner.y - 14.0);
        let side = pos2(
            corner.x - names.x / 2.0 - 4.0,
            corner.y + cell.y * (i + 0.5),
        );
        for (place, text) in [
            (above, format!("Model says {}", cut(word, 14))),
            (side, format!("Really {}", cut(word, 9))),
        ] {
            painter.text(
                place,
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(14.0),
                text_color,
            );
        }
    }
    let cells = [
        (0.0, 0.0, matrix.true_yes, true),
        (1.0, 0.0, matrix.false_no, false),
        (0.0, 1.0, matrix.false_yes, false),
        (1.0, 1.0, matrix.true_no, true),
    ];
    for (column, row, count, right) in cells {
        let rect = Rect::from_min_size(corner + vec2(cell.x * column, cell.y * row), cell);
        let color = if right { colors.data } else { colors.new_data };
        // The more rows, the stronger the color.
        let part = count as f32 / total.max(1) as f32;
        painter.rect_filled(
            rect.shrink(4.0),
            10.0,
            color.gamma_multiply(0.15 + 0.5 * part),
        );
        painter.text(
            rect.center() - vec2(0.0, 8.0),
            Align2::CENTER_CENTER,
            count,
            FontId::proportional(40.0),
            theme::strong_color(ui),
        );
        painter.text(
            rect.center() + vec2(0.0, 24.0),
            Align2::CENTER_CENTER,
            if right { "right" } else { "wrong" },
            FontId::proportional(14.0),
            theme::strong_color(ui),
        );
    }
}

/// How much each input counts, as bars that grow one after the other.
fn inputs(ui: &mut Ui, state: &mut State, time: f32) {
    let effects = state.summary().effects;
    ui.label("How much each input counts. The inputs at the top matter the most.");
    let direction = match state.task {
        Task::YesNo => format!(
            "To the right: {} gets more likely when the input grows. To the left: less likely.",
            state.words[1]
        ),
        Task::Groups => format!(
            "The longer the bar, the more the input changes which {} the model chooses.",
            state.y_column
        ),
        Task::Number | Task::Curve => format!(
            "To the right: {} gets higher when the input grows. To the left: lower.",
            state.y_column
        ),
    };
    ui.label(RichText::new(direction).weak());
    ui.add_space(8.0);

    const ROW: f32 = 36.0;
    const NAMES: f32 = 150.0;
    const NUMBERS: f32 = 90.0;
    let lowest = effects.iter().fold(0.0, |min: f64, (_, e)| min.min(*e));
    let highest = effects.iter().fold(0.0, |max: f64, (_, e)| max.max(*e));
    let span = if highest > lowest {
        highest - lowest
    } else {
        1.0
    };
    let colors = Colors::new(ui.visuals().dark_mode);
    ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        let size = vec2(ui.available_width(), ROW * effects.len() as f32);
        let (space, _) = ui.allocate_exact_size(size, Sense::hover());
        let left = space.left() + NAMES + if lowest < 0.0 { NUMBERS } else { 0.0 };
        let right = space.right() - if highest > 0.0 { NUMBERS } else { 0.0 };
        let place = |effect: f64| left + ((effect - lowest) / span) as f32 * (right - left);
        let painter = ui.painter();
        let strong = theme::strong_color(ui);
        let count = effects.len() as f64;
        for (i, (name, effect)) in effects.iter().enumerate() {
            let y = space.top() + ROW * (i as f32 + 0.5);
            // Each bar starts a little later than the one above.
            let start = 0.5 * i as f64 / count;
            let part = ease(progress(f64::from(time), start, start + 0.5));
            let end = place(effect * f64::from(part));
            let bar = Rect::from_two_pos(pos2(place(0.0), y - 10.0), pos2(end, y + 10.0));
            let (color, align, gap) = match *effect < 0.0 {
                true => (colors.new_data, Align2::RIGHT_CENTER, -8.0),
                false => (colors.data, Align2::LEFT_CENTER, 8.0),
            };
            painter.rect_filled(bar, 3.0, color);
            let font = FontId::proportional(14.0);
            painter.text(
                pos2(space.left() + NAMES - 12.0, y),
                Align2::RIGHT_CENTER,
                cut(name, 18),
                font.clone(),
                strong,
            );
            painter.text(
                pos2(end + gap, y),
                align,
                number(*effect),
                font,
                strong.gamma_multiply(part),
            );
        }
        painter.vline(
            place(0.0),
            space.y_range(),
            ui.visuals().widgets.noninteractive.fg_stroke,
        );
    });
}

pub fn plot<'a>(ui: &Ui, id: String) -> Plot<'a> {
    Plot::new(id)
        .x_grid_spacer(grid)
        .y_grid_spacer(grid)
        .x_axis_formatter(|mark, _| axis_label(mark))
        .y_axis_formatter(|mark, _| axis_label(mark))
        .grid_color(ui.visuals().widgets.noninteractive.bg_stroke.color)
}

/// The value of a grid line, with as many decimals as the step between the lines needs:
/// 0.5 and 1.5, not 0 and 2.
fn axis_label(mark: GridMark) -> String {
    let decimals = (-mark.step_size.log10().floor()).max(0.0) as usize;
    // Without this, 0 can be written -0.0.
    let value = if mark.value.abs() < mark.step_size / 2.0 {
        0.0
    } else {
        mark.value
    };
    format!("{value:.decimals$}")
}

/// The view that shows all the points, with some space around them.
pub fn view(points: &[[f64; 2]]) -> Option<PlotBounds> {
    let mut view = PlotBounds::NOTHING;
    for &[x, y] in points {
        view.extend_with_x(x);
        view.extend_with_y(y);
    }
    // All the points can have the same value.
    if view.width() > 0.0 && view.height() > 0.0 {
        view.add_relative_margin_x(vec2(MARGIN as f32, 0.0));
        view.add_relative_margin_y(vec2(0.0, MARGIN as f32));
        Some(view)
    } else {
        None
    }
}

/// The points of a curve of losses until the step `last`, without the parts above
/// `highest`.
fn loss_curve(losses: &[f64], highest: f64, last: f64) -> Vec<[f64; 2]> {
    let at = |step: usize| [step as f64, losses[step]];
    // A point between two steps, where the curve is now.
    let between = |x: f64| {
        let step = (x as usize).min(losses.len() - 1);
        let next = (step + 1).min(losses.len() - 1);
        losses[step] + (losses[next] - losses[step]) * x.fract()
    };
    let start = losses.iter().rposition(|&loss| loss > highest);
    let mut curve = Vec::new();
    if let Some(above) = start.filter(|&above| above + 1 < losses.len()) {
        // Where the curve enters the graph.
        let (before, after) = (losses[above], losses[above + 1]);
        curve.push([
            above as f64 + (before - highest) / (before - after),
            highest,
        ]);
    }
    let start = start.map_or(0, |above| above + 1);
    let gap = losses.len().div_ceil(LOSS_POINTS);
    curve.extend((start..losses.len()).step_by(gap).map(at));
    curve.retain(|point| point[0] < last);
    if last >= start as f64 {
        curve.push([last, between(last)]);
    }
    curve
}

/// The colors of the graphs. They stay different for colorblind people.
pub struct Colors {
    pub data: Color32,
    /// The rows that the model has never seen, and what is wrong.
    pub new_data: Color32,
    pub line: Color32,
    prediction: Color32,
    limit: Color32,
}

impl Colors {
    pub fn new(dark_mode: bool) -> Self {
        if dark_mode {
            Self {
                data: Color32::from_rgb(51, 140, 237),
                new_data: Color32::from_rgb(232, 101, 47),
                line: Color32::from_rgb(250, 204, 21),
                prediction: Color32::from_rgb(0, 168, 136),
                limit: Color32::from_rgb(150, 145, 130),
            }
        } else {
            Self {
                data: Color32::from_rgb(37, 125, 224),
                new_data: Color32::from_rgb(194, 37, 92),
                line: Color32::from_rgb(217, 145, 0),
                prediction: Color32::from_rgb(0, 184, 148),
                limit: Color32::from_rgb(120, 115, 100),
            }
        }
    }

    /// The colors of the training data and of new data.
    fn parts(&self) -> [Color32; 2] {
        [self.data, self.new_data]
    }
}

/// Places 4 to 8 grid lines on round numbers, each with its value on the axis.
fn grid(input: GridInput) -> Vec<GridMark> {
    let (min, max) = input.bounds;
    let step_size = round_step((max - min) / 8.0);
    let first = (min / step_size).ceil();
    (0..=8)
        .map(|i| (first + f64::from(i)) * step_size)
        .take_while(|&value| value <= max)
        .map(|value| GridMark { value, step_size })
        .collect()
}

/// The next number of the form 1, 2 or 5 times a power of 10.
fn round_step(min_step: f64) -> f64 {
    let power = 10_f64.powf(min_step.log10().floor());
    let factor = [1.0, 2.0, 5.0]
        .into_iter()
        .find(|factor| factor * power >= min_step)
        .unwrap_or(10.0);
    factor * power
}

/// A text with at most this many letters.
pub fn cut(text: &str, length: usize) -> String {
    if text.chars().count() <= length {
        return text.to_string();
    }
    let start: String = text.chars().take(length - 1).collect();
    format!("{start}…")
}

/// A number with about 6 significant digits.
pub fn number(value: f64) -> String {
    let size = value.abs();
    if size == 0.0 {
        "0".to_string()
    } else if (1e-6..1e12).contains(&size) {
        let decimals = (5.0 - size.log10().floor()).max(0.0) as usize;
        format!("{value:.decimals$}")
    } else {
        format!("{value:.4e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_lines_are_on_round_numbers() {
        let values = |min, max| -> Vec<f64> {
            let input = GridInput {
                bounds: (min, max),
                base_step_size: 1.0,
            };
            grid(input).iter().map(|mark| mark.value).collect()
        };
        assert_eq!(
            values(8_000.0, 147_000.0),
            [20e3, 40e3, 60e3, 80e3, 100e3, 120e3, 140e3]
        );
        assert_eq!(values(-1.0, 1.0), [-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert_eq!(values(0.0, 8.0).len(), 9);
    }

    #[test]
    fn axis_labels_have_the_decimals_of_the_step() {
        let label = |value, step_size| axis_label(GridMark { value, step_size });
        assert_eq!(label(1.5, 0.5), "1.5");
        assert_eq!(label(2.0, 0.5), "2.0");
        assert_eq!(label(40_000.0, 20_000.0), "40000");
        assert_eq!(label(0.25, 0.05), "0.25");
        assert_eq!(label(-1e-17, 0.2), "0.0");
    }

    #[test]
    fn long_names_are_cut() {
        assert_eq!(cut("km", 14), "km");
        assert_eq!(cut("température extérieure", 14), "température e…");
    }

    #[test]
    fn numbers_keep_their_important_digits() {
        assert_eq!(number(8499.59964), "8499.60");
        assert_eq!(number(-0.021448963), "-0.0214490");
        assert_eq!(number(1_234_567.8), "1234568");
        assert_eq!(number(0.0), "0");
        assert_eq!(number(1.5e-9), "1.5000e-9");
    }

    #[test]
    fn the_loss_is_drawn_step_by_step() {
        let losses = [100.0, 20.0, 4.0, 5.0];
        assert_eq!(loss_curve(&losses, 100.0, 0.0), [[0.0, 100.0]]);
        let half = loss_curve(&losses, 100.0, 1.5);
        assert_eq!(half, [[0.0, 100.0], [1.0, 20.0], [1.5, 12.0]]);
        let end = loss_curve(&losses, 100.0, 3.0);
        assert_eq!(end.len(), 4);
        assert_eq!(end[3], [3.0, 5.0]);
        // Only the part that fits in the graph.
        let cut = loss_curve(&losses, 12.0, 3.0);
        assert_eq!(cut, [[1.5, 12.0], [2.0, 4.0], [3.0, 5.0]]);
        assert!(loss_curve(&losses, 12.0, 1.0).is_empty());
        let long: Vec<f64> = (0..10_000).map(f64::from).collect();
        assert!(loss_curve(&long, 1e9, 9999.0).len() <= LOSS_POINTS + 2);
    }

    #[test]
    fn the_view_has_space_around_the_points() {
        let view = view(&[[0.0, 10.0], [100.0, 20.0]]).unwrap();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
        assert!(near(view.min()[0], -5.0) && near(view.max()[0], 105.0));
        assert!(near(view.min()[1], 9.5) && near(view.max()[1], 20.5));
        assert!(super::view(&[[1.0, 2.0], [3.0, 2.0]]).is_none());
        assert!(super::view(&[]).is_none());
    }
}
