//! The graphs and panels of multi-class logistic regression, which chooses one group out
//! of several.

use crate::fitted::Fitted;
use crate::graphs::{Colors, Graphs, cut, number, plot, view};
use crate::state::State;
use crate::theme;
use eframe::egui::{
    Align2, Color32, FontId, Grid, ProgressBar, Rect, RichText, ScrollArea, Sense, Stroke, Ui,
    pos2, vec2,
};
use egui_plot::{Corner, Legend, Line, MarkerShape, PlotPoints, Points, Polygon};
use ml_regression::GroupMatrix;

/// The most groups that the graphs with points can show, as in the library: more colors
/// and shapes would be too hard to tell apart.
pub const MOST_IN_POINTS: usize = 8;
/// Each group also has its own shape, for people who see colors differently.
const SHAPES: [MarkerShape; MOST_IN_POINTS] = [
    MarkerShape::Circle,
    MarkerShape::Square,
    MarkerShape::Up,
    MarkerShape::Diamond,
    MarkerShape::Down,
    MarkerShape::Cross,
    MarkerShape::Plus,
    MarkerShape::Asterisk,
];
/// After the colors of the data and of the model, these ones, in this order, as in the
/// graphs of the library.
const OTHER_COLORS: [Color32; MOST_IN_POINTS - 2] = [
    Color32::from_rgb(0x00, 0xb8, 0x94),
    Color32::from_rgb(0xf2, 0xa6, 0x00),
    Color32::from_rgb(0xee, 0x7f, 0xac),
    Color32::from_rgb(0x00, 0x8a, 0x17),
    Color32::from_rgb(0x6a, 0x4c, 0xe2),
    Color32::from_rgb(0xec, 0x46, 0x47),
];
/// The areas are cut into this many cells, from left to right and from bottom to top.
const CELLS: (usize, usize) = (90, 60);
/// The height of the line of points of each group, above the probabilities.
const LANE: f64 = 0.06;
/// The most groups in the prediction panel.
const SHOWN_CHANCES: usize = 5;

/// The color of each group.
fn colors(ui: &Ui) -> Vec<Color32> {
    let colors = Colors::new(ui.visuals().dark_mode);
    [colors.data, colors.line]
        .into_iter()
        .chain(OTHER_COLORS)
        .collect()
}

impl Graphs {
    /// The probabilities of the groups with one input, the areas of the groups with two,
    /// and the right and wrong answers otherwise.
    pub fn groups(&mut self, ui: &mut Ui, state: &State, time: f32) {
        let model = state.model_at(time).map(|(_, model)| model);
        if !state.shows_points() {
            match model.as_ref().and_then(|model| state.group_matrix(model)) {
                Some(matrix) => matrix_view(ui, state, &matrix),
                None => {
                    let text = "Press Train to see the right and wrong answers";
                    ui.centered_and_justified(|ui| ui.label(text));
                }
            }
            return;
        }
        match state.x_columns.len() {
            1 => self.chances(ui, state, model.as_ref(), time),
            _ => self.areas(ui, state, model.as_ref(), time),
        }
    }

    /// With one input: a curve of the probability of each group, and the rows of each
    /// group on a line above.
    fn chances(&mut self, ui: &mut Ui, state: &State, model: Option<&Fitted>, time: f32) {
        let colors = colors(ui);
        let curves = model.and_then(|model| state.group_curves(model));
        let points = |part: &crate::state::Part| -> Vec<(usize, [f64; 2])> {
            let drawn = part.drawn();
            drawn
                .map(|(x, y)| (y as usize, [x[0], 1.0 + LANE * (y + 1.0)]))
                .collect()
        };
        let parts = state.parts();
        let all: Vec<[f64; 2]> = parts
            .iter()
            .flat_map(|part| points(part).into_iter().map(|(_, point)| point))
            .chain([[state.first_input()[0], 0.0]])
            .collect();
        plot(ui, format!("chances {}", state.data_version))
            .x_axis_label(state.x_columns[0].clone())
            .y_axis_label("Probability")
            .legend(Legend::default().position(Corner::RightBottom))
            .y_axis_formatter(|mark, _| match (-0.001..1.001).contains(&mark.value) {
                true => format!("{:.0}%", mark.value * 100.0),
                false => String::new(),
            })
            .show(ui, |plot| {
                self.set_view(plot, time < 1.0, view(&all));
                // A curve has the name of its group, so that both share one line of the
                // legend.
                for (group, curve) in curves.into_iter().flatten() {
                    let name = cut(&state.group_names[group], 16);
                    plot.line(Line::new(name, curve).width(3.0).color(colors[group]));
                }
                for (index, part) in parts.iter().enumerate() {
                    group_points(plot, state, &colors, points(part), index > 0);
                }
            });
    }

    /// With two inputs: the rows, and the area where the model chooses each group.
    fn areas(&mut self, ui: &mut Ui, state: &State, model: Option<&Fitted>, time: f32) {
        let colors = colors(ui);
        let points = |part: &crate::state::Part| -> Vec<(usize, [f64; 2])> {
            part.drawn()
                .map(|(x, y)| (y as usize, [x[0], x[1]]))
                .collect()
        };
        let parts = state.parts();
        let all: Vec<[f64; 2]> = parts
            .iter()
            .flat_map(|part| points(part).into_iter().map(|(_, point)| point))
            .collect();
        let bounds = view(&all);
        let cells = match (model, bounds) {
            (Some(model), Some(bounds)) => cells(model, bounds.min(), bounds.max()),
            _ => Vec::new(),
        };
        plot(ui, format!("areas {}", state.data_version))
            .x_axis_label(state.x_columns[0].clone())
            .y_axis_label(state.x_columns[1].clone())
            .legend(Legend::default())
            .show(ui, |plot| {
                self.set_view(plot, time < 1.0, bounds);
                for (group, rect) in cells {
                    let fill = colors[group % colors.len()].gamma_multiply(0.22);
                    let corners = vec![
                        [rect[0], rect[1]],
                        [rect[2], rect[1]],
                        [rect[2], rect[3]],
                        [rect[0], rect[3]],
                    ];
                    plot.polygon(
                        Polygon::new("", PlotPoints::from(corners))
                            .fill_color(fill)
                            .stroke(Stroke::NONE)
                            .allow_hover(false),
                    );
                }
                for (index, part) in parts.iter().enumerate() {
                    group_points(plot, state, &colors, points(part), index > 0);
                }
            });
    }
}

/// The points of each group, with its color and its shape. New data is drawn hollow.
fn group_points(
    plot: &mut egui_plot::PlotUi<'_>,
    state: &State,
    colors: &[Color32],
    points: Vec<(usize, [f64; 2])>,
    new_data: bool,
) {
    for (group, name) in state.group_names.iter().enumerate() {
        let mine: Vec<[f64; 2]> = points
            .iter()
            .filter(|(of, _)| *of == group)
            .map(|&(_, point)| point)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let name = match new_data {
            true => format!("{}, new data", cut(name, 16)),
            false => cut(name, 16),
        };
        plot.points(
            Points::new(name, mine)
                .radius(5.0)
                .shape(SHAPES[group % SHAPES.len()])
                .filled(!new_data)
                .color(colors[group % colors.len()]),
        );
    }
}

/// The rectangles where the model chooses the same group, as `[left, bottom, right, top]`.
/// Neighbor cells of the same group on a line are joined, so there are fewer of them.
fn cells(model: &Fitted, min: [f64; 2], max: [f64; 2]) -> Vec<(usize, [f64; 4])> {
    let size = [
        (max[0] - min[0]) / CELLS.0 as f64,
        (max[1] - min[1]) / CELLS.1 as f64,
    ];
    let mut rectangles = Vec::new();
    for row in 0..CELLS.1 {
        let bottom = min[1] + size[1] * row as f64;
        let centers: Vec<Vec<f64>> = (0..CELLS.0)
            .map(|column| {
                let x = min[0] + size[0] * (column as f64 + 0.5);
                vec![x, bottom + size[1] / 2.0]
            })
            .collect();
        let Some(groups) = model.values(centers.iter()) else {
            return Vec::new();
        };
        let mut start = 0;
        for column in 1..=CELLS.0 {
            if column == CELLS.0 || groups[column] != groups[start] {
                let left = min[0] + size[0] * start as f64;
                let right = min[0] + size[0] * column as f64;
                let rect = [left, bottom, right, bottom + size[1]];
                rectangles.push((groups[start] as usize, rect));
                start = column;
            }
        }
    }
    rectangles
}

/// The right and wrong answers: what is real on the left, and what the model chooses
/// above. The right answers are on the diagonal.
fn matrix_view(ui: &mut Ui, state: &State, matrix: &GroupMatrix<usize>) {
    let total: usize = matrix.counts.iter().flatten().sum();
    let on = match state.split {
        Some(_) => format!("On {total} rows of new data, which the model has never seen"),
        None => format!("On all the {total} rows"),
    };
    ui.vertical_centered(|ui| {
        ui.label(on);
        ui.weak("Each line is a real group. The right answers are on the diagonal.");
    });

    let count = matrix.groups.len().max(1) as f32;
    let (space, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
    let names = vec2(120.0, 56.0);
    let side = (space.width() - names.x - 24.0)
        .min(space.height() - names.y - 24.0)
        .min(90.0 * count)
        .max(0.0);
    let cell = side / count;
    let corner = space.center() - vec2(side + names.x, side + names.y) / 2.0 + names;
    let colors = Colors::new(ui.visuals().dark_mode);
    let painter = ui.painter().with_clip_rect(space);
    let strong = theme::strong_color(ui);
    let small = FontId::proportional(13.0);
    painter.text(
        pos2(corner.x + side / 2.0, corner.y - names.y + 4.0),
        Align2::CENTER_TOP,
        "The model chooses",
        small.clone(),
        strong,
    );
    let letters = ((cell / 8.0) as usize).clamp(3, 14);
    for (i, &group) in matrix.groups.iter().enumerate() {
        let name = cut(&state.group_names[group], letters);
        let i = i as f32;
        painter.text(
            pos2(corner.x + cell * (i + 0.5), corner.y - 8.0),
            Align2::CENTER_BOTTOM,
            name.clone(),
            small.clone(),
            strong,
        );
        painter.text(
            pos2(corner.x - 8.0, corner.y + cell * (i + 0.5)),
            Align2::RIGHT_CENTER,
            cut(&state.group_names[group], 14),
            small.clone(),
            strong,
        );
    }
    let font = FontId::proportional((cell * 0.35).clamp(10.0, 32.0));
    for (real, counts) in matrix.counts.iter().enumerate() {
        let row_total = counts.iter().sum::<usize>().max(1) as f32;
        for (chosen, &count) in counts.iter().enumerate() {
            let place = corner + vec2(cell * chosen as f32, cell * real as f32);
            let rect = Rect::from_min_size(place, vec2(cell, cell));
            let color = match real == chosen {
                true => colors.data,
                false => colors.new_data,
            };
            // The larger the part of the real group, the stronger the color.
            let part = count as f32 / row_total;
            if count > 0 {
                painter.rect_filled(
                    rect.shrink(2.0),
                    6.0,
                    color.gamma_multiply(0.15 + 0.6 * part),
                );
            }
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                count,
                font.clone(),
                strong.gamma_multiply(if count > 0 { 1.0 } else { 0.4 }),
            );
        }
    }
}

/// The chance of the most likely groups, as bars.
pub fn prediction(ui: &mut Ui, state: &State) {
    let Some(chances) = state.group_probabilities() else {
        return;
    };
    let name = cut(&state.y_column, 14);
    let text = format!("{name}: {}", cut(&chances[0].0, 14));
    ui.label(RichText::new(text).strong().size(18.0));
    Grid::new("chances").num_columns(2).show(ui, |ui| {
        for (group, chance) in chances.iter().take(SHOWN_CHANCES) {
            ui.label(cut(group, 12));
            let bar = ProgressBar::new(*chance as f32)
                .desired_width(130.0)
                .text(format!("{:.1}%", chance * 100.0));
            ui.add(bar);
            ui.end_row();
        }
    });
    if chances.len() > SHOWN_CHANCES {
        ui.weak(format!(
            "and {} other groups",
            chances.len() - SHOWN_CHANCES
        ));
    }
}

/// The thetas of each group: one column per group.
pub fn thetas(ui: &mut Ui, state: &State) {
    let model = state.model.as_ref().and_then(Fitted::as_multiclass);
    let inputs = state.x_columns.len();
    ui.weak("One theta0 and one theta per input for each group.");
    ScrollArea::horizontal()
        .id_salt("group thetas")
        .show(ui, |ui| {
            Grid::new("group thetas")
                .num_columns(1 + state.group_names.len())
                .show(ui, |ui| {
                    ui.label("");
                    for name in &state.group_names {
                        ui.strong(cut(name, 10));
                    }
                    ui.end_row();
                    for row in 0..=inputs {
                        let name = match row {
                            0 => "theta0".to_string(),
                            _ => format!("theta{row} ({})", cut(&state.x_columns[row - 1], 10)),
                        };
                        ui.label(name);
                        for group in 0..state.group_names.len() {
                            // A group that is not in the training data has no thetas.
                            let theta = model.and_then(|model| {
                                let index = model.groups.iter().position(|&g| g == group)?;
                                Some(match row {
                                    0 => model.theta0s[index],
                                    _ => model.thetas[index][row - 1],
                                })
                            });
                            ui.monospace(theta.map_or("-".to_string(), number));
                        }
                        ui.end_row();
                    }
                });
        });
}
