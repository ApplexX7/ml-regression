//! The graphs of multi-class logistic regression.

use super::*;
use crate::{GroupMatrix, MulticlassModel};
use std::fmt::Display;

/// The most groups that the graphs with points can show: more colors and shapes would
/// be too hard to tell apart.
const MOST_GROUPS: usize = 8;
/// The most groups in a confusion matrix.
const MOST_IN_MATRIX: usize = 20;
/// After the colors of the data and of the model, these ones, in this order. Together they
/// can be told apart by people who see colors differently.
const OTHER_COLORS: [RGBColor; 6] = [
    RGBColor(0x00, 0xb8, 0x94),
    RGBColor(0xf2, 0xa6, 0x00),
    RGBColor(0xee, 0x7f, 0xac),
    RGBColor(0x00, 0x8a, 0x17),
    RGBColor(0x6a, 0x4c, 0xe2),
    RGBColor(0xec, 0x46, 0x47),
];
/// The areas are cut into this many cells, from left to right and from bottom to top.
const CELLS: (usize, usize) = (180, 120);
/// More points would only make the file large.
const MOST_POINTS: usize = 2000;
/// The size of a point, in pixels.
const POINT: f64 = 6.0;

/// How many units of the data a pixel is, on each axis.
type Scale = (f64, f64);

impl Plot {
    /// Draws the data of a multi-class model with two inputs, and the area where the model
    /// chooses each group, and returns the SVG code.
    ///
    /// Each group has its own color and its own shape. The background shows the group that
    /// the model chooses at each place, and the borders between the colors are where its
    /// answer changes. A point in an area of another color is a mistake. Without a model,
    /// only the points are drawn.
    ///
    /// The first input is on the horizontal axis, and the second one on the vertical axis.
    /// It fails with [`Error::InputCountMismatch`] for another number of inputs, and with
    /// [`Error::TooManyGroups`] above 8 groups. With many rows, it draws 2000 of them,
    /// from everywhere.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    /// let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];
    /// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Kinds of iris flowers")
    ///     .x_label("Length of the petal (cm)")
    ///     .y_label("Width of the petal (cm)")
    ///     .groups_to_svg(&petals, &kinds, Some(&model))?;
    /// // std::fs::write("groups.svg", svg) saves the image.
    /// # assert!(svg.contains("versicolor"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn groups_to_svg<R: AsRef<[f64]>, G: Clone + Ord + Display>(
        &self,
        x: &[R],
        y: &[G],
        model: Option<&MulticlassModel<G>>,
    ) -> Result<String, Error> {
        self.check_colors()?;
        let inputs = check_rows(x, &vec![0.0; y.len()])?;
        for found in [inputs, model.map_or(2, |model| model.thetas[0].len())] {
            if found != 2 {
                return Err(Error::InputCountMismatch { expected: 2, found });
            }
        }
        let groups = group_names(y, model)?;
        let points = x.iter().map(|row| (row.as_ref()[0], row.as_ref()[1]));
        let points: Vec<(f64, f64)> = points.collect();
        let mut svg = String::new();
        self.draw_groups(&mut svg, &points, &groups, model)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_groups<G: PartialEq + Display>(
        &self,
        svg: &mut String,
        points: &[(f64, f64)],
        (names, of_row): &(Vec<G>, Vec<usize>),
        model: Option<&MulticlassModel<G>>,
    ) -> Result<(), Failure> {
        let x_axis = axis(points.iter().map(|p| p.0))?;
        let y_axis = axis(points.iter().map(|p| p.1))?;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &|v| tick(*v, &x_axis)),
            (y_axis.clone(), &|v| tick(*v, &y_axis)),
        )?;
        let colors = self.group_colors();
        let scale = scale_of(&chart, &x_axis, &y_axis);

        if let Some(model) = model {
            let size = |axis: &Range<f64>, cells: usize| (axis.end - axis.start) / cells as f64;
            let (width, height) = (size(&x_axis, CELLS.0), size(&y_axis, CELLS.1));
            let mut areas = Vec::new();
            for row in 0..CELLS.1 {
                let bottom = y_axis.start + height * row as f64;
                // The cells next to each other with the same group make one rectangle.
                let mut start = 0;
                let mut group = None;
                for cell in 0..=CELLS.0 {
                    let here = (cell < CELLS.0).then(|| {
                        let x = x_axis.start + width * (cell as f64 + 0.5);
                        model.predict(&[x, bottom + height / 2.0])
                    });
                    let here = here.transpose()?;
                    if here != group || cell == CELLS.0 {
                        if let Some(chosen) = group {
                            let index = names.iter().position(|name| name == chosen);
                            let color = blend(WHITE, colors[index.unwrap_or(0)], 0.22);
                            let left = x_axis.start + width * start as f64;
                            let right = x_axis.start + width * cell as f64;
                            // A bit higher, so that no thin line of the background shows
                            // between two rows. The next row is drawn over it.
                            let top = (bottom + height * 1.5).min(y_axis.end);
                            let corners = [(left, bottom), (right, top)];
                            areas.push(Rectangle::new(corners, color.filled()));
                        }
                        (start, group) = (cell, here);
                    }
                }
            }
            chart.draw_series(areas)?;
        }

        let step = points.len().div_ceil(MOST_POINTS);
        let rows = (0..points.len()).step_by(step);
        for (index, name) in names.iter().enumerate() {
            let color = colors[index];
            let mine = rows.clone().filter(|&row| of_row[row] == index);
            let marks = mine
                .clone()
                .map(|row| marker(points[row], index, POINT + 2.0, WHITE, scale));
            chart.draw_series(marks)?;
            chart
                .draw_series(mine.map(|row| marker(points[row], index, POINT, color, scale)))?
                .label(name.to_string())
                .legend(move |(x, y)| shape((x + 10, y), index, POINT, color));
        }
        legend(&mut chart, SeriesLabelPosition::UpperLeft)?;
        root.present()?;
        Ok(())
    }

    /// Draws the probability of each group for a multi-class model with one input, and
    /// returns the SVG code.
    ///
    /// Each curve is the probability of one group, and at each place they add up to 100%.
    /// The model chooses the highest curve. Each point is at the probability that the model
    /// gives to its real group: high points are right and sure, low points are mistakes.
    ///
    /// It fails with [`Error::InputCountMismatch`] if there are several inputs, and with
    /// [`Error::TooManyGroups`] above 8 groups.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let sizes = [[1.0], [2.0], [3.0], [5.0], [6.0], [7.0], [9.0], [10.0], [11.0]];
    /// let labels = ["S", "S", "S", "M", "S", "M", "L", "M", "L"];
    /// let model = Trainer::new().fit_multiclass(&sizes, &labels)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Which size?")
    ///     .x_label("Length (cm)")
    ///     .probabilities_to_svg(&sizes, &labels, &model)?;
    /// // std::fs::write("sizes.svg", svg) saves the image.
    /// # assert!(svg.contains("Which size?"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn probabilities_to_svg<R: AsRef<[f64]>, G: Clone + Ord + Display>(
        &self,
        x: &[R],
        y: &[G],
        model: &MulticlassModel<G>,
    ) -> Result<String, Error> {
        self.check_colors()?;
        let inputs = check_rows(x, &vec![0.0; y.len()])?;
        for found in [inputs, model.thetas[0].len()] {
            if found != 1 {
                return Err(Error::InputCountMismatch { expected: 1, found });
            }
        }
        let groups = group_names(y, Some(model))?;
        let x: Vec<f64> = x.iter().map(|row| row.as_ref()[0]).collect();
        let mut svg = String::new();
        self.or_labels("", "Probability")
            .draw_probabilities(&mut svg, &x, &groups, model)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_probabilities<G: PartialEq + Display>(
        &self,
        svg: &mut String,
        x: &[f64],
        (names, of_row): &(Vec<G>, Vec<usize>),
        model: &MulticlassModel<G>,
    ) -> Result<(), Failure> {
        let x_axis = axis(x.iter().copied())?;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &|v| tick(*v, &x_axis)),
            (-0.05..1.05, &|v| format!("{:.0}%", v * 100.0)),
        )?;
        let colors = self.group_colors();
        let scale = scale_of(&chart, &x_axis, &(-0.05..1.05));
        let width = x_axis.end - x_axis.start;
        let mut curves = vec![Vec::with_capacity(CURVE_PIECES + 1); names.len()];
        for piece in 0..=CURVE_PIECES {
            let at = x_axis.start + width * piece as f64 / CURVE_PIECES as f64;
            let chances = model.probabilities(&[at])?;
            if chances.iter().any(|chance| !chance.is_finite()) {
                return Err(Error::Drawing.into());
            }
            for (curve, chance) in curves.iter_mut().zip(chances) {
                curve.push((at, chance));
            }
        }
        // The position of each group of the data in the model.
        let in_model: Vec<usize> = names
            .iter()
            .map(|name| {
                model
                    .groups
                    .iter()
                    .position(|known| known == name)
                    .unwrap_or(0)
            })
            .collect();
        let step = x.len().div_ceil(MOST_POINTS);
        for (index, name) in names.iter().enumerate() {
            let color = colors[index];
            let curve = &curves[in_model[index]];
            chart
                .draw_series([PathElement::new(curve.clone(), color.stroke_width(2))])?
                .label(name.to_string())
                .legend(move |(x, y)| {
                    EmptyElement::at((x, y))
                        + PathElement::new([(0, 0), (20, 0)], color.stroke_width(2))
                        + shape((10, 0), index, POINT, color)
                });
            let mine = (0..x.len())
                .step_by(step)
                .filter(|&row| of_row[row] == index);
            let place = |row: usize| -> Result<(f64, f64), Error> {
                let chances = model.probabilities(&[x[row]])?;
                Ok((x[row], chances[in_model[index]]))
            };
            let places = mine.map(place).collect::<Result<Vec<_>, _>>()?;
            chart.draw_series(
                places
                    .iter()
                    .map(|&p| marker(p, index, POINT + 2.0, WHITE, scale)),
            )?;
            chart.draw_series(
                places
                    .iter()
                    .map(|&p| marker(p, index, POINT, color, scale)),
            )?;
        }
        legend(&mut chart, SeriesLabelPosition::Coordinate(10, 60))?;
        root.present()?;
        Ok(())
    }

    /// Draws a confusion matrix as a table of colored squares, and returns the SVG code.
    ///
    /// Each row is a real group, and each column the group that the model chose. Each
    /// square has the number of rows, and their share of the real group. The right answers
    /// are on the diagonal, in the color of the data: the darker, the better. The mistakes
    /// are in the color of the model, so the groups that the model mixes up stand out.
    ///
    /// It fails with [`Error::TooManyGroups`] above 20 groups.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    /// let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];
    /// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
    ///
    /// let matrix = model.confusion_matrix(&petals, &kinds)?;
    /// let svg = Plot::new().title("Which kinds are mixed up?").matrix_to_svg(&matrix)?;
    /// // std::fs::write("matrix.svg", svg) saves the image.
    /// # assert!(svg.contains("setosa"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn matrix_to_svg<G: Display>(&self, matrix: &GroupMatrix<G>) -> Result<String, Error> {
        self.check_colors()?;
        let count = matrix.groups.len();
        if count > MOST_IN_MATRIX {
            let most = MOST_IN_MATRIX;
            return Err(Error::TooManyGroups {
                groups: count,
                most,
            });
        }
        if count == 0 {
            return Err(Error::NotEnoughData);
        }
        if matrix.counts.len() != count || matrix.counts.iter().any(|row| row.len() != count) {
            return Err(Error::LengthMismatch {
                x: count,
                y: matrix.counts.len(),
            });
        }
        let mut svg = String::new();
        self.or_labels("Chosen by the model", "Real group")
            .draw_matrix(&mut svg, matrix)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_matrix<G: Display>(
        &self,
        svg: &mut String,
        matrix: &GroupMatrix<G>,
    ) -> Result<(), Failure> {
        let count = i32::try_from(matrix.groups.len())?;
        let cell = (600 / count).clamp(24, 90);
        let (left, top) = (230, 90);
        let side = cell * count;
        let size = ((left + side + 60) as u32, (top + side + 70) as u32);
        let root = SVGBackend::with_string(svg, size).into_drawing_area();
        root.fill(&WHITE)?;
        let text = |size: i32, color: &'static RGBColor, h: HPos, v: VPos| {
            TextStyle::from(("sans-serif", size).into_font())
                .color(color)
                .pos(Pos::new(h, v))
        };
        let middle = size.0 as i32 / 2;
        root.draw(&Text::new(
            self.title.as_str(),
            (middle, 34),
            text(24, &TITLE_COLOR, HPos::Center, VPos::Center),
        ))?;
        let below = (left + side / 2, top + side + 40);
        let axis_name = text(14, &TEXT_COLOR, HPos::Center, VPos::Center);
        root.draw(&Text::new(self.x_label.as_str(), below, axis_name.clone()))?;
        let name_of = |name: String| -> String {
            if name.chars().count() > NAME_LENGTH {
                name.chars().take(NAME_LENGTH - 1).chain(['…']).collect()
            } else {
                name
            }
        };
        let names: Vec<String> = matrix
            .groups
            .iter()
            .map(|g| name_of(g.to_string()))
            .collect();
        root.draw(&Text::new(
            self.y_label.as_str(),
            (left - 14, top - 14),
            text(14, &TEXT_COLOR, HPos::Right, VPos::Bottom),
        ))?;
        let label = (cell / 4).clamp(9, 14);
        let number = (cell / 4).clamp(8, 15);
        for (row, real) in (0..count).zip(&matrix.counts) {
            let y = top + row * cell;
            let style = text(label, &TITLE_COLOR, HPos::Right, VPos::Center);
            root.draw(&Text::new(
                names[row as usize].as_str(),
                (left - 10, y + cell / 2),
                style,
            ))?;
            let total: usize = real.iter().sum();
            for (column, &found) in (0..count).zip(real) {
                let x = left + column * cell;
                let share = if total > 0 {
                    found as f64 / total as f64
                } else {
                    0.0
                };
                let base = if row == column {
                    self.data()
                } else {
                    self.model()
                };
                let color = blend(WHITE, base, share.sqrt() * 0.9);
                let corners = [(x + 1, y + 1), (x + cell - 1, y + cell - 1)];
                root.draw(&Rectangle::new(corners, color.filled()))?;
                let ink = if share > 0.45 { &WHITE } else { &TITLE_COLOR };
                let center = (x + cell / 2, y + cell / 2);
                if cell >= 50 {
                    let style = text(number, ink, HPos::Center, VPos::Bottom);
                    root.draw(&Text::new(found.to_string(), center, style))?;
                    let percent = format!("{:.0}%", share * 100.0);
                    let style = text(number - 3, ink, HPos::Center, VPos::Top);
                    root.draw(&Text::new(percent, (center.0, center.1 + 2), style))?;
                } else {
                    let style = text(number, ink, HPos::Center, VPos::Center);
                    root.draw(&Text::new(found.to_string(), center, style))?;
                }
            }
        }
        // The names of the columns, turned so that long ones fit.
        for (column, name) in (0..count).zip(&names) {
            let x = left + column * cell + cell / 2;
            let style = text(label, &TITLE_COLOR, HPos::Left, VPos::Center)
                .transform(FontTransform::Rotate270);
            root.draw(&Text::new(name.as_str(), (x, top - 8), style))?;
        }
        root.present()?;
        Ok(())
    }

    /// The color of each group: the color of the data, the one of the model, then the
    /// others.
    fn group_colors(&self) -> Vec<RGBColor> {
        [self.data(), self.model()]
            .into_iter()
            .chain(OTHER_COLORS)
            .collect()
    }
}

/// The groups to draw, in the order of the model, and the position of the group of each
/// row in this list.
fn group_names<G: Clone + Ord>(
    y: &[G],
    model: Option<&MulticlassModel<G>>,
) -> Result<(Vec<G>, Vec<usize>), Error> {
    let names = match model {
        Some(model) => model.groups.clone(),
        None => {
            let mut names = y.to_vec();
            names.sort_unstable();
            names.dedup();
            names
        }
    };
    if names.len() > MOST_GROUPS {
        let groups = names.len();
        return Err(Error::TooManyGroups {
            groups,
            most: MOST_GROUPS,
        });
    }
    let position = |(index, group)| {
        let found = names.iter().position(|name| name == group);
        found.ok_or(Error::UnknownGroup { index })
    };
    let of_row = y
        .iter()
        .enumerate()
        .map(position)
        .collect::<Result<_, _>>()?;
    Ok((names, of_row))
}

/// The corners of the shape of a group, around 0, for a point of this size.
fn corners(index: usize, size: f64) -> Vec<(i32, i32)> {
    let round = |points: Vec<(f64, f64)>| {
        let scale = |v: f64| (v * size).round() as i32;
        points
            .into_iter()
            .map(|(x, y)| (scale(x), scale(y)))
            .collect()
    };
    let turn = |count: usize, start: f64, radius: f64| -> Vec<(f64, f64)> {
        (0..count)
            .map(|i| {
                let angle = start + std::f64::consts::TAU * i as f64 / count as f64;
                (radius * angle.cos(), radius * angle.sin())
            })
            .collect()
    };
    use std::f64::consts::FRAC_PI_2;
    round(match index % 6 {
        // A circle, a square, a triangle, a diamond, a triangle upside down, a cross.
        0 => turn(16, 0.0, 0.85),
        1 => turn(4, FRAC_PI_2 / 2.0, 1.0),
        2 => turn(3, -FRAC_PI_2, 1.1),
        3 => turn(4, 0.0, 1.05),
        4 => turn(3, FRAC_PI_2, 1.1),
        _ => {
            let (a, b) = (0.35, 1.0);
            vec![
                (-a, -b),
                (a, -b),
                (a, -a),
                (b, -a),
                (b, a),
                (a, a),
                (a, b),
                (-a, b),
                (-a, a),
                (-b, a),
                (-b, -a),
                (-a, -a),
            ]
        }
    })
}

/// The shape of a group, at a place in pixels.
fn shape(center: (i32, i32), index: usize, size: f64, color: RGBColor) -> Polygon<(i32, i32)> {
    let points = corners(index, size).into_iter();
    let points = points.map(|(x, y)| (center.0 + x, center.1 + y));
    Polygon::new(points.collect::<Vec<_>>(), color.filled())
}

/// The shape of a group, at a place of the data.
fn marker(
    place: (f64, f64),
    index: usize,
    size: f64,
    color: RGBColor,
    scale: Scale,
) -> Polygon<(f64, f64)> {
    let points = corners(index, size).into_iter();
    // Down in pixels is up in the data.
    let points = points.map(|(x, y)| {
        (
            place.0 + f64::from(x) * scale.0,
            place.1 - f64::from(y) * scale.1,
        )
    });
    Polygon::new(points.collect::<Vec<_>>(), color.filled())
}

/// How many units of the data a pixel is, in the graph of this chart.
fn scale_of(chart: &Chart, x_axis: &Range<f64>, y_axis: &Range<f64>) -> Scale {
    let (x, y) = chart.plotting_area().get_pixel_range();
    let width = f64::from((x.end - x.start).max(1));
    let height = f64::from((y.end - y.start).max(1));
    (
        (x_axis.end - x_axis.start) / width,
        (y_axis.end - y_axis.start) / height,
    )
}

/// A color between two others: 0 is the first one, and 1 the second one.
fn blend(from: RGBColor, to: RGBColor, part: f64) -> RGBColor {
    let mix = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * part).round() as u8;
    RGBColor(mix(from.0, to.0), mix(from.1, to.1), mix(from.2, to.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Trainer;

    fn flowers() -> (Vec<[f64; 2]>, Vec<&'static str>) {
        let x: Vec<[f64; 2]> = (0..30)
            .map(|i| {
                let (base, noise) = ((i % 3) as f64 * 2.0, (f64::from(i) * 1.7).sin());
                [1.0 + base + noise * 0.6, 0.3 + base * 0.5 + noise * 0.3]
            })
            .collect();
        let names = ["setosa", "versicolor", "virginica"];
        let y = (0..30).map(|i| names[i % 3]).collect();
        (x, y)
    }

    #[test]
    fn draws_the_areas_and_the_points() {
        let (x, y) = flowers();
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        let svg = Plot::new().groups_to_svg(&x, &y, Some(&model)).unwrap();
        for text in [
            "setosa",
            "versicolor",
            "virginica",
            "#257DE0",
            "#F47230",
            "#00B894",
        ] {
            assert!(svg.contains(text), "{text}");
        }
        // The areas are joined into far fewer rectangles than cells.
        let rectangles = svg.matches("<rect").count();
        assert!(rectangles < CELLS.0 * CELLS.1 / 10, "{rectangles}");
        let without = Plot::new().groups_to_svg(&x, &y, None).unwrap();
        assert!(without.matches("<rect").count() < 5);
        assert!(svg.len() < 200_000, "{}", svg.len());
    }

    #[test]
    fn draws_the_probabilities_and_the_matrix() {
        let x: Vec<[f64; 1]> = (0..30).map(|i| [f64::from(i)]).collect();
        let y: Vec<u8> = (0..30)
            .map(|i| (i / 10) as u8 + u8::from(i % 7 == 0))
            .collect();
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        let svg = Plot::new().probabilities_to_svg(&x, &y, &model).unwrap();
        assert!(svg.contains("Probability") && svg.contains("100%"));
        let matrix = model.confusion_matrix(&x, &y).unwrap();
        let svg = Plot::new().matrix_to_svg(&matrix).unwrap();
        for text in ["Real group", "Chosen by the model", "%"] {
            assert!(svg.contains(text), "{text}");
        }
        let big = GroupMatrix {
            groups: (0..20).collect(),
            counts: vec![vec![3; 20]; 20],
        };
        assert!(Plot::new().matrix_to_svg(&big).is_ok());
    }

    #[test]
    fn explains_what_cannot_be_drawn() {
        let (x, y) = flowers();
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        let plot = Plot::new();
        let one: Vec<[f64; 1]> = x.iter().map(|r| [r[0]]).collect();
        assert_eq!(
            plot.groups_to_svg(&one, &y, None),
            Err(Error::InputCountMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            plot.probabilities_to_svg(&x, &y, &model),
            Err(Error::InputCountMismatch {
                expected: 1,
                found: 2
            })
        );
        let many: Vec<u8> = (0..30).map(|i| i % 9).collect();
        assert_eq!(
            plot.groups_to_svg(&x, &many, None),
            Err(Error::TooManyGroups { groups: 9, most: 8 })
        );
        let mut other = y.clone();
        other[4] = "rose";
        assert_eq!(
            plot.groups_to_svg(&x, &other, Some(&model)),
            Err(Error::UnknownGroup { index: 4 })
        );
        let huge = GroupMatrix {
            groups: (0..21).collect(),
            counts: vec![vec![1; 21]; 21],
        };
        assert_eq!(
            plot.matrix_to_svg(&huge),
            Err(Error::TooManyGroups {
                groups: 21,
                most: 20
            })
        );
        let broken = GroupMatrix {
            groups: vec![1, 2],
            counts: vec![vec![1, 2]],
        };
        assert_eq!(
            plot.matrix_to_svg(&broken),
            Err(Error::LengthMismatch { x: 2, y: 1 })
        );
        let wrong = Plot::new().data_color("tea");
        let error = Error::InvalidColor { part: "data" };
        assert_eq!(wrong.groups_to_svg(&x, &y, None), Err(error));
    }

    #[test]
    fn every_group_has_its_own_shape() {
        let shapes: Vec<Vec<(i32, i32)>> = (0..6).map(|i| corners(i, 6.0)).collect();
        for (i, a) in shapes.iter().enumerate() {
            for b in &shapes[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
