//! The graphs of polynomial regression.

use super::*;
use crate::PolynomialModel;

/// How far the curve can make the graph higher than the data, on each side. A curve that
/// overfits can go so far up that the data would look flat.
const ABOVE_DATA: f64 = 0.3;
/// The part of the width and of the height that the legend needs.
const LEGEND_PART: (f64, f64) = (0.3, 0.22);

impl Plot {
    /// Draws the points `(x[i], y[i])` and the curve of a polynomial regression, and
    /// returns the SVG code.
    ///
    /// If the curve goes far above or below the data, it is cut there.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let speeds = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
    /// let meters = [8.0, 20.0, 36.0, 57.0, 81.0, 110.0];
    /// let model = Trainer::new().fit_polynomial(&speeds, &meters, 2)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Distance to stop a car")
    ///     .x_label("Speed (km/h)")
    ///     .y_label("Distance (m)")
    ///     .polynomial_to_svg(&speeds, &meters, &model)?;
    /// // std::fs::write("curve.svg", svg) saves the image.
    /// # assert!(svg.contains("Distance to stop a car"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn polynomial_to_svg(
        &self,
        x: &[f64],
        y: &[f64],
        model: &PolynomialModel,
    ) -> Result<String, Error> {
        self.check_colors()?;
        let groups = [("Data", self.data().mix(0.5), points(x, y)?)];
        self.curve_svg(&groups, model)
    }

    /// Like [`Plot::polynomial_to_svg`], with one color for the training data and another
    /// one for the new data of a [`Split`].
    ///
    /// It shows if the curve is [overfitting](crate#is-the-model-good): then it goes
    /// through the training data, but far from the new data.
    ///
    /// ```
    /// use ml_regression::{Plot, Split, Trainer};
    ///
    /// let x: Vec<f64> = (0..20).map(f64::from).collect();
    /// let y: Vec<f64> = x.iter().map(|x| x * x + (x * 7.0).sin() * 20.0).collect();
    ///
    /// let data = Split::new(&x, &y, 0.3)?;
    /// let model = Trainer::new().fit_polynomial(&data.train_x, &data.train_y, 2)?;
    /// let svg = Plot::new().polynomial_test_to_svg(&data, &model)?;
    /// // std::fs::write("curve.svg", svg) saves the image.
    /// # assert!(svg.contains("New data"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn polynomial_test_to_svg(
        &self,
        data: &Split<f64>,
        model: &PolynomialModel,
    ) -> Result<String, Error> {
        self.check_colors()?;
        let train = points(&data.train_x, &data.train_y)?;
        let test = points(&data.test_x, &data.test_y)?;
        let groups = [
            ("Training data", self.data().mix(0.5), train),
            ("New data", self.model().mix(0.7), test),
        ];
        self.curve_svg(&groups, model)
    }

    fn curve_svg(&self, groups: &[Group], model: &PolynomialModel) -> Result<String, Error> {
        let mut svg = String::new();
        self.draw_curve(&mut svg, groups, model)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_curve(
        &self,
        svg: &mut String,
        groups: &[Group],
        model: &PolynomialModel,
    ) -> Result<(), Failure> {
        let all = || groups.iter().flat_map(|(_, _, points)| points);
        let (left, right) = ends(all().map(|p| p.0));
        let (low, high) = ends(all().map(|p| p.1));
        let curve: Vec<(f64, f64)> = (0..=CURVE_PIECES)
            .map(|piece| {
                let part = piece as f64 / CURVE_PIECES as f64;
                let x = left * (1.0 - part) + right * part;
                (x, model.estimate(x))
            })
            .collect();
        if curve.iter().any(|(_, y)| !y.is_finite()) {
            return Err(Error::Drawing.into());
        }

        let space = (high - low) * ABOVE_DATA;
        let heights = curve.iter().map(|p| p.1.clamp(low - space, high + space));
        let x_axis = axis([left, right].into_iter())?;
        let y_axis = axis([low, high].into_iter().chain(heights))?;

        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &|v| tick(*v, &x_axis)),
            (y_axis.clone(), &|v| long_tick(*v, &y_axis)),
        )?;

        for (name, color, points) in groups {
            let color = *color;
            let circles = points.iter().map(|&p| Circle::new(p, 5, color.filled()));
            chart
                .draw_series(circles)?
                .label(*name)
                .legend(move |(x, y)| Circle::new((x + 10, y), 5, color.filled()));
        }
        // The new data already has the color of the model, so the curve is dark there.
        let color = if groups.len() > 1 {
            TITLE_COLOR
        } else {
            self.model()
        };
        let parts = inside(&curve, &y_axis);
        let lines = parts
            .into_iter()
            .map(|part| PathElement::new(part, color.stroke_width(2)));
        chart
            .draw_series(lines)?
            .label(format!("Curve of degree {}", model.degree()))
            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2)));

        let taken = all().chain(&curve).map(|&(x, y)| {
            let part = |v: f64, axis: &Range<f64>| (v - axis.start) / (axis.end - axis.start);
            (part(x, &x_axis), part(y, &y_axis))
        });
        legend(&mut chart, free_corner(taken))?;

        root.present()?;
        Ok(())
    }
}

/// The checked points of some data.
fn points(x: &[f64], y: &[f64]) -> Result<Vec<(f64, f64)>, Error> {
    check_data(x, y)?;
    Ok(x.iter().copied().zip(y.iter().copied()).collect())
}

/// The lowest and the highest value.
fn ends(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
        (low.min(v), high.max(v))
    })
}

/// The parts of a curve that are inside of the graph.
pub(super) fn inside(curve: &[(f64, f64)], range: &Range<f64>) -> Vec<Vec<(f64, f64)>> {
    let mut parts = Vec::new();
    let mut part: Vec<(f64, f64)> = Vec::new();
    for ends in curve.windows(2) {
        let [(x1, y1), (x2, y2)] = [ends[0], ends[1]];
        // The part of this piece between the two limits, from 0 to 1.
        let (mut from, mut to) = (0.0_f64, 1.0_f64);
        if y1 == y2 {
            if y1 < range.start || y1 > range.end {
                to = -1.0;
            }
        } else {
            let start = (range.start - y1) / (y2 - y1);
            let end = (range.end - y1) / (y2 - y1);
            from = from.max(start.min(end));
            to = to.min(start.max(end));
        }
        if from < to {
            let at = |t: f64| match t {
                0.0 => (x1, y1),
                1.0 => (x2, y2),
                t => (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t),
            };
            if part.is_empty() {
                part.push(at(from));
            }
            part.push(at(to));
        }
        if to < 1.0 && !part.is_empty() {
            parts.push(std::mem::take(&mut part));
        }
    }
    if !part.is_empty() {
        parts.push(part);
    }
    parts
}

/// The corner where the legend hides the least. The points go from 0 to 1 on both axes.
pub(super) fn free_corner(points: impl Iterator<Item = (f64, f64)>) -> SeriesLabelPosition {
    // Upper left, upper right, lower left, lower right.
    let mut counts = [0; 4];
    for (x, y) in points {
        let left = x < LEGEND_PART.0;
        let right = x > 1.0 - LEGEND_PART.0;
        let upper = y > 1.0 - LEGEND_PART.1;
        let lower = y < LEGEND_PART.1;
        let corners = [upper && left, upper && right, lower && left, lower && right];
        for (count, inside) in counts.iter_mut().zip(corners) {
            *count += usize::from(inside);
        }
    }
    let best = (0..4).min_by_key(|&corner| counts[corner]);
    match best {
        Some(1) => SeriesLabelPosition::UpperRight,
        Some(2) => SeriesLabelPosition::LowerLeft,
        Some(3) => SeriesLabelPosition::LowerRight,
        _ => SeriesLabelPosition::UpperLeft,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Trainer;

    /// y = 1 + x²
    fn model() -> PolynomialModel {
        PolynomialModel {
            center: 0.0,
            scale: 1.0,
            theta0: 1.0,
            thetas: vec![0.0, 1.0],
        }
    }

    fn circles(svg: &str, color: &str) -> usize {
        let circle = |line: &&str| line.contains("<circle") && line.contains(color);
        svg.lines().filter(circle).count()
    }

    #[test]
    fn draws_the_curve_and_the_data() {
        let (x, y) = ([-2.0, 0.0, 1.0, 3.0], [5.0, 1.5, 2.0, 9.0]);
        let svg = Plot::new().polynomial_to_svg(&x, &y, &model()).unwrap();
        // With the one in the legend.
        assert_eq!(circles(&svg, "#257DE0"), 5);
        assert!(svg.contains("Curve of degree 2") && svg.contains("#F47230"));
    }

    #[test]
    fn draws_new_data_in_another_color() {
        let data = Split {
            train_x: vec![0.0, 1.0, 2.0],
            train_y: vec![1.0, 2.0, 5.0],
            test_x: vec![0.5, 3.0],
            test_y: vec![1.0, 10.0],
        };
        let plot = Plot::new().data_color("teal").model_color("purple");
        let svg = plot.polynomial_test_to_svg(&data, &model()).unwrap();
        assert_eq!((circles(&svg, "#1A9E9E"), circles(&svg, "#7B4FC9")), (4, 3));
        assert!(svg.contains("Training data") && svg.contains("New data"));
    }

    #[test]
    fn draws_unusual_data() {
        let draw = |x: &[f64], y: &[f64], degree| {
            let model = Trainer::new().fit_polynomial(x, y, degree).unwrap();
            Plot::new().polynomial_to_svg(x, y, &model)
        };
        assert!(draw(&[2020.0, 2021.0, 2022.0], &[5.0; 3], 2).is_ok());
        assert!(draw(&[1e-9, 2e-9, 5e-9], &[1e12, 3e12, 2e12], 2).is_ok());
    }

    #[test]
    fn explains_what_cannot_be_drawn() {
        let draw = |plot: Plot, x: &[f64], y: &[f64], model: &PolynomialModel| {
            plot.polynomial_to_svg(x, y, model).unwrap_err()
        };
        let (x, y) = ([1.0, 2.0], [1.0, 2.0]);
        let plot = Plot::new();
        assert_eq!(
            draw(plot.clone(), &[1.0], &[1.0], &model()),
            Error::NotEnoughData
        );
        let wrong = plot.clone().data_color("tea");
        let error = Error::InvalidColor { part: "data" };
        assert_eq!(draw(wrong, &x, &y, &model()), error);
        let broken = PolynomialModel {
            theta0: f64::NAN,
            ..model()
        };
        assert_eq!(draw(plot, &x, &y, &broken), Error::Drawing);
    }

    #[test]
    fn cuts_the_curve_at_the_edges() {
        let curve = [
            (0.0, 5.0),
            (1.0, 15.0),
            (2.0, 25.0),
            (3.0, 5.0),
            (4.0, -5.0),
        ];
        assert_eq!(
            inside(&curve, &(0.0..10.0)),
            [
                vec![(0.0, 5.0), (0.5, 10.0)],
                vec![(2.75, 10.0), (3.0, 5.0), (3.5, 0.0)]
            ]
        );
        // From one side to the other in one piece, and never inside.
        assert_eq!(
            inside(&[(0.0, -10.0), (1.0, 30.0)], &(0.0..10.0)),
            [vec![(0.25, 0.0), (0.5, 10.0)]]
        );
        assert!(inside(&[(0.0, 20.0), (1.0, 20.0)], &(0.0..10.0)).is_empty());
    }
}
