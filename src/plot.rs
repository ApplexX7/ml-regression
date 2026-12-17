use crate::logistic::check_answers;
use crate::multi::check_rows;
use crate::{Error, LogisticModel, Model, MultiModel, check_data};
use plotters::coord::Shift;
use plotters::coord::types::RangedCoordf64;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use std::ops::Range;

const SIZE: (u32, u32) = (900, 600);
const POINT_COLOR: RGBColor = RGBColor(37, 125, 224);
const LINE_COLOR: RGBColor = RGBColor(244, 114, 48);
const TITLE_COLOR: RGBColor = RGBColor(25, 25, 25);
const TEXT_COLOR: RGBColor = RGBColor(102, 102, 102);
const GRID_COLOR: RGBColor = RGBColor(230, 230, 230);
/// How many straight pieces make a curve. Each one is about 2 pixels wide.
const CURVE_PIECES: usize = 400;
/// How many dashes make the line of 50%.
const DASHES: usize = 80;
/// The points of logistic regression are half transparent.
const DATA_STYLE: RGBAColor = RGBAColor(POINT_COLOR.0, POINT_COLOR.1, POINT_COLOR.2, 0.5);

type Canvas<'a> = DrawingArea<SVGBackend<'a>, Shift>;
type Chart<'a> = ChartContext<'a, SVGBackend<'a>, Cartesian2d<RangedCoordf64, RangedCoordf64>>;
type Failure = Box<dyn std::error::Error>;
/// The range of an axis, and a function that writes its numbers.
type Axis<'a> = (Range<f64>, &'a dyn Fn(&f64) -> String);

/// Draws graphs as SVG images.
///
/// - [`to_svg`](Plot::to_svg): the data and the line of a linear regression with one
///   input
/// - [`multi_to_svg`](Plot::multi_to_svg): the estimates and the real values of a linear
///   regression with several inputs
/// - [`logistic_to_svg`](Plot::logistic_to_svg): the data and the curve of a logistic
///   regression
/// - [`loss_to_svg`](Plot::loss_to_svg): how the loss goes down during training
///
/// Needs the `plot` feature.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plot {
    title: String,
    x_label: String,
    y_label: String,
}

impl Plot {
    /// Creates a plot without title and labels.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the title above the graph.
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Sets the name of the horizontal axis.
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_label = label.into();
        self
    }

    /// Sets the name of the vertical axis.
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_label = label.into();
        self
    }

    /// Draws the points `(x[i], y[i])` and returns the SVG code.
    ///
    /// With a model, its regression line is drawn too.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let sizes = [30.0, 50.0, 80.0];
    /// let prices = [100.0, 160.0, 250.0];
    /// let model = Trainer::new().fit(&sizes, &prices)?;
    ///
    /// let svg = Plot::new()
    ///     .title("House prices")
    ///     .x_label("Size (m²)")
    ///     .y_label("Price")
    ///     .to_svg(&sizes, &prices, Some(&model))?;
    /// // std::fs::write("plot.svg", svg) saves the image.
    /// # assert!(svg.contains("House prices"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn to_svg(&self, x: &[f64], y: &[f64], model: Option<&Model>) -> Result<String, Error> {
        check_data(x, y)?;
        let mut svg = String::new();
        self.draw(&mut svg, x, y, model)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw(
        &self,
        svg: &mut String,
        x: &[f64],
        y: &[f64],
        model: Option<&Model>,
    ) -> Result<(), Failure> {
        let x_axis = axis(x.iter().copied())?;
        // The line goes from the lowest to the highest x.
        let line = model.map(|model| {
            let min = x.iter().copied().fold(f64::INFINITY, f64::min);
            let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            [min, max].map(|x| (x, model.estimate(x)))
        });
        let line_y = line.iter().flatten().map(|&(_, y)| y);
        let y_axis = axis(y.iter().copied().chain(line_y))?;

        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &|v| tick(*v, &x_axis)),
            (y_axis.clone(), &|v| tick(*v, &y_axis)),
        )?;

        // A white ring keeps overlapping points readable.
        for (radius, color) in [(7, WHITE), (5, POINT_COLOR)] {
            let points = x.iter().zip(y);
            chart
                .draw_series(points.map(|(&x, &y)| Circle::new((x, y), radius, color.filled())))?;
        }

        if let Some(line) = line {
            chart
                .draw_series([PathElement::new(line, LINE_COLOR.stroke_width(2))])?
                .label("Regression line")
                .legend(|(x, y)| {
                    PathElement::new([(x, y), (x + 20, y)], LINE_COLOR.stroke_width(2))
                });
            // Draws nothing more: it only adds the points to the legend.
            chart
                .draw_series(std::iter::empty::<Circle<(f64, f64), i32>>())?
                .label("Data")
                .legend(|(x, y)| Circle::new((x + 10, y), 5, POINT_COLOR.filled()));
            // The legend goes to the top corner that the line leaves free.
            let position = if line[0].1 > line[1].1 {
                SeriesLabelPosition::UpperRight
            } else {
                SeriesLabelPosition::UpperLeft
            };
            legend(&mut chart, position)?;
        }

        root.present()?;
        Ok(())
    }

    /// Draws the estimates of a linear regression with several inputs next to the real
    /// values, and returns the SVG code.
    ///
    /// Several inputs do not fit on one axis, so each row of the data is one point: its
    /// real value is on the horizontal axis, and the estimate of the model is on the
    /// vertical one. This works with any number of inputs.
    ///
    /// On the line, the estimate is the same as the real value. The closer the points
    /// are to it, the better the model. Above the line, the estimate is too high, and
    /// below it, too low. If the points form a curve around the line, the real effect
    /// of an input is probably not a straight line.
    ///
    /// `x` and `y` are the same as for
    /// [`Trainer::fit_multi`](crate::Trainer::fit_multi). To see how good the estimates
    /// are for new data, use rows that were not used for training.
    ///
    /// Without names, the axes are called "Real value" and "Estimate".
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// // The size and the number of rooms of each home.
    /// let homes = [[30.0, 1.0], [50.0, 2.0], [80.0, 3.0], [95.0, 3.0], [120.0, 5.0]];
    /// let prices = [110.0, 170.0, 265.0, 290.0, 400.0];
    /// let model = Trainer::new().fit_multi(&homes, &prices)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Home prices")
    ///     .x_label("Real price")
    ///     .y_label("Estimated price")
    ///     .multi_to_svg(&homes, &prices, &model)?;
    /// // std::fs::write("estimates.svg", svg) saves the image.
    /// # assert!(svg.contains("Estimated price"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn multi_to_svg<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        model: &MultiModel,
    ) -> Result<String, Error> {
        check_rows(x, y)?;
        let estimates = x
            .iter()
            .map(|row| model.estimate(row.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut svg = String::new();
        self.or_labels("Real value", "Estimate")
            .draw_estimates(&mut svg, y, &estimates)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_estimates(
        &self,
        svg: &mut String,
        y: &[f64],
        estimates: &[f64],
    ) -> Result<(), Failure> {
        // Both axes have the same range, so the line goes from corner to corner.
        let range = axis(y.iter().chain(estimates).copied())?;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let text = |v: &f64| long_tick(*v, &range);
        let mut chart = self.chart(&root, (range.clone(), &text), (range.clone(), &text))?;

        let line = [range.start, range.end].map(|v| (v, v));
        chart
            .draw_series([PathElement::new(line, LINE_COLOR.stroke_width(2))])?
            .label("Perfect estimate")
            .legend(|(x, y)| PathElement::new([(x, y), (x + 20, y)], LINE_COLOR.stroke_width(2)));
        let points = y.iter().zip(estimates);
        chart
            .draw_series(points.map(|(&y, &e)| Circle::new((y, e), 5, DATA_STYLE.filled())))?
            .label("Data")
            .legend(|(x, y)| Circle::new((x + 10, y), 5, DATA_STYLE.filled()));
        legend(&mut chart, SeriesLabelPosition::UpperLeft)?;

        root.present()?;
        Ok(())
    }

    /// Draws the curve of a logistic regression with one input, and returns the SVG
    /// code.
    ///
    /// The curve is the probability of yes, and has the shape of an S. The points are
    /// the data: at 100% if the answer is yes, and at 0% if it is no. Where the curve
    /// crosses the dashed line of 50%, the answer of the model changes. Without a
    /// model, only the points are drawn.
    ///
    /// `x` and `y` are the same as for
    /// [`Trainer::fit_logistic`](crate::Trainer::fit_logistic). It fails with
    /// [`Error::InputCountMismatch`] if there are several inputs, because they do not
    /// fit on one axis.
    ///
    /// Without a name, the vertical axis is called "Probability of yes".
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    /// let model = Trainer::new().fit_logistic(&visits, &bought)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Will the customer buy?")
    ///     .x_label("Visits")
    ///     .logistic_to_svg(&visits, &bought, Some(&model))?;
    /// // std::fs::write("curve.svg", svg) saves the image.
    /// # assert!(svg.contains("Will the customer buy?"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn logistic_to_svg<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        model: Option<&LogisticModel>,
    ) -> Result<String, Error> {
        let inputs = check_rows(x, y)?;
        check_answers(y)?;
        for found in [inputs, model.map_or(1, |model| model.thetas.len())] {
            if found != 1 {
                return Err(Error::InputCountMismatch { expected: 1, found });
            }
        }
        let x: Vec<f64> = x.iter().map(|row| row.as_ref()[0]).collect();
        let mut svg = String::new();
        self.or_labels("", "Probability of yes")
            .draw_logistic(&mut svg, &x, y, model)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_logistic(
        &self,
        svg: &mut String,
        x: &[f64],
        y: &[f64],
        model: Option<&LogisticModel>,
    ) -> Result<(), Failure> {
        let x_axis = axis(x.iter().copied())?;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &|v| tick(*v, &x_axis)),
            (-0.05..1.05, &|v| format!("{:.0}%", v * 100.0)),
        )?;

        // Many rows can have the same place, because there are only two heights. So the
        // points let the others show through.
        let points = x.iter().zip(y);
        chart.draw_series(points.map(|(&x, &y)| Circle::new((x, y), 5, DATA_STYLE.filled())))?;

        if let Some(model) = model {
            let width = x_axis.end - x_axis.start;
            let at =
                |piece: usize, pieces: usize| x_axis.start + width * piece as f64 / pieces as f64;
            let dashes = (0..DASHES).map(|dash| {
                let ends = [at(dash * 5, DASHES * 5), at(dash * 5 + 3, DASHES * 5)];
                PathElement::new(ends.map(|x| (x, 0.5)), TEXT_COLOR.stroke_width(1))
            });
            let limit = chart.draw_series(dashes)?;

            let curve = (0..=CURVE_PIECES)
                .map(|piece| {
                    let x = at(piece, CURVE_PIECES);
                    let probability = model.probability(&[x])?;
                    if probability.is_finite() {
                        Ok((x, probability))
                    } else {
                        Err(Error::Drawing)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            limit.label("Limit of 50%").legend(|(x, y)| {
                let dash = |start| {
                    PathElement::new([(start, 0), (start + 5, 0)], TEXT_COLOR.stroke_width(1))
                };
                EmptyElement::at((x, y)) + dash(0) + dash(15)
            });
            chart
                .draw_series([PathElement::new(curve, LINE_COLOR.stroke_width(2))])?
                .label("Probability of yes")
                .legend(|(x, y)| {
                    PathElement::new([(x, y), (x + 20, y)], LINE_COLOR.stroke_width(2))
                });
            // Draws nothing more: it only adds the points to the legend.
            chart
                .draw_series(std::iter::empty::<Circle<(f64, f64), i32>>())?
                .label("Data")
                .legend(|(x, y)| Circle::new((x + 10, y), 5, DATA_STYLE.filled()));
            // Below the points at 100%, on the side where the curve is at 0%.
            let left = if model.thetas[0] < 0.0 { 600 } else { 10 };
            legend(&mut chart, SeriesLabelPosition::Coordinate(left, 60))?;
        }

        root.present()?;
        Ok(())
    }

    /// Draws how the loss goes down during training, and returns the SVG code.
    ///
    /// `losses` comes from
    /// [`Trainer::fit_with_losses`](crate::Trainer::fit_with_losses),
    /// [`Trainer::fit_multi_with_losses`](crate::Trainer::fit_multi_with_losses) or
    /// [`Trainer::fit_logistic_with_losses`](crate::Trainer::fit_logistic_with_losses):
    /// the loss before training, then the one after each step. The last one is
    /// written next to its point.
    ///
    /// A good training goes down quickly, and then stays flat. If the curve still goes
    /// down at the end, more iterations or a larger learning rate can help.
    ///
    /// Without names, the axes are called "Step" and "Loss".
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    /// let (model, losses) = Trainer::new().fit_logistic_with_losses(&visits, &bought)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Loss during training")
    ///     .y_label("Log loss")
    ///     .loss_to_svg(&losses)?;
    /// // std::fs::write("loss.svg", svg) saves the image.
    /// # assert!(svg.contains("Loss during training"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn loss_to_svg(&self, losses: &[f64]) -> Result<String, Error> {
        if losses.len() < 2 {
            return Err(Error::NotEnoughData);
        }
        if losses.iter().any(|loss| !loss.is_finite()) {
            return Err(Error::NonFiniteInput);
        }
        let mut svg = String::new();
        self.or_labels("Step", "Loss")
            .draw_losses(&mut svg, losses)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_losses(&self, svg: &mut String, losses: &[f64]) -> Result<(), Failure> {
        let steps = losses.len() - 1;
        // From 0, because this is the best loss.
        let y_axis = 0.0..axis(losses.iter().copied().chain([0.0]))?.end;
        // Some space on the right, for the last point.
        let x_axis = 0.0..steps as f64 * 1.03;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let whole = |v: &f64| match v.fract() == 0.0 {
            true => format!("{v}"),
            // There is no half step.
            false => String::new(),
        };
        let mut chart = self.chart(
            &root,
            (x_axis, &whole),
            (y_axis.clone(), &|v| long_tick(*v, &y_axis)),
        )?;

        // More points than pixels would only make the file large.
        let gap = steps.div_ceil(CURVE_PIECES * 2);
        let last = (steps as f64, losses[steps]);
        let curve = losses.iter().enumerate().step_by(gap);
        let curve = curve.map(|(step, &loss)| (step as f64, loss)).chain([last]);
        chart.draw_series([PathElement::new(
            curve.collect::<Vec<_>>(),
            LINE_COLOR.stroke_width(2),
        )])?;
        for (radius, color) in [(7, WHITE), (5, LINE_COLOR)] {
            chart.draw_series([Circle::new(last, radius, color.filled())])?;
        }

        // The last loss, above its point and not outside of the graph.
        let style = TextStyle::from(("sans-serif", 14).into_font())
            .color(&TITLE_COLOR)
            .pos(Pos::new(HPos::Right, VPos::Bottom));
        let text = Text::new(short(last.1), (5, -10), style);
        chart.draw_series([EmptyElement::at(last) + text])?;

        root.present()?;
        Ok(())
    }

    /// The same plot, with these names for the axes that have none.
    fn or_labels(&self, x: &str, y: &str) -> Self {
        let or = |label: &String, name: &str| match label.is_empty() {
            true => name.to_string(),
            false => label.clone(),
        };
        Self {
            title: self.title.clone(),
            x_label: or(&self.x_label, x),
            y_label: or(&self.y_label, y),
        }
    }

    /// Draws the title, the axes and the grid.
    fn chart<'a>(
        &self,
        root: &Canvas<'a>,
        (x_axis, x_text): Axis,
        (y_axis, y_text): Axis,
    ) -> Result<Chart<'a>, Failure> {
        root.fill(&WHITE)?;
        let mut chart = ChartBuilder::on(root)
            .caption(&self.title, ("sans-serif", 24, &TITLE_COLOR))
            .margin(20)
            .x_label_area_size(50)
            .y_label_area_size(70)
            .build_cartesian_2d(x_axis, y_axis)?;
        chart
            .configure_mesh()
            .x_desc(&self.x_label)
            .y_desc(&self.y_label)
            .x_label_formatter(&x_text)
            .y_label_formatter(&y_text)
            .label_style(("sans-serif", 14, &TEXT_COLOR))
            .axis_style(GRID_COLOR)
            .bold_line_style(GRID_COLOR)
            .light_line_style(TRANSPARENT)
            .draw()?;
        Ok(chart)
    }
}

fn legend(chart: &mut Chart, position: SeriesLabelPosition) -> Result<(), Failure> {
    chart
        .configure_series_labels()
        .position(position)
        .label_font(("sans-serif", 14, &TEXT_COLOR))
        .background_style(WHITE)
        .draw()?;
    Ok(())
}

/// The range of an axis: all the values, with 5% of space on both sides.
fn axis(values: impl Iterator<Item = f64>) -> Result<Range<f64>, Error> {
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in values {
        if !v.is_finite() {
            return Err(Error::Drawing);
        }
        min = min.min(v);
        max = max.max(v);
    }
    let space = if max > min {
        (max - min) * 0.05
    } else if min != 0.0 {
        min.abs() * 0.05
    } else {
        1.0
    };
    let range = (min - space)..(max + space);
    // Values close to the limits of f64 cannot be drawn.
    if (range.end - range.start).is_finite() {
        Ok(range)
    } else {
        Err(Error::Drawing)
    }
}

/// A number with about 4 digits that matter, without useless zeros.
fn short(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let digits = value.abs().log10().floor();
    if !(-5.0..9.0).contains(&digits) {
        return format!("{value:.3e}");
    }
    let decimals = (3.0 - digits).max(0.0) as usize;
    let text = format!("{value:.decimals$}");
    if decimals > 0 {
        let text = text.trim_end_matches('0').trim_end_matches('.');
        return text.to_string();
    }
    text
}

/// Like [`tick`], but writes millions as `50M`. Longer numbers would cover the name of
/// the vertical axis.
fn long_tick(value: f64, axis: &Range<f64>) -> String {
    match axis.start.abs().max(axis.end.abs()) {
        1e6..1e9 => tick(value / 1e6, &(axis.start / 1e6..axis.end / 1e6)) + "M",
        _ => tick(value, axis),
    }
}

/// The text of a number on an axis, with only the decimals that are needed.
fn tick(value: f64, axis: &Range<f64>) -> String {
    let span = axis.end - axis.start;
    if axis.start.abs().max(axis.end.abs()) >= 1e8 || span < 1e-4 {
        return format!("{value:.2e}");
    }
    let decimals = (2.0 - span.log10().floor()).max(0.0) as usize;
    let text = format!("{value:.decimals$}");
    let text = if decimals > 0 {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        &text
    };
    if text == "-0" { "0" } else { text }.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: [f64; 3] = [1.0, 2.0, 3.0];
    const Y: [f64; 3] = [2.0, 4.0, 6.0];

    fn count_points(svg: &str) -> usize {
        svg.lines()
            .filter(|l| l.contains("<circle") && l.contains("#257DE0"))
            .count()
    }

    #[test]
    fn draws_every_point_and_the_labels() {
        let plot = Plot::new()
            .title("Sizes < 10 & more")
            .x_label("Size")
            .y_label("Cost");
        let svg = plot.to_svg(&X, &Y, None).unwrap();
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert_eq!(count_points(&svg), 3);
        for text in ["Sizes &lt; 10 &amp; more", "Size", "Cost"] {
            assert!(svg.contains(text), "{text}");
        }
    }

    #[test]
    fn draws_the_line_only_with_a_model() {
        let model = Model {
            theta0: 0.0,
            theta1: 2.0,
        };
        let with_line = Plot::new().to_svg(&X, &Y, Some(&model)).unwrap();
        let without_line = Plot::new().to_svg(&X, &Y, None).unwrap();
        assert!(with_line.contains("#F47230") && with_line.contains("Regression line"));
        assert!(!without_line.contains("#F47230"));
    }

    #[test]
    fn rejects_a_model_that_cannot_be_drawn() {
        let model = Model {
            theta0: f64::NAN,
            theta1: f64::INFINITY,
        };
        assert_eq!(
            Plot::new().to_svg(&X, &Y, Some(&model)),
            Err(Error::Drawing)
        );
    }

    #[test]
    fn draws_unusual_values() {
        let cases: [[f64; 2]; 6] = [
            [-5.0, -1.0],
            [3.0, 3.0],
            [0.0, 0.0],
            [1e-9, 2e-9],
            [1e15, 3e15],
            [2000.0, 2020.0],
        ];
        for values in cases {
            assert_eq!(
                count_points(&Plot::new().to_svg(&values, &values, None).unwrap()),
                2,
                "{values:?}"
            );
        }
    }

    #[test]
    fn rejects_data_that_cannot_be_drawn() {
        assert_eq!(
            Plot::new().to_svg(&[], &[], None),
            Err(Error::NotEnoughData)
        );
        let huge = [f64::MIN, f64::MAX];
        assert_eq!(Plot::new().to_svg(&huge, &huge, None), Err(Error::Drawing));
    }

    #[test]
    fn draws_the_estimates_of_several_inputs() {
        let model = |theta0| MultiModel {
            theta0,
            thetas: vec![2.0, 1.0],
        };
        let x = [[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]];
        let y = [5.0, 5.0, 12.0];
        let svg = Plot::new().multi_to_svg(&x, &y, &model(0.0)).unwrap();
        // Three points, and one in the legend.
        assert_eq!(count_points(&svg), 4);
        for text in ["Real value", "Estimate", "Perfect estimate", "#F47230"] {
            assert!(svg.contains(text), "{text}");
        }
        let millions = y.map(|y| y * 1e6);
        let plot = Plot::new().x_label("Price");
        let svg = plot.multi_to_svg(&x, &millions, &model(0.0)).unwrap();
        assert!(svg.contains("10M") && svg.contains("Price") && !svg.contains("Real value"));
    }

    #[test]
    fn rejects_estimates_that_cannot_be_drawn() {
        let draw = |x: &[Vec<f64>], y: &[f64], theta0| {
            let thetas = vec![2.0, 1.0];
            Plot::new()
                .multi_to_svg(x, y, &MultiModel { theta0, thetas })
                .unwrap_err()
        };
        let two = [vec![1.0, 2.0], vec![2.0, 1.0]];
        let three = [vec![1.0; 3], vec![2.0; 3]];
        let mismatch = Error::InputCountMismatch {
            expected: 2,
            found: 3,
        };
        assert_eq!(draw(&three, &[1.0, 2.0], 0.0), mismatch);
        assert_eq!(draw(&[], &[], 0.0), Error::NotEnoughData);
        assert_eq!(draw(&two, &[1.0, 2.0], f64::NAN), Error::Drawing);
    }

    const VISITS: [[f64; 1]; 6] = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    const BOUGHT: [f64; 6] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];

    #[test]
    fn draws_the_curve_of_logistic_regression() {
        let model = LogisticModel {
            theta0: -4.0,
            thetas: vec![1.0],
        };
        let plot = Plot::new().x_label("Visits");
        let svg = plot
            .logistic_to_svg(&VISITS, &BOUGHT, Some(&model))
            .unwrap();
        // Six points, and one in the legend.
        assert_eq!(count_points(&svg), 7);
        for text in [
            "Visits",
            "Probability of yes",
            "Limit of 50%",
            "100%",
            "#F47230",
        ] {
            assert!(svg.contains(text), "{text}");
        }
        let without = plot.logistic_to_svg(&VISITS, &BOUGHT, None).unwrap();
        assert_eq!(count_points(&without), 6);
        assert!(!without.contains("#F47230") && !without.contains("Limit"));
        // A name from the user replaces the default one.
        let named = plot
            .y_label("Chance")
            .logistic_to_svg(&VISITS, &BOUGHT, None);
        let named = named.unwrap();
        assert!(named.contains("Chance") && !named.contains("Probability of yes"));
    }

    #[test]
    fn rejects_a_curve_that_cannot_be_drawn() {
        let model = |theta0, inputs| LogisticModel {
            theta0,
            thetas: vec![1.0; inputs],
        };
        let draw = |x: &[Vec<f64>], y: &[f64], model: &LogisticModel| {
            Plot::new().logistic_to_svg(x, y, Some(model)).unwrap_err()
        };
        let mismatch = Error::InputCountMismatch {
            expected: 1,
            found: 2,
        };
        let one = [vec![1.0], vec![2.0]];
        let two = [vec![1.0, 2.0], vec![2.0, 1.0]];
        assert_eq!(draw(&two, &[0.0, 1.0], &model(0.0, 2)), mismatch);
        assert_eq!(draw(&one, &[0.0, 1.0], &model(0.0, 2)), mismatch);
        assert_eq!(
            draw(&one, &[0.0, 3.0], &model(0.0, 1)),
            Error::InvalidAnswer { index: 1 }
        );
        assert_eq!(draw(&one, &[0.0, 1.0], &model(f64::NAN, 1)), Error::Drawing);
    }

    #[test]
    fn draws_the_loss_of_each_step() {
        let svg = Plot::new().loss_to_svg(&[0.693, 0.41, 0.3614]).unwrap();
        for text in ["Step", "Loss", "0.3614", "#F47230"] {
            assert!(svg.contains(text), "{text}");
        }
        let svg = Plot::new().loss_to_svg(&[5.4e7, 1e7, 34_325.0]).unwrap();
        assert!(svg.contains("50M") && !svg.contains("50000000"));
        // A long training does not make a large file.
        let losses: Vec<f64> = (0..10_001).map(|i| 1e9 / f64::from(i + 1)).collect();
        let svg = Plot::new().y_label("MSE").loss_to_svg(&losses).unwrap();
        assert!(svg.contains("MSE") && svg.len() < 30_000, "{}", svg.len());
        for losses in [vec![0.0, 0.0], vec![1e-9, 1e-12], vec![5.0; 3]] {
            assert!(Plot::new().loss_to_svg(&losses).is_ok(), "{losses:?}");
        }
    }

    #[test]
    fn rejects_losses_that_cannot_be_drawn() {
        let draw = |losses: &[f64]| Plot::new().loss_to_svg(losses).unwrap_err();
        assert_eq!(draw(&[]), Error::NotEnoughData);
        assert_eq!(draw(&[1.0]), Error::NotEnoughData);
        assert_eq!(draw(&[1.0, f64::INFINITY]), Error::NonFiniteInput);
        assert_eq!(draw(&[f64::MAX, 1.0]), Error::Drawing);
    }

    #[test]
    fn short_numbers_keep_what_matters() {
        for (value, text) in [
            (0.361_42, "0.3614"),
            (0.000_123_456, "0.0001235"),
            (184.7919, "184.8"),
            (2.0, "2"),
            (34_148.0, "34148"),
            (1.5e12, "1.500e12"),
        ] {
            assert_eq!(short(value), text);
        }
    }

    #[test]
    fn ticks_show_only_needed_decimals() {
        assert_eq!(tick(250_000.0, &(0.0..300_000.0)), "250000");
        assert_eq!(tick(0.1 + 0.2, &(0.0..1.0)), "0.3");
        assert_eq!(tick(-0.0, &(-1.0..1.0)), "0");
    }
}
