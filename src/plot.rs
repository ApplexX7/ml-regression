use crate::{Error, check_data};
use plotters::prelude::*;
use std::ops::Range;

const SIZE: (u32, u32) = (900, 600);
const POINT_COLOR: RGBColor = RGBColor(37, 125, 224);
const TITLE_COLOR: RGBColor = RGBColor(25, 25, 25);
const TEXT_COLOR: RGBColor = RGBColor(102, 102, 102);
const GRID_COLOR: RGBColor = RGBColor(230, 230, 230);

/// Draws data points as an SVG image.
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
    pub fn to_svg(&self, x: &[f64], y: &[f64]) -> Result<String, Error> {
        check_data(x, y)?;
        let mut svg = String::new();
        self.draw(&mut svg, x, y).map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw(
        &self,
        svg: &mut String,
        x: &[f64],
        y: &[f64],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let x_axis = axis(x.iter().copied())?;
        let y_axis = axis(y.iter().copied())?;

        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        root.fill(&WHITE)?;
        let mut chart = ChartBuilder::on(&root)
            .caption(&self.title, ("sans-serif", 24, &TITLE_COLOR))
            .margin(20)
            .x_label_area_size(50)
            .y_label_area_size(70)
            .build_cartesian_2d(x_axis.clone(), y_axis.clone())?;

        chart
            .configure_mesh()
            .x_desc(&self.x_label)
            .y_desc(&self.y_label)
            .x_label_formatter(&|v| tick(*v, &x_axis))
            .y_label_formatter(&|v| tick(*v, &y_axis))
            .label_style(("sans-serif", 14, &TEXT_COLOR))
            .axis_style(GRID_COLOR)
            .bold_line_style(GRID_COLOR)
            .light_line_style(TRANSPARENT)
            .draw()?;

        // A white ring keeps overlapping points readable.
        for (radius, color) in [(7, WHITE), (5, POINT_COLOR)] {
            let points = x.iter().zip(y);
            chart
                .draw_series(points.map(|(&x, &y)| Circle::new((x, y), radius, color.filled())))?;
        }

        root.present()?;
        Ok(())
    }
}

/// The range of an axis: all the values, with 5% of space on both sides.
fn axis(values: impl Iterator<Item = f64>) -> Result<Range<f64>, Error> {
    let (min, max) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), v| {
        (min.min(v), max.max(v))
    });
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
        let svg = plot.to_svg(&X, &Y).unwrap();
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert_eq!(count_points(&svg), 3);
        for text in ["Sizes &lt; 10 &amp; more", "Size", "Cost"] {
            assert!(svg.contains(text), "{text}");
        }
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
                count_points(&Plot::new().to_svg(&values, &values).unwrap()),
                2,
                "{values:?}"
            );
        }
    }

    #[test]
    fn rejects_data_that_cannot_be_drawn() {
        assert_eq!(Plot::new().to_svg(&[], &[]), Err(Error::NotEnoughData));
        let huge = [f64::MIN, f64::MAX];
        assert_eq!(Plot::new().to_svg(&huge, &huge), Err(Error::Drawing));
    }

    #[test]
    fn ticks_show_only_needed_decimals() {
        assert_eq!(tick(250_000.0, &(0.0..300_000.0)), "250000");
        assert_eq!(tick(0.1 + 0.2, &(0.0..1.0)), "0.3");
        assert_eq!(tick(-0.0, &(-1.0..1.0)), "0");
    }
}
