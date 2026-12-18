//! The graph of a cross-validation.

use super::curve::{free_corner, inside};
use super::*;
use crate::Scores;

/// How far from most of the means the others can be, to be inside of the graph. This many
/// times the height that most of them need.
const NEAR: f64 = 3.0;
/// Half the width of the ends of a deviation, in pixels.
const END: i32 = 5;

impl Plot {
    /// Draws the scores of several choices, such as the degrees of a curve, and returns the
    /// SVG code.
    ///
    /// Each point is the mean of one [`Scores`], and `names` has its name. The vertical
    /// line through it is the deviation: the longer it is, the more the score depends on
    /// luck. Two points with lines that overlap a lot are equally good, so take the simpler
    /// choice.
    ///
    /// From left to right, the choices should go from simple to complicated. For a score
    /// such as R², the points then first go up, because the model gets better. Where they
    /// go down again, [overfitting](crate#is-the-model-good) starts. For a loss, it is the
    /// other way around.
    ///
    /// The graph shows the place where most of the choices are. A choice that is much worse
    /// is outside of it, and the line goes towards it. Otherwise, all the good ones would look
    /// the same.
    ///
    /// Without names, the axes are called "Choice" and "Score".
    ///
    /// ```
    /// use ml_regression::{Folds, Plot, Trainer};
    ///
    /// let x: Vec<f64> = (0..40).map(|i| f64::from(i) / 10.0).collect();
    /// let y: Vec<f64> = x
    ///     .iter()
    ///     .map(|x| x * (x - 2.0) * (x - 4.0) + (x * 70.0).sin() * 0.3)
    ///     .collect();
    /// let folds = Folds::new(&x, &y, 5)?;
    ///
    /// let (mut names, mut scores) = (Vec::new(), Vec::new());
    /// for degree in 1..=8 {
    ///     names.push(degree.to_string());
    ///     scores.push(folds.scores(|data| {
    ///         let model = Trainer::new().fit_polynomial(&data.train_x, &data.train_y, degree)?;
    ///         model.r_squared(&data.test_x, &data.test_y)
    ///     })?);
    /// }
    ///
    /// let svg = Plot::new()
    ///     .title("Which degree is the best?")
    ///     .x_label("Degree")
    ///     .y_label("R² on new data")
    ///     .scores_to_svg(&names, &scores)?;
    /// // std::fs::write("degrees.svg", svg) saves the image.
    /// # assert!(svg.contains("Which degree is the best?"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn scores_to_svg<S: AsRef<str>>(
        &self,
        names: &[S],
        scores: &[Scores],
    ) -> Result<String, Error> {
        self.check_colors()?;
        if names.len() != scores.len() {
            return Err(Error::LengthMismatch {
                x: names.len(),
                y: scores.len(),
            });
        }
        if scores.is_empty() || scores.iter().any(|scores| scores.values.is_empty()) {
            return Err(Error::NotEnoughData);
        }
        let points = scores.iter().map(|s| (s.mean(), s.deviation()));
        let points: Vec<(f64, f64)> = points.collect();
        if points
            .iter()
            .any(|(mean, deviation)| !mean.is_finite() || !deviation.is_finite())
        {
            return Err(Error::NonFiniteInput);
        }
        let names: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
        let mut svg = String::new();
        self.or_labels("Choice", "Score")
            .draw_scores(&mut svg, &names, &points)
            .map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_scores(
        &self,
        svg: &mut String,
        names: &[&str],
        points: &[(f64, f64)],
    ) -> Result<(), Failure> {
        let y_axis = score_axis(points)?;
        let x_axis = -0.5..points.len() as f64 - 0.5;
        let name = |v: &f64| {
            // There is nothing between two choices.
            let index = (v.fract() == 0.0 && *v >= 0.0).then_some(*v as usize);
            let name = index.and_then(|index| names.get(index));
            name.map_or(String::new(), |name| name.to_string())
        };
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        let mut chart = self.chart(
            &root,
            (x_axis.clone(), &name),
            (y_axis.clone(), &|v| long_tick(*v, &y_axis)),
        )?;

        let (light, color) = (self.data(), self.model());
        let shown = |v: f64| v.clamp(y_axis.start, y_axis.end);
        let places = || (0..).map(f64::from).zip(points.iter().copied());
        let deviations = places().flat_map(|(x, (mean, deviation))| {
            let ends = [mean - deviation, mean + deviation];
            let middle = PathElement::new(ends.map(|y| (x, shown(y))), light.stroke_width(2));
            // An end that is cut has no mark.
            let marks = ends.into_iter().filter(|y| shown(*y) == *y).map(move |y| {
                let mark = PathElement::new([(-END, 0), (END, 0)], light.stroke_width(2));
                EmptyElement::at((x, y)) + mark
            });
            let visible = shown(ends[0]) < shown(ends[1]);
            let marks: Vec<_> = marks.filter(|_| visible).collect();
            visible.then_some((middle, marks))
        });
        let (middles, marks): (Vec<_>, Vec<_>) = deviations.unzip();
        chart
            .draw_series(middles)?
            .label("Deviation")
            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], light.stroke_width(2)));
        chart.draw_series(marks.into_iter().flatten())?;

        let means: Vec<(f64, f64)> = places().map(|(x, (mean, _))| (x, mean)).collect();
        let lines = inside(&means, &y_axis)
            .into_iter()
            .map(|part| PathElement::new(part, color.stroke_width(2)));
        chart.draw_series(lines)?;
        let visible = || means.iter().filter(|(_, y)| y_axis.contains(y));
        for (radius, color) in [(7, WHITE), (5, color)] {
            let circles = visible().map(|&p| Circle::new(p, radius, color.filled()));
            chart.draw_series(circles)?;
        }
        // Draws nothing more: it only adds the points to the legend.
        chart
            .draw_series(std::iter::empty::<Circle<(f64, f64), i32>>())?
            .label("Mean")
            .legend(move |(x, y)| Circle::new((x + 10, y), 5, color.filled()));

        let taken = places().flat_map(|(x, (mean, deviation))| {
            [mean - deviation, mean, mean + deviation].map(|y| {
                let part = |v: f64, axis: &Range<f64>| (v - axis.start) / (axis.end - axis.start);
                (part(x, &x_axis), part(y, &y_axis))
            })
        });
        let taken = taken.filter(|(_, y)| (0.0..=1.0).contains(y));
        legend(&mut chart, free_corner(taken))?;

        root.present()?;
        Ok(())
    }
}

/// The range of the scores, around the place where at least half of the means are close
/// together.
fn score_axis(points: &[(f64, f64)]) -> Result<Range<f64>, Error> {
    let mut means: Vec<f64> = points.iter().map(|p| p.0).collect();
    means.sort_by(f64::total_cmp);
    // With fewer than 3, nobody knows which one is the strange one.
    let most = means.len().div_ceil(2).max(3).min(means.len());
    let groups = means.windows(most).map(|group| (group[0], group[most - 1]));
    let narrowest = groups.min_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)));
    let (first, last) = narrowest.unwrap_or_default();
    let near = match last - first {
        // They are all the same, which tells nothing about the others.
        0.0 => f64::INFINITY,
        width => width * NEAR,
    };
    means.retain(|mean| (first - near..=last + near).contains(mean));
    let (low, high) = (means[0], means[means.len() - 1]);
    // A large deviation must not make the rest look flat.
    let space = if high > low { high - low } else { f64::MAX };
    let ends = points
        .iter()
        .filter(|(mean, _)| (low..=high).contains(mean))
        .flat_map(|&(mean, deviation)| {
            [
                (mean - deviation).max(low - space),
                (mean + deviation).min(high + space),
            ]
        });
    axis(ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(means: &[f64], deviation: f64) -> Vec<Scores> {
        let both = |mean: &f64| vec![mean - deviation, mean + deviation];
        let scores = means.iter().map(both).map(|values| Scores { values });
        scores.collect()
    }

    fn circles(svg: &str) -> usize {
        let circle = |line: &&str| line.contains("<circle") && line.contains("#F47230");
        svg.lines().filter(circle).count()
    }

    #[test]
    fn draws_every_choice() {
        let names = ["line", "curve", "wild"];
        let plot = Plot::new().y_label("R²");
        let svg = plot
            .scores_to_svg(&names, &scores(&[0.5, 0.9, 0.7], 0.05))
            .unwrap();
        // With the one in the legend.
        assert_eq!(circles(&svg), 4);
        for text in ["line", "curve", "wild", "R²", "Choice", "Mean", "Deviation"] {
            assert!(svg.contains(text), "{text}");
        }
    }

    #[test]
    fn a_terrible_choice_does_not_hide_the_others() {
        let means = [0.2, 0.65, 0.87, 0.89, 0.87, -0.5, -9974.0];
        let points = means.map(|mean| (mean, 0.02));
        let range = score_axis(&points).unwrap();
        assert!(range.start > 0.0 && range.end < 1.2, "{range:?}");
        let names = ["1", "2", "3", "4", "6", "10", "15"];
        let svg = Plot::new().scores_to_svg(&names, &scores(&means, 0.02));
        assert_eq!(circles(&svg.unwrap()), 6);

        // For a loss, it is far above the others.
        let range = score_axis(&[(5.0, 1.0), (4.0, 900.0), (6.0, 1.0), (1e6, 1e6)]).unwrap();
        assert!(range.start > 1.0 && range.end < 9.0, "{range:?}");
        // Three choices are always shown.
        let range = score_axis(&[(0.5, 0.0), (0.9, 0.0), (0.901, 0.0)]).unwrap();
        assert!(range.contains(&0.5));
    }

    #[test]
    fn draws_unusual_scores() {
        for (means, deviation) in [
            (vec![0.9], 0.1),
            (vec![0.9], 0.0),
            (vec![0.0; 3], 0.0),
            (vec![1.0; 6], 0.2),
            (vec![1e12, 2e12, 4e12, -1e15], 1e11),
            ((0..40).map(f64::from).collect(), 2.0),
        ] {
            let names: Vec<String> = (0..means.len()).map(|i| i.to_string()).collect();
            let svg = Plot::new().scores_to_svg(&names, &scores(&means, deviation));
            assert!(svg.is_ok(), "{means:?}: {svg:?}");
        }
    }

    #[test]
    fn explains_what_cannot_be_drawn() {
        let draw = |names: &[&str], scores: &[Scores]| Plot::new().scores_to_svg(names, scores);
        let two = scores(&[1.0, 2.0], 0.1);
        assert_eq!(
            draw(&["a"], &two),
            Err(Error::LengthMismatch { x: 1, y: 2 })
        );
        assert_eq!(draw(&[], &[]), Err(Error::NotEnoughData));
        assert_eq!(
            draw(&["a"], &[Scores::default()]),
            Err(Error::NotEnoughData)
        );
        let broken = scores(&[f64::NAN], 0.0);
        assert_eq!(draw(&["a"], &broken), Err(Error::NonFiniteInput));
        let wrong = Plot::new().model_color("tea");
        let error = Error::InvalidColor { part: "model" };
        assert_eq!(wrong.scores_to_svg(&["a", "b"], &two), Err(error));
    }
}
