//! The graphs in 3D: a surface over two inputs, or over two thetas.

use super::*;
use plotters::coord::CoordTranslate;
use plotters::coord::cartesian::Cartesian3d;

type Point3 = (f64, f64, f64);
type Chart3d<'a> =
    ChartContext<'a, SVGBackend<'a>, Cartesian3d<RangedCoordf64, RangedCoordf64, RangedCoordf64>>;

/// How many pieces a side of a surface has.
const PIECES: usize = 24;
/// More points would cover each other, and make a large file.
const MOST_POINTS: usize = 2000;
/// The loss of logistic regression is calculated with at most this many rows.
const LOSS_ROWS: usize = 5_000;
/// The path of the training is drawn with at most this many points.
const PATH_POINTS: usize = 300;
/// How much of the loss is shown above the start of the training.
const ABOVE_START: f64 = 1.2;

/// Something to draw in 3D. The things far away are drawn first, so that the ones in
/// front cover them.
enum Item {
    Face([Point3; 4], RGBColor),
    /// A line from a point to the surface.
    Stem([Point3; 2]),
    Dot(Point3, RGBColor),
}

/// A name in the legend, and its mark.
struct Label {
    name: String,
    mark: Mark,
}

#[derive(Clone, Copy)]
enum Mark {
    Dot(RGBColor),
    Line(RGBColor),
    Face(RGBColor),
}

/// What all 3D graphs have: the axes, the things in the space, the lines that are drawn
/// over everything, and the legend.
struct Scene {
    axes: [Range<f64>; 3],
    items: Vec<Item>,
    /// Lines that must always be seen, such as the path of the training.
    over: Vec<(Vec<Point3>, ShapeStyle)>,
    /// Points that must always be seen.
    over_dots: Vec<(Point3, RGBColor)>,
    labels: Vec<Label>,
    /// How the numbers of the vertical axis are written.
    percent: bool,
}

/// The two inputs on the axes of a graph, and the value of the other ones.
struct Chosen {
    first: usize,
    second: usize,
    /// The average of each input. The inputs that are not on the axes keep it.
    means: Vec<f64>,
    ranges: [Range<f64>; 2],
}

impl Plot {
    /// Sets the name of the third axis of the 3D graphs, which goes into the depth.
    pub fn z_label(mut self, label: impl Into<String>) -> Self {
        self.z_label = label.into();
        self
    }

    /// Sets the angle from which the 3D graphs are seen, in degrees.
    ///
    /// `turn` turns the graph around its vertical axis, and `tilt` shows it more from
    /// above. The default is -40 and 20. A picture cannot be turned with the mouse, so
    /// another angle can show what is hidden.
    pub fn view_3d(mut self, turn: i32, tilt: i32) -> Self {
        self.view = (turn, tilt);
        self
    }

    /// Chooses the two inputs on the axes of the 3D graphs of models with several
    /// inputs, counting from 0. The default is the first two.
    ///
    /// A graph in 3D can only show two inputs. The other ones keep their average value.
    pub fn inputs_3d(mut self, first: usize, second: usize) -> Self {
        self.inputs = (first, second);
        self
    }

    /// Draws a linear regression with two or more inputs in 3D, and returns the SVG
    /// code.
    ///
    /// The model is a flat surface: the estimate for each pair of inputs. The data are
    /// the points, and a line goes from each point to the surface: this is its error.
    /// The closer the points are to the surface, the better the model.
    ///
    /// With more than two inputs, choose which ones are on the axes with
    /// [`Plot::inputs_3d`]. The other ones keep their average, so the points are farther
    /// from the surface than the real estimates.
    ///
    /// Without names, the axes are called "Input 1", "Input 2" and "Estimate". See
    /// [`Plot::x_label`], [`Plot::z_label`] and [`Plot::y_label`].
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// // The size and the number of rooms of each home, and its price.
    /// let homes = [[30.0, 1.0], [50.0, 2.0], [80.0, 3.0], [95.0, 3.0], [120.0, 5.0]];
    /// let prices = [110.0, 170.0, 265.0, 290.0, 400.0];
    /// let model = Trainer::new().fit_multi(&homes, &prices)?;
    ///
    /// let svg = Plot::new()
    ///     .title("Home prices")
    ///     .x_label("Size")
    ///     .z_label("Rooms")
    ///     .y_label("Price")
    ///     .plane_3d_to_svg(&homes, &prices, &model)?;
    /// // std::fs::write("plane.svg", svg) saves the image.
    /// # assert!(svg.contains("Rooms"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn plane_3d_to_svg<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        model: &MultiModel,
    ) -> Result<String, Error> {
        self.check_colors()?;
        let chosen = self.chosen(x, y, model.thetas.len())?;
        let estimate = |u: f64, v: f64| model.estimate(&chosen.row(u, v)).ok();
        let faces = self.surface(&chosen.ranges, &estimate)?;
        let heights = faces.iter().flat_map(|(corners, _)| corners.map(|c| c.1));
        let axes = [
            chosen.ranges[0].clone(),
            axis(y.iter().copied().chain(heights))?,
            chosen.ranges[1].clone(),
        ];

        let mut items = faces_to_items(faces, self.model());
        for (row, &y) in drawn(x, y) {
            let (u, v) = (row[chosen.first], row[chosen.second]);
            let point = (u, y, v);
            let surface = estimate(u, v).ok_or(Error::Drawing)?;
            items.push(Item::Stem([point, (u, surface, v)]));
            items.push(Item::Dot(point, self.data()));
        }
        let scene = Scene {
            axes,
            items,
            over: Vec::new(),
            over_dots: Vec::new(),
            labels: vec![
                label("Data", Mark::Dot(self.data())),
                label("Model", Mark::Face(self.model())),
                label("Error", Mark::Line(TEXT_COLOR)),
            ],
            percent: false,
        };
        let (first, second) = (chosen.first + 1, chosen.second + 1);
        self.or_labels_3d(
            &format!("Input {first}"),
            &format!("Input {second}"),
            "Estimate",
        )
        .draw_scene(scene)
    }

    /// Draws a logistic regression with two or more inputs in 3D, and returns the SVG
    /// code.
    ///
    /// The model is a surface that rises from 0% to 100%: the probability of yes for
    /// each pair of inputs. The rows that are yes are at the top, and the ones that are
    /// no at the bottom. The gray line on the surface is the limit of 50%, where the
    /// answer of the model changes.
    ///
    /// See [`Plot::plane_3d_to_svg`] for the inputs and the names of the axes. Without a
    /// name, the vertical axis is called "Probability of yes".
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// // Visits to a shop and minutes spent there, and whether the customer bought.
    /// let customers = [[1.0, 3.0], [2.0, 12.0], [3.0, 4.0], [3.0, 15.0], [6.0, 8.0], [7.0, 5.0], [8.0, 10.0]];
    /// let bought = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let model = Trainer::new().fit_logistic(&customers, &bought)?;
    ///
    /// let svg = Plot::new()
    ///     .x_label("Visits")
    ///     .z_label("Minutes")
    ///     .logistic_3d_to_svg(&customers, &bought, &model)?;
    /// # assert!(svg.contains("Limit of 50%"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn logistic_3d_to_svg<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        model: &LogisticModel,
    ) -> Result<String, Error> {
        self.check_colors()?;
        check_answers(y)?;
        let chosen = self.chosen(x, y, model.thetas.len())?;
        let probability = |u: f64, v: f64| model.probability(&chosen.row(u, v)).ok();
        let faces = self.surface(&chosen.ranges, &probability)?;
        let mut items = faces_to_items(faces, self.model());
        let no = TEXT_COLOR;
        for (row, &y) in drawn(x, y) {
            let point = (row[chosen.first], y, row[chosen.second]);
            items.push(Item::Dot(point, if y == 1.0 { self.data() } else { no }));
        }
        let limit = limit_of_half(model, &chosen);
        let scene = Scene {
            axes: [chosen.ranges[0].clone(), 0.0..1.0, chosen.ranges[1].clone()],
            items,
            over: vec![(limit, TITLE_COLOR.stroke_width(2))],
            over_dots: Vec::new(),
            labels: vec![
                label("Yes", Mark::Dot(self.data())),
                label("No", Mark::Dot(no)),
                label("Probability of yes", Mark::Face(self.model())),
                label("Limit of 50%", Mark::Line(TITLE_COLOR)),
            ],
            percent: true,
        };
        let (first, second) = (chosen.first + 1, chosen.second + 1);
        let names = (format!("Input {first}"), format!("Input {second}"));
        self.or_labels_3d(&names.0, &names.1, "Probability of yes")
            .draw_scene(scene)
    }

    /// Draws the loss of a linear regression with one input for every `theta0` and
    /// `theta1` around the model, and the path of the training, and returns the SVG
    /// code.
    ///
    /// The loss has the shape of a bowl, and the best model is at its bottom. Gradient
    /// descent starts at 0 and 0, and goes down the bowl step by step. `path` comes
    /// from [`Trainer::fit_with_path`](crate::Trainer::fit_with_path), and its last
    /// model is the trained one. A path with only the model draws the bowl around it.
    ///
    /// Without names, the axes are called "theta0", "theta1" and "Mean squared error".
    /// The loss far above the start of the training is cut, so that the bottom stays
    /// visible.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let sizes = [30.0, 50.0, 80.0, 95.0, 120.0];
    /// let prices = [110.0, 170.0, 265.0, 290.0, 400.0];
    /// let (_, path) = Trainer::new().fit_with_path(&sizes, &prices)?;
    ///
    /// let svg = Plot::new()
    ///     .title("How training finds the best line")
    ///     .loss_3d_to_svg(&sizes, &prices, &path)?;
    /// # assert!(svg.contains("Training"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn loss_3d_to_svg(&self, x: &[f64], y: &[f64], path: &[Model]) -> Result<String, Error> {
        self.check_colors()?;
        check_data(x, y)?;
        // The mean squared error only needs these means, so a point of the surface does
        // not need all the rows.
        let m = x.len() as f64;
        let mean = |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>() / m;
        let (x_mean, y_mean) = (mean(&mut x.iter().copied()), mean(&mut y.iter().copied()));
        let x_var = mean(&mut x.iter().map(|x| (x - x_mean).powi(2)));
        let y_var = mean(&mut y.iter().map(|y| (y - y_mean).powi(2)));
        let both = mean(&mut x.iter().zip(y).map(|(x, y)| (x - x_mean) * (y - y_mean)));
        let loss = |theta0: f64, theta1: f64| {
            let center = theta0 + theta1 * x_mean - y_mean;
            let loss = center * center + theta1 * theta1 * x_var - 2.0 * theta1 * both + y_var;
            Some(loss.max(0.0))
        };
        let thetas: Vec<(f64, f64)> = path.iter().map(|m| (m.theta0, m.theta1)).collect();
        self.or_labels_3d("theta0", "theta1", "Mean squared error")
            .draw_bowl(&thetas, &loss)
    }

    /// Like [`Plot::loss_3d_to_svg`], for a logistic regression with one input. `path`
    /// comes from
    /// [`Trainer::fit_logistic_with_path`](crate::Trainer::fit_logistic_with_path).
    ///
    /// The loss is the log loss. With more than 5,000 rows, the surface uses 5,000 of
    /// them, taken from the whole data, so that it is drawn quickly.
    ///
    /// ```
    /// use ml_regression::{Plot, Trainer};
    ///
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    /// let (_, path) = Trainer::new().fit_logistic_with_path(&visits, &bought)?;
    ///
    /// let svg = Plot::new().log_loss_3d_to_svg(&visits, &bought, &path)?;
    /// # assert!(svg.contains("Log loss"));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn log_loss_3d_to_svg<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        path: &[LogisticModel],
    ) -> Result<String, Error> {
        self.check_colors()?;
        let inputs = check_rows(x, y)?;
        check_answers(y)?;
        for found in [inputs]
            .into_iter()
            .chain(path.iter().map(|m| m.thetas.len()))
        {
            if found != 1 {
                return Err(Error::InputCountMismatch { expected: 1, found });
            }
        }
        let rows: Vec<[f64; 1]> = drawn_up_to(x, y, LOSS_ROWS).map(|(r, _)| [r[0]]).collect();
        let answers: Vec<f64> = drawn_up_to(x, y, LOSS_ROWS).map(|(_, &y)| y).collect();
        let loss = |theta0: f64, theta1: f64| {
            let model = LogisticModel {
                theta0,
                thetas: vec![theta1],
            };
            model.log_loss(&rows, &answers).ok()
        };
        let thetas: Vec<(f64, f64)> = path.iter().map(|m| (m.theta0, m.thetas[0])).collect();
        self.or_labels_3d("theta0", "theta1", "Log loss")
            .draw_bowl(&thetas, &loss)
    }

    /// The loss around a path of thetas, and the path.
    fn draw_bowl(
        &self,
        path: &[(f64, f64)],
        loss: &dyn Fn(f64, f64) -> Option<f64>,
    ) -> Result<String, Error> {
        let Some(&end) = path.last() else {
            return Err(Error::NotEnoughData);
        };
        if path.iter().any(|(a, b)| !a.is_finite() || !b.is_finite()) {
            return Err(Error::NonFiniteInput);
        }
        // The model is in the middle, and the whole path fits around it.
        let around = |values: Vec<f64>| -> Result<Range<f64>, Error> {
            let center = values[values.len() - 1];
            let far = values
                .iter()
                .map(|v| (v - center).abs())
                .fold(0.0, f64::max);
            let space = match far {
                0.0 => center.abs().max(1.0) * 0.5,
                far => far * 1.15,
            };
            let range = (center - space)..(center + space);
            match (range.end - range.start).is_finite() {
                true => Ok(range),
                false => Err(Error::Drawing),
            }
        };
        let ranges = [
            around(path.iter().map(|p| p.0).collect())?,
            around(path.iter().map(|p| p.1).collect())?,
        ];

        // The loss far above the start is cut, so that the bottom stays visible.
        let start = loss(path[0].0, path[0].1).ok_or(Error::Drawing)?;
        let lowest = loss(end.0, end.1).ok_or(Error::Drawing)?;
        let top = (start * ABOVE_START).max(lowest + 1e-12 * lowest.abs().max(1.0));
        let cut = |a: f64, b: f64| loss(a, b).map(|loss| loss.min(top));
        let faces = self.surface(&ranges, &cut)?;
        let bottom = faces
            .iter()
            .flat_map(|(corners, _)| corners.map(|c| c.1))
            .fold(f64::INFINITY, f64::min);
        let height = bottom.min(lowest)..top;

        // A little above the surface, so that it is not hidden by it.
        let lift = (top - height.start) * 0.01;
        let gap = path.len().div_ceil(PATH_POINTS).max(1);
        let points: Vec<(f64, f64)> = path.iter().step_by(gap).copied().chain([end]).collect();
        let line = points
            .iter()
            .map(|&(a, b)| cut(a, b).map(|loss| (a, loss + lift, b)))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Drawing)?;
        let first = line[0];
        let last = line[line.len() - 1];
        let scene = Scene {
            axes: [ranges[0].clone(), height, ranges[1].clone()],
            items: faces_to_items(faces, self.model()),
            over: vec![(line, self.data().stroke_width(3))],
            over_dots: vec![(first, TEXT_COLOR), (last, self.data())],
            labels: vec![
                label("Loss", Mark::Face(self.model())),
                label("Training", Mark::Line(self.data())),
                label("Start", Mark::Dot(TEXT_COLOR)),
                label("Model", Mark::Dot(self.data())),
            ],
            percent: false,
        };
        self.draw_scene(scene)
    }

    /// Checks the data, and finds the two inputs on the axes.
    fn chosen<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64], inputs: usize) -> Result<Chosen, Error> {
        let found = check_rows(x, y)?;
        if found != inputs {
            return Err(Error::InputCountMismatch {
                expected: inputs,
                found,
            });
        }
        if inputs < 2 {
            return Err(Error::InputCountMismatch {
                expected: 2,
                found: inputs,
            });
        }
        let (first, second) = self.inputs;
        if first == second || first >= inputs || second >= inputs {
            return Err(Error::InvalidInputs {
                first,
                second,
                inputs,
            });
        }
        let column = |i: usize| x.iter().map(move |row| row.as_ref()[i]);
        let means = (0..inputs)
            .map(|i| column(i).sum::<f64>() / x.len() as f64)
            .collect();
        Ok(Chosen {
            first,
            second,
            means,
            ranges: [axis(column(first))?, axis(column(second))?],
        })
    }

    /// The pieces of a surface, each with its corners and its height from 0 to 1.
    fn surface(
        &self,
        ranges: &[Range<f64>; 2],
        height: &dyn Fn(f64, f64) -> Option<f64>,
    ) -> Result<Vec<([Point3; 4], f64)>, Error> {
        let at = |range: &Range<f64>, i: usize| {
            range.start + (range.end - range.start) * i as f64 / PIECES as f64
        };
        let mut grid = vec![vec![(0.0, 0.0, 0.0); PIECES + 1]; PIECES + 1];
        for (i, line) in grid.iter_mut().enumerate() {
            for (j, point) in line.iter_mut().enumerate() {
                let (u, v) = (at(&ranges[0], i), at(&ranges[1], j));
                let h = height(u, v)
                    .filter(|h| h.is_finite())
                    .ok_or(Error::Drawing)?;
                *point = (u, h, v);
            }
        }
        let heights = grid.iter().flatten().map(|p| p.1);
        let low = heights.clone().fold(f64::INFINITY, f64::min);
        let high = heights.fold(f64::NEG_INFINITY, f64::max);
        let mut faces = Vec::with_capacity(PIECES * PIECES);
        for i in 0..PIECES {
            for j in 0..PIECES {
                let corners = [
                    grid[i][j],
                    grid[i + 1][j],
                    grid[i + 1][j + 1],
                    grid[i][j + 1],
                ];
                let middle = corners.iter().map(|c| c.1).sum::<f64>() / 4.0;
                let part = match high > low {
                    true => (middle - low) / (high - low),
                    false => 0.5,
                };
                faces.push((corners, part));
            }
        }
        Ok(faces)
    }

    /// The same plot, with these names for the axes that have none.
    fn or_labels_3d(&self, x: &str, z: &str, y: &str) -> Self {
        let mut plot = self.or_labels(x, y);
        if plot.z_label.is_empty() {
            plot.z_label = z.to_string();
        }
        plot
    }

    fn draw_scene(&self, scene: Scene) -> Result<String, Error> {
        let mut svg = String::new();
        self.draw_3d(&mut svg, scene).map_err(|_| Error::Drawing)?;
        Ok(svg)
    }

    fn draw_3d(&self, svg: &mut String, scene: Scene) -> Result<(), Failure> {
        let Scene {
            axes,
            mut items,
            over,
            over_dots,
            labels,
            percent,
        } = scene;
        let root = SVGBackend::with_string(svg, SIZE).into_drawing_area();
        root.fill(&WHITE)?;
        let mut chart = ChartBuilder::on(&root)
            .caption(&self.title, ("sans-serif", 24, &TITLE_COLOR))
            .margin(20)
            .build_cartesian_3d(axes[0].clone(), axes[1].clone(), axes[2].clone())?;
        let (turn, tilt) = self.view;
        chart.with_projection(|mut projection| {
            projection.yaw = f64::from(turn).to_radians();
            projection.pitch = f64::from(tilt).to_radians();
            projection.scale = 0.7;
            projection.into_matrix()
        });
        let height = |v: &f64| match percent {
            true => format!("{:.0}%", v * 100.0),
            false => long_tick(*v, &axes[1]),
        };
        chart
            .configure_axes()
            .light_grid_style(TRANSPARENT)
            .bold_grid_style(GRID_COLOR)
            .axis_panel_style(RGBColor(250, 250, 250))
            .label_style(TextStyle::from(("sans-serif", 12).into_font()).color(&TEXT_COLOR))
            .x_labels(5)
            .y_labels(5)
            .z_labels(5)
            .x_formatter(&|v| tick(*v, &axes[0]))
            .y_formatter(&height)
            .z_formatter(&|v| tick(*v, &axes[2]))
            .draw()?;

        self.axis_names(&root, &chart, &axes)?;

        // The farthest first.
        let coord = chart.as_coord_spec();
        let depth = |p: &Point3| coord.projected_depth(&p.0, &p.1, &p.2);
        let middle_of = |points: &[Point3]| {
            let n = points.len() as f64;
            let sum = points
                .iter()
                .fold((0.0, 0.0, 0.0), |s, p| (s.0 + p.0, s.1 + p.1, s.2 + p.2));
            (sum.0 / n, sum.1 / n, sum.2 / n)
        };
        let mut sorted: Vec<(i32, Item)> = items
            .drain(..)
            .map(|item| {
                let place = match &item {
                    Item::Face(corners, _) => middle_of(corners),
                    Item::Stem(ends) => middle_of(ends),
                    Item::Dot(point, _) => *point,
                };
                (depth(&place), item)
            })
            .collect();
        sorted.sort_by_key(|(depth, _)| std::cmp::Reverse(*depth));

        for (_, item) in sorted {
            match item {
                Item::Face(corners, color) => {
                    chart.draw_series([Polygon::new(corners.to_vec(), color.filled())])?;
                    let outline: Vec<Point3> =
                        corners.iter().chain(&corners[..1]).copied().collect();
                    let edge = WHITE.mix(0.6).stroke_width(1);
                    chart.draw_series([PathElement::new(outline, edge)])?;
                }
                Item::Stem(ends) => {
                    let style = TEXT_COLOR.mix(0.7).stroke_width(1);
                    chart.draw_series([PathElement::new(ends.to_vec(), style)])?;
                }
                Item::Dot(point, color) => {
                    chart.draw_series([Circle::new(point, 6, WHITE.filled())])?;
                    chart.draw_series([Circle::new(point, 4, color.filled())])?;
                }
            }
        }
        for (line, style) in over {
            chart.draw_series([PathElement::new(line, style)])?;
        }
        for (point, color) in over_dots {
            chart.draw_series([Circle::new(point, 7, WHITE.filled())])?;
            chart.draw_series([Circle::new(point, 5, color.filled())])?;
        }

        // The legend only needs the names and their marks.
        for Label { name, mark } in labels {
            let annotation = chart.draw_series(std::iter::empty::<Circle<Point3, i32>>())?;
            let annotation = annotation.label(name);
            // Each mark is another type of shape.
            match mark {
                Mark::Dot(color) => {
                    annotation.legend(move |(x, y)| Circle::new((x + 10, y), 4, color.filled()))
                }
                Mark::Line(color) => annotation.legend(move |(x, y)| {
                    PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2))
                }),
                Mark::Face(color) => annotation.legend(move |(x, y)| {
                    Rectangle::new([(x + 2, y - 6), (x + 18, y + 6)], color.filled())
                }),
            };
        }
        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .label_font(("sans-serif", 14, &TEXT_COLOR))
            .background_style(WHITE.mix(0.9))
            .border_style(GRID_COLOR)
            .draw()?;
        root.present()?;
        Ok(())
    }
}

impl Plot {
    /// Writes the names of the axes next to them, outside of the graph. Where the axes
    /// are on the picture depends on the angle, so this is found from their place on
    /// the screen.
    fn axis_names(
        &self,
        root: &Canvas,
        chart: &Chart3d,
        axes: &[Range<f64>; 3],
    ) -> Result<(), Failure> {
        let coord = chart.as_coord_spec();
        let screen = |p: Point3| {
            let (x, y) = coord.translate(&p);
            (f64::from(x), f64::from(y))
        };
        let middle = |range: &Range<f64>| (range.start + range.end) / 2.0;
        let center = screen((middle(&axes[0]), middle(&axes[1]), middle(&axes[2])));
        let ends = |range: &Range<f64>| [range.start, range.end];
        let [xs, ys, zs] = axes;
        let low = ys.start;

        // Each horizontal axis: the lowest of its edges at the bottom of the graph.
        let lowest = |edges: Vec<Point3>| {
            let points = edges.into_iter().map(screen);
            points.fold(
                (0.0, f64::NEG_INFINITY),
                |a, b| if b.1 > a.1 { b } else { a },
            )
        };
        let x_edge = lowest(ends(zs).map(|z| (middle(xs), low, z)).to_vec());
        let z_edge = lowest(ends(xs).map(|x| (x, low, middle(zs))).to_vec());
        // The vertical axis: the corner most on the left, above its top.
        let corners = ends(xs)
            .into_iter()
            .flat_map(|x| ends(zs).map(move |z| (x, ys.end, z)));
        let top = corners
            .map(screen)
            .fold((f64::INFINITY, 0.0), |a, b| if b.0 < a.0 { b } else { a });

        let away = |(x, y): (f64, f64), distance: f64| {
            let (dx, dy) = (x - center.0, y - center.1);
            let length = dx.hypot(dy).max(1.0);
            (
                (x + dx / length * distance) as i32,
                (y + dy / length * distance) as i32,
            )
        };
        let style = TextStyle::from(("sans-serif", 14).into_font())
            .color(&TITLE_COLOR)
            .pos(Pos::new(HPos::Center, VPos::Center));
        for (name, place) in [
            (&self.x_label, away(x_edge, 52.0)),
            (&self.z_label, away(z_edge, 52.0)),
            (&self.y_label, (top.0 as i32, top.1 as i32 - 24)),
        ] {
            root.draw(&Text::new(name.as_str(), place, style.clone()))?;
        }
        Ok(())
    }
}

impl Chosen {
    /// A row of inputs, with these values on the two axes.
    fn row(&self, first: f64, second: f64) -> Vec<f64> {
        let mut row = self.means.clone();
        row[self.first] = first;
        row[self.second] = second;
        row
    }
}

fn label(name: &str, mark: Mark) -> Label {
    Label {
        name: name.to_string(),
        mark,
    }
}

/// The pieces of a surface, light at the bottom and strong at the top.
fn faces_to_items(faces: Vec<([Point3; 4], f64)>, color: RGBColor) -> Vec<Item> {
    faces
        .into_iter()
        .map(|(corners, part)| Item::Face(corners, blend(WHITE, color, 0.4 + 0.55 * part)))
        .collect()
}

/// A color between two others: `part` 0 is the first one, and 1 the second one.
fn blend(from: RGBColor, to: RGBColor, part: f64) -> RGBColor {
    let mix = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * part).round() as u8;
    RGBColor(mix(from.0, to.0), mix(from.1, to.1), mix(from.2, to.2))
}

/// The rows to draw: all of them, or some from everywhere if there are too many.
fn drawn<'a, R: AsRef<[f64]>>(
    x: &'a [R],
    y: &'a [f64],
) -> impl Iterator<Item = (&'a [f64], &'a f64)> {
    drawn_up_to(x, y, MOST_POINTS)
}

fn drawn_up_to<'a, R: AsRef<[f64]>>(
    x: &'a [R],
    y: &'a [f64],
    most: usize,
) -> impl Iterator<Item = (&'a [f64], &'a f64)> {
    let gap = x.len().div_ceil(most).max(1);
    x.iter().map(AsRef::as_ref).zip(y).step_by(gap)
}

/// The line on the surface where the probability is 50%, inside the graph.
fn limit_of_half(model: &LogisticModel, chosen: &Chosen) -> Vec<Point3> {
    // The other inputs only move the line.
    let mut rest = model.theta0;
    for (i, (theta, mean)) in model.thetas.iter().zip(&chosen.means).enumerate() {
        if i != chosen.first && i != chosen.second {
            rest += theta * mean;
        }
    }
    let (a, b) = (model.thetas[chosen.first], model.thetas[chosen.second]);
    let [us, vs] = &chosen.ranges;
    let steps = (0..=PIECES * 4).map(|i| i as f64 / (PIECES * 4) as f64);
    let points: Vec<Point3> = if b.abs() > a.abs() * 1e-12 && b != 0.0 {
        steps
            .map(|t| us.start + (us.end - us.start) * t)
            .map(|u| (u, 0.5, -(rest + a * u) / b))
            .collect()
    } else if a != 0.0 {
        let u = -rest / a;
        steps
            .map(|t| (u, 0.5, vs.start + (vs.end - vs.start) * t))
            .collect()
    } else {
        Vec::new()
    };
    points
        .into_iter()
        .filter(|p| us.contains(&p.0) && vs.contains(&p.2))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Trainer;

    /// Rows with a result that depends on the first two inputs, and much noise: the
    /// answers are not separated, as in real data.
    fn data(rows: usize, inputs: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
        let noise = |i: usize| ((i as f64) * 12.9898).sin() * 43758.5453 % 1.0;
        let x: Vec<Vec<f64>> = (0..rows)
            .map(|row| (0..inputs).map(|i| noise(row * 16 + i) * 100.0).collect())
            .collect();
        let y = x.iter().enumerate();
        let y =
            y.map(|(row, x)| 3.0 * x[0] - x.get(1).unwrap_or(&0.0) + 100.0 * noise(row * 16 + 15));
        let y = y.collect();
        (x, y)
    }

    fn answers(y: &[f64]) -> Vec<f64> {
        let middle = y.iter().sum::<f64>() / y.len() as f64;
        y.iter().map(|&y| f64::from(y > middle)).collect()
    }

    fn is_svg(svg: &str) -> bool {
        svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>")
    }

    #[test]
    fn draws_every_model_with_many_kinds_of_data() {
        for (rows, inputs) in [(4, 2), (50, 2), (50, 3), (200, 10), (10_000, 2)] {
            let (x, y) = data(rows, inputs);
            let model = Trainer::new().fit_multi(&x, &y).unwrap();
            let svg = Plot::new().plane_3d_to_svg(&x, &y, &model).unwrap();
            assert!(is_svg(&svg) && svg.contains("Input 1") && svg.contains("Input 2"));
            // Few points, so the file stays small.
            assert!(svg.len() < 2_000_000, "{rows}: {}", svg.len());

            let yes = answers(&y);
            let model = Trainer::new().fit_logistic(&x, &yes).unwrap();
            let plot = Plot::new().inputs_3d(inputs - 1, 0).view_3d(120, 60);
            let svg = plot.logistic_3d_to_svg(&x, &yes, &model).unwrap();
            assert!(is_svg(&svg) && svg.contains(&format!("Input {inputs}")));
        }
        // Inputs on very different scales, and very large numbers.
        let x: Vec<[f64; 2]> = (0..30)
            .map(|i| [f64::from(i) * 1e9, f64::from(i % 7) * 1e-6])
            .collect();
        let y: Vec<f64> = x.iter().map(|r| r[0] * 3.0 + r[1] * 1e12).collect();
        let model = Trainer::new().fit_multi(&x, &y).unwrap();
        assert!(Plot::new().plane_3d_to_svg(&x, &y, &model).is_ok());
    }

    #[test]
    fn draws_the_path_of_the_training() {
        for rows in [4, 100, 10_000] {
            let (x, y) = data(rows, 1);
            let x: Vec<f64> = x.iter().map(|row| row[0]).collect();
            let (_, path) = Trainer::new().fit_with_path(&x, &y).unwrap();
            let svg = Plot::new().loss_3d_to_svg(&x, &y, &path).unwrap();
            assert!(is_svg(&svg) && svg.contains("Mean squared error") && svg.contains("theta1"));
            // Only the model: the bowl is around it.
            assert!(
                Plot::new()
                    .loss_3d_to_svg(&x, &y, &path[path.len() - 1..])
                    .is_ok()
            );

            let rows: Vec<[f64; 1]> = x.iter().map(|&x| [x]).collect();
            let yes = answers(&y);
            let (_, path) = Trainer::new().fit_logistic_with_path(&rows, &yes).unwrap();
            let svg = Plot::new().log_loss_3d_to_svg(&rows, &yes, &path).unwrap();
            assert!(is_svg(&svg) && svg.contains("Log loss"));
        }
        // Answers that one input separates perfectly: the thetas grow very large.
        let x: Vec<[f64; 1]> = (0..20).map(|i| [f64::from(i)]).collect();
        let yes: Vec<f64> = (0..20).map(|i| f64::from(i >= 10)).collect();
        let (_, path) = Trainer::new().fit_logistic_with_path(&x, &yes).unwrap();
        assert!(Plot::new().log_loss_3d_to_svg(&x, &yes, &path).is_ok());
    }

    #[test]
    fn explains_what_cannot_be_drawn() {
        let (x, y) = data(20, 3);
        let model = Trainer::new().fit_multi(&x, &y).unwrap();
        let plane = |plot: Plot| plot.plane_3d_to_svg(&x, &y, &model).unwrap_err();
        for (first, second) in [(1, 1), (0, 3), (5, 0)] {
            let error = Error::InvalidInputs {
                first,
                second,
                inputs: 3,
            };
            assert_eq!(plane(Plot::new().inputs_3d(first, second)), error);
        }
        let text = plane(Plot::new().inputs_3d(0, 3)).to_string();
        assert!(text.contains("from 0 to 2"), "{text}");
        assert_eq!(
            plane(Plot::new().model_color("nope")),
            Error::InvalidColor { part: "model" }
        );

        // One input is not enough for a surface.
        let (one, y1) = data(20, 1);
        let line = Trainer::new().fit_multi(&one, &y1).unwrap();
        let mismatch = Error::InputCountMismatch {
            expected: 2,
            found: 1,
        };
        assert_eq!(Plot::new().plane_3d_to_svg(&one, &y1, &line), Err(mismatch));
        // A model with other inputs than the data.
        let two: Vec<Vec<f64>> = x.iter().map(|row| row[..2].to_vec()).collect();
        let error = Plot::new().plane_3d_to_svg(&two, &y, &model).unwrap_err();
        let mismatch = Error::InputCountMismatch {
            expected: 3,
            found: 2,
        };
        assert_eq!(error, mismatch);
        // Answers must be 0 or 1.
        let logistic = Trainer::new().fit_logistic(&x, &answers(&y)).unwrap();
        let wrong = Plot::new()
            .logistic_3d_to_svg(&x, &y, &logistic)
            .unwrap_err();
        assert!(matches!(wrong, Error::InvalidAnswer { .. }));
        // A model that cannot be calculated.
        let broken = MultiModel {
            theta0: f64::NAN,
            thetas: vec![1.0; 3],
        };
        assert_eq!(
            Plot::new().plane_3d_to_svg(&x, &y, &broken),
            Err(Error::Drawing)
        );

        let xs: Vec<f64> = one.iter().map(|row| row[0]).collect();
        assert_eq!(
            Plot::new().loss_3d_to_svg(&xs, &y1, &[]),
            Err(Error::NotEnoughData)
        );
        let nan = [Model {
            theta0: f64::NAN,
            theta1: 1.0,
        }];
        assert_eq!(
            Plot::new().loss_3d_to_svg(&xs, &y1, &nan),
            Err(Error::NonFiniteInput)
        );
        let path = [LogisticModel {
            theta0: 0.0,
            thetas: vec![1.0, 1.0],
        }];
        let yes = answers(&y);
        let mismatch = Error::InputCountMismatch {
            expected: 1,
            found: 3,
        };
        assert_eq!(
            Plot::new().log_loss_3d_to_svg(&x, &yes, &path),
            Err(mismatch)
        );
    }

    #[test]
    fn draws_with_the_chosen_colors() {
        let (x, y) = data(30, 2);
        let model = Trainer::new().fit_multi(&x, &y).unwrap();
        let svg = Plot::new()
            .data_color("navy")
            .model_color("green")
            .plane_3d_to_svg(&x, &y, &model)
            .unwrap();
        assert!(svg.contains("#1F3A78") && !svg.contains("#257DE0"));
        // The surface goes from light to the chosen color.
        assert!(svg.contains("#2E9E5B") && !svg.contains("#F47230"));
    }

    #[test]
    fn colors_go_from_one_to_the_other() {
        let (white, black) = (RGBColor(255, 255, 255), RGBColor(0, 0, 0));
        assert_eq!(blend(white, black, 0.0), white);
        assert_eq!(blend(white, black, 1.0), black);
        assert_eq!(blend(white, black, 0.5), RGBColor(128, 128, 128));
    }
}
