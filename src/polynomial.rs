//! Polynomial regression: a curve instead of a line.

use crate::linear::{Summary, TestSummary};
use crate::math::dot;
use crate::{Error, Loss, Losses, Split, Standardized, Trainer, check_data, r_squared};

/// The highest degree that [`Trainer::fit_polynomial`] accepts.
const HIGHEST_DEGREE: usize = 20;
/// How large the numbers of a curve may get. They cancel each other out in an estimate,
/// so with larger ones too few correct digits would be left.
const LARGEST_SUM: f64 = 1e9;

/// A curve: a polynomial with one input.
///
/// The powers of `x` quickly get too large to calculate with: for the year 2020,
/// `x^10` has 34 digits. The model therefore uses `u`, which goes from -1 to 1 on the
/// training data:
///
/// ```text
/// u = (x - center) / scale
/// y = theta0 + thetas[0] * u + thetas[1] * u² + thetas[2] * u³ + ...
/// ```
///
/// [`PolynomialModel::estimate`] does this for you. For the usual formula with `x`, see
/// [`PolynomialModel::coefficients`].
///
/// It comes from [`Trainer::fit_polynomial`].
#[derive(Debug, Clone, PartialEq)]
pub struct PolynomialModel {
    /// The middle of the training data, where `u` is 0.
    pub center: f64,
    /// Half the width of the training data.
    pub scale: f64,
    /// The estimate at the center.
    pub theta0: f64,
    /// One theta per power of `u`, starting with `u` itself.
    pub thetas: Vec<f64>,
}

impl PolynomialModel {
    /// Estimates `y` for this `x`.
    ///
    /// Stay close to the training data: outside of it, a curve quickly goes far up or
    /// down, and its estimates mean nothing. The higher the degree, the faster.
    pub fn estimate(&self, x: f64) -> f64 {
        let u = (x - self.center) / self.scale;
        // ((thetas[1] * u + thetas[0]) * u) + theta0
        let sum = self.thetas.iter().rev().fold(0.0, |sum, t| (sum + t) * u);
        self.theta0 + sum
    }

    /// The highest power of the curve: 1 is a line, 2 has one bend, 3 has up to two.
    pub fn degree(&self) -> usize {
        self.thetas.len()
    }

    /// The numbers of the usual formula `y = c[0] + c[1] * x + c[2] * x² + ...`, for
    /// example to write it down.
    ///
    /// For estimates, use [`PolynomialModel::estimate`]. If `x` is far from 0, such as a
    /// year, these numbers are huge and cancel each other out, so a calculation with
    /// them loses many digits.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let y = x.map(|x| 5.0 - 3.0 * x + 2.0 * x * x);
    /// let model = Trainer::new().fit_polynomial(&x, &y, 2)?;
    ///
    /// let c = model.coefficients();
    /// assert!((c[0] - 5.0).abs() < 1e-9);
    /// assert!((c[1] + 3.0).abs() < 1e-9);
    /// assert!((c[2] - 2.0).abs() < 1e-9);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn coefficients(&self) -> Vec<f64> {
        // The same steps as an estimate, with polynomials of x instead of numbers.
        let mut sum = vec![0.0];
        for theta in self.thetas.iter().rev().chain([&self.theta0]) {
            // (sum * (x - center) / scale) + theta
            let mut next = vec![0.0; sum.len() + 1];
            for (power, value) in sum.iter().enumerate() {
                next[power + 1] += value / self.scale;
                next[power] -= value / self.scale * self.center;
            }
            next[0] += theta;
            sum = next;
        }
        sum.truncate(self.thetas.len() + 1);
        sum
    }

    /// Measures how far the estimates are from `y`, with the [`Loss`] of your choice,
    /// like [`Model::loss`](crate::Model::loss).
    pub fn loss(&self, loss: Loss, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        check_data(x, y)?;
        Ok(loss.calculate(&self.estimate_all(x), y))
    }

    /// Mean squared error on the given points. 0 is a perfect fit.
    ///
    /// The same as [`PolynomialModel::loss`] with [`Loss::Mse`].
    pub fn mean_squared_error(&self, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        self.loss(Loss::Mse, x, y)
    }

    /// R² score on the given points, see [`Model::r_squared`](crate::Model::r_squared).
    pub fn r_squared(&self, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        check_data(x, y)?;
        r_squared(&self.estimate_all(x), y)
    }

    fn estimate_all(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.estimate(x)).collect()
    }
}

impl Trainer {
    /// Fits a curve to the points `(x[i], y[i])`, for data that does not follow a
    /// straight line.
    ///
    /// The degree is how much the curve can bend:
    ///
    /// - **1**: a line, the same one as with [`Trainer::fit`]
    /// - **2**: one bend, such as the path of a ball
    /// - **3**: up to two bends, and so on
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// // The speed of a car, and the meters it needs to stop.
    /// let speeds = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
    /// let meters = [8.0, 20.0, 36.0, 57.0, 81.0, 110.0];
    ///
    /// let model = Trainer::new().fit_polynomial(&speeds, &meters, 2)?;
    /// assert!((model.estimate(90.0) - 68.6).abs() < 0.5);
    /// assert!(model.r_squared(&speeds, &meters)? > 0.999);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// Start with 2 or 3. A higher degree is always closer to the training data, but the
    /// curve starts to follow its accidents, and gets bad on new data. This is
    /// [overfitting](crate#is-the-model-good): compare a few degrees with a [`Split`].
    ///
    /// The highest degree is 20. The data can allow less, because there must be more
    /// different values of `x` than the degree. Otherwise it fails with
    /// [`Error::InvalidDegree`], which tells the highest one for this data.
    ///
    /// # Values far from the others
    ///
    /// If one `x` is very far from all the others, only low degrees are possible. The curve
    /// would have to bend many times in the tiny part where almost all the data is, and
    /// the numbers of its formula would get too large to calculate with. With one value at
    /// 1000 and the others between 0 and 1, the highest degree is 3:
    ///
    /// ```
    /// use ml_regression::{Error, Trainer};
    ///
    /// let mut x: Vec<f64> = (0..50).map(|i| f64::from(i) / 50.0).collect();
    /// let mut y: Vec<f64> = x.iter().map(|x| (x * 6.0).sin()).collect();
    /// x.push(1000.0);
    /// y.push(1.0);
    ///
    /// let trainer = Trainer::new();
    /// assert!(trainer.fit_polynomial(&x, &y, 3).is_ok());
    /// let error = Error::InvalidDegree { degree: 4, highest: 3 };
    /// assert_eq!(trainer.fit_polynomial(&x, &y, 4), Err(error));
    ///
    /// // Without this value, all the degrees work.
    /// x.pop();
    /// y.pop();
    /// assert!(trainer.fit_polynomial(&x, &y, 20).is_ok());
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// Such a value is often a mistake in the data, such as a missing decimal point. Even
    /// with a low degree, it pulls the whole curve towards itself, so check it first. If it
    /// is correct, train without it, and only use the curve where the rest of the data is.
    ///
    /// # How it trains
    ///
    /// The powers of `x` are very similar to each other, which would make gradient
    /// descent very slow. Training therefore combines them into curves that have nothing
    /// in common (orthogonal polynomials), and converts the result back.
    ///
    /// [`Trainer::regularization`] works here too, and makes a curve smoother. It is the
    /// same as `Ridge` in scikit-learn on the standardized powers of `u`, see
    /// [`PolynomialModel`].
    pub fn fit_polynomial(
        &self,
        x: &[f64],
        y: &[f64],
        degree: usize,
    ) -> Result<PolynomialModel, Error> {
        self.fit_curve(x, y, degree, None, None)
    }

    /// Like [`Trainer::fit_polynomial`], and also returns the loss during training, see
    /// [`Trainer::fit_with_losses`].
    pub fn fit_polynomial_with_losses(
        &self,
        x: &[f64],
        y: &[f64],
        degree: usize,
    ) -> Result<(PolynomialModel, Vec<f64>), Error> {
        let mut losses = Losses::default();
        let model = self.fit_curve(x, y, degree, None, Some(&mut losses))?;
        Ok((model, losses.train))
    }

    /// Like [`Trainer::fit_polynomial`] on the training part of `data`, and also returns
    /// the loss of each step on both parts, see [`Trainer::fit_and_test`].
    ///
    /// ```
    /// use ml_regression::{Split, Trainer};
    ///
    /// let x: Vec<f64> = (0..20).map(f64::from).collect();
    /// // A curve with one bend, and some noise.
    /// let y: Vec<f64> = x.iter().map(|x| x * x + (x * 7.0).sin() * 20.0).collect();
    /// let data = Split::new(&x, &y, 0.3)?;
    ///
    /// for degree in [1, 2, 10] {
    ///     let (model, _losses) = Trainer::new().fit_polynomial_and_test(&data, degree)?;
    ///     let train = model.r_squared(&data.train_x, &data.train_y)?;
    ///     let test = model.r_squared(&data.test_x, &data.test_y)?;
    ///     println!("degree {degree}: {train:.3}, and {test:.3} on new data");
    /// }
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_polynomial_and_test(
        &self,
        data: &Split<f64>,
        degree: usize,
    ) -> Result<(PolynomialModel, Losses), Error> {
        let mut losses = Losses::default();
        let test = Some((&data.test_x[..], &data.test_y[..]));
        let losses_of = Some(&mut losses);
        let model = self.fit_curve(&data.train_x, &data.train_y, degree, test, losses_of)?;
        Ok((model, losses))
    }

    fn fit_curve(
        &self,
        x: &[f64],
        y: &[f64],
        degree: usize,
        test: Option<(&[f64], &[f64])>,
        losses: Option<&mut Losses>,
    ) -> Result<PolynomialModel, Error> {
        check_data(x, y)?;
        self.check_settings()?;

        let min = x.iter().copied().fold(f64::INFINITY, f64::min);
        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if min == max {
            return Err(Error::ConstantX);
        }
        // Halves first, because the sum of two huge numbers can be infinite.
        let (center, scale) = (min / 2.0 + max / 2.0, max / 2.0 - min / 2.0);
        let to_u = |x: &[f64]| x.iter().map(|x| (x - center) / scale).collect::<Vec<f64>>();

        let u = to_u(x);
        let mut curves = Curves::new(&u, degree)?;
        let strengths = if self.regularization > 0.0 {
            curves.align(&u, self.regularization)
        } else {
            vec![0.0; degree]
        };

        let test = match test {
            Some((x, y)) => {
                check_data(x, y)?;
                Some(TestSummary::new(curves.at(&to_u(x)), y))
            }
            None => None,
        };
        let summary = Summary::independent(&curves.columns, y);
        let (mut theta0, found) =
            self.descend_linear(&summary, &strengths, test.as_ref(), losses, None);

        // Adds the curves up, power by power.
        let mut thetas = vec![0.0; degree];
        for (theta, formula) in found.iter().zip(&curves.formulas) {
            theta0 += theta * formula[0];
            for (sum, factor) in thetas.iter_mut().zip(&formula[1..]) {
                *sum += theta * factor;
            }
        }
        if !theta0.is_finite() || thetas.iter().any(|theta| !theta.is_finite()) {
            return Err(Error::Diverged);
        }
        Ok(PolynomialModel {
            center,
            scale,
            theta0,
            thetas,
        })
    }
}

/// Curves with the degrees 1, 2, 3 and so on, which have nothing in common on the
/// training data: the mean of the product of two of them is 0. Each one has mean 0 and
/// standard deviation 1. Gradient descent then learns all their thetas equally fast.
struct Curves {
    /// The values of each curve for the training data.
    columns: Vec<Standardized>,
    /// Each curve as `formula[0] + formula[1] * u + formula[2] * u² + ...`
    formulas: Vec<Vec<f64>>,
}

impl Curves {
    /// Each curve is the one before times `u`, without what it has in common with all
    /// the earlier ones (Gram-Schmidt).
    fn new(u: &[f64], degree: usize) -> Result<Self, Error> {
        let m = u.len() as f64;
        let invalid = |highest| Error::InvalidDegree { degree, highest };
        // It also helps to find the highest degree if the one of the user is too high.
        let wanted = degree.clamp(1, HIGHEST_DEGREE);

        // Starts with the curve of degree 0, which is 1 everywhere.
        let mut values = vec![vec![1.0; u.len()]];
        let mut formulas = vec![vec![1.0]];
        for last in 0..wanted {
            let mut next: Vec<f64> = values[last].iter().zip(u).map(|(v, u)| v * u).collect();
            let mut formula = [&[0.0], &formulas[last][..]].concat();
            // The second time removes what rounding left over.
            for _ in 0..2 {
                for (value, other) in values.iter().zip(&formulas) {
                    let common = dot(&next, value) / m;
                    subtract(&mut next, value, common);
                    subtract(&mut formula, other, common);
                }
            }
            let size = (dot(&next, &next) / m).sqrt();
            let sum: f64 = formula.iter().map(|factor| factor.abs()).sum();
            // Without enough different values of x, almost nothing is left.
            if last > 0 && sum >= LARGEST_SUM * size {
                return Err(invalid(last));
            }
            next.iter_mut().for_each(|v| *v /= size);
            formula.iter_mut().for_each(|v| *v /= size);
            values.push(next);
            formulas.push(formula);
        }
        if wanted != degree {
            // Here the data would allow a higher degree than the limit, or it is 0.
            let highest = if degree == 0 {
                Self::highest(u)
            } else {
                HIGHEST_DEGREE
            };
            return Err(invalid(highest));
        }

        formulas.remove(0);
        Ok(Self {
            columns: values.into_iter().skip(1).map(standardized).collect(),
            formulas,
        })
    }

    /// The highest degree that this data allows.
    fn highest(u: &[f64]) -> usize {
        match Self::new(u, HIGHEST_DEGREE) {
            Err(Error::InvalidDegree { highest, .. }) => highest,
            _ => HIGHEST_DEGREE,
        }
    }

    /// Prepares the regularization, and returns its strength for each curve.
    ///
    /// It should pull the thetas of the powers of `u` towards 0, not the ones of these
    /// curves: that would only make the whole curve flatter, not smoother. So this
    /// replaces the curves by combinations of them which both are independent and have
    /// independent regularization (a singular value decomposition).
    fn align(&mut self, u: &[f64], regularization: f64) -> Vec<f64> {
        let m = u.len() as f64;
        let count = self.columns.len();
        // Each standardized power of u, as a combination of the curves.
        let mut power = vec![1.0; u.len()];
        let mut powers: Vec<Vec<f64>> = Vec::with_capacity(count);
        for _ in 0..count {
            power.iter_mut().zip(u).for_each(|(power, u)| *power *= u);
            let parts = self.columns.iter().map(|c| dot(&c.values, &power) / m);
            let mut parts: Vec<f64> = parts.collect();
            // The curves have mean 0 and deviation 1, so this is the deviation of the
            // power.
            let std = dot(&parts, &parts).sqrt();
            parts.iter_mut().for_each(|part| *part /= std);
            powers.push(parts);
        }
        make_independent(&mut powers);

        let mut columns = Vec::with_capacity(count);
        let mut formulas = Vec::with_capacity(count);
        let mut strengths = Vec::with_capacity(count);
        for mut parts in powers {
            let size = dot(&parts, &parts).sqrt();
            parts.iter_mut().for_each(|part| *part /= size);
            let mut values = vec![0.0; u.len()];
            let mut formula = vec![0.0; count + 1];
            for ((part, column), other) in parts.iter().zip(&self.columns).zip(&self.formulas) {
                subtract(&mut values, &column.values, -part);
                subtract(&mut formula, other, -part);
            }
            columns.push(standardized(values));
            formulas.push(formula);
            strengths.push(regularization / (size * size));
        }
        (self.columns, self.formulas) = (columns, formulas);
        strengths
    }

    /// The values of each curve for other data.
    fn at(&self, u: &[f64]) -> Vec<Standardized> {
        let value = |formula: &[f64], u: &f64| formula.iter().rev().fold(0.0, |sum, f| sum * u + f);
        let column = |formula: &Vec<f64>| u.iter().map(|u| value(formula, u)).collect();
        self.formulas.iter().map(column).map(standardized).collect()
    }
}

/// Values that already have mean 0 and standard deviation 1.
fn standardized(values: Vec<f64>) -> Standardized {
    Standardized {
        values,
        mean: 0.0,
        std: 1.0,
    }
}

/// `a[i] -= factor * b[i]`. `b` can be shorter.
fn subtract(a: &mut [f64], b: &[f64], factor: f64) {
    for (a, b) in a.iter_mut().zip(b) {
        *a -= factor * b;
    }
}

/// Rotates pairs of vectors until all of them are at a right angle to each other
/// (one-sided Jacobi). It needs a few rounds.
fn make_independent(vectors: &mut [Vec<f64>]) {
    const ROUNDS: usize = 60;
    for _ in 0..ROUNDS {
        let mut done = true;
        for second in 1..vectors.len() {
            let (firsts, rest) = vectors.split_at_mut(second);
            let b = &mut rest[0];
            for a in firsts {
                let (aa, bb, ab) = (dot(a, a), dot(b, b), dot(a, b));
                if ab.abs() <= 1e-15 * (aa * bb).sqrt() {
                    continue;
                }
                done = false;
                let zeta = (bb - aa) / (2.0 * ab);
                let tan = 1.0_f64.copysign(zeta) / (zeta.abs() + zeta.hypot(1.0));
                let cos = 1.0 / tan.hypot(1.0);
                let sin = cos * tan;
                for (a, b) in a.iter_mut().zip(b.iter_mut()) {
                    (*a, *b) = (cos * *a - sin * *b, sin * *a + cos * *b);
                }
            }
        }
        if done {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers from `start` to `end`, with the same distance between them.
    fn spread(start: f64, end: f64, count: usize) -> Vec<f64> {
        let step = (end - start) / (count - 1) as f64;
        (0..count).map(|i| start + step * i as f64).collect()
    }

    /// A curve with some noise.
    fn noisy(x: &[f64]) -> Vec<f64> {
        let noise = |i: usize| ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        let wave = |(i, x): (usize, &f64)| (x * 0.9).sin() * 10.0 + noise(i) * 3.0;
        x.iter().enumerate().map(wave).collect()
    }

    #[test]
    fn finds_a_known_curve() {
        let x = spread(-3.0, 5.0, 30);
        let y: Vec<f64> = x
            .iter()
            .map(|x| 4.0 - x + 0.5 * x * x - 2.0 * x.powi(3))
            .collect();
        for degree in [3, 4, 8, 15] {
            let model = Trainer::new().fit_polynomial(&x, &y, degree).unwrap();
            assert_eq!(model.degree(), degree);
            let expected = [4.0, -1.0, 0.5, -2.0];
            let found = model.coefficients();
            assert_eq!(found.len(), degree + 1);
            for (power, found) in found.iter().enumerate() {
                let expected = expected.get(power).unwrap_or(&0.0);
                assert!(
                    (found - expected).abs() < 1e-5,
                    "{degree}, {power}: {found}"
                );
            }
            assert!(model.r_squared(&x, &y).unwrap() > 1.0 - 1e-12);
        }
    }

    #[test]
    fn degree_1_is_the_line_of_fit() {
        let x = spread(1000.0, 9000.0, 40);
        let y = noisy(&x);
        for regularization in [0.0, 0.5, 20.0] {
            let trainer = Trainer::new().regularization(regularization);
            let line = trainer.fit(&x, &y).unwrap();
            let model = trainer.fit_polynomial(&x, &y, 1).unwrap();
            for x in [1000.0, 4321.0, 12_000.0] {
                let difference = line.estimate(x) - model.estimate(x);
                assert!(difference.abs() < 1e-9, "{regularization}: {difference}");
            }
        }
    }

    #[test]
    fn works_on_any_scale() {
        let base = spread(0.0, 6.0, 50);
        let y = noisy(&base);
        for degree in [2, 6, 12, 20] {
            let expected = Trainer::new().fit_polynomial(&base, &y, degree).unwrap();
            for (start, width) in [(2000.0, 5.0), (0.0, 1e9), (-1e-6, 1e-7), (1e6, 1.0)] {
                let x: Vec<f64> = base.iter().map(|x| start + width * x).collect();
                let model = Trainer::new().fit_polynomial(&x, &y, degree).unwrap();
                for (x, base) in x.iter().zip(&base) {
                    let difference = model.estimate(*x) - expected.estimate(*base);
                    assert!(difference.abs() < 1e-5, "{degree}, {start}: {difference}");
                }
            }
        }
    }

    #[test]
    fn a_higher_degree_is_closer_to_the_training_data() {
        let x = spread(0.0, 10.0, 60);
        let y = noisy(&x);
        let mut last = f64::INFINITY;
        for degree in 1..=HIGHEST_DEGREE {
            let model = Trainer::new().fit_polynomial(&x, &y, degree).unwrap();
            let loss = model.mean_squared_error(&x, &y).unwrap();
            assert!(loss <= last * (1.0 + 1e-9), "{degree}: {loss} > {last}");
            last = loss;
        }
    }

    #[test]
    fn no_small_change_of_a_theta_is_better() {
        let x = spread(0.0, 7.0, 25);
        let y = noisy(&x);
        for strength in [0.0, 0.001, 0.1, 10.0] {
            let trainer = Trainer::new().regularization(strength);
            let model = trainer.fit_polynomial(&x, &y, 5).unwrap();
            // What training lowers, with the thetas of the standardized powers.
            let goal = |model: &PolynomialModel| {
                let u = x.iter().map(|x| (x - model.center) / model.scale);
                let u: Vec<f64> = u.collect();
                let penalty = model.thetas.iter().zip(1..).map(|(theta, power)| {
                    let values = u.iter().map(|u| u.powi(power)).collect();
                    (theta * crate::standardize(values).unwrap().std).powi(2)
                });
                model.mean_squared_error(&x, &y).unwrap() + strength * penalty.sum::<f64>()
            };
            let best = goal(&model);
            for index in 0..5 {
                for change in [-0.01, 0.01] {
                    let mut other = model.clone();
                    other.thetas[index] += change;
                    assert!(goal(&other) > best, "{strength}, {index}");
                }
            }
        }
    }

    #[test]
    fn the_losses_end_with_the_ones_of_the_model() {
        let x = spread(0.0, 10.0, 40);
        let data = Split::new(&x, &noisy(&x), 0.3).unwrap();
        for (degree, strength) in [(1, 0.0), (4, 0.0), (9, 0.01)] {
            let trainer = Trainer::new().regularization(strength);
            let (model, losses) = trainer.fit_polynomial_and_test(&data, degree).unwrap();
            let (x, y) = (&data.train_x, &data.train_y);
            assert_eq!(model, trainer.fit_polynomial(x, y, degree).unwrap());
            let alone = trainer.fit_polynomial_with_losses(x, y, degree).unwrap();
            assert_eq!(alone, (model.clone(), losses.train.clone()));

            let train = model.mean_squared_error(x, y).unwrap();
            let test = model.mean_squared_error(&data.test_x, &data.test_y);
            assert!((losses.train.last().unwrap() / train - 1.0).abs() < 1e-8);
            assert!((losses.test.last().unwrap() / test.unwrap() - 1.0).abs() < 1e-8);
            assert_eq!(losses.train.len(), losses.test.len());
            assert!(losses.train.len() < 1000, "{}", losses.train.len());
        }
    }

    #[test]
    fn stops_when_nothing_changes_anymore() {
        // Rounding is different for each data, and must never keep the training going.
        let mut longest = 0;
        for rows in 22..122 {
            let x = spread(0.0, rows as f64 / 9.0, rows);
            let y = noisy(&x);
            for (degree, strength) in [(2, 0.0), (5, 0.0), (9, 0.01), (14, 0.0)] {
                let trainer = Trainer::new().regularization(strength);
                let result = trainer.fit_polynomial_with_losses(&x, &y, degree);
                longest = longest.max(result.unwrap().1.len());
            }
        }
        assert!(longest < 700, "{longest}");
    }

    #[test]
    fn tells_the_highest_degree() {
        let fit = |x: &[f64], degree| {
            let y = noisy(x);
            Trainer::new().fit_polynomial(x, &y, degree).map(|_| ())
        };
        let error = |degree, highest| Err(Error::InvalidDegree { degree, highest });
        // Four different values, so a curve of degree 3 goes through all of them.
        let x = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 1.0];
        assert_eq!(fit(&x, 3), Ok(()));
        for degree in [0, 4, 5, 20, 21, usize::MAX] {
            assert_eq!(fit(&x, degree), error(degree, 3), "{degree}");
        }
        let many = spread(0.0, 1.0, 100);
        assert_eq!(fit(&many, 20), Ok(()));
        for degree in [0, 21, usize::MAX] {
            assert_eq!(fit(&many, degree), error(degree, 20), "{degree}");
        }
        assert_eq!(fit(&[1.0, 2.0], 2), error(2, 1));
        assert_eq!(fit(&[3.0, 3.0], 2), Err(Error::ConstantX));
        assert_eq!(fit(&[3.0], 2), Err(Error::NotEnoughData));
        assert_eq!(fit(&[3.0, f64::NAN], 2), Err(Error::NonFiniteInput));
    }

    #[test]
    fn reports_divergence() {
        let x = spread(0.0, 1.0, 10);
        let trainer = Trainer::new().learning_rate(100.0);
        let result = trainer.fit_polynomial(&x, &noisy(&x), 3);
        assert_eq!(result, Err(Error::Diverged));
    }
}
