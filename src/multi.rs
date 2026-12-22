use crate::linear::{Summary, TestSummary};
use crate::{Error, Loss, Losses, Split, Standardized, Trainer, r_squared, standardize};

/// A model with several inputs:
/// `y = theta0 + thetas[0] * x[0] + thetas[1] * x[1] + ...`
#[derive(Debug, Clone, PartialEq)]
pub struct MultiModel {
    /// The intercept: the estimate when all inputs are 0.
    pub theta0: f64,
    /// One slope per input, in the same order as the inputs.
    pub thetas: Vec<f64>,
}

impl MultiModel {
    /// Estimates `y` for one row of inputs.
    ///
    /// Fails if `x` does not have one value per input of the model.
    pub fn estimate(&self, x: &[f64]) -> Result<f64, Error> {
        weighted_sum(self.theta0, &self.thetas, x)
    }

    /// Measures how far the estimates are from `y`, with the [`Loss`] of your
    /// choice, like [`Model::loss`](crate::Model::loss).
    ///
    /// ```
    /// use ml_regression::{Loss, Trainer};
    ///
    /// // Money spent on TV and online ads in each campaign.
    /// let budgets = [[100.0, 50.0], [200.0, 30.0], [150.0, 80.0], [50.0, 120.0]];
    /// let sales = [1500.0, 1800.0, 1900.0, 1700.0];
    /// let model = Trainer::new().fit_multi(&budgets, &sales)?;
    ///
    /// for &loss in Loss::ALL {
    ///     println!("{loss}: {}", model.loss(loss, &budgets, &sales)?);
    /// }
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn loss<R: AsRef<[f64]>>(&self, loss: Loss, x: &[R], y: &[f64]) -> Result<f64, Error> {
        check_rows(x, y)?;
        Ok(loss.calculate(&self.estimate_all(x)?, y))
    }

    /// Mean squared error on the given rows. 0 is a perfect fit.
    ///
    /// The same as [`MultiModel::loss`] with [`Loss::Mse`].
    pub fn mean_squared_error<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64]) -> Result<f64, Error> {
        self.loss(Loss::Mse, x, y)
    }

    /// R² score on the given rows, see [`Model::r_squared`](crate::Model::r_squared).
    pub fn r_squared<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64]) -> Result<f64, Error> {
        check_rows(x, y)?;
        r_squared(&self.estimate_all(x)?, y)
    }

    /// How much each input counts, in the same order as the inputs: how much the
    /// estimate changes when the input grows by a typical amount (its standard
    /// deviation in `x`).
    ///
    /// The thetas cannot be compared with each other, because an input in meters has a
    /// smaller one than the same input in kilometers. These numbers can: they are all in
    /// the unit of `y`. An input with a number close to 0 hardly matters, and a negative
    /// one lowers the estimate.
    ///
    /// If two inputs say almost the same, such as the size of a home and its number of
    /// rooms, they share their effect in a way that means little.
    ///
    /// ```
    /// use ml_regression::MultiModel;
    ///
    /// // 2 for each square meter, and 5 for each room.
    /// let model = MultiModel { theta0: 0.0, thetas: vec![2.0, 5.0] };
    /// let homes = [[30.0, 1.0], [50.0, 3.0]];
    ///
    /// // The sizes vary much more than the rooms, so they count more.
    /// assert_eq!(model.input_effects(&homes)?, [20.0, 5.0]);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn input_effects<R: AsRef<[f64]>>(&self, x: &[R]) -> Result<Vec<f64>, Error> {
        input_effects(&self.thetas, x)
    }

    fn estimate_all<R: AsRef<[f64]>>(&self, x: &[R]) -> Result<Vec<f64>, Error> {
        x.iter().map(|row| self.estimate(row.as_ref())).collect()
    }
}

impl Trainer {
    /// Fits a model with several inputs: `x[i]` is the row of inputs that
    /// goes with `y[i]`.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// // Money spent on TV and online ads in each campaign.
    /// // Here, sales = 1000 + 3 * tv + 5 * online.
    /// let budgets = [[100.0, 50.0], [200.0, 30.0], [150.0, 80.0], [50.0, 120.0]];
    /// let sales = [1550.0, 1750.0, 1850.0, 1750.0];
    ///
    /// let model = Trainer::new().fit_multi(&budgets, &sales)?;
    /// let expected = model.estimate(&[120.0, 60.0])?;
    /// assert!((expected - 1660.0).abs() < 1e-6);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// Each input is standardized during training, like in [`Trainer::fit`].
    ///
    /// An input with the same value in every row cannot have an effect, so its theta is 0.
    /// This happens for example in a part of a [cross-validation](crate::Folds), with an
    /// input that is rarely different.
    ///
    /// If two inputs are almost proportional to each other, such as a distance
    /// in km and in miles, their separate effects are hard to tell apart:
    /// training needs many more iterations, and the thetas of these inputs
    /// mean little on their own. A small [`Trainer::regularization`] helps.
    pub fn fit_multi<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64]) -> Result<MultiModel, Error> {
        self.fit_rows(x, y, None, None)
    }

    /// Like [`Trainer::fit_multi`], and also returns the loss during training, see
    /// [`Trainer::fit_with_losses`].
    pub fn fit_multi_with_losses<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<(MultiModel, Vec<f64>), Error> {
        let mut losses = Losses::default();
        let model = self.fit_rows(x, y, None, Some(&mut losses))?;
        Ok((model, losses.train))
    }

    /// Like [`Trainer::fit_multi`] on the training part of `data`, and also returns the
    /// loss of each step on both parts, see [`Trainer::fit_and_test`].
    ///
    /// ```
    /// use ml_regression::{Split, Trainer};
    ///
    /// let budgets = [
    ///     [100.0, 50.0], [200.0, 30.0], [150.0, 80.0], [50.0, 120.0],
    ///     [80.0, 60.0], [170.0, 90.0], [120.0, 20.0], [60.0, 40.0],
    /// ];
    /// let sales = [1540.0, 1770.0, 1830.0, 1760.0, 1530.0, 1980.0, 1450.0, 1390.0];
    ///
    /// let data = Split::new(&budgets, &sales, 0.25)?;
    /// let (model, losses) = Trainer::new().fit_multi_and_test(&data)?;
    /// println!("training: {}", losses.train[losses.train.len() - 1]);
    /// println!("new data: {}", losses.test[losses.test.len() - 1]);
    /// # assert!(model.r_squared(&data.test_x, &data.test_y)? > 0.5);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_multi_and_test<R: AsRef<[f64]>>(
        &self,
        data: &Split<R>,
    ) -> Result<(MultiModel, Losses), Error> {
        let mut losses = Losses::default();
        let test = Some((&data.test_x[..], &data.test_y[..]));
        let model = self.fit_rows(&data.train_x, &data.train_y, test, Some(&mut losses))?;
        Ok((model, losses))
    }

    fn fit_rows<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        test: Option<(&[R], &[f64])>,
        losses: Option<&mut Losses>,
    ) -> Result<MultiModel, Error> {
        let inputs = check_rows(x, y)?;
        self.check_settings()?;

        let columns = standardize_columns(x, inputs)?;

        let test = match test {
            Some((x, y)) => Some(TestSummary::new(scale_like(&columns, x, y)?, y)),
            None => None,
        };
        let strengths = vec![self.regularization; inputs];
        let summary = Summary::new(&columns, y);
        let (mut theta0, mut thetas) =
            self.descend_linear(&summary, &strengths, test.as_ref(), losses, None);
        undo_scaling(&mut theta0, &mut thetas, &columns)?;
        Ok(MultiModel { theta0, thetas })
    }
}

/// `theta0 + thetas[0] * x[0] + thetas[1] * x[1] + ...`
pub(crate) fn weighted_sum(theta0: f64, thetas: &[f64], x: &[f64]) -> Result<f64, Error> {
    if x.len() != thetas.len() {
        return Err(Error::InputCountMismatch {
            expected: thetas.len(),
            found: x.len(),
        });
    }
    let sum: f64 = thetas.iter().zip(x).map(|(theta, x)| theta * x).sum();
    Ok(theta0 + sum)
}

/// Standardizes each input.
///
/// An input with the same value in every row becomes 0 everywhere. Its gradient is then
/// always 0, so its theta stays 0: it has no effect, and the other thetas are the same as
/// without it. Its mean is still remembered, so new data is scaled in the same way.
pub(crate) fn standardize_columns<R: AsRef<[f64]>>(
    x: &[R],
    inputs: usize,
) -> Result<Vec<Standardized>, Error> {
    let columns = to_columns(x, inputs).into_iter().map(|column| {
        let mean = column[0];
        let rows = column.len();
        standardize(column).unwrap_or(Standardized {
            values: vec![0.0; rows],
            mean,
            std: 1.0,
        })
    });
    Ok(columns.collect())
}

/// The values of each input.
fn to_columns<R: AsRef<[f64]>>(x: &[R], inputs: usize) -> Vec<Vec<f64>> {
    // Row by row, because this is how the data is stored.
    let mut columns = vec![Vec::with_capacity(x.len()); inputs];
    for row in x {
        for (column, &value) in columns.iter_mut().zip(row.as_ref()) {
            column.push(value);
        }
    }
    columns
}

/// Checks the test data, and gives its inputs the same scale as the training data.
pub(crate) fn scale_like<R: AsRef<[f64]>>(
    train: &[Standardized],
    x: &[R],
    y: &[f64],
) -> Result<Vec<Standardized>, Error> {
    let found = check_rows(x, y)?;
    if found != train.len() {
        return Err(Error::InputCountMismatch {
            expected: train.len(),
            found,
        });
    }
    let columns = to_columns(x, found).into_iter().zip(train);
    let scaled = columns.map(|(mut values, &Standardized { mean, std, .. })| {
        for value in &mut values {
            *value = (*value - mean) / std;
        }
        Standardized { values, mean, std }
    });
    Ok(scaled.collect())
}

/// Each theta times the standard deviation of its input.
pub(crate) fn input_effects<R: AsRef<[f64]>>(thetas: &[f64], x: &[R]) -> Result<Vec<f64>, Error> {
    let found = check_rows(x, &vec![0.0; x.len()])?;
    if found != thetas.len() {
        return Err(Error::InputCountMismatch {
            expected: thetas.len(),
            found,
        });
    }
    let columns = to_columns(x, found).into_iter().zip(thetas);
    // An input that never changes has no effect.
    let effects = columns.map(|(x, theta)| standardize(x).map_or(0.0, |x| theta * x.std));
    Ok(effects.collect())
}

/// Converts thetas learned on standardized inputs back to the original units,
/// as in `Trainer::fit` but for each input.
pub(crate) fn undo_scaling(
    theta0: &mut f64,
    thetas: &mut [f64],
    columns: &[Standardized],
) -> Result<(), Error> {
    for (theta, column) in thetas.iter_mut().zip(columns) {
        *theta /= column.std;
        *theta0 -= *theta * column.mean;
    }
    if !theta0.is_finite() || thetas.iter().any(|t| !t.is_finite()) {
        return Err(Error::Diverged);
    }
    Ok(())
}

/// Checks the data and returns the number of inputs.
pub(crate) fn check_rows<R: AsRef<[f64]>>(x: &[R], y: &[f64]) -> Result<usize, Error> {
    if x.len() != y.len() {
        return Err(Error::LengthMismatch {
            x: x.len(),
            y: y.len(),
        });
    }
    if x.len() < 2 {
        return Err(Error::NotEnoughData);
    }
    let expected = x[0].as_ref().len();
    if expected == 0 {
        return Err(Error::NoInputs);
    }
    for row in x {
        let found = row.as_ref().len();
        if found != expected {
            return Err(Error::InputCountMismatch { expected, found });
        }
    }
    if x.iter()
        .flat_map(|row| row.as_ref())
        .chain(y)
        .any(|v| !v.is_finite())
    {
        return Err(Error::NonFiniteInput);
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: [[f64; 2]; 5] = [
        [50_000.0, 3.0],
        [120_000.0, 8.0],
        [90_000.0, 5.0],
        [20_000.0, 6.0],
        [200_000.0, 7.0],
    ];

    #[test]
    fn recovers_known_thetas_on_different_scales() {
        let y = ROWS.map(|[km, age]| 9000.0 - 0.02 * km - 300.0 * age);
        let model = Trainer::new().fit_multi(&ROWS, &y).unwrap();
        assert!((model.theta0 - 9000.0).abs() < 1e-3);
        assert!((model.thetas[0] + 0.02).abs() < 1e-6);
        assert!((model.thetas[1] + 300.0).abs() < 1e-3);
    }

    #[test]
    fn gives_the_same_line_as_fit_with_one_input() {
        let x = [1.0, 2.0, 4.0, 7.0];
        let y = [3.0, 4.0, 9.0, 12.0];
        let single = Trainer::new().fit(&x, &y).unwrap();
        let multi = Trainer::new().fit_multi(&x.map(|v| [v]), &y).unwrap();
        assert!((single.theta0 - multi.theta0).abs() < 1e-9);
        assert!((single.theta1 - multi.thetas[0]).abs() < 1e-9);
    }

    #[test]
    fn makes_the_usual_steps_of_gradient_descent() {
        let y = [5000.0, 2000.0, 4500.0, 7000.0, 1000.0];
        let (rate, iterations) = (0.3, 25);
        let trainer = Trainer::new().learning_rate(rate).iterations(iterations);
        let found = trainer.fit_multi(&ROWS, &y).unwrap();

        // The same steps, written as in the formula: each one reads all rows.
        let columns = standardize_columns(&ROWS, 2).unwrap();
        let (mut theta0, mut thetas) = (0.0, vec![0.0, 0.0]);
        for _ in 0..iterations {
            let errors: Vec<f64> = (0..y.len())
                .map(|row| {
                    let x = [columns[0].values[row], columns[1].values[row]];
                    theta0 + thetas[0] * x[0] + thetas[1] * x[1] - y[row]
                })
                .collect();
            theta0 -= rate * errors.iter().sum::<f64>() / 5.0;
            for (theta, column) in thetas.iter_mut().zip(&columns) {
                let sum: f64 = errors.iter().zip(&column.values).map(|(e, x)| e * x).sum();
                *theta -= rate * sum / 5.0;
            }
        }
        undo_scaling(&mut theta0, &mut thetas, &columns).unwrap();
        assert!((found.theta0 - theta0).abs() < 1e-8);
        assert!((found.thetas[0] - thetas[0]).abs() < 1e-12);
        assert!((found.thetas[1] - thetas[1]).abs() < 1e-9);
    }

    #[test]
    fn the_losses_end_with_the_one_of_the_model() {
        let y = [5000.0, 2000.0, 4500.0, 7000.0, 1000.0];
        for iterations in [0, 1, 7, 10_000] {
            let trainer = Trainer::new().iterations(iterations);
            let (model, losses) = trainer.fit_multi_with_losses(&ROWS, &y).unwrap();
            assert_eq!(model, trainer.fit_multi(&ROWS, &y).unwrap());
            assert!(losses.len() <= iterations + 1);
            // Before training, all estimates are 0.
            let first = y.iter().map(|y| y * y).sum::<f64>() / 5.0;
            assert!((losses[0] / first - 1.0).abs() < 1e-12);
            let last = model.mean_squared_error(&ROWS, &y).unwrap();
            assert!((losses.last().unwrap() / last - 1.0).abs() < 1e-9);
        }
        let x = ROWS.map(|[_, age]| age);
        let (model, losses) = Trainer::new().fit_with_losses(&x, &y).unwrap();
        let last = model.mean_squared_error(&x, &y).unwrap();
        assert!((losses.last().unwrap() / last - 1.0).abs() < 1e-9);
        // It stops when nothing changes, long before the 10,000 iterations.
        assert!(losses.len() < 1000, "{}", losses.len());
    }

    #[test]
    fn rejects_unusable_rows() {
        let fit = |x: &[Vec<f64>], y: &[f64]| Trainer::new().fit_multi(x, y).unwrap_err();
        assert_eq!(fit(&[], &[]), Error::NotEnoughData);
        assert_eq!(
            fit(&[vec![1.0], vec![2.0]], &[1.0]),
            Error::LengthMismatch { x: 2, y: 1 }
        );
        assert_eq!(fit(&[vec![], vec![]], &[1.0, 2.0]), Error::NoInputs);
        assert_eq!(
            fit(&[vec![1.0, 2.0], vec![3.0]], &[1.0, 2.0]),
            Error::InputCountMismatch {
                expected: 2,
                found: 1
            }
        );
        assert_eq!(
            fit(&[vec![1.0], vec![f64::NAN]], &[1.0, 2.0]),
            Error::NonFiniteInput
        );
        assert_eq!(
            fit(&[vec![1.0], vec![2.0]], &[1.0, f64::INFINITY]),
            Error::NonFiniteInput
        );
    }

    #[test]
    fn the_effects_do_not_depend_on_the_units() {
        let y = [5000.0, 2000.0, 4500.0, 7000.0, 1000.0];
        let meters = ROWS.map(|[km, age]| [km * 1000.0, age]);
        let effects = |x: &[[f64; 2]]| {
            let model = Trainer::new().fit_multi(x, &y).unwrap();
            model.input_effects(x).unwrap()
        };
        for (a, b) in effects(&ROWS).iter().zip(effects(&meters)) {
            assert!((a / b - 1.0).abs() < 1e-9, "{a} {b}");
        }
        let thetas = [2.0, 3.0];
        assert_eq!(
            input_effects(&thetas, &[[1.0, 4.0], [3.0, 4.0]]),
            Ok(vec![2.0, 0.0])
        );
        assert_eq!(
            input_effects(&thetas, &[[1.0], [3.0]]),
            Err(Error::InputCountMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            input_effects::<[f64; 2]>(&thetas, &[]),
            Err(Error::NotEnoughData)
        );
    }

    #[test]
    fn an_input_that_never_changes_has_no_effect() {
        let y = [5000.0, 2000.0, 4500.0, 7000.0, 1000.0];
        let with = ROWS.map(|[km, age]| [km, 42.0, age]);
        let model = Trainer::new().fit_multi(&with, &y).unwrap();
        let without = Trainer::new().fit_multi(&ROWS, &y).unwrap();
        assert_eq!(model.thetas[1], 0.0);
        assert_eq!(model.theta0, without.theta0);
        assert_eq!([model.thetas[0], model.thetas[2]], without.thetas[..]);
        let (_, losses) = Trainer::new().fit_multi_with_losses(&with, &y).unwrap();
        let (_, expected) = Trainer::new().fit_multi_with_losses(&ROWS, &y).unwrap();
        assert_eq!(losses, expected);

        // New data with another value of this input gets the same estimate.
        let row = [70_000.0, 4.0];
        assert_eq!(
            model.estimate(&[row[0], 1e9, row[1]]).unwrap(),
            without.estimate(&row).unwrap()
        );
        // Even if no input changes: the estimate is the mean of y.
        let model = Trainer::new().fit_multi(&[[1.0, 5.0]; 5], &y).unwrap();
        assert_eq!(model.thetas, [0.0, 0.0]);
        assert!((model.theta0 - 3900.0).abs() < 1e-9);
    }

    #[test]
    fn reports_divergence() {
        let y = [1.0, 2.0, 3.0, 4.0, 5.0];
        let result = Trainer::new().learning_rate(100.0).fit_multi(&ROWS, &y);
        assert_eq!(result, Err(Error::Diverged));
    }

    #[test]
    fn estimates_with_every_input() {
        let model = MultiModel {
            theta0: 1.0,
            thetas: vec![2.0, -3.0],
        };
        assert_eq!(model.estimate(&[10.0, 4.0]), Ok(9.0));
        assert_eq!(
            model.estimate(&[10.0]),
            Err(Error::InputCountMismatch {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn scores_compare_estimates_with_y() {
        let model = MultiModel {
            theta0: 0.0,
            thetas: vec![1.0, 1.0],
        };
        let rows = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        // Estimates are 2, 4 and 6; errors are 0, 0 and -3.
        let y = [2.0, 4.0, 9.0];
        assert_eq!(model.mean_squared_error(&rows, &y), Ok(3.0));
        // The mean of y is 5, so the total is 9 + 1 + 16.
        assert_eq!(model.r_squared(&rows, &y), Ok(1.0 - 9.0 / 26.0));
        assert_eq!(model.r_squared(&rows, &[1.0; 3]), Err(Error::ConstantY));
        let mismatch = Error::InputCountMismatch {
            expected: 2,
            found: 1,
        };
        assert_eq!(model.r_squared(&[[1.0], [2.0]], &[1.0, 2.0]), Err(mismatch));
    }

    #[test]
    fn loss_measures_the_errors_of_the_model() {
        let model = MultiModel {
            theta0: 0.0,
            thetas: vec![1.0, 1.0],
        };
        let rows = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        // Estimates are 2, 4 and 6; errors are 1, 0 and -3.
        let y = [1.0, 4.0, 9.0];
        assert_eq!(model.loss(Loss::L1, &rows, &y), Ok(4.0));
        assert_eq!(model.loss(Loss::Mae, &rows, &y), Ok(4.0 / 3.0));
        assert_eq!(model.loss(Loss::L2, &rows, &y), Ok(10.0));
        assert_eq!(model.loss(Loss::Mse, &rows, &y), Ok(10.0 / 3.0));
        assert_eq!(
            model.loss(Loss::Rmse, &rows, &y),
            Ok((10.0_f64 / 3.0).sqrt())
        );
        let mismatch = Error::InputCountMismatch {
            expected: 2,
            found: 1,
        };
        assert_eq!(
            model.loss(Loss::Mae, &[[1.0], [2.0]], &[1.0, 2.0]),
            Err(mismatch)
        );
    }
}
