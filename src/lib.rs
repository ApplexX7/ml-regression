//! A machine learning library: models that learn from your data, with tools to test them
//! and draw them.
//!
//! ```
//! use ml_regression::Trainer;
//!
//! let x = [1.0, 2.0, 3.0, 4.0];
//! let y = [3.0, 5.0, 7.0, 9.0]; // y = 1 + 2x
//!
//! let model = Trainer::new().fit(&x, &y)?;
//!
//! assert!((model.estimate(10.0) - 21.0).abs() < 1e-6);
//! assert!(model.r_squared(&x, &y)? > 0.999);
//! # Ok::<(), ml_regression::Error>(())
//! ```
//!
//! For several inputs, see [`Trainer::fit_multi`]. For a curve instead of a line, see
//! [`Trainer::fit_polynomial`]. To measure the errors of a model, see [`Loss`] and
//! [`Model::loss`].
//!
//! To answer yes or no instead of estimating a number, see
//! [`Trainer::fit_logistic`] and [`LogisticModel`]. To choose one group out of several,
//! such as the kind of a flower, see [`Trainer::fit_multiclass`].
//!
//! # The loss of a model
//!
//! There are two ways to get it:
//!
//! - **Only the last one**: train as usual, then ask the model. This is the fastest.
//!   See [`Model::loss`], [`MultiModel::loss`], [`PolynomialModel::loss`],
//!   [`LogisticModel::log_loss`] and [`MulticlassModel::log_loss`].
//! - **The one of every step**, to see how the model learns: train with
//!   [`Trainer::fit_with_losses`], [`Trainer::fit_multi_with_losses`],
//!   [`Trainer::fit_polynomial_with_losses`], [`Trainer::fit_logistic_with_losses`] or
//!   [`Trainer::fit_multiclass_with_losses`].
//!
//! Both give the same model. For linear and polynomial regression, both take the same
//! time. For logistic regression, with two groups or more, the loss of every step makes training 2 to 3 times slower,
//! because each one needs all the rows.
//!
//! ```
//! use ml_regression::Trainer;
//!
//! let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
//! let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
//!
//! // Only the last one.
//! let model = Trainer::new().fit_logistic(&visits, &bought)?;
//! println!("log loss: {}", model.log_loss(&visits, &bought)?);
//!
//! // The one of every step.
//! let (model, losses) = Trainer::new().fit_logistic_with_losses(&visits, &bought)?;
//! for (step, loss) in losses.iter().enumerate() {
//!     println!("step {step}: {loss}");
//! }
//! # Ok::<(), ml_regression::Error>(())
//! ```
//!
//! # Is the model good?
//!
//! A model can be very good on the data it learned from, and bad on new data. This is
//! called **overfitting**: it learned the accidents of the data by heart, and not only
//! what is true in general. To find out, keep some rows for a test with [`Split`],
//! and compare the scores on both parts:
//!
//! ```
//! use ml_regression::{Split, Trainer};
//!
//! // The size and the number of rooms of each home, and its price.
//! let homes = [
//!     [30.0, 1.0], [42.0, 2.0], [50.0, 2.0], [58.0, 2.0], [65.0, 3.0],
//!     [71.0, 3.0], [80.0, 3.0], [88.0, 4.0], [95.0, 3.0], [120.0, 5.0],
//! ];
//! let prices = [105.0, 148.0, 160.0, 186.0, 215.0, 226.0, 247.0, 285.0, 288.0, 384.0];
//!
//! let data = Split::new(&homes, &prices, 0.3)?;
//! let (model, losses) = Trainer::new().fit_multi_and_test(&data)?;
//!
//! println!("training: {}", model.r_squared(&data.train_x, &data.train_y)?);
//! println!("new data: {}", model.r_squared(&data.test_x, &data.test_y)?);
//! # assert_eq!(losses.train.len(), losses.test.len());
//! # Ok::<(), ml_regression::Error>(())
//! ```
//!
//! | Training data | New data | What it means |
//! | --- | --- | --- |
//! | Good | Almost as good | The model works |
//! | Good | Much worse | Overfitting: use more rows, fewer inputs, a lower degree or [regularization](Trainer::regularization) |
//! | Bad | Bad | Underfitting: the model is too simple for this data, or the inputs do not explain the result |
//!
//! For linear regression, compare [`MultiModel::r_squared`] or [`MultiModel::loss`].
//! For logistic regression, compare [`LogisticModel::accuracy`] or
//! [`LogisticModel::log_loss`], and for several groups [`MulticlassModel::accuracy`] or
//! [`MulticlassModel::log_loss`]. With only a few test rows, the scores depend a lot on
//! which rows these are. Cross-validation solves this: [`Folds`] cuts the data into parts,
//! and tests on each of them once. It also finds the best settings, such as the degree of a
//! curve or the strength of the regularization.
//!
//! Overfitting is rare with many rows and few inputs. It is likely when there are almost
//! as many inputs as rows, or with a curve of a high degree.
//!
//! With the feature `plot`, these graphs help to see it:
//!
//! - `Plot::test_loss_to_svg`: the loss of each step on both parts. If the line of the
//!   new data goes up again, or ends far above the other one, the model is overfitting.
//! - `Plot::multi_test_to_svg`: the estimates and the real values, with a color for each
//!   part. If only the points of the new data are far from the line, the model is
//!   overfitting. If all of them are, it is underfitting.
//! - `Plot::polynomial_test_to_svg`: the curve of a polynomial regression, with a color
//!   for each part. A curve that overfits goes through the training data, but far from the
//!   new data.
//! - `Plot::scores_to_svg`: the scores of several choices, such as the degrees of a curve.
//!   It shows which one is the best, and where overfitting starts.
//! - `Plot::effects_to_svg`: how much each input counts, from
//!   [`MultiModel::input_effects`] or [`LogisticModel::input_effects`], or one group of
//!   [`MulticlassModel::input_effects`]. It shows if the
//!   model relies on one input only, and which inputs you could leave out.
//!
//! # Optional features
//!
//! - `csv`: reads datasets from CSV files, saves and loads trained models
//! - `plot`: draws SVG images with `Plot`: the line of linear regression, the estimates
//!   with several inputs, the curves of polynomial and logistic regression, the loss
//!   during training, how much each input counts, the scores of a cross-validation, the
//!   groups of a multi-class model and its confusion matrix, and in 3D: the surface of a
//!   model with two inputs, and the loss with the path of the training. The colors can be
//!   chosen with `Color`.

#![warn(missing_docs)]

#[cfg(feature = "plot")]
mod color;
mod error;
#[cfg(feature = "csv")]
mod file;
mod folds;
mod linear;
mod logistic;
mod loss;
mod math;
mod multi;
mod multiclass;
#[cfg(feature = "plot")]
mod plot;
mod polynomial;
mod split;

#[cfg(feature = "plot")]
pub use color::Color;
pub use error::Error;
#[cfg(feature = "csv")]
pub use file::{FileError, csv_columns, read_csv, read_csv_groups, read_csv_multi};
pub use folds::{Folds, Scores};
pub use logistic::{ConfusionMatrix, LogisticModel};
pub use loss::Loss;
pub use multi::MultiModel;
pub use multiclass::{GroupMatrix, MulticlassModel};
#[cfg(feature = "plot")]
pub use plot::Plot;
pub use polynomial::PolynomialModel;
pub use split::{Losses, Split};

use linear::Summary;
use std::num::NonZeroUsize;

/// The two parameters of the line `y = theta0 + theta1 * x`.
/// The default is an untrained model: both are 0.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Model {
    /// The intercept: the estimate at `x = 0`.
    pub theta0: f64,
    /// The slope: how much the estimate changes when `x` grows by 1.
    pub theta1: f64,
}

impl Model {
    /// The hypothesis: `estimate(x) = theta0 + (theta1 * x)`.
    pub fn estimate(&self, x: f64) -> f64 {
        self.theta0 + (self.theta1 * x)
    }

    /// Measures how far the estimates are from `y`, with the [`Loss`] of your
    /// choice. 0 is a perfect fit, and lower is better.
    ///
    /// ```
    /// use ml_regression::{Loss, Model};
    ///
    /// let model = Model { theta0: 0.0, theta1: 1.0 }; // estimate(x) = x
    /// let x = [1000.0, 2000.0, 3000.0];
    /// let y = [900.0, 2200.0, 2700.0]; // the errors are 100, -200 and 300
    ///
    /// // The default is the root mean squared error.
    /// let rmse = model.loss(Loss::default(), &x, &y)?;
    /// assert!((rmse - 216.02).abs() < 0.01);
    ///
    /// // Any other loss.
    /// assert_eq!(model.loss(Loss::L1, &x, &y)?, 600.0);
    /// assert_eq!(model.loss(Loss::Mae, &x, &y)?, 200.0);
    /// assert_eq!(model.loss(Loss::L2, &x, &y)?, 140_000.0);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// To measure how good the model is on new data, use points that were not
    /// used for training.
    pub fn loss(&self, loss: Loss, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        check_data(x, y)?;
        Ok(loss.calculate(&self.estimate_all(x), y))
    }

    /// Mean squared error on the given points. 0 is a perfect fit.
    ///
    /// The same as [`Model::loss`] with [`Loss::Mse`].
    pub fn mean_squared_error(&self, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        self.loss(Loss::Mse, x, y)
    }

    /// R² score (coefficient of determination) on the given points.
    ///
    /// 1 is a perfect fit, 0 is no better than always answering the mean of
    /// `y`, and a negative score is worse than that.
    pub fn r_squared(&self, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        check_data(x, y)?;
        r_squared(&self.estimate_all(x), y)
    }

    fn estimate_all(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| self.estimate(v)).collect()
    }
}

/// Trains a [`Model`], a [`MultiModel`], a [`PolynomialModel`], a [`LogisticModel`] or a
/// [`MulticlassModel`] with gradient descent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trainer {
    /// `None` until the user chooses one.
    learning_rate: Option<f64>,
    iterations: usize,
    regularization: f64,
    /// `None` to choose it from the size of the data.
    threads: Option<NonZeroUsize>,
}

/// The learning rate of linear regression, if the user does not choose one.
const LEARNING_RATE: f64 = 0.1;

impl Default for Trainer {
    /// 10,000 iterations, no regularization, and the default learning rate of each
    /// model, see [`Trainer::learning_rate`].
    fn default() -> Self {
        Self {
            learning_rate: None,
            iterations: 10_000,
            regularization: 0.0,
            threads: None,
        }
    }
}

impl Trainer {
    /// Creates a trainer with the default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the size of each step. It must be greater than 0.
    ///
    /// The default is 0.1 for linear and polynomial regression. For logistic regression,
    /// with two groups or more, the best safe value is calculated from the data, so there is usually no reason to
    /// set it.
    ///
    /// Too high and training fails with [`Error::Diverged`]; too low and it
    /// needs more iterations.
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = Some(learning_rate);
        self
    }

    /// Sets how many steps are made. With 0 the model stays untrained.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets how strongly the model is kept simple, against
    /// [overfitting](crate#is-the-model-good). The default is 0, which does nothing.
    ///
    /// With few rows and many inputs, a model can give large thetas to inputs that only
    /// matter by accident. Regularization pulls the thetas towards 0, so an input only
    /// keeps a large one if it really helps. The model gets a bit worse on the training
    /// data, and often much better on new data. This kind is called L2, or ridge
    /// regression.
    ///
    /// Usual values are from 0.01 to 10. The best one depends on the data: try some, and
    /// keep the one with the best score on new data. If it is too strong, all the
    /// estimates get close to the mean.
    ///
    /// ```
    /// use ml_regression::{Split, Trainer};
    ///
    /// // 12 rows with 6 inputs: easy to learn by heart.
    /// let x: Vec<Vec<f64>> = (1..=12)
    ///     .map(|row| (1..=6).map(|input| f64::from(row * row * input % 17)).collect())
    ///     .collect();
    /// let y = [12.0, 31.0, 48.0, 5.0, 39.0, 11.0, 70.0, 52.0, 66.0, 81.0, 20.0, 43.0];
    /// let data = Split::new(&x, &y, 0.3)?;
    ///
    /// for strength in [0.0, 0.01, 0.1, 1.0, 10.0] {
    ///     let trainer = Trainer::new().regularization(strength);
    ///     let model = trainer.fit_multi(&data.train_x, &data.train_y)?;
    ///     let score = model.r_squared(&data.test_x, &data.test_y)?;
    ///     println!("{strength}: {score}");
    /// }
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// Choosing the strength with the test rows makes their score look a bit too good.
    /// For an honest score at the end, keep some other rows that you use only once.
    ///
    /// It works for all the models, and the units of the inputs do not matter. `theta0`
    /// is not changed by it directly. The losses of the training do not include it, so
    /// they can be compared with the ones of a model without regularization.
    ///
    /// Training lowers these numbers, where the thetas are the ones of the standardized
    /// inputs:
    ///
    /// ```text
    /// linear:   mean squared error + regularization * sum(theta²)
    /// logistic: log loss           + regularization * sum(theta²) / 2
    /// ```
    ///
    /// For several groups, it is the same as for logistic regression, with the thetas of
    /// all the groups.
    ///
    /// With `m` rows, this is the same as `alpha = regularization * m` for `Ridge` and
    /// `C = 1 / (regularization * m)` for `LogisticRegression` in scikit-learn, with
    /// standardized inputs.
    pub fn regularization(mut self, regularization: f64) -> Self {
        self.regularization = regularization;
        self
    }

    /// Sets how many processor cores logistic regression may use, with two groups or
    /// more.
    ///
    /// By default, it uses several only if there is enough data to make it faster.
    /// The result is exactly the same with any number. 0 means the default.
    ///
    /// Linear and polynomial regression do not need this: they are already fast on one
    /// core.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = NonZeroUsize::new(threads);
        self
    }

    /// Fits a line to the points `(x[i], y[i])`.
    ///
    /// `x` is standardized during training (mean 0, standard deviation 1), so
    /// both parameters learn at the same speed whatever the data looks like.
    /// The returned model is converted back, so it works directly on the
    /// original units.
    ///
    /// The data is read only once, to calculate a few means that all the
    /// iterations use. Training therefore stays fast with many points.
    pub fn fit(&self, x: &[f64], y: &[f64]) -> Result<Model, Error> {
        self.fit_line(x, y, None, None)
    }

    /// Like [`Trainer::fit`], and also returns the loss during training, to print
    /// it or to draw it.
    ///
    /// The loss is the mean squared error, which training lowers. The first value
    /// is the one before training, and then there is one per iteration. The list
    /// is shorter than the number of iterations if training stops earlier,
    /// because nothing changes anymore.
    ///
    /// For the last loss only, use [`Trainer::fit`] and [`Model::loss`].
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// let x = [1.0, 2.0, 3.0, 4.0];
    /// let y = [3.0, 5.0, 7.0, 9.0];
    ///
    /// let (model, losses) = Trainer::new().fit_with_losses(&x, &y)?;
    /// for (iteration, loss) in losses.iter().enumerate().step_by(10) {
    ///     println!("{iteration}: {loss}");
    /// }
    /// assert!(losses[10] < losses[0]);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_with_losses(&self, x: &[f64], y: &[f64]) -> Result<(Model, Vec<f64>), Error> {
        let mut losses = Losses::default();
        let model = self.fit_line(x, y, Some(&mut losses), None)?;
        Ok((model, losses.train))
    }

    /// Like [`Trainer::fit`] on the training part of `data`, and also returns the loss
    /// of each step on both parts, see [`Losses`].
    ///
    /// The model only learns from the training part, so the losses on the test part
    /// show how good it is on new data.
    ///
    /// ```
    /// use ml_regression::{Split, Trainer};
    ///
    /// let sizes = [30.0, 42.0, 50.0, 58.0, 65.0, 71.0, 80.0, 88.0, 95.0, 120.0];
    /// let prices = [105.0, 140.0, 158.0, 190.0, 201.0, 228.0, 251.0, 270.0, 302.0, 371.0];
    /// let data = Split::new(&sizes, &prices, 0.3)?;
    ///
    /// let (model, losses) = Trainer::new().fit_and_test(&data)?;
    /// for (step, (train, test)) in losses.train.iter().zip(&losses.test).enumerate() {
    ///     println!("step {step}: {train} on the training data, {test} on new data");
    /// }
    /// # assert_eq!(model, Trainer::new().fit(&data.train_x, &data.train_y)?);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_and_test(&self, data: &Split<f64>) -> Result<(Model, Losses), Error> {
        if let [first, ..] = data.train_x[..]
            && data.train_x.iter().all(|&x| x == first)
            && data.train_x.len() == data.train_y.len()
            && data
                .train_x
                .iter()
                .chain(&data.train_y)
                .all(|v| v.is_finite())
            && data.train_x.len() >= 2
        {
            return Err(Error::ConstantX);
        }
        let rows = |x: &[f64]| x.iter().map(|&x| [x]).collect();
        let result = self.fit_multi_and_test(&Split::<[f64; 1]> {
            train_x: rows(&data.train_x),
            train_y: data.train_y.clone(),
            test_x: rows(&data.test_x),
            test_y: data.test_y.clone(),
        });
        match result {
            Ok((model, losses)) => Ok((
                Model {
                    theta0: model.theta0,
                    theta1: model.thetas[0],
                },
                losses,
            )),
            Err(error) => Err(error),
        }
    }

    /// Like [`Trainer::fit`], and also returns the model before training and after each
    /// step: the path of the training.
    ///
    /// It shows how gradient descent moves `theta0` and `theta1` towards the best
    /// model, for example with `Plot::loss_3d_to_svg`. The last model of the path is the
    /// returned one.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// let x = [1.0, 2.0, 3.0, 4.0];
    /// let y = [3.0, 5.0, 7.0, 9.0];
    ///
    /// let (model, path) = Trainer::new().fit_with_path(&x, &y)?;
    /// assert_eq!((path[0].theta0, path[0].theta1), (0.0, 0.0));
    /// assert_eq!(path.last(), Some(&model));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_with_path(&self, x: &[f64], y: &[f64]) -> Result<(Model, Vec<Model>), Error> {
        let mut path = Vec::new();
        let model = self.fit_line(x, y, None, Some(&mut path))?;
        Ok((model, path))
    }

    fn fit_line(
        &self,
        x: &[f64],
        y: &[f64],
        losses: Option<&mut Losses>,
        mut path: Option<&mut Vec<Model>>,
    ) -> Result<Model, Error> {
        check_data(x, y)?;
        self.check_settings()?;

        let column = standardize(x.to_vec()).ok_or(Error::ConstantX)?;
        let mut steps = Vec::new();
        let recorded = path.is_some().then_some(&mut steps);
        let summary = Summary::new(std::slice::from_ref(&column), y);
        let strengths = [self.regularization];
        let (scaled0, scaled) = self.descend_linear(&summary, &strengths, None, losses, recorded);
        if let Some(path) = &mut path {
            // Each step in the original units, as below.
            path.extend(steps.iter().map(|thetas| {
                let theta1 = thetas[1] / column.std;
                Model {
                    theta0: thetas[0] - theta1 * column.mean,
                    theta1,
                }
            }));
        }

        // Undo the scaling:
        // t0 + t1 * (x - mean) / std  ==  (t0 - t1 * mean / std) + (t1 / std) * x
        let theta1 = scaled[0] / column.std;
        let theta0 = scaled0 - theta1 * column.mean;
        if !theta0.is_finite() || !theta1.is_finite() {
            return Err(Error::Diverged);
        }
        let model = Model { theta0, theta1 };
        if let Some(path) = &mut path
            && path.last() != Some(&model)
        {
            path.push(model);
        }
        Ok(model)
    }

    fn check_settings(&self) -> Result<(), Error> {
        let learning_rate = self.learning_rate.unwrap_or(LEARNING_RATE);
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::InvalidLearningRate);
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidRegularization);
        }
        Ok(())
    }
}

/// The checks shared by training and scoring.
fn check_data(x: &[f64], y: &[f64]) -> Result<(), Error> {
    if x.len() != y.len() {
        return Err(Error::LengthMismatch {
            x: x.len(),
            y: y.len(),
        });
    }
    if x.len() < 2 {
        return Err(Error::NotEnoughData);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Ok(())
}

fn r_squared(estimates: &[f64], y: &[f64]) -> Result<f64, Error> {
    if y.iter().all(|&v| v == y[0]) {
        return Err(Error::ConstantY);
    }
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    Ok(1.0 - Loss::L2.calculate(estimates, y) / total)
}

struct Standardized {
    values: Vec<f64>,
    mean: f64,
    std: f64,
}

/// Rescales values to mean 0 and standard deviation 1.
/// Returns `None` if they are all identical.
fn standardize(mut values: Vec<f64>) -> Option<Standardized> {
    if values.iter().all(|&v| v == values[0]) {
        return None;
    }
    let m = values.len() as f64;
    let mean = values.iter().sum::<f64>() / m;
    let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m).sqrt();
    for v in &mut values {
        *v = (*v - mean) / std;
    }
    Some(Standardized { values, mean, std })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn train(x: &[f64], y: &[f64], rate: f64, iterations: usize) -> Result<Model, Error> {
        Trainer::new()
            .learning_rate(rate)
            .iterations(iterations)
            .fit(x, y)
    }

    #[test]
    fn recovers_a_known_line() {
        let x = [10_000.0, 50_000.0, 120_000.0, 200_000.0];
        let y = x.map(|v| 8000.0 - 0.02 * v);
        let model = train(&x, &y, 0.1, 10_000).unwrap();
        assert!((model.theta0 - 8000.0).abs() < 1e-3);
        assert!((model.theta1 + 0.02).abs() < 1e-6);
    }

    #[test]
    fn converges_with_an_outlier() {
        // 99 points below 1 and one at 1000.
        let mut x: Vec<f64> = (0..99).map(|v| v as f64 / 100.0).collect();
        x.push(1000.0);
        let y: Vec<f64> = x.iter().map(|v| 5.0 + 2.0 * v).collect();
        let model = Trainer::new().fit(&x, &y).unwrap();
        assert!((model.theta0 - 5.0).abs() < 1e-6);
        assert!((model.theta1 - 2.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_unusable_data() {
        assert_eq!(train(&[], &[], 0.1, 10), Err(Error::NotEnoughData));
        assert_eq!(
            train(&[1.0, 2.0], &[1.0], 0.1, 10),
            Err(Error::LengthMismatch { x: 2, y: 1 })
        );
        assert_eq!(
            train(&[5.0, 5.0], &[1.0, 2.0], 0.1, 10),
            Err(Error::ConstantX)
        );
    }

    #[test]
    fn rejects_non_finite_input() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                train(&[1.0, bad], &[1.0, 2.0], 0.1, 10),
                Err(Error::NonFiniteInput)
            );
            assert_eq!(
                train(&[1.0, 2.0], &[1.0, bad], 0.1, 10),
                Err(Error::NonFiniteInput)
            );
        }
    }

    #[test]
    fn rejects_invalid_learning_rate() {
        for rate in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                train(&[1.0, 2.0], &[1.0, 2.0], rate, 10),
                Err(Error::InvalidLearningRate)
            );
        }
    }

    #[test]
    fn regularization_makes_the_slope_smaller() {
        let (x, y) = ([1.0, 2.0, 4.0, 7.0], [3.0, 4.0, 9.0, 12.0]);
        let plain = Trainer::new().fit(&x, &y).unwrap();
        for strength in [0.0, 0.1, 1.0, 50.0, 1e6] {
            let model = Trainer::new().regularization(strength).fit(&x, &y).unwrap();
            // With one input, the best slope has this formula.
            let expected = plain.theta1 / (1.0 + strength);
            assert!((model.theta1 / expected - 1.0).abs() < 1e-9, "{strength}");
            // The mean of the estimates stays the mean of y.
            assert!((model.estimate(3.5) - 7.0).abs() < 1e-9, "{strength}");
        }
        for wrong in [-0.1, f64::NAN, f64::INFINITY] {
            let trainer = Trainer::new().regularization(wrong);
            assert_eq!(trainer.fit(&x, &y), Err(Error::InvalidRegularization));
        }
    }

    #[test]
    fn reports_divergence() {
        assert_eq!(
            train(&[0.0, 1.0], &[0.0, 1.0], 100.0, 10_000),
            Err(Error::Diverged)
        );
    }

    #[test]
    fn mean_squared_error_averages_squared_errors() {
        let model = Model {
            theta0: 0.0,
            theta1: 1.0,
        };
        // Errors are 0, 1 and -2.
        assert_eq!(
            model.mean_squared_error(&[1.0, 2.0, 3.0], &[1.0, 1.0, 5.0]),
            Ok(5.0 / 3.0)
        );
        assert_eq!(
            model.mean_squared_error(&[], &[]),
            Err(Error::NotEnoughData)
        );
    }

    #[test]
    fn r_squared_compares_with_the_mean() {
        let (x, y) = ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]);
        let perfect = Model {
            theta0: 0.0,
            theta1: 1.0,
        };
        let mean_only = Model {
            theta0: 2.0,
            theta1: 0.0,
        };
        assert_eq!(perfect.r_squared(&x, &y), Ok(1.0));
        assert_eq!(mean_only.r_squared(&x, &y), Ok(0.0));
        assert_eq!(perfect.r_squared(&x, &[4.0; 3]), Err(Error::ConstantY));
    }

    #[test]
    fn loss_measures_the_errors_of_the_model() {
        let model = Model {
            theta0: 1.0,
            theta1: 2.0,
        };
        // Estimates are 3, 5 and 7; errors are 0, 1 and -2.
        let (x, y) = ([1.0, 2.0, 3.0], [3.0, 4.0, 9.0]);
        assert_eq!(model.loss(Loss::L1, &x, &y), Ok(3.0));
        assert_eq!(model.loss(Loss::Mae, &x, &y), Ok(1.0));
        assert_eq!(model.loss(Loss::L2, &x, &y), Ok(5.0));
        assert_eq!(
            model.loss(Loss::Mse, &x, &y),
            model.mean_squared_error(&x, &y)
        );
        assert_eq!(model.loss(Loss::Rmse, &x, &y), Ok((5.0_f64 / 3.0).sqrt()));
        for &loss in Loss::ALL {
            assert_eq!(model.loss(loss, &[], &[]), Err(Error::NotEnoughData));
        }
    }

    #[test]
    fn training_finds_the_lowest_squared_losses() {
        let (x, y) = ([1.0, 2.0, 4.0, 7.0], [3.0, 4.0, 9.0, 12.0]);
        let best = Trainer::new().fit(&x, &y).unwrap();
        for (d0, d1) in [(0.1, 0.0), (-0.1, 0.0), (0.0, 0.1), (0.0, -0.1)] {
            let other = Model {
                theta0: best.theta0 + d0,
                theta1: best.theta1 + d1,
            };
            for loss in [Loss::L2, Loss::Mse, Loss::Rmse] {
                assert!(
                    best.loss(loss, &x, &y).unwrap() < other.loss(loss, &x, &y).unwrap(),
                    "{loss}"
                );
            }
        }
    }
}
