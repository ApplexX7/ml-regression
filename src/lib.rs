//! Linear regression with one or several inputs, trained with gradient descent.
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
//! For several inputs, see [`Trainer::fit_multi`].
//!
//! # Optional features
//!
//! - `csv`: reads datasets from CSV files, saves and loads trained models
//! - `plot`: draws the data and the regression line as an SVG image

#![warn(missing_docs)]

mod error;
#[cfg(feature = "csv")]
mod file;
mod multi;
#[cfg(feature = "plot")]
mod plot;

pub use error::Error;
#[cfg(feature = "csv")]
pub use file::{FileError, csv_columns, read_csv, read_csv_multi};
pub use multi::MultiModel;
#[cfg(feature = "plot")]
pub use plot::Plot;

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

    /// Mean squared error on the given points. 0 is a perfect fit.
    pub fn mean_squared_error(&self, x: &[f64], y: &[f64]) -> Result<f64, Error> {
        check_data(x, y)?;
        Ok(mean_squared_error(&self.estimate_all(x), y))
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

/// Trains a [`Model`] or a [`MultiModel`] with gradient descent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trainer {
    learning_rate: f64,
    iterations: usize,
}

impl Default for Trainer {
    /// A learning rate of 0.1 and 10,000 iterations.
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            iterations: 10_000,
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
    /// Too high and training fails with [`Error::Diverged`]; too low and it
    /// needs more iterations.
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets how many steps are made. With 0 the model stays untrained.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Fits a line to the points `(x[i], y[i])`.
    ///
    /// `x` is standardized during training (mean 0, standard deviation 1), so
    /// both parameters learn at the same speed whatever the data looks like.
    /// The returned model is converted back, so it works directly on the
    /// original units.
    ///
    /// All iterations are always run; there is no convergence check.
    pub fn fit(&self, x: &[f64], y: &[f64]) -> Result<Model, Error> {
        check_data(x, y)?;
        self.check_learning_rate()?;

        let Standardized { values, mean, std } = standardize(x).ok_or(Error::ConstantX)?;

        let mut model = Model::default();
        for _ in 0..self.iterations {
            model = gradient_step(model, &values, y, self.learning_rate);
        }

        // Undo the scaling:
        // t0 + t1 * (x - mean) / std  ==  (t0 - t1 * mean / std) + (t1 / std) * x
        let theta1 = model.theta1 / std;
        let theta0 = model.theta0 - theta1 * mean;
        if !theta0.is_finite() || !theta1.is_finite() {
            return Err(Error::Diverged);
        }
        Ok(Model { theta0, theta1 })
    }

    fn check_learning_rate(&self) -> Result<(), Error> {
        if self.learning_rate.is_finite() && self.learning_rate > 0.0 {
            Ok(())
        } else {
            Err(Error::InvalidLearningRate)
        }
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

fn squared_error_sum(estimates: &[f64], y: &[f64]) -> f64 {
    estimates.iter().zip(y).map(|(e, y)| (e - y).powi(2)).sum()
}

fn mean_squared_error(estimates: &[f64], y: &[f64]) -> f64 {
    squared_error_sum(estimates, y) / y.len() as f64
}

fn r_squared(estimates: &[f64], y: &[f64]) -> Result<f64, Error> {
    if y.iter().all(|&v| v == y[0]) {
        return Err(Error::ConstantY);
    }
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    Ok(1.0 - squared_error_sum(estimates, y) / total)
}

struct Standardized {
    values: Vec<f64>,
    mean: f64,
    std: f64,
}

/// Rescales values to mean 0 and standard deviation 1.
/// Returns `None` if they are all identical.
fn standardize(values: &[f64]) -> Option<Standardized> {
    if values.iter().all(|&v| v == values[0]) {
        return None;
    }
    let m = values.len() as f64;
    let mean = values.iter().sum::<f64>() / m;
    let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m).sqrt();
    let values = values.iter().map(|v| (v - mean) / std).collect();
    Some(Standardized { values, mean, std })
}

/// One step of gradient descent over the whole dataset.
fn gradient_step(model: Model, x: &[f64], y: &[f64], learning_rate: f64) -> Model {
    let m = x.len() as f64;
    let mut sum0 = 0.0;
    let mut sum1 = 0.0;
    for (&xi, &yi) in x.iter().zip(y) {
        let error = model.estimate(xi) - yi;
        sum0 += error;
        sum1 += error * xi;
    }
    let tmp_theta0 = learning_rate * (1.0 / m) * sum0;
    let tmp_theta1 = learning_rate * (1.0 / m) * sum1;

    // Both sums used the old model, so this updates the thetas simultaneously.
    Model {
        theta0: model.theta0 - tmp_theta0,
        theta1: model.theta1 - tmp_theta1,
    }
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
}
