//! Gradient descent for linear regression, with one or several inputs.

use crate::math::dot;
use crate::{LEARNING_RATE, Losses, Standardized, Trainer};

/// How many rows are read at a time. A block of all the inputs fits in the fast
/// memory of the processor.
const BLOCK: usize = 1024;
/// After how many steps the thetas are remembered, to see if they come back.
const REMEMBER: usize = 100;

/// What the gradient needs to know about the data.
///
/// The gradient of the mean squared error only uses the means of the products
/// between the inputs and `y`. They never change, so they are calculated once.
/// A step then takes the same time for ten rows and for a million.
pub(crate) struct Summary {
    /// The mean of `x[i] * x[j]` for each pair of inputs, row by row.
    inputs: Vec<f64>,
    /// The mean of `x[i] * (y - y_mean)` for each input.
    with_y: Vec<f64>,
    y_mean: f64,
    y_variance: f64,
}

impl Summary {
    pub(crate) fn new(columns: &[Standardized], y: &[f64]) -> Self {
        Self::with_products(mean_products(columns), columns, y)
    }

    /// For inputs that have nothing in common, so the means of their products are known:
    /// 1 for an input with itself, and 0 for two different ones. Calculating them would
    /// take time, and give tiny numbers instead of 0.
    pub(crate) fn independent(columns: &[Standardized], y: &[f64]) -> Self {
        let count = columns.len();
        let mut products = vec![0.0; count * count];
        products
            .iter_mut()
            .step_by(count + 1)
            .for_each(|mean| *mean = 1.0);
        Self::with_products(products, columns, y)
    }

    fn with_products(inputs: Vec<f64>, columns: &[Standardized], y: &[f64]) -> Self {
        let m = y.len() as f64;
        let y_mean = y.iter().sum::<f64>() / m;
        let centered: Vec<f64> = y.iter().map(|y| y - y_mean).collect();
        let with_y = columns.iter().map(|x| dot(&x.values, &centered) / m);
        Self {
            inputs,
            with_y: with_y.collect(),
            y_mean,
            y_variance: dot(&centered, &centered) / m,
        }
    }
}

/// The same for the test data, to calculate only its loss.
///
/// Its inputs are scaled like the training data, so their mean is not exactly 0.
/// `theta0` therefore counts as the theta of an input that is always 1.
pub(crate) struct TestSummary {
    inputs: Vec<f64>,
    with_y: Vec<f64>,
    y_mean: f64,
    y_variance: f64,
}

impl TestSummary {
    pub(crate) fn new(mut columns: Vec<Standardized>, y: &[f64]) -> Self {
        let ones = Standardized {
            values: vec![1.0; y.len()],
            mean: 0.0,
            std: 1.0,
        };
        columns.insert(0, ones);
        let summary = Summary::new(&columns, y);
        Self {
            inputs: summary.inputs,
            with_y: summary.with_y,
            y_mean: summary.y_mean,
            y_variance: summary.y_variance,
        }
    }

    /// The mean squared error for these thetas.
    fn loss(&self, theta0: f64, thetas: &[f64]) -> f64 {
        let all: Vec<f64> = [&[theta0 - self.y_mean], thetas].concat();
        let rows = self.inputs.chunks_exact(all.len());
        let mut loss = self.y_variance;
        for ((theta, row), with_y) in all.iter().zip(rows).zip(&self.with_y) {
            loss += theta * (dot(row, &all) - 2.0 * with_y);
        }
        loss.max(0.0)
    }
}

/// The mean of `x[i] * x[j]` for each pair of inputs, row by row. For standardized
/// inputs, this is their correlation.
pub(crate) fn mean_products(columns: &[Standardized]) -> Vec<f64> {
    let count = columns.len();
    let m = columns[0].values.len();
    let mut means = vec![0.0; count * count];
    for start in (0..m).step_by(BLOCK) {
        let rows = start..m.min(start + BLOCK);
        for (i, a) in columns.iter().enumerate() {
            for (j, b) in columns.iter().enumerate().skip(i) {
                means[i * count + j] += dot(&a.values[rows.clone()], &b.values[rows.clone()]);
            }
        }
    }
    for i in 0..count {
        for j in i..count {
            means[i * count + j] /= m as f64;
            means[j * count + i] = means[i * count + j];
        }
    }
    means
}

impl Trainer {
    /// Finds the thetas for the standardized inputs of `summary`. If `losses` is given, it
    /// receives the mean squared error before training and after each step, also on
    /// the test data if there is some. If `path` is given, it receives `theta0` and the
    /// thetas at the same moments.
    ///
    /// These are the usual steps of gradient descent over the whole dataset:
    ///
    /// ```text
    /// theta0   -= learning_rate * mean(estimate - y)
    /// theta[i] -= learning_rate * mean((estimate - y) * x[i])
    /// ```
    ///
    /// `strengths` is the regularization of each theta. Each step then also divides
    /// `theta[i]` by a number that depends on it, which pulls it towards 0. Unlike a larger gradient, this works with any strength.
    pub(crate) fn descend_linear(
        &self,
        summary: &Summary,
        strengths: &[f64],
        test: Option<&TestSummary>,
        mut losses: Option<&mut Losses>,
        mut path: Option<&mut Vec<Vec<f64>>>,
    ) -> (f64, Vec<f64>) {
        let learning_rate = self.learning_rate.unwrap_or(LEARNING_RATE);
        let count = summary.with_y.len();
        let mut theta0 = 0.0;
        let mut thetas = vec![0.0; count];
        let mut gradients = vec![0.0; count];
        let mut earlier = (f64::NAN, Vec::new());

        for step in 0.. {
            // The mean of each standardized input is 0, so it disappears here.
            let gradient0 = theta0 - summary.y_mean;
            let rows = summary.inputs.chunks_exact(count);
            for ((gradient, row), with_y) in gradients.iter_mut().zip(rows).zip(&summary.with_y) {
                *gradient = dot(row, &thetas) - with_y;
            }
            if let Some(losses) = &mut losses {
                let mut loss = summary.y_variance + gradient0 * gradient0;
                for ((theta, gradient), with_y) in
                    thetas.iter().zip(&gradients).zip(&summary.with_y)
                {
                    loss += theta * (gradient - with_y);
                }
                // Rounding can put a perfect fit slightly below 0.
                losses.train.push(loss.max(0.0));
                if let Some(test) = test {
                    losses.test.push(test.loss(theta0, &thetas));
                }
            }
            if let Some(path) = &mut path {
                path.push([&[theta0][..], &thetas].concat());
            }
            if step == self.iterations {
                break;
            }

            // All gradients use the old thetas, so the thetas are updated
            // simultaneously.
            let mut changed = update(&mut theta0, gradient0, learning_rate, 1.0);
            for ((theta, gradient), strength) in thetas.iter_mut().zip(&gradients).zip(strengths) {
                let shrink = 1.0 + learning_rate * strength;
                changed |= update(theta, *gradient, learning_rate, shrink);
            }
            // All the next steps would give exactly the same thetas, or the same ones again
            // and again: rounding can make the last digit go up and down forever.
            if !changed || (theta0 == earlier.0 && thetas == earlier.1) {
                break;
            }
            if step % REMEMBER == 0 {
                earlier = (theta0, thetas.clone());
            }
        }
        (theta0, thetas)
    }
}

/// Moves one theta, and returns whether its value is different.
fn update(theta: &mut f64, gradient: f64, learning_rate: f64, shrink: f64) -> bool {
    let old = *theta;
    *theta = (*theta - learning_rate * gradient) / shrink;
    *theta != old
}
