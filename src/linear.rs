//! Gradient descent for linear regression, with one or several inputs.

use crate::math::dot;
use crate::{LEARNING_RATE, Standardized, Trainer};

/// How many rows are read at a time. A block of all the inputs fits in the fast
/// memory of the processor.
const BLOCK: usize = 1024;

/// What the gradient needs to know about the data.
///
/// The gradient of the mean squared error only uses the means of the products
/// between the inputs and `y`. They never change, so they are calculated once.
/// A step then takes the same time for ten rows and for a million.
struct Summary {
    /// The mean of `x[i] * x[j]` for each pair of inputs, row by row.
    inputs: Vec<f64>,
    /// The mean of `x[i] * (y - y_mean)` for each input.
    with_y: Vec<f64>,
    y_mean: f64,
    y_variance: f64,
}

impl Summary {
    fn new(columns: &[Standardized], y: &[f64]) -> Self {
        let m = y.len() as f64;
        let y_mean = y.iter().sum::<f64>() / m;
        let centered: Vec<f64> = y.iter().map(|y| y - y_mean).collect();
        let with_y = columns.iter().map(|x| dot(&x.values, &centered) / m);
        Self {
            inputs: mean_products(columns),
            with_y: with_y.collect(),
            y_mean,
            y_variance: dot(&centered, &centered) / m,
        }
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
    /// Finds the thetas for standardized inputs. If `losses` is given, it
    /// receives the mean squared error before training and after each step.
    ///
    /// These are the usual steps of gradient descent over the whole dataset:
    ///
    /// ```text
    /// theta0   -= learning_rate * mean(estimate - y)
    /// theta[i] -= learning_rate * mean((estimate - y) * x[i])
    /// ```
    pub(crate) fn descend_linear(
        &self,
        columns: &[Standardized],
        y: &[f64],
        mut losses: Option<&mut Vec<f64>>,
    ) -> (f64, Vec<f64>) {
        let learning_rate = self.learning_rate.unwrap_or(LEARNING_RATE);
        let count = columns.len();
        let summary = Summary::new(columns, y);
        let mut theta0 = 0.0;
        let mut thetas = vec![0.0; count];
        let mut gradients = vec![0.0; count];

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
                losses.push(loss.max(0.0));
            }
            if step == self.iterations {
                break;
            }

            // All gradients use the old thetas, so the thetas are updated
            // simultaneously.
            let mut changed = update(&mut theta0, gradient0, learning_rate);
            for (theta, gradient) in thetas.iter_mut().zip(&gradients) {
                changed |= update(theta, *gradient, learning_rate);
            }
            // All the next steps would give exactly the same thetas.
            if !changed {
                break;
            }
        }
        (theta0, thetas)
    }
}

/// Moves one theta, and returns whether its value is different.
fn update(theta: &mut f64, gradient: f64, learning_rate: f64) -> bool {
    let old = *theta;
    *theta -= learning_rate * gradient;
    *theta != old
}
