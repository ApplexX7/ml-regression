//! Simple linear regression (one feature) trained with gradient descent.

/// The two parameters of the line `y = theta0 + theta1 * x`.
/// The default is an untrained model: both are 0.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Model {
    pub theta0: f64,
    pub theta1: f64,
}

impl Model {
    /// The hypothesis: `estimate(x) = theta0 + (theta1 * x)`.
    pub fn estimate(&self, x: f64) -> f64 {
        self.theta0 + (self.theta1 * x)
    }
}
