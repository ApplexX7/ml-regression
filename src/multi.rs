use crate::Error;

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
        if x.len() != self.thetas.len() {
            return Err(Error::InputCountMismatch {
                expected: self.thetas.len(),
                found: x.len(),
            });
        }
        let sum: f64 = self.thetas.iter().zip(x).map(|(theta, x)| theta * x).sum();
        Ok(self.theta0 + sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
