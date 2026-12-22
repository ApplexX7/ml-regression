use std::fmt;

/// A way to measure how far the estimates are from the real values.
///
/// The error of one row is `estimate - y`. Each loss combines the errors of
/// all the rows into one number. 0 is a perfect fit, and lower is better.
///
/// | Loss | Calculation | Unit |
/// | --- | --- | --- |
/// | [`L1`](Loss::L1) | sum of the absolute errors | same as `y` |
/// | [`Mae`](Loss::Mae) | mean of the absolute errors | same as `y` |
/// | [`L2`](Loss::L2) | sum of the squared errors | `y` squared |
/// | [`Mse`](Loss::Mse) | mean of the squared errors | `y` squared |
/// | [`Rmse`](Loss::Rmse) | square root of the MSE | same as `y` |
///
/// [`Rmse`](Loss::Rmse) is the default, because it is easy to read and is the
/// lowest for the same model as the one that training looks for.
///
/// These losses are for models that estimate a number. For yes or no, see
/// [`LogisticModel::log_loss`](crate::LogisticModel::log_loss), and for several groups
/// [`MulticlassModel::log_loss`](crate::MulticlassModel::log_loss).
///
/// A loss only measures a model. Training always lowers the mean squared
/// error, whatever the loss you choose here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Loss {
    /// Sum of the absolute errors: `sum(|estimate - y|)`.
    ///
    /// The total error over all the rows. It grows with the number of rows, so
    /// it cannot be used to compare datasets of different sizes.
    L1,
    /// Mean absolute error: `sum(|estimate - y|) / m`, for `m` rows.
    ///
    /// The average distance between the estimates and the real values. All
    /// errors count in proportion to their size, so a few extreme values change
    /// it less than the squared losses.
    Mae,
    /// Sum of the squared errors: `sum((estimate - y)^2)`.
    ///
    /// Large errors count much more than small ones. Like [`Loss::L1`], it
    /// grows with the number of rows.
    L2,
    /// Mean squared error: `sum((estimate - y)^2) / m`, for `m` rows.
    ///
    /// This is what training lowers. Large errors count much more than small
    /// ones. Its unit is the square of the unit of `y`, so the number is hard
    /// to read.
    Mse,
    /// Root mean squared error: `sqrt(sum((estimate - y)^2) / m)`, for `m`
    /// rows. The default.
    ///
    /// Like [`Loss::Mse`], large errors count more, but the result has the same
    /// unit as `y`.
    #[default]
    Rmse,
}

impl Loss {
    /// All the losses, for example to show a menu or to print each of them.
    pub const ALL: &'static [Loss] = &[Loss::L1, Loss::Mae, Loss::L2, Loss::Mse, Loss::Rmse];

    /// Calculates the loss from the estimates and the real values.
    ///
    /// Both slices must have the same length, and must not be empty.
    pub(crate) fn calculate(self, estimates: &[f64], y: &[f64]) -> f64 {
        let errors = estimates.iter().zip(y).map(|(estimate, y)| estimate - y);
        let m = y.len() as f64;
        match self {
            Loss::L1 => errors.map(f64::abs).sum(),
            Loss::Mae => Loss::L1.calculate(estimates, y) / m,
            Loss::L2 => errors.map(|error| error.powi(2)).sum(),
            Loss::Mse => Loss::L2.calculate(estimates, y) / m,
            Loss::Rmse => Loss::Mse.calculate(estimates, y).sqrt(),
        }
    }
}

/// The usual short name, such as `RMSE`.
impl fmt::Display for Loss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Loss::L1 => "L1",
            Loss::Mae => "MAE",
            Loss::L2 => "L2",
            Loss::Mse => "MSE",
            Loss::Rmse => "RMSE",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_loss_has_its_own_formula() {
        // The errors are 3, -4, 0 and 5.
        let estimates = [13.0, 16.0, 30.0, 45.0];
        let y = [10.0, 20.0, 30.0, 40.0];
        for (loss, expected) in [
            (Loss::L1, 12.0),
            (Loss::Mae, 3.0),
            (Loss::L2, 50.0),
            (Loss::Mse, 12.5),
            (Loss::Rmse, 12.5_f64.sqrt()),
        ] {
            assert_eq!(loss.calculate(&estimates, &y), expected, "{loss}");
            assert_eq!(loss.calculate(&y, &y), 0.0, "{loss}");
        }
    }

    #[test]
    fn only_the_sums_grow_with_the_number_of_rows() {
        let (estimates, y) = ([1.0, 4.0], [2.0, 2.0]);
        let (more_estimates, more_y) = ([1.0, 4.0, 1.0, 4.0], [2.0; 4]);
        for &loss in Loss::ALL {
            let (once, twice) = (
                loss.calculate(&estimates, &y),
                loss.calculate(&more_estimates, &more_y),
            );
            let growth = if matches!(loss, Loss::L1 | Loss::L2) {
                2.0
            } else {
                1.0
            };
            assert_eq!(twice, once * growth, "{loss}");
        }
    }

    #[test]
    fn losses_have_names_and_a_default() {
        assert_eq!(Loss::default(), Loss::Rmse);
        let names: Vec<String> = Loss::ALL.iter().map(Loss::to_string).collect();
        assert_eq!(names, ["L1", "MAE", "L2", "MSE", "RMSE"]);
        assert_eq!(format!("{:<6}|", Loss::L1), "L1    |");
    }
}
