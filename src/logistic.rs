use crate::multi::{check_rows, standardize_columns, undo_scaling, weighted_sum};
use crate::{Error, Standardized, Trainer};

/// Training stops when no theta would move by more than this, for a learning
/// rate of 1. The thetas are then as good as more training could make them.
const SMALL_GRADIENT: f64 = 1e-8;
/// How often training checks that it gets better and not worse.
const CHECK_EVERY: usize = 100;
/// Below this gradient, the loss changes so little that rounding can hide it.
const VISIBLE_GRADIENT: f64 = 1e-5;

/// A model that answers yes or no, with one or several inputs:
/// `probability = sigmoid(theta0 + thetas[0] * x[0] + thetas[1] * x[1] + ...)`
///
/// The sigmoid turns any number into a probability: `1 / (1 + e^-z)`.
///
/// Train it with [`Trainer::fit_logistic`]. In the data, an answer is 1 for yes
/// and 0 for no.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticModel {
    /// The intercept. If it is positive, the answer is yes when all inputs are
    /// 0.
    pub theta0: f64,
    /// One value per input, in the same order as the inputs. A positive one
    /// means that yes becomes more likely when the input grows.
    pub thetas: Vec<f64>,
}

impl LogisticModel {
    /// The probability that the answer is yes for one row of inputs, from 0 to
    /// 1.
    ///
    /// Fails if `x` does not have one value per input of the model.
    pub fn probability(&self, x: &[f64]) -> Result<f64, Error> {
        Ok(sigmoid(weighted_sum(self.theta0, &self.thetas, x)?))
    }

    /// The answer for one row of inputs: yes if its probability is at least
    /// 0.5.
    ///
    /// For another limit, compare [`LogisticModel::probability`] with it.
    pub fn predict(&self, x: &[f64]) -> Result<bool, Error> {
        Ok(self.probability(x)? >= 0.5)
    }

    /// The share of rows with a correct answer, from 0 to 1.
    ///
    /// If one answer is rare, also look at the [`ConfusionMatrix`]: when 95 of
    /// 100 answers are no, a model that always says no has an accuracy of 0.95.
    pub fn accuracy<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64]) -> Result<f64, Error> {
        Ok(self.confusion_matrix(x, y)?.accuracy())
    }

    /// Counts the correct answers and the two kinds of mistakes.
    ///
    /// ```
    /// use ml_regression::LogisticModel;
    ///
    /// // Yes from 5 on.
    /// let model = LogisticModel { theta0: -5.0, thetas: vec![1.0] };
    /// let x = [[1.0], [2.0], [6.0], [8.0], [9.0]];
    /// let y = [0.0, 1.0, 0.0, 1.0, 1.0];
    ///
    /// let matrix = model.confusion_matrix(&x, &y)?;
    /// assert_eq!(matrix.true_yes, 2); // 8 and 9
    /// assert_eq!(matrix.true_no, 1); // 1
    /// assert_eq!(matrix.false_yes, 1); // 6
    /// assert_eq!(matrix.false_no, 1); // 2
    /// assert_eq!(matrix.accuracy(), 0.6);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn confusion_matrix<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<ConfusionMatrix, Error> {
        check_rows(x, y)?;
        check_answers(y)?;
        let mut matrix = ConfusionMatrix::default();
        for (row, &y) in x.iter().zip(y) {
            let count = match (self.predict(row.as_ref())?, y == 1.0) {
                (true, true) => &mut matrix.true_yes,
                (false, false) => &mut matrix.true_no,
                (true, false) => &mut matrix.false_yes,
                (false, true) => &mut matrix.false_no,
            };
            *count += 1;
        }
        Ok(matrix)
    }

    /// The log loss, also called cross-entropy: the mean of `-ln(p)`, where `p`
    /// is the probability that the model gave to the real answer.
    ///
    /// This is what training lowers. 0 is perfect, and a model that always says
    /// 50% has about 0.693. Being sure of a wrong answer costs much more than
    /// hesitating.
    pub fn log_loss<R: AsRef<[f64]>>(&self, x: &[R], y: &[f64]) -> Result<f64, Error> {
        check_rows(x, y)?;
        check_answers(y)?;
        let mut sum = 0.0;
        for (row, &y) in x.iter().zip(y) {
            let z = weighted_sum(self.theta0, &self.thetas, row.as_ref())?;
            sum += row_loss(z, y);
        }
        Ok(sum / y.len() as f64)
    }
}

/// How many answers of a [`LogisticModel`] are correct, and which mistakes it
/// makes. See [`LogisticModel::confusion_matrix`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConfusionMatrix {
    /// The model says yes, and it is yes.
    pub true_yes: usize,
    /// The model says no, and it is no.
    pub true_no: usize,
    /// The model says yes, but it is no.
    pub false_yes: usize,
    /// The model says no, but it is yes.
    pub false_no: usize,
}

impl ConfusionMatrix {
    /// The share of correct answers, from 0 to 1.
    pub fn accuracy(&self) -> f64 {
        let correct = self.true_yes + self.true_no;
        correct as f64 / (correct + self.false_yes + self.false_no) as f64
    }

    /// When the model says yes, how often it is right, from 0 to 1.
    ///
    /// Important when a wrong yes is costly, such as an email that is put in
    /// the spam folder by mistake. `None` if the model never says yes.
    pub fn precision(&self) -> Option<f64> {
        share(self.true_yes, self.false_yes)
    }

    /// How many of the real yes the model finds, from 0 to 1.
    ///
    /// Important when a missed yes is costly, such as an illness that is not
    /// found. `None` if there is no real yes.
    pub fn recall(&self) -> Option<f64> {
        share(self.true_yes, self.false_no)
    }
}

/// The share of `part` in the total of both.
fn share(part: usize, other: usize) -> Option<f64> {
    (part + other > 0).then(|| part as f64 / (part + other) as f64)
}

impl Trainer {
    /// Fits a model that answers yes or no: `x[i]` is the row of inputs that
    /// goes with the answer `y[i]`, which is 1 for yes and 0 for no.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// // Visits to a shop, and whether the customer bought something.
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    ///
    /// let model = Trainer::new().fit_logistic(&visits, &bought)?;
    /// assert!(model.predict(&[8.0])?);
    /// assert!(model.probability(&[8.0])? > model.probability(&[2.0])?);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// Each input is standardized during training, like in [`Trainer::fit`].
    ///
    /// Training stops before the last iteration when the model does not get
    /// better anymore.
    ///
    /// If an input separates the answers perfectly, such as yes for everybody
    /// above 5 visits and no for the others, there is no best model: the
    /// probabilities get closer to 0 and 1 with every iteration. The answers are
    /// still correct, but the size of the thetas means little.
    pub fn fit_logistic<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<LogisticModel, Error> {
        let inputs = check_rows(x, y)?;
        check_answers(y)?;
        if y.iter().all(|&v| v == y[0]) {
            return Err(Error::SingleAnswer);
        }
        self.check_learning_rate()?;
        let columns = standardize_columns(x, inputs)?;

        let mut theta0 = 0.0;
        let mut thetas = vec![0.0; inputs];
        self.descend(&mut theta0, &mut thetas, &columns, y)?;
        undo_scaling(&mut theta0, &mut thetas, &columns)?;
        Ok(LogisticModel { theta0, thetas })
    }

    /// Gradient descent on the log loss, over the whole dataset.
    fn descend(
        &self,
        theta0: &mut f64,
        thetas: &mut [f64],
        columns: &[Standardized],
        y: &[f64],
    ) -> Result<(), Error> {
        let m = y.len() as f64;
        // `theta0 + thetas[0] * x[0] + ...` for each row.
        let mut sums = vec![0.0; y.len()];
        let mut errors = vec![0.0; y.len()];
        let mut gradients = vec![0.0; thetas.len()];

        for iteration in 1..=self.iterations {
            for ((error, &sum), &y) in errors.iter_mut().zip(&sums).zip(y) {
                *error = sigmoid(sum) - y;
            }
            // All gradients use the old thetas, so the thetas are updated
            // simultaneously.
            let gradient0 = errors.iter().sum::<f64>() / m;
            for (gradient, column) in gradients.iter_mut().zip(columns) {
                let products = errors.iter().zip(&column.values).map(|(e, x)| e * x);
                *gradient = products.sum::<f64>() / m;
            }
            let largest = gradients
                .iter()
                .fold(gradient0.abs(), |largest, g| largest.max(g.abs()));
            if largest < SMALL_GRADIENT {
                break;
            }

            // The loss is slow to calculate, so it is not done in every step.
            let check = largest > VISIBLE_GRADIENT
                && (iteration % CHECK_EVERY == 0 || iteration == self.iterations);
            let before = if check { mean_loss(&sums, y) } else { 0.0 };

            *theta0 -= self.learning_rate * gradient0;
            for (theta, gradient) in thetas.iter_mut().zip(&gradients) {
                *theta -= self.learning_rate * gradient;
            }
            sums.fill(*theta0);
            for (theta, column) in thetas.iter().zip(columns) {
                for (sum, x) in sums.iter_mut().zip(&column.values) {
                    *sum += theta * x;
                }
            }

            // With steps that are too large, the thetas jump around the best
            // ones without going to infinity, and the loss goes up.
            if check {
                let after = mean_loss(&sums, y);
                if after.is_nan() || after >= before {
                    return Err(Error::Diverged);
                }
            }
        }
        Ok(())
    }
}

/// Checks that each answer is 0 or 1.
fn check_answers(y: &[f64]) -> Result<(), Error> {
    match y.iter().position(|&v| v != 0.0 && v != 1.0) {
        Some(index) => Err(Error::InvalidAnswer { index }),
        None => Ok(()),
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// The log loss of one row. The same as `-ln(sigmoid(z))` for yes and
/// `-ln(1 - sigmoid(z))` for no, but exact for probabilities close to 0 and 1.
fn row_loss(z: f64, y: f64) -> f64 {
    let z = if y == 1.0 { -z } else { z };
    // ln(1 + e^z)
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

fn mean_loss(sums: &[f64], y: &[f64]) -> f64 {
    let total: f64 = sums.iter().zip(y).map(|(&z, &y)| row_loss(z, y)).sum();
    total / y.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hours of study and whether the exam was passed, the example of the
    /// Wikipedia article about logistic regression.
    const HOURS: [f64; 20] = [
        0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00,
        4.25, 4.50, 4.75, 5.00, 5.50,
    ];
    const PASSED: [f64; 20] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0,
    ];

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() < tolerance
    }

    #[test]
    fn finds_the_published_thetas() {
        let x = HOURS.map(|v| [v]);
        let model = Trainer::new().fit_logistic(&x, &PASSED).unwrap();
        // The article gives -4.1 and 1.5, and these probabilities.
        assert!(close(model.theta0, -4.1, 0.05), "{model:?}");
        assert!(close(model.thetas[0], 1.5, 0.05), "{model:?}");
        for (hours, expected) in [(1.0, 0.07), (2.0, 0.26), (3.0, 0.61), (4.0, 0.87)] {
            let found = model.probability(&[hours]).unwrap();
            assert!(close(found, expected, 0.005), "{hours} hours: {found}");
        }
    }

    #[test]
    fn no_other_thetas_are_better() {
        let x = HOURS.map(|v| [v, (v * 7.0).sin()]);
        let best = Trainer::new().fit_logistic(&x, &PASSED).unwrap();
        let loss = best.log_loss(&x, &PASSED).unwrap();
        for step in [-0.01, 0.01] {
            let mut moved = [best.clone(), best.clone(), best.clone()];
            moved[0].theta0 += step;
            moved[1].thetas[0] += step;
            moved[2].thetas[1] += step;
            for model in moved {
                assert!(model.log_loss(&x, &PASSED).unwrap() > loss);
            }
        }
    }

    #[test]
    fn stops_when_it_does_not_get_better() {
        let x = HOURS.map(|v| [v]);
        let fit = |iterations| {
            Trainer::new()
                .iterations(iterations)
                .fit_logistic(&x, &PASSED)
        };
        // Without stopping, this would take days.
        let model = fit(usize::MAX).unwrap();
        assert_eq!(model, fit(10_000).unwrap());
    }

    #[test]
    fn learns_inputs_on_different_scales() {
        // Income and number of children. Only the income matters.
        let x = [
            [20_000.0, 1.0],
            [30_000.0, 2.0],
            [40_000.0, 2.0],
            [45_000.0, 1.0],
            [50_000.0, 1.0],
            [60_000.0, 2.0],
            [70_000.0, 2.0],
            [80_000.0, 1.0],
        ];
        let y = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let model = Trainer::new().fit_logistic(&x, &y).unwrap();
        assert!(model.thetas[0] > 0.0);
        assert!(model.predict(&[75_000.0, 1.0]).unwrap());
        assert!(!model.predict(&[25_000.0, 1.0]).unwrap());
    }

    #[test]
    fn answers_perfectly_separated_data() {
        let x = [[1.0], [2.0], [3.0], [7.0], [8.0], [9.0]];
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let model = Trainer::new().fit_logistic(&x, &y).unwrap();
        assert_eq!(model.accuracy(&x, &y), Ok(1.0));
        assert!(close(model.probability(&[5.0]).unwrap(), 0.5, 1e-6));
    }

    #[test]
    fn rejects_unusable_data() {
        let fit = |x: &[Vec<f64>], y: &[f64]| Trainer::new().fit_logistic(x, y).unwrap_err();
        let x = [vec![1.0], vec![2.0], vec![3.0]];
        assert_eq!(fit(&x, &[0.0, 1.0, 2.0]), Error::InvalidAnswer { index: 2 });
        assert_eq!(fit(&x, &[1.0; 3]), Error::SingleAnswer);
        assert_eq!(fit(&x, &[0.0; 3]), Error::SingleAnswer);
        assert_eq!(fit(&x, &[0.0, 1.0]), Error::LengthMismatch { x: 3, y: 2 });
        assert_eq!(fit(&[], &[]), Error::NotEnoughData);
        assert_eq!(fit(&[vec![], vec![]], &[0.0, 1.0]), Error::NoInputs);
        assert_eq!(
            fit(&[vec![1.0], vec![f64::NAN]], &[0.0, 1.0]),
            Error::NonFiniteInput
        );
        assert_eq!(
            fit(&[vec![1.0, 4.0], vec![2.0, 4.0]], &[0.0, 1.0]),
            Error::ConstantInput { index: 1 }
        );
    }

    #[test]
    fn rejects_a_learning_rate_that_is_too_high() {
        let x = HOURS.map(|v| [v]);
        for rate in [20.0, 100.0, 1e6, 1e300] {
            let result = Trainer::new().learning_rate(rate).fit_logistic(&x, &PASSED);
            assert_eq!(result, Err(Error::Diverged), "{rate}");
        }
        for rate in [0.0, -1.0, f64::NAN] {
            let result = Trainer::new().learning_rate(rate).fit_logistic(&x, &PASSED);
            assert_eq!(result, Err(Error::InvalidLearningRate));
        }
    }

    #[test]
    fn needs_one_value_per_input() {
        let model = LogisticModel {
            theta0: 0.0,
            thetas: vec![1.0, 1.0],
        };
        let mismatch = Error::InputCountMismatch {
            expected: 2,
            found: 1,
        };
        assert_eq!(model.probability(&[1.0]), Err(mismatch));
        assert_eq!(model.predict(&[1.0]), Err(mismatch));
        assert_eq!(model.log_loss(&[[1.0], [2.0]], &[0.0, 1.0]), Err(mismatch));
        assert_eq!(model.accuracy(&[[1.0], [2.0]], &[0.0, 1.0]), Err(mismatch));
    }

    #[test]
    fn log_loss_measures_the_probabilities() {
        let model = |theta0| LogisticModel {
            theta0,
            thetas: vec![0.0],
        };
        let x = [[1.0], [2.0]];
        let y = [1.0, 0.0];
        assert_eq!(model(0.0).log_loss(&x, &y), Ok(2.0_f64.ln()));
        // A probability of 0.75 for yes.
        let expected = -(0.75_f64.ln() + 0.25_f64.ln()) / 2.0;
        let found = model(3.0_f64.ln()).log_loss(&x, &y).unwrap();
        assert!(close(found, expected, 1e-12));
        // Very sure, and wrong half of the time: large, but not infinite.
        assert_eq!(model(2000.0).log_loss(&x, &y), Ok(1000.0));
        assert_eq!(
            model(0.0).log_loss(&x, &[1.0, 0.5]),
            Err(Error::InvalidAnswer { index: 1 })
        );
    }

    #[test]
    fn describes_the_mistakes() {
        let matrix = ConfusionMatrix {
            true_yes: 6,
            true_no: 9,
            false_yes: 2,
            false_no: 3,
        };
        assert_eq!(matrix.accuracy(), 0.75);
        assert_eq!(matrix.precision(), Some(0.75));
        assert_eq!(matrix.recall(), Some(6.0 / 9.0));

        let always_no = ConfusionMatrix {
            true_no: 4,
            ..Default::default()
        };
        assert_eq!(always_no.precision(), None);
        assert_eq!(always_no.recall(), None);
    }
}
