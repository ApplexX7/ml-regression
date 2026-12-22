use crate::Error;

/// Data in two parts: one to train a model, and one to test it on rows that it has
/// never seen.
///
/// A model can learn its training data by heart, with all its accidents, and then be
/// bad on new data. This is called overfitting. The scores on the training data do not
/// show it, but the ones on the test data do.
///
/// It works with one input (`Split<f64>`) and with rows of inputs, such as
/// `Split<[f64; 2]>` or `Split<Vec<f64>>`. The results are numbers, or groups for
/// [`Trainer::fit_multiclass`](crate::Trainer::fit_multiclass), such as
/// `Split<[f64; 2], &str>`.
///
/// ```
/// use ml_regression::{Split, Trainer};
///
/// let sizes = [30.0, 42.0, 50.0, 58.0, 65.0, 71.0, 80.0, 88.0, 95.0, 120.0];
/// let prices = [105.0, 140.0, 158.0, 190.0, 201.0, 228.0, 251.0, 270.0, 302.0, 371.0];
///
/// // Keeps 30% of the rows for the test.
/// let data = Split::new(&sizes, &prices, 0.3)?;
/// assert_eq!((data.train_x.len(), data.test_x.len()), (7, 3));
///
/// let model = Trainer::new().fit(&data.train_x, &data.train_y)?;
/// println!("training: {}", model.r_squared(&data.train_x, &data.train_y)?);
/// println!("new data: {}", model.r_squared(&data.test_x, &data.test_y)?);
/// # Ok::<(), ml_regression::Error>(())
/// ```
///
/// With little data, one test depends a lot on luck. For several tests, see
/// [`Folds`](crate::Folds).
///
/// If you already have two sets of data, fill the fields yourself.
#[derive(Debug, Clone, PartialEq)]
pub struct Split<X, Y = f64> {
    /// The inputs to train with.
    pub train_x: Vec<X>,
    /// The results to train with.
    pub train_y: Vec<Y>,
    /// The inputs to test with.
    pub test_x: Vec<X>,
    /// The results to test with.
    pub test_y: Vec<Y>,
}

impl<X: Clone, Y: Clone> Split<X, Y> {
    /// Mixes the rows and keeps a part of them for the test: 0.2 keeps 20%, which is a
    /// good choice for most data.
    ///
    /// The same data always gives the same two parts, so the results can be repeated.
    /// For other parts, use [`Split::with_seed`].
    ///
    /// Both parts have at least 2 rows. It fails with [`Error::NotEnoughData`] if there
    /// are fewer than 4 rows, and with [`Error::InvalidTestShare`] if `test_share` is
    /// not between 0 and 1.
    ///
    /// Do not mix rows that follow each other in time, such as the sales of each day:
    /// the model would learn from the future. Train with the first ones and test with
    /// the last ones instead.
    pub fn new(x: &[X], y: &[Y], test_share: f64) -> Result<Self, Error> {
        Self::with_seed(x, y, test_share, 0)
    }

    /// Like [`Split::new`], but each `seed` mixes the rows in another way.
    ///
    /// With little data, the scores depend on which rows are in the test. Trying a few
    /// seeds shows how much.
    pub fn with_seed(x: &[X], y: &[Y], test_share: f64, seed: u64) -> Result<Self, Error> {
        if x.len() != y.len() {
            return Err(Error::LengthMismatch {
                x: x.len(),
                y: y.len(),
            });
        }
        if !(test_share > 0.0 && test_share < 1.0) {
            return Err(Error::InvalidTestShare);
        }
        if x.len() < 4 {
            return Err(Error::NotEnoughData);
        }
        let tests = (x.len() as f64 * test_share).round() as usize;
        let tests = tests.clamp(2, x.len() - 2);

        let order = shuffled(x.len(), seed);
        let (test, train) = order.split_at(tests);
        let rows = |part: &[usize]| part.iter().map(|&row| x[row].clone()).collect();
        let results = |part: &[usize]| part.iter().map(|&row| y[row].clone()).collect();
        Ok(Self {
            train_x: rows(train),
            train_y: results(train),
            test_x: rows(test),
            test_y: results(test),
        })
    }
}

/// The loss of each step of a training, on the two parts of a [`Split`].
///
/// Both lists start with the loss before training, and have the same length. They
/// contain the mean squared error for linear and polynomial regression, and the log loss
/// for logistic regression, with two groups or more.
///
/// - **Both go down and end close to each other**: the model is as good on new data as
///   on the training data.
/// - **`train` goes down, but `test` goes up again or stays much higher**: the model is
///   overfitting. More rows, fewer inputs or
///   [`Trainer::regularization`](crate::Trainer::regularization) can help.
/// - **Both stay high**: the model is too simple for this data, or the inputs do not
///   explain the result.
///
/// `Plot::test_loss_to_svg` draws both, with the feature `plot`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Losses {
    /// The losses on the rows that the model learns from.
    pub train: Vec<f64>,
    /// The losses on the rows that it never sees.
    pub test: Vec<f64>,
}

/// The numbers from 0 to `count - 1` in a random order (Fisher-Yates).
pub(crate) fn shuffled(count: usize, seed: u64) -> Vec<usize> {
    let mut state = seed;
    // SplitMix64, a small generator of random numbers.
    let mut random = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order: Vec<usize> = (0..count).collect();
    for last in (1..count).rev() {
        order.swap(last, (random() % (last as u64 + 1)) as usize);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Trainer;

    #[test]
    fn keeps_every_row_once_and_with_its_result() {
        let x: Vec<[f64; 1]> = (0..50).map(|v| [f64::from(v)]).collect();
        let y: Vec<f64> = (0..50).map(|v| f64::from(v) * 2.0).collect();
        let split = Split::new(&x, &y, 0.2).unwrap();
        assert_eq!((split.train_x.len(), split.test_x.len()), (40, 10));

        let mut all = [split.train_x.clone(), split.test_x.clone()].concat();
        let results = [split.train_y.clone(), split.test_y.clone()].concat();
        assert!(all.iter().zip(&results).all(|(x, y)| x[0] * 2.0 == *y));
        assert_ne!(all, x);
        all.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert_eq!(all, x);

        assert_eq!(split, Split::new(&x, &y, 0.2).unwrap());
        assert_ne!(split, Split::with_seed(&x, &y, 0.2, 1).unwrap());
    }

    #[test]
    fn both_parts_have_at_least_two_rows() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        for (share, tests) in [(0.01, 2), (0.4, 2), (0.6, 3), (0.99, 3)] {
            let split = Split::new(&x, &x, share).unwrap();
            assert_eq!(split.test_x.len(), tests, "{share}");
        }
        assert_eq!(Split::new(&x[..3], &x[..3], 0.5), Err(Error::NotEnoughData));
        for share in [0.0, 1.0, -0.2, 20.0, f64::NAN] {
            assert_eq!(Split::new(&x, &x, share), Err(Error::InvalidTestShare));
        }
        assert_eq!(
            Split::new(&x, &x[..4], 0.2),
            Err(Error::LengthMismatch { x: 5, y: 4 })
        );
    }

    /// Rows with inputs that are only noise, except the first one.
    fn noisy(rows: u32, inputs: u32) -> (Vec<Vec<f64>>, Vec<f64>) {
        let noise = |i: u32| (f64::from(i) * 12.9898).sin() * 43758.5453 % 1.0;
        let x: Vec<Vec<f64>> = (0..rows)
            .map(|row| (0..inputs).map(|i| noise(row * 64 + i)).collect())
            .collect();
        let y = x.iter().enumerate();
        let y = y.map(|(row, x)| 50.0 + x[0] + noise(row as u32 * 64 + 63));
        let y = y.collect();
        (x, y)
    }

    #[test]
    fn the_test_losses_end_with_the_ones_of_the_model() {
        let (x, y) = noisy(60, 3);
        let data = Split::new(&x, &y, 0.3).unwrap();
        let trainer = Trainer::new();
        let (model, losses) = trainer.fit_multi_and_test(&data).unwrap();
        assert_eq!(
            model,
            trainer.fit_multi(&data.train_x, &data.train_y).unwrap()
        );
        assert_eq!(losses.train.len(), losses.test.len());
        let last = [losses.train.last(), losses.test.last()].map(|v| *v.unwrap());
        let train = model.mean_squared_error(&data.train_x, &data.train_y);
        let test = model.mean_squared_error(&data.test_x, &data.test_y);
        assert!((last[0] / train.unwrap() - 1.0).abs() < 1e-9);
        assert!((last[1] / test.unwrap() - 1.0).abs() < 1e-9);

        let yes: Vec<f64> = y.iter().map(|&y| f64::from(y > 50.0)).collect();
        let data = Split::new(&x, &yes, 0.3).unwrap();
        let (model, losses) = trainer.fit_logistic_and_test(&data).unwrap();
        let expected = trainer.fit_logistic(&data.train_x, &data.train_y).unwrap();
        assert_eq!(model, expected);
        assert_eq!(losses.train.len(), losses.test.len());
        let test = model.log_loss(&data.test_x, &data.test_y).unwrap();
        // The model can be a very small step further than the last loss.
        assert!((losses.test.last().unwrap() - test).abs() < 1e-6);

        // With one input, it is the same model as from `fit`.
        let x: Vec<f64> = x.iter().map(|row| row[0]).collect();
        let data = Split::new(&x, &y, 0.3).unwrap();
        let (model, losses) = trainer.fit_and_test(&data).unwrap();
        assert_eq!(model, trainer.fit(&data.train_x, &data.train_y).unwrap());
        let test = model.mean_squared_error(&data.test_x, &data.test_y);
        assert!((losses.test.last().unwrap() / test.unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn shows_overfitting() {
        let last = |(x, y): (Vec<Vec<f64>>, Vec<f64>)| {
            let data = Split::new(&x, &y, 0.3).unwrap();
            let (_, losses) = Trainer::new().fit_multi_and_test(&data).unwrap();
            let best = losses.test.iter().copied().fold(f64::INFINITY, f64::min);
            let last = |losses: &[f64]| losses[losses.len() - 1];
            (last(&losses.train), last(&losses.test), best)
        };
        // Few rows and many inputs: the test loss goes up again.
        let (train, test, best) = last(noisy(30, 15));
        assert!(
            test > 3.0 * train && test > 1.2 * best,
            "{train} {test} {best}"
        );
        // Many rows and few inputs.
        let (train, test, _) = last(noisy(2000, 2));
        assert!(test < 1.2 * train, "{train} {test}");
    }

    #[test]
    fn regularization_helps_against_overfitting() {
        let score = |strength: f64| {
            let (x, y) = noisy(30, 15);
            let data = Split::new(&x, &y, 0.3).unwrap();
            let trainer = Trainer::new().regularization(strength);
            let model = trainer.fit_multi(&data.train_x, &data.train_y).unwrap();
            let loss = |x: &[Vec<f64>], y: &[f64]| model.mean_squared_error(x, y).unwrap();
            (
                loss(&data.train_x, &data.train_y),
                loss(&data.test_x, &data.test_y),
            )
        };
        let (plain, regular) = (score(0.0), score(0.5));
        assert!(regular.0 > plain.0, "{plain:?} {regular:?}");
        assert!(regular.1 < 0.7 * plain.1, "{plain:?} {regular:?}");
    }

    #[test]
    fn the_path_follows_the_training() {
        let (rows, y) = noisy(40, 1);
        let x: Vec<f64> = rows.iter().map(|row| row[0]).collect();
        for trainer in [Trainer::new(), Trainer::new().iterations(5)] {
            let (model, path) = trainer.fit_with_path(&x, &y).unwrap();
            let (expected, losses) = trainer.fit_with_losses(&x, &y).unwrap();
            assert_eq!(model, expected);
            assert_eq!(path.last(), Some(&model));
            assert_eq!(path.len(), losses.len());
            for (step, loss) in path.iter().zip(&losses) {
                let found = step.mean_squared_error(&x, &y).unwrap();
                assert!(
                    (found - loss).abs() < 1e-9 * loss.max(1.0),
                    "{found} {loss}"
                );
            }
        }

        let yes: Vec<f64> = y.iter().map(|&y| f64::from(y > 50.5)).collect();
        let (model, path) = Trainer::new().fit_logistic_with_path(&rows, &yes).unwrap();
        let (expected, losses) = Trainer::new()
            .fit_logistic_with_losses(&rows, &yes)
            .unwrap();
        assert_eq!(model, expected);
        assert_eq!(path.last(), Some(&model));
        assert!(path.len() == losses.len() || path.len() == losses.len() + 1);
        for (step, loss) in path.iter().zip(&losses) {
            let found = step.log_loss(&rows, &yes).unwrap();
            assert!((found - loss).abs() < 1e-9, "{found} {loss}");
        }
    }

    #[test]
    fn rejects_test_data_that_does_not_fit() {
        let data = |test_x: Vec<Vec<f64>>, test_y: Vec<f64>| Split {
            train_x: vec![vec![1.0], vec![2.0], vec![3.0]],
            train_y: vec![0.0, 1.0, 1.0],
            test_x,
            test_y,
        };
        let trainer = Trainer::new();
        let wide = data(vec![vec![1.0, 2.0]; 2], vec![0.0, 1.0]);
        let mismatch = Error::InputCountMismatch {
            expected: 1,
            found: 2,
        };
        assert_eq!(trainer.fit_multi_and_test(&wide), Err(mismatch));
        assert_eq!(trainer.fit_logistic_and_test(&wide), Err(mismatch));
        let empty = data(vec![], vec![]);
        assert_eq!(
            trainer.fit_multi_and_test(&empty),
            Err(Error::NotEnoughData)
        );
        let wrong = data(vec![vec![1.0]; 2], vec![0.0, 3.0]);
        assert_eq!(
            trainer.fit_logistic_and_test(&wrong),
            Err(Error::InvalidAnswer { index: 1 })
        );
        let constant = Split {
            train_x: vec![1.0; 3],
            train_y: vec![1.0, 2.0, 3.0],
            test_x: vec![1.0; 2],
            test_y: vec![1.0; 2],
        };
        assert_eq!(trainer.fit_and_test(&constant), Err(Error::ConstantX));
    }
}
