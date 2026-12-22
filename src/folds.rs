//! Cross-validation: several tests on different parts of the data.

use crate::split::shuffled;
use crate::{Error, Split};
use std::fmt;

/// Data cut into parts for cross-validation: each part is the test data once, and the
/// model learns from all the others.
///
/// A [`Split`] tests a model only once, so with little data its score depends on which
/// rows are in the test. With 5 parts there are 5 scores, and every row is used for a test
/// once. Their mean is more reliable, and their deviation shows how much luck there is.
///
/// ```
/// use ml_regression::{Folds, Loss, Trainer};
///
/// let sizes = [30.0, 42.0, 50.0, 58.0, 65.0, 71.0, 80.0, 88.0, 95.0, 120.0];
/// let prices = [105.0, 140.0, 158.0, 190.0, 201.0, 228.0, 251.0, 270.0, 302.0, 371.0];
///
/// let folds = Folds::new(&sizes, &prices, 5)?;
/// let errors = folds.scores(|data| {
///     let model = Trainer::new().fit(&data.train_x, &data.train_y)?;
///     model.loss(Loss::Mae, &data.test_x, &data.test_y)
/// })?;
///
/// // The mean ± the deviation, in the unit of the price.
/// println!("The estimates are wrong by {errors:.1}");
/// assert!(errors.mean() < 10.0);
/// # Ok::<(), ml_regression::Error>(())
/// ```
///
/// It works with all the models, and with any score or loss. For answers of yes or no, use
/// [`Folds::balanced`].
///
/// R² compares the model with the mean of the test rows, so it needs several of them. With
/// only 2 or 3 rows in each part, it can be very low by accident, even for a good model.
/// Use a loss then, as here.
///
/// # Choosing a setting
///
/// Use the same parts for each choice, and keep the one with the best mean. Here it is the
/// degree of a curve, and it works in the same way for
/// [`Trainer::regularization`](crate::Trainer::regularization):
///
/// ```
/// use ml_regression::{Folds, Trainer};
///
/// // A curve with two bends, and some noise.
/// let x: Vec<f64> = (0..40).map(|i| f64::from(i) / 10.0).collect();
/// let y: Vec<f64> = x
///     .iter()
///     .map(|x| x * (x - 2.0) * (x - 4.0) + (x * 70.0).sin() * 0.3)
///     .collect();
///
/// let folds = Folds::new(&x, &y, 5)?;
/// let mut best = (0, f64::NEG_INFINITY);
/// for degree in 1..=8 {
///     let scores = folds.scores(|data| {
///         let model = Trainer::new().fit_polynomial(&data.train_x, &data.train_y, degree)?;
///         model.r_squared(&data.test_x, &data.test_y)
///     })?;
///     println!("degree {degree}: {scores}");
///     if scores.mean() > best.1 {
///         best = (degree, scores.mean());
///     }
/// }
///
/// // Then train once more, with all the data.
/// let model = Trainer::new().fit_polynomial(&x, &y, best.0)?;
/// # assert!(best.0 >= 3, "{best:?}");
/// # assert!(model.r_squared(&x, &y)? > 0.95);
/// # Ok::<(), ml_regression::Error>(())
/// ```
///
/// For a loss, the lowest mean is the best one. If two choices are almost the same, take
/// the simpler one. `Plot::scores_to_svg` draws all of them, with the feature `plot`.
///
/// The best of many choices also had some luck, so its score is a bit too good. For an
/// honest score at the end, keep some other rows that you use only once.
///
/// Do not use it for rows that follow each other in time, such as the sales of each day:
/// the model would learn from the future.
#[derive(Debug, Clone, PartialEq)]
pub struct Folds<'a, X, Y = f64> {
    x: &'a [X],
    y: &'a [Y],
    count: usize,
    /// The part that each row belongs to.
    parts: Vec<usize>,
}

impl<'a, X: Clone, Y: Clone> Folds<'a, X, Y> {
    /// Mixes the rows and cuts them into `count` parts of the same size. If this is not
    /// possible, some have one row more.
    ///
    /// 5 is a good choice for most data. With 10, each model learns from more rows, but it
    /// takes twice as long.
    ///
    /// The same data always gives the same parts, so the results can be repeated. For
    /// other parts, use [`Folds::with_seed`].
    ///
    /// Each part has at least 2 rows, because a score needs them. It fails with
    /// [`Error::InvalidFolds`] if there are not enough rows, or if `count` is below 2.
    pub fn new(x: &'a [X], y: &'a [Y], count: usize) -> Result<Self, Error> {
        Self::with_seed(x, y, count, 0)
    }

    /// Like [`Folds::new`], but each `seed` mixes the rows in another way.
    pub fn with_seed(x: &'a [X], y: &'a [Y], count: usize, seed: u64) -> Result<Self, Error> {
        check_lengths(x, y)?;
        check_count(count, x.len() / 2)?;
        Ok(Self::dealt(x, y, count, &shuffled(x.len(), seed)))
    }

    /// Like [`Folds::new`], for answers such as yes (1) or no (0), or the groups of
    /// [`Trainer::fit_multiclass`](crate::Trainer::fit_multiclass): each part has the same
    /// share of each answer, or almost.
    ///
    /// If one answer is rare, parts that are cut without looking could have none of it.
    /// Their scores would then mean little, and a model could not even learn from them.
    ///
    /// Each part needs at least one row of each answer, so `count` cannot be higher than
    /// the number of rows of the rarest one.
    ///
    /// ```
    /// use ml_regression::{Folds, Trainer};
    ///
    /// let visits = [[1.0], [2.0], [3.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    ///
    /// let scores = Folds::balanced(&visits, &bought, 5)?.scores(|data| {
    ///     let model = Trainer::new().fit_logistic(&data.train_x, &data.train_y)?;
    ///     model.accuracy(&data.test_x, &data.test_y)
    /// })?;
    /// println!("{:.0}% of the answers are right", scores.mean() * 100.0);
    /// # assert_eq!(scores.values.len(), 5);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn balanced(x: &'a [X], y: &'a [Y], count: usize) -> Result<Self, Error>
    where
        Y: PartialEq,
    {
        Self::balanced_with_seed(x, y, count, 0)
    }

    /// Like [`Folds::balanced`], but each `seed` mixes the rows in another way.
    pub fn balanced_with_seed(
        x: &'a [X],
        y: &'a [Y],
        count: usize,
        seed: u64,
    ) -> Result<Self, Error>
    where
        Y: PartialEq,
    {
        check_lengths(x, y)?;
        // The first row of each answer, and how many rows have it.
        let mut answers: Vec<(usize, usize)> = Vec::new();
        let mut answer_of = Vec::with_capacity(y.len());
        for (row, value) in y.iter().enumerate() {
            let known = answers.iter().position(|&(first, _)| y[first] == *value);
            let answer = known.unwrap_or_else(|| {
                answers.push((row, 0));
                answers.len() - 1
            });
            answers[answer].1 += 1;
            answer_of.push(answer);
            // Then at least one answer has a single row, so the parts are not possible.
            if answers.len() > y.len() / 2 {
                return Err(Error::InvalidFolds { count, highest: 1 });
            }
        }
        if answers.len() == 1 {
            return Err(Error::SingleAnswer);
        }
        let rarest = answers.iter().map(|&(_, rows)| rows).min().unwrap_or(0);
        check_count(count, rarest)?;
        let mut order = shuffled(x.len(), seed);
        // All the rows of the first answer, then of the second, and so on. Each answer
        // stays mixed, because the sort keeps the order of equal rows.
        order.sort_by_key(|&row| answer_of[row]);
        Ok(Self::dealt(x, y, count, &order))
    }

    /// Gives the rows to the parts one after the other, like cards.
    fn dealt(x: &'a [X], y: &'a [Y], count: usize, order: &[usize]) -> Self {
        let mut parts = vec![0; x.len()];
        for (place, &row) in order.iter().enumerate() {
            parts[row] = place % count;
        }
        Self { x, y, count, parts }
    }

    /// Each part as the test data, with all the others as the training data.
    ///
    /// Use it if [`Folds::scores`] is not enough, for example to draw each one.
    pub fn splits(&self) -> impl Iterator<Item = Split<X, Y>> {
        (0..self.count).map(|part| self.split(part))
    }

    fn split(&self, part: usize) -> Split<X, Y> {
        let tests = self.x.len().div_ceil(self.count);
        let mut split = Split {
            train_x: Vec::with_capacity(self.x.len()),
            train_y: Vec::with_capacity(self.x.len()),
            test_x: Vec::with_capacity(tests),
            test_y: Vec::with_capacity(tests),
        };
        for ((x, y), &row_part) in self.x.iter().zip(self.y).zip(&self.parts) {
            let (to_x, to_y) = if row_part == part {
                (&mut split.test_x, &mut split.test_y)
            } else {
                (&mut split.train_x, &mut split.train_y)
            };
            to_x.push(x.clone());
            to_y.push(y.clone());
        }
        split
    }

    /// Calls `score` with each part, and returns all the scores.
    ///
    /// The function trains a model with the training part of the data, and returns its
    /// score or its loss on the test part. It stops at the first error.
    ///
    /// ```
    /// use ml_regression::{Folds, Loss, Trainer};
    ///
    /// // The size and the number of rooms of each home.
    /// let homes = [
    ///     [30.0, 1.0], [42.0, 2.0], [50.0, 2.0], [58.0, 2.0], [65.0, 3.0],
    ///     [71.0, 3.0], [80.0, 3.0], [88.0, 4.0], [95.0, 3.0], [120.0, 5.0],
    /// ];
    /// let prices = [105.0, 148.0, 160.0, 186.0, 215.0, 226.0, 247.0, 285.0, 288.0, 384.0];
    ///
    /// let errors = Folds::new(&homes, &prices, 5)?.scores(|data| {
    ///     let model = Trainer::new().fit_multi(&data.train_x, &data.train_y)?;
    ///     model.loss(Loss::Mae, &data.test_x, &data.test_y)
    /// })?;
    /// println!("The estimates are wrong by {errors}");
    /// # assert!(errors.mean() < 20.0, "{errors}");
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn scores<E>(
        &self,
        score: impl FnMut(&Split<X, Y>) -> Result<f64, E>,
    ) -> Result<Scores, E> {
        let mut score = score;
        let values = self.splits().map(|split| score(&split));
        Ok(Scores {
            values: values.collect::<Result<_, _>>()?,
        })
    }
}

fn check_lengths<X, Y>(x: &[X], y: &[Y]) -> Result<(), Error> {
    if x.len() == y.len() {
        Ok(())
    } else {
        let (x, y) = (x.len(), y.len());
        Err(Error::LengthMismatch { x, y })
    }
}

fn check_count(count: usize, highest: usize) -> Result<(), Error> {
    if (2..=highest).contains(&count) {
        Ok(())
    } else {
        Err(Error::InvalidFolds { count, highest })
    }
}

/// The score of each part of a cross-validation, from [`Folds::scores`].
///
/// It is written as the mean and the deviation, such as `0.912 ± 0.034`. For other
/// decimals, use for example `{scores:.1}`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scores {
    /// One score per part.
    pub values: Vec<f64>,
}

impl Scores {
    /// The mean of the scores: how good the model is.
    pub fn mean(&self) -> f64 {
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    /// The standard deviation of the scores: how much they change from part to part.
    ///
    /// If it is large, the score depends a lot on which rows are in the test. More rows
    /// help, and small differences between two models mean nothing.
    pub fn deviation(&self) -> f64 {
        let mean = self.mean();
        let squares = self.values.iter().map(|score| (score - mean).powi(2));
        (squares.sum::<f64>() / self.values.len() as f64).sqrt()
    }
}

impl fmt::Display for Scores {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(3);
        let (mean, deviation) = (self.mean(), self.deviation());
        write!(f, "{mean:.decimals$} ± {deviation:.decimals$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Trainer;

    fn numbers(count: u32) -> Vec<f64> {
        (0..count).map(f64::from).collect()
    }

    #[test]
    fn every_row_is_in_one_test() {
        for (rows, count) in [(10, 5), (11, 5), (4, 2), (103, 10), (20, 10)] {
            let x = numbers(rows);
            let y: Vec<f64> = x.iter().map(|x| x * 2.0).collect();
            let folds = Folds::new(&x, &y, count).unwrap();
            let mut tests = Vec::new();
            for split in folds.splits() {
                let size = split.test_x.len();
                assert!(size == x.len() / count || size == x.len().div_ceil(count));
                let mut all = [&split.train_x[..], &split.test_x].concat();
                all.sort_by(f64::total_cmp);
                assert_eq!(all, x);
                let pairs = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(x, y)| x * 2.0 == *y);
                assert!(pairs(&split.train_x, &split.train_y));
                assert!(pairs(&split.test_x, &split.test_y));
                tests.extend(split.test_x);
            }
            assert_ne!(tests, x, "the rows must be mixed");
            tests.sort_by(f64::total_cmp);
            assert_eq!(tests, x);
        }
        let x = numbers(30);
        let folds = |seed| Folds::with_seed(&x, &x, 3, seed).unwrap();
        assert_eq!(Folds::new(&x, &x, 3).unwrap(), folds(0));
        assert_ne!(folds(0), folds(1));
    }

    #[test]
    fn balanced_parts_have_the_same_share_of_yes() {
        let x = numbers(103);
        // 11 yes, all at the start.
        let y: Vec<f64> = x.iter().map(|&x| f64::from(x < 11.0)).collect();
        for seed in 0..20 {
            let folds = Folds::balanced_with_seed(&x, &y, 5, seed).unwrap();
            let mut tests = Vec::new();
            for split in folds.splits() {
                let yes = split.test_y.iter().sum::<f64>();
                assert!(yes == 2.0 || yes == 3.0, "{yes}");
                assert!((20..=21).contains(&split.test_x.len()));
                tests.extend(split.test_x);
            }
            tests.sort_by(f64::total_cmp);
            assert_eq!(tests, x);
        }
    }

    #[test]
    fn calculates_the_mean_and_the_deviation() {
        let scores = Scores {
            values: vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0],
        };
        assert_eq!((scores.mean(), scores.deviation()), (5.0, 2.0));
        assert_eq!(scores.to_string(), "5.000 ± 2.000");
        assert_eq!(format!("{scores:.1}"), "5.0 ± 2.0");
    }

    #[test]
    fn explains_what_is_not_possible() {
        let x = numbers(9);
        let error = |count, highest| Err(Error::InvalidFolds { count, highest });
        let new = |rows: usize, count| Folds::new(&x[..rows], &x[..rows], count).map(|_| ());
        assert_eq!(new(9, 4), Ok(()));
        for count in [0, 1, 5, usize::MAX] {
            assert_eq!(new(9, count), error(count, 4));
        }
        assert_eq!(new(3, 2), error(2, 1));
        assert_eq!(new(0, 2), error(2, 0));
        assert_eq!(
            Folds::new(&x, &x[..4], 2),
            Err(Error::LengthMismatch { x: 9, y: 4 })
        );

        let balanced = |y: &[f64], count| Folds::balanced(&x[..y.len()], y, count).map(|_| ());
        assert_eq!(balanced(&[0.0, 1.0, 0.0, 1.0, 0.0], 2), Ok(()));
        assert_eq!(balanced(&[0.0, 1.0, 0.0, 1.0, 0.0], 3), error(3, 2));
        assert_eq!(balanced(&[0.0, 1.0, 0.0, 0.0], 2), error(2, 1));
        assert_eq!(balanced(&[1.0; 4], 2), Err(Error::SingleAnswer));
        // Any answers, not only 0 and 1.
        assert_eq!(balanced(&[0.0, 2.0, 2.0, 0.0, 5.0, 5.0], 2), Ok(()));
        assert_eq!(balanced(&[0.0, 2.0, 3.0], 2), error(2, 1));
        assert_eq!(balanced(&[], 2), error(2, 0));
    }

    #[test]
    fn stops_at_the_first_error() {
        let x = numbers(10);
        let folds = Folds::new(&x, &x, 5).unwrap();
        let mut calls = 0;
        let result = folds.scores(|_| {
            calls += 1;
            if calls == 3 { Err("broken") } else { Ok(1.0) }
        });
        assert_eq!((result, calls), (Err("broken"), 3));
    }

    #[test]
    fn finds_a_good_degree() {
        let x: Vec<f64> = numbers(60).iter().map(|x| x / 10.0 - 3.0).collect();
        let noise = |i: usize| ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        let curve = |(i, x): (usize, &f64)| x.powi(3) - 4.0 * x + noise(i) * 6.0;
        let y: Vec<f64> = x.iter().enumerate().map(curve).collect();
        let folds = Folds::new(&x, &y, 10).unwrap();
        let mean = |degree| {
            let scores = folds.scores(|data| {
                Trainer::new()
                    .fit_polynomial(&data.train_x, &data.train_y, degree)?
                    .mean_squared_error(&data.test_x, &data.test_y)
            });
            scores.unwrap().mean()
        };
        let right = mean(3);
        for degree in [1, 2, 15, 20] {
            assert!(right < mean(degree), "{degree}");
        }
    }
}
