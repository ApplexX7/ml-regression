//! Multi-class logistic regression: one group out of several.

use crate::logistic::{Answers, BLOCK, largest_correlations, with_gradient};
use crate::math::{dot, exp_all};
use crate::multi::{
    check_rows, input_effects, scale_like, standardize_columns, undo_scaling, weighted_sum,
};
use crate::{Error, Losses, Split, Standardized, Trainer};
use std::num::NonZeroUsize;
use std::ops::Range;

/// The softmax of a row takes about as long as this many inputs, for each group.
const COST_OF_A_GROUP: usize = 6;

/// A model that chooses one group out of several, such as the kind of a flower, with a
/// probability for each group.
///
/// Each group has its own `theta0` and thetas, which give it a score. The softmax turns
/// the scores into probabilities that add up to 1:
///
/// ```text
/// score[g]       = theta0s[g] + thetas[g][0] * x[0] + thetas[g][1] * x[1] + ...
/// probability[g] = e^score[g] / (e^score[0] + e^score[1] + ...)
/// ```
///
/// The groups can be words, numbers or your own type, such as an enum. Train it with
/// [`Trainer::fit_multiclass`].
#[derive(Debug, Clone, PartialEq)]
pub struct MulticlassModel<G> {
    /// The groups, from the smallest to the largest, such as in alphabetical order.
    pub groups: Vec<G>,
    /// One `theta0` per group, in the same order as `groups`.
    pub theta0s: Vec<f64>,
    /// The thetas of each group, with one value per input.
    pub thetas: Vec<Vec<f64>>,
}

impl<G: PartialEq> MulticlassModel<G> {
    /// The probability of each group for one row of inputs, in the same order as
    /// `groups`. They add up to 1.
    ///
    /// Fails if `x` does not have one value per input of the model.
    pub fn probabilities(&self, x: &[f64]) -> Result<Vec<f64>, Error> {
        let mut scores = self.scores(x)?;
        softmax(&mut scores);
        Ok(scores)
    }

    /// The group with the highest probability for one row of inputs.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// // The length and the width of the petals of some iris flowers.
    /// let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    /// let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];
    ///
    /// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
    /// assert_eq!(model.predict(&[4.6, 1.4])?, &"versicolor");
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn predict(&self, x: &[f64]) -> Result<&G, Error> {
        let scores = self.scores(x)?;
        Ok(&self.groups[best(&scores)])
    }

    /// The share of rows for which the model chooses the right group, from 0 to 1.
    ///
    /// If a group is rare, also look at the [`GroupMatrix`]: a model that never chooses
    /// it can still have a high accuracy.
    pub fn accuracy<R: AsRef<[f64]>>(&self, x: &[R], y: &[G]) -> Result<f64, Error>
    where
        G: Clone,
    {
        Ok(self.confusion_matrix(x, y)?.accuracy())
    }

    /// Counts, for each real group, how often the model chooses each group.
    ///
    /// ```
    /// use ml_regression::MulticlassModel;
    ///
    /// // Chooses "small" below 10, "medium" from 10 to 20, and "large" above.
    /// let model = MulticlassModel {
    ///     groups: vec!["large", "medium", "small"],
    ///     theta0s: vec![-20.0, 0.0, 15.0],
    ///     thetas: vec![vec![2.0], vec![1.0], vec![-0.5]],
    /// };
    /// let x = [[5.0], [8.0], [15.0], [12.0], [25.0]];
    /// let y = ["small", "medium", "medium", "large", "large"];
    ///
    /// let matrix = model.confusion_matrix(&x, &y)?;
    /// assert_eq!(matrix.count(&"medium", &"small"), 1); // 8
    /// assert_eq!(matrix.count(&"large", &"medium"), 1); // 12
    /// assert_eq!(matrix.accuracy(), 0.6);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn confusion_matrix<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[G],
    ) -> Result<GroupMatrix<G>, Error>
    where
        G: Clone,
    {
        let real = self.indexes(x, y)?;
        let count = self.groups.len();
        let mut counts = vec![vec![0; count]; count];
        for (row, real) in x.iter().zip(real) {
            counts[real][best(&self.scores(row.as_ref())?)] += 1;
        }
        Ok(GroupMatrix {
            groups: self.groups.clone(),
            counts,
        })
    }

    /// The log loss, also called cross-entropy: the mean of `-ln(p)`, where `p` is the
    /// probability that the model gave to the real group.
    ///
    /// This is what training lowers. 0 is perfect, and a model that gives the same
    /// probability to each of `k` groups has `ln(k)`, such as 1.099 for 3 groups.
    pub fn log_loss<R: AsRef<[f64]>>(&self, x: &[R], y: &[G]) -> Result<f64, Error> {
        let real = self.indexes(x, y)?;
        let mut sum = 0.0;
        for (row, real) in x.iter().zip(real) {
            sum += row_loss(&self.scores(row.as_ref())?, real);
        }
        Ok(sum / y.len() as f64)
    }

    /// How much each input counts for each group, like
    /// [`MultiModel::input_effects`](crate::MultiModel::input_effects): one list per
    /// group, in the same order as `groups`.
    ///
    /// A positive number makes the group more likely when the input grows. Only the
    /// differences between the groups matter: if an input has the same effect on all of
    /// them, it changes nothing.
    pub fn input_effects<R: AsRef<[f64]>>(&self, x: &[R]) -> Result<Vec<Vec<f64>>, Error> {
        let effects = self.thetas.iter().map(|thetas| input_effects(thetas, x));
        effects.collect()
    }

    /// The score of each group.
    fn scores(&self, x: &[f64]) -> Result<Vec<f64>, Error> {
        let groups = self.theta0s.iter().zip(&self.thetas);
        let scores = groups.map(|(&theta0, thetas)| weighted_sum(theta0, thetas, x));
        scores.collect()
    }

    /// Checks the rows, and finds the position of each group in `groups`.
    fn indexes<R: AsRef<[f64]>>(&self, x: &[R], y: &[G]) -> Result<Vec<usize>, Error> {
        check_groups(x, y)?;
        let position = |(index, group)| {
            let found = self.groups.iter().position(|known| known == group);
            found.ok_or(Error::UnknownGroup { index })
        };
        y.iter().enumerate().map(position).collect()
    }
}

/// For each real group, how often a [`MulticlassModel`] chooses each group. See
/// [`MulticlassModel::confusion_matrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupMatrix<G> {
    /// The groups, in the same order as in the model.
    pub groups: Vec<G>,
    /// `counts[real][chosen]`: how many rows of the group `groups[real]` the model put
    /// in `groups[chosen]`. The right answers are where both are the same.
    pub counts: Vec<Vec<usize>>,
}

impl<G: PartialEq> GroupMatrix<G> {
    /// The share of right answers, from 0 to 1.
    pub fn accuracy(&self) -> f64 {
        let right: usize = (0..self.groups.len()).map(|g| self.counts[g][g]).sum();
        right as f64 / self.counts.iter().flatten().sum::<usize>() as f64
    }

    /// How many rows of the group `real` the model put in the group `chosen`. 0 if one
    /// of them is not in the matrix.
    pub fn count(&self, real: &G, chosen: &G) -> usize {
        match (self.position(real), self.position(chosen)) {
            (Some(real), Some(chosen)) => self.counts[real][chosen],
            _ => 0,
        }
    }

    /// When the model chooses this group, how often it is right, from 0 to 1. `None` if
    /// it never chooses it, or if the group is not in the matrix.
    pub fn precision(&self, group: &G) -> Option<f64> {
        let g = self.position(group)?;
        let chosen: usize = self.counts.iter().map(|row| row[g]).sum();
        (chosen > 0).then(|| self.counts[g][g] as f64 / chosen as f64)
    }

    /// How many of the rows of this group the model finds, from 0 to 1. `None` if the
    /// data has no row of it, or if the group is not in the matrix.
    pub fn recall(&self, group: &G) -> Option<f64> {
        let g = self.position(group)?;
        let real: usize = self.counts[g].iter().sum();
        (real > 0).then(|| self.counts[g][g] as f64 / real as f64)
    }

    /// The mean of the recalls of the groups that are in the data, also called balanced
    /// accuracy. Unlike [`GroupMatrix::accuracy`], each group counts the same, so a model
    /// that never finds a rare group gets a low one.
    pub fn mean_recall(&self) -> f64 {
        let recalls: Vec<f64> = self.groups.iter().filter_map(|g| self.recall(g)).collect();
        recalls.iter().sum::<f64>() / recalls.len() as f64
    }

    fn position(&self, group: &G) -> Option<usize> {
        self.groups.iter().position(|known| known == group)
    }
}

impl Trainer {
    /// Fits a model that chooses one group out of several: `x[i]` is the row of inputs
    /// that goes with the group `y[i]`.
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// // The length and the width of the petals of some iris flowers.
    /// let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    /// let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];
    ///
    /// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
    /// assert_eq!(model.groups, ["setosa", "versicolor", "virginica"]);
    ///
    /// let chances = model.probabilities(&[5.0, 1.7])?;
    /// for (kind, chance) in model.groups.iter().zip(chances) {
    ///     println!("{kind}: {:.0}%", chance * 100.0);
    /// }
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    ///
    /// The groups can be any type that can be compared and sorted, such as `&str`,
    /// `String`, whole numbers or your own enum. Numbers with decimals cannot be sorted
    /// in Rust, so use whole numbers for groups.
    ///
    /// There must be at least two different groups, and each one should have several
    /// rows. An input with the same value in every row cannot have an effect, so its
    /// thetas are 0. Training works like [`Trainer::fit_logistic`], with the same settings: the
    /// inputs are standardized, the learning rate is calculated from the data, and large
    /// data uses several processor cores.
    ///
    /// With two groups, it gives the same probabilities as `fit_logistic`. With
    /// [`Trainer::regularization`], the same strength pulls a bit harder here, because
    /// both groups have their own thetas. It is the same as `LogisticRegression` in
    /// scikit-learn, with `C = 1 / (regularization * rows)` and standardized inputs.
    ///
    /// If an input separates the groups perfectly, there is no best model without
    /// regularization, as for [`Trainer::fit_logistic`]. The answers are still right.
    pub fn fit_multiclass<R: AsRef<[f64]>, G: Clone + Ord>(
        &self,
        x: &[R],
        y: &[G],
    ) -> Result<MulticlassModel<G>, Error> {
        self.fit_groups(x, y, None, None)
    }

    /// Like [`Trainer::fit_multiclass`], and also returns the log loss during training,
    /// see [`Trainer::fit_logistic_with_losses`].
    pub fn fit_multiclass_with_losses<R: AsRef<[f64]>, G: Clone + Ord>(
        &self,
        x: &[R],
        y: &[G],
    ) -> Result<(MulticlassModel<G>, Vec<f64>), Error> {
        let mut losses = Losses::default();
        let model = self.fit_groups(x, y, None, Some(&mut losses))?;
        Ok((model, losses.train))
    }

    /// Like [`Trainer::fit_multiclass`] on the training part of `data`, and also returns
    /// the log loss of each step on both parts, see [`Losses`].
    ///
    /// The test part can only have groups that are also in the training part. Otherwise
    /// it fails with [`Error::UnknownGroup`]. [`Folds::balanced`](crate::Folds::balanced)
    /// keeps the same share of each group in each part.
    pub fn fit_multiclass_and_test<R: AsRef<[f64]>, G: Clone + Ord>(
        &self,
        data: &Split<R, G>,
    ) -> Result<(MulticlassModel<G>, Losses), Error> {
        let mut losses = Losses::default();
        let test = Some((&data.test_x[..], &data.test_y[..]));
        let model = self.fit_groups(&data.train_x, &data.train_y, test, Some(&mut losses))?;
        Ok((model, losses))
    }

    fn fit_groups<R: AsRef<[f64]>, G: Clone + Ord>(
        &self,
        x: &[R],
        y: &[G],
        test: Option<(&[R], &[G])>,
        losses: Option<&mut Losses>,
    ) -> Result<MulticlassModel<G>, Error> {
        let inputs = check_groups(x, y)?;
        let mut groups = y.to_vec();
        groups.sort_unstable();
        groups.dedup();
        if groups.len() < 2 {
            return Err(Error::SingleAnswer);
        }
        self.check_settings()?;
        let index = |y: &[G]| -> Result<Vec<usize>, Error> {
            let position = |(index, group)| {
                let found = groups.binary_search(group);
                found.map_err(|_| Error::UnknownGroup { index })
            };
            y.iter().enumerate().map(position).collect()
        };
        let columns = standardize_columns(x, inputs)?;
        let answers = index(y)?;
        let data = Groups {
            columns: &columns,
            y: &answers,
            count: groups.len(),
        };

        let test = match test {
            Some((x, y)) => {
                check_groups(x, y)?;
                Some((scale_like(&columns, x, &vec![0.0; y.len()])?, index(y)?))
            }
            None => None,
        };
        let test = test.as_ref().map(|(columns, y)| Groups {
            columns,
            y,
            count: groups.len(),
        });
        let threads = self
            .threads
            .map_or_else(|| data.useful_threads(), NonZeroUsize::get)
            .min(data.blocks());
        let found = with_gradient(&data, threads, |gradient| {
            self.descend_logistic(&data, gradient, test.as_ref(), losses, None)
        })?;

        let mut theta0s = Vec::with_capacity(groups.len());
        let mut thetas = Vec::with_capacity(groups.len());
        for group in found.chunks_exact(inputs + 1) {
            let (mut theta0, mut others) = (group[0], group[1..].to_vec());
            undo_scaling(&mut theta0, &mut others, &columns)?;
            theta0s.push(theta0);
            thetas.push(others);
        }
        Ok(MulticlassModel {
            groups,
            theta0s,
            thetas,
        })
    }
}

/// Checks the rows and the groups, and returns the number of inputs.
fn check_groups<R: AsRef<[f64]>, G>(x: &[R], y: &[G]) -> Result<usize, Error> {
    check_rows(x, &vec![0.0; y.len()])
}

/// The standardized inputs, and the position of the group of each row.
struct Groups<'a> {
    columns: &'a [Standardized],
    y: &'a [usize],
    count: usize,
}

impl Answers for Groups<'_> {
    fn rows(&self) -> usize {
        self.y.len()
    }

    fn width(&self) -> usize {
        self.columns.len() + 1
    }

    fn thetas(&self) -> usize {
        self.width() * self.count
    }

    fn work(&self) -> usize {
        self.count * (self.columns.len() + COST_OF_A_GROUP)
    }

    fn loss(&self, thetas: &[f64]) -> f64 {
        let mut sum = 0.0;
        for block in 0..self.blocks() {
            self.with_block(block, thetas, |values, y, _| {
                let rows = y.len();
                // The score of the real group, before the softmax replaces it.
                let real: Vec<f64> = (0..rows).map(|row| values[y[row] * rows + row]).collect();
                let (largest, sums) = softmax_block(values, rows);
                for row in 0..rows {
                    // -ln(probability of the real group)
                    sum += largest[row] + sums[row].ln() - real[row];
                }
            });
        }
        sum / self.y.len() as f64
    }

    /// For each group: the probability minus 1 for its rows, or minus 0 for the others,
    /// times each input.
    fn block_gradient(&self, block: usize, thetas: &[f64]) -> Vec<f64> {
        let mut gradient = vec![0.0; thetas.len()];
        self.with_block(block, thetas, |values, y, rows| {
            let count = y.len();
            softmax_block(values, count);
            for (row, &real) in y.iter().enumerate() {
                values[real * count + row] -= 1.0;
            }
            let width = self.width();
            for (group, sums) in gradient.chunks_exact_mut(width).enumerate() {
                let errors = &values[group * count..(group + 1) * count];
                sums[0] = errors.iter().sum();
                for (sum, column) in sums[1..].iter_mut().zip(self.columns) {
                    *sum = dot(errors, &column.values[rows.clone()]);
                }
            }
        });
        gradient
    }

    /// The softmax changes at most half as fast as its scores, so the gradient changes at
    /// most half as fast as the largest row sum of the correlations of the inputs.
    fn safe_learning_rate(&self, regularization: f64) -> f64 {
        2.0 / (largest_correlations(self.columns) + 2.0 * regularization)
    }
}

impl Groups<'_> {
    /// Calculates the score of each group for each row of a block, and gives them to
    /// `then`: first all the rows of the first group, then of the second, and so on.
    fn with_block(
        &self,
        block: usize,
        thetas: &[f64],
        then: impl FnOnce(&mut [f64], &[usize], Range<usize>),
    ) {
        let start = block * BLOCK;
        let rows = start..self.y.len().min(start + BLOCK);
        let count = rows.len();
        let mut values = vec![0.0; self.count * count];
        let groups = values
            .chunks_exact_mut(count)
            .zip(thetas.chunks_exact(self.width()));
        for (scores, thetas) in groups {
            scores.fill(thetas[0]);
            for (theta, column) in thetas[1..].iter().zip(self.columns) {
                for (score, x) in scores.iter_mut().zip(&column.values[rows.clone()]) {
                    *score += theta * x;
                }
            }
        }
        then(&mut values, &self.y[rows.clone()], rows);
    }
}

/// Replaces the scores of a block by their probabilities, group by group, so that the
/// processor can calculate several at once. Returns the largest score and the sum of
/// `e^(score - largest)` of each row.
fn softmax_block(values: &mut [f64], rows: usize) -> (Vec<f64>, Vec<f64>) {
    let mut largest = vec![f64::NEG_INFINITY; rows];
    for scores in values.chunks_exact(rows) {
        for (largest, score) in largest.iter_mut().zip(scores) {
            *largest = largest.max(*score);
        }
    }
    let mut sums = vec![0.0; rows];
    for scores in values.chunks_exact_mut(rows) {
        for (score, largest) in scores.iter_mut().zip(&largest) {
            *score -= largest;
        }
        exp_all(scores);
        for (sum, score) in sums.iter_mut().zip(scores.iter()) {
            *sum += score;
        }
    }
    for scores in values.chunks_exact_mut(rows) {
        for (score, sum) in scores.iter_mut().zip(&sums) {
            *score /= sum;
        }
    }
    (largest, sums)
}

/// Replaces the scores by their probabilities. The largest one is taken away first,
/// which changes nothing but keeps `e^score` from growing to infinity.
fn softmax(scores: &mut [f64]) {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - largest).exp();
        sum += *score;
    }
    scores.iter_mut().for_each(|score| *score /= sum);
}

/// `-ln(probability of the real group)`, calculated without the probabilities, so it is
/// exact even when they are very close to 0.
fn row_loss(scores: &[f64], real: usize) -> f64 {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = scores.iter().map(|score| (score - largest).exp()).sum();
    largest + sum.ln() - scores[real]
}

/// The position of the highest score. The first one if several are the same.
fn best(scores: &[f64]) -> usize {
    let mut best = 0;
    for (group, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = group;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Folds, LogisticModel};

    /// Points around a center for each group, with some that are in the wrong place.
    fn clusters(rows: usize, groups: usize, inputs: usize) -> (Vec<Vec<f64>>, Vec<usize>) {
        let noise = |i: usize| ((i as f64 * 12.9898).sin() * 43758.5453).fract();
        let y: Vec<usize> = (0..rows).map(|row| row % groups).collect();
        let x = y.iter().enumerate().map(|(row, &group)| {
            let value = |input: usize| {
                let center = ((group * 7 + input * 3) % 5) as f64 * 2.0;
                center + noise(row * 31 + input) * 6.0 + input as f64 * 100.0
            };
            (0..inputs).map(value).collect()
        });
        (x.collect(), y)
    }

    #[test]
    fn with_two_groups_it_is_logistic_regression() {
        let (x, y) = clusters(200, 2, 3);
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        let yes: Vec<f64> = y.iter().map(|&g| g as f64).collect();
        let logistic = Trainer::new().fit_logistic(&x, &yes).unwrap();
        for row in &x {
            let both = model.probabilities(row).unwrap();
            let yes = logistic.probability(row).unwrap();
            assert!((both[1] - yes).abs() < 1e-6, "{both:?} {yes}");
            assert!((both[0] + both[1] - 1.0).abs() < 1e-12);
        }
        // The thetas of the two groups are opposite, and their difference is the one of
        // the logistic model.
        let difference = |i: usize| model.thetas[1][i] - model.thetas[0][i];
        assert!((difference(2) - logistic.thetas[2]).abs() < 1e-4);
        assert!((model.thetas[1][2] + model.thetas[0][2]).abs() < 1e-9);
        let _ = LogisticModel::clone(&logistic);
    }

    #[test]
    fn no_small_change_of_a_theta_is_better() {
        let (x, y) = clusters(150, 3, 2);
        for strength in [0.0, 0.01, 1.0] {
            let trainer = Trainer::new().regularization(strength);
            let model = trainer.fit_multiclass(&x, &y).unwrap();
            // What training lowers, with the thetas of the standardized inputs.
            let deviations: Vec<f64> = (0..2)
                .map(|i| {
                    crate::standardize(x.iter().map(|r| r[i]).collect())
                        .unwrap()
                        .std
                })
                .collect();
            let goal = |model: &MulticlassModel<usize>| {
                let thetas = model.thetas.iter().flatten();
                let scaled = thetas.zip(deviations.iter().cycle()).map(|(t, d)| t * d);
                let squares: f64 = scaled.map(|t| t * t).sum();
                model.log_loss(&x, &y).unwrap() + strength * squares / 2.0
            };
            let found = goal(&model);
            for group in 0..3 {
                for input in 0..2 {
                    for change in [-1e-3, 1e-3] {
                        let mut other = model.clone();
                        other.thetas[group][input] += change / deviations[input];
                        assert!(goal(&other) > found, "{strength} {group} {input}");
                    }
                }
            }
        }
    }

    #[test]
    fn answers_with_the_names_of_the_groups() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Size {
            Small,
            Medium,
            Large,
        }
        let x: Vec<[f64; 1]> = (0..30).map(|i| [f64::from(i)]).collect();
        let sizes: Vec<Size> = (0..30)
            .map(|i| match i {
                0..10 => Size::Small,
                10..20 => Size::Medium,
                _ => Size::Large,
            })
            .collect();
        let model = Trainer::new().fit_multiclass(&x, &sizes).unwrap();
        assert_eq!(model.groups, [Size::Small, Size::Medium, Size::Large]);
        assert_eq!(model.predict(&[3.0]).unwrap(), &Size::Small);
        assert_eq!(model.predict(&[15.0]).unwrap(), &Size::Medium);
        assert_eq!(model.predict(&[40.0]).unwrap(), &Size::Large);
        assert!(model.accuracy(&x, &sizes).unwrap() > 0.9);

        let words: Vec<String> = sizes.iter().map(|s| format!("{s:?}")).collect();
        let model = Trainer::new().fit_multiclass(&x, &words).unwrap();
        assert_eq!(model.groups, ["Large", "Medium", "Small"]);
        assert_eq!(model.predict(&[3.0]).unwrap(), "Small");
    }

    #[test]
    fn the_probabilities_add_up_to_1() {
        let (x, y) = clusters(300, 5, 4);
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        for row in x.iter().take(50) {
            let chances = model.probabilities(row).unwrap();
            assert!((chances.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let best = chances.iter().copied().fold(0.0, f64::max);
            let chosen = model.predict(row).unwrap();
            assert_eq!(chances[*chosen], best);
        }
        let huge = MulticlassModel {
            groups: vec![0, 1],
            theta0s: vec![0.0, 0.0],
            thetas: vec![vec![1e300], vec![-1e300]],
        };
        assert_eq!(huge.probabilities(&[1.0]).unwrap(), [1.0, 0.0]);
        assert!(huge.log_loss(&[[1.0], [2.0]], &[1, 0]).unwrap().is_finite());
    }

    #[test]
    fn the_losses_end_with_the_ones_of_the_model() {
        let (x, y) = clusters(120, 3, 2);
        let data = Split::new(&x, &y, 0.3).unwrap();
        let trainer = Trainer::new();
        let (model, losses) = trainer.fit_multiclass_and_test(&data).unwrap();
        assert_eq!(
            model,
            trainer
                .fit_multiclass(&data.train_x, &data.train_y)
                .unwrap()
        );
        let (alone, train) = trainer
            .fit_multiclass_with_losses(&data.train_x, &data.train_y)
            .unwrap();
        assert_eq!((alone, &train), (model.clone(), &losses.train));
        assert_eq!(losses.train.len(), losses.test.len());
        assert!((losses.train[0] - 3f64.ln()).abs() < 1e-12);
        let test = model.log_loss(&data.test_x, &data.test_y).unwrap();
        assert!((losses.test.last().unwrap() - test).abs() < 1e-6);
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let (x, y) = clusters(5000, 4, 3);
        let expected = Trainer::new().threads(1).fit_multiclass(&x, &y).unwrap();
        for threads in [0, 2, 3, 8] {
            let found = Trainer::new().threads(threads).fit_multiclass(&x, &y);
            assert_eq!(found.unwrap(), expected, "{threads}");
        }
    }

    #[test]
    fn finds_a_rare_group_and_separated_groups() {
        let (mut x, mut y) = clusters(400, 2, 2);
        // Only 4 rows of the third group, far from the others.
        for i in 0..4 {
            x.push(vec![40.0 + f64::from(i), 140.0]);
            y.push(2);
        }
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        let matrix = model.confusion_matrix(&x, &y).unwrap();
        assert_eq!(matrix.recall(&2), Some(1.0));
        // The groups can be separated perfectly: the answers are still right.
        let x: Vec<[f64; 1]> = (0..30).map(|i| [f64::from(i)]).collect();
        let y: Vec<u8> = (0..30).map(|i| (i / 10) as u8).collect();
        let model = Trainer::new().fit_multiclass(&x, &y).unwrap();
        assert_eq!(model.accuracy(&x, &y).unwrap(), 1.0);
    }

    #[test]
    fn describes_the_mistakes() {
        let matrix = GroupMatrix {
            groups: vec!['a', 'b', 'c'],
            counts: vec![vec![5, 1, 0], vec![2, 3, 0], vec![0, 0, 0]],
        };
        assert_eq!(matrix.accuracy(), 8.0 / 11.0);
        assert_eq!(matrix.count(&'b', &'a'), 2);
        assert_eq!(matrix.count(&'z', &'a'), 0);
        assert_eq!(matrix.precision(&'a'), Some(5.0 / 7.0));
        assert_eq!(matrix.recall(&'b'), Some(0.6));
        assert_eq!((matrix.precision(&'c'), matrix.recall(&'c')), (None, None));
        assert_eq!(matrix.recall(&'z'), None);
        assert_eq!(matrix.mean_recall(), (5.0 / 6.0 + 0.6) / 2.0);
    }

    #[test]
    fn rejects_unusable_data() {
        let x = [[1.0], [2.0], [3.0]];
        let fit = |x: &[[f64; 1]], y: &[&str]| Trainer::new().fit_multiclass(x, y).unwrap_err();
        assert_eq!(fit(&x, &["a", "a", "a"]), Error::SingleAnswer);
        assert_eq!(fit(&x, &["a", "b"]), Error::LengthMismatch { x: 3, y: 2 });
        assert_eq!(fit(&[[1.0]], &["a"]), Error::NotEnoughData);
        assert_eq!(
            fit(&[[1.0], [f64::NAN]], &["a", "b"]),
            Error::NonFiniteInput
        );

        let model = Trainer::new().fit_multiclass(&x, &["a", "b", "b"]).unwrap();
        let unknown = Error::UnknownGroup { index: 1 };
        assert_eq!(model.accuracy(&x[..2], &["a", "c"]), Err(unknown));
        assert_eq!(model.log_loss(&x[..2], &["a", "c"]), Err(unknown));
        let data = Split {
            train_x: x.to_vec(),
            train_y: vec!["a", "b", "b"],
            test_x: x[..2].to_vec(),
            test_y: vec!["b", "c"],
        };
        let result = Trainer::new().fit_multiclass_and_test(&data);
        assert_eq!(result.unwrap_err(), unknown);
        assert_eq!(
            model.predict(&[1.0, 2.0]),
            Err(Error::InputCountMismatch {
                expected: 1,
                found: 2
            })
        );
    }

    #[test]
    fn an_input_that_never_changes_has_no_effect() {
        let (x, y) = clusters(90, 3, 2);
        let with: Vec<Vec<f64>> = x.iter().map(|row| vec![row[0], -3.0, row[1]]).collect();
        let model = Trainer::new().fit_multiclass(&with, &y).unwrap();
        let without = Trainer::new().fit_multiclass(&x, &y).unwrap();
        for (thetas, expected) in model.thetas.iter().zip(&without.thetas) {
            assert_eq!([thetas[0], thetas[2]], expected[..]);
            assert_eq!(thetas[1], 0.0);
        }
        assert_eq!(model.theta0s, without.theta0s);

        // A rare input can never change in one part of a cross-validation.
        let mut rare = with.clone();
        rare[0][1] = 5.0;
        let folds = Folds::balanced(&rare, &y, 5).unwrap();
        let scores = folds.scores(|data| {
            let model = Trainer::new().fit_multiclass(&data.train_x, &data.train_y)?;
            model.accuracy(&data.test_x, &data.test_y)
        });
        assert_eq!(scores.unwrap().values.len(), 5);
    }

    #[test]
    fn works_with_split_and_folds() {
        let (x, y) = clusters(90, 3, 2);
        let words: Vec<String> = y.iter().map(|g| format!("group {g}")).collect();
        let data = Split::new(&x, &words, 0.3).unwrap();
        assert_eq!(data.test_y.len(), 27);
        let folds = Folds::balanced(&x, &words, 5).unwrap();
        for split in folds.splits() {
            for group in ["group 0", "group 1", "group 2"] {
                let share = split.test_y.iter().filter(|g| *g == group).count();
                assert!(share == 6, "{share}");
            }
        }
        let scores = folds.scores(|data| {
            let model = Trainer::new().fit_multiclass(&data.train_x, &data.train_y)?;
            model.accuracy(&data.test_x, &data.test_y)
        });
        assert!(scores.unwrap().mean() > 0.5);
    }
}
