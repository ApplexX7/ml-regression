use crate::linear::mean_products;
use crate::math::{dot, sigmoid_all};
use crate::multi::{
    check_rows, input_effects, scale_like, standardize_columns, undo_scaling, weighted_sum,
};
use crate::{Error, Losses, Split, Standardized, Trainer};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

/// Training stops when no theta would move by more than this, for a learning
/// rate of 1. The thetas are then as good as more training could make them.
const SMALL_GRADIENT: f64 = 1e-8;
/// How often training checks that it gets better and not worse.
const CHECK_EVERY: usize = 100;
/// Below this gradient, the loss changes so little that rounding can hide it.
const VISIBLE_GRADIENT: f64 = 1e-5;

/// How many rows are calculated at a time. They fit in the fast memory of the
/// processor.
pub(crate) const BLOCK: usize = 1024;

/// How many numbers a thread needs at least, to be worth it.
const NUMBERS_PER_THREAD: usize = 300_000;
/// The sigmoid of a row takes about as long as this many inputs.
const COST_OF_A_ROW: usize = 6;
/// More threads than this wait for the memory most of the time.
const MOST_THREADS: usize = 4;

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

    /// How much each input counts, like [`MultiModel::input_effects`].
    ///
    /// The numbers have no unit, but can be compared with each other. A positive one
    /// makes yes more likely when the input grows, and a negative one less likely.
    ///
    /// [`MultiModel::input_effects`]: crate::MultiModel::input_effects
    pub fn input_effects<R: AsRef<[f64]>>(&self, x: &[R]) -> Result<Vec<f64>, Error> {
        input_effects(&self.thetas, x)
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
    /// An input with the same value in every row cannot have an effect, so its theta is 0.
    ///
    /// If an input separates the answers perfectly, such as yes for everybody
    /// above 5 visits and no for the others, there is no best model: the
    /// probabilities get closer to 0 and 1 with every iteration. The answers are
    /// still correct, but the size of the thetas means little. With a small
    /// [`Trainer::regularization`], there is a best model again.
    pub fn fit_logistic<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<LogisticModel, Error> {
        self.fit_answers(x, y, None, None, None)
    }

    /// Like [`Trainer::fit_logistic`], and also returns the log loss during
    /// training, to print it or to draw it.
    ///
    /// The first value is the one before training, when every probability is 0.5.
    /// Then there is one per iteration, until the model does not get better
    /// anymore.
    ///
    /// Training is 2 to 3 times slower than with [`Trainer::fit_logistic`]. If you
    /// only need the last loss, use that one and [`LogisticModel::log_loss`].
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    ///
    /// let (model, losses) = Trainer::new().fit_logistic_with_losses(&visits, &bought)?;
    /// for (iteration, loss) in losses.iter().enumerate() {
    ///     println!("{iteration}: {loss}");
    /// }
    /// let last = losses[losses.len() - 1];
    /// assert!((last - model.log_loss(&visits, &bought)?).abs() < 1e-9);
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_logistic_with_losses<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<(LogisticModel, Vec<f64>), Error> {
        let mut losses = Losses::default();
        let model = self.fit_answers(x, y, None, Some(&mut losses), None)?;
        Ok((model, losses.train))
    }

    /// Like [`Trainer::fit_logistic`] on the training part of `data`, and also returns
    /// the log loss of each step on both parts, see [`Losses`].
    ///
    /// The training part needs at least one yes and one no. If one of them is rare and
    /// it fails with [`Error::SingleAnswer`], try [`Split::with_seed`].
    ///
    /// ```
    /// use ml_regression::{Split, Trainer};
    ///
    /// let visits = [[1.0], [2.0], [3.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    ///
    /// let data = Split::new(&visits, &bought, 0.3)?;
    /// let (model, losses) = Trainer::new().fit_logistic_and_test(&data)?;
    /// println!("training: {}", model.accuracy(&data.train_x, &data.train_y)?);
    /// println!("new data: {}", model.accuracy(&data.test_x, &data.test_y)?);
    /// # assert_eq!(losses.train.len(), losses.test.len());
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_logistic_and_test<R: AsRef<[f64]>>(
        &self,
        data: &Split<R>,
    ) -> Result<(LogisticModel, Losses), Error> {
        let mut losses = Losses::default();
        let test = Some((&data.test_x[..], &data.test_y[..]));
        let model =
            self.fit_answers(&data.train_x, &data.train_y, test, Some(&mut losses), None)?;
        Ok((model, losses))
    }

    /// Like [`Trainer::fit_logistic`], and also returns the model before training and
    /// after each step: the path of the training. See [`Trainer::fit_with_path`].
    ///
    /// ```
    /// use ml_regression::Trainer;
    ///
    /// let visits = [[1.0], [2.0], [3.0], [6.0], [7.0], [9.0]];
    /// let bought = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    ///
    /// let (model, path) = Trainer::new().fit_logistic_with_path(&visits, &bought)?;
    /// assert_eq!(path[0].thetas, [0.0]);
    /// assert_eq!(path.last(), Some(&model));
    /// # Ok::<(), ml_regression::Error>(())
    /// ```
    pub fn fit_logistic_with_path<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
    ) -> Result<(LogisticModel, Vec<LogisticModel>), Error> {
        let mut path = Vec::new();
        let model = self.fit_answers(x, y, None, None, Some(&mut path))?;
        Ok((model, path))
    }

    fn fit_answers<R: AsRef<[f64]>>(
        &self,
        x: &[R],
        y: &[f64],
        test: Option<(&[R], &[f64])>,
        losses: Option<&mut Losses>,
        path: Option<&mut Vec<LogisticModel>>,
    ) -> Result<LogisticModel, Error> {
        let inputs = check_rows(x, y)?;
        check_answers(y)?;
        if y.iter().all(|&v| v == y[0]) {
            return Err(Error::SingleAnswer);
        }
        self.check_settings()?;
        let columns = standardize_columns(x, inputs)?;

        let data = Data {
            columns: &columns,
            y,
        };
        let test_columns = match test {
            Some((x, y)) => {
                let columns = scale_like(&columns, x, y)?;
                check_answers(y)?;
                Some((columns, y))
            }
            None => None,
        };
        let test = test_columns
            .as_ref()
            .map(|(columns, y)| Data { columns, y });
        let mut steps = Vec::new();
        let recorded = path.is_some().then_some(&mut steps);
        let threads = self
            .threads
            .map_or_else(|| data.useful_threads(), NonZeroUsize::get)
            .min(data.blocks());
        let mut thetas = with_gradient(&data, threads, |gradient| {
            self.descend_logistic(&data, gradient, test.as_ref(), losses, recorded)
        })?;
        let mut theta0 = thetas.remove(0);
        undo_scaling(&mut theta0, &mut thetas, &columns)?;
        let model = LogisticModel { theta0, thetas };
        if let Some(path) = path {
            for mut thetas in steps {
                let mut theta0 = thetas.remove(0);
                undo_scaling(&mut theta0, &mut thetas, &columns)?;
                path.push(LogisticModel { theta0, thetas });
            }
            // Training can stop between two recorded steps.
            if path.last() != Some(&model) {
                path.push(model.clone());
            }
        }
        Ok(model)
    }

    /// Finds the thetas for standardized inputs, with gradient descent on the loss of
    /// `data` over the whole dataset. Each group of thetas starts with a `theta0`.
    ///
    /// It uses the momentum of Nesterov: each step starts a bit further in the
    /// direction of the one before. This needs far fewer steps when the
    /// thetas learn at different speeds. If the momentum goes the wrong way, it
    /// starts again from zero.
    ///
    /// If `history` is given, it receives the loss before training and after each
    /// step, also on the test data if there is some.
    pub(crate) fn descend_logistic<A: Answers>(
        &self,
        data: &A,
        gradient: &mut dyn FnMut(&[f64]) -> Vec<f64>,
        test: Option<&A>,
        mut history: Option<&mut Losses>,
        mut path: Option<&mut Vec<Vec<f64>>>,
    ) -> Result<Vec<f64>, Error> {
        let learning_rate = self
            .learning_rate
            .unwrap_or_else(|| data.safe_learning_rate(self.regularization));
        // What training lowers: the loss, and the regularization.
        let goal = |thetas: &[f64]| {
            let width = data.width();
            let regularized = thetas.iter().enumerate().filter(|(i, _)| i % width != 0);
            let squares: f64 = regularized.map(|(_, theta)| theta * theta).sum();
            data.loss(thetas) + self.regularization * squares / 2.0
        };
        let mut thetas = vec![0.0; data.thetas()];
        // The place where the next step starts: the thetas plus the momentum.
        let mut start = thetas.clone();
        let mut speed: f64 = 1.0;
        // The loss at the last two checks, the older one first.
        let mut losses = [data.loss(&start); 2];
        let mut largest = f64::INFINITY;
        if let Some(history) = &mut history {
            history.train.push(losses[0]);
            history.test.extend(test.map(|test| test.loss(&start)));
        }
        if let Some(path) = &mut path {
            path.push(start.clone());
        }

        for iteration in 0..self.iterations {
            let mut gradient = gradient(&start);
            let both = gradient.iter_mut().zip(&start).enumerate();
            for (_, (gradient, theta)) in both.filter(|(i, _)| i % data.width() != 0) {
                *gradient += self.regularization * theta;
            }
            largest = gradient.iter().fold(0.0, |max, g| g.abs().max(max));
            if largest < SMALL_GRADIENT {
                return Ok(start);
            }
            if iteration > 0 && iteration % CHECK_EVERY == 0 && largest > VISIBLE_GRADIENT {
                let loss = goal(&start);
                check_progress(losses[1], loss)?;
                losses = [losses[1], loss];
            }

            // All gradients use the old thetas, so the thetas are updated
            // simultaneously. `start` keeps the size of each move for now.
            let mut uphill = 0.0;
            for ((theta, start), gradient) in thetas.iter_mut().zip(&mut start).zip(&gradient) {
                let moved = *start - learning_rate * gradient - *theta;
                *theta += moved;
                *start = moved;
                uphill += gradient * moved;
            }

            let momentum = if uphill > 0.0 {
                speed = 1.0;
                0.0
            } else {
                let next = (1.0 + (1.0 + 4.0 * speed * speed).sqrt()) / 2.0;
                let momentum = (speed - 1.0) / next;
                speed = next;
                momentum
            };
            for (theta, start) in thetas.iter().zip(&mut start) {
                *start = theta + momentum * *start;
            }
            if let Some(history) = &mut history {
                history.train.push(data.loss(&thetas));
                history.test.extend(test.map(|test| test.loss(&thetas)));
            }
            if let Some(path) = &mut path {
                path.push(thetas.clone());
            }
        }

        if largest > VISIBLE_GRADIENT && self.iterations > 0 {
            check_progress(losses[0], goal(&thetas))?;
        }
        Ok(thetas)
    }
}

/// What gradient descent needs from the data: the loss and its gradient for some
/// thetas. The thetas are in groups of [`Answers::width`], and the first one of each
/// group is a `theta0`, which regularization does not pull towards 0.
pub(crate) trait Answers: Sync {
    /// The number of rows.
    fn rows(&self) -> usize;
    /// `theta0` and one theta per input.
    fn width(&self) -> usize;
    /// All the thetas.
    fn thetas(&self) -> usize;
    /// About how many numbers a row needs, to decide how many threads help.
    fn work(&self) -> usize;
    /// The loss for these thetas.
    fn loss(&self, thetas: &[f64]) -> f64;
    /// The sums of the gradient over one block of rows, not divided yet.
    fn block_gradient(&self, block: usize, thetas: &[f64]) -> Vec<f64>;
    /// The largest learning rate that always works, or a bit less.
    fn safe_learning_rate(&self, regularization: f64) -> f64;

    fn blocks(&self) -> usize {
        self.rows().div_ceil(BLOCK)
    }

    /// How many threads make this data faster. Starting and waiting for them takes
    /// longer than it saves if there is little data.
    fn useful_threads(&self) -> usize {
        let numbers = self.rows() * self.work();
        let cores = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        (numbers / NUMBERS_PER_THREAD).clamp(1, cores.min(MOST_THREADS))
    }
}

/// The largest sum of a row of correlations between the standardized inputs, and at
/// least 1, for `theta0`. The gradient cannot change faster than this, times the
/// largest slope of the function that gives the probabilities.
pub(crate) fn largest_correlations(columns: &[Standardized]) -> f64 {
    mean_products(columns)
        .chunks_exact(columns.len())
        .map(|row| row.iter().map(|value| value.abs()).sum())
        .fold(1.0, f64::max)
}

/// Gives to `then` a function that calculates how the loss changes with each theta.
///
/// The function shares the blocks of rows between the threads, which wait for the next
/// call in between. The sums of the blocks are always added in the same order, so the
/// number of threads does not change the result.
pub(crate) fn with_gradient<A: Answers, T>(
    data: &A,
    threads: usize,
    then: impl FnOnce(&mut dyn FnMut(&[f64]) -> Vec<f64>) -> T,
) -> T {
    let next_block = AtomicUsize::new(0);
    // Calculates blocks until there are none left.
    let work = |thetas: &[f64]| -> Vec<(usize, Vec<f64>)> {
        std::iter::from_fn(|| {
            let block = next_block.fetch_add(1, Ordering::Relaxed);
            (block < data.blocks()).then(|| (block, data.block_gradient(block, thetas)))
        })
        .collect()
    };

    thread::scope(|scope| {
        let helpers: Vec<_> = (1..threads)
            .map(|_| {
                let (start, thetas) = mpsc::channel::<Arc<[f64]>>();
                // One channel for each helper: if it stops, waiting for its
                // result fails, and does not last forever.
                let (done, results) = mpsc::channel();
                let work = &work;
                scope.spawn(move || {
                    // Ends when the other side of the channel is gone.
                    for thetas in thetas {
                        if done.send(work(&thetas)).is_err() {
                            break;
                        }
                    }
                });
                (start, results)
            })
            .collect();

        then(&mut |thetas| {
            next_block.store(0, Ordering::Relaxed);
            if !helpers.is_empty() {
                let thetas: Arc<[f64]> = thetas.into();
                for (start, _) in &helpers {
                    start.send(Arc::clone(&thetas)).expect("the thread runs");
                }
            }
            let mut blocks = work(thetas);
            for (_, results) in &helpers {
                blocks.extend(results.recv().expect("the thread runs"));
            }
            blocks.sort_unstable_by_key(|(block, _)| *block);

            let mut gradient = vec![0.0; thetas.len()];
            for (_, sums) in &blocks {
                for (total, sum) in gradient.iter_mut().zip(sums) {
                    *total += sum;
                }
            }
            for value in &mut gradient {
                *value /= data.rows() as f64;
            }
            gradient
        })
    })
}

/// The standardized inputs and the answers.
struct Data<'a> {
    columns: &'a [Standardized],
    y: &'a [f64],
}

impl Answers for Data<'_> {
    fn rows(&self) -> usize {
        self.y.len()
    }

    fn width(&self) -> usize {
        self.columns.len() + 1
    }

    fn thetas(&self) -> usize {
        self.width()
    }

    fn work(&self) -> usize {
        self.columns.len() + COST_OF_A_ROW
    }

    /// The log loss for these thetas.
    fn loss(&self, thetas: &[f64]) -> f64 {
        let mut sum = 0.0;
        for block in 0..self.blocks() {
            self.with_block(block, thetas, |values, y, _| {
                sum += values
                    .iter()
                    .zip(y)
                    .map(|(&z, &y)| row_loss(z, y))
                    .sum::<f64>();
            });
        }
        sum / self.y.len() as f64
    }

    /// The part of the gradient that comes from one block of rows.
    fn block_gradient(&self, block: usize, thetas: &[f64]) -> Vec<f64> {
        let mut gradient = Vec::with_capacity(thetas.len());
        self.with_block(block, thetas, |values, y, rows| {
            // The error of each row.
            sigmoid_all(values);
            for (value, y) in values.iter_mut().zip(y) {
                *value -= y;
            }
            gradient.push(values.iter().sum());
            for column in self.columns {
                gradient.push(dot(values, &column.values[rows.clone()]));
            }
        });
        gradient
    }

    /// The slope of the sigmoid is at most 1/4. So the gradient changes the most
    /// along the direction in which the inputs vary the most, and not faster than
    /// a quarter of the largest row sum of their correlations. The regularization adds
    /// its own strength.
    fn safe_learning_rate(&self, regularization: f64) -> f64 {
        4.0 / (largest_correlations(self.columns) + 4.0 * regularization)
    }
}

impl Data<'_> {
    /// Calculates `thetas[0] + thetas[1] * x[0] + ...` for each row of a block, and
    /// gives it to `then` with the answers and the position of these rows.
    fn with_block(
        &self,
        block: usize,
        thetas: &[f64],
        then: impl FnOnce(&mut [f64], &[f64], Range<usize>),
    ) {
        let start = block * BLOCK;
        let rows = start..self.y.len().min(start + BLOCK);
        let mut buffer = [0.0; BLOCK];
        let values = &mut buffer[..rows.len()];
        values.fill(thetas[0]);
        for (theta, column) in thetas[1..].iter().zip(self.columns) {
            for (value, x) in values.iter_mut().zip(&column.values[rows.clone()]) {
                *value += theta * x;
            }
        }
        then(values, &self.y[rows.clone()], rows);
    }
}

/// With steps that are too large, the thetas jump around the best ones without
/// going to infinity, so the loss tells that training does not work.
fn check_progress(before: f64, after: f64) -> Result<(), Error> {
    if after.is_nan() || after >= before {
        Err(Error::Diverged)
    } else {
        Ok(())
    }
}

/// Checks that each answer is 0 or 1.
pub(crate) fn check_answers(y: &[f64]) -> Result<(), Error> {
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
    fn the_losses_go_down_to_the_one_of_the_model() {
        let x = HOURS.map(|v| [v]);
        let trainer = Trainer::new();
        let (model, losses) = trainer.fit_logistic_with_losses(&x, &PASSED).unwrap();
        assert_eq!(model, trainer.fit_logistic(&x, &PASSED).unwrap());
        assert!(close(losses[0], 2.0_f64.ln(), 1e-12));
        let last = losses[losses.len() - 1];
        assert!(close(last, model.log_loss(&x, &PASSED).unwrap(), 1e-12));
        assert!(losses.iter().all(|&loss| loss >= last - 1e-12));

        let short = trainer.iterations(3);
        let (_, losses) = short.fit_logistic_with_losses(&x, &PASSED).unwrap();
        assert_eq!(losses.len(), 4);
    }

    #[test]
    fn threads_do_not_change_the_result() {
        // Several blocks of rows, and the last one is not full.
        let x: Vec<[f64; 2]> = (0..5000)
            .map(|i| [f64::from(i % 97), f64::from(i % 31)])
            .collect();
        let y: Vec<f64> = (0..5000).map(|i| f64::from(i % 97 + i % 13 > 50)).collect();
        let fit = |threads| Trainer::new().threads(threads).fit_logistic(&x, &y);
        let expected = fit(1).unwrap();
        for threads in [0, 2, 3, 8, 100] {
            assert_eq!(fit(threads).unwrap(), expected, "{threads} threads");
        }
    }

    #[test]
    fn reaches_the_best_model_when_one_answer_is_rare() {
        // One yes in 50 rows. Without momentum, 10,000 steps are not enough.
        let x: Vec<[f64; 1]> = (0..500).map(|i| [f64::from(i % 50)]).collect();
        let y: Vec<f64> = (0..500)
            .map(|i| f64::from(i % 50 == 49 || i == 120))
            .collect();
        let fit = |iterations| Trainer::new().iterations(iterations).fit_logistic(&x, &y);
        assert_eq!(fit(10_000).unwrap(), fit(usize::MAX).unwrap());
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
    fn regularization_finds_the_best_thetas() {
        let x = HOURS.map(|v| [v, (v * 7.0).sin()]);
        // Also for data that is perfectly separated, where the thetas would never stop
        // growing.
        let separated = HOURS.map(|v| f64::from(v > 2.6));
        for (y, strength) in [
            (PASSED, 0.01),
            (PASSED, 1.0),
            (separated, 0.1),
            (PASSED, 1e4),
        ] {
            let fit = |iterations| {
                let trainer = Trainer::new().regularization(strength);
                trainer.iterations(iterations).fit_logistic(&x, &y).unwrap()
            };
            let model = fit(10_000);
            assert_eq!(model, fit(usize::MAX), "{strength}");

            // At the best place, the loss and the regularization pull equally.
            let columns = standardize_columns(&x, 2).unwrap();
            for (input, column) in columns.iter().enumerate() {
                let rows = x.iter().zip(&y).zip(&column.values);
                let pull = rows.map(|((x, y), z)| (model.probability(x).unwrap() - y) * z);
                let pull = pull.sum::<f64>() / 20.0;
                let theta = model.thetas[input] * column.std;
                assert!(close(pull, -strength * theta, 1e-7), "{strength}: {pull}");
            }
            let plain = Trainer::new().fit_logistic(&x, &y).unwrap();
            assert!(model.thetas[0].abs() < plain.thetas[0].abs());
        }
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
    }

    #[test]
    fn an_input_that_never_changes_has_no_effect() {
        let with: Vec<[f64; 2]> = HOURS.iter().map(|&h| [h, 7.0]).collect();
        let model = Trainer::new().fit_logistic(&with, &PASSED).unwrap();
        let without = Trainer::new()
            .fit_logistic(&HOURS.map(|h| [h]), &PASSED)
            .unwrap();
        assert_eq!(model.thetas, [without.thetas[0], 0.0]);
        assert_eq!(model.theta0, without.theta0);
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
