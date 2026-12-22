//! A trained model of any kind, and how it is trained.

use crate::kind::Task;
use ml_regression::{
    ConfusionMatrix, Error, Folds, LogisticModel, Loss, Losses, MultiModel, PolynomialModel,
    Scores, Split, Trainer,
};
use std::path::Path;
use std::time::{Duration, Instant};

/// The part of the rows that is kept for the test.
const TEST_SHARE: f64 = 0.2;
/// How many ways to mix the rows are tried, so that the training data has both answers.
const SEEDS: u64 = 50;
/// The most moments of the training that are kept for the animation.
const MOMENTS: u32 = 60;
/// Nobody should wait for the animation, so large data has fewer moments.
const TIME_FOR_MOMENTS: Duration = Duration::from_millis(400);
/// How many parts a cross-validation cuts the rows into. Each part needs 2 rows.
pub const PARTS: usize = 5;
/// The highest degree that the search for the best degree tries. Higher ones are
/// rarely better, and take long.
pub const SEARCHED_DEGREES: usize = 10;
/// How much higher than the lowest mean loss the loss of a simpler curve may be, and
/// still be chosen: 2%.
const ALMOST_AS_GOOD: f64 = 0.02;
/// Losses that are this small compared to the highest one are only rounding errors,
/// as on a perfect curve.
const ROUNDING: f64 = 1e-9;

/// A trained model: one of the models of the library. A new kind of model needs a new
/// entry here.
#[derive(Debug, Clone, PartialEq)]
pub enum Fitted {
    /// Estimates a number from one or several inputs.
    Linear(MultiModel),
    /// Estimates a number with a curve, from one input.
    Polynomial(PolynomialModel),
    /// Answers yes or no, with a probability.
    Logistic(LogisticModel),
}

impl From<PolynomialModel> for Fitted {
    fn from(model: PolynomialModel) -> Self {
        Self::Polynomial(model)
    }
}

impl From<MultiModel> for Fitted {
    fn from(model: MultiModel) -> Self {
        Self::Linear(model)
    }
}

impl From<LogisticModel> for Fitted {
    fn from(model: LogisticModel) -> Self {
        Self::Logistic(model)
    }
}

impl Fitted {
    /// The model before training, with this number of thetas.
    pub fn untrained(task: Task, thetas: usize) -> Self {
        let (theta0, thetas) = (0.0, vec![0.0; thetas]);
        match task {
            Task::Number => Self::Linear(MultiModel { theta0, thetas }),
            Task::Curve => Self::Polynomial(PolynomialModel {
                center: 0.0,
                scale: 1.0,
                theta0,
                thetas,
            }),
            Task::YesNo => Self::Logistic(LogisticModel { theta0, thetas }),
        }
    }

    /// What the model does with the data.
    pub fn task(&self) -> Task {
        match self {
            Self::Linear(_) => Task::Number,
            Self::Polynomial(_) => Task::Curve,
            Self::Logistic(_) => Task::YesNo,
        }
    }

    pub fn theta0(&self) -> f64 {
        match self {
            Self::Linear(model) => model.theta0,
            Self::Polynomial(model) => model.theta0,
            Self::Logistic(model) => model.theta0,
        }
    }

    /// One theta for each input, or for each power of the curve.
    pub fn thetas(&self) -> &[f64] {
        match self {
            Self::Linear(model) => &model.thetas,
            Self::Polynomial(model) => &model.thetas,
            Self::Logistic(model) => &model.thetas,
        }
    }

    /// How many inputs the model needs.
    pub fn inputs(&self) -> usize {
        match self {
            Self::Polynomial(_) => 1,
            _ => self.thetas().len(),
        }
    }

    /// The thetas, to change them.
    fn thetas_mut(&mut self) -> (&mut f64, &mut Vec<f64>) {
        match self {
            Self::Linear(model) => (&mut model.theta0, &mut model.thetas),
            Self::Polynomial(model) => (&mut model.theta0, &mut model.thetas),
            Self::Logistic(model) => (&mut model.theta0, &mut model.thetas),
        }
    }

    /// The model, if it estimates a number.
    pub fn as_linear(&self) -> Option<&MultiModel> {
        match self {
            Self::Linear(model) => Some(model),
            _ => None,
        }
    }

    /// The model, if it is a curve.
    pub fn as_polynomial(&self) -> Option<&PolynomialModel> {
        match self {
            Self::Polynomial(model) => Some(model),
            _ => None,
        }
    }

    /// The model, if it answers yes or no.
    pub fn as_logistic(&self) -> Option<&LogisticModel> {
        match self {
            Self::Logistic(model) => Some(model),
            _ => None,
        }
    }

    /// The estimate of each row, or its probability of yes. `None` if one of them
    /// cannot be calculated.
    pub fn values<'a>(&self, rows: impl Iterator<Item = &'a Vec<f64>>) -> Option<Vec<f64>> {
        let values: Result<Vec<f64>, _> = match self {
            Self::Linear(model) => rows.map(|row| model.estimate(row)).collect(),
            Self::Polynomial(model) => Ok(rows.map(|row| model.estimate(row[0])).collect()),
            Self::Logistic(model) => rows.map(|row| model.probability(row)).collect(),
        };
        let values = values.ok()?;
        values
            .iter()
            .all(|value| value.is_finite())
            .then_some(values)
    }

    /// The R² score, or the share of correct answers.
    pub fn score(&self, x: &[Vec<f64>], y: &[f64]) -> Option<f64> {
        match self {
            Self::Linear(model) => model.r_squared(x, y).ok(),
            Self::Polynomial(model) => model.r_squared(&first_column(x), y).ok(),
            Self::Logistic(model) => model.accuracy(x, y).ok(),
        }
    }

    /// The chosen loss, or the log loss.
    pub fn loss(&self, loss: Loss, x: &[Vec<f64>], y: &[f64]) -> Option<f64> {
        match self {
            Self::Linear(model) => model.loss(loss, x, y).ok(),
            Self::Polynomial(model) => model.loss(loss, &first_column(x), y).ok(),
            Self::Logistic(model) => model.log_loss(x, y).ok(),
        }
    }

    /// The right and wrong answers of a model for yes and no.
    pub fn answers(&self, x: &[Vec<f64>], y: &[f64]) -> Option<ConfusionMatrix> {
        self.as_logistic()?.confusion_matrix(x, y).ok()
    }

    /// How much each input counts. A curve has only one input.
    pub fn effects(&self, x: &[Vec<f64>]) -> Option<Vec<f64>> {
        match self {
            Self::Linear(model) => model.input_effects(x).ok(),
            Self::Polynomial(_) => None,
            Self::Logistic(model) => model.input_effects(x).ok(),
        }
    }

    /// A model between this one and another one, of the kind of the other one. `part`
    /// goes from 0 to 1.
    pub fn towards(&self, other: &Self, part: f64) -> Self {
        let between = |a: f64, b: f64| a + (b - a) * part;
        let mut model = other.clone();
        let (theta0, thetas) = model.thetas_mut();
        *theta0 = between(self.theta0(), *theta0);
        for (theta, &start) in thetas.iter_mut().zip(self.thetas()) {
            *theta = between(start, *theta);
        }
        model
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let result = match self {
            Self::Linear(model) => model.save(path),
            Self::Polynomial(model) => model.save(path),
            Self::Logistic(model) => model.save(path),
        };
        result.map_err(|e| e.to_string())
    }

    pub fn load(path: &Path, task: Task) -> Result<Self, String> {
        let result = match task {
            Task::Number => MultiModel::load(path).map(Self::from),
            Task::Curve => PolynomialModel::load(path).map(Self::from),
            Task::YesNo => LogisticModel::load(path).map(Self::from),
        };
        result.map_err(|e| e.to_string())
    }
}

/// The model at one moment of the training.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    pub step: usize,
    pub model: Fitted,
}

/// A training that is ready to start.
pub struct Job {
    pub trainer: Trainer,
    pub task: Task,
    /// The degree of a curve.
    pub degree: usize,
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// Whether some rows are kept to test the model.
    pub test: bool,
    /// Whether the moments of the training are needed.
    pub animate: bool,
}

/// What a training gives.
pub struct Outcome {
    pub model: Fitted,
    /// The loss of each step. Without a test, the losses on new data are empty.
    pub losses: Losses,
    /// The two parts of the data, if some rows were kept for the test.
    pub split: Option<Split<Vec<f64>>>,
    /// From before the training until the end.
    pub moments: Vec<Moment>,
}

impl Job {
    pub fn run(self) -> Result<Outcome, Error> {
        if !self.test {
            let (x, y) = (&self.x, &self.y);
            let (model, train) = match self.task {
                Task::Number => {
                    let (model, losses) = self.trainer.fit_multi_with_losses(x, y)?;
                    (Fitted::from(model), losses)
                }
                Task::Curve => {
                    let (model, losses) = self.trainer.fit_polynomial_with_losses(
                        &first_column(x),
                        y,
                        self.degree,
                    )?;
                    (Fitted::from(model), losses)
                }
                Task::YesNo => {
                    let (model, losses) = self.trainer.fit_logistic_with_losses(x, y)?;
                    (Fitted::from(model), losses)
                }
            };
            let losses = Losses {
                train,
                test: Vec::new(),
            };
            let moments = self.moments(&model, losses.train.len() - 1, x, y);
            return Ok(Outcome {
                model,
                losses,
                split: None,
                moments,
            });
        }

        let split = self.split()?;
        let (model, losses) = match self.task {
            Task::Number => {
                let (model, losses) = self.trainer.fit_multi_and_test(&split)?;
                (Fitted::from(model), losses)
            }
            Task::Curve => {
                let (model, losses) = self
                    .trainer
                    .fit_polynomial_and_test(&first_columns(&split), self.degree)?;
                (Fitted::from(model), losses)
            }
            Task::YesNo => {
                let (model, losses) = self.trainer.fit_logistic_and_test(&split)?;
                (Fitted::from(model), losses)
            }
        };
        let steps = losses.train.len() - 1;
        let moments = self.moments(&model, steps, &split.train_x, &split.train_y);
        Ok(Outcome {
            model,
            losses,
            split: Some(split),
            moments,
        })
    }

    /// Keeps some rows for the test. If one answer is rare, the rows are mixed again
    /// until the training data has both answers.
    fn split(&self) -> Result<Split<Vec<f64>>, Error> {
        let mut seed = 0;
        loop {
            let split = Split::with_seed(&self.x, &self.y, TEST_SHARE, seed)?;
            let one_answer = split.train_y.iter().all(|&y| y == split.train_y[0]);
            seed += 1;
            if self.task != Task::YesNo || !one_answer || seed == SEEDS {
                return Ok(split);
            }
        }
    }

    /// The model after some of the steps. The first steps change the most, so most of
    /// the moments are there.
    fn moments(&self, model: &Fitted, steps: usize, x: &[Vec<f64>], y: &[f64]) -> Vec<Moment> {
        if !self.animate {
            return Vec::new();
        }
        let untrained = Fitted::untrained(self.task, model.thetas().len());
        let mut moments = vec![Moment {
            step: 0,
            model: untrained,
        }];
        let start = Instant::now();
        for step in moment_steps(steps) {
            if start.elapsed() > TIME_FOR_MOMENTS {
                break;
            }
            let trainer = self.trainer.iterations(step);
            let model = match self.task {
                Task::Number => trainer.fit_multi(x, y).map(Fitted::from),
                Task::Curve => trainer
                    .fit_polynomial(&first_column(x), y, self.degree)
                    .map(Fitted::from),
                Task::YesNo => trainer.fit_logistic(x, y).map(Fitted::from),
            };
            if let Ok(model) = model {
                moments.push(Moment { step, model });
            }
        }
        moments.push(Moment {
            step: steps,
            model: model.clone(),
        });
        moments
    }
}

/// A cross-validation that is ready to start: the model is trained 5 times, each time
/// without one of the 5 parts of the rows, and scored on that part.
pub struct Check {
    pub trainer: Trainer,
    pub task: Task,
    /// The degrees to try for a curve, from the lowest. The other models use the first
    /// one only.
    pub degrees: Vec<usize>,
    /// How the errors of a number are measured. R² would fail on a part where all the
    /// values are the same, and changes a lot on parts of 2 rows.
    pub loss: Loss,
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

impl Check {
    /// The scores on new data of each degree that is possible. A degree that is too high
    /// for the rows of a part ends the search.
    pub fn run(self) -> Result<Vec<(usize, Scores)>, Error> {
        let folds = match self.task {
            // Each part needs both answers.
            Task::YesNo => Folds::balanced(&self.x, &self.y, PARTS)?,
            Task::Number | Task::Curve => Folds::new(&self.x, &self.y, PARTS)?,
        };
        let degrees = match self.task {
            Task::Curve => &self.degrees[..],
            Task::Number | Task::YesNo => &self.degrees[..1],
        };
        let mut found = Vec::new();
        for &degree in degrees {
            match folds.scores(|data| self.score(data, degree)) {
                Ok(scores) => found.push((degree, scores)),
                Err(Error::InvalidDegree { .. }) if !found.is_empty() => break,
                Err(e) => return Err(e),
            }
        }
        Ok(found)
    }

    /// Trains on one part of the data, and gives the loss or the accuracy on the other.
    fn score(&self, data: &Split<Vec<f64>>, degree: usize) -> Result<f64, Error> {
        let (x, y) = (&data.train_x, &data.train_y);
        let (test_x, test_y) = (&data.test_x, &data.test_y);
        match self.task {
            Task::Number => self
                .trainer
                .fit_multi(x, y)?
                .loss(self.loss, test_x, test_y),
            Task::Curve => self
                .trainer
                .fit_polynomial(&first_column(x), y, degree)?
                .loss(self.loss, &first_column(test_x), test_y),
            Task::YesNo => self.trainer.fit_logistic(x, y)?.accuracy(test_x, test_y),
        }
    }
}

/// The simplest degree whose mean loss is almost as low as the lowest one. A more
/// complex curve that is only a little better on these rows is often worse on others.
pub fn best_degree(losses: &[(usize, Scores)]) -> Option<usize> {
    let means: Vec<f64> = losses
        .iter()
        .map(|(_, losses)| losses.mean())
        .filter(|mean| mean.is_finite())
        .collect();
    let lowest = means.iter().copied().reduce(f64::min)?;
    let highest = means.iter().copied().reduce(f64::max)?;
    let limit = lowest * (1.0 + ALMOST_AS_GOOD) + highest * ROUNDING;
    let good = losses.iter().find(|(_, losses)| losses.mean() <= limit);
    good.map(|&(degree, _)| degree)
}

/// The first input of each row.
pub fn first_column(x: &[Vec<f64>]) -> Vec<f64> {
    x.iter().map(|row| row[0]).collect()
}

/// The same parts, with only the first input of each row.
pub fn first_columns(split: &Split<Vec<f64>>) -> Split<f64> {
    Split {
        train_x: first_column(&split.train_x),
        train_y: split.train_y.clone(),
        test_x: first_column(&split.test_x),
        test_y: split.test_y.clone(),
    }
}

/// The steps between the first and the last one, close to each other at the start.
fn moment_steps(steps: usize) -> Vec<usize> {
    let mut chosen: Vec<usize> = (0..MOMENTS)
        .map(|i| (steps as f64).powf(f64::from(i) / f64::from(MOMENTS)) as usize)
        .filter(|&step| step > 0 && step < steps)
        .collect();
    chosen.dedup();
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(task: Task, test: bool) -> Job {
        let x: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![f64::from(i), f64::from(i * i % 13)])
            .collect();
        let y = x.iter().map(|row| match task {
            Task::YesNo => f64::from(row[0] + 3.0 * row[1] > 35.0),
            Task::Number => 5.0 + 2.0 * row[0] - row[1] + row[0].sin(),
            Task::Curve => 5.0 - row[0] + 0.1 * row[0] * row[0],
        });
        Job {
            trainer: Trainer::new(),
            task,
            degree: 2,
            y: y.collect(),
            x,
            test,
            animate: true,
        }
    }

    #[test]
    fn the_moments_go_from_untrained_to_the_model() {
        for task in [Task::Number, Task::Curve, Task::YesNo] {
            for test in [false, true] {
                let result = job(task, test).run().unwrap();
                let moments = &result.moments;
                assert_eq!(moments[0].model.thetas(), [0.0, 0.0]);
                assert_eq!(moments[0].model.task(), task);
                assert_eq!(result.model.task(), task);
                assert_eq!(moments.last().unwrap().model, result.model);
                assert!(moments.len() > 10 && moments.is_sorted_by(|a, b| a.step < b.step));
                assert_eq!(result.losses.test.is_empty(), !test);
                assert_eq!(
                    result.split.map(|split| split.test_x.len()),
                    test.then_some(8)
                );
            }
        }
    }

    #[test]
    fn the_moments_are_only_made_for_the_animation() {
        let mut job = job(Task::Number, false);
        job.animate = false;
        assert!(job.run().unwrap().moments.is_empty());
        assert!(moment_steps(0).is_empty() && moment_steps(1).is_empty());
        assert_eq!(moment_steps(4), [1, 2, 3]);
        assert!(moment_steps(1_000_000).len() <= MOMENTS as usize);
    }

    #[test]
    fn the_training_data_has_both_answers() {
        // With only one yes, it must not be in the test.
        let mut job = job(Task::YesNo, true);
        for rare in 0..40 {
            job.y = (0..40).map(|i| f64::from(i == rare)).collect();
            let split = job.split().unwrap();
            assert!(split.train_y.contains(&1.0), "{rare}");
        }
    }

    #[test]
    fn a_model_between_two_others() {
        let start = Fitted::untrained(Task::Number, 2);
        let end = Fitted::Linear(MultiModel {
            theta0: 4.0,
            thetas: vec![2.0, -8.0],
        });
        let half = start.towards(&end, 0.5);
        assert_eq!((half.theta0(), half.thetas()), (2.0, &[1.0, -4.0][..]));
        assert_eq!(start.towards(&end, 1.0), end);
        // The animation of a loaded model starts from an untrained model of its kind.
        let yes_no = Fitted::untrained(Task::YesNo, 2).towards(&end, 0.5);
        assert_eq!(yes_no.task(), Task::Number);
    }

    #[test]
    fn a_curve_learns_its_powers() {
        let job = job(Task::Curve, false);
        let model = job.run().unwrap().model;
        let coefficients = model.as_polynomial().unwrap().coefficients();
        for (found, real) in coefficients.iter().zip([5.0, -1.0, 0.1]) {
            assert!((found - real).abs() < 1e-6, "{coefficients:?}");
        }
        assert_eq!((model.inputs(), model.thetas().len()), (1, 2));
        let x = [vec![10.0, 3.0]];
        assert!((model.values(x.iter()).unwrap()[0] - 5.0).abs() < 1e-6);
        assert_eq!(model.effects(&x), None);
    }

    fn check(task: Task, degrees: Vec<usize>) -> Check {
        let job = job(task, false);
        Check {
            trainer: job.trainer,
            task,
            degrees,
            loss: Loss::Rmse,
            x: job.x,
            y: job.y,
        }
    }

    #[test]
    fn tests_each_model_5_times() {
        for task in [Task::Number, Task::Curve, Task::YesNo] {
            let found = check(task, vec![2, 3]).run().unwrap();
            // Only a curve tries several degrees.
            let tried = if task == Task::Curve { 2 } else { 1 };
            assert_eq!(found.len(), tried, "{task:?}");
            let scores = &found[0].1;
            assert_eq!(scores.values.len(), PARTS);
            // An accuracy for yes and no, an error in the unit of y otherwise.
            let good = match task {
                Task::YesNo => scores.mean() > 0.8,
                Task::Number | Task::Curve => scores.mean() < 1.0,
            };
            assert!(good, "{task:?}: {scores}");
        }
    }

    #[test]
    fn finds_the_degree_of_a_curve() {
        let found = check(Task::Curve, (1..=SEARCHED_DEGREES).collect())
            .run()
            .unwrap();
        assert_eq!(best_degree(&found), Some(2), "{found:?}");
        assert!(found[1].1.mean() < 1e-3 && found[0].1.mean() > 0.1);
    }

    #[test]
    fn stops_at_the_highest_possible_degree() {
        let mut check = check(Task::Curve, (1..=SEARCHED_DEGREES).collect());
        // 10 rows: each training part has 8 rows with 4 different values of x.
        check.x = (0..10).map(|i| vec![f64::from(i % 5)]).collect();
        check.y = (0..10).map(|i| f64::from(i % 5).powi(2)).collect();
        let found = check.run().unwrap();
        assert!(
            !found.is_empty() && found.len() < SEARCHED_DEGREES,
            "{found:?}"
        );
        assert_eq!(best_degree(&found), Some(2));
    }

    #[test]
    fn prefers_the_simpler_degree() {
        let scores = |mean: f64| Scores {
            values: vec![mean; PARTS],
        };
        let found = [
            (1, scores(3.0)),
            (2, scores(1.0)),
            (3, scores(0.99)),
            (4, scores(f64::NAN)),
        ];
        assert_eq!(best_degree(&found), Some(2));
        assert_eq!(best_degree(&[]), None);
    }
}
