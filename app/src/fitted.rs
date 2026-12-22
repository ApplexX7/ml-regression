//! A trained model of any kind, and how it is trained.

use crate::kind::Task;
use ml_regression::{
    ConfusionMatrix, Error, Folds, GroupMatrix, LogisticModel, Loss, Losses, MultiModel,
    MulticlassModel, PolynomialModel, Scores, Split, Trainer,
};
use std::iter;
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
    /// Chooses one group out of several. A group is its position in the names of the
    /// groups of the data, so that the model and the data use the same numbers.
    Multiclass(MulticlassModel<usize>),
}

impl From<MulticlassModel<usize>> for Fitted {
    fn from(model: MulticlassModel<usize>) -> Self {
        Self::Multiclass(model)
    }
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
    /// The same model before training: all its thetas are 0.
    pub fn untrained(&self) -> Self {
        let mut model = self.clone();
        for number in model.numbers_mut() {
            *number = 0.0;
        }
        model
    }

    /// What the model does with the data.
    pub fn task(&self) -> Task {
        match self {
            Self::Linear(_) => Task::Number,
            Self::Polynomial(_) => Task::Curve,
            Self::Logistic(_) => Task::YesNo,
            Self::Multiclass(_) => Task::Groups,
        }
    }

    /// The theta0 of a model with one set of thetas. A multi-class model has one per
    /// group, see [`Fitted::as_multiclass`], and gives 0 here.
    pub fn theta0(&self) -> f64 {
        match self {
            Self::Linear(model) => model.theta0,
            Self::Polynomial(model) => model.theta0,
            Self::Logistic(model) => model.theta0,
            Self::Multiclass(_) => 0.0,
        }
    }

    /// One theta for each input, or for each power of the curve. A multi-class model
    /// has one set per group, and gives none here.
    pub fn thetas(&self) -> &[f64] {
        match self {
            Self::Linear(model) => &model.thetas,
            Self::Polynomial(model) => &model.thetas,
            Self::Logistic(model) => &model.thetas,
            Self::Multiclass(_) => &[],
        }
    }

    /// How many inputs the model needs.
    pub fn inputs(&self) -> usize {
        match self {
            Self::Polynomial(_) => 1,
            Self::Multiclass(model) => model.thetas.first().map_or(0, Vec::len),
            _ => self.thetas().len(),
        }
    }

    /// All the numbers that the training changes.
    fn numbers_mut(&mut self) -> Vec<&mut f64> {
        match self {
            Self::Linear(model) => iter::once(&mut model.theta0)
                .chain(&mut model.thetas)
                .collect(),
            Self::Polynomial(model) => iter::once(&mut model.theta0)
                .chain(&mut model.thetas)
                .collect(),
            Self::Logistic(model) => iter::once(&mut model.theta0)
                .chain(&mut model.thetas)
                .collect(),
            Self::Multiclass(model) => model
                .theta0s
                .iter_mut()
                .chain(model.thetas.iter_mut().flatten())
                .collect(),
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

    /// The model, if it chooses one group out of several.
    pub fn as_multiclass(&self) -> Option<&MulticlassModel<usize>> {
        match self {
            Self::Multiclass(model) => Some(model),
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

    /// The estimate of each row, its probability of yes, or the group that the model
    /// chooses. `None` if one of them cannot be calculated.
    pub fn values<'a>(&self, rows: impl Iterator<Item = &'a Vec<f64>>) -> Option<Vec<f64>> {
        let values: Result<Vec<f64>, _> = match self {
            Self::Linear(model) => rows.map(|row| model.estimate(row)).collect(),
            Self::Polynomial(model) => Ok(rows.map(|row| model.estimate(row[0])).collect()),
            Self::Logistic(model) => rows.map(|row| model.probability(row)).collect(),
            Self::Multiclass(model) => rows
                .map(|row| model.predict(row).map(|&group| group as f64))
                .collect(),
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
            Self::Multiclass(model) => model.accuracy(x, &groups(y)).ok(),
        }
    }

    /// The chosen loss, or the log loss.
    pub fn loss(&self, loss: Loss, x: &[Vec<f64>], y: &[f64]) -> Option<f64> {
        match self {
            Self::Linear(model) => model.loss(loss, x, y).ok(),
            Self::Polynomial(model) => model.loss(loss, &first_column(x), y).ok(),
            Self::Logistic(model) => model.log_loss(x, y).ok(),
            Self::Multiclass(model) => model.log_loss(x, &groups(y)).ok(),
        }
    }

    /// The right and wrong answers of a model that chooses groups.
    pub fn group_matrix(&self, x: &[Vec<f64>], y: &[f64]) -> Option<GroupMatrix<usize>> {
        self.as_multiclass()?.confusion_matrix(x, &groups(y)).ok()
    }

    /// The probability of each group for one row, as the group and its probability.
    pub fn probabilities(&self, x: &[f64]) -> Option<Vec<(usize, f64)>> {
        let model = self.as_multiclass()?;
        let probabilities = model.probabilities(x).ok()?;
        Some(model.groups.iter().copied().zip(probabilities).collect())
    }

    /// The right and wrong answers of a model for yes and no.
    pub fn answers(&self, x: &[Vec<f64>], y: &[f64]) -> Option<ConfusionMatrix> {
        self.as_logistic()?.confusion_matrix(x, y).ok()
    }

    /// How much each input counts. A curve has only one input. For groups, only the
    /// differences between their effects matter, so an input counts as much as its
    /// effects on the groups are far apart.
    pub fn effects(&self, x: &[Vec<f64>]) -> Option<Vec<f64>> {
        match self {
            Self::Linear(model) => model.input_effects(x).ok(),
            Self::Polynomial(_) => None,
            Self::Logistic(model) => model.input_effects(x).ok(),
            Self::Multiclass(model) => {
                let effects = model.input_effects(x).ok()?;
                let inputs = effects.first()?.len();
                let spread = |input: usize| {
                    let values = effects.iter().map(|group| group[input]);
                    let highest = values.clone().fold(f64::NEG_INFINITY, f64::max);
                    highest - values.fold(f64::INFINITY, f64::min)
                };
                Some((0..inputs).map(spread).collect())
            }
        }
    }

    /// A model between this one and another one, of the kind of the other one. `part`
    /// goes from 0 to 1.
    pub fn towards(&self, other: &Self, part: f64) -> Self {
        let mut start = self.clone();
        let start: Vec<f64> = start.numbers_mut().into_iter().map(|n| *n).collect();
        let mut model = other.clone();
        for (number, start) in model.numbers_mut().into_iter().zip(start) {
            *number = start + (*number - start) * part;
        }
        model
    }

    /// Saves the model. A model with groups is saved with their `names`, so that the
    /// file can be read without the data.
    pub fn save(&self, path: &Path, names: &[String]) -> Result<(), String> {
        let result = match self {
            Self::Linear(model) => model.save(path),
            Self::Polynomial(model) => model.save(path),
            Self::Logistic(model) => model.save(path),
            Self::Multiclass(model) => named(model, names).save(path),
        };
        result.map_err(|e| e.to_string())
    }

    /// Loads a model for this task. The groups in the file have to be in `names`.
    pub fn load(path: &Path, task: Task, names: &[String]) -> Result<Self, String> {
        let result = match task {
            Task::Number => MultiModel::load(path).map(Self::from),
            Task::Curve => PolynomialModel::load(path).map(Self::from),
            Task::YesNo => LogisticModel::load(path).map(Self::from),
            Task::Groups => {
                let model = MulticlassModel::<String>::load(path).map_err(|e| e.to_string())?;
                return numbered(model, names).map(Self::from);
            }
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
                Task::Groups => {
                    let (model, losses) = self.trainer.fit_multiclass_with_losses(x, &groups(y))?;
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
            Task::Groups => {
                let (model, losses) = self.trainer.fit_multiclass_and_test(&with_groups(&split))?;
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

    /// Keeps some rows for the test. If an answer is rare, the rows are mixed again
    /// until the training data has every answer.
    fn split(&self) -> Result<Split<Vec<f64>>, Error> {
        let answers = different(&self.y);
        let mut seed = 0;
        loop {
            let split = Split::with_seed(&self.x, &self.y, TEST_SHARE, seed)?;
            let missing = different(&split.train_y) < answers;
            seed += 1;
            if !self.task.classifies() || !missing || seed == SEEDS {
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
        let untrained = model.untrained();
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
                Task::Groups => trainer.fit_multiclass(x, &groups(y)).map(Fitted::from),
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
            Task::YesNo | Task::Groups => Folds::balanced(&self.x, &self.y, PARTS)?,
            Task::Number | Task::Curve => Folds::new(&self.x, &self.y, PARTS)?,
        };
        let degrees = match self.task {
            Task::Curve => &self.degrees[..],
            Task::Number | Task::YesNo | Task::Groups => &self.degrees[..1],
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
            Task::Groups => self
                .trainer
                .fit_multiclass(x, &groups(y))?
                .accuracy(test_x, &groups(test_y)),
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

/// The groups of the rows, which the app keeps as numbers like the other answers.
fn groups(y: &[f64]) -> Vec<usize> {
    y.iter().map(|&group| group as usize).collect()
}

/// The same parts, with the groups as positions.
fn with_groups(split: &Split<Vec<f64>>) -> Split<Vec<f64>, usize> {
    Split {
        train_x: split.train_x.clone(),
        train_y: groups(&split.train_y),
        test_x: split.test_x.clone(),
        test_y: groups(&split.test_y),
    }
}

/// How many different values there are.
fn different(values: &[f64]) -> usize {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values.dedup();
    values.len()
}

/// The same model, with the names of its groups instead of their positions.
pub fn named(model: &MulticlassModel<usize>, names: &[String]) -> MulticlassModel<String> {
    let name = |group: &usize| names.get(*group).cloned().unwrap_or(group.to_string());
    MulticlassModel {
        groups: model.groups.iter().map(name).collect(),
        theta0s: model.theta0s.clone(),
        thetas: model.thetas.clone(),
    }
}

/// The same model, with the positions of its groups in `names`. Fails if a group is not
/// one of them.
fn numbered(
    model: MulticlassModel<String>,
    names: &[String],
) -> Result<MulticlassModel<usize>, String> {
    let mut groups = Vec::new();
    for (index, group) in model.groups.iter().enumerate() {
        let same = |name: &String| name.to_lowercase() == group.to_lowercase();
        let position = names.iter().position(same);
        let position = position.ok_or(format!("the group {group} is not in your data"))?;
        groups.push((position, model.theta0s[index], model.thetas[index].clone()));
    }
    // The library keeps the groups in order.
    groups.sort_by_key(|&(position, _, _)| position);
    Ok(MulticlassModel {
        groups: groups.iter().map(|group| group.0).collect(),
        theta0s: groups.iter().map(|group| group.1).collect(),
        thetas: groups.into_iter().map(|group| group.2).collect(),
    })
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
            // Three groups: below, between and above two lines.
            Task::Groups => f64::from(u8::from(row[0] > 13.0) + u8::from(row[0] > 26.0)),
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
        for task in [Task::Number, Task::Curve, Task::YesNo, Task::Groups] {
            for test in [false, true] {
                let result = job(task, test).run().unwrap();
                let moments = &result.moments;
                assert_eq!(moments[0].model, result.model.untrained());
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
        let end = Fitted::Linear(MultiModel {
            theta0: 4.0,
            thetas: vec![2.0, -8.0],
        });
        let start = end.untrained();
        let half = start.towards(&end, 0.5);
        assert_eq!((half.theta0(), half.thetas()), (2.0, &[1.0, -4.0][..]));
        assert_eq!(start.towards(&end, 1.0), end);
        // The thetas of all the groups move.
        let groups = Fitted::Multiclass(MulticlassModel {
            groups: vec![0, 2],
            theta0s: vec![2.0, -2.0],
            thetas: vec![vec![4.0], vec![-6.0]],
        });
        let half = groups.untrained().towards(&groups, 0.5);
        let half = half.as_multiclass().unwrap();
        assert_eq!(
            (&half.theta0s, &half.thetas),
            (&vec![1.0, -1.0], &vec![vec![2.0], vec![-3.0]])
        );
        assert_eq!(half.groups, [0, 2]);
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
        for task in [Task::Number, Task::Curve, Task::YesNo, Task::Groups] {
            let found = check(task, vec![2, 3]).run().unwrap();
            // Only a curve tries several degrees.
            let tried = if task == Task::Curve { 2 } else { 1 };
            assert_eq!(found.len(), tried, "{task:?}");
            let scores = &found[0].1;
            assert_eq!(scores.values.len(), PARTS);
            // An accuracy for yes and no, an error in the unit of y otherwise.
            let good = match task {
                Task::YesNo | Task::Groups => scores.mean() > 0.8,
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

    #[test]
    fn chooses_groups() {
        let result = job(Task::Groups, false).run().unwrap();
        let model = &result.model;
        assert_eq!(model.task(), Task::Groups);
        assert_eq!(model.inputs(), 2);
        assert_eq!(model.as_multiclass().unwrap().groups, [0, 1, 2]);
        let x = [vec![5.0, 0.0], vec![20.0, 0.0], vec![35.0, 0.0]];
        assert_eq!(model.values(x.iter()).unwrap(), [0.0, 1.0, 2.0]);
        let chances = model.probabilities(&x[2]).unwrap();
        assert_eq!(chances.len(), 3);
        assert!(
            chances[2].1 > 0.5 && (chances.iter().map(|c| c.1).sum::<f64>() - 1.0).abs() < 1e-9
        );
        let job = job(Task::Groups, false);
        assert!(model.score(&job.x, &job.y).unwrap() > 0.9);
        let matrix = model.group_matrix(&job.x, &job.y).unwrap();
        assert_eq!(matrix.counts.iter().flatten().sum::<usize>(), 40);
        // The first input decides, the second one does not.
        let effects = model.effects(&job.x).unwrap();
        assert!(effects[0] > 5.0 * effects[1], "{effects:?}");
    }

    #[test]
    fn keeps_every_group_for_the_training() {
        let mut job = job(Task::Groups, true);
        // A group with only 2 rows.
        job.y = (0..40)
            .map(|i| f64::from(u8::from(i % 2 == 0) + u8::from(i >= 38)))
            .collect();
        let split = job.split().unwrap();
        assert!(split.train_y.contains(&2.0));
    }

    #[test]
    fn saves_groups_with_their_names() {
        let names = ["setosa", "versicolor", "virginica"].map(str::to_string);
        let model = Fitted::Multiclass(MulticlassModel {
            groups: vec![0, 2],
            theta0s: vec![1.0, -1.0],
            thetas: vec![vec![0.5], vec![-0.5]],
        });
        let path = std::env::temp_dir().join(format!("groups-{}.csv", std::process::id()));
        model.save(&path, &names).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("virginica") && !text.contains("versicolor"),
            "{text}"
        );
        assert_eq!(Fitted::load(&path, Task::Groups, &names), Ok(model.clone()));
        // Other data, in another order.
        let others = ["Virginica", "setosa", "other"].map(str::to_string);
        let loaded = Fitted::load(&path, Task::Groups, &others).unwrap();
        let loaded = loaded.as_multiclass().unwrap();
        assert_eq!(
            (&loaded.groups, &loaded.theta0s),
            (&vec![0, 1], &vec![-1.0, 1.0])
        );
        let error = Fitted::load(&path, Task::Groups, &names[..2]).unwrap_err();
        assert!(error.contains("virginica is not in your data"), "{error}");
        std::fs::remove_file(path).unwrap();
    }
}
