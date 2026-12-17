//! A trained model of any kind, and how it is trained.

use ml_regression::{
    ConfusionMatrix, Error, LogisticModel, Loss, Losses, MultiModel, Split, Trainer,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// Whether the model answers yes or no, instead of estimating a number.
    pub logistic: bool,
    pub theta0: f64,
    pub thetas: Vec<f64>,
}

impl From<MultiModel> for Fitted {
    fn from(model: MultiModel) -> Self {
        Self {
            logistic: false,
            theta0: model.theta0,
            thetas: model.thetas,
        }
    }
}

impl From<LogisticModel> for Fitted {
    fn from(model: LogisticModel) -> Self {
        Self {
            logistic: true,
            theta0: model.theta0,
            thetas: model.thetas,
        }
    }
}

impl Fitted {
    /// The model before training.
    pub fn untrained(logistic: bool, inputs: usize) -> Self {
        Self {
            logistic,
            theta0: 0.0,
            thetas: vec![0.0; inputs],
        }
    }

    /// The model for functions about estimates.
    pub fn linear(&self) -> MultiModel {
        MultiModel {
            theta0: self.theta0,
            thetas: self.thetas.clone(),
        }
    }

    /// The model for functions about yes and no.
    pub fn logistic(&self) -> LogisticModel {
        LogisticModel {
            theta0: self.theta0,
            thetas: self.thetas.clone(),
        }
    }

    /// The estimate of each row, or its probability of yes. `None` if one of them
    /// cannot be calculated.
    pub fn values<'a>(&self, rows: impl Iterator<Item = &'a Vec<f64>>) -> Option<Vec<f64>> {
        let values: Result<Vec<f64>, _> = if self.logistic {
            let model = self.logistic();
            rows.map(|row| model.probability(row)).collect()
        } else {
            let model = self.linear();
            rows.map(|row| model.estimate(row)).collect()
        };
        let values = values.ok()?;
        values
            .iter()
            .all(|value| value.is_finite())
            .then_some(values)
    }

    /// The R² score, or the share of correct answers.
    pub fn score(&self, x: &[Vec<f64>], y: &[f64]) -> Option<f64> {
        match self.logistic {
            true => self.logistic().accuracy(x, y).ok(),
            false => self.linear().r_squared(x, y).ok(),
        }
    }

    /// The chosen loss, or the log loss.
    pub fn loss(&self, loss: Loss, x: &[Vec<f64>], y: &[f64]) -> Option<f64> {
        match self.logistic {
            true => self.logistic().log_loss(x, y).ok(),
            false => self.linear().loss(loss, x, y).ok(),
        }
    }

    /// The right and wrong answers of a model for yes and no.
    pub fn answers(&self, x: &[Vec<f64>], y: &[f64]) -> Option<ConfusionMatrix> {
        self.logistic
            .then(|| self.logistic().confusion_matrix(x, y).ok())?
    }

    /// How much each input counts.
    pub fn effects(&self, x: &[Vec<f64>]) -> Option<Vec<f64>> {
        self.linear().input_effects(x).ok()
    }

    /// A model between this one and another one. `part` goes from 0 to 1.
    pub fn towards(&self, other: &Self, part: f64) -> Self {
        let between = |a: f64, b: f64| a + (b - a) * part;
        let thetas = self.thetas.iter().zip(&other.thetas);
        Self {
            logistic: other.logistic,
            theta0: between(self.theta0, other.theta0),
            thetas: thetas.map(|(&a, &b)| between(a, b)).collect(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let result = match self.logistic {
            true => self.logistic().save(path),
            false => self.linear().save(path),
        };
        result.map_err(|e| e.to_string())
    }

    pub fn load(path: &Path, logistic: bool) -> Result<Self, String> {
        let result = match logistic {
            true => LogisticModel::load(path).map(Self::from),
            false => MultiModel::load(path).map(Self::from),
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
    pub logistic: bool,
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
            let (model, train) = if self.logistic {
                let (model, losses) = self.trainer.fit_logistic_with_losses(x, y)?;
                (model.into(), losses)
            } else {
                let (model, losses) = self.trainer.fit_multi_with_losses(x, y)?;
                (Fitted::from(model), losses)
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
        let (model, losses) = if self.logistic {
            let (model, losses) = self.trainer.fit_logistic_and_test(&split)?;
            (Fitted::from(model), losses)
        } else {
            let (model, losses) = self.trainer.fit_multi_and_test(&split)?;
            (Fitted::from(model), losses)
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
            if !self.logistic || !one_answer || seed == SEEDS {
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
        let untrained = Fitted::untrained(self.logistic, model.thetas.len());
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
            let model = match self.logistic {
                true => trainer.fit_logistic(x, y).map(Fitted::from),
                false => trainer.fit_multi(x, y).map(Fitted::from),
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

    fn job(logistic: bool, test: bool) -> Job {
        let x: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![f64::from(i), f64::from(i * i % 13)])
            .collect();
        let y = x.iter().map(|row| match logistic {
            true => f64::from(row[0] + 3.0 * row[1] > 35.0),
            false => 5.0 + 2.0 * row[0] - row[1] + row[0].sin(),
        });
        Job {
            trainer: Trainer::new(),
            logistic,
            y: y.collect(),
            x,
            test,
            animate: true,
        }
    }

    #[test]
    fn the_moments_go_from_untrained_to_the_model() {
        for logistic in [false, true] {
            for test in [false, true] {
                let result = job(logistic, test).run().unwrap();
                let moments = &result.moments;
                assert_eq!(moments[0].model, Fitted::untrained(logistic, 2));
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
        let mut job = job(false, false);
        job.animate = false;
        assert!(job.run().unwrap().moments.is_empty());
        assert!(moment_steps(0).is_empty() && moment_steps(1).is_empty());
        assert_eq!(moment_steps(4), [1, 2, 3]);
        assert!(moment_steps(1_000_000).len() <= MOMENTS as usize);
    }

    #[test]
    fn the_training_data_has_both_answers() {
        // With only one yes, it must not be in the test.
        let mut job = job(true, true);
        for rare in 0..40 {
            job.y = (0..40).map(|i| f64::from(i == rare)).collect();
            let split = job.split().unwrap();
            assert!(split.train_y.contains(&1.0), "{rare}");
        }
    }

    #[test]
    fn a_model_between_two_others() {
        let start = Fitted::untrained(false, 2);
        let end = Fitted {
            logistic: false,
            theta0: 4.0,
            thetas: vec![2.0, -8.0],
        };
        let half = start.towards(&end, 0.5);
        assert_eq!((half.theta0, half.thetas), (2.0, vec![1.0, -4.0]));
        assert_eq!(start.towards(&end, 1.0), end);
    }
}
