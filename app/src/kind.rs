//! The models that the app offers. A new model needs a new entry here.

/// What a model does with the data. Models with the same task use the same data, so
/// changing between them keeps the trained model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Task {
    /// Estimates a number.
    #[default]
    Number,
    /// Estimates a number with a curve, from one input.
    Curve,
    /// Answers yes or no.
    YesNo,
    /// Chooses one group out of several.
    Groups,
}

impl Task {
    /// Whether the library can choose the learning rate itself.
    pub fn chooses_rate(self) -> bool {
        matches!(self, Self::Curve | Self::YesNo | Self::Groups)
    }

    /// Whether the model chooses an answer, instead of estimating a number.
    pub fn classifies(self) -> bool {
        matches!(self, Self::YesNo | Self::Groups)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelKind {
    #[default]
    Linear,
    MultipleLinear,
    Polynomial,
    Logistic,
    Multiclass,
}

impl ModelKind {
    pub const ALL: [Self; 5] = [
        Self::Linear,
        Self::MultipleLinear,
        Self::Polynomial,
        Self::Logistic,
        Self::Multiclass,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear regression",
            Self::MultipleLinear => "Multiple linear regression",
            Self::Polynomial => "Polynomial regression",
            Self::Logistic => "Logistic regression",
            Self::Multiclass => "Multi-class logistic regression",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Linear => {
                "Predict a number from one value, such as the price of a car from its km."
            }
            Self::MultipleLinear => {
                "Predict a number from several values, such as the price of a car from its km, \
                 its age and its power."
            }
            Self::Polynomial => {
                "Predict a number from one value with a curve, such as the fuel use of a car \
                 from its speed."
            }
            Self::Logistic => {
                "Answer yes or no, with a probability, such as whether a customer will buy."
            }
            Self::Multiclass => {
                "Choose one group out of several, with a probability for each, such as the kind \
                 of a flower from its petals."
            }
        }
    }

    /// Data for this model, to show how to write it. The last column is the one to
    /// predict.
    pub fn example(self) -> &'static str {
        match self {
            Self::Linear => {
                "km, price\n\
                 15000, 9100\n\
                 32000, 8300\n\
                 48000, 8200\n\
                 61000, 7400"
            }
            Self::MultipleLinear => {
                "km, age, power, price\n\
                 15000, 1, 90, 14100\n\
                 32000, 3, 75, 11300\n\
                 48000, 2, 110, 13600\n\
                 61000, 6, 95, 9900\n\
                 79000, 5, 130, 12200"
            }
            Self::Polynomial => {
                "speed, fuel\n\
                 30, 7.1\n\
                 50, 5.6\n\
                 70, 5.2\n\
                 90, 5.9\n\
                 110, 7.3\n\
                 130, 9.4"
            }
            Self::Logistic => {
                "visits, minutes, bought\n\
                 1, 3, no\n\
                 2, 12, no\n\
                 3, 15, yes\n\
                 6, 8, yes\n\
                 7, 5, no\n\
                 8, 10, yes\n\
                 9, 11, no"
            }
            Self::Multiclass => {
                "petal length, petal width, kind\n\
                 1.4, 0.2, setosa\n\
                 1.3, 0.3, setosa\n\
                 1.6, 0.4, setosa\n\
                 4.5, 1.5, versicolor\n\
                 4.0, 1.2, versicolor\n\
                 4.7, 1.4, versicolor\n\
                 5.5, 1.9, versicolor\n\
                 4.9, 1.5, virginica\n\
                 5.6, 2.1, virginica\n\
                 6.0, 2.5, virginica\n\
                 5.5, 1.9, virginica"
            }
        }
    }

    /// What the example predicts.
    pub fn example_goal(self) -> &'static str {
        match self {
            Self::Linear => "the price of a car from its km",
            Self::MultipleLinear => "the price of a car from its km, its age and its power",
            Self::Polynomial => "the fuel use of a car from its speed",
            Self::Logistic => "whether a customer will buy, yes or no",
            Self::Multiclass => "the kind of a flower from the size of its petals",
        }
    }

    pub fn task(self) -> Task {
        match self {
            Self::Linear | Self::MultipleLinear => Task::Number,
            Self::Polynomial => Task::Curve,
            Self::Logistic => Task::YesNo,
            Self::Multiclass => Task::Groups,
        }
    }

    /// Whether any number of inputs can be chosen.
    pub fn can_have_several_inputs(self) -> bool {
        matches!(
            self,
            Self::MultipleLinear | Self::Logistic | Self::Multiclass
        )
    }
}
