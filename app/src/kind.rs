//! The models that the app offers. A new model needs a new entry here.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelKind {
    #[default]
    Linear,
    MultipleLinear,
    Logistic,
}

impl ModelKind {
    pub const ALL: [Self; 3] = [Self::Linear, Self::MultipleLinear, Self::Logistic];

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear regression",
            Self::MultipleLinear => "Multiple linear regression",
            Self::Logistic => "Logistic regression",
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
            Self::Logistic => {
                "Answer yes or no, with a probability, such as whether a customer will buy."
            }
        }
    }

    /// Whether any number of inputs can be chosen.
    pub fn can_have_several_inputs(self) -> bool {
        self != Self::Linear
    }
}
