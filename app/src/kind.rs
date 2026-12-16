//! The models that the app offers. A new model needs a new entry here.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelKind {
    #[default]
    Linear,
    MultipleLinear,
}

impl ModelKind {
    pub const ALL: [Self; 2] = [Self::Linear, Self::MultipleLinear];

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear regression",
            Self::MultipleLinear => "Multiple linear regression",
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
        }
    }

    pub fn has_several_inputs(self) -> bool {
        self == Self::MultipleLinear
    }
}
