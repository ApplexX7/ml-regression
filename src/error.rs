use std::fmt;

/// Everything that can go wrong when training or scoring a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// `x` and `y` do not have the same length.
    LengthMismatch {
        /// Length of `x`.
        x: usize,
        /// Length of `y`.
        y: usize,
    },
    /// A row does not have the same number of inputs as the others, or as the
    /// model.
    InputCountMismatch {
        /// Number of inputs needed.
        expected: usize,
        /// Number of inputs found.
        found: usize,
    },
    /// The rows are empty: there are no inputs to learn from.
    NoInputs,
    /// There are fewer than 2 data points.
    NotEnoughData,
    /// `x` or `y` contains NaN or an infinite value.
    NonFiniteInput,
    /// All `x` values are identical, so no line can be fitted.
    ConstantX,
    /// An input has the same value in every row, so its effect cannot be
    /// learned.
    ///
    /// Training does not return it anymore: such an input gets a theta of 0, because it
    /// cannot have an effect. It stays for code that already matches it.
    ConstantInput {
        /// Position of the input in the rows, starting at 0.
        index: usize,
    },
    /// All `y` values are identical, so R² is undefined.
    ConstantY,
    /// An answer is neither 0 (no) nor 1 (yes). Only for
    /// [`LogisticModel`](crate::LogisticModel).
    InvalidAnswer {
        /// Position of the answer in `y`, starting at 0.
        index: usize,
    },
    /// All the answers are the same, so there is nothing to tell apart. Only for
    /// [`LogisticModel`](crate::LogisticModel), [`MulticlassModel`](crate::MulticlassModel)
    /// and [`Folds::balanced`](crate::Folds::balanced).
    SingleAnswer,
    /// A group is not one of the groups of the model, so its score cannot be measured.
    /// Only for [`MulticlassModel`](crate::MulticlassModel).
    UnknownGroup {
        /// Position of the group in `y`, starting at 0.
        index: usize,
    },
    /// The share of rows for the test is not between 0 and 1. Only for
    /// [`Split`](crate::Split).
    InvalidTestShare,
    /// A cross-validation cannot have this number of parts: it is below 2, or there are
    /// too few rows for it. Only for [`Folds`](crate::Folds).
    InvalidFolds {
        /// The number of parts chosen.
        count: usize,
        /// The highest number for this data. Below 2, there are too few rows for a
        /// cross-validation.
        highest: usize,
    },
    /// The degree of the curve is 0, or too high for the data: there are too few
    /// different values of `x`, or one of them is very far from the others. Only for
    /// [`Trainer::fit_polynomial`](crate::Trainer::fit_polynomial).
    InvalidDegree {
        /// The degree chosen.
        degree: usize,
        /// The highest degree for this data.
        highest: usize,
    },
    /// The learning rate is not a finite number greater than 0.
    InvalidLearningRate,
    /// The regularization is not a finite number, or is below 0.
    InvalidRegularization,
    /// The parameters grew to infinity, or got worse instead of better: the
    /// learning rate is too high.
    Diverged,
    /// A color is not a name from [`Color::NAMES`](crate::Color::NAMES), nor a code
    /// such as `#2A9D8F` or `rgb(42, 157, 143)`.
    #[cfg(feature = "plot")]
    InvalidColor {
        /// Which color of the graph, such as "data" or "model".
        part: &'static str,
    },
    /// The inputs chosen for a 3D graph are the same, or the model does not have them.
    /// See `Plot::inputs_3d`.
    #[cfg(feature = "plot")]
    InvalidInputs {
        /// The first input chosen, counting from 0.
        first: usize,
        /// The second input chosen, counting from 0.
        second: usize,
        /// The number of inputs of the model.
        inputs: usize,
    },
    /// There are too many groups for the graph: the colors and shapes would be too hard
    /// to tell apart.
    #[cfg(feature = "plot")]
    TooManyGroups {
        /// The number of groups.
        groups: usize,
        /// The most that the graph can show.
        most: usize,
    },
    /// The graph could not be drawn, for example because the values are too
    /// large.
    #[cfg(feature = "plot")]
    Drawing,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::LengthMismatch { x, y } => {
                write!(f, "x and y must have the same length (got {x} and {y})")
            }
            Error::InputCountMismatch { expected, found } => {
                write!(f, "expected {expected} inputs, got {found}")
            }
            Error::NoInputs => write!(f, "each row needs at least 1 input"),
            Error::NotEnoughData => write!(f, "at least 2 data points are needed"),
            Error::NonFiniteInput => write!(f, "x and y must not contain NaN or infinite values"),
            Error::ConstantX => write!(f, "all x values are identical, no line can be fitted"),
            Error::ConstantInput { index } => {
                write!(
                    f,
                    "input {index} (counting from 0) has the same value in every row"
                )
            }
            Error::ConstantY => write!(f, "all y values are identical, R² is undefined"),
            Error::InvalidAnswer { index } => write!(
                f,
                "answer {index} (counting from 0) must be 0 for no or 1 for yes"
            ),
            Error::SingleAnswer => write!(
                f,
                "all the answers are the same: at least two different ones are needed, such as \
                 yes (1) and no (0)"
            ),
            Error::UnknownGroup { index } => write!(
                f,
                "group {index} (counting from 0) is not one of the groups that the model learned"
            ),
            Error::InvalidTestShare => write!(
                f,
                "the share of rows for the test must be between 0 and 1, such as 0.2"
            ),
            Error::InvalidFolds { highest: 0..2, .. } => write!(
                f,
                "there are too few rows to cut the data into parts for a cross-validation"
            ),
            Error::InvalidFolds { count, highest } => write!(
                f,
                "{count} parts are not possible: for this data, choose a number from 2 to {highest}"
            ),
            Error::InvalidDegree { degree, highest } => write!(
                f,
                "the degree {degree} is not possible: for this data, choose one from 1 to {highest}"
            ),
            Error::InvalidLearningRate => write!(
                f,
                "the learning rate must be a finite number greater than 0"
            ),
            Error::InvalidRegularization => write!(
                f,
                "the regularization must be 0 or a finite number greater than 0"
            ),
            #[cfg(feature = "plot")]
            Error::InvalidColor { part } => write!(
                f,
                "the {part} color is not valid: use a name such as teal, or a code such as #2A9D8F"
            ),
            #[cfg(feature = "plot")]
            Error::InvalidInputs {
                first,
                second,
                inputs,
            } => write!(
                f,
                "inputs {first} and {second} cannot be drawn: choose two different inputs from 0 \
                 to {}",
                inputs.saturating_sub(1)
            ),
            #[cfg(feature = "plot")]
            Error::TooManyGroups { groups, most } => write!(
                f,
                "{groups} groups are too many for this graph: it can show up to {most}"
            ),
            #[cfg(feature = "plot")]
            Error::Drawing => write!(f, "the graph could not be drawn"),
            Error::Diverged => write!(f, "training diverged, try a smaller learning rate"),
        }
    }
}

impl std::error::Error for Error {}
