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
    ConstantInput {
        /// Position of the input in the rows, starting at 0.
        index: usize,
    },
    /// All `y` values are identical, so R² is undefined.
    ConstantY,
    /// The learning rate is not a finite number greater than 0.
    InvalidLearningRate,
    /// The parameters grew to infinity: the learning rate is too high.
    Diverged,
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
            Error::InvalidLearningRate => write!(
                f,
                "the learning rate must be a finite number greater than 0"
            ),
            #[cfg(feature = "plot")]
            Error::Drawing => write!(f, "the graph could not be drawn"),
            Error::Diverged => write!(f, "training diverged, try a smaller learning rate"),
        }
    }
}

impl std::error::Error for Error {}
