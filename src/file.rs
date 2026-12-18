use crate::{LogisticModel, Model, MultiModel, PolynomialModel};
use csv::{ErrorKind, ReaderBuilder, Trim};
use std::path::Path;
use std::{fmt, fs, io};

/// Everything that can go wrong when reading or writing a file.
///
/// Needs the `csv` feature.
#[derive(Debug)]
#[non_exhaustive]
pub enum FileError {
    /// The file could not be opened, read or written.
    Io(io::Error),
    /// The header has no column with this name.
    MissingColumn(String),
    /// A value is not a finite number.
    InvalidValue {
        /// Line in the file, starting at 1.
        line: u64,
        /// The text found instead of a number.
        value: String,
    },
    /// The file is not valid CSV.
    InvalidCsv(String),
    /// The file does not contain a saved model.
    InvalidModel,
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FileError::Io(e) => write!(f, "{e}"),
            FileError::MissingColumn(name) => write!(f, "there is no column named '{name}'"),
            FileError::InvalidValue { line, value } => {
                write!(f, "line {line}: '{value}' is not a valid number")
            }
            FileError::InvalidCsv(message) => write!(f, "{message}"),
            FileError::InvalidModel => write!(f, "the file does not contain a saved model"),
        }
    }
}

impl std::error::Error for FileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FileError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl Model {
    /// Saves the model in a file, as `theta0,theta1`.
    ///
    /// Needs the `csv` feature.
    ///
    /// ```no_run
    /// use ml_regression::{Model, Trainer};
    ///
    /// let model = Trainer::new().fit(&[1.0, 2.0], &[3.0, 5.0])?;
    /// model.save("theta.csv")?;
    ///
    /// // Later, or in another program:
    /// let model = Model::load("theta.csv")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FileError> {
        fs::write(path, format!("{},{}\n", self.theta0, self.theta1)).map_err(FileError::Io)
    }

    /// Loads a model saved with [`Model::save`].
    ///
    /// Needs the `csv` feature.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FileError> {
        let content = fs::read_to_string(path).map_err(FileError::Io)?;
        match parse_thetas(&content).as_deref() {
            Some(&[theta0, theta1]) => Ok(Self { theta0, theta1 }),
            _ => Err(FileError::InvalidModel),
        }
    }
}

impl MultiModel {
    /// Saves the model in a file, as `theta0,theta1,theta2,...`.
    ///
    /// Needs the `csv` feature.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FileError> {
        let mut line = self.theta0.to_string();
        for theta in &self.thetas {
            line.push_str(&format!(",{theta}"));
        }
        line.push('\n');
        fs::write(path, line).map_err(FileError::Io)
    }

    /// Loads a model saved with [`MultiModel::save`].
    ///
    /// Needs the `csv` feature.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FileError> {
        let content = fs::read_to_string(path).map_err(FileError::Io)?;
        match parse_thetas(&content).as_deref() {
            Some([theta0, thetas @ ..]) if !thetas.is_empty() => Ok(Self {
                theta0: *theta0,
                thetas: thetas.to_vec(),
            }),
            _ => Err(FileError::InvalidModel),
        }
    }
}

/// Written before the thetas of a logistic model. It is not a number, so the file
/// cannot be loaded as another kind of model by mistake.
const LOGISTIC: &str = "logistic";

impl LogisticModel {
    /// Saves the model in a file, as `logistic,theta0,theta1,...`.
    ///
    /// Needs the `csv` feature.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FileError> {
        let mut line = format!("{LOGISTIC},{}", self.theta0);
        for theta in &self.thetas {
            line.push_str(&format!(",{theta}"));
        }
        line.push('\n');
        fs::write(path, line).map_err(FileError::Io)
    }

    /// Loads a model saved with [`LogisticModel::save`].
    ///
    /// Needs the `csv` feature.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FileError> {
        let content = fs::read_to_string(path).map_err(FileError::Io)?;
        let thetas = content
            .trim()
            .strip_prefix(LOGISTIC)
            .and_then(|rest| rest.trim_start().strip_prefix(','))
            .and_then(parse_thetas);
        match thetas.as_deref() {
            Some([theta0, thetas @ ..]) if !thetas.is_empty() => Ok(Self {
                theta0: *theta0,
                thetas: thetas.to_vec(),
            }),
            _ => Err(FileError::InvalidModel),
        }
    }
}

/// Written before the numbers of a polynomial model, like [`LOGISTIC`].
const POLYNOMIAL: &str = "polynomial";

impl PolynomialModel {
    /// Saves the model in a file, as `polynomial,center,scale,theta0,theta1,...`.
    ///
    /// Needs the `csv` feature.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FileError> {
        let mut line = format!(
            "{POLYNOMIAL},{},{},{}",
            self.center, self.scale, self.theta0
        );
        for theta in &self.thetas {
            line.push_str(&format!(",{theta}"));
        }
        line.push('\n');
        fs::write(path, line).map_err(FileError::Io)
    }

    /// Loads a model saved with [`PolynomialModel::save`].
    ///
    /// Needs the `csv` feature.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FileError> {
        let content = fs::read_to_string(path).map_err(FileError::Io)?;
        let numbers = content
            .trim()
            .strip_prefix(POLYNOMIAL)
            .and_then(|rest| rest.trim_start().strip_prefix(','))
            .and_then(parse_thetas);
        match numbers.as_deref() {
            Some([center, scale, theta0, thetas @ ..]) if *scale > 0.0 && !thetas.is_empty() => {
                Ok(Self {
                    center: *center,
                    scale: *scale,
                    theta0: *theta0,
                    thetas: thetas.to_vec(),
                })
            }
            _ => Err(FileError::InvalidModel),
        }
    }
}

fn parse_thetas(content: &str) -> Option<Vec<f64>> {
    content
        .trim()
        .split(',')
        .map(|theta| theta.trim().parse().ok().filter(|v: &f64| v.is_finite()))
        .collect()
}

/// Lists the column names of a CSV file, from its first line.
///
/// Needs the `csv` feature.
pub fn csv_columns(path: impl AsRef<Path>) -> Result<Vec<String>, FileError> {
    let mut reader = ReaderBuilder::new()
        .trim(Trim::All)
        .from_path(path)
        .map_err(csv_error)?;
    let headers = reader.headers().map_err(csv_error)?;
    Ok(headers.iter().map(str::to_string).collect())
}

/// Reads two columns of a CSV file, chosen by their name in the first line.
///
/// Other columns are ignored. Needs the `csv` feature.
///
/// ```no_run
/// use ml_regression::{Trainer, read_csv};
///
/// let (sizes, prices) = read_csv("houses.csv", "size", "price")?;
/// let model = Trainer::new().fit(&sizes, &prices)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_csv(
    path: impl AsRef<Path>,
    x_column: &str,
    y_column: &str,
) -> Result<(Vec<f64>, Vec<f64>), FileError> {
    let mut columns = read_columns(path.as_ref(), &[x_column, y_column])?;
    let y = columns.pop().unwrap_or_default();
    let x = columns.pop().unwrap_or_default();
    Ok((x, y))
}

/// Reads several input columns and the `y` column of a CSV file, for
/// [`Trainer::fit_multi`](crate::Trainer::fit_multi).
///
/// The inputs of each row are in the same order as `x_columns`. Needs the
/// `csv` feature.
///
/// ```no_run
/// use ml_regression::{Trainer, read_csv_multi};
///
/// let (budgets, sales) = read_csv_multi("campaigns.csv", &["tv", "online"], "sales")?;
/// let model = Trainer::new().fit_multi(&budgets, &sales)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_csv_multi(
    path: impl AsRef<Path>,
    x_columns: &[&str],
    y_column: &str,
) -> Result<(Vec<Vec<f64>>, Vec<f64>), FileError> {
    let mut names = x_columns.to_vec();
    names.push(y_column);
    let mut columns = read_columns(path.as_ref(), &names)?;
    let y = columns.pop().unwrap_or_default();
    let rows = (0..y.len())
        .map(|i| columns.iter().map(|column| column[i]).collect())
        .collect();
    Ok((rows, y))
}

/// Reads the columns with these names, in this order.
fn read_columns(path: &Path, names: &[&str]) -> Result<Vec<Vec<f64>>, FileError> {
    let mut reader = ReaderBuilder::new()
        .trim(Trim::All)
        .from_path(path)
        .map_err(csv_error)?;
    let headers = reader.headers().map_err(csv_error)?;
    let indexes = names
        .iter()
        .map(|&name| {
            headers
                .iter()
                .position(|h| h == name)
                .ok_or_else(|| FileError::MissingColumn(name.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut columns = vec![Vec::new(); names.len()];
    for record in reader.records() {
        let record = record.map_err(csv_error)?;
        let line = record.position().map_or(0, |p| p.line());
        for (column, &index) in columns.iter_mut().zip(&indexes) {
            column.push(parse_number(&record[index], line)?);
        }
    }
    Ok(columns)
}

fn parse_number(text: &str, line: u64) -> Result<f64, FileError> {
    match text.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(FileError::InvalidValue {
            line,
            value: text.to_string(),
        }),
    }
}

/// Keeps the `csv` crate out of the public API.
fn csv_error(e: csv::Error) -> FileError {
    let message = e.to_string();
    match e.into_kind() {
        ErrorKind::Io(e) => FileError::Io(e),
        _ => FileError::InvalidCsv(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::{env, process};

    /// A temporary file, deleted at the end of the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, content: &str) -> Self {
            let path = env::temp_dir().join(format!("ml-regression-{}-{name}", process::id()));
            fs::write(&path, content).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn lists_the_column_names() {
        let file = TempFile::new("names.csv", "city,\"price, net\", size\nParis,1,2\n");
        assert_eq!(
            csv_columns(&file.0).unwrap(),
            ["city", "price, net", "size"]
        );
        let empty = TempFile::new("empty.csv", "");
        assert!(csv_columns(&empty.0).unwrap().is_empty());
        assert!(matches!(
            csv_columns("does-not-exist.csv"),
            Err(FileError::Io(_))
        ));
    }

    #[test]
    fn reads_the_chosen_columns() {
        let file = TempFile::new(
            "columns.csv",
            "city,price,size\n\"Paris, 1er\",250, 80\n\nLyon,160.5,50\n",
        );
        let (x, y) = read_csv(&file.0, "size", "price").unwrap();
        assert_eq!((x, y), (vec![80.0, 50.0], vec![250.0, 160.5]));
    }

    #[test]
    fn reads_several_input_columns() {
        let file = TempFile::new("multi.csv", "km,price,age\n10,500,1\n20,400,2\n");
        let (x, y) = read_csv_multi(&file.0, &["age", "km"], "price").unwrap();
        assert_eq!(x, vec![vec![1.0, 10.0], vec![2.0, 20.0]]);
        assert_eq!(y, vec![500.0, 400.0]);
        let error = read_csv_multi(&file.0, &["km", "brand"], "price").unwrap_err();
        assert!(matches!(error, FileError::MissingColumn(name) if name == "brand"));
    }

    #[test]
    fn reports_invalid_files() {
        let read = |content: &str| {
            let file = TempFile::new("invalid.csv", content);
            read_csv(&file.0, "x", "y").unwrap_err()
        };
        assert!(matches!(read(""), FileError::MissingColumn(name) if name == "x"));
        assert!(matches!(read("x,z\n1,2\n"), FileError::MissingColumn(name) if name == "y"));
        assert!(
            matches!(read("x,y\n1,2\n3,abc\n"), FileError::InvalidValue { line: 3, value } if value == "abc")
        );
        assert!(matches!(
            read("x,y\n1,NaN\n"),
            FileError::InvalidValue { line: 2, .. }
        ));
        assert!(matches!(read("x,y\n1\n"), FileError::InvalidCsv(_)));
    }

    #[test]
    fn loads_exactly_what_was_saved() {
        let file = TempFile::new("model.csv", "");
        let model = Model {
            theta0: 8499.59964993321,
            theta1: -0.1 - 0.2,
        };
        model.save(&file.0).unwrap();
        assert_eq!(Model::load(&file.0).unwrap(), model);
    }

    #[test]
    fn saves_and_loads_a_logistic_model() {
        let file = TempFile::new("logistic.csv", "");
        let model = LogisticModel {
            theta0: -4.077713403,
            thetas: vec![-0.1 - 0.2, 1e-9],
        };
        model.save(&file.0).unwrap();
        assert_eq!(LogisticModel::load(&file.0).unwrap(), model);

        // One kind of model cannot be loaded as another one.
        assert!(matches!(
            MultiModel::load(&file.0),
            Err(FileError::InvalidModel)
        ));
        for content in ["1,2\n", "logistic\n", "logistic,1\n", "logistic,1,x\n", ""] {
            let file = TempFile::new("not-logistic.csv", content);
            let result = LogisticModel::load(&file.0);
            assert!(matches!(result, Err(FileError::InvalidModel)), "{content}");
        }
    }

    #[test]
    fn saves_and_loads_a_polynomial_model() {
        let file = TempFile::new("polynomial.csv", "");
        let model = PolynomialModel {
            center: 2020.5,
            scale: 1e-7,
            theta0: -4.077713403,
            thetas: vec![-0.1 - 0.2, 1e-9, 3.0],
        };
        model.save(&file.0).unwrap();
        assert_eq!(PolynomialModel::load(&file.0).unwrap(), model);
        assert!(MultiModel::load(&file.0).is_err() && LogisticModel::load(&file.0).is_err());

        for content in [
            "1,2,3,4\n",
            "logistic,1,2,3,4\n",
            "polynomial,1,2,3\n",
            "polynomial,1,0,3,4\n",
            "polynomial,1,2,3,x\n",
        ] {
            let file = TempFile::new("not-polynomial.csv", content);
            let result = PolynomialModel::load(&file.0);
            assert!(matches!(result, Err(FileError::InvalidModel)), "{content}");
        }
    }

    #[test]
    fn saves_and_loads_several_thetas() {
        let file = TempFile::new("multi-model.csv", "");
        let model = MultiModel {
            theta0: 8499.59964993321,
            thetas: vec![-0.1 - 0.2, 1e-9, 4.0],
        };
        model.save(&file.0).unwrap();
        assert_eq!(MultiModel::load(&file.0).unwrap(), model);
        assert!(matches!(Model::load(&file.0), Err(FileError::InvalidModel)));
        for content in ["", "8499.5", "1,2,a", "1,2,inf"] {
            let file = TempFile::new("not-a-multi-model.csv", content);
            assert!(
                matches!(MultiModel::load(&file.0), Err(FileError::InvalidModel)),
                "{content}"
            );
        }
    }

    #[test]
    fn rejects_files_that_are_not_models() {
        for content in ["", "8499.5", "a,b", "1,2,3", "inf,1"] {
            let file = TempFile::new("not-a-model.csv", content);
            assert!(
                matches!(Model::load(&file.0), Err(FileError::InvalidModel)),
                "{content}"
            );
        }
    }

    #[test]
    fn reports_a_missing_file() {
        let error = read_csv("does-not-exist.csv", "x", "y").unwrap_err();
        assert!(matches!(error, FileError::Io(e) if e.kind() == io::ErrorKind::NotFound));
    }
}
