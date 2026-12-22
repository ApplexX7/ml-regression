use crate::{LogisticModel, Model, MultiModel, MulticlassModel, PolynomialModel};
use csv::{ErrorKind, ReaderBuilder, Trim, WriterBuilder};
use std::path::Path;
use std::str::FromStr;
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

/// The first line of a saved multi-class model, like [`LOGISTIC`].
const MULTICLASS: &str = "multiclass";

impl<G: fmt::Display> MulticlassModel<G> {
    /// Saves the model in a file: a line with `multiclass`, then one line per group, as
    /// `group,theta0,theta1,...`. Names with a comma or a quote are written between
    /// quotes, as in any CSV file.
    ///
    /// Needs the `csv` feature.
    ///
    /// ```no_run
    /// use ml_regression::{MulticlassModel, Trainer};
    ///
    /// let petals = [[1.4, 0.2], [1.3, 0.2], [4.7, 1.4], [4.5, 1.5], [6.0, 2.5], [5.9, 2.1]];
    /// let kinds = ["setosa", "setosa", "versicolor", "versicolor", "virginica", "virginica"];
    /// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
    /// model.save("flowers.csv")?;
    ///
    /// // Later, or in another program:
    /// let model: MulticlassModel<String> = MulticlassModel::load("flowers.csv")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FileError> {
        let mut writer = WriterBuilder::new().flexible(true).from_writer(Vec::new());
        let mut write = |record: Vec<String>| writer.write_record(record).map_err(csv_error);
        write(vec![MULTICLASS.to_string()])?;
        let groups = self.groups.iter().zip(&self.theta0s).zip(&self.thetas);
        for ((group, theta0), thetas) in groups {
            let numbers = std::iter::once(theta0).chain(thetas).map(f64::to_string);
            write(std::iter::once(group.to_string()).chain(numbers).collect())?;
        }
        let bytes = writer
            .into_inner()
            .map_err(|e| FileError::Io(e.into_error()))?;
        fs::write(path, bytes).map_err(FileError::Io)
    }
}

impl<G: FromStr> MulticlassModel<G> {
    /// Loads a model saved with [`MulticlassModel::save`]. The names of the groups are
    /// read as `G`, such as `String` or a whole number.
    ///
    /// Needs the `csv` feature.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FileError> {
        let content = fs::read(path).map_err(FileError::Io)?;
        let mut reader = ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(&content[..]);
        let mut records = reader.records();
        let first = records.next().and_then(Result::ok);
        if first.as_ref().map(|first| first.iter().collect::<Vec<_>>()) != Some(vec![MULTICLASS]) {
            return Err(FileError::InvalidModel);
        }
        let mut model = Self {
            groups: Vec::new(),
            theta0s: Vec::new(),
            thetas: Vec::new(),
        };
        for record in records {
            let record = record.map_err(|_| FileError::InvalidModel)?;
            let group = record.get(0).and_then(|name| name.parse().ok());
            let numbers: Option<Vec<f64>> = record
                .iter()
                .skip(1)
                .map(|v| v.trim().parse().ok().filter(|v: &f64| v.is_finite()))
                .collect();
            match (group, numbers.as_deref()) {
                (Some(group), Some([theta0, thetas @ ..])) if !thetas.is_empty() => {
                    model.groups.push(group);
                    model.theta0s.push(*theta0);
                    model.thetas.push(thetas.to_vec());
                }
                _ => return Err(FileError::InvalidModel),
            }
        }
        let inputs = model.thetas.first().map_or(0, Vec::len);
        if model.groups.len() < 2 || model.thetas.iter().any(|thetas| thetas.len() != inputs) {
            return Err(FileError::InvalidModel);
        }
        Ok(model)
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

/// Reads several input columns and a column of groups of a CSV file, for
/// [`Trainer::fit_multiclass`](crate::Trainer::fit_multiclass).
///
/// The groups are the texts of the column, such as `setosa` or `virginica`, without the
/// spaces around them. Needs the `csv` feature.
///
/// ```no_run
/// use ml_regression::{Trainer, read_csv_groups};
///
/// let (petals, kinds) = read_csv_groups("iris.csv", &["length", "width"], "kind")?;
/// let model = Trainer::new().fit_multiclass(&petals, &kinds)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_csv_groups(
    path: impl AsRef<Path>,
    x_columns: &[&str],
    group_column: &str,
) -> Result<(Vec<Vec<f64>>, Vec<String>), FileError> {
    let mut reader = ReaderBuilder::new()
        .trim(Trim::All)
        .from_path(path)
        .map_err(csv_error)?;
    let headers = reader.headers().map_err(csv_error)?;
    let position = |name: &str| {
        let found = headers.iter().position(|h| h == name);
        found.ok_or_else(|| FileError::MissingColumn(name.to_string()))
    };
    let inputs = x_columns
        .iter()
        .map(|&name| position(name))
        .collect::<Result<Vec<_>, _>>()?;
    let group = position(group_column)?;

    let (mut rows, mut groups) = (Vec::new(), Vec::new());
    for record in reader.records() {
        let record = record.map_err(csv_error)?;
        let line = record.position().map_or(0, |p| p.line());
        let row = inputs
            .iter()
            .map(|&index| parse_number(&record[index], line));
        rows.push(row.collect::<Result<Vec<_>, _>>()?);
        groups.push(record[group].to_string());
    }
    Ok((rows, groups))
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
    fn saves_and_loads_a_multiclass_model() {
        let file = TempFile::new("multiclass.csv", "");
        let model = MulticlassModel {
            groups: vec!["a, \"quoted\" name".to_string(), "b".to_string()],
            theta0s: vec![-4.077713403, 1e-9],
            thetas: vec![vec![-0.1 - 0.2, 3.0], vec![0.5, -7.25]],
        };
        model.save(&file.0).unwrap();
        assert_eq!(MulticlassModel::load(&file.0).unwrap(), model);
        assert!(matches!(
            LogisticModel::load(&file.0),
            Err(FileError::InvalidModel)
        ));
        let numbers = model_of_numbers();
        numbers.save(&file.0).unwrap();
        assert_eq!(MulticlassModel::<u8>::load(&file.0).unwrap(), numbers);

        for content in [
            "",
            "1,2,3\n",
            "multiclass\n",
            "multiclass\na,1,2\n",
            "multiclass\na,1,2\nb,1\n",
            "multiclass\na,1,2\nb,1,x\n",
            "multiclass\na,1,2,3\nb,1,2\n",
        ] {
            let file = TempFile::new("not-multiclass.csv", content);
            let result = MulticlassModel::<String>::load(&file.0);
            assert!(matches!(result, Err(FileError::InvalidModel)), "{content}");
        }
        let file = TempFile::new("not-numbers.csv", "multiclass\na,1,2\nb,1,2\n");
        let result = MulticlassModel::<u8>::load(&file.0);
        assert!(matches!(result, Err(FileError::InvalidModel)));
    }

    fn model_of_numbers() -> MulticlassModel<u8> {
        MulticlassModel {
            groups: vec![3, 7],
            theta0s: vec![1.0, 2.0],
            thetas: vec![vec![0.5], vec![-0.5]],
        }
    }

    #[test]
    fn reads_a_column_of_groups() {
        let file = TempFile::new(
            "groups.csv",
            "length,kind,width\n1.4, setosa ,0.2\n4.7,versicolor,1.4\n",
        );
        let (x, groups) = read_csv_groups(&file.0, &["width", "length"], "kind").unwrap();
        assert_eq!(x, vec![vec![0.2, 1.4], vec![1.4, 4.7]]);
        assert_eq!(groups, ["setosa", "versicolor"]);
        let error = read_csv_groups(&file.0, &["width"], "color").unwrap_err();
        assert!(matches!(error, FileError::MissingColumn(name) if name == "color"));
        let file = TempFile::new("bad-groups.csv", "a,kind\nx,setosa\n");
        let error = read_csv_groups(&file.0, &["a"], "kind").unwrap_err();
        assert!(matches!(error, FileError::InvalidValue { line: 2, .. }));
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
