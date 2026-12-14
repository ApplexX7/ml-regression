use csv::{ErrorKind, ReaderBuilder, Trim};
use std::path::Path;
use std::{fmt, io};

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

/// Reads two columns of a CSV file, chosen by their name in the first line.
///
/// Other columns are ignored. Needs the `csv` feature.
///
/// ```no_run
/// use simple_linreg::{Trainer, read_csv};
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
    let mut reader = ReaderBuilder::new()
        .trim(Trim::All)
        .from_path(path)
        .map_err(csv_error)?;
    let headers = reader.headers().map_err(csv_error)?;
    let find = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| FileError::MissingColumn(name.to_string()))
    };
    let (x_index, y_index) = (find(x_column)?, find(y_column)?);

    let (mut x, mut y) = (Vec::new(), Vec::new());
    for record in reader.records() {
        let record = record.map_err(csv_error)?;
        let line = record.position().map_or(0, |p| p.line());
        x.push(parse_number(&record[x_index], line)?);
        y.push(parse_number(&record[y_index], line)?);
    }
    Ok((x, y))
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
    use std::{env, fs, process};

    /// A temporary file, deleted at the end of the test.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, content: &str) -> Self {
            let path = env::temp_dir().join(format!("simple-linreg-{}-{name}", process::id()));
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
    fn reads_the_chosen_columns() {
        let file = TempFile::new(
            "columns.csv",
            "city,price,size\n\"Paris, 1er\",250, 80\n\nLyon,160.5,50\n",
        );
        let (x, y) = read_csv(&file.0, "size", "price").unwrap();
        assert_eq!((x, y), (vec![80.0, 50.0], vec![250.0, 160.5]));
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
    fn reports_a_missing_file() {
        let error = read_csv("does-not-exist.csv", "x", "y").unwrap_err();
        assert!(matches!(error, FileError::Io(e) if e.kind() == io::ErrorKind::NotFound));
    }
}
