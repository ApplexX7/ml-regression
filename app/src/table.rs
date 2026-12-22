//! Turns text into columns of numbers, for files and for pasted data.

use csv::{ReaderBuilder, StringRecord, Trim};

#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    pub name: String,
    pub values: Vec<f64>,
}

/// A column with exactly two different values, such as yes and no.
#[derive(Debug, Clone, PartialEq)]
pub struct Answers {
    pub name: String,
    pub words: [String; 2],
    /// Whether each row has the second word.
    pub second: Vec<bool>,
    /// Its position in the columns of numbers, if the words are numbers.
    pub column: Option<usize>,
}

impl Answers {
    /// Which of the two words probably means yes.
    pub fn likely_yes(&self) -> usize {
        let is = |word: &String, known: &[&str]| known.contains(&word.to_lowercase().as_str());
        let [first, second] = &self.words;
        let first_is_yes = is(first, &["1", "yes", "y", "true", "oui", "vrai"])
            || is(second, &["0", "no", "n", "false", "non", "faux"]);
        usize::from(!first_is_yes)
    }

    /// Finds the two words of a column. Large and small letters are the same.
    fn find(name: &str, values: &[&str], column: Option<usize>) -> Option<Self> {
        let first = *values.first()?;
        let same = |a: &str, b: &str| a.to_lowercase() == b.to_lowercase();
        let second = *values.iter().find(|value| !same(value, first))?;
        let two_words = values
            .iter()
            .all(|value| !value.is_empty() && (same(value, first) || same(value, second)));
        two_words.then(|| Self {
            name: name.to_string(),
            words: [first, second].map(str::to_string),
            second: values.iter().map(|value| same(value, second)).collect(),
            column,
        })
    }
}

/// The most groups that multi-class logistic regression is offered for.
pub const MOST_GROUPS: usize = 20;

/// A column with 3 to 20 different values, such as the kinds of a flower.
#[derive(Debug, Clone, PartialEq)]
pub struct Groups {
    pub name: String,
    /// The names of the groups, from the smallest number, or in alphabetical order.
    pub names: Vec<String>,
    /// The group of each row, as a position in the names.
    pub group: Vec<usize>,
    /// Its position in the columns of numbers, if the groups are numbers.
    pub column: Option<usize>,
}

impl Groups {
    /// Finds the groups of a column. Large and small letters are the same. Groups that are
    /// numbers have to be whole numbers, and each group needs 2 rows on average: otherwise
    /// the column is probably a measure or a name, such as a price or a city.
    fn find(name: &str, values: &[&str], column: Option<usize>) -> Option<Self> {
        if values.iter().any(|value| value.is_empty()) {
            return None;
        }
        let same = |a: &str, b: &str| a.to_lowercase() == b.to_lowercase();
        let mut names: Vec<String> = Vec::new();
        for value in values {
            if !names.iter().any(|name| same(name, value)) {
                names.push(value.to_string());
            }
            if names.len() > MOST_GROUPS {
                return None;
            }
        }
        let whole = |name: &String| !name.contains(['.', 'e', 'E']);
        if names.len() < 3 || values.len() < 2 * names.len() {
            return None;
        }
        if column.is_some() && !names.iter().all(whole) {
            return None;
        }
        names.sort_by(|a, b| match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(a), Ok(b)) => a.total_cmp(&b),
            _ => a.to_lowercase().cmp(&b.to_lowercase()),
        });
        let group = values
            .iter()
            .map(|value| names.iter().position(|name| same(name, value)))
            .collect::<Option<_>>()?;
        Some(Self {
            name: name.to_string(),
            names,
            group,
            column,
        })
    }
}

/// The columns that contain only numbers, all with the same length.
#[derive(Debug, Default)]
pub struct Table {
    pub columns: Vec<Column>,
    /// The columns with two answers, for logistic regression.
    pub answers: Vec<Answers>,
    /// The columns with 3 to 20 groups, for multi-class logistic regression.
    pub groups: Vec<Groups>,
    /// The other columns, each with its first value that is not a number.
    pub hidden: Vec<String>,
}

impl Table {
    /// Reads values separated by tabs (such as cells copied from a
    /// spreadsheet), semicolons, commas or spaces. The first line can contain
    /// the names of the columns.
    pub fn parse(text: &str) -> Result<Self, String> {
        let rows = read_rows(text)?;
        let width = rows[0].1.len();
        if width < 2 {
            return Err("each line needs at least 2 values, such as: 50000, 7400".to_string());
        }
        for (line, row) in &rows {
            if row.len() != width {
                return Err(format!(
                    "line {line} has {} values, but the first line has {width}",
                    row.len()
                ));
            }
        }

        let has_names = has_names(&rows);
        let data = if has_names { &rows[1..] } else { &rows[..] };
        if data.len() < 2 {
            return Err("it needs at least 2 lines of numbers".to_string());
        }

        let mut table = Self::default();
        for index in 0..width {
            let name = match (has_names, rows[0].1[index].to_string()) {
                (true, name) if !name.is_empty() => name,
                _ if width == 2 => ["X", "Y"][index].to_string(),
                _ => format!("Column {}", index + 1),
            };
            let texts: Vec<&str> = data.iter().map(|(_, row)| &row[index]).collect();
            let bad = data.iter().find(|(_, row)| number(&row[index]).is_none());
            if let Some((line, row)) = bad {
                // Numbers next to text are probably a mistake, and not an answer.
                let only_text = texts.iter().all(|text| text.parse::<f64>().is_err());
                // With 2 rows, any 2 names would be answers.
                if only_text && texts.len() > 2 {
                    table.answers.extend(Answers::find(&name, &texts, None));
                    table.groups.extend(Groups::find(&name, &texts, None));
                }
                table
                    .hidden
                    .push(format!("{name} (line {line}: '{}')", &row[index]));
            } else {
                let values: Vec<f64> = texts.iter().filter_map(|text| number(text)).collect();
                // 1 and 1.0 are the same number.
                let texts: Vec<String> = values.iter().map(f64::to_string).collect();
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                let position = table.columns.len();
                let answers = Answers::find(&name, &texts, Some(position));
                table.answers.extend(answers);
                table
                    .groups
                    .extend(Groups::find(&name, &texts, Some(position)));
                table.columns.push(Column { name, values });
            }
        }
        let has_text_answers = table.answers.iter().any(|a| a.column.is_none())
            || table.groups.iter().any(|g| g.column.is_none());
        if table.columns.is_empty() || table.columns.len() < 2 && !has_text_answers {
            return Err(format!(
                "it needs at least 2 columns that contain only numbers, written like 1234.5. \
                 Not numbers: {}",
                table.hidden.join(", ")
            ));
        }
        Ok(table)
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.columns.first().map_or(0, |column| column.values.len())
    }
}

/// The lines that are not empty, with their position in the text.
fn read_rows(text: &str) -> Result<Vec<(u64, StringRecord)>, String> {
    // Some programs start their files with this invisible character.
    let text = text.trim_start_matches('\u{feff}');
    let first = text.lines().find(|line| !line.trim().is_empty());
    let first = first.ok_or("there is no data")?;

    let separator = ['\t', ';', ','].into_iter().find(|&s| first.contains(s));
    let spaces_replaced;
    let (text, separator) = match separator {
        Some(separator) => (text, separator),
        None => {
            let lines = text
                .lines()
                .map(|line| line.split_whitespace().collect::<Vec<_>>().join("\t"));
            spaces_replaced = lines.collect::<Vec<_>>().join("\n");
            (spaces_replaced.as_str(), '\t')
        }
    };

    let mut reader = ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(separator as u8)
        .trim(Trim::All)
        .from_reader(text.as_bytes());
    let mut rows = Vec::new();
    for record in reader.records() {
        let record = record.map_err(|e| e.to_string())?;
        if record.iter().any(|value| !value.is_empty()) {
            rows.push((record.position().map_or(0, |p| p.line()), record));
        }
    }
    if rows.is_empty() {
        return Err("there is no data".to_string());
    }
    Ok(rows)
}

/// The first line contains names if it has text above a column of numbers, or
/// if it has no numbers at all.
fn has_names(rows: &[(u64, StringRecord)]) -> bool {
    let (first, others) = (&rows[0].1, &rows[1..]);
    let is_number = |row: &StringRecord, index| number(&row[index]).is_some();
    let text_above_numbers = (0..first.len()).any(|index| {
        !is_number(first, index)
            && !others.is_empty()
            && others.iter().all(|(_, row)| is_number(row, index))
    });
    text_above_numbers || !(0..first.len()).any(|index| is_number(first, index))
}

fn number(text: &str) -> Option<f64> {
    text.parse().ok().filter(|value: &f64| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(table: &Table) -> Vec<&str> {
        table
            .columns
            .iter()
            .map(|column| column.name.as_str())
            .collect()
    }

    #[test]
    fn reads_every_separator() {
        for text in [
            "km,price\n10,500\n20,400\n",
            "km;price\r\n10;500\r\n20;400\r\n",
            "km\tprice\n10\t500\n20\t400",
            "km   price\n10 500\n  20   400  \n",
            "\u{feff}km, price\n\n10, 500\n20, 400\n\n",
        ] {
            let table = Table::parse(text).unwrap();
            assert_eq!(names(&table), ["km", "price"], "{text}");
            assert_eq!(table.columns[0].values, [10.0, 20.0], "{text}");
            assert_eq!(table.columns[1].values, [500.0, 400.0], "{text}");
            assert_eq!(table.len(), 2);
        }
    }

    #[test]
    fn keeps_the_first_line_if_it_is_data() {
        let table = Table::parse("10,500\n20,400").unwrap();
        assert_eq!(names(&table), ["X", "Y"]);
        assert_eq!(table.len(), 2);
        let table = Table::parse("Paris,30,100\nLyon,50,160").unwrap();
        assert_eq!(names(&table), ["Column 2", "Column 3"]);
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn hides_columns_with_text() {
        let table = Table::parse("city,size,price\n\"Paris, 1er\",30,100\nLyon,50,160").unwrap();
        assert_eq!(names(&table), ["size", "price"]);
        assert_eq!(table.hidden, ["city (line 2: 'Paris, 1er')"]);
    }

    #[test]
    fn finds_columns_with_two_answers() {
        let text = "age,bought,city,member\n30,Yes,Paris,1\n41,no,Lyon,0\n52,yes,Nice,1.0";
        let table = Table::parse(text).unwrap();
        let found: Vec<_> = table
            .answers
            .iter()
            .map(|a| (a.name.as_str(), a.second.clone(), a.column, a.likely_yes()))
            .collect();
        let expected = [
            ("bought", vec![false, true, false], None, 0),
            ("member", vec![false, true, false], Some(1), 0),
        ];
        assert_eq!(found, expected);
        assert_eq!(table.answers[0].words, ["Yes", "no"]);

        // One column of numbers is enough if there is an answer.
        let table = Table::parse("size,result\n3,sick\n5,healthy\n4,sick").unwrap();
        assert_eq!((table.columns.len(), table.answers.len()), (1, 1));
        // An empty cell is not an answer.
        assert!(Table::parse("size,result\n3,sick\n5,\n4,sick").is_err());
    }

    #[test]
    fn explains_what_is_wrong() {
        for (text, reason) in [
            ("", "no data"),
            (" \n\n", "no data"),
            ("1\n2\n3", "at least 2 values"),
            ("a,b\n1,2", "at least 2 lines"),
            ("a,b\n1,2\n3", "line 3 has 1 values"),
            ("a,b\n1,2\n3,abc", "b (line 3: 'abc')"),
            ("a;b\n1;2\n3;4,5", "b (line 3: '4,5')"),
            ("a,b\n1,2\n3,NaN", "b (line 3: 'NaN')"),
            ("a,b\n1,2\n3,", "b (line 3: '')"),
        ] {
            let error = Table::parse(text).unwrap_err();
            assert!(error.contains(reason), "{text:?}: {error}");
        }
    }

    #[test]
    fn finds_columns_with_groups() {
        let text = "size,kind,rooms,price,city\n\
                    1,Setosa,1,10,A\n2,versicolor,2,20,B\n3,setosa,3,30,C\n4,virginica,1,40,D\n\
                    5,Versicolor,2,50,E\n6,virginica,3,60.5,F\n7,setosa,2,70,G";
        let table = Table::parse(text).unwrap();
        let found: Vec<_> = table
            .groups
            .iter()
            .map(|g| (g.name.as_str(), g.names.clone(), g.column))
            .collect();
        // The prices and the cities are all different: they are not groups.
        let names = |names: [&str; 3]| names.map(str::to_string).to_vec();
        assert_eq!(
            found,
            [
                ("kind", names(["Setosa", "versicolor", "virginica"]), None),
                ("rooms", names(["1", "2", "3"]), Some(1)),
            ]
        );
        assert_eq!(table.groups[0].group, [0, 1, 0, 2, 1, 2, 0]);
        assert!(table.answers.is_empty());

        // Decimals are measures, not groups, and 21 groups are too many.
        let decimals = "x,y\n1.5,1\n2.5,2\n3.5,1\n1.5,2\n2.5,1\n3.5,2";
        assert!(Table::parse(decimals).unwrap().groups.is_empty());
        let many: String = (0..42).map(|i| format!("{i},g{}\n", i % 21)).collect();
        // Without groups, one column of numbers is not enough.
        assert!(Table::parse(&format!("x,y\n{many}")).is_err());
        // One column of numbers is enough if there are groups.
        let table = Table::parse("size,kind\n1,a\n2,b\n3,c\n4,a\n5,b\n6,c").unwrap();
        assert_eq!((table.columns.len(), table.groups.len()), (1, 1));
    }
}
