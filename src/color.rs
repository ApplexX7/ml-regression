use std::fmt;
use std::str::FromStr;

/// A color for the graphs of [`Plot`](crate::Plot).
///
/// It can be written in three ways, with small or capital letters:
///
/// - a name from [`Color::NAMES`], such as `teal` or `red`
/// - a code with 6 or 3 hexadecimal digits, such as `#2A9D8F` or `#29F`
/// - three numbers from 0 to 255, such as `rgb(42, 157, 143)`
///
/// ```
/// use ml_regression::Color;
///
/// let teal: Color = "teal".parse()?;
/// assert_eq!("#1A9E9E".parse::<Color>()?, teal);
/// assert_eq!(teal.to_string(), "#1A9E9E");
/// assert!("tea".parse::<Color>().is_err());
/// # Ok::<(), ml_regression::Error>(())
/// ```
///
/// Needs the `plot` feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Color {
    /// Red, from 0 to 255.
    pub red: u8,
    /// Green, from 0 to 255.
    pub green: u8,
    /// Blue, from 0 to 255.
    pub blue: u8,
}

impl Color {
    /// The colors with a name. The first two are the default ones of the graphs, and
    /// people who see colors differently can tell them apart. Some others, such as red
    /// and green, look alike for them.
    pub const NAMES: [(&'static str, Color); 12] = [
        ("blue", Color::rgb(37, 125, 224)),
        ("orange", Color::rgb(244, 114, 48)),
        ("teal", Color::rgb(26, 158, 158)),
        ("purple", Color::rgb(123, 79, 201)),
        ("green", Color::rgb(46, 158, 91)),
        ("red", Color::rgb(214, 40, 57)),
        ("pink", Color::rgb(224, 95, 160)),
        ("yellow", Color::rgb(230, 184, 0)),
        ("brown", Color::rgb(140, 90, 60)),
        ("navy", Color::rgb(31, 58, 120)),
        ("gray", Color::rgb(107, 107, 107)),
        ("black", Color::rgb(25, 25, 25)),
    ];

    /// The color of the data in the graphs, if no other is chosen.
    pub const DATA: Color = Color::NAMES[0].1;
    /// The color of the models in the graphs, if no other is chosen.
    pub const MODEL: Color = Color::NAMES[1].1;

    /// A color from its red, green and blue parts.
    pub const fn rgb(red: u8, green: u8, blue: u8) -> Self {
        Self { red, green, blue }
    }

    /// Reads a color. The same as `text.parse()`.
    ///
    /// Fails with [`Error::InvalidColor`](crate::Error::InvalidColor) if the text is not
    /// a color.
    pub fn parse(text: &str) -> Result<Self, crate::Error> {
        text.parse()
    }
}

impl FromStr for Color {
    type Err = crate::Error;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = crate::Error::InvalidColor { part: "chosen" };
        let text = text.trim().to_lowercase();
        if let Some((_, color)) = Self::NAMES.iter().find(|(name, _)| *name == text) {
            return Ok(*color);
        }
        if let Some(digits) = text.strip_prefix('#') {
            let value = |digits: &str| u8::from_str_radix(digits, 16).ok();
            let parts: Option<Vec<u8>> = match digits.len() {
                // Each digit counts twice: #29F is #2299FF.
                3 => digits
                    .chars()
                    .map(|digit| value(&format!("{digit}{digit}")))
                    .collect(),
                6 => (0..3).map(|i| value(&digits[i * 2..i * 2 + 2])).collect(),
                _ => None,
            };
            // Only the digits 0 to 9 and a to f are valid, and not + or -.
            let hexadecimal = digits.chars().all(|digit| digit.is_ascii_hexdigit());
            return match parts {
                Some(parts) if hexadecimal => Ok(Self::rgb(parts[0], parts[1], parts[2])),
                _ => Err(invalid),
            };
        }
        if let Some(numbers) = text
            .strip_prefix("rgb(")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            let parts: Result<Vec<u8>, _> = numbers.split(',').map(|n| n.trim().parse()).collect();
            if let Ok(parts) = parts
                && let [red, green, blue] = parts[..]
            {
                return Ok(Self::rgb(red, green, blue));
            }
        }
        Err(invalid)
    }
}

impl fmt::Display for Color {
    /// Writes the code of the color, such as `#1A9E9E`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:02X}{:02X}{:02X}", self.red, self.green, self.blue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn reads_every_way_to_write_a_color() {
        let teal = Color::rgb(26, 158, 158);
        for text in [
            "teal",
            " TEAL ",
            "#1A9E9E",
            "#1a9e9e",
            "rgb(26, 158, 158)",
            "RGB(26,158,158)",
        ] {
            assert_eq!(text.parse(), Ok(teal), "{text}");
        }
        assert_eq!(Color::parse("#29F"), Ok(Color::rgb(0x22, 0x99, 0xFF)));
        assert_eq!(Color::parse("black"), Ok(Color::rgb(25, 25, 25)));
    }

    #[test]
    fn refuses_what_is_not_a_color() {
        for text in [
            "",
            "tea",
            "light blue",
            "#",
            "#12345",
            "#1234567",
            "#GG0000",
            "#+1+2+3",
            "123456",
            "rgb(1, 2)",
            "rgb(1, 2, 3, 4)",
            "rgb(256, 0, 0)",
            "rgb(-1, 0, 0)",
            "rgb(1.5, 0, 0)",
            "rgb 1, 2, 3",
        ] {
            assert_eq!(
                Color::parse(text),
                Err(Error::InvalidColor { part: "chosen" }),
                "{text}"
            );
        }
    }

    #[test]
    fn the_names_are_different_colors() {
        for (i, (name, color)) in Color::NAMES.iter().enumerate() {
            assert_eq!(Color::parse(name), Ok(*color));
            assert_eq!(color.to_string().parse(), Ok(*color));
            for (other, other_color) in &Color::NAMES[i + 1..] {
                assert!(name != other && color != other_color, "{name} {other}");
            }
        }
        assert_eq!(Color::DATA.to_string(), "#257DE0");
        assert_eq!(Color::MODEL.to_string(), "#F47230");
    }
}
