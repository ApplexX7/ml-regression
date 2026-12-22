//! Calculations on long lists of numbers, written so that the processor can work on
//! several numbers at once.

const LANES: usize = 8;

/// The sum of `a[i] * b[i]`.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; LANES];
    let (a_groups, a_rest) = a.as_chunks::<LANES>();
    let (b_groups, b_rest) = b.as_chunks::<LANES>();
    for (a, b) in a_groups.iter().zip(b_groups) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

/// Replaces each `z` by `1 / (1 + e^-z)`.
pub(crate) fn sigmoid_all(values: &mut [f64]) {
    for value in values {
        *value = 1.0 / (1.0 + exp(-*value));
    }
}

/// Replaces each `x` by `e^x`.
pub(crate) fn exp_all(values: &mut [f64]) {
    for value in values {
        *value = exp(*value);
    }
}

/// `1 / n!` for n from 13 to 0.
const EXP_FACTORS: [f64; 14] = {
    let mut factors = [1.0; 14];
    let mut n = 1;
    while n < 14 {
        // factors[13 - n] is 1 / n!
        factors[13 - n] = factors[14 - n] / n as f64;
        n += 1;
    }
    factors
};

/// `e^x`, with about 15 correct digits. Below -700 and above 700, it answers like
/// for these limits.
///
/// Unlike `f64::exp`, it has no branches and calls nothing, so the compiler can
/// calculate several at once.
#[inline(always)]
fn exp(x: f64) -> f64 {
    // x = n * ln(2) + rest, so e^x = 2^n * e^rest, and the rest is below 0.35.
    // ln(2) is in two parts, to keep the rest exact.
    const LN2_HIGH: f64 = 0.693_147_180_369_123_8;
    const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    // Adding this rounds to a whole number, and leaves it in the lowest bits.
    const ROUND: f64 = 6_755_399_441_055_744.0;

    let x = x.clamp(-700.0, 700.0);
    let shifted = x * std::f64::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let rest = x - n * LN2_HIGH - n * LN2_LOW;

    // 1 + rest + rest^2 / 2! + rest^3 / 3! + ...
    let mut sum = 0.0;
    for factor in EXP_FACTORS {
        sum = sum * rest + factor;
    }

    // Writes n as the exponent of a number, which gives 2^n.
    sum * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_like_the_one_of_rust() {
        for i in -70_000..=70_000 {
            let x = f64::from(i) / 100.0 + 0.000_123;
            let x = x.clamp(-700.0, 700.0);
            let error = (exp(x) / x.exp() - 1.0).abs();
            assert!(error < 1e-15, "{x}: {error}");
        }
        assert_eq!(exp(0.0), 1.0);
        assert!(exp(f64::NAN).is_nan());
    }

    #[test]
    fn sigmoid_stays_between_0_and_1() {
        let mut values = [f64::NEG_INFINITY, -800.0, 0.0, 800.0, f64::INFINITY];
        sigmoid_all(&mut values);
        assert!(values[0] < 1e-300 && values[1] < 1e-300);
        assert_eq!(values[2..], [0.5, 1.0, 1.0]);
    }

    #[test]
    fn dot_uses_every_number() {
        for len in [0, 1, 7, 8, 9, 16, 35] {
            let a: Vec<f64> = (0..len).map(f64::from).collect();
            let b: Vec<f64> = a.iter().map(|v| v + 1.0).collect();
            let expected: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
            assert_eq!(dot(&a, &b), expected, "{len}");
        }
    }
}
