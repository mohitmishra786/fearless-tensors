//! Numbers with 8 and 16 bits against slow and simple versions.

use tensor::half::{from_bf16, from_f16, to_bf16, to_f16};
use tensor::testing::Rng;
use tensor::{
    Bytes, Cpu, QuantRow, Quantized, Tensor, TensorError, Way,
};

/// The value of a half by its definition. The powers of two are exact:
/// Miri adds small errors to `powi`, since its precision is not promised.
fn half_value(half: u16) -> f64 {
    let sign = if half >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from(half >> 10 & 31);
    let fraction = f64::from(half & 1023);
    let two_to = |n: i32| (1_u64 << n) as f64;
    sign * match exponent {
        0 => fraction / two_to(24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1024.0 + fraction) * two_to(e) / two_to(25),
    }
}

#[test]
fn every_half_has_its_value() {
    let step = if cfg!(miri) { 97 } else { 1 };
    for half in (0..=u16::MAX).step_by(step) {
        let (found, exact) = (from_f16(half), half_value(half));
        if exact.is_nan() {
            assert!(found.is_nan());
            assert!(from_f16(to_f16(found)).is_nan());
        } else {
            assert_eq!(f64::from(found), exact, "{half:04x}");
            assert_eq!(to_f16(found), half, "{found}");
        }
    }
}

// ANCHOR: middle
/// The number in the middle of two halves becomes the even one, and
/// its neighbours become the closer one.
#[test]
fn halves_are_rounded_to_the_closest() {
    let step = if cfg!(miri) { 97 } else { 1 };
    for half in (0..0x7bff).step_by(step) {
        let next = half + 1;
        let middle = (from_f16(half) + from_f16(next)) / 2.0;
        let even = if half % 2 == 0 { half } else { next };
        assert_eq!(to_f16(middle), even, "{middle}");
        assert_eq!(to_f16(middle.next_down()), half, "{middle}");
        assert_eq!(to_f16(middle.next_up()), next, "{middle}");
        assert_eq!(to_f16(-middle), even | 0x8000, "{middle}");
    }
    assert_eq!(to_f16(65520.0), 0x7c00);
    assert_eq!(to_f16(65519.99), 0x7bff);
}
// ANCHOR_END: middle

#[test]
fn bf16_is_rounded_to_the_closest() {
    let step = if cfg!(miri) { 97 } else { 1 };
    for half in (0..0x7f7f).step_by(step) {
        let next = half + 1;
        let (low, high) = (from_bf16(half), from_bf16(next));
        let middle = low + (high - low) / 2.0;
        let even = if half % 2 == 0 { half } else { next };
        assert_eq!(to_bf16(low), half);
        assert_eq!(to_bf16(middle), even, "{middle}");
        assert_eq!(to_bf16(middle.next_down()), half, "{middle}");
        assert_eq!(to_bf16(middle.next_up()), next, "{middle}");
    }
    assert_eq!(to_bf16(f32::MAX), 0x7f80);
    assert_eq!(to_bf16(f32::NEG_INFINITY), 0xff80);
    assert!(from_bf16(to_bf16(f32::NAN)).is_nan());
}

#[test]
fn halves_in_a_dot_product() {
    let mut rng = Rng::new(5);
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in [0, 1, 31, 32, 33, 100] {
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let halves = x.iter().map(|&x| to_f16(x));
            let halves: Vec<u16> = halves.collect();
            let exact: f64 = halves
                .iter()
                .zip(&y)
                .map(|(&x, &y)| half_value(x) * f64::from(y))
                .sum();
            let found = cpu.dot_halves(&halves, &y, from_f16).unwrap();
            assert!((f64::from(found) - exact).abs() < 1e-5);
        }
    }
    let wrong = Cpu::plain().dot_halves(&[0], &[], from_f16);
    let count = TensorError::Count { expected: 1, found: 0 };
    assert_eq!(wrong, Err(count));
}

// ANCHOR: bound
/// No element is farther away than half a step.
#[test]
fn quantize_keeps_its_bound() {
    let mut rng = Rng::new(6);
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in [1, 2, 7, 31, 32, 33, 300] {
            let factor = 100.0 * rng.unit();
            let x = (0..n).map(|_| factor * rng.unit());
            let x: Vec<f32> = x.collect();
            let mut numbers = vec![0; n];
            let scale = cpu.quantize(&x, &mut numbers).unwrap();
            for (x, n) in x.iter().zip(&numbers) {
                let error = (x - f32::from(*n) * scale).abs();
                assert!(error <= 0.50002 * scale, "{x} {n} {scale}");
            }
            let sizes = numbers.iter().map(|n| n.unsigned_abs());
            assert_eq!(sizes.max(), Some(127));
        }
    }
}
// ANCHOR_END: bound

#[test]
fn quantize_special_numbers() {
    let cpu = Cpu::detect();
    let mut to = [1, 2];
    assert_eq!(cpu.quantize(&[0.0, -0.0], &mut to), Ok(0.0));
    assert_eq!(to, [0, 0]);
    assert!(cpu.quantize(&[1e-45, 0.0], &mut to).is_ok());
    for x in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let wrong = cpu.quantize(&[1.0, x], &mut to);
        assert_eq!(wrong, Err(TensorError::NotFinite));
    }
    let count = TensorError::Count { expected: 1, found: 2 };
    assert_eq!(cpu.quantize(&[1.0], &mut to), Err(count));
    let row = QuantRow::new(&[0, -128], 1.0);
    assert_eq!(row.err(), Some(TensorError::OutOfRange));
}

// ANCHOR: ways
/// All ways give the same integer, and for the largest numbers too.
#[test]
fn all_ways_agree() {
    let mut rng = Rng::new(7);
    let lengths = if cfg!(miri) { 0..70 } else { 0..300 };
    for n in lengths {
        let mut number = |large: bool| {
            let n = rng.below(255) as i32 - 127;
            let n = if large { 127 * (n.signum() | 1) } else { n };
            n as i8
        };
        for large in [false, true] {
            let x: Vec<i8> = (0..n).map(|_| number(large)).collect();
            let y: Vec<i8> = (0..n).map(|_| number(large)).collect();
            let pairs = x.iter().zip(&y);
            let exact: i32 =
                pairs.map(|(&x, &y)| i32::from(x) * i32::from(y)).sum();
            let x = QuantRow::new(&x, 1.0).unwrap();
            let y = QuantRow::new(&y, 1.0).unwrap();
            for bytes in Bytes::all() {
                let (found, way) = (bytes.dot(x, y), bytes.way());
                assert_eq!(found, Ok(exact as f32), "{way:?} {n}");
            }
        }
    }
}
// ANCHOR_END: ways

#[test]
fn long_rows_do_not_overflow() {
    let n = if cfg!(miri) { 100 } else { 300_000 };
    let numbers = vec![-127; n];
    let row = QuantRow::new(&numbers, 0.5).unwrap();
    let exact = (127 * 127 * n as u64) as f32 * 0.25;
    for bytes in Bytes::all() {
        assert_eq!(bytes.dot(row, row), Ok(exact), "{:?}", bytes.way());
    }
    let short = QuantRow::new(&numbers[1..], 0.5).unwrap();
    assert!(Bytes::detect().dot(row, short).is_err());
}

#[test]
fn plain_is_always_there() {
    let first = Bytes::all().next().map(Bytes::way);
    assert_eq!(first, Some(Way::Plain));
}

#[test]
fn matrix_times_vector() {
    let mut rng = Rng::new(8);
    let (rows, columns) = (5, 70);
    let a = rng.tensor(&[rows, columns]).unwrap();
    let x = rng.tensor(&[columns]).unwrap();
    let q = Quantized::new(a.view()).unwrap();
    assert_eq!(q.shape(), [rows, columns]);
    let mut numbers = vec![0; columns];
    let scale =
        Cpu::detect().quantize(x.as_slice(), &mut numbers).unwrap();
    let row = QuantRow::new(&numbers, scale).unwrap();
    let mut y = vec![0.0; rows];
    q.times(row, &mut y).unwrap();
    for (i, y) in y.iter().enumerate() {
        let exact: f32 = (0..columns).map(|j| a[[i, j]] * x[[j]]).sum();
        // Two errors of up to 1/254 in each of the 70 products
        assert!((exact - y).abs() < 70.0 * 2.0 / 254.0, "{exact} {y}");
    }
    assert!(q.times(row, &mut y[1..]).is_err());
    assert!(q.row(rows).is_err());
    assert!(Quantized::new(x.view()).is_err());
    let turned = a.view().transpose(0, 1).unwrap();
    let error = Quantized::new(turned).err();
    assert_eq!(error, Some(TensorError::NotContiguous));
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert!(Quantized::new(empty.view()).is_ok());
}
