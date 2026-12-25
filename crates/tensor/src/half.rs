//! Numbers with 16 bits, to store and not to calculate.
#![forbid(unsafe_code)]

use crate::{Cpu, TensorError};

// ANCHOR: from_f16
/// The value of an IEEE half: 1 bit for the sign, 5 for the exponent
/// and 10 for the fraction. Every one of them is an `f32`, too.
#[inline(always)]
pub fn from_f16(half: u16) -> f32 {
    const UP_112: f32 = f32::from_bits((127 + 112) << 23); // 2^112
    let sign = u32::from(half & 0x8000) << 16;
    let size = u32::from(half & 0x7fff) << 13;
    let bits = if size < 0x0f80_0000 {
        (f32::from_bits(size) * UP_112).to_bits()
    } else {
        size | 0x7f80_0000 // infinity or NaN
    };
    f32::from_bits(sign | bits)
}
// ANCHOR_END: from_f16

// ANCHOR: to_f16
/// The closest IEEE half. In the middle between two, the even one.
#[inline(always)]
pub fn to_f16(x: f32) -> u16 {
    let sign = (x.to_bits() >> 16) & 0x8000;
    let size = x.abs().to_bits();
    let half = if size > 0x7f80_0000 {
        0x7e00 // NaN
    } else if x.abs() >= 65520.0 {
        0x7c00 // infinity
    } else if x.abs() < f32::from_bits((127 - 14) << 23) {
        // Below 2^-14 the steps have one size, 2^-24. So do the steps
        // of an f32 between 0.5 and 1.
        (x.abs() + 0.5).to_bits() - 0.5_f32.to_bits()
    } else {
        let size = size - (112 << 23);
        (size + 0x0fff + ((size >> 13) & 1)) >> 13
    };
    (sign | half) as u16
}
// ANCHOR_END: to_f16

// ANCHOR: bf16
/// The value of a `bf16`, which is the upper half of an `f32`.
#[inline(always)]
pub fn from_bf16(half: u16) -> f32 {
    f32::from_bits(u32::from(half) << 16)
}

/// The closest `bf16`. In the middle between two, the even one.
#[inline(always)]
pub fn to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
// ANCHOR_END: bf16

impl Cpu {
    // ANCHOR: dot
    /// The sum of all `value(x[i]) * y[i]`. Nothing is stored.
    pub fn dot_halves(
        self,
        x: &[u16],
        y: &[f32],
        value: impl Fn(u16) -> f32,
    ) -> Result<f32, TensorError> {
        let (expected, found) = (x.len(), y.len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        Ok(self.run(
            #[inline(always)]
            || {
                let (x, x_rest) = x.as_chunks::<8>();
                let (y, y_rest) = y.as_chunks::<8>();
                let mut sums = [[0.0; 8]; 4];
                for (x, y) in x.chunks(4).zip(y.chunks(4)) {
                    for ((sum, x), y) in sums.iter_mut().zip(x).zip(y) {
                        for i in 0..8 {
                            sum[i] += value(x[i]) * y[i];
                        }
                    }
                }
                let rest = x_rest.iter().zip(y_rest);
                let rest = rest.map(|(&x, y)| value(x) * y);
                sums.into_iter().flatten().chain(rest).sum()
            },
        ))
    }
    // ANCHOR_END: dot
}
