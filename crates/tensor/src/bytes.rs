//! Dot products of 8-bit integers.
#![allow(unsafe_code)]

use crate::{QuantRow, TensorError};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[non_exhaustive]
// ANCHOR: way
/// How a processor multiplies 8-bit integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// As the compiler does it for every processor
    Plain,
    /// As the compiler does it for AVX2
    Avx2,
    /// Pairs with 16 bits for each sum
    Pairs,
    /// AVX-VNNI: groups of four with 32 bits for each sum
    AvxVnni,
    /// The same instruction from AVX-512
    Avx512Vnni,
    /// The instruction `sdot` of Arm64
    DotProd,
}

/// Proof that this processor can go this way
#[derive(Clone, Copy, Debug)]
pub struct Bytes {
    way: Way,
}
// ANCHOR_END: way

impl Bytes {
    // ANCHOR: all
    /// All ways that this processor can go, the best one last
    pub fn all() -> impl Iterator<Item = Bytes> {
        use Way::*;
        let ways = [Plain, Avx2, Pairs, Avx512Vnni, AvxVnni, DotProd];
        ways.into_iter()
            .filter(|&way| available(way))
            .map(|way| Bytes { way })
    }
    // ANCHOR_END: all

    /// The best way for this processor
    pub fn detect() -> Bytes {
        Bytes::all().last().unwrap_or(Bytes { way: Way::Plain })
    }

    /// Which way it is
    pub fn way(self) -> Way {
        self.way
    }

    // ANCHOR: dot
    /// The sum of all products of two rows.
    pub fn dot(
        self,
        x: QuantRow<'_>,
        y: QuantRow<'_>,
    ) -> Result<f32, TensorError> {
        let (expected, found) = (x.numbers().len(), y.numbers().len());
        if expected != found {
            return Err(TensorError::Count { expected, found });
        }
        // 2^16 products of at most 127 * 127 fit into an i32.
        let x_parts = x.numbers().chunks(1 << 16);
        let parts = x_parts.zip(y.numbers().chunks(1 << 16));
        let sum: i64 =
            parts.map(|(x, y)| i64::from(self.sum(x, y))).sum();
        Ok(sum as f32 * (x.scale() * y.scale()))
    }
    // ANCHOR_END: dot

    // ANCHOR: sum
    /// The sum for equal lengths up to 2^16, without a -128
    fn sum(self, x: &[i8], y: &[i8]) -> i32 {
        match self.way {
            // SAFETY: only `all` makes a value of this type, and it has
            // asked the processor for the features of this way.
            #[cfg(target_arch = "x86_64")]
            Way::Avx2 => unsafe { sum_avx2(x, y) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Way::Pairs => unsafe { sum_pairs(x, y) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Way::AvxVnni => unsafe { sum_avx_vnni(x, y) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Way::Avx512Vnni => unsafe { sum_avx512_vnni(x, y) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Way::DotProd => unsafe { sum_dotprod(x, y) },
            _ => sum(x, y),
        }
    }
    // ANCHOR_END: sum
}

// ANCHOR: available
#[cfg(target_arch = "x86_64")]
fn available(way: Way) -> bool {
    let avx2 = is_x86_feature_detected!("avx2");
    match way {
        Way::Plain => true,
        Way::Avx2 | Way::Pairs => avx2,
        Way::AvxVnni => avx2 && is_x86_feature_detected!("avxvnni"),
        Way::Avx512Vnni => {
            avx2 && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vl")
        }
        Way::DotProd => false,
    }
}
// ANCHOR_END: available

#[cfg(target_arch = "aarch64")]
fn available(way: Way) -> bool {
    match way {
        Way::Plain => true,
        Way::DotProd => {
            std::arch::is_aarch64_feature_detected!("dotprod")
        }
        _ => false,
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn available(way: Way) -> bool {
    way == Way::Plain
}

// ANCHOR: plain
/// The sum in safe Rust. Integers have no rounding, so the compiler may
/// choose the order.
#[inline(always)]
fn sum(x: &[i8], y: &[i8]) -> i32 {
    let pairs = x.iter().zip(y);
    pairs.map(|(&x, &y)| i32::from(x) * i32::from(y)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_avx2(x: &[i8], y: &[i8]) -> i32 {
    sum(x, y)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn sum_dotprod(x: &[i8], y: &[i8]) -> i32 {
    sum(x, y)
}
// ANCHOR_END: plain

// ANCHOR: load
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn load(x: &[i8; 32]) -> __m256i {
    // SAFETY: the array has the 32 bytes that are read.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

/// The sum of the 8 lanes
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn total(x: __m256i) -> i32 {
    let mut lanes = [0_i32; 8];
    // SAFETY: the array has room for 32 bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), x) };
    lanes.iter().sum()
}
// ANCHOR_END: load

// ANCHOR: pairs
/// sum + x * y, by pairs. For numbers from -127 to 127 the largest sum
/// of a pair is 32258, and an i16 can hold it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn add_pairs(sum: __m256i, x: __m256i, y: __m256i) -> __m256i {
    let size = _mm256_sign_epi8(x, x); // without the sign of x
    let y = _mm256_sign_epi8(y, x); // with it
    let pairs = _mm256_maddubs_epi16(size, y);
    let fours = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    _mm256_add_epi32(sum, fours)
}
// ANCHOR_END: pairs

// ANCHOR: vnni
/// The same with one instruction for the last three
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
fn add_avx_vnni(sum: __m256i, x: __m256i, y: __m256i) -> __m256i {
    let size = _mm256_sign_epi8(x, x);
    _mm256_dpbusd_avx_epi32(sum, size, _mm256_sign_epi8(y, x))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512vnni,avx512vl")]
fn add_avx512_vnni(sum: __m256i, x: __m256i, y: __m256i) -> __m256i {
    let size = _mm256_sign_epi8(x, x);
    _mm256_dpbusd_epi32(sum, size, _mm256_sign_epi8(y, x))
}
// ANCHOR_END: vnni

// ANCHOR: sum_with
/// A loop with four sums around one of the functions above
#[cfg(target_arch = "x86_64")]
macro_rules! sum_with {
    ($name:ident, $add:ident, $features:literal) => {
        #[target_feature(enable = $features)]
        fn $name(x: &[i8], y: &[i8]) -> i32 {
            let (x, x_rest) = x.as_chunks::<32>();
            let (y, y_rest) = y.as_chunks::<32>();
            let mut sums = [_mm256_setzero_si256(); 4];
            for (x, y) in x.chunks(4).zip(y.chunks(4)) {
                for (sum, (x, y)) in
                    sums.iter_mut().zip(x.iter().zip(y))
                {
                    *sum = $add(*sum, load(x), load(y));
                }
            }
            let mut all = sum(x_rest, y_rest);
            for sum in sums {
                all += total(sum);
            }
            all
        }
    };
}

#[cfg(target_arch = "x86_64")]
sum_with!(sum_pairs, add_pairs, "avx2");
#[cfg(target_arch = "x86_64")]
sum_with!(sum_avx_vnni, add_avx_vnni, "avx2,avxvnni");
#[cfg(target_arch = "x86_64")]
sum_with!(sum_avx512_vnni, add_avx512_vnni, "avx2,avx512vnni,avx512vl");
// ANCHOR_END: sum_with
