//! The matrix product in all six orders of its loops, and a cache made of
//! integers that counts what they cost.
#![forbid(unsafe_code)]
// Clippy would replace the loops with an index. Their order is the
// subject here.
#![allow(clippy::needless_range_loop)]

pub mod cache;

/// A function for c += a * b with n x n matrices
pub type Product = fn(usize, &[f32], &[f32], &mut [f32]);

/// All six, named after their loops from the outside to the inside
pub const ORDERS: [(&str, Product); 6] = [
    ("ijp", ijp),
    ("jip", jip),
    ("ipj", ipj),
    ("pij", pij),
    ("jpi", jpi),
    ("pji", pji),
];

// ANCHOR: ijp
#[inline(never)]
pub fn ijp(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..n {
        for j in 0..n {
            for p in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: ijp

// ANCHOR: jip
#[inline(never)]
pub fn jip(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for j in 0..n {
        for i in 0..n {
            for p in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: jip

// ANCHOR: ipj
#[inline(never)]
pub fn ipj(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..n {
        for p in 0..n {
            for j in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: ipj

// ANCHOR: pij
#[inline(never)]
pub fn pij(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for p in 0..n {
        for i in 0..n {
            for j in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: pij

// ANCHOR: jpi
#[inline(never)]
pub fn jpi(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for j in 0..n {
        for p in 0..n {
            for i in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: jpi

// ANCHOR: pji
#[inline(never)]
pub fn pji(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for p in 0..n {
        for j in 0..n {
            for i in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
}
// ANCHOR_END: pji

// ANCHOR: ijp_sum
/// The order ijp again, with the element of `c` in a variable
#[inline(never)]
pub fn ijp_sum(n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = c[i * n + j];
            for p in 0..n {
                sum += a[i * n + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}
// ANCHOR_END: ijp_sum

// ANCHOR: transpose
/// Write the transpose of `a` to `b`. Both have rows of `row` elements,
/// and only the first n x n are used.
#[inline(never)]
pub fn transpose(n: usize, row: usize, a: &[f32], b: &mut [f32]) {
    for i in 0..n {
        for j in 0..n {
            b[j * row + i] = a[i * row + j];
        }
    }
}
// ANCHOR_END: transpose
