//! The largest error of each exponential function. Ours is checked with
//! every `f32` from -104 to 88.72, the others with every 16th.
#![forbid(unsafe_code)]

use ch12::{exp_fused, reduce, taylor, ulps};
use std::sync::Mutex;
use std::thread::available_parallelism;
use tensor::{Pool, functions};

/// The numbers that are checked by one thread at a time
const PART: u32 = 1 << 20;

fn main() {
    println!("version,numbers,max_ulps,at");
    let threads = available_parallelism().map_or(1, usize::from);
    let pool = Pool::new(threads);
    check(&pool, "ours", 1, functions::exp);
    check(&pool, "with mul_add", 16, exp_fused);
    check(&pool, "standard library", 16, f32::exp);
    check(&pool, "3 terms", 16, by_taylor::<3>);
    check(&pool, "4 terms", 16, by_taylor::<4>);
    check(&pool, "5 terms", 16, by_taylor::<5>);
    check(&pool, "6 terms", 16, by_taylor::<6>);
    check(&pool, "7 terms", 16, by_taylor::<7>);
    check(&pool, "8 terms", 16, by_taylor::<8>);
}

/// Only for results that are not close to 0 or to infinity
fn by_taylor<const D: usize>(x: f32) -> f32 {
    if !(-87.0..88.0).contains(&x) {
        return x.exp();
    }
    let (n, r) = reduce(x);
    taylor::<D>(r) * f32::from_bits(((n + 127) as u32) << 23)
}

// ANCHOR: check
fn check(pool: &Pool, name: &str, step: u32, f: fn(f32) -> f32) {
    // The bits of a positive f32 count up with its size.
    let parts = [(1.0, 88.72_f32), (-1.0, 104.0)];
    let parts = parts.into_iter().flat_map(|(sign, last)| {
        let first = (0..=last.to_bits()).step_by(PART as usize);
        first.map(move |bits| (sign, bits, last.to_bits()))
    });
    let worst = Mutex::new((0.0, 0.0, 0_u64));
    let work = |_, (sign, first, last): (f32, u32, u32)| {
        let (mut max, mut at, mut count) = (0.0, 0.0, 0);
        let end = last.min(first + PART - 1);
        for bits in (first..=end).step_by(step as usize) {
            let x = sign * f32::from_bits(bits);
            let error = ulps(f(x), f64::from(x).exp());
            count += 1;
            if error > max {
                (max, at) = (error, x);
            }
        }
        let mut worst = worst.lock().unwrap();
        worst.2 += count;
        if max > worst.0 {
            (worst.0, worst.1) = (max, at);
        }
        Ok::<_, ()>(())
    };
    pool.each(parts, work).unwrap();
    let (max, at, count) = worst.into_inner().unwrap();
    println!("{name},{count},{max:.4},{at:?}");
}
// ANCHOR_END: check
