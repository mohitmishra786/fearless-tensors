//! All ways to add give the same result, up to rounding.

use ch08::*;
use tensor::Cpu;

#[test]
fn whole_numbers() {
    for n in [0, 1, 7, 8, 9, 100] {
        let x: Vec<f32> = (0..n).map(|n| n as f32).collect();
        let u: Vec<u32> = (0..n).collect();
        let sum = u.iter().sum::<u32>();
        assert_eq!(sum_whole(&u), sum);
        let sum = sum as f32;
        for f in [sum_loop, sum_lanes, kahan] {
            assert_eq!(f(&x), sum);
        }
        let square: f32 = x.iter().map(|x| x * x).sum();
        for f in [dot, dot_mul_add] {
            assert_eq!(f(&x, &x), square);
        }
        // Nobody promises the last digits of an algebraic operation.
        let close = |found: f32, exact: f32| {
            assert!((found - exact).abs() <= 1e-4 * exact, "{found}");
        };
        close(sum_algebraic(&x), sum);
        close(dot_algebraic(&x, &x), square);
        if let Some(found) = wide::algebraic(Cpu::detect(), &x, &x) {
            close(found, square);
        }
        for f in [
            wide::plain,
            wide::mul_add,
            wide::arrays::<8>,
            wide::intrinsics::<8>,
            wide::intrinsics::<3>,
            wide::filled::<8>,
        ] {
            let found = f(Cpu::detect(), &x, &x);
            assert!(found.is_none_or(|found| found == square));
        }
    }
}
