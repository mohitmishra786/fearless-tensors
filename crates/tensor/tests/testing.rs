//! The tools for tests need tests too.

use std::panic::catch_unwind;
use tensor::testing::{Reference, Rng, check_shapes, gamma, shrink};

#[test]
fn the_generator_gives_known_numbers() {
    // fixed here, so that no change of the generator goes unnoticed
    let mut rng = Rng::new(1_234_567);
    let first = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
    assert_eq!(
        first,
        [6457827717110365317, 3203168211198807973, 9817491932198370423]
    );
}

#[test]
fn numbers_stay_in_their_range() {
    let mut rng = Rng::new(3);
    let mut seen = [0; 7];
    for _ in 0..1000 {
        seen[rng.below(7)] += 1;
        let x = rng.unit();
        assert!((-1.0..=1.0).contains(&x));
    }
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    assert_eq!(rng.below(1), 0);
}

#[test]
fn a_bound_for_every_order() {
    let count = if cfg!(miri) { 3 } else { 100 };
    for seed in 0..count {
        let mut rng = Rng::new(seed);
        let n = rng.below(300);
        let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let mut exact = Reference::default();
        x.iter().for_each(|&x| exact.add(x, x));
        let up = x.iter().fold(0.0, |s, x| s + x * x);
        let down = x.iter().rev().fold(0.0, |s, x| s + x * x);
        let fused = x.iter().fold(0.0, |s, x| x.mul_add(*x, s));
        for result in [up, down, fused] {
            assert!(exact.accepts(result).is_some(), "seed {seed}");
        }
    }
}

#[test]
fn wrong_results_are_refused() {
    let mut exact = Reference::default();
    exact.add(3.0, 4.0);
    exact.add(-1.0, 12.0);
    assert_eq!(exact.sum, 0.0);
    assert_eq!(exact.accepts(0.0), Some(0.0));
    assert!(exact.accepts(1e-6).is_some());
    assert!(exact.accepts(1e-5).is_none());
    assert!(exact.accepts(f32::NAN).is_none());
    assert!(exact.accepts(f32::INFINITY).is_none());
    let nothing = Reference::default();
    assert_eq!(nothing.accepts(0.0), Some(0.0));
    assert!(nothing.accepts(1e-30).is_none());
}

#[test]
fn very_small_products() {
    let mut exact = Reference::default();
    let tiny = 1.1e-23_f32; // the square needs more digits than there are
    for _ in 0..3 {
        exact.add(tiny, tiny);
    }
    let result = tiny * tiny + tiny * tiny + tiny * tiny;
    assert!(f64::from(result) != exact.sum);
    assert!(exact.accepts(result).is_some());
}

#[test]
fn gamma_is_a_little_more_than_n_times_u() {
    let u = 2.0_f64.powi(-24);
    assert!(gamma(1) >= u && gamma(1) < 1.000001 * u);
    assert!(gamma(1000) > 1000.0 * u && gamma(1000) < 1001.0 * u);
}

#[test]
fn a_smaller_case_is_a_border() {
    let small = shrink([37, 51, 22], |[_, k, _]| k > 8);
    assert_eq!(small, [0, 9, 0]);
    let small = shrink([40, 40], |[a, b]| a * b >= 100);
    assert!(small[0] * small[1] >= 100);
    assert!((small[0] - 1) * small[1] < 100);
    assert!(small[0] * (small[1] - 1) < 100);
}

#[test]
fn a_failure_says_how_to_repeat_it() {
    let failure = catch_unwind(|| {
        check_shapes(5, 50, 20, |[a, b], _| {
            assert!(a < 15, "a panic is a failure too");
            if b > 7 { Err(format!("b = {b}")) } else { Ok(()) }
        });
    });
    let message = *failure.unwrap_err().downcast::<String>().unwrap();
    assert!(message.starts_with("seed "), "{message}");
    assert!(
        message.contains("[0, 8] fail: b = 8")
            || message.contains("[15, 0] fail: it panicked"),
        "{message}"
    );
}
