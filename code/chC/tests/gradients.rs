//! Three ways to the same gradient
#![forbid(unsafe_code)]

use app_c::tape::{self, Tape};
use app_c::{difference, gradient, numerical, points, start};
use tensor::Tensor;
use tensor::testing::Rng;

#[test]
fn by_hand_and_by_steps() {
    for seed in 0..10 {
        let mut rng = Rng::new(seed);
        let (x, want) = points(20, &mut rng).unwrap();
        let weights = start(5, &mut rng).unwrap();
        let exact = gradient(&weights, &x, &want).unwrap();
        let slopes = numerical(&weights, &x, &want, 0.01).unwrap();
        let error = difference(&slopes, &exact);
        assert!(error < 0.01, "seed {seed}: {error}");
    }
}

// ANCHOR: same
#[test]
fn the_tape_gets_the_same_bits() {
    let mut rng = Rng::new(1);
    let (x, want) = points(20, &mut rng).unwrap();
    let weights = start(5, &mut rng).unwrap();
    let hand = gradient(&weights, &x, &want).unwrap();
    let (_, tape) = tape::gradient(&weights, &x, &want).unwrap();
    for (a, b) in hand.iter().zip(&tape) {
        assert_eq!(a.as_slice(), b.as_slice());
    }
}
// ANCHOR_END: same

/// The loss of a + a against 0 is 4 a^2, and its slope is 8 a.
#[test]
fn a_value_that_is_used_twice() {
    let mut tape = Tape::default();
    let a = tape.given(Tensor::from_slice(&[1, 1], &[3.0]).unwrap());
    let zero = tape.given(Tensor::zeros(&[1, 1]).unwrap());
    let twice = tape.sum(a, a).unwrap();
    let loss = tape.loss(twice, zero).unwrap();
    let d = tape.backward(loss).unwrap();
    assert_eq!(d[0].as_ref().unwrap().as_slice(), [24.0]);
}
