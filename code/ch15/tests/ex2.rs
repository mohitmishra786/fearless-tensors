#[cfg_attr(feature = "starter", path = "../exercises/ex2_mask.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_mask.rs")]
mod answer;

use answer::collect;
use tensor::{Tensor, testing::Rng};

/// Change the words from `n` on. The words before them must not notice.
#[test]
fn the_past_stays() {
    let mut rng = Rng::new(3);
    let scores = rng.tensor(&[6, 6]).unwrap();
    let values: Vec<f32> = (0..6).map(|_| rng.unit()).collect();
    let run = |values: &[f32]| {
        let copy = Tensor::from_slice(&[6, 6], scores.as_slice());
        let mut copy = copy.unwrap();
        collect(&mut copy, values).unwrap()
    };
    let before = run(&values);
    assert_eq!(before[0], values[0], "word 0 sees the future");
    for n in 1..6 {
        let mut other = values.clone();
        other[n..].fill(9.0);
        let after = run(&other);
        for i in 0..n {
            assert_eq!(before[i], after[i], "word {i} sees the future");
        }
        assert_ne!(before[n], after[n], "word {n} does not see itself");
    }
}
