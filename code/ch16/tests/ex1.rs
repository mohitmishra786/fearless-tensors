#[cfg_attr(feature = "starter", path = "../exercises/ex1_top_p.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex1_top_p.rs"
)]
mod answer;

use answer::top_p;
use ch16::coin;
use tensor::testing::Rng;

const SHARES: [f32; 5] = [0.05, 0.5, 0.02, 0.3, 0.13];

fn count(p: f32) -> [usize; 5] {
    let mut rng = Rng::new(16);
    let mut count = [0; 5];
    for _ in 0..10_000 {
        count[top_p(&SHARES, p, coin(&mut rng))] += 1;
    }
    count
}

#[test]
fn only_the_best() {
    // 0.5 + 0.3 is more than 0.7, so two tokens are left.
    let found = count(0.7);
    for token in [0, 2, 4] {
        assert_eq!(found[token], 0, "token {token} has no chance");
    }
    // Their shares are 0.5 / 0.8 and 0.3 / 0.8.
    assert!(found[1].abs_diff(6250) < 200, "{found:?}");
}

#[test]
fn the_ends() {
    assert_eq!(count(0.1), [0, 10_000, 0, 0, 0], "one has to be left");
    let all = count(1.0);
    for (found, share) in all.iter().zip(SHARES) {
        let wanted = (10_000.0 * share) as usize;
        assert!(found.abs_diff(wanted) < 200, "{all:?}");
    }
}

/// With a fixed seed the choice is the same on every machine.
#[test]
fn a_fixed_seed() {
    let run = |seed| -> Vec<usize> {
        let mut rng = Rng::new(seed);
        let one = |_| top_p(&SHARES, 0.9, coin(&mut rng));
        (0..20).map(one).collect()
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}
