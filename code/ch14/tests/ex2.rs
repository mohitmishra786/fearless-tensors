#[cfg_attr(feature = "starter", path = "../exercises/ex2_overlap.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_overlap.rs"
)]
mod answer;

use answer::overlap;
use tensor::testing::Rng;

#[test]
fn finds_every_overlap() {
    let list = [(0, 100), (10, 20), (30, 40)];
    assert!(overlap(&list), "nobody noticed {list:?}");
    let list = [(8, 16), (20, 30), (0, 9)];
    assert!(overlap(&list), "nobody noticed {list:?}");
}

#[test]
fn leaves_the_others_alone() {
    assert!(!overlap(&[]));
    assert!(!overlap(&[(8, 16), (0, 8)]));
    assert!(!overlap(&[(0, 8), (4, 4), (8, 8)]));
}

#[test]
fn agrees_with_all_pairs() {
    let mut rng = Rng::new(6);
    for _ in 0..2000 {
        let list: Vec<_> = (0..rng.below(5))
            .map(|_| {
                let start = rng.below(20);
                (start, start + rng.below(6))
            })
            .collect();
        let shares = |a: (usize, usize), b: (usize, usize)| {
            a.0.max(b.0) < a.1.min(b.1)
        };
        let any = (0..list.len())
            .any(|i| (0..i).any(|j| shares(list[i], list[j])));
        assert_eq!(overlap(&list), any, "nobody noticed {list:?}");
    }
}
