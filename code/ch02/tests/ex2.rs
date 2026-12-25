#[cfg_attr(feature = "starter", path = "../exercises/ex2_unsound.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_unsound.rs"
)]
mod answer;

use answer::{ends, even, pair, tail};

#[test]
fn ends_need_two_elements() {
    assert!(ends(&mut []).is_none());
    assert!(ends(&mut [1]).is_none(), "two references to one element");
    let mut data = [1, 2, 3];
    let (a, b) = ends(&mut data).unwrap();
    std::mem::swap(a, b);
    assert_eq!(data, [3, 2, 1]);
}

#[test]
fn a_pair_is_two_elements() {
    let mut data = [1, 2, 3];
    assert!(pair(&mut data, 0, 3).is_none());
    assert!(pair(&mut data, 3, 0).is_none());
    let (a, b) = pair(&mut data, 2, 1).unwrap();
    std::mem::swap(a, b);
    assert_eq!(data, [1, 3, 2]);
    assert!(
        pair(&mut data, 1, 1).is_none(),
        "two references to one element"
    );
}

#[test]
fn even_positions() {
    assert_eq!(even(&[]), Vec::<&i32>::new());
    assert_eq!(even(&[1, 2, 3, 4]), [&1, &3]);
    assert_eq!(even(&[1, 2, 3]), [&1, &3]);
}

#[test]
fn tails() {
    assert_eq!(tail(&mut [1, 2, 3], 1), [2, 3]);
    assert!(tail(&mut [1, 2, 3], 9).is_empty());
}
