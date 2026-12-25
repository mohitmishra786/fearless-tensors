#[cfg_attr(feature = "starter", path = "../exercises/ex4_shrink.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_shrink.rs"
)]
mod answer;

use answer::shrink_list;

const LEFT: &str = "something can still be removed";

#[test]
fn a_seven_before_a_nine() {
    let list = vec![4, 7, 7, 1, 3, 9, 2, 9, 5];
    let fails = |list: &[u32]| {
        let seven = list.iter().position(|&x| x == 7);
        seven.is_some_and(|n| list[n..].contains(&9))
    };
    assert_eq!(shrink_list(list, fails), [7, 9], "{LEFT}");
}

#[test]
fn a_length() {
    let short = shrink_list((0..40).collect(), |list| list.len() >= 12);
    assert_eq!(short.len(), 12, "{LEFT}");
}

/// Two numbers that can only go together with a third one.
#[test]
fn a_second_pass() {
    let fails = |list: &[u32]| {
        list.contains(&1) && (list.contains(&5) || !list.contains(&2))
    };
    assert_eq!(shrink_list(vec![5, 2, 1], fails), [1], "{LEFT}");
}

#[test]
fn everything_fails() {
    assert!(shrink_list(vec![1, 2, 3], |_| true).is_empty());
}
