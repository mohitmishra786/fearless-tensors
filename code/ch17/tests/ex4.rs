#[cfg_attr(feature = "starter", path = "../exercises/ex4_bytes.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_bytes.rs"
)]
mod answer;

use answer::in_elements;

#[test]
fn whole_elements() {
    assert_eq!(in_elements(&[12, 4], 4), Some(vec![3, 1]));
    assert_eq!(in_elements(&[-12, 0, 4], 4), Some(vec![-3, 0, 1]));
    assert_eq!(in_elements(&[], 4), Some(vec![]));
}

#[test]
fn parts_of_elements() {
    let message = "no whole number of elements";
    assert_eq!(in_elements(&[6], 4), None, "{message}");
    assert_eq!(in_elements(&[16, -2], 4), None, "{message}");
}

#[test]
fn strange_sizes() {
    assert_eq!(in_elements(&[4], usize::MAX), None);
    assert_eq!(in_elements(&[4], 0), None);
}
