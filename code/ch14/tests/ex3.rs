#[cfg_attr(feature = "starter", path = "../exercises/ex3_digits.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex3_digits.rs"
)]
mod answer;

use answer::number;

#[test]
fn numbers() {
    let largest = usize::MAX.to_string();
    for text in ["0", "7", "0042", "1048576", &largest] {
        assert_eq!(number(text), text.parse().ok());
    }
}

#[test]
fn no_numbers() {
    let largest = usize::MAX as u128;
    for more in [1, 2, 10, 9 * largest, 10 * largest] {
        let text = (largest + more).to_string();
        let found = number(&text);
        assert_eq!(found, None, "{text} became {found:?}");
    }
    for text in ["", "-1", "+1", "1e3", " 1"] {
        assert_eq!(number(text), None, "{text:?}");
    }
}
