#[cfg_attr(feature = "starter", path = "../exercises/ex2_merge.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex2_merge.rs"
)]
mod answer;

use answer::join;

const VOCABULARY: [(&str, f32); 6] = [
    ("lo", -5.0),
    ("ow", -3.0),
    ("er", -1.0),
    ("wer", -2.5),
    ("low", -6.0),
    ("ee", -2.0),
];

fn check(text: &str, wanted: &[&str]) {
    let found = join(text, &VOCABULARY);
    assert_eq!(found, wanted, "the wrong pieces");
}

#[test]
fn nothing_to_join() {
    check("", &[]);
    check("x", &["x"]);
    check("xyz", &["x", "y", "z"]);
}

#[test]
fn the_best_pair_first() {
    // First "er", then "wer" is better than "lo".
    check("lower", &["lo", "wer"]);
    // "ow" before "lo", and then "low"
    check("low", &["low"]);
}

#[test]
fn the_first_of_equal_pairs() {
    check("eee", &["ee", "e"]);
}
