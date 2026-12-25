#[cfg_attr(feature = "starter", path = "../exercises/ex4_window.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_window.rs"
)]
mod answer;

use answer::fit;

#[test]
fn a_short_prompt_stays() {
    assert_eq!(fit(&[1, 5, 6], 8, 6), Some(vec![1, 5, 6]));
    assert_eq!(fit(&[1], 8, 8), Some(vec![1]));
}

#[test]
fn a_long_prompt_loses_its_middle() {
    let prompt: Vec<usize> = (1..=20).collect();
    let found = fit(&prompt, 8, 4);
    let wanted = Some(vec![1, 17, 18, 19, 20]);
    assert_eq!(found, wanted, "the wrong tokens");
}

#[test]
fn no_room() {
    let prompt: Vec<usize> = (1..=20).collect();
    assert_eq!(fit(&prompt, 8, 8), None);
    assert_eq!(fit(&prompt, 8, 9), None);
    assert_eq!(fit(&prompt, 8, 100), None);
}
