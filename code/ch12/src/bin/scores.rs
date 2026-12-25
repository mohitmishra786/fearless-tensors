//! The formula of softmax, for three scores and for larger ones.
use ch12::softmax_naive;

// ANCHOR: main
fn main() {
    for scores in [[1.0, 2.0, 3.0], [88.0, 89.0, 90.0]] {
        let mut chances = scores;
        softmax_naive(&mut chances);
        println!("{scores:?} -> {chances:.3?}");
    }
}
// ANCHOR_END: main
