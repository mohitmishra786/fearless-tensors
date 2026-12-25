//! Attention alone does not know the order of the words.
#![forbid(unsafe_code)]

use ch15::look;

// ANCHOR: main
fn main() {
    let (dog, bites, man) = ([1.0, 0.0], [0.5, 2.0], [0.0, 1.5]);
    let first = [dog, bites, man];
    let second = [man, bites, dog];

    println!("dog bites man: {:.3?}", look(bites, &first, &first));
    println!("man bites dog: {:.3?}", look(bites, &second, &second));
}
// ANCHOR_END: main
