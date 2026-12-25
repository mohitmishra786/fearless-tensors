//! The numbers that one layer of two models needs for a new word.
#![forbid(unsafe_code)]

// ANCHOR: main
fn main() {
    // dim, hidden, layers, positions. All heads have their own keys.
    let small = [288, 768, 6, 256];
    let large = [4096, 11008, 32, 4096];
    println!("                      15M          7B");
    let line = |name, f: fn([usize; 4]) -> usize| {
        println!("{name:14} {:10}  {:10}", f(small), f(large));
    };
    line("attention", |[dim, ..]| 4 * dim * dim);
    line("hidden part", |[dim, hidden, ..]| 3 * dim * hidden);
    line("keys, all", |[dim, _, _, words]| words * dim);
    line("cache, MiB", |[dim, _, layers, words]| {
        (2 * layers * words * dim * 4) >> 20
    });
}
// ANCHOR_END: main
