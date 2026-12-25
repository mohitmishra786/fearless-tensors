//! A dot product of 8-bit numbers that is right until it is not.
#![forbid(unsafe_code)]

use ch13::dot_by_pairs;

// ANCHOR: main
fn main() {
    println!("  x    y   exact sum   sum by pairs");
    for x in [100, 129, 130, 200, 255] {
        let y = 127;
        let exact = 32 * i32::from(x) * i32::from(y);
        let found = dot_by_pairs(&[x; 32], &[y; 32]);
        println!("{x:3}  {y:3}  {exact:10}  {found:13}");
    }
}
// ANCHOR_END: main
