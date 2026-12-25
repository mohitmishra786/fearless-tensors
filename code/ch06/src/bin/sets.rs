//! Walk down 16 columns of 128 rows, for several lengths of a row.
#![forbid(unsafe_code)]

use ch06::cache::Cache;

// ANCHOR: main
fn main() {
    println!("row, floats   misses per element");
    for row in [1000, 1008, 1016, 1024, 1032, 1040, 1536, 2048] {
        let mut cache = Cache::new(32 * 1024, 8, 64);
        for j in 0..16 {
            for i in 0..128 {
                cache.touch(4 * (i * row + j));
            }
        }
        let each = cache.misses as f64 / cache.touches as f64;
        println!("{row:11}   {each:18.4}");
    }
}
// ANCHOR_END: main
