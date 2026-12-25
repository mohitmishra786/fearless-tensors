//! Misses for each step of the product, counted by the small cache.
#![forbid(unsafe_code)]

use ch06::ORDERS;
use ch06::cache::{Cache, simulate};

fn main() {
    println!("order     n = 32   n = 256   n = 272");
    for (name, _) in ORDERS {
        print!("{name}   ");
        for n in [32, 256, 272_usize] {
            let mut cache = Cache::new(32 * 1024, 8, 64);
            simulate(name, n, &mut cache);
            let steps = n.pow(3) as f64;
            print!("{:10.4}", cache.misses as f64 / steps);
        }
        println!();
    }
}
