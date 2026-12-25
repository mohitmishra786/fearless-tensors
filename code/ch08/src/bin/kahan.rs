//! A careful sum, and what is left of it with algebraic operations.
#![forbid(unsafe_code)]

use ch08::{kahan, kahan_algebraic, sum_loop};

fn main() {
    // One large number, and many that are too small for it.
    let mut x = vec![1.0_f32; 1_000_001];
    x[0] = 1.0e8;
    println!("expected     101000000");
    println!("one sum      {}", sum_loop(&x));
    println!("kahan        {}", kahan(&x));
    let name = "algebraic";
    println!("{name}    {}", kahan_algebraic(&x));
}
