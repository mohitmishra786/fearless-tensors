// ANCHOR: main
// Version 1 was: fn pool(threads: usize)
fn pool(threads: impl Into<usize>) {
    println!("{} threads", threads.into());
}

fn main() {
    pool(4);
}
// ANCHOR_END: main
