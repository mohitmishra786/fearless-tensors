fn tile<const L: usize, const V: usize>() -> [f32; L * V] {
    [0.0; L * V]
}

fn main() {
    tile::<8, 2>();
}
