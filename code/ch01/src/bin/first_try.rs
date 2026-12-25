//! A matrix that knows only its width, and what goes wrong.
#![forbid(unsafe_code)]

// ANCHOR: type
/// A matrix, or a part of one: numbers and the length of a row.
struct Table<'a> {
    data: &'a [f32],
    columns: usize,
}

impl Table<'_> {
    fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.columns + j]
    }
}
// ANCHOR_END: type

fn main() {
    // ANCHOR: use
    let prices: Vec<f32> = (10..22).map(|n| n as f32).collect();
    let all = Table { data: &prices, columns: 4 };
    println!("{} {}", all.get(1, 1), all.get(1, 2));
    println!("{} {}", all.get(2, 1), all.get(2, 2));

    // the same four numbers as a table of two columns
    let part = Table { data: &prices[5..], columns: 2 };
    println!("{} {}", part.get(0, 0), part.get(0, 1));
    println!("{} {}", part.get(1, 0), part.get(1, 1));
    // ANCHOR_END: use
}
