//! A cache that stores no data and counts misses.

use std::cell::RefCell;

// ANCHOR: cache
/// The numbers of the lines that are in the cache now
pub struct Cache {
    line: usize,
    ways: usize,
    sets: Vec<Vec<usize>>,
    pub touches: u64,
    pub misses: u64,
}

impl Cache {
    /// All sizes are in bytes.
    pub fn new(size: usize, ways: usize, line: usize) -> Cache {
        let sets = vec![Vec::new(); size / (ways * line)];
        Cache { line, ways, sets, touches: 0, misses: 0 }
    }
    // ANCHOR_END: cache

    // ANCHOR: touch
    /// The program uses the byte at this address.
    pub fn touch(&mut self, address: usize) {
        self.touches += 1;
        let line = address / self.line;
        let count = self.sets.len();
        let set = &mut self.sets[line % count];
        if let Some(place) = set.iter().position(|&l| l == line) {
            set.remove(place); // it goes to the end, as the newest
        } else {
            self.misses += 1;
            if set.len() == self.ways {
                set.remove(0); // the one that was not used for longest
            }
        }
        set.push(line);
    }
    // ANCHOR_END: touch
}

// ANCHOR: simulate
/// The misses of c += a * b in one order of the loops, such as "ijp".
/// The matrices have n x n floats and lie one behind the other.
pub fn simulate(order: &str, n: usize, cache: &mut Cache) {
    let place = |name| order.find(name).expect("i, j and p");
    let (i, j, p) = (place('i'), place('j'), place('p'));
    let matrix = n * n * size_of::<f32>();
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let at = [x, y, z];
                let (i, j, p) = (at[i], at[j], at[p]);
                cache.touch(4 * (i * n + p));
                cache.touch(4 * (p * n + j) + matrix);
                cache.touch(4 * (i * n + j) + 2 * matrix);
            }
        }
    }
}
// ANCHOR_END: simulate

/// Numbers in memory whose every use goes through a cache
pub struct Traced<'a> {
    data: Vec<f32>,
    start: usize,
    cache: &'a RefCell<Cache>,
}

impl<'a> Traced<'a> {
    /// `start` is the address of the first element.
    pub fn new(
        data: Vec<f32>,
        start: usize,
        cache: &'a RefCell<Cache>,
    ) -> Traced<'a> {
        Traced { data, start, cache }
    }

    /// Read one element.
    pub fn get(&self, position: usize) -> f32 {
        self.cache.borrow_mut().touch(self.start + 4 * position);
        self.data[position]
    }

    /// Add to one element.
    pub fn add(&mut self, position: usize, value: f32) {
        self.cache.borrow_mut().touch(self.start + 4 * position);
        self.data[position] += value;
    }

    /// All numbers, without the cache
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}
