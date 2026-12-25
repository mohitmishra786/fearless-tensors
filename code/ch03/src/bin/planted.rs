//! Ten bugs. Each one ends without a visible problem in a release build,
//! and some of them print a wrong number. Usage: planted NUMBER

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::{ptr, slice, thread};

/// The next row of a table of 3 x 4 numbers, in place of its own row.
fn wrong_row() {
    let table: Vec<u32> = (0..12).collect();
    let row = black_box(1);
    println!("{:?}", &table[(row + 1) * 4..][..4]);
}

fn overflow() {
    let count = black_box(1_usize << 63) * black_box(2);
    println!("{count} elements");
}

// ANCHOR: past_end
fn past_end() {
    let row = black_box(vec![1_u32; 6]);
    let mut sum = 0;
    for i in 0..=black_box(6) {
        // SAFETY: not given. The last i is outside.
        sum += u64::from(unsafe { *row.get_unchecked(i) });
    }
    println!("{}", sum > 5);
}
// ANCHOR_END: past_end

// ANCHOR: past_row
fn past_row() {
    let mut table = vec![0_u32; 12];
    let row = table[4..8].as_mut_ptr();
    for i in 0..=black_box(4) {
        // SAFETY: not given. The last write is in the next row.
        unsafe { *row.add(i) = 1 };
    }
    println!("{table:?}");
}
// ANCHOR_END: past_row

fn after_free() {
    let table = vec![7_u32; 12];
    let first = table.as_ptr();
    drop(table);
    // SAFETY: not given. The buffer is gone.
    let seen = unsafe { ptr::read_volatile(first) };
    black_box(seen);
    println!("read one number");
}

// ANCHOR: never_written
fn never_written() {
    let mut row = [MaybeUninit::<u32>::uninit(); 4];
    for x in &mut row[..3] {
        x.write(1);
    }
    // SAFETY: not given. The last element was never written.
    let last = unsafe { black_box(row)[3].assume_init() };
    black_box(last);
    println!("read one number");
}
// ANCHOR_END: never_written

fn not_aligned() {
    let bytes: Vec<u8> = (0..16).collect();
    // SAFETY: not given. One of these addresses is no multiple of 4.
    let x = unsafe { *black_box(bytes.as_ptr().add(1)).cast::<u32>() };
    println!("{x:#x}");
}

fn two_owners() {
    let mut table = vec![0_u32; 12];
    let (start, len) = (table.as_mut_ptr(), table.len());
    // SAFETY: not given. The slices overlap from position 1 on.
    let (a, b) = unsafe {
        (
            slice::from_raw_parts_mut(start, len),
            slice::from_raw_parts_mut(start.add(1), len - 1),
        )
    };
    a[0] = 1;
    b[0] = 2;
    println!("{table:?}");
}

struct Pointer(*mut u32);
// SAFETY: not given. Two threads use the pointer at the same time.
unsafe impl Send for Pointer {}

// ANCHOR: race
fn race() {
    let mut count = 0_u32;
    let start = &raw mut count;
    thread::scope(|s| {
        for _ in 0..2 {
            let mine = Pointer(start);
            s.spawn(move || {
                let mine = mine;
                for _ in 0..100_000 {
                    // SAFETY: not given. The other thread writes too.
                    unsafe { *mine.0 += 1 };
                }
            });
        }
    });
    println!("{}", count > 0);
}
// ANCHOR_END: race

fn forgotten() {
    let table = black_box(vec![0_u32; 12]);
    println!("{}", table.len());
    std::mem::forget(table);
}

fn main() {
    let bugs = [
        wrong_row,
        overflow,
        past_end,
        past_row,
        after_free,
        never_written,
        not_aligned,
        two_owners,
        race,
        forgotten,
    ];
    let number = std::env::args().nth(1).and_then(|s| s.parse().ok());
    match number.and_then(|n: usize| bugs.get(n)) {
        Some(bug) => bug(),
        None => println!("usage: planted NUMBER, from 0 to 9"),
    }
}
