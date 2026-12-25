//! Exercise 1. What breaks?
//!
//! A library goes from version 1.2 to 1.3. Its users have programs that
//! work with 1.2. Look at each change. Can there be a correct program
//! that no longer compiles, or that does something else? Then the
//! change `Breaks`. Otherwise it is `Fine`.
//!
//! Fails with: change

use Verdict::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Fine,
    Breaks,
}

pub const ANSWERS: [Verdict; 8] = [
    // 1.  pub enum Level { Plain, Avx2 }
    //  => pub enum Level { Plain, Avx2, Avx512 }
    Fine,
    // 2.  #[non_exhaustive] pub enum Error { Shape, Memory }
    //  => #[non_exhaustive] pub enum Error { Shape, Memory, File }
    Fine,
    // 3.  pub fn sum(x: &[f32]) -> f32
    //  => pub fn sum(x: &Vec<f32>) -> f32
    Fine,
    // 4.  pub struct Pool { threads: usize }
    //  => pub struct Pool { threads: usize, name: Rc<str> }
    Fine,
    // 5.  pub struct Options { pub threads: usize }
    //  => pub struct Options { pub threads: usize, pub spins: usize }
    Fine,
    // 6.  pub fn pool(threads: usize) -> Pool
    //  => pub fn pool(threads: impl Into<usize>) -> Pool
    Fine,
    // 7.  fn helper(x: f32) -> f32 { x.abs() }
    //  => it is gone, and nothing in the library calls it
    Fine,
    // 8.  pub fn largest(x: &[f32]) -> usize { /* first of equals */ }
    //  => pub fn largest(x: &[f32]) -> usize { /* last of equals */ }
    Fine,
];
