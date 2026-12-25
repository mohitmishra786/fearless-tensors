//! The packed product on several threads.
#![forbid(unsafe_code)]

use crate::model::Rows;
use crate::packed::{fill_panel, grow};
use crate::transformer::{Matrix, fits};
use crate::{
    Blocks, Cpu, Packed, Pool, TensorError, View, ViewMut, pack, sizes,
};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// Below this many steps, one thread is faster than several.
const SMALL: usize = 200_000;
/// More parts than threads, so that a slow thread can take fewer.
const PARTS: usize = 16;

// ANCHOR: parallel
/// A product that shares its work between the threads of a pool. It
/// keeps the memory for the copies, like `Packed`.
pub struct Parallel {
    /// For small products. It also knows the blocks and the kernel.
    alone: Packed,
    pool: Pool,
    parts: usize,
    small: usize,
    /// One for each thread
    a: Vec<Mutex<Vec<f32>>>,
    /// One that all threads read
    b: Vec<f32>,
}
// ANCHOR_END: parallel

impl Parallel {
    /// A product on the threads of this pool
    pub fn new(pool: &Pool) -> Parallel {
        Parallel::with(pool, Packed::new())
    }

    /// The same with the blocks and the kernel of `alone`
    pub fn with(pool: &Pool, alone: Packed) -> Parallel {
        let (a, b) = (Vec::new(), Vec::new());
        let pool = pool.clone();
        Parallel { alone, pool, parts: PARTS, small: SMALL, a, b }
    }

    /// Cut `c` into `parts` parts for each thread, and leave products
    /// with fewer steps than `small` to one thread.
    pub fn tuned(self, parts: usize, small: usize) -> Parallel {
        Parallel { parts: parts.max(1), small, ..self }
    }

    // ANCHOR: matmul
    /// c += a * b
    pub fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        mut c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let [m, k, n] = sizes(&a, &b, &c)?;
        let threads = self.pool.threads();
        let steps = m.saturating_mul(k).saturating_mul(n);
        if threads == 1 || steps < self.small {
            return self.alone.matmul(a, b, c);
        }
        self.a.resize_with(threads, Mutex::default);
        let ([mr, nr], blocks) = self.alone.plan();
        let Blocks { rows, depth, columns } = blocks;
        let part = m.div_ceil(threads.saturating_mul(self.parts));
        let part = part.next_multiple_of(mr).min(rows);
        for p in (0..k).step_by(depth) {
            let ps = p..k.min(p + depth);
            let (a, b) = (a.slice(1, ps.clone())?, b.slice(0, ps)?);
            for j in (0..n).step_by(columns) {
                let js = j..n.min(j + columns);
                self.pack_b(nr, b.slice(1, js.clone())?)?;
                self.share(part, a, c.reborrow().slice(1, js)?)?;
            }
        }
        Ok(())
    }
    // ANCHOR_END: matmul

    // ANCHOR: pack_b
    /// Pack `b` like `pack`. Each item is a panel.
    fn pack_b(
        &mut self,
        nr: usize,
        b: View<'_, f32>,
    ) -> Result<(), TensorError> {
        let (depth, columns) = (b.shape()[0], b.shape()[1]);
        let size = depth.saturating_mul(nr);
        let panels = columns.div_ceil(nr);
        grow(&mut self.b, size.saturating_mul(panels))?;
        let panels = self.b.chunks_exact_mut(size).enumerate();
        self.pool.each(panels, |_, (n, panel)| {
            let js = n * nr..columns.min((n + 1) * nr);
            if js.len() < nr {
                panel.fill(0.0);
            }
            fill_panel(b.slice(1, js)?, nr, panel)
        })
    }
    // ANCHOR_END: pack_b

    // ANCHOR: share
    /// c += a * b for the packed block of `b`. Each item is a part of
    /// `c` with `rows` rows.
    fn share(
        &self,
        rows: usize,
        a: View<'_, f32>,
        c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let cpu = self.alone.cpu;
        let [mr, _] = cpu.tile();
        let depth = a.shape()[1];
        let parts = c.parts(0, rows).enumerate();
        self.pool.each(parts, |thread, (n, c)| {
            let first = n * rows;
            let a = a.slice(0, first..first + c.shape()[0])?;
            let mut panels = self.a[thread]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            pack(a.transpose(0, 1)?, mr, &mut panels)?;
            cpu.add_block(depth, &panels, &self.b, c)
        })
    }
    // ANCHOR_END: share
}

// ANCHOR: split_type
/// A matrix whose rows are split among the threads of a pool
#[derive(Clone, Copy)]
pub struct Split<'p, M> {
    /// The matrix
    pub matrix: M,
    /// The threads that work on it
    pub pool: &'p Pool,
    /// Products with fewer steps stay on one thread.
    pub small: usize,
}
// ANCHOR_END: split_type

impl<M: Rows + Sync> Matrix for Split<'_, M> {
    fn rows(self) -> usize {
        self.matrix.rows()
    }

    // ANCHOR: split
    fn times(
        self,
        cpu: Cpu,
        x: View<'_, f32>,
        to: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        fits(self.rows(), &x, &to)?;
        let threads = self.pool.threads();
        let steps = self.rows().saturating_mul(x.len());
        if threads == 1 || steps < self.small {
            return self.matrix.times(cpu, x, to);
        }
        let size = self.rows().div_ceil(4 * threads).max(1);
        let parts = to.parts(1, size).enumerate();
        self.pool.each(parts, |_, (n, to)| {
            let first = n * size;
            let rows = first..first + to.shape()[1];
            self.matrix.part(rows)?.times(cpu, x, to)
        })
    }
    // ANCHOR_END: split
}

impl<M: Rows + Sync> Rows for Split<'_, M> {
    fn part(self, rows: Range<usize>) -> Result<Self, TensorError> {
        Ok(Split { matrix: self.matrix.part(rows)?, ..self })
    }

    fn copy_row(
        self,
        i: usize,
        to: &mut [f32],
    ) -> Result<(), TensorError> {
        self.matrix.copy_row(i, to)
    }
}
