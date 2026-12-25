//! The product with packing: blocks that fit into the caches, copied into
//! panels.
#![forbid(unsafe_code)]

use crate::{Cpu, Tensor, TensorError, View, ViewMut, sizes};

// ANCHOR: tile
/// The kernel calculates this many rows and columns of `c` at once.
pub(crate) const MR: usize = 4;
pub(crate) const NR: usize = 8;
type Tile = [[f32; NR]; MR];
// ANCHOR_END: tile

// ANCHOR: blocks
/// The sizes of the blocks. They change the speed and not the result.
#[derive(Clone, Copy, Debug)]
pub struct Blocks {
    /// Rows of `a` that are packed at once. They belong into L2.
    pub rows: usize,
    /// The columns of `a` and rows of `b` in one block. A panel of each
    /// belongs into L1.
    pub depth: usize,
    /// Columns of `b` that are packed at once. They belong into L3.
    pub columns: usize,
}

impl Default for Blocks {
    fn default() -> Blocks {
        Blocks { rows: 128, depth: 256, columns: 4096 }
    }
}
// ANCHOR_END: blocks

// ANCHOR: packed
/// A product that copies its blocks, and the memory for the copies.
/// Keep it, and the next product needs no new memory.
#[derive(Default)]
pub struct Packed {
    pub(crate) cpu: Cpu,
    blocks: Blocks,
    a: Vec<f32>,
    b: Vec<f32>,
}
// ANCHOR_END: packed

impl Packed {
    /// Without memory. The first product asks for it.
    pub fn new() -> Packed {
        Packed::default()
    }

    /// The same with other blocks. A size of 0 counts as 1.
    pub fn with_blocks(blocks: Blocks) -> Packed {
        let blocks = Blocks {
            rows: blocks.rows.max(1),
            depth: blocks.depth.max(1),
            columns: blocks.columns.max(1),
        };
        Packed { blocks, ..Packed::default() }
    }

    /// Use the kernel of this level.
    pub fn on(self, cpu: Cpu) -> Packed {
        Packed { cpu, ..self }
    }

    // ANCHOR: plan
    /// Rows and columns of a tile, and blocks that are whole tiles.
    pub(crate) fn plan(&self) -> ([usize; 2], Blocks) {
        let [mr, nr] = self.cpu.tile();
        let Blocks { rows, depth, columns } = self.blocks;
        let rows = (rows / mr).max(1) * mr;
        let columns = (columns / nr).max(1) * nr;
        ([mr, nr], Blocks { rows, depth, columns })
    }
    // ANCHOR_END: plan

    // ANCHOR: matmul
    /// c += a * b
    pub fn matmul(
        &mut self,
        a: View<'_, f32>,
        b: View<'_, f32>,
        mut c: ViewMut<'_, f32>,
    ) -> Result<(), TensorError> {
        let [m, k, n] = sizes(&a, &b, &c)?;
        let ([mr, nr], Blocks { rows, depth, columns }) = self.plan();
        for p in (0..k).step_by(depth) {
            let ps = p..k.min(p + depth);
            let (a, b) = (a.slice(1, ps.clone())?, b.slice(0, ps)?);
            for j in (0..n).step_by(columns) {
                let js = j..n.min(j + columns);
                pack(b.slice(1, js.clone())?, nr, &mut self.b)?;
                for i in (0..m).step_by(rows) {
                    let is = i..m.min(i + rows);
                    let a = a.slice(0, is.clone())?;
                    pack(a.transpose(0, 1)?, mr, &mut self.a)?;
                    let c = c.reborrow().slice(0, is)?;
                    let c = c.slice(1, js.clone())?;
                    let depth = a.shape()[1];
                    self.cpu.add_block(depth, &self.a, &self.b, c)?;
                }
            }
        }
        Ok(())
    }
    // ANCHOR_END: matmul
}

/// c += a * b with new memory for the copies.
pub fn matmul_packed(
    a: View<'_, f32>,
    b: View<'_, f32>,
    c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    Packed::new().matmul(a, b, c)
}

/// Bring `to` to this length, or say that there is no memory.
pub(crate) fn grow(
    to: &mut Vec<f32>,
    len: usize,
) -> Result<(), TensorError> {
    let more = len.saturating_sub(to.len());
    to.try_reserve(more).map_err(|_| TensorError::OutOfMemory)?;
    to.resize(len, 0.0);
    Ok(())
}

// ANCHOR: pack
/// Copy `v` into panels of `width` columns, one behind the other. Each
/// panel has its rows one behind the other, without gaps. Columns that
/// the last panel has too many are zero.
pub fn pack(
    v: View<'_, f32>,
    width: usize,
    to: &mut Vec<f32>,
) -> Result<(), TensorError> {
    let &[depth, columns] = v.shape() else {
        return Err(TensorError::Dimensions(v.shape().len()));
    };
    let size = depth.checked_mul(width).ok_or(TensorError::TooLarge)?;
    to.clear();
    if size == 0 {
        return Ok(());
    }
    let panels = columns.div_ceil(width);
    let len = size.checked_mul(panels).ok_or(TensorError::TooLarge)?;
    grow(to, len)?;
    let starts = (0..columns).step_by(width);
    for (panel, j) in to.chunks_exact_mut(size).zip(starts) {
        let part = v.slice(1, j..columns.min(j + width))?;
        fill_panel(part, width, panel)?;
    }
    Ok(())
}
// ANCHOR_END: pack

// ANCHOR: fill_panel
/// Copy one panel, along the elements that are neighbours.
pub(crate) fn fill_panel(
    part: View<'_, f32>,
    width: usize,
    panel: &mut [f32],
) -> Result<(), TensorError> {
    let columns = part.shape()[1];
    let turned = part.transpose(0, 1)?;
    if part.layout().has_rows() {
        for (p, row) in panel.chunks_exact_mut(width).enumerate() {
            row[..columns].copy_from_slice(part.row(&[p])?);
        }
    } else if turned.layout().has_rows() {
        for j in 0..columns {
            let rows = panel.chunks_exact_mut(width);
            for (row, x) in rows.zip(turned.row(&[j])?) {
                row[j] = *x;
            }
        }
    } else {
        for (p, row) in panel.chunks_exact_mut(width).enumerate() {
            for (j, x) in row[..columns].iter_mut().enumerate() {
                *x = part[[p, j]];
            }
        }
    }
    Ok(())
}
// ANCHOR_END: fill_panel

// ANCHOR: add_block
/// c += a * b, where both are packed and have this depth.
#[inline(always)]
pub(crate) fn add_block<const MR: usize, const NR: usize>(
    kernel: impl Fn(&[f32], &[f32]) -> [[f32; NR]; MR],
    depth: usize,
    a: &[f32],
    b: &[f32],
    mut c: ViewMut<'_, f32>,
) -> Result<(), TensorError> {
    let (len, n) = (c.layout().len(), c.shape()[1]);
    // If c has gaps, the sums go to a matrix of our own first.
    let mut own = None;
    let mut to = if c.layout().is_contiguous() {
        c.reborrow().reshape(&[len])?
    } else {
        own.insert(Tensor::zeros(&[len])?).view_mut()
    };
    add_tiles(kernel, depth, a, b, to.row_mut(&[])?, n);
    if let Some(own) = own {
        c.iter_mut().zip(own.as_slice()).for_each(|(c, x)| *c += x);
    }
    Ok(())
}
// ANCHOR_END: add_block

// ANCHOR: add_tiles
/// The same for a `c` in one slice, with `n` elements in each row.
#[inline(always)]
fn add_tiles<const MR: usize, const NR: usize>(
    kernel: impl Fn(&[f32], &[f32]) -> [[f32; NR]; MR],
    depth: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    n: usize,
) {
    let starts = (0..n).step_by(NR);
    for (j, b) in starts.zip(b.chunks_exact(depth * NR)) {
        let a = a.chunks_exact(depth * MR);
        for (rows, a) in c.chunks_mut(MR * n).zip(a) {
            let tile = kernel(a, b);
            // The last tiles are larger than what is left of c.
            for (row, sums) in rows.chunks_mut(n).zip(&tile) {
                add_row(&mut row[j..], sums);
            }
        }
    }
}
// ANCHOR_END: add_tiles

// ANCHOR: add_row
/// Add a row of a tile, or the part of it that `to` still has.
#[inline(always)]
fn add_row<const NR: usize>(to: &mut [f32], sums: &[f32; NR]) {
    if let Some(to) = to.first_chunk_mut::<NR>() {
        for j in 0..NR {
            to[j] += sums[j];
        }
    } else {
        to.iter_mut().zip(sums).for_each(|(c, sum)| *c += sum);
    }
}
// ANCHOR_END: add_row

// ANCHOR: kernel
/// The product of a panel of `a` and a panel of `b`.
#[inline(never)]
pub(crate) fn kernel(a: &[f32], b: &[f32]) -> Tile {
    let mut tile = [[0.0; NR]; MR];
    let (a, _) = a.as_chunks::<MR>();
    let (b, _) = b.as_chunks::<NR>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..MR {
            for j in 0..NR {
                tile[i][j] += a[i] * b[j];
            }
        }
    }
    tile
}
// ANCHOR_END: kernel
