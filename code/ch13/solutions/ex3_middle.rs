//! Exercise 3, solved. The lower 16 bits are a number from 0 to 0xffff,
//! and the middle is 0x8000. If we add 0x7fff, everything above the
//! middle carries into the upper half. The middle itself carries only
//! if we add one more, which we do for an odd number. A carry out of
//! the fraction goes into the exponent, and that is the right result:
//! the number after 1.9921875 is 2.

/// The closest `bf16` for a finite number
pub fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let odd = (bits >> 16) & 1;
    ((bits + 0x7fff + odd) >> 16) as u16
}
