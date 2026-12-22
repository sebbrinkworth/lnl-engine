//! Scalar IEEE 754 binary16 conversions (the DPU's native activation type).

/// Exact IEEE f16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let v = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return f32::from_bits(v.to_bits() | (sign << 31));
    }
    if exp == 31 {
        if mant == 0 {
            return if sign == 1 { f32::NEG_INFINITY } else { f32::INFINITY };
        }
        return f32::NAN;
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

/// IEEE f32 -> f16 bits (round to nearest even).
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let nan = ((mant >> 13) as u16).max(1);
        return sign | 0x7c00 | nan;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let mut h = half;
        if rem > mid || (rem == mid && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = (((e as u32) << 10) | (mant >> 13)) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h = h.wrapping_add(1);
    }
    sign | h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip() {
        for v in [0.0f32, -0.0, 1.0, -2.0, 0.5, 65504.0, 1e-5, 0.333333] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-8, "{v} -> {h:#x} -> {back}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    }
}
