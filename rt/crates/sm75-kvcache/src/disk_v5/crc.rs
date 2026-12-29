/* ========================================================================= */
/* Hardware SSE4.2 Castagnoli CRC32C (zero external crates)                  */
/* ========================================================================= */

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0u32;
        while k < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

/// Exact software Castagnoli (`0x82F63B78`) CRC32C fallback.
#[inline]
pub fn crc32c_soft(seed: u32, data: &[u8]) -> u32 {
    let mut crc = !seed;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(seed: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut c = u64::from(!seed);
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        c = _mm_crc32_u64(c, v);
    }
    let mut c32 = c as u32;
    for &b in chunks.remainder() {
        c32 = _mm_crc32_u8(c32, b);
    }
    !c32
}

/// Hardware SSE4.2 Castagnoli CRC32C with runtime dispatch and exact software fallback.
#[inline]
pub fn crc32c_hw(seed: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            // SAFETY: runtime feature check guarantees SSE4.2 availability.
            return unsafe { crc32c_sse42(seed, data) };
        }
    }
    crc32c_soft(seed, data)
}

