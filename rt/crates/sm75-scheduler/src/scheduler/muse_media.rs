//! Salt Muse's existing ordered image/frame digests with the actual model inputs.
//! Conservative whole-media identity allows suffix edits without reusing a different frame.
use sha2::{Digest, Sha256};
use sm75_core::VisionBatch;

pub(super) fn salt(
    batch: &VisionBatch,
    positions: &[u32],
    prompt_len: usize,
    hashes: &[[u8; 32]],
) -> Option<[u8; 32]> {
    let n = batch.num_images as usize;
    let rows = positions.len();
    if n == 0
        || rows == 0
        || n != hashes.len()
        || hashes != batch.mm_block_hashes
        || batch.tokens_per_image.len() != n
        || batch.grid_thw.len() != n
        || batch.tokens_per_image.contains(&0)
        || batch
            .tokens_per_image
            .iter()
            .map(|&x| x as usize)
            .sum::<usize>()
            != rows
        || batch.patch_embeds_f16.is_empty()
        || batch.patch_embeds_f16.len() % rows != 0
        || !batch.deepstack_embeds.is_empty()
        || positions.windows(2).any(|p| p[0] >= p[1])
        || *positions.last()? as usize >= prompt_len
    {
        return None;
    }
    let mut digest = Sha256::new();
    digest.update(b"muse-radix-vision-v1");
    digest.update(batch.num_images.to_le_bytes());
    digest.update(batch.mrope_position_delta.to_le_bytes());
    let mut add = |bytes: &[u8]| {
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(bytes);
    };
    add(bytemuck::cast_slice(hashes));
    add(bytemuck::cast_slice(&batch.tokens_per_image));
    add(bytemuck::cast_slice(&batch.grid_thw));
    add(bytemuck::cast_slice(positions));
    for axis in &batch.mrope_pos_ids {
        add(bytemuck::cast_slice(axis));
    }
    add(bytemuck::cast_slice(&batch.patch_embeds_f16));
    Some(digest.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn muse_media_order_positions_preprocessing_and_content_are_bound() {
        let mut batch = VisionBatch {
            num_images: 2,
            tokens_per_image: vec![2, 2],
            grid_thw: vec![[1, 2, 4]; 2],
            patch_embeds_f16: vec![1; 8],
            deepstack_embeds: vec![],
            mrope_pos_ids: std::array::from_fn(|_| vec![0, 1, 2, 3]),
            mrope_position_delta: 0,
            mm_block_hashes: vec![[1; 32], [2; 32]],
        };
        let key = |v: &VisionBatch| salt(v, &[10, 11, 15, 16], 64, &v.mm_block_hashes).unwrap();
        let a = key(&batch);
        assert_eq!(
            Some(a),
            salt(&batch, &[10, 11, 15, 16], 128, &batch.mm_block_hashes)
        );
        assert_ne!(
            Some(a),
            salt(&batch, &[11, 12, 15, 16], 64, &batch.mm_block_hashes)
        );
        assert!(salt(&batch, &[10, 11, 15, 16], 64, &[]).is_none());
        batch.mm_block_hashes.reverse();
        assert_ne!(key(&batch), a);
        batch.mm_block_hashes.reverse();
        batch.patch_embeds_f16[0] += 1;
        assert_ne!(key(&batch), a);
        batch.patch_embeds_f16[0] -= 1;
        batch.grid_thw[0] = [1, 4, 2];
        assert_ne!(key(&batch), a);
        batch.grid_thw[0] = [1, 2, 4];
        batch.mrope_pos_ids[1][0] += 1;
        assert_ne!(key(&batch), a);
    }
}
