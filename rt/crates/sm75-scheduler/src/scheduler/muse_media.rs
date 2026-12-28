//! Compute per-item multimodal identity digests and token spans for Muse Radix prefix caching.
//! Each media item binds its ordered content hash, geometry, mRoPE coordinates, and patch embeddings,
//! allowing pure-text prefix blocks before a late image to share hashes across distinct media inputs.
use sha2::{Digest, Sha256};
use sm75_core::VisionBatch;
use sm75_kvcache::MmItemSpan;

pub(super) fn item_spans(
    batch: &VisionBatch,
    positions: &[u32],
    prompt_len: usize,
    hashes: &[[u8; 32]],
) -> Option<Vec<MmItemSpan>> {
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
        || batch.mrope_pos_ids.iter().any(|axis| axis.len() != rows)
        || positions.windows(2).any(|p| p[0] >= p[1])
        || *positions.last()? as usize >= prompt_len
    {
        return None;
    }

    let hidden = batch.patch_embeds_f16.len() / rows;
    let mut spans = Vec::with_capacity(n);
    let mut offset = 0usize;
    for i in 0..n {
        let count = batch.tokens_per_image[i] as usize;
        let item_positions = &positions[offset..offset + count];
        if item_positions.windows(2).any(|p| p[0] + 1 != p[1]) {
            return None;
        }
        let start_pos = item_positions[0] as usize;
        let end_pos = start_pos + count;

        let mut digest = Sha256::new();
        digest.update(b"muse-radix-mm-item-v2");
        digest.update(batch.mrope_position_delta.to_le_bytes());
        let mut add = |bytes: &[u8]| {
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        };
        add(&hashes[i]);
        add(&batch.tokens_per_image[i].to_le_bytes());
        add(bytemuck::cast_slice(&batch.grid_thw[i]));
        for axis in &batch.mrope_pos_ids {
            add(bytemuck::cast_slice(&axis[offset..offset + count]));
        }
        add(bytemuck::cast_slice(
            &batch.patch_embeds_f16[offset * hidden..(offset + count) * hidden],
        ));
        spans.push(MmItemSpan {
            item_digest: digest.finalize().into(),
            start_pos,
            end_pos,
        });
        offset += count;
    }
    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_kvcache::compute_block_hashes_with_extra;

    fn sample_batch() -> VisionBatch {
        VisionBatch {
            num_images: 2,
            tokens_per_image: vec![2, 2],
            grid_thw: vec![[1, 2, 4]; 2],
            patch_embeds_f16: vec![1, 2, 3, 4, 5, 6, 7, 8],
            deepstack_embeds: vec![],
            mrope_pos_ids: std::array::from_fn(|_| vec![0, 1, 2, 3]),
            mrope_position_delta: 0,
            mm_block_hashes: vec![[1; 32], [2; 32]],
        }
    }

    #[test]
    fn muse_media_order_positions_preprocessing_and_content_are_bound() {
        let mut batch = sample_batch();
        let spans = |v: &VisionBatch| item_spans(v, &[10, 11, 15, 16], 64, &v.mm_block_hashes).unwrap();
        let a = spans(&batch);
        assert_eq!(a.len(), 2);
        assert_eq!((a[0].start_pos, a[0].end_pos), (10, 12));
        assert_eq!((a[1].start_pos, a[1].end_pos), (15, 17));
        assert_eq!(
            Some(a.clone()),
            item_spans(&batch, &[10, 11, 15, 16], 128, &batch.mm_block_hashes)
        );
        // Position shift updates span bounds.
        let shifted = item_spans(&batch, &[11, 12, 15, 16], 64, &batch.mm_block_hashes).unwrap();
        assert_ne!(shifted[0].start_pos, a[0].start_pos);
        // Fail-closed validation checks.
        assert!(item_spans(&batch, &[10, 11, 15, 16], 64, &[]).is_none());
        // Non-contiguous positions within a single item fail closed.
        assert!(item_spans(&batch, &[10, 12, 15, 16], 64, &batch.mm_block_hashes).is_none());
        // Mismatched mrope_pos_ids axis length fails closed.
        batch.mrope_pos_ids[0].pop();
        assert!(item_spans(&batch, &[10, 11, 15, 16], 64, &batch.mm_block_hashes).is_none());
        batch.mrope_pos_ids[0].push(3);

        // Order swap changes item digests in position order.
        batch.mm_block_hashes.reverse();
        assert_ne!(spans(&batch)[0].item_digest, a[0].item_digest);
        batch.mm_block_hashes.reverse();

        // Patch embedding change only affects the owning item.
        batch.patch_embeds_f16[0] += 1;
        let b = spans(&batch);
        assert_ne!(b[0].item_digest, a[0].item_digest);
        assert_eq!(b[1].item_digest, a[1].item_digest);
        batch.patch_embeds_f16[0] -= 1;

        // Grid geometry change only affects the owning item.
        batch.grid_thw[0] = [1, 4, 2];
        let b = spans(&batch);
        assert_ne!(b[0].item_digest, a[0].item_digest);
        assert_eq!(b[1].item_digest, a[1].item_digest);
        batch.grid_thw[0] = [1, 2, 4];

        // mRoPE coordinate change only affects the owning item.
        batch.mrope_pos_ids[1][0] += 1;
        let b = spans(&batch);
        assert_ne!(b[0].item_digest, a[0].item_digest);
        assert_eq!(b[1].item_digest, a[1].item_digest);
        batch.mrope_pos_ids[1][0] -= 1;

        // mRoPE position delta change affects item digests.
        batch.mrope_position_delta = 3;
        assert_ne!(spans(&batch)[0].item_digest, a[0].item_digest);
        assert_ne!(spans(&batch)[1].item_digest, a[1].item_digest);
    }

    #[test]
    fn late_image_preserves_pure_text_prefix_hashes() {
        let prompt = vec![7u32; 64];
        let mut batch_a = sample_batch();
        let mut batch_b = sample_batch();
        batch_b.mm_block_hashes[1] = [9; 32];
        batch_a.num_images = 1;
        batch_a.tokens_per_image = vec![2];
        batch_a.grid_thw = vec![[1, 2, 4]];
        batch_a.patch_embeds_f16.truncate(4);
        batch_a.mrope_pos_ids = std::array::from_fn(|_| vec![0, 1]);
        batch_a.mm_block_hashes = vec![[1; 32]];

        batch_b.num_images = 1;
        batch_b.tokens_per_image = vec![2];
        batch_b.grid_thw = vec![[1, 2, 4]];
        batch_b.patch_embeds_f16.truncate(4);
        batch_b.mrope_pos_ids = std::array::from_fn(|_| vec![0, 1]);
        batch_b.mm_block_hashes = vec![[9; 32]];

        let spans_a = item_spans(&batch_a, &[50, 51], prompt.len(), &batch_a.mm_block_hashes).unwrap();
        let spans_b = item_spans(&batch_b, &[50, 51], prompt.len(), &batch_b.mm_block_hashes).unwrap();
        let hashes_a = compute_block_hashes_with_extra(&prompt, 16, &spans_a);
        let hashes_b = compute_block_hashes_with_extra(&prompt, 16, &spans_b);
        assert_eq!(&hashes_a[..3], &hashes_b[..3]);
        assert_ne!(hashes_a[3], hashes_b[3]);
    }
}
