use crate::special::{
    SpecialTokens, TOK_ENDOFTEXT, TOK_FIM_MIDDLE, TOK_FIM_PREFIX, TOK_FIM_SUFFIX, TOK_IMAGE_PAD,
    TOK_IM_END, TOK_IM_START, TOK_MASK, TOK_MUSE_ATEM_EOT, TOK_MUSE_BOS, TOK_MUSE_DFLASH_MASK,
    TOK_MUSE_EOM, TOK_MUSE_EOT, TOK_MUSE_IMAGE, TOK_MUSE_IMAGE_END, TOK_MUSE_IMAGE_START,
    TOK_MUSE_MESSAGE, TOK_MUSE_PAD, TOK_MUSE_START,
    TOK_MUSE_VIDEO, TOK_THINK_END, TOK_THINK_START, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
    TOK_TOOL_RESPONSE_END, TOK_TOOL_RESPONSE_START, TOK_VIDEO_PAD, TOK_VISION_END,
    TOK_VISION_START,
};
use ahash::AHashMap;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use base64::Engine as _;
use serde::Deserialize;
use sm75_core::{Result, Sm75Error};
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn is_known_qwen_control_token(token: &str) -> bool {
    matches!(
        token,
        TOK_ENDOFTEXT
            | TOK_IM_START
            | TOK_IM_END
            | TOK_VISION_START
            | TOK_VISION_END
            | TOK_IMAGE_PAD
            | TOK_VIDEO_PAD
            | TOK_TOOL_CALL_START
            | TOK_TOOL_CALL_END
            | TOK_TOOL_RESPONSE_START
            | TOK_TOOL_RESPONSE_END
            | TOK_THINK_START
            | TOK_THINK_END
            | TOK_MASK
            | TOK_FIM_PREFIX
            | TOK_FIM_MIDDLE
            | TOK_FIM_SUFFIX
    )
}

fn is_known_muse_control_token(token: &str) -> bool {
    matches!(
        token,
        TOK_MUSE_BOS
            | "<|bos|>"
            | TOK_MUSE_EOT
            | "<|eot_id|>"
            | TOK_MUSE_ATEM_EOT
            | "<|atem_eot|>"
            | "<|end_of_turn|>"
            | TOK_MUSE_PAD
            | "<|finetune_right_pad|>"
            | "<|finetune_right_pad_id|>"
            | TOK_MUSE_START
            | TOK_MUSE_MESSAGE
            | TOK_MUSE_EOM
            | "<|eom_id|>"
            | TOK_MUSE_IMAGE_START
            | TOK_MUSE_IMAGE_END
            | TOK_MUSE_IMAGE
            | TOK_MUSE_VIDEO
            | TOK_MUSE_DFLASH_MASK
    )
}

/// Decode RFC 4648 base64 (ignoring ASCII whitespace, tolerant of missing `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let cleaned: String = input
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    STANDARD
        .decode(cleaned.as_bytes())
        .or_else(|_| STANDARD_NO_PAD.decode(cleaned.as_bytes()))
        .map_err(|e| Sm75Error::Tokenizer(format!("invalid base64 payload: {e}")))
}

/// Standard GPT-2 / HuggingFace ByteLevel bijective byte -> Unicode char mapping.
pub fn bytes_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut direct = [false; 256];
    for b in 33u16..=126 {
        direct[b as usize] = true;
    }
    for b in 161u16..=172 {
        direct[b as usize] = true;
    }
    for b in 174u16..=255 {
        direct[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0u16..=255 {
        if direct[b as usize] {
            table[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

fn unicode_to_bytes_map() -> AHashMap<char, u8> {
    let table = bytes_to_unicode_table();
    let mut map = AHashMap::with_capacity(256);
    for (b, &ch) in table.iter().enumerate() {
        map.insert(ch, b as u8);
    }
    map
}

fn decode_bytelevel_piece(piece: &str, u2b: &AHashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            // Non-bytelevel fallback (e.g. direct Unicode vocab token).
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.extend_from_slice(s.as_bytes());
        }
    }
    out
}

/// Sorted inclusive non-ASCII Unicode General_Category Letter (\p{L}) ranges (Unicode 16.0.0).
const UNICODE_LETTER_RANGES: &[(u32, u32)] = &[
    (0x00AA, 0x00AA), (0x00B5, 0x00B5), (0x00BA, 0x00BA), (0x00C0, 0x00D6),
    (0x00D8, 0x00F6), (0x00F8, 0x02C1), (0x02C6, 0x02D1), (0x02E0, 0x02E4),
    (0x02EC, 0x02EC), (0x02EE, 0x02EE), (0x0370, 0x0374), (0x0376, 0x0377),
    (0x037A, 0x037D), (0x037F, 0x037F), (0x0386, 0x0386), (0x0388, 0x038A),
    (0x038C, 0x038C), (0x038E, 0x03A1), (0x03A3, 0x03F5), (0x03F7, 0x0481),
    (0x048A, 0x052F), (0x0531, 0x0556), (0x0559, 0x0559), (0x0560, 0x0588),
    (0x05D0, 0x05EA), (0x05EF, 0x05F2), (0x0620, 0x064A), (0x066E, 0x066F),
    (0x0671, 0x06D3), (0x06D5, 0x06D5), (0x06E5, 0x06E6), (0x06EE, 0x06EF),
    (0x06FA, 0x06FC), (0x06FF, 0x06FF), (0x0710, 0x0710), (0x0712, 0x072F),
    (0x074D, 0x07A5), (0x07B1, 0x07B1), (0x07CA, 0x07EA), (0x07F4, 0x07F5),
    (0x07FA, 0x07FA), (0x0800, 0x0815), (0x081A, 0x081A), (0x0824, 0x0824),
    (0x0828, 0x0828), (0x0840, 0x0858), (0x0860, 0x086A), (0x0870, 0x0887),
    (0x0889, 0x088E), (0x08A0, 0x08C9), (0x0904, 0x0939), (0x093D, 0x093D),
    (0x0950, 0x0950), (0x0958, 0x0961), (0x0971, 0x0980), (0x0985, 0x098C),
    (0x098F, 0x0990), (0x0993, 0x09A8), (0x09AA, 0x09B0), (0x09B2, 0x09B2),
    (0x09B6, 0x09B9), (0x09BD, 0x09BD), (0x09CE, 0x09CE), (0x09DC, 0x09DD),
    (0x09DF, 0x09E1), (0x09F0, 0x09F1), (0x09FC, 0x09FC), (0x0A05, 0x0A0A),
    (0x0A0F, 0x0A10), (0x0A13, 0x0A28), (0x0A2A, 0x0A30), (0x0A32, 0x0A33),
    (0x0A35, 0x0A36), (0x0A38, 0x0A39), (0x0A59, 0x0A5C), (0x0A5E, 0x0A5E),
    (0x0A72, 0x0A74), (0x0A85, 0x0A8D), (0x0A8F, 0x0A91), (0x0A93, 0x0AA8),
    (0x0AAA, 0x0AB0), (0x0AB2, 0x0AB3), (0x0AB5, 0x0AB9), (0x0ABD, 0x0ABD),
    (0x0AD0, 0x0AD0), (0x0AE0, 0x0AE1), (0x0AF9, 0x0AF9), (0x0B05, 0x0B0C),
    (0x0B0F, 0x0B10), (0x0B13, 0x0B28), (0x0B2A, 0x0B30), (0x0B32, 0x0B33),
    (0x0B35, 0x0B39), (0x0B3D, 0x0B3D), (0x0B5C, 0x0B5D), (0x0B5F, 0x0B61),
    (0x0B71, 0x0B71), (0x0B83, 0x0B83), (0x0B85, 0x0B8A), (0x0B8E, 0x0B90),
    (0x0B92, 0x0B95), (0x0B99, 0x0B9A), (0x0B9C, 0x0B9C), (0x0B9E, 0x0B9F),
    (0x0BA3, 0x0BA4), (0x0BA8, 0x0BAA), (0x0BAE, 0x0BB9), (0x0BD0, 0x0BD0),
    (0x0C05, 0x0C0C), (0x0C0E, 0x0C10), (0x0C12, 0x0C28), (0x0C2A, 0x0C39),
    (0x0C3D, 0x0C3D), (0x0C58, 0x0C5A), (0x0C5D, 0x0C5D), (0x0C60, 0x0C61),
    (0x0C80, 0x0C80), (0x0C85, 0x0C8C), (0x0C8E, 0x0C90), (0x0C92, 0x0CA8),
    (0x0CAA, 0x0CB3), (0x0CB5, 0x0CB9), (0x0CBD, 0x0CBD), (0x0CDD, 0x0CDE),
    (0x0CE0, 0x0CE1), (0x0CF1, 0x0CF2), (0x0D04, 0x0D0C), (0x0D0E, 0x0D10),
    (0x0D12, 0x0D3A), (0x0D3D, 0x0D3D), (0x0D4E, 0x0D4E), (0x0D54, 0x0D56),
    (0x0D5F, 0x0D61), (0x0D7A, 0x0D7F), (0x0D85, 0x0D96), (0x0D9A, 0x0DB1),
    (0x0DB3, 0x0DBB), (0x0DBD, 0x0DBD), (0x0DC0, 0x0DC6), (0x0E01, 0x0E30),
    (0x0E32, 0x0E33), (0x0E40, 0x0E46), (0x0E81, 0x0E82), (0x0E84, 0x0E84),
    (0x0E86, 0x0E8A), (0x0E8C, 0x0EA3), (0x0EA5, 0x0EA5), (0x0EA7, 0x0EB0),
    (0x0EB2, 0x0EB3), (0x0EBD, 0x0EBD), (0x0EC0, 0x0EC4), (0x0EC6, 0x0EC6),
    (0x0EDC, 0x0EDF), (0x0F00, 0x0F00), (0x0F40, 0x0F47), (0x0F49, 0x0F6C),
    (0x0F88, 0x0F8C), (0x1000, 0x102A), (0x103F, 0x103F), (0x1050, 0x1055),
    (0x105A, 0x105D), (0x1061, 0x1061), (0x1065, 0x1066), (0x106E, 0x1070),
    (0x1075, 0x1081), (0x108E, 0x108E), (0x10A0, 0x10C5), (0x10C7, 0x10C7),
    (0x10CD, 0x10CD), (0x10D0, 0x10FA), (0x10FC, 0x1248), (0x124A, 0x124D),
    (0x1250, 0x1256), (0x1258, 0x1258), (0x125A, 0x125D), (0x1260, 0x1288),
    (0x128A, 0x128D), (0x1290, 0x12B0), (0x12B2, 0x12B5), (0x12B8, 0x12BE),
    (0x12C0, 0x12C0), (0x12C2, 0x12C5), (0x12C8, 0x12D6), (0x12D8, 0x1310),
    (0x1312, 0x1315), (0x1318, 0x135A), (0x1380, 0x138F), (0x13A0, 0x13F5),
    (0x13F8, 0x13FD), (0x1401, 0x166C), (0x166F, 0x167F), (0x1681, 0x169A),
    (0x16A0, 0x16EA), (0x16F1, 0x16F8), (0x1700, 0x1711), (0x171F, 0x1731),
    (0x1740, 0x1751), (0x1760, 0x176C), (0x176E, 0x1770), (0x1780, 0x17B3),
    (0x17D7, 0x17D7), (0x17DC, 0x17DC), (0x1820, 0x1878), (0x1880, 0x1884),
    (0x1887, 0x18A8), (0x18AA, 0x18AA), (0x18B0, 0x18F5), (0x1900, 0x191E),
    (0x1950, 0x196D), (0x1970, 0x1974), (0x1980, 0x19AB), (0x19B0, 0x19C9),
    (0x1A00, 0x1A16), (0x1A20, 0x1A54), (0x1AA7, 0x1AA7), (0x1B05, 0x1B33),
    (0x1B45, 0x1B4C), (0x1B83, 0x1BA0), (0x1BAE, 0x1BAF), (0x1BBA, 0x1BE5),
    (0x1C00, 0x1C23), (0x1C4D, 0x1C4F), (0x1C5A, 0x1C7D), (0x1C80, 0x1C8A),
    (0x1C90, 0x1CBA), (0x1CBD, 0x1CBF), (0x1CE9, 0x1CEC), (0x1CEE, 0x1CF3),
    (0x1CF5, 0x1CF6), (0x1CFA, 0x1CFA), (0x1D00, 0x1DBF), (0x1E00, 0x1F15),
    (0x1F18, 0x1F1D), (0x1F20, 0x1F45), (0x1F48, 0x1F4D), (0x1F50, 0x1F57),
    (0x1F59, 0x1F59), (0x1F5B, 0x1F5B), (0x1F5D, 0x1F5D), (0x1F5F, 0x1F7D),
    (0x1F80, 0x1FB4), (0x1FB6, 0x1FBC), (0x1FBE, 0x1FBE), (0x1FC2, 0x1FC4),
    (0x1FC6, 0x1FCC), (0x1FD0, 0x1FD3), (0x1FD6, 0x1FDB), (0x1FE0, 0x1FEC),
    (0x1FF2, 0x1FF4), (0x1FF6, 0x1FFC), (0x2071, 0x2071), (0x207F, 0x207F),
    (0x2090, 0x209C), (0x2102, 0x2102), (0x2107, 0x2107), (0x210A, 0x2113),
    (0x2115, 0x2115), (0x2119, 0x211D), (0x2124, 0x2124), (0x2126, 0x2126),
    (0x2128, 0x2128), (0x212A, 0x212D), (0x212F, 0x2139), (0x213C, 0x213F),
    (0x2145, 0x2149), (0x214E, 0x214E), (0x2183, 0x2184), (0x2C00, 0x2CE4),
    (0x2CEB, 0x2CEE), (0x2CF2, 0x2CF3), (0x2D00, 0x2D25), (0x2D27, 0x2D27),
    (0x2D2D, 0x2D2D), (0x2D30, 0x2D67), (0x2D6F, 0x2D6F), (0x2D80, 0x2D96),
    (0x2DA0, 0x2DA6), (0x2DA8, 0x2DAE), (0x2DB0, 0x2DB6), (0x2DB8, 0x2DBE),
    (0x2DC0, 0x2DC6), (0x2DC8, 0x2DCE), (0x2DD0, 0x2DD6), (0x2DD8, 0x2DDE),
    (0x2E2F, 0x2E2F), (0x3005, 0x3006), (0x3031, 0x3035), (0x303B, 0x303C),
    (0x3041, 0x3096), (0x309D, 0x309F), (0x30A1, 0x30FA), (0x30FC, 0x30FF),
    (0x3105, 0x312F), (0x3131, 0x318E), (0x31A0, 0x31BF), (0x31F0, 0x31FF),
    (0x3400, 0x4DBF), (0x4E00, 0xA48C), (0xA4D0, 0xA4FD), (0xA500, 0xA60C),
    (0xA610, 0xA61F), (0xA62A, 0xA62B), (0xA640, 0xA66E), (0xA67F, 0xA69D),
    (0xA6A0, 0xA6E5), (0xA717, 0xA71F), (0xA722, 0xA788), (0xA78B, 0xA7CD),
    (0xA7D0, 0xA7D1), (0xA7D3, 0xA7D3), (0xA7D5, 0xA7DC), (0xA7F2, 0xA801),
    (0xA803, 0xA805), (0xA807, 0xA80A), (0xA80C, 0xA822), (0xA840, 0xA873),
    (0xA882, 0xA8B3), (0xA8F2, 0xA8F7), (0xA8FB, 0xA8FB), (0xA8FD, 0xA8FE),
    (0xA90A, 0xA925), (0xA930, 0xA946), (0xA960, 0xA97C), (0xA984, 0xA9B2),
    (0xA9CF, 0xA9CF), (0xA9E0, 0xA9E4), (0xA9E6, 0xA9EF), (0xA9FA, 0xA9FE),
    (0xAA00, 0xAA28), (0xAA40, 0xAA42), (0xAA44, 0xAA4B), (0xAA60, 0xAA76),
    (0xAA7A, 0xAA7A), (0xAA7E, 0xAAAF), (0xAAB1, 0xAAB1), (0xAAB5, 0xAAB6),
    (0xAAB9, 0xAABD), (0xAAC0, 0xAAC0), (0xAAC2, 0xAAC2), (0xAADB, 0xAADD),
    (0xAAE0, 0xAAEA), (0xAAF2, 0xAAF4), (0xAB01, 0xAB06), (0xAB09, 0xAB0E),
    (0xAB11, 0xAB16), (0xAB20, 0xAB26), (0xAB28, 0xAB2E), (0xAB30, 0xAB5A),
    (0xAB5C, 0xAB69), (0xAB70, 0xABE2), (0xAC00, 0xD7A3), (0xD7B0, 0xD7C6),
    (0xD7CB, 0xD7FB), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0xFB00, 0xFB06),
    (0xFB13, 0xFB17), (0xFB1D, 0xFB1D), (0xFB1F, 0xFB28), (0xFB2A, 0xFB36),
    (0xFB38, 0xFB3C), (0xFB3E, 0xFB3E), (0xFB40, 0xFB41), (0xFB43, 0xFB44),
    (0xFB46, 0xFBB1), (0xFBD3, 0xFD3D), (0xFD50, 0xFD8F), (0xFD92, 0xFDC7),
    (0xFDF0, 0xFDFB), (0xFE70, 0xFE74), (0xFE76, 0xFEFC), (0xFF21, 0xFF3A),
    (0xFF41, 0xFF5A), (0xFF66, 0xFFBE), (0xFFC2, 0xFFC7), (0xFFCA, 0xFFCF),
    (0xFFD2, 0xFFD7), (0xFFDA, 0xFFDC), (0x10000, 0x1000B), (0x1000D, 0x10026),
    (0x10028, 0x1003A), (0x1003C, 0x1003D), (0x1003F, 0x1004D), (0x10050, 0x1005D),
    (0x10080, 0x100FA), (0x10280, 0x1029C), (0x102A0, 0x102D0), (0x10300, 0x1031F),
    (0x1032D, 0x10340), (0x10342, 0x10349), (0x10350, 0x10375), (0x10380, 0x1039D),
    (0x103A0, 0x103C3), (0x103C8, 0x103CF), (0x10400, 0x1049D), (0x104B0, 0x104D3),
    (0x104D8, 0x104FB), (0x10500, 0x10527), (0x10530, 0x10563), (0x10570, 0x1057A),
    (0x1057C, 0x1058A), (0x1058C, 0x10592), (0x10594, 0x10595), (0x10597, 0x105A1),
    (0x105A3, 0x105B1), (0x105B3, 0x105B9), (0x105BB, 0x105BC), (0x105C0, 0x105F3),
    (0x10600, 0x10736), (0x10740, 0x10755), (0x10760, 0x10767), (0x10780, 0x10785),
    (0x10787, 0x107B0), (0x107B2, 0x107BA), (0x10800, 0x10805), (0x10808, 0x10808),
    (0x1080A, 0x10835), (0x10837, 0x10838), (0x1083C, 0x1083C), (0x1083F, 0x10855),
    (0x10860, 0x10876), (0x10880, 0x1089E), (0x108E0, 0x108F2), (0x108F4, 0x108F5),
    (0x10900, 0x10915), (0x10920, 0x10939), (0x10980, 0x109B7), (0x109BE, 0x109BF),
    (0x10A00, 0x10A00), (0x10A10, 0x10A13), (0x10A15, 0x10A17), (0x10A19, 0x10A35),
    (0x10A60, 0x10A7C), (0x10A80, 0x10A9C), (0x10AC0, 0x10AC7), (0x10AC9, 0x10AE4),
    (0x10B00, 0x10B35), (0x10B40, 0x10B55), (0x10B60, 0x10B72), (0x10B80, 0x10B91),
    (0x10C00, 0x10C48), (0x10C80, 0x10CB2), (0x10CC0, 0x10CF2), (0x10D00, 0x10D23),
    (0x10D4A, 0x10D65), (0x10D6F, 0x10D85), (0x10E80, 0x10EA9), (0x10EB0, 0x10EB1),
    (0x10EC2, 0x10EC4), (0x10F00, 0x10F1C), (0x10F27, 0x10F27), (0x10F30, 0x10F45),
    (0x10F70, 0x10F81), (0x10FB0, 0x10FC4), (0x10FE0, 0x10FF6), (0x11003, 0x11037),
    (0x11071, 0x11072), (0x11075, 0x11075), (0x11083, 0x110AF), (0x110D0, 0x110E8),
    (0x11103, 0x11126), (0x11144, 0x11144), (0x11147, 0x11147), (0x11150, 0x11172),
    (0x11176, 0x11176), (0x11183, 0x111B2), (0x111C1, 0x111C4), (0x111DA, 0x111DA),
    (0x111DC, 0x111DC), (0x11200, 0x11211), (0x11213, 0x1122B), (0x1123F, 0x11240),
    (0x11280, 0x11286), (0x11288, 0x11288), (0x1128A, 0x1128D), (0x1128F, 0x1129D),
    (0x1129F, 0x112A8), (0x112B0, 0x112DE), (0x11305, 0x1130C), (0x1130F, 0x11310),
    (0x11313, 0x11328), (0x1132A, 0x11330), (0x11332, 0x11333), (0x11335, 0x11339),
    (0x1133D, 0x1133D), (0x11350, 0x11350), (0x1135D, 0x11361), (0x11380, 0x11389),
    (0x1138B, 0x1138B), (0x1138E, 0x1138E), (0x11390, 0x113B5), (0x113B7, 0x113B7),
    (0x113D1, 0x113D1), (0x113D3, 0x113D3), (0x11400, 0x11434), (0x11447, 0x1144A),
    (0x1145F, 0x11461), (0x11480, 0x114AF), (0x114C4, 0x114C5), (0x114C7, 0x114C7),
    (0x11580, 0x115AE), (0x115D8, 0x115DB), (0x11600, 0x1162F), (0x11644, 0x11644),
    (0x11680, 0x116AA), (0x116B8, 0x116B8), (0x11700, 0x1171A), (0x11740, 0x11746),
    (0x11800, 0x1182B), (0x118A0, 0x118DF), (0x118FF, 0x11906), (0x11909, 0x11909),
    (0x1190C, 0x11913), (0x11915, 0x11916), (0x11918, 0x1192F), (0x1193F, 0x1193F),
    (0x11941, 0x11941), (0x119A0, 0x119A7), (0x119AA, 0x119D0), (0x119E1, 0x119E1),
    (0x119E3, 0x119E3), (0x11A00, 0x11A00), (0x11A0B, 0x11A32), (0x11A3A, 0x11A3A),
    (0x11A50, 0x11A50), (0x11A5C, 0x11A89), (0x11A9D, 0x11A9D), (0x11AB0, 0x11AF8),
    (0x11BC0, 0x11BE0), (0x11C00, 0x11C08), (0x11C0A, 0x11C2E), (0x11C40, 0x11C40),
    (0x11C72, 0x11C8F), (0x11D00, 0x11D06), (0x11D08, 0x11D09), (0x11D0B, 0x11D30),
    (0x11D46, 0x11D46), (0x11D60, 0x11D65), (0x11D67, 0x11D68), (0x11D6A, 0x11D89),
    (0x11D98, 0x11D98), (0x11EE0, 0x11EF2), (0x11F02, 0x11F02), (0x11F04, 0x11F10),
    (0x11F12, 0x11F33), (0x11FB0, 0x11FB0), (0x12000, 0x12399), (0x12480, 0x12543),
    (0x12F90, 0x12FF0), (0x13000, 0x1342F), (0x13441, 0x13446), (0x13460, 0x143FA),
    (0x14400, 0x14646), (0x16100, 0x1611D), (0x16800, 0x16A38), (0x16A40, 0x16A5E),
    (0x16A70, 0x16ABE), (0x16AD0, 0x16AED), (0x16B00, 0x16B2F), (0x16B40, 0x16B43),
    (0x16B63, 0x16B77), (0x16B7D, 0x16B8F), (0x16D40, 0x16D6C), (0x16E40, 0x16E7F),
    (0x16F00, 0x16F4A), (0x16F50, 0x16F50), (0x16F93, 0x16F9F), (0x16FE0, 0x16FE1),
    (0x16FE3, 0x16FE3), (0x17000, 0x187F7), (0x18800, 0x18CD5), (0x18CFF, 0x18D08),
    (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B122),
    (0x1B132, 0x1B132), (0x1B150, 0x1B152), (0x1B155, 0x1B155), (0x1B164, 0x1B167),
    (0x1B170, 0x1B2FB), (0x1BC00, 0x1BC6A), (0x1BC70, 0x1BC7C), (0x1BC80, 0x1BC88),
    (0x1BC90, 0x1BC99), (0x1D400, 0x1D454), (0x1D456, 0x1D49C), (0x1D49E, 0x1D49F),
    (0x1D4A2, 0x1D4A2), (0x1D4A5, 0x1D4A6), (0x1D4A9, 0x1D4AC), (0x1D4AE, 0x1D4B9),
    (0x1D4BB, 0x1D4BB), (0x1D4BD, 0x1D4C3), (0x1D4C5, 0x1D505), (0x1D507, 0x1D50A),
    (0x1D50D, 0x1D514), (0x1D516, 0x1D51C), (0x1D51E, 0x1D539), (0x1D53B, 0x1D53E),
    (0x1D540, 0x1D544), (0x1D546, 0x1D546), (0x1D54A, 0x1D550), (0x1D552, 0x1D6A5),
    (0x1D6A8, 0x1D6C0), (0x1D6C2, 0x1D6DA), (0x1D6DC, 0x1D6FA), (0x1D6FC, 0x1D714),
    (0x1D716, 0x1D734), (0x1D736, 0x1D74E), (0x1D750, 0x1D76E), (0x1D770, 0x1D788),
    (0x1D78A, 0x1D7A8), (0x1D7AA, 0x1D7C2), (0x1D7C4, 0x1D7CB), (0x1DF00, 0x1DF1E),
    (0x1DF25, 0x1DF2A), (0x1E030, 0x1E06D), (0x1E100, 0x1E12C), (0x1E137, 0x1E13D),
    (0x1E14E, 0x1E14E), (0x1E290, 0x1E2AD), (0x1E2C0, 0x1E2EB), (0x1E4D0, 0x1E4EB),
    (0x1E5D0, 0x1E5ED), (0x1E5F0, 0x1E5F0), (0x1E7E0, 0x1E7E6), (0x1E7E8, 0x1E7EB),
    (0x1E7ED, 0x1E7EE), (0x1E7F0, 0x1E7FE), (0x1E800, 0x1E8C4), (0x1E900, 0x1E943),
    (0x1E94B, 0x1E94B), (0x1EE00, 0x1EE03), (0x1EE05, 0x1EE1F), (0x1EE21, 0x1EE22),
    (0x1EE24, 0x1EE24), (0x1EE27, 0x1EE27), (0x1EE29, 0x1EE32), (0x1EE34, 0x1EE37),
    (0x1EE39, 0x1EE39), (0x1EE3B, 0x1EE3B), (0x1EE42, 0x1EE42), (0x1EE47, 0x1EE47),
    (0x1EE49, 0x1EE49), (0x1EE4B, 0x1EE4B), (0x1EE4D, 0x1EE4F), (0x1EE51, 0x1EE52),
    (0x1EE54, 0x1EE54), (0x1EE57, 0x1EE57), (0x1EE59, 0x1EE59), (0x1EE5B, 0x1EE5B),
    (0x1EE5D, 0x1EE5D), (0x1EE5F, 0x1EE5F), (0x1EE61, 0x1EE62), (0x1EE64, 0x1EE64),
    (0x1EE67, 0x1EE6A), (0x1EE6C, 0x1EE72), (0x1EE74, 0x1EE77), (0x1EE79, 0x1EE7C),
    (0x1EE7E, 0x1EE7E), (0x1EE80, 0x1EE89), (0x1EE8B, 0x1EE9B), (0x1EEA1, 0x1EEA3),
    (0x1EEA5, 0x1EEA9), (0x1EEAB, 0x1EEBB), (0x20000, 0x2A6DF), (0x2A700, 0x2B739),
    (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1), (0x2CEB0, 0x2EBE0), (0x2EBF0, 0x2EE5D),
    (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF),
];

#[inline]
fn is_qwen_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    // Reject non-alphabetic chars fast, then verify exact General_Category \p{L}
    // so Nl (e.g. Roman numerals) and Other_Alphabetic (Mn/Mc/So marks and circled letters) are excluded.
    if !c.is_alphabetic() {
        return false;
    }
    let cp = c as u32;
    if (0x4E00..=0x9FFF).contains(&cp) {
        return true;
    }
    UNICODE_LETTER_RANGES
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_qwen_number(c: char) -> bool {
    // Rust's char::is_numeric() matches Unicode General_Category Nd | Nl | No (\p{N}).
    c.is_numeric()
}

#[inline]
fn is_qwen_punct_or_sym(c: char) -> bool {
    !c.is_whitespace() && !is_qwen_letter(c) && !is_qwen_number(c)
}

/// Zero-regex hand-coded Qwen2/Qwen4 pre-tokenizer.
///
/// Implements exact branch-by-branch equivalence to the official tiktoken / HuggingFace Split regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// so BPE merges match HuggingFace Qwen2/Qwen4 token-for-token with zero regex dependency.
pub fn pretokenize_qwen(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut chunks = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if bytes[i] == b'\'' {
            let contr_len = if i + 2 < bytes.len() {
                let b1 = bytes[i + 1].to_ascii_lowercase();
                let b2 = bytes[i + 2].to_ascii_lowercase();
                if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                    Some(3)
                } else if matches!(b1, b's' | b't' | b'm' | b'd') {
                    Some(2)
                } else {
                    None
                }
            } else if i + 1 < bytes.len() {
                let b1 = bytes[i + 1].to_ascii_lowercase();
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    Some(2)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(len) = contr_len {
                // Matched suffixes are strictly ASCII, so i + len is always a UTF-8 boundary.
                chunks.push(&text[i..i + len]);
                i += len;
                continue;
            }
        }

        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 2. Optional non-newline non-letter non-number prefix + 1+ letters: [^\r\n\p{L}\p{N}]?\p{L}+
        if ch != '\r' && ch != '\n' && !is_qwen_letter(ch) && !is_qwen_number(ch) {
            let next_i = i + ch_len;
            if next_i < bytes.len() {
                let next_ch = text[next_i..].chars().next().unwrap();
                if is_qwen_letter(next_ch) {
                    let mut end = next_i + next_ch.len_utf8();
                    while end < bytes.len() {
                        let c = text[end..].chars().next().unwrap();
                        if is_qwen_letter(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        } else if is_qwen_letter(ch) {
            let mut end = i + ch_len;
            while end < bytes.len() {
                let c = text[end..].chars().next().unwrap();
                if is_qwen_letter(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Single Unicode numeric character: \p{N}
        if is_qwen_number(ch) {
            chunks.push(&text[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // 4. Optional single ASCII space + punct/symbol run + optional CR/LF:  ?[^\s\p{L}\p{N}]+[\r\n]*
        let mut j = if ch == ' ' { i + 1 } else { i };
        if j < bytes.len() {
            let first = text[j..].chars().next().unwrap();
            if is_qwen_punct_or_sym(first) {
                j += first.len_utf8();
                while j < bytes.len() {
                    let c = text[j..].chars().next().unwrap();
                    if is_qwen_punct_or_sym(c) {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                while j < bytes.len() {
                    let c = text[j..].chars().next().unwrap();
                    if c == '\r' || c == '\n' {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..j]);
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
        if ch.is_whitespace() {
            let mut ws_end = i;
            let mut last_ws_start = i;
            let mut last_nl_end = None;
            while ws_end < bytes.len() {
                let c = text[ws_end..].chars().next().unwrap();
                if !c.is_whitespace() {
                    break;
                }
                last_ws_start = ws_end;
                ws_end += c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(ws_end);
                }
            }
            if let Some(nl_end) = last_nl_end {
                // Branch 5: greedy up to the last \r or \n in the contiguous whitespace run.
                chunks.push(&text[i..nl_end]);
                i = nl_end;
            } else if ws_end == bytes.len() || last_ws_start == i {
                // EOF: Branch 6 consumes entire run; single ws before \S: Branch 7 consumes it.
                chunks.push(&text[i..ws_end]);
                i = ws_end;
            } else {
                // 2+ ws before \S: Branch 6 leaves the final single ws char for the next match.
                chunks.push(&text[i..last_ws_start]);
                i = last_ws_start;
            }
            continue;
        }

        unreachable!("pretokenize_qwen encountered unclassified char {:?}", ch);
    }

    chunks
}

const MAX_ENCODE_CHUNK_CACHE: usize = 8192;

#[inline]
fn write_merge_key(buf: &mut Vec<u8>, left: &[u8], right: &[u8]) {
    buf.clear();
    buf.reserve(8 + left.len() + right.len());
    buf.extend_from_slice(&(left.len() as u64).to_le_bytes());
    buf.extend_from_slice(left);
    buf.extend_from_slice(right);
}

#[derive(Debug, Clone)]
enum BpeBackend {
    /// HuggingFace `tokenizer.json` ByteLevel BPE (vocab + explicit merge ranks).
    HfByteLevel {
        vocab: AHashMap<Vec<u8>, u32>,
        id_to_bytes: AHashMap<u32, Vec<u8>>,
        merge_ranks: AHashMap<Vec<u8>, u32>,
        byte_fallback: [u32; 256],
    },
    /// Qwen `.tiktoken` base64 rank table (rank == token ID == merge priority).
    Tiktoken {
        encoder: AHashMap<Vec<u8>, u32>,
        decoder: AHashMap<u32, Vec<u8>>,
    },
    /// Deterministic byte-level fallback tokenizer for unit tests & mock mode without disk files.
    FallbackByte,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerFormat {
    HfTokenizerJson,
    Tiktoken,
    FallbackByte,
}

/// Pure-Rust Dual Tokenizer supporting HuggingFace `tokenizer.json`, Qwen `.tiktoken`,
/// and a lossless byte-level fallback for standalone testing.
#[derive(Debug, Clone)]
pub struct Sm75Tokenizer {
    backend: BpeBackend,
    special: SpecialTokens,
    /// IDs registered in `special` for atomic matching and `SpecialTokens` field tracking
    /// whose HuggingFace `added_tokens` entry has `"special": false` (so `skip_special_tokens=true`
    /// keeps them in decoded text, matching HF `tokenizers`).
    non_special_added_ids: HashSet<u32>,
    sorted_specials: Vec<(String, u32)>,
    vocab_size: usize,
    chat_template: Option<String>,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<HfMergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMergeEntry {
    PairStr(String),
    PairVec(Vec<String>),
}

impl Default for Sm75Tokenizer {
    fn default() -> Self {
        Self::fallback_byte()
    }
}

impl Sm75Tokenizer {
    /// Build a deterministic byte-level fallback tokenizer (IDs `0..=255` = raw bytes + Qwen4 special tokens).
    pub fn fallback_byte() -> Self {
        let special = SpecialTokens::qwen4_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        Self {
            backend: BpeBackend::FallbackByte,
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size: crate::QWEN4_VOCAB_SIZE,
            chat_template: None,
        }
    }

    /// Build a deterministic byte-level fallback tokenizer with Muse-Glimmer special tokens.
    pub fn fallback_muse() -> Self {
        let special = SpecialTokens::muse_glimmer_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        Self {
            backend: BpeBackend::FallbackByte,
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size: crate::special::MUSE_DFLASH_MASK_ID as usize + 1,
            chat_template: None,
        }
    }

    /// Load a tokenizer automatically from a model directory.
    ///
    /// Search order:
    /// 1. `tokenizer.json` (HuggingFace ByteLevel BPE)
    /// 2. `tiktoken.model` (Qwen4 official tiktoken base64 rank table)
    /// 3. `qwen.tiktoken` or any `*.tiktoken` file
    /// 4. `tokenizer-compat/tokenizer.json` (Qwen4 HuggingFace compatibility fallback)
    /// Also reads `tokenizer_config.json` (`added_tokens_decoder` + `chat_template`) and
    /// `chat_template.jinja` if present.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tok_json = dir.join("tokenizer.json");
        let tik_model = dir.join("tiktoken.model");
        let qwen_tik = dir.join("qwen.tiktoken");
        let compat_json = dir.join("tokenizer-compat").join("tokenizer.json");

        let mut tok = if tok_json.is_file() {
            Self::from_tokenizer_json(&tok_json)?
        } else if tik_model.is_file() {
            Self::from_tiktoken(&tik_model)?
        } else if qwen_tik.is_file() {
            Self::from_tiktoken(&qwen_tik)?
        } else {
            let mut found = None;
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("tiktoken") {
                        found = Some(p);
                        break;
                    }
                }
            }
            if let Some(p) = found {
                Self::from_tiktoken(&p)?
            } else if compat_json.is_file() {
                Self::from_tokenizer_json(&compat_json)?
            } else {
                return Err(Sm75Error::Tokenizer(format!(
                    "no tokenizer.json, tiktoken.model, *.tiktoken, or tokenizer-compat/tokenizer.json found in {}",
                    dir.display()
                )));
            }
        };

        // Apply authoritative added_tokens_decoder and optional chat_template from tokenizer_config.json.
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(decoder_map) =
                        v.get("added_tokens_decoder").and_then(|x| x.as_object())
                    {
                        if !decoder_map.is_empty() {
                            let mut parsed_entries: Vec<(u32, String, bool)> =
                                Vec::with_capacity(decoder_map.len());
                            for (id_str, info) in decoder_map {
                                if let (Ok(id), Some(content)) = (
                                    id_str.parse::<u32>(),
                                    info.get("content").and_then(|c| c.as_str()),
                                ) {
                                    let is_special = info
                                        .get("special")
                                        .and_then(|s| s.as_bool())
                                        .unwrap_or(true);
                                    parsed_entries.push((id, content.to_string(), is_special));
                                }
                            }
                            if !parsed_entries.is_empty() {
                                parsed_entries.sort_by_key(|(id, _, _)| *id);
                                tok.special.clear_tables();
                                tok.non_special_added_ids.clear();
                                let mut max_added_id = 0u32;
                                for (id, content, is_special) in parsed_entries {
                                    max_added_id = max_added_id.max(id);
                                    tok.special.register(&content, id);
                                    if !is_special {
                                        tok.non_special_added_ids.insert(id);
                                    }
                                }
                                tok.sorted_specials = tok.special.sorted_tokens_longest_first();
                                tok.vocab_size = tok.vocab_size.max(max_added_id as usize + 1);
                            }
                        }
                    }
                    if let Some(tpl) = v.get("chat_template").and_then(|x| x.as_str()) {
                        if !tpl.trim().is_empty() {
                            tok.chat_template = Some(tpl.to_string());
                        }
                    }
                }
            }
        }

        // Prefer standalone chat_template.jinja if present (at root or tokenizer-compat).
        for jinja_path in [
            dir.join("chat_template.jinja"),
            dir.join("tokenizer-compat").join("chat_template.jinja"),
        ] {
            if jinja_path.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&jinja_path) {
                    if !raw.trim().is_empty() {
                        tok.chat_template = Some(raw);
                        break;
                    }
                }
            }
        }

        Ok(tok)
    }

    /// Load HuggingFace `tokenizer.json` from a file path.
    pub fn from_tokenizer_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_tokenizer_json_str(&raw)
    }

    /// Parse HuggingFace `tokenizer.json` content directly from a JSON string.
    pub fn from_tokenizer_json_str(json: &str) -> Result<Self> {
        let parsed: HfTokenizerJson = serde_json::from_str(json)
            .map_err(|e| Sm75Error::Tokenizer(format!("failed to parse tokenizer.json: {e}")))?;

        let u2b = unicode_to_bytes_map();
        let b2u = bytes_to_unicode_table();
        let mut vocab = AHashMap::with_capacity(parsed.model.vocab.len());
        let mut id_to_bytes = AHashMap::with_capacity(parsed.model.vocab.len());
        let mut max_id = 0u32;

        for (piece, id) in &parsed.model.vocab {
            let raw = decode_bytelevel_piece(piece, &u2b);
            vocab.insert(raw.clone(), *id);
            id_to_bytes.insert(*id, raw);
            max_id = max_id.max(*id);
        }

        let mut byte_fallback = [0u32; 256];
        for b in 0u16..=255 {
            let key = [b as u8];
            if let Some(&id) = vocab.get(key.as_slice()) {
                byte_fallback[b as usize] = id;
            } else {
                let ch_str = b2u[b as usize].to_string();
                if let Some(&id) = parsed.model.vocab.get(&ch_str) {
                    byte_fallback[b as usize] = id;
                } else {
                    byte_fallback[b as usize] = b as u32;
                }
            }
        }

        let mut merge_ranks = AHashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let pair = match entry {
                HfMergeEntry::PairStr(s) => {
                    s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))
                }
                HfMergeEntry::PairVec(v) if v.len() == 2 => {
                    Some((v[0].clone(), v[1].clone()))
                }
                _ => None,
            };
            if let Some((left_s, right_s)) = pair {
                let left = decode_bytelevel_piece(&left_s, &u2b);
                let right = decode_bytelevel_piece(&right_s, &u2b);
                let mut key = Vec::with_capacity(8 + left.len() + right.len());
                write_merge_key(&mut key, &left, &right);
                merge_ranks.insert(key, rank as u32);
            }
        }

        let mut special = SpecialTokens::qwen4_default();
        let mut non_special_added_ids = HashSet::new();
        if parsed.added_tokens.iter().any(|t| t.special) {
            special.clear_tables();
        }
        for tok in parsed.added_tokens {
            max_id = max_id.max(tok.id);
            let is_ctrl = is_known_qwen_control_token(&tok.content)
                || is_known_muse_control_token(&tok.content);
            if tok.special || is_ctrl || special.id_of(&tok.content).is_some() {
                special.register(&tok.content, tok.id);
                if tok.special {
                    non_special_added_ids.remove(&tok.id);
                } else if is_ctrl {
                    non_special_added_ids.insert(tok.id);
                }
            } else {
                let raw = tok.content.as_bytes().to_vec();
                vocab.entry(raw.clone()).or_insert(tok.id);
                id_to_bytes.entry(tok.id).or_insert(raw);
            }
        }

        let sorted_specials = special.sorted_tokens_longest_first();
        let vocab_size = (max_id as usize + 1).max(vocab.len());

        Ok(Self {
            backend: BpeBackend::HfByteLevel {
                vocab,
                id_to_bytes,
                merge_ranks,
                byte_fallback,
            },
            special,
            non_special_added_ids,
            sorted_specials,
            vocab_size,
            chat_template: None,
        })
    }

    /// Load a Qwen `.tiktoken` base64 rank file from disk.
    pub fn from_tiktoken(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_tiktoken_str(&raw)
    }

    /// Parse Qwen `.tiktoken` rank lines (`<base64> <rank>`).
    pub fn from_tiktoken_str(content: &str) -> Result<Self> {
        let mut encoder = AHashMap::new();
        let mut decoder = AHashMap::new();
        let mut max_id = 0u32;

        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                Sm75Error::Tokenizer(format!("tiktoken line {}: missing token", line_idx + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                Sm75Error::Tokenizer(format!("tiktoken line {}: missing rank", line_idx + 1))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                Sm75Error::Tokenizer(format!(
                    "tiktoken line {}: invalid rank '{}': {}",
                    line_idx + 1,
                    rank_str,
                    e
                ))
            })?;
            let bytes = decode_base64(b64)?;
            encoder.insert(bytes.clone(), rank);
            decoder.insert(rank, bytes);
            max_id = max_id.max(rank);
        }

        if encoder.is_empty() {
            return Err(Sm75Error::Tokenizer(
                "tiktoken file contained no vocabulary entries".to_string(),
            ));
        }

        let special = SpecialTokens::qwen4_default();
        let sorted_specials = special.sorted_tokens_longest_first();
        let vocab_size = (max_id as usize + 1).max(encoder.len());

        Ok(Self {
            backend: BpeBackend::Tiktoken { encoder, decoder },
            special,
            non_special_added_ids: HashSet::new(),
            sorted_specials,
            vocab_size,
            chat_template: None,
        })
    }

    pub fn format(&self) -> TokenizerFormat {
        match self.backend {
            BpeBackend::HfByteLevel { .. } => TokenizerFormat::HfTokenizerJson,
            BpeBackend::Tiktoken { .. } => TokenizerFormat::Tiktoken,
            BpeBackend::FallbackByte => TokenizerFormat::FallbackByte,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.special.is_muse_glimmer()
    }

    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.special.stop_token_ids()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.special.is_stop_token(id)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn with_chat_template(mut self, template: impl Into<String>) -> Self {
        self.chat_template = Some(template.into());
        self
    }

    /// Encode text strictly as ordinary BPE tokens — NEVER emitting special control token IDs.
    ///
    /// Guarantees user-supplied strings like `<think>` or `<|im_end|>` cannot hijack
    /// chat boundaries or reasoning markers.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        if matches!(self.backend, BpeBackend::FallbackByte) {
            out.extend(text.as_bytes().iter().map(|&b| b as u32));
            return out;
        }
        let mut chunk_cache = AHashMap::new();
        let mut key_buf = Vec::new();
        self.encode_ordinary_into(text, &mut chunk_cache, &mut key_buf, &mut out);
        out
    }

    fn encode_ordinary_into<'a>(
        &self,
        text: &'a str,
        chunk_cache: &mut AHashMap<&'a str, Vec<u32>>,
        key_buf: &mut Vec<u8>,
        out: &mut Vec<u32>,
    ) {
        if text.is_empty() {
            return;
        }
        match &self.backend {
            BpeBackend::FallbackByte => {
                out.extend(text.as_bytes().iter().map(|&b| b as u32));
            }
            BpeBackend::HfByteLevel {
                vocab,
                merge_ranks,
                byte_fallback,
                ..
            } => {
                for chunk in pretokenize_qwen(text) {
                    let raw = chunk.as_bytes();
                    if let Some(&id) = vocab.get(raw) {
                        out.push(id);
                    } else if let Some(cached) = chunk_cache.get(chunk) {
                        out.extend_from_slice(cached);
                    } else {
                        let start = out.len();
                        self.bpe_hf_chunk(
                            raw,
                            vocab,
                            merge_ranks,
                            byte_fallback,
                            key_buf,
                            out,
                        );
                        if chunk_cache.len() < MAX_ENCODE_CHUNK_CACHE {
                            chunk_cache.insert(chunk, out[start..].to_vec());
                        }
                    }
                }
            }
            BpeBackend::Tiktoken { encoder, .. } => {
                for chunk in pretokenize_qwen(text) {
                    let raw = chunk.as_bytes();
                    if let Some(&id) = encoder.get(raw) {
                        out.push(id);
                    } else if let Some(cached) = chunk_cache.get(chunk) {
                        out.extend_from_slice(cached);
                    } else {
                        let start = out.len();
                        self.bpe_tiktoken_chunk(raw, encoder, out);
                        if chunk_cache.len() < MAX_ENCODE_CHUNK_CACHE {
                            chunk_cache.insert(chunk, out[start..].to_vec());
                        }
                    }
                }
            }
        }
    }

    /// Encode text, optionally recognizing registered special tokens when `allow_special == true`.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if !allow_special || text.is_empty() {
            return self.encode_ordinary(text);
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut chunk_cache = AHashMap::new();
        let mut key_buf = Vec::new();
        let mut pos = 0;
        let bytes = text.as_bytes();
        let mut literal_start = 0;

        while pos < bytes.len() {
            // Fast skip: all Qwen special tokens start with '<'
            if bytes[pos] == b'<' {
                let rem = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for (tok_str, tok_id) in &self.sorted_specials {
                    if rem.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
                if let Some((tok_len, tok_id)) = matched {
                    if pos > literal_start {
                        self.encode_ordinary_into(
                            &text[literal_start..pos],
                            &mut chunk_cache,
                            &mut key_buf,
                            &mut out,
                        );
                    }
                    out.push(tok_id);
                    pos += tok_len;
                    literal_start = pos;
                    continue;
                }
            }
            let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
        if literal_start < bytes.len() {
            self.encode_ordinary_into(
                &text[literal_start..],
                &mut chunk_cache,
                &mut key_buf,
                &mut out,
            );
        }
        out
    }

    fn bpe_hf_chunk(
        &self,
        raw: &[u8],
        vocab: &AHashMap<Vec<u8>, u32>,
        merge_ranks: &AHashMap<Vec<u8>, u32>,
        byte_fallback: &[u32; 256],
        key_buf: &mut Vec<u8>,
        out: &mut Vec<u32>,
    ) {
        if raw.is_empty() {
            return;
        }
        let mut spans: Vec<(usize, usize)> = (0..raw.len()).map(|i| (i, i + 1)).collect();
        if spans.len() > 1 {
            let mut pair_ranks: Vec<u32> = Vec::with_capacity(spans.len() - 1);
            for i in 0..spans.len() - 1 {
                write_merge_key(
                    key_buf,
                    &raw[spans[i].0..spans[i].1],
                    &raw[spans[i + 1].0..spans[i + 1].1],
                );
                pair_ranks.push(
                    merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX),
                );
            }
            while spans.len() > 1 {
                let mut best_idx = 0;
                let mut best_rank = u32::MAX;
                for (i, &rank) in pair_ranks.iter().enumerate() {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                spans[best_idx].1 = spans[best_idx + 1].1;
                spans.remove(best_idx + 1);
                pair_ranks.remove(best_idx);
                if best_idx > 0 {
                    write_merge_key(
                        key_buf,
                        &raw[spans[best_idx - 1].0..spans[best_idx - 1].1],
                        &raw[spans[best_idx].0..spans[best_idx].1],
                    );
                    pair_ranks[best_idx - 1] = merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX);
                }
                if best_idx < pair_ranks.len() {
                    write_merge_key(
                        key_buf,
                        &raw[spans[best_idx].0..spans[best_idx].1],
                        &raw[spans[best_idx + 1].0..spans[best_idx + 1].1],
                    );
                    pair_ranks[best_idx] = merge_ranks
                        .get(key_buf.as_slice())
                        .copied()
                        .unwrap_or(u32::MAX);
                }
            }
        }
        for &(start, end) in &spans {
            let piece = &raw[start..end];
            if let Some(&id) = vocab.get(piece) {
                out.push(id);
            } else {
                for &b in piece {
                    out.push(byte_fallback[b as usize]);
                }
            }
        }
    }

    fn bpe_tiktoken_chunk(
        &self,
        raw: &[u8],
        encoder: &AHashMap<Vec<u8>, u32>,
        out: &mut Vec<u32>,
    ) {
        if raw.is_empty() {
            return;
        }
        let mut parts: Vec<Vec<u8>> = raw.iter().map(|&b| vec![b]).collect();
        let mut merged_buf = Vec::with_capacity(32);
        while parts.len() > 1 {
            let mut best_idx = None;
            let mut best_rank = u32::MAX;
            for i in 0..parts.len() - 1 {
                merged_buf.clear();
                merged_buf.extend_from_slice(&parts[i]);
                merged_buf.extend_from_slice(&parts[i + 1]);
                if let Some(&rank) = encoder.get(&merged_buf) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(idx) => {
                    let right = parts.remove(idx + 1);
                    parts[idx].extend_from_slice(&right);
                }
                None => break,
            }
        }
        for piece in parts {
            if let Some(&id) = encoder.get(&piece) {
                out.push(id);
            } else {
                for b in piece {
                    if let Some(&id) = encoder.get([b].as_slice()) {
                        out.push(id);
                    } else {
                        out.push(b as u32);
                    }
                }
            }
        }
    }

    /// Resolve a single token ID into raw bytes (None if it is a special token or unknown).
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if self.special.is_special(id) {
            return None;
        }
        match &self.backend {
            BpeBackend::FallbackByte => {
                if id <= 255 {
                    Some(vec![id as u8])
                } else {
                    None
                }
            }
            BpeBackend::HfByteLevel { id_to_bytes, .. } => id_to_bytes.get(&id).cloned(),
            BpeBackend::Tiktoken { decoder, .. } => decoder.get(&id).cloned(),
        }
    }

    /// Decode a sequence of token IDs into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut byte_buf = Vec::new();

        for &id in ids {
            if let Some(sp) = self.special.str_of(id) {
                if !byte_buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&byte_buf));
                    byte_buf.clear();
                }
                if !skip_special_tokens || self.non_special_added_ids.contains(&id) {
                    out.push_str(sp);
                }
                continue;
            }
            if let Some(bytes) = self.token_bytes(id) {
                byte_buf.extend_from_slice(&bytes);
            }
        }
        if !byte_buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&byte_buf));
        }
        out
    }

    /// Create a UTF-8 safe incremental streaming decoder for SSE generation.
    pub fn streaming_decoder(&self, skip_special_tokens: bool) -> IncrementalTokenDecoder<'_> {
        IncrementalTokenDecoder {
            tokenizer: self,
            skip_special_tokens,
            pending_bytes: Vec::new(),
        }
    }
}

/// Incremental UTF-8 safe token-to-string decoder.
///
/// Buffers incomplete multi-byte UTF-8 sequences across BPE token boundaries so CJK
/// characters and emojis never produce premature replacement characters (`U+FFFD`).
pub struct IncrementalTokenDecoder<'a> {
    tokenizer: &'a Sm75Tokenizer,
    skip_special_tokens: bool,
    pending_bytes: Vec<u8>,
}

impl<'a> IncrementalTokenDecoder<'a> {
    pub fn push_tokens(&mut self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            self.push_single(id, &mut out);
        }
        out
    }

    pub fn push_token(&mut self, id: u32) -> String {
        let mut out = String::new();
        self.push_single(id, &mut out);
        out
    }

    fn push_single(&mut self, id: u32, out: &mut String) {
        if let Some(sp) = self.tokenizer.special.str_of(id) {
            self.flush_lossy_into(out);
            if !self.skip_special_tokens
                || self.tokenizer.non_special_added_ids.contains(&id)
            {
                out.push_str(sp);
            }
            return;
        }
        if let Some(bytes) = self.tokenizer.token_bytes(id) {
            self.pending_bytes.extend_from_slice(&bytes);
            self.drain_valid_utf8(out);
        }
    }

    fn drain_valid_utf8(&mut self, out: &mut String) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: `from_utf8` guarantees `..valid_up_to` is valid UTF-8.
                        let prefix = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("valid UTF-8 prefix");
                        out.push_str(prefix);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending_bytes.drain(..invalid_len);
                        }
                        None => {
                            // Incomplete trailing sequence — keep buffered for the next token.
                            break;
                        }
                    }
                }
            }
        }
    }

    fn flush_lossy_into(&mut self, out: &mut String) {
        if !self.pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.flush_lossy_into(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_qwen_matches_hf_qwen4_01_zh_reasoning() {
        let input = "甲、乙、丙三人中只有一人说了真话。甲说：'乙在说谎。' 乙说：'丙在说谎。' 丙说：'甲和乙都在说谎。' 请用简洁步骤推理出谁说了真话，并在最后一行给出结论。";
        let expected = vec![
            "甲",
            "、乙",
            "、丙三人中只有一人说了真话",
            "。甲说",
            "：'",
            "乙在说谎",
            "。'",
            " 乙说",
            "：'",
            "丙在说谎",
            "。'",
            " 丙说",
            "：'",
            "甲和乙都在说谎",
            "。'",
            " 请用简洁步骤推理出谁说了真话",
            "，并在最后一行给出结论",
            "。",
        ];
        let got = pretokenize_qwen(input);
        assert_eq!(got, expected);
        assert_eq!(got.concat(), input);
    }

    #[test]
    fn pretokenize_qwen_matches_hf_qwen4_06_json_tool_call() {
        let input = "Convert this user request into a single valid minified JSON object with keys `tool` ('deploy_service'), `arguments` (`env`, `replicas`, `gpu_arch`, `zero_spill`): 'Deploy 4 replicas to staging on sm_75 with zero_spill enabled.' Output JSON only.";
        let expected = vec![
            "Convert",
            " this",
            " user",
            " request",
            " into",
            " a",
            " single",
            " valid",
            " minified",
            " JSON",
            " object",
            " with",
            " keys",
            " `",
            "tool",
            "`",
            " ('",
            "deploy",
            "_service",
            "'),",
            " `",
            "arguments",
            "`",
            " (`",
            "env",
            "`,",
            " `",
            "replicas",
            "`,",
            " `",
            "gpu",
            "_arch",
            "`,",
            " `",
            "zero",
            "_spill",
            "`):",
            " '",
            "Deploy",
            " ",
            "4",
            " replicas",
            " to",
            " staging",
            " on",
            " sm",
            "_",
            "7",
            "5",
            " with",
            " zero",
            "_spill",
            " enabled",
            ".'",
            " Output",
            " JSON",
            " only",
            ".",
        ];
        let got = pretokenize_qwen(input);
        assert_eq!(got, expected);
        assert_eq!(got.concat(), input);
    }

    #[test]
    fn pretokenize_qwen_covers_all_seven_branches_and_roundtrips() {
        assert_eq!(pretokenize_qwen(""), Vec::<&str>::new());
        assert_eq!(
            pretokenize_qwen("don't DON'T it's I'M we'RE you'VE they'LL he'D"),
            vec![
                "don", "'t", " DON", "'T", " it", "'s", " I", "'M",
                " we", "'RE", " you", "'VE", " they", "'LL", " he", "'D",
            ]
        );
        assert_eq!(pretokenize_qwen(" 's"), vec![" '", "s"]);
        assert_eq!(pretokenize_qwen("foo!'s"), vec!["foo", "!'", "s"]);
        assert_eq!(pretokenize_qwen("'sfoo 'rebar 'r"), vec!["'s", "foo", " '", "rebar", " '", "r"]);
        assert_eq!(pretokenize_qwen("  a"), vec![" ", " a"]);
        assert_eq!(pretokenize_qwen("  4"), vec![" ", " ", "4"]);
        assert_eq!(pretokenize_qwen("\t\t\tfoo"), vec!["\t\t", "\tfoo"]);
        assert_eq!(pretokenize_qwen("\t!\n"), vec!["\t", "!\n"]);
        assert_eq!(pretokenize_qwen(" !\n  \n"), vec![" !\n", "  \n"]);
        assert_eq!(pretokenize_qwen("   \n\r  \nfoo"), vec!["   \n\r  \n", "foo"]);
        assert_eq!(pretokenize_qwen("   "), vec!["   "]);
        assert_eq!(pretokenize_qwen("a\n "), vec!["a", "\n", " "]);
        assert_eq!(pretokenize_qwen("ⅠⅡ42一二"), vec!["Ⅰ", "Ⅱ", "4", "2", "一二"]);
        assert_eq!(pretokenize_qwen("123\r\n  45"), vec!["1", "2", "3", "\r\n", " ", " ", "4", "5"]);
    }

    #[test]
    fn is_qwen_letter_excludes_other_alphabetic_and_nl() {
        for ch in ['Ⓐ', 'ⓩ', '\u{093E}', '\u{064E}', '\u{0E31}', 'Ⅰ', 'Ⅱ'] {
            assert!(
                !is_qwen_letter(ch),
                "expected non-\\p{{L}} char U+{:04X} to return false",
                ch as u32
            );
        }
        for ch in ['a', 'Z', 'é', 'ü', 'ñ', '一', '甲', 'Ж', 'д', 'Ω', 'α'] {
            assert!(
                is_qwen_letter(ch),
                "expected \\p{{L}} char U+{:04X} to return true",
                ch as u32
            );
        }
    }

    fn ref_bpe_hf_chunk(
        raw: &[u8],
        vocab: &AHashMap<Vec<u8>, u32>,
        merge_ranks: &AHashMap<(Vec<u8>, Vec<u8>), u32>,
        byte_fallback: &[u32; 256],
        out: &mut Vec<u32>,
    ) {
        if raw.is_empty() {
            return;
        }
        let mut parts: Vec<Vec<u8>> = raw.iter().map(|&b| vec![b]).collect();
        while parts.len() > 1 {
            let mut best_idx = None;
            let mut best_rank = u32::MAX;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = merge_ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(idx) => {
                    let right = parts.remove(idx + 1);
                    parts[idx].extend_from_slice(&right);
                }
                None => break,
            }
        }
        for piece in parts {
            if let Some(&id) = vocab.get(&piece) {
                out.push(id);
            } else {
                for b in piece {
                    out.push(byte_fallback[b as usize]);
                }
            }
        }
    }

    #[test]
    fn hf_bpe_incremental_and_cached_encode_match_reference_bit_for_bit() {
        let b2u = bytes_to_unicode_table();
        let enc_bl = |bytes: &[u8]| -> String {
            bytes.iter().map(|&b| b2u[b as usize]).collect()
        };

        let vocab_entries: Vec<(&[u8], u32)> = vec![
            (b"a".as_slice(), 10),
            (b"b".as_slice(), 11),
            (b"c".as_slice(), 12),
            (b"d".as_slice(), 13),
            (b"e".as_slice(), 14),
            (b"ab".as_slice(), 20),
            (b"bc".as_slice(), 21),
            (b"abc".as_slice(), 22),
            (b"abcd".as_slice(), 23),
            (b"de".as_slice(), 24),
            (b"cd".as_slice(), 25),
            (b"deploy".as_slice(), 26),
            ("中".as_bytes(), 30),
            ("文".as_bytes(), 31),
            ("中文".as_bytes(), 32),
            ("🚀".as_bytes(), 33),
        ];
        // Intentionally test distinct pair boundary ("ab","c") vs ("a","bc") and multi-byte/fallback merges.
        let merge_entries: Vec<(&[u8], &[u8])> = vec![
            (b"a".as_slice(), b"b".as_slice()),
            (b"b".as_slice(), b"c".as_slice()),
            (b"ab".as_slice(), b"c".as_slice()),
            (b"a".as_slice(), b"bc".as_slice()),
            (b"c".as_slice(), b"d".as_slice()),
            (b"abc".as_slice(), b"d".as_slice()),
            (b"d".as_slice(), b"e".as_slice()),
            ("中".as_bytes(), "文".as_bytes()),
            (b"deploy".as_slice(), b"_".as_slice()),
        ];

        let mut vocab_json = serde_json::Map::new();
        for &(raw, id) in &vocab_entries {
            vocab_json.insert(enc_bl(raw), serde_json::json!(id));
        }
        let merges_json: Vec<serde_json::Value> = merge_entries
            .iter()
            .map(|&(l, r)| serde_json::json!([enc_bl(l), enc_bl(r)]))
            .collect();
        let hf_json = serde_json::json!({
            "added_tokens": [
                {"id": 248045, "content": "<|im_start|>", "special": true},
                {"id": 248046, "content": "<|im_end|>", "special": true},
                {"id": 248068, "content": "<think>", "special": true},
                {"id": 248069, "content": "</think>", "special": true}
            ],
            "model": {
                "vocab": vocab_json,
                "merges": merges_json
            }
        })
        .to_string();

        let tok = Sm75Tokenizer::from_tokenizer_json_str(&hf_json).unwrap();
        let (vocab, byte_fallback) = match &tok.backend {
            BpeBackend::HfByteLevel {
                vocab,
                byte_fallback,
                ..
            } => (vocab, byte_fallback),
            _ => panic!("expected HfByteLevel backend"),
        };
        let mut ref_merges = AHashMap::new();
        for (rank, &(l, r)) in merge_entries.iter().enumerate() {
            ref_merges.insert((l.to_vec(), r.to_vec()), rank as u32);
        }

        let unit = concat!(
            "<|im_start|>user\n",
            "abcd abcde abcdab 中文测试 🚀 {\"tool\":\"deploy_service\",\"env\":\"staging\"} ",
            "\"fn main() { let x = abcd; }\"\n",
            "<think>中文 abcd</think><|im_end|>\n"
        );
        let prompt = unit.repeat(120); // > 16 KB repeated bilingual/code/JSON + special tokens
        assert!(prompt.len() > 16_384);

        // 1. Ordinary encoding matches uncached brute-force reference bit-for-bit.
        let mut expected_ord = Vec::new();
        for chunk in pretokenize_qwen(&prompt) {
            let raw = chunk.as_bytes();
            if let Some(&id) = vocab.get(raw) {
                expected_ord.push(id);
            } else {
                ref_bpe_hf_chunk(raw, vocab, &ref_merges, byte_fallback, &mut expected_ord);
            }
        }
        assert_eq!(tok.encode_ordinary(&prompt), expected_ord);
        assert_eq!(tok.encode(&prompt, false), expected_ord);

        // 2. Special-token encoding shares chunk cache across literal segments bit-identically.
        let mut expected_sp = Vec::new();
        let mut pos = 0;
        let mut lit_start = 0;
        while pos < prompt.len() {
            if prompt.as_bytes()[pos] == b'<' {
                let rem = &prompt[pos..];
                if let Some((sp_s, sp_id)) = tok
                    .sorted_specials
                    .iter()
                    .find(|(s, _)| rem.starts_with(s.as_str()))
                {
                    for chunk in pretokenize_qwen(&prompt[lit_start..pos]) {
                        let raw = chunk.as_bytes();
                        if let Some(&id) = vocab.get(raw) {
                            expected_sp.push(id);
                        } else {
                            ref_bpe_hf_chunk(
                                raw,
                                vocab,
                                &ref_merges,
                                byte_fallback,
                                &mut expected_sp,
                            );
                        }
                    }
                    expected_sp.push(*sp_id);
                    pos += sp_s.len();
                    lit_start = pos;
                    continue;
                }
            }
            pos += prompt[pos..].chars().next().unwrap().len_utf8();
        }
        if lit_start < prompt.len() {
            for chunk in pretokenize_qwen(&prompt[lit_start..]) {
                let raw = chunk.as_bytes();
                if let Some(&id) = vocab.get(raw) {
                    expected_sp.push(id);
                } else {
                    ref_bpe_hf_chunk(raw, vocab, &ref_merges, byte_fallback, &mut expected_sp);
                }
            }
        }
        assert_eq!(tok.encode(&prompt, true), expected_sp);
        assert!(expected_sp.contains(&248045));
        assert!(!expected_ord.contains(&248045));

        // 3. Pair-boundary key bijection check: ("ab","c") != ("a","bc").
        let mut k1 = Vec::new();
        let mut k2 = Vec::new();
        write_merge_key(&mut k1, b"ab", b"c");
        write_merge_key(&mut k2, b"a", b"bc");
        assert_ne!(k1, k2);
    }

    #[test]
    fn qwen38_added_tokens_non_special_think_and_tool_tags_atomic() {
        let b2u = bytes_to_unicode_table();
        let mut vocab = serde_json::Map::new();
        for b in 0u16..=255 {
            vocab.insert(b2u[b as usize].to_string(), serde_json::json!(b));
        }
        let hf_json = serde_json::json!({
            "added_tokens": [
                {"id": 248_044, "content": "<|endoftext|>", "special": true},
                {"id": 248_045, "content": "<|im_start|>", "special": true},
                {"id": 248_046, "content": "<|im_end|>", "special": true},
                {"id": 248_058, "content": "<tool_call>", "special": false},
                {"id": 248_059, "content": "</tool_call>", "special": false},
                {"id": 248_065, "content": "<tool_response>", "special": false},
                {"id": 248_066, "content": "</tool_response>", "special": false},
                {"id": 248_068, "content": "<think>", "special": false},
                {"id": 248_069, "content": "</think>", "special": false}
            ],
            "model": {
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string();

        let tok = Sm75Tokenizer::from_tokenizer_json_str(&hf_json).unwrap();
        let sp = tok.special_tokens();
        assert_eq!(sp.im_start, 248_045);
        assert_eq!(sp.im_end, 248_046);
        assert_eq!(sp.tool_call_start, 248_058);
        assert_eq!(sp.tool_call_end, 248_059);
        assert_eq!(sp.tool_response_start, 248_065);
        assert_eq!(sp.tool_response_end, 248_066);
        assert_eq!(sp.think_start, 248_068);
        assert_eq!(sp.think_end, 248_069);
        assert!(!sp.is_special(151_667));

        let prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let ids = tok.encode(prompt, true);
        let mut expected = vec![248_045];
        expected.extend("assistant\n".bytes().map(|b| b as u32));
        expected.extend([248_068, b'\n' as u32, b'\n' as u32, 248_069, b'\n' as u32, b'\n' as u32]);
        assert_eq!(ids, expected, "non-special <think> and </think> must encode atomically");

        // Anti-hijack: encode_ordinary must NEVER emit 248068/248069 for user text.
        let ord_ids = tok.encode_ordinary("<think></think>");
        assert!(!ord_ids.contains(&248_068));
        assert!(!ord_ids.contains(&248_069));

        // decode(false) preserves all tokens; decode(true) skips `special: true` (<|im_start|>)
        // while keeping `special: false` added tokens (<think>, </think>).
        assert_eq!(tok.decode(&ids, false), prompt);
        assert_eq!(tok.decode(&ids, true), "assistant\n<think>\n\n</think>\n\n");

        let mut dec_keep = tok.streaming_decoder(false);
        let mut out_keep = String::new();
        for id in &ids {
            out_keep.push_str(&dec_keep.push_token(*id));
        }
        out_keep.push_str(&dec_keep.finish());
        assert_eq!(out_keep, prompt);

        let mut dec_skip = tok.streaming_decoder(true);
        let mut out_skip = String::new();
        for id in &ids {
            out_skip.push_str(&dec_skip.push_token(*id));
        }
        out_skip.push_str(&dec_skip.finish());
        assert_eq!(out_skip, "assistant\n<think>\n\n</think>\n\n");
    }

    #[test]
    fn muse_glimmer_added_tokens_dual_eos_and_anti_hijack() {
        let b2u = bytes_to_unicode_table();
        let mut vocab = serde_json::Map::new();
        for b in 0u16..=255 {
            vocab.insert(b2u[b as usize].to_string(), serde_json::json!(b));
        }
        let hf_json = serde_json::json!({
            "added_tokens": [
                {"id": 200_000, "content": "<|begin_of_text|>", "special": true},
                {"id": 200_001, "content": "<|eot|>", "special": true},
                {"id": 200_008, "content": "<|end_of_text|>", "special": true},
                {"id": 200_018, "content": "<|finetune_right_pad|>", "special": true},
                {"id": 200_080, "content": "<|image_start|>", "special": true},
                {"id": 200_081, "content": "<|image_end|>", "special": true},
                {"id": 200_091, "content": "<|video|>", "special": true},
                {"id": 200_092, "content": "<|patch|>", "special": true},
                {"id": 201_818, "content": "<|dflash_mask|>", "special": true},
                {"id": 200_050, "content": "<|start|>", "special": false},
                {"id": 200_051, "content": "<|message|>", "special": false},
                {"id": 200_052, "content": "<|eom|>", "special": false}
            ],
            "model": {
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string();

        let tok = Sm75Tokenizer::from_tokenizer_json_str(&hf_json).unwrap();
        let sp = tok.special_tokens();
        assert!(tok.is_muse_glimmer());
        assert_eq!(sp.bos, Some(200_000));
        assert_eq!(sp.eot, Some(200_001));
        assert_eq!(sp.atem_eot, Some(200_008));
        assert_eq!(sp.pad, Some(200_018));
        assert_eq!(sp.image_start, Some(200_080));
        assert_eq!(sp.image_end, Some(200_081));
        assert_eq!(sp.vision_start, 200_080);
        assert_eq!(sp.vision_end, 200_081);
        assert_eq!(sp.video_token, Some(200_091));
        assert_eq!(sp.image_patch, Some(200_092));
        assert_eq!(sp.dflash_mask, Some(201_818));
        assert_eq!(sp.msg_start, Some(200_050));
        assert_eq!(sp.msg_sep, Some(200_051));
        assert_eq!(sp.eom, Some(200_052));

        // Dual EOS stop tokens: 200001 and 200008 ONLY (not stale Qwen defaults 151643/151645).
        assert_eq!(tok.stop_token_ids(), vec![200_001, 200_008]);
        assert!(tok.is_stop_token(200_001));
        assert!(tok.is_stop_token(200_008));
        assert!(!tok.is_stop_token(200_052));
        assert!(!tok.is_stop_token(151_643));
        assert!(!tok.is_stop_token(151_645));

        // Atomic encoding with allow_special=true and anti-hijack with encode_ordinary.
        let text = "<|begin_of_text|><|start|>assistant to=user<|message|>hi<|eot|>";
        let ids = tok.encode(text, true);
        assert_eq!(ids[0], 200_000);
        assert_eq!(ids[1], 200_050);
        assert!(ids.contains(&200_051));
        assert_eq!(ids.last().copied(), Some(200_001));
        assert_eq!(tok.decode(&ids, false), text);
        // special=true skipped; non-special framing tokens preserved on skip_special_tokens=true.
        assert_eq!(tok.decode(&ids, true), "<|start|>assistant to=user<|message|>hi");

        let ord = tok.encode_ordinary("<|start|><|message|><|eom|><|eot|><|end_of_text|>");
        for forbidden in [200_001, 200_008, 200_050, 200_051, 200_052] {
            assert!(!ord.contains(&forbidden));
        }

        // Qwen4 default tokenizer remains unaffected (200001/200008 are NOT stop tokens).
        let qtok = Sm75Tokenizer::fallback_byte();
        assert!(!qtok.is_muse_glimmer());
        assert!(!qtok.is_stop_token(200_001));
        assert!(!qtok.is_stop_token(200_008));
        assert!(qtok.is_stop_token(151_645));
        assert!(qtok.is_stop_token(151_643));
    }
}
