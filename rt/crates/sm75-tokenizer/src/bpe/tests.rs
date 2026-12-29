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
