//! Unit tests for `g6load dspine` pack conversion (src/dspine.rs).
use g6load::dflash2::{Dims, St};
use g6load::dspine;
use g6load::json::{self, Json};
use std::collections::BTreeMap;
use std::io::Write;

const SMALL: Dims = Dims { hid: 64, hd: 16, nh: 8, nkv: 4, inter: 128, vocab: 64 };

fn small_config() -> Json {
    json::parse(r#"{
        "architectures": ["DSpineDraftModel"],
        "attention_bias": false,
        "block_size": 16,
        "hidden_size": 64,
        "head_dim": 16,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "rms_norm_eps": 1e-5,
        "is_causal": true,
        "use_sliding_window": true,
        "sliding_window": 2048,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "dflash_config": {
            "block_size": 16,
            "draft_block_causal": true,
            "mask_token_id": 63,
            "target_layer_ids": [1, 3],
            "selected_prefix_code_bridge": {"code_size": 32, "rank": 32, "eps": 1e-6},
            "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1}
        }
    }"#).unwrap()
}

fn write_synthetic_st(path: &std::path::Path) {
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u16>)> = BTreeMap::new();
    let mk = |shape: Vec<usize>, seed: u32| -> (Vec<usize>, Vec<u16>) {
        let n: usize = shape.iter().product();
        let mut v = Vec::with_capacity(n);
        let mut s = seed.wrapping_add(1);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = (((s >> 16) & 0xffff) as f32 / 32768.0 - 1.0) * 0.25;
            v.push((f.to_bits() >> 16) as u16);
        }
        (shape, v)
    };
    tensors.insert("fc.weight".into(), mk(vec![64, 128], 1));
    tensors.insert("hidden_norm.weight".into(), mk(vec![64], 2));
    tensors.insert("norm.weight".into(), mk(vec![64], 3));
    for j in 0..2 {
        let p = format!("layers.{j}.");
        tensors.insert(format!("{p}input_layernorm.weight"), mk(vec![64], 10 + j));
        tensors.insert(format!("{p}post_attention_layernorm.weight"), mk(vec![64], 20 + j));
        tensors.insert(format!("{p}self_attn.q_norm.weight"), mk(vec![16], 30 + j));
        tensors.insert(format!("{p}self_attn.k_norm.weight"), mk(vec![16], 40 + j));
        tensors.insert(format!("{p}self_attn.q_proj.weight"), mk(vec![128, 64], 50 + j));
        tensors.insert(format!("{p}self_attn.k_proj.weight"), mk(vec![64, 64], 60 + j));
        tensors.insert(format!("{p}self_attn.v_proj.weight"), mk(vec![64, 64], 70 + j));
        tensors.insert(format!("{p}self_attn.o_proj.weight"), mk(vec![64, 128], 80 + j));
        tensors.insert(format!("{p}mlp.gate_proj.weight"), mk(vec![128, 64], 90 + j));
        tensors.insert(format!("{p}mlp.up_proj.weight"), mk(vec![128, 64], 100 + j));
        tensors.insert(format!("{p}mlp.down_proj.weight"), mk(vec![64, 128], 110 + j));
    }
    tensors.insert("selected_prefix_bridge.early_read_weights".into(), mk(vec![1, 32, 64], 200));
    tensors.insert("selected_prefix_bridge.read_weight".into(), mk(vec![32, 64], 201));
    tensors.insert("selected_prefix_bridge.feature_write_weights".into(), mk(vec![2, 64, 32], 202));
    tensors.insert("selected_prefix_bridge.gate.weight".into(), mk(vec![32, 32], 203));
    tensors.insert("selected_prefix_bridge.predecessor_gate.weight".into(), mk(vec![32, 32], 204));
    tensors.insert("selected_prefix_bridge.prev.weight".into(), mk(vec![32, 32], 205));
    tensors.insert("selected_prefix_bridge.gate.bias".into(), mk(vec![32], 206));
    tensors.insert("selected_prefix_bridge.codebook".into(), mk(vec![64, 32], 207));

    let mut hdr = BTreeMap::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in &tensors {
        let lo = data.len();
        for &u in vals {
            data.extend_from_slice(&u.to_le_bytes());
        }
        let hi = data.len();
        let mut entry = BTreeMap::new();
        entry.insert("dtype".into(), Json::Str("BF16".into()));
        entry.insert("shape".into(), Json::Arr(shape.iter().map(|&d| Json::Int(d as i64)).collect()));
        entry.insert("data_offsets".into(), Json::Arr(vec![Json::Int(lo as i64), Json::Int(hi as i64)]));
        hdr.insert(name.clone(), Json::Obj(entry));
    }
    let hb = json::dump_py(&Json::Obj(hdr)).into_bytes();
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&data).unwrap();
}

#[test]
fn packs_tp4_and_bf16_classes_cleanly() {
    let dir = std::env::temp_dir().join(format!("g6load-dspine-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let st_path = dir.join("model.safetensors");
    write_synthetic_st(&st_path);
    let cfg = small_config();
    dspine::check_config(&cfg, &SMALL).unwrap();
    let st = St::open(st_path.to_str().unwrap()).unwrap();

    // TP=4 MXFP8
    let out = dir.join("tp4");
    std::fs::create_dir_all(&out).unwrap();
    for r in 0..4 {
        let m = dspine::convert_rank(&st, &cfg, &SMALL, 4, r, out.to_str().unwrap(), &[]).unwrap();
        assert_eq!(m.get("format_dspine").and_then(|v| v.str()), Some(dspine::VERSION));
        assert_eq!(m.get("block_size").and_then(|v| v.int()), Some(16));
        assert_eq!(m.get("code_size").and_then(|v| v.int()), Some(32));
        let ts = m.get("tensors").and_then(|v| v.arr()).unwrap();
        let has = |n: &str| ts.iter().any(|t| t.get("name").and_then(|x| x.str()) == Some(n));
        for req in [
            "D.meta", "D.fc.gv", "D.hidden_norm", "D.norm",
            "D0.q.gv", "D0.kv.gv", "D0.o.gv", "D0.gu.gv", "D0.down.gv", "D0.read.gv", "D0.write.gv",
            "D1.q.gv", "D1.read.gv", "D1.write.gv",
            "D.br.w_last", "D.br.gq", "D.br.gp", "D.br.prev", "D.br.gate_bias", "D.br.codebook",
        ] {
            assert!(has(req), "missing tensor {req} on rank {r}");
        }
        assert!(!has("D0.aconv.gv"), "DSpine pack must not include conv tensors");
        // Verify bridge_rw is MXFP8 by default
        let r0 = ts.iter().find(|t| t.get("name").and_then(|x| x.str()) == Some("D0.read.gv")).unwrap();
        assert_eq!(r0.get("layout").and_then(|x| x.str()), Some("mxfp8_gv_record[O/16][K/32][528]"));
    }

    // Verify --bf16 bridge_rw switches read/write to BF16 records
    let out_bf = dir.join("tp4-bf16");
    std::fs::create_dir_all(&out_bf).unwrap();
    let m = dspine::convert_rank(&st, &cfg, &SMALL, 4, 0, out_bf.to_str().unwrap(), &["bridge_rw".into()]).unwrap();
    let ts = m.get("tensors").and_then(|v| v.arr()).unwrap();
    let r0 = ts.iter().find(|t| t.get("name").and_then(|x| x.str()) == Some("D0.read.gv")).unwrap();
    assert_eq!(r0.get("layout").and_then(|x| x.str()), Some("bf16_gv_record[O/16][K/16][512]"));

    // Verify non-causal config is refused
    let mut bad = cfg.clone();
    if let Json::Obj(ref mut map) = bad {
        map.insert("is_causal".into(), Json::Bool(false));
        if let Some(Json::Obj(ref mut dc)) = map.get_mut("dflash_config") {
            dc.insert("draft_block_causal".into(), Json::Bool(false));
        }
    }
    assert!(dspine::check_config(&bad, &SMALL).unwrap_err().contains("block-causal"));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn packs_tp4_with_causal_conv() {
    let dir = std::env::temp_dir().join(format!("g6load-dspine-conv-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let st_path = dir.join("model.safetensors");
    // Build synthetic safetensors WITH attention_conv and mlp_conv
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u16>)> = BTreeMap::new();
    let mk = |shape: Vec<usize>, seed: u32| -> (Vec<usize>, Vec<u16>) {
        let n: usize = shape.iter().product();
        let mut v = Vec::with_capacity(n);
        let mut s = seed.wrapping_add(1);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = (((s >> 16) & 0xffff) as f32 / 32768.0 - 1.0) * 0.25;
            v.push((f.to_bits() >> 16) as u16);
        }
        (shape, v)
    };
    tensors.insert("fc.weight".into(), mk(vec![64, 128], 1));
    tensors.insert("hidden_norm.weight".into(), mk(vec![64], 2));
    tensors.insert("norm.weight".into(), mk(vec![64], 3));
    for j in 0..2 {
        let p = format!("layers.{j}.");
        tensors.insert(format!("{p}input_layernorm.weight"), mk(vec![64], 10 + j));
        tensors.insert(format!("{p}post_attention_layernorm.weight"), mk(vec![64], 20 + j));
        tensors.insert(format!("{p}self_attn.q_norm.weight"), mk(vec![16], 30 + j));
        tensors.insert(format!("{p}self_attn.k_norm.weight"), mk(vec![16], 40 + j));
        tensors.insert(format!("{p}self_attn.q_proj.weight"), mk(vec![128, 64], 50 + j));
        tensors.insert(format!("{p}self_attn.k_proj.weight"), mk(vec![64, 64], 60 + j));
        tensors.insert(format!("{p}self_attn.v_proj.weight"), mk(vec![64, 64], 70 + j));
        tensors.insert(format!("{p}self_attn.o_proj.weight"), mk(vec![64, 128], 80 + j));
        tensors.insert(format!("{p}mlp.gate_proj.weight"), mk(vec![128, 64], 90 + j));
        tensors.insert(format!("{p}mlp.up_proj.weight"), mk(vec![128, 64], 100 + j));
        tensors.insert(format!("{p}mlp.down_proj.weight"), mk(vec![64, 128], 110 + j));
        // conv_group_size=16, hid=64 -> G=4 -> 2*2*4 = 16 rows x 64 cols
        tensors.insert(format!("{p}attention_conv.kernel_projection.weight"), mk(vec![16, 64], 120 + j));
        tensors.insert(format!("{p}attention_conv.base_kernel"), mk(vec![2, 2, 64], 130 + j));
        tensors.insert(format!("{p}mlp_conv.kernel_projection.weight"), mk(vec![16, 64], 140 + j));
        tensors.insert(format!("{p}mlp_conv.base_kernel"), mk(vec![2, 2, 64], 150 + j));
    }
    tensors.insert("selected_prefix_bridge.early_read_weights".into(), mk(vec![1, 32, 64], 200));
    tensors.insert("selected_prefix_bridge.read_weight".into(), mk(vec![32, 64], 201));
    tensors.insert("selected_prefix_bridge.feature_write_weights".into(), mk(vec![2, 64, 32], 202));
    tensors.insert("selected_prefix_bridge.gate.weight".into(), mk(vec![32, 32], 203));
    tensors.insert("selected_prefix_bridge.predecessor_gate.weight".into(), mk(vec![32, 32], 204));
    tensors.insert("selected_prefix_bridge.prev.weight".into(), mk(vec![32, 32], 205));
    tensors.insert("selected_prefix_bridge.gate.bias".into(), mk(vec![32], 206));
    tensors.insert("selected_prefix_bridge.codebook".into(), mk(vec![64, 32], 207));

    let mut hdr = BTreeMap::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in &tensors {
        let lo = data.len();
        for &u in vals { data.extend_from_slice(&u.to_le_bytes()); }
        let hi = data.len();
        let mut entry = BTreeMap::new();
        entry.insert("dtype".into(), Json::Str("BF16".into()));
        entry.insert("shape".into(), Json::Arr(shape.iter().map(|&d| Json::Int(d as i64)).collect()));
        entry.insert("data_offsets".into(), Json::Arr(vec![Json::Int(lo as i64), Json::Int(hi as i64)]));
        hdr.insert(name.clone(), Json::Obj(entry));
    }
    let hb = json::dump_py(&Json::Obj(hdr)).into_bytes();
    let mut f = std::fs::File::create(&st_path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&data).unwrap();

    let mut cfg = small_config();
    if let Json::Obj(ref mut map) = cfg {
        if let Some(Json::Obj(ref mut dc)) = map.get_mut("dflash_config") {
            dc.insert("conv_kernel_size".into(), Json::Int(2));
            dc.insert("conv_group_size".into(), Json::Int(16));
        }
    }
    dspine::check_config(&cfg, &SMALL).unwrap();
    let mv = dspine::meta_values(&cfg, 4).unwrap();
    assert_eq!(mv[mv.len() - 2], 7, "flags must be 1|2|4=7 when causal conv is enabled");
    let st = St::open(st_path.to_str().unwrap()).unwrap();
    let out = dir.join("tp4");
    std::fs::create_dir_all(&out).unwrap();
    let m = dspine::convert_rank(&st, &cfg, &SMALL, 4, 0, out.to_str().unwrap(), &[]).unwrap();
    let ts = m.get("tensors").and_then(|v| v.arr()).unwrap();
    let has = |n: &str| ts.iter().any(|t| t.get("name").and_then(|x| x.str()) == Some(n));
    for req in ["D0.aconv.gv", "D0.aconv.base", "D0.mconv.gv", "D0.mconv.base", "D1.aconv.gv", "D1.mconv.base"] {
        assert!(has(req), "missing conv tensor {req}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
