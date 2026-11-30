//! The Apache-2.0 DSpine block-causal drafter (arXiv 2609.36173; config.json + BF16 model.safetensors) ->
//! one gr8 pack per rank for the DSpine runtime (engine/runtime/dspine.cuh). Invoked via `g6load dspine`.
//!
//! Tensor-parallel split (NR divides the 8 KV heads; TP4 = 16 q heads, 2 KV heads, 3,072 MLP channels per rank):
//!   D.fc.gv               fc rows of this rank's output slice [HID/NR][taps x HID]
//!   D<j>.q.gv             q_proj rows of this rank's heads [NH/NR * HD][HID]
//!   D<j>.kv.gv            k_proj then v_proj rows of this rank's KV heads [2 * NKV/NR * HD][HID]
//!   D<j>.o.gv             o_proj columns of this rank's heads [HID][NH/NR * HD]           (partial, all-reduced)
//!   D<j>.gu.gv            gate_proj then up_proj rows of this rank's channels [2 * INTER/NR][HID]
//!   D<j>.down.gv          down_proj columns of this rank's channels [HID][INTER/NR]        (partial, all-reduced)
//!   D<j>.read.gv          layer j code-bridge readout R_j [code_size][HID]                 (replicated)
//!   D<j>.write.gv         layer j code-bridge write W_j [HID][code_rank]                   (replicated)
//!
//! Raw BF16 tensors (replicated across ranks):
//!   D.hidden_norm, D.norm [HID]; D<j>.in_norm, D<j>.post_norm [HID]; D<j>.q_norm, D<j>.k_norm [HD]
//!   D.br.gq [code_rank][code_size]       gate.weight (G_q)
//!   D.br.gp [code_rank][code_size]       predecessor_gate.weight (G_p)
//!   D.br.prev [code_rank][code_size]     prev.weight (A)
//!   D.br.gate_bias [code_rank]           gate.bias (b)
//!   D.br.w_last [HID][code_rank]         feature_write_weights[L-1] in BF16 for exact last-write refinement
//!   D.br.codebook [vocab][code_size]     fixed PCA-whitened transfer codebook C
//!
//! Weight record classes for --bf16: fc, attn, mlp, bridge_rw. Records default to MXFP8 (528 B/group);
//! listing a class in --bf16 writes BF16 records (512 B/group). No DynamicBlockConv tensors (DSpine uses
//! adjacent causal injection instead of block conv).

use crate::dflash2::{bf16_record, cols, dims_of, mxfp8_record, replicated, Dims, Pack, St, REF_NR};
use crate::exlr8::{self, bf16_bits, f16_to_f32, DecodedTensor, DenseRelease, StFile};
use crate::json::{self, Json};
use std::collections::BTreeMap;
use std::path::Path;

pub const VERSION: &str = "g6dspine-v1";
pub const CLASSES: [&str; 5] = ["fc", "attn", "mlp", "bridge_rw", "conv"];

/// D.meta fields for a DSpine drafter that taps `taps` target layers: 13 + taps (GLM-5.3: 19).
pub fn meta_fields(taps: usize) -> Vec<String> {
    let head = ["mask_id", "nr", "block", "layers", "window"].map(String::from);
    let tail = [
        "theta",
        "eps_bits",
        "code_size",
        "code_rank",
        "refine_topk",
        "bridge_eps_bits",
        "flags",
        "reserved",
    ]
    .map(String::from);
    head.into_iter().chain((0..taps).map(|i| format!("tl{i}"))).chain(tail).collect()
}

fn key<'a>(j: &'a Json, k: &str) -> Result<&'a Json, String> {
    j.get(k).ok_or(format!("config has no {k}"))
}

fn num(j: &Json, k: &str) -> Result<f64, String> {
    key(j, k)?.num().ok_or(format!("config {k} is not a number"))
}

fn get_or<'a>(j: &'a Json, k: &str, default: &'a Json) -> &'a Json {
    j.get(k).unwrap_or(default)
}

fn int(j: &Json, k: &str) -> Result<i64, String> {
    key(j, k)?.int().ok_or(format!("config {k} is not an integer"))
}

fn rope_theta(cfg: &Json) -> Result<f64, String> {
    if let Some(rp) = cfg.get("rope_parameters") {
        if let Some(t) = rp.get("rope_theta").and_then(|v| v.num()) {
            return Ok(t);
        }
    }
    num(cfg, "rope_theta")
}

fn window(cfg: &Json) -> Json {
    if get_or(cfg, "use_sliding_window", &Json::Bool(true)).truthy() {
        get_or(cfg, "sliding_window", &Json::Null).clone()
    } else {
        Json::Null
    }
}


fn has_conv(cfg: &Json) -> bool {
    cfg.get("dflash_config")
        .and_then(|d| d.get("conv_kernel_size"))
        .and_then(|v| v.int())
        == Some(2)
}

/// Validates a DSpine config against supported model geometry and bridge parameters.
pub fn check_config(cfg: &Json, dims: &Dims) -> Result<(), String> {
    let d = key(cfg, "dflash_config")?;
    for (k, v) in [
        ("hidden_size", dims.hid),
        ("head_dim", dims.hd),
        ("num_attention_heads", dims.nh),
        ("num_key_value_heads", dims.nkv),
        ("intermediate_size", dims.inter),
    ] {
        if num(cfg, k)? != v as f64 {
            return Err(format!(
                "config {k} = {}, this converter is written for {v}",
                json::dump_py(key(cfg, k)?)
            ));
        }
    }
    let causal = get_or(cfg, "is_causal", &Json::Bool(false)).truthy()
        || get_or(d, "draft_block_causal", &Json::Bool(false)).truthy();
    if !causal {
        return Err("dspine requires a block-causal drafter (is_causal / draft_block_causal = true)".into());
    }
    if get_or(cfg, "attention_bias", &Json::Bool(false)).truthy() {
        return Err("attention bias is not supported".into());
    }
    let bs = int(d, "block_size")?;
    if bs != 8 && bs != 16 {
        return Err(format!("dspine block_size = {bs}, expected 8 or 16"));
    }
    if num(cfg, "vocab_size")? != dims.vocab as f64 {
        return Err(format!("vocab must be GLM 5.3 ({})", dims.vocab));
    }
    if key(d, "target_layer_ids")?.arr().is_none_or(|a| a.is_empty()) {
        return Err("dflash_config target_layer_ids is not a list of target layers".into());
    }
    let br = key(d, "selected_prefix_code_bridge")?;
    let cs = int(br, "code_size")?;
    let rk = int(br, "rank")?;
    if cs <= 0 || cs % 32 != 0 || rk <= 0 || rk % 32 != 0 {
        return Err(format!("bridge code_size={cs}, rank={rk} must be positive multiples of 32"));
    }
    if has_conv(cfg) {
        let ck = int(d, "conv_kernel_size")?;
        let cg = int(d, "conv_group_size")?;
        if ck != 2 || cg != 16 || dims.hid % 16 != 0 {
            return Err(format!("dspine conv requires conv_kernel_size=2, conv_group_size=16 (got {ck}, {cg})"));
        }
    }
    if let Some(rf) = d.get("selected_prefix_last_write_refine") {
        let tk = int(rf, "head_topk")?;
        if !(1..=32).contains(&tk) {
            return Err(format!("last_write_refine head_topk={tk} must be 1..=32"));
        }
    }
    Ok(())
}

/// D.meta: int32 [13 + taps] in meta_fields order.
pub fn meta_values(cfg: &Json, nr: usize) -> Result<Vec<i32>, String> {
    let d = key(cfg, "dflash_config")?;
    let br = key(d, "selected_prefix_code_bridge")?;
    let as_i32 = |v: i64, what: &str| {
        i32::try_from(v).map_err(|_| format!("config {what} = {v} does not fit int32"))
    };
    let win = match window(cfg) {
        Json::Null if get_or(cfg, "use_sliding_window", &Json::Bool(true)).truthy() => {
            return Err("config has use_sliding_window but no sliding_window".into())
        }
        Json::Null => 0,
        w => w.int().ok_or("config sliding_window is not an integer")?,
    };
    let mut v = vec![
        int(d, "mask_token_id")?,
        nr as i64,
        int(d, "block_size")?,
        int(cfg, "num_hidden_layers")?,
        win,
    ];
    for t in key(d, "target_layer_ids")?.arr().unwrap_or(&[]) {
        v.push(t.int().ok_or("target_layer_ids must be integers")?);
    }
    let code_size = int(br, "code_size")?;
    let code_rank = int(br, "rank")?;
    let bridge_eps = get_or(br, "eps", &Json::Num(1e-6))
        .num()
        .ok_or("bridge eps is not a number")?;
    let (refine_topk, has_refine) = match d.get("selected_prefix_last_write_refine") {
        Some(rf) if !matches!(rf, Json::Null) => (int(rf, "head_topk")?, true),
        _ => (0, false),
    };
    let flags: i64 = 1 | if has_refine { 2 } else { 0 } | if has_conv(cfg) { 4 } else { 0 };
    v.push(rope_theta(cfg)?.trunc() as i64);
    v.push((num(cfg, "rms_norm_eps")? as f32).to_bits() as i32 as i64);
    v.extend([
        code_size,
        code_rank,
        refine_topk,
        (bridge_eps as f32).to_bits() as i32 as i64,
        flags,
        0,
    ]);
    let fields = meta_fields(v.len() - 13);
    v.into_iter().zip(&fields).map(|(x, k)| as_i32(x, k)).collect()
}


/// Abstract tensor source for DSpine packing (plain BF16 safetensors or baked-in EXLR8 release).
pub trait TensorSource {
    fn get(&self, name: &str, rows: Option<(usize, usize)>) -> Result<(Vec<u16>, Vec<usize>), String>;
    fn is_exlr8(&self) -> bool {
        false
    }
}

impl TensorSource for St {
    fn get(&self, name: &str, rows: Option<(usize, usize)>) -> Result<(Vec<u16>, Vec<usize>), String> {
        St::get(self, name, rows)
    }
}

/// Decoded EXLR8 drafter release (trellis/block/FP8 matrices decoded to BF16 + verbatim dense tensors).
pub struct Exlr8Source {
    tensors: BTreeMap<String, (Vec<u16>, Vec<usize>)>,
}

fn decoded_to_bf16(name: &str, t: DecodedTensor) -> Result<(Vec<u16>, Vec<usize>), String> {
    let vals: Vec<u16> = match t.dtype.as_str() {
        "BF16" => {
            if t.bytes.len() % 2 != 0 {
                return Err(format!("{name}: odd BF16 byte count {}", t.bytes.len()));
            }
            t.bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        }
        "F16" => {
            if t.bytes.len() % 2 != 0 {
                return Err(format!("{name}: odd F16 byte count {}", t.bytes.len()));
            }
            t.bytes
                .chunks_exact(2)
                .map(|c| bf16_bits(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                .collect()
        }
        "F32" => {
            if t.bytes.len() % 4 != 0 {
                return Err(format!("{name}: F32 byte count {} not multiple of 4", t.bytes.len()));
            }
            t.bytes
                .chunks_exact(4)
                .map(|c| bf16_bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        }
        "I64" | "I32" => return Ok((Vec::new(), t.shape)),
        other => return Err(format!("{name}: unsupported decoded dtype {other}")),
    };
    Ok((vals, t.shape))
}

impl Exlr8Source {
    /// Opens and decodes an EXLR8-encoded DSpine drafter directory (verifying matrix checksums).
    pub fn open(dir: &str) -> Result<Self, String> {
        let rel = DenseRelease::discover(dir)?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let mut tensors = BTreeMap::new();
        for entry in &rel.files {
            let f = StFile::open(&entry.path)?;
            let decoded = exlr8::decode_dense_file(&f, entry, true, true, threads)?;
            for (raw_name, dt) in decoded {
                let norm = raw_name.strip_prefix("model.").unwrap_or(&raw_name).to_string();
                let (vals, shape) = decoded_to_bf16(&norm, dt)?;
                if !vals.is_empty() || shape.is_empty() {
                    tensors.insert(norm, (vals, shape));
                }
            }
        }
        Ok(Self { tensors })
    }
}

impl TensorSource for Exlr8Source {
    fn get(&self, name: &str, rows: Option<(usize, usize)>) -> Result<(Vec<u16>, Vec<usize>), String> {
        let (vals, shape) = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("EXLR8 drafter missing tensor {name}"))?;
        let Some((lo, hi)) = rows else {
            return Ok((vals.clone(), shape.clone()));
        };
        if shape.is_empty() || lo > hi || hi > shape[0] {
            return Err(format!("{name}: row slice {lo}..{hi} out of range for shape {shape:?}"));
        }
        let stride: usize = shape[1..].iter().product();
        let mut out_shape = shape.clone();
        out_shape[0] = hi - lo;
        Ok((vals[lo * stride..hi * stride].to_vec(), out_shape))
    }

    fn is_exlr8(&self) -> bool {
        true
    }
}

/// Resolves `--src DIR`: accepts either a drafter directory directly or a model release containing `drafter/`.
pub fn resolve_src(src: &str) -> Result<String, String> {
    let has_direct_weights = Path::new(&format!("{src}/model.safetensors")).is_file()
        || DenseRelease::discover(src).is_ok();
    if Path::new(&format!("{src}/config.json")).is_file() && has_direct_weights {
        return Ok(src.to_string());
    }
    let embedded = format!("{src}/drafter");
    if Path::new(&format!("{embedded}/config.json")).is_file()
        && (Path::new(&format!("{embedded}/model.safetensors")).is_file()
            || DenseRelease::discover(&embedded).is_ok())
    {
        return Ok(embedded);
    }
    Err(format!(
        "{src}: expected DSpine config.json + model.safetensors (or EXLR8 release), or baked-in {embedded}/"
    ))
}

/// Fails fast when `dflash_config.shared_tap_gauge=true` is requested on a non-EXLR8 drafter.
pub fn check_source_gauge(cfg: &Json, is_exlr8: bool) -> Result<(), String> {
    let shared = cfg
        .get("dflash_config")
        .and_then(|d| d.get("shared_tap_gauge"))
        .is_some_and(Json::truthy);
    if shared && !is_exlr8 {
        return Err(
            "dflash_config.shared_tap_gauge=true requires an EXLR8-rotated drafter release (Hadamard gauge guard)"
                .into(),
        );
    }
    Ok(())
}

/// Converts rank `r` of `nr` from a plain safetensors source into `<out>/dspine.r<r>.{pack,manifest.json}`.
pub fn convert_rank(
    st: &St,
    cfg: &Json,
    dims: &Dims,
    nr: usize,
    r: usize,
    out: &str,
    bf16: &[String],
) -> Result<Json, String> {
    convert_rank_from(st, cfg, dims, nr, r, out, bf16)
}

/// Converts rank `r` of `nr` from any `TensorSource` (BF16 safetensors or EXLR8 release).
pub fn convert_rank_from<S: TensorSource>(
    st: &S,
    cfg: &Json,
    dims: &Dims,
    nr: usize,
    r: usize,
    out: &str,
    bf16: &[String],
) -> Result<Json, String> {
    let d = key(cfg, "dflash_config")?;
    let br = key(d, "selected_prefix_code_bridge")?;
    let Dims { hid, hd, .. } = *dims;
    let rep = replicated(dims, nr);
    let (sp, s) = if rep { (1, 0) } else { (nr, r) };
    let (nh, nkv, ni, nf) = (dims.nh / sp, dims.nkv / sp, dims.inter / sp, hid / sp);
    let n_layers = int(cfg, "num_hidden_layers")? as usize;
    let code_size = int(br, "code_size")? as usize;
    let code_rank = int(br, "rank")? as usize;

    let mut classes: Vec<String> = bf16.to_vec();
    classes.sort();
    classes.dedup();

    let mut meta = BTreeMap::new();
    let copy = |m: &mut BTreeMap<String, Json>, name: &str, v: &Json| {
        m.insert(name.to_string(), v.clone())
    };
    meta.insert("format_dspine".into(), Json::Str(VERSION.into()));
    meta.insert("nr".into(), Json::Int(nr as i64));
    copy(&mut meta, "block_size", key(d, "block_size")?);
    copy(&mut meta, "mask_token_id", key(d, "mask_token_id")?);
    copy(&mut meta, "target_layer_ids", key(d, "target_layer_ids")?);
    copy(&mut meta, "num_layers", key(cfg, "num_hidden_layers")?);
    meta.insert("sliding_window".into(), window(cfg));
    meta.insert("rope_theta".into(), Json::Num(rope_theta(cfg)?));
    copy(&mut meta, "rms_norm_eps", key(cfg, "rms_norm_eps")?);
    meta.insert("is_causal".into(), Json::Bool(true));
    meta.insert("code_size".into(), Json::Int(code_size as i64));
    meta.insert("code_rank".into(), Json::Int(code_rank as i64));
    meta.insert("bridge_eps".into(), get_or(br, "eps", &Json::Num(1e-6)).clone());
    let conv = has_conv(cfg);
    if conv {
        copy(&mut meta, "conv_kernel_size", key(d, "conv_kernel_size")?);
        copy(&mut meta, "conv_group_size", key(d, "conv_group_size")?);
    }
    if let Some(rf) = d.get("selected_prefix_last_write_refine") {
        copy(&mut meta, "refine_top_k", get_or(rf, "head_topk", &Json::Int(16)));
    }
    meta.insert(
        "bf16_classes".into(),
        Json::Arr(classes.iter().map(|c| Json::Str(c.clone())).collect()),
    );
    if rep {
        meta.insert("replicated_ks".into(), Json::Int(REF_NR as i64));
    }
    meta.insert(
        "source_format".into(),
        Json::Str(if st.is_exlr8() { "exlr8" } else { "safetensors" }.into()),
    );
    if d.get("shared_tap_gauge").is_some_and(Json::truthy) {
        meta.insert("shared_tap_gauge".into(), Json::Bool(true));
    }

    let mut w = Pack::new(format!("{out}/dspine.r{r}.pack"), r)?;
    let put_rec = |w: &mut Pack, name: &str, (a, shape): (Vec<u16>, Vec<usize>), cls: &str| -> Result<(), String> {
        if shape.len() != 2 || shape[0] % 16 != 0 || shape[1] % 32 != 0 {
            return Err(format!("{name}: shape {shape:?} is not [16 n, 32 m]"));
        }
        let (o, k) = (shape[0], shape[1]);
        let (rec, layout, rshape) = if classes.iter().any(|c| c == cls) {
            (bf16_record(&a, o, k)?, "bf16_gv_record[O/16][K/16][512]", vec![o / 16, k / 16, 512])
        } else {
            (mxfp8_record(&a, o, k)?, "mxfp8_gv_record[O/16][K/32][528]", vec![o / 16, k / 32, 528])
        };
        w.put(
            name,
            &rec,
            "u8",
            &rshape,
            vec![
                ("layout", Json::Str(layout.into())),
                ("rows", Json::Int(o as i64)),
                ("cols", Json::Int(k as i64)),
            ],
        )
    };
    let cat = |a: (Vec<u16>, Vec<usize>), b: (Vec<u16>, Vec<usize>)| {
        let mut v = a.0;
        v.extend(b.0);
        (v, vec![a.1[0] + b.1[0], a.1[1]])
    };
    let colslice = |(m, shape): (Vec<u16>, Vec<usize>), a: usize, b: usize| {
        (cols(&m, shape[1], a, b), vec![shape[0], b - a])
    };
    let squeeze0 = |(m, shape): (Vec<u16>, Vec<usize>)| -> Result<(Vec<u16>, Vec<usize>), String> {
        if shape.len() != 3 || shape[0] != 1 {
            return Err(format!("expected [1, O, K], got {shape:?}"));
        }
        Ok((m, vec![shape[1], shape[2]]))
    };

    let mv = meta_values(cfg, nr)?;
    let mb: Vec<u8> = mv.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fields = Json::Arr(meta_fields(mv.len() - 13).into_iter().map(Json::Str).collect());
    w.put("D.meta", &mb, "i32", &[mv.len()], vec![("fields", fields)])?;

    put_rec(&mut w, "D.fc.gv", st.get("fc.weight", Some((s * nf, (s + 1) * nf)))?, "fc")?;
    w.put_bf16("D.hidden_norm", st.get("hidden_norm.weight", None)?)?;
    w.put_bf16("D.norm", st.get("norm.weight", None)?)?;

    for j in 0..n_layers {
        let p = format!("layers.{j}.");
        let g = |n: &str, rows| st.get(&format!("{p}{n}"), rows);
        w.put_bf16(&format!("D{j}.in_norm"), g("input_layernorm.weight", None)?)?;
        w.put_bf16(&format!("D{j}.post_norm"), g("post_attention_layernorm.weight", None)?)?;
        w.put_bf16(&format!("D{j}.q_norm"), g("self_attn.q_norm.weight", None)?)?;
        w.put_bf16(&format!("D{j}.k_norm"), g("self_attn.k_norm.weight", None)?)?;
        if conv {
            put_rec(&mut w, &format!("D{j}.aconv.gv"), g("attention_conv.kernel_projection.weight", None)?, "conv")?;
            w.put_bf16(&format!("D{j}.aconv.base"), g("attention_conv.base_kernel", None)?)?;
            put_rec(&mut w, &format!("D{j}.mconv.gv"), g("mlp_conv.kernel_projection.weight", None)?, "conv")?;
            w.put_bf16(&format!("D{j}.mconv.base"), g("mlp_conv.base_kernel", None)?)?;
        }
        put_rec(
            &mut w,
            &format!("D{j}.q.gv"),
            g("self_attn.q_proj.weight", Some((s * nh * hd, (s + 1) * nh * hd)))?,
            "attn",
        )?;
        let kvr = Some((s * nkv * hd, (s + 1) * nkv * hd));
        put_rec(
            &mut w,
            &format!("D{j}.kv.gv"),
            cat(g("self_attn.k_proj.weight", kvr)?, g("self_attn.v_proj.weight", kvr)?),
            "attn",
        )?;
        if rep {
            let (o, ko) = (g("self_attn.o_proj.weight", None)?, dims.nh * hd / REF_NR);
            for v in 0..REF_NR {
                put_rec(
                    &mut w,
                    &format!("D{j}.o{v}.gv"),
                    (cols(&o.0, o.1[1], v * ko, (v + 1) * ko), vec![o.1[0], ko]),
                    "attn",
                )?;
            }
        } else {
            put_rec(
                &mut w,
                &format!("D{j}.o.gv"),
                colslice(g("self_attn.o_proj.weight", None)?, s * nh * hd, (s + 1) * nh * hd),
                "attn",
            )?;
        }
        let mr = Some((s * ni, (s + 1) * ni));
        put_rec(
            &mut w,
            &format!("D{j}.gu.gv"),
            cat(g("mlp.gate_proj.weight", mr)?, g("mlp.up_proj.weight", mr)?),
            "mlp",
        )?;
        if rep {
            let (dn, kd) = (g("mlp.down_proj.weight", None)?, dims.inter / REF_NR);
            for v in 0..REF_NR {
                put_rec(
                    &mut w,
                    &format!("D{j}.down{v}.gv"),
                    (cols(&dn.0, dn.1[1], v * kd, (v + 1) * kd), vec![dn.1[0], kd]),
                    "mlp",
                )?;
            }
        } else {
            put_rec(
                &mut w,
                &format!("D{j}.down.gv"),
                colslice(g("mlp.down_proj.weight", None)?, s * ni, (s + 1) * ni),
                "mlp",
            )?;
        }

        // Code Bridge per-layer readout R_j [code_size, HID] and write W_j [HID, code_rank]
        let read_j = if j + 1 < n_layers {
            squeeze0(st.get("selected_prefix_bridge.early_read_weights", Some((j, j + 1)))?)?
        } else {
            st.get("selected_prefix_bridge.read_weight", None)?
        };
        if read_j.1 != [code_size, hid] {
            return Err(format!("D{j}.read: shape {:?} != [{code_size}, {hid}]", read_j.1));
        }
        put_rec(&mut w, &format!("D{j}.read.gv"), read_j, "bridge_rw")?;

        let write_j = squeeze0(st.get("selected_prefix_bridge.feature_write_weights", Some((j, j + 1)))?)?;
        if write_j.1 != [hid, code_rank] {
            return Err(format!("D{j}.write: shape {:?} != [{hid}, {code_rank}]", write_j.1));
        }
        if j + 1 == n_layers {
            // Also keep W_{L-1} in raw BF16 (6.3 MB) for exact FP32 last-write refinement (W_last^T @ v_k and W_last^T @ W_last)
            w.put_bf16("D.br.w_last", write_j.clone())?;
        }
        put_rec(&mut w, &format!("D{j}.write.gv"), write_j, "bridge_rw")?;
    }

    // Shared Code Bridge projections (raw BF16, 3 MB total) + codebook [V, code_size]
    let gq = st.get("selected_prefix_bridge.gate.weight", None)?;
    let gp = st.get("selected_prefix_bridge.predecessor_gate.weight", None)?;
    let pv = st.get("selected_prefix_bridge.prev.weight", None)?;
    let gb = st.get("selected_prefix_bridge.gate.bias", None)?;
    let cb = st.get("selected_prefix_bridge.codebook", None)?;
    if gq.1 != [code_rank, code_size] || gp.1 != [code_rank, code_size] || pv.1 != [code_rank, code_size] {
        return Err(format!(
            "bridge gate/prev shapes {:?} / {:?} / {:?} != [{code_rank}, {code_size}]",
            gq.1, gp.1, pv.1
        ));
    }
    if gb.1 != [code_rank] {
        return Err(format!("bridge gate.bias shape {:?} != [{code_rank}]", gb.1));
    }
    if cb.1 != [dims.vocab as usize, code_size] {
        return Err(format!("bridge codebook shape {:?} != [{}, {code_size}]", cb.1, dims.vocab));
    }
    w.put_bf16("D.br.gq", gq)?;
    w.put_bf16("D.br.gp", gp)?;
    w.put_bf16("D.br.prev", pv)?;
    w.put_bf16("D.br.gate_bias", gb)?;
    w.put_bf16("D.br.codebook", cb)?;

    w.close(meta)
}

/// g6load dspine: --src DIR (config.json + model.safetensors, EXLR8 drafter dir, or model release with drafter/)
/// --out DIR [--nr 4] [--ranks 0,1] [--bf16 bridge_rw].
pub fn main(src: &str, out: &str, nr: usize, ranks: Option<&str>, bf16: &str) -> Result<(), String> {
    let dir = resolve_src(src)?;
    let cp = format!("{dir}/config.json");
    let cfg = json::parse(&std::fs::read_to_string(&cp).map_err(|e| format!("{cp}: {e}"))?)?;
    let dims = dims_of(&cfg)?;
    if nr < 1 || (replicated(dims, nr) && (dims.nkv % REF_NR != 0 || dims.nh % REF_NR != 0 || dims.inter % REF_NR != 0)) {
        return Err("--nr: 1 or more (one that does not divide the KV heads gives the replicated layout)".into());
    }
    let ranks: Vec<usize> = match ranks {
        Some(s) => s.split(",").map(|x| x.parse().map_err(|_| format!("--ranks {s}"))).collect::<Result<_, _>>()?,
        None => (0..nr).collect(),
    };
    if let Some(r) = ranks.iter().find(|&&r| r >= nr) {
        return Err(format!("rank {r} is not below --nr {nr}"));
    }
    let bf16: Vec<String> = bf16.split(",").filter(|x| !x.is_empty()).map(String::from).collect();
    if let Some(c) = bf16.iter().find(|c| !CLASSES.contains(&c.as_str())) {
        return Err(format!("--bf16: unknown class {c} (classes: {})", CLASSES.join(",")));
    }
    check_config(&cfg, dims)?;
    let use_exlr8 = !Path::new(&format!("{dir}/model.safetensors")).is_file();
    check_source_gauge(&cfg, use_exlr8)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    if use_exlr8 {
        let ex = Exlr8Source::open(&dir)?;
        for r in ranks {
            let t0 = std::time::Instant::now();
            let m = convert_rank_from(&ex, &cfg, dims, nr, r, out, &bf16)?;
            println!(
                "{{\"rank\": {r}, \"source\": \"exlr8\", \"tensors\": {}, \"bytes\": {}, \"seconds\": {:.1}}}",
                m.get("tensors").and_then(|t| t.arr()).map_or(0, |t| t.len()),
                m.get("pack_bytes").and_then(|b| b.int()).unwrap_or(0),
                t0.elapsed().as_secs_f64()
            );
        }
    } else {
        let st = St::open(&format!("{dir}/model.safetensors"))?;
        for r in ranks {
            let t0 = std::time::Instant::now();
            let m = convert_rank(&st, &cfg, dims, nr, r, out, &bf16)?;
            println!(
                "{{\"rank\": {r}, \"source\": \"safetensors\", \"tensors\": {}, \"bytes\": {}, \"seconds\": {:.1}}}",
                m.get("tensors").and_then(|t| t.arr()).map_or(0, |t| t.len()),
                m.get("pack_bytes").and_then(|b| b.int()).unwrap_or(0),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
