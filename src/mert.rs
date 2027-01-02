//! MERT-v2-FullSong (M-A-P): sound at 24 kHz -> 1024 numbers 25 times a second. Log-mel rows, three stages of ConvNeXt layers with a response norm that bring 100 frames a second down to 25, and 24
//! Conformer blocks. It hears for SheetSage2 (`score.rs`: a mix of all its states) and for the heads people made that read a recording's codes (`ears.rs`: the state behind one block).

use std::collections::BTreeMap;

use korat_plugin::model::{At, Conv, Convolved, Field, Maker, Ops, Plan, Tensors};
use korat_plugin::nets::turns;
use korat_plugin::{Error, Json, Result, bail, json};
use serde::{Deserialize, Serialize};

pub const RATE: usize = 24_000;
const HOP: usize = 240;
const MELS: usize = 128;
pub const DIM: usize = 1024;
pub const ROWS_A_SECOND: usize = 25;
/// Rows lie so far apart while blocks add to them: at 4096 bytes they would fall on one another in the cache.
pub const LD: usize = DIM + 32;
/// Rows it hears at a time: those of 300 seconds.
const LONGEST: usize = 300 * ROWS_A_SECOND;
const WIDTH: [usize; 3] = [128, 512, DIM];
const DEPTH: [usize; 3] = [3, 4, 5];

// ---------------- names ----------------
/// A tensor of MERT-v2-FullSong or of SheetSage2, whoever wrote the file (their own, the merged snapshot, a GGUF) -> the snapshot's name ("encoder.layers.0 ..", "decoder.layers.0 ..").
pub fn canonical(own: &str) -> Option<String> {
    if ["layers.", "subsampling_module.", "feature_extractor."].iter().any(|p| own.starts_with(p)) { return Some(format!("encoder.{own}")); }
    if ["encoder.", "decoder.", "adapter.", "layer_weight", "token_embedding.", "encoder_projection."].iter().any(|p| own.starts_with(p)) { return Some(own.into()); }
    const WHOLE: [(&str, &str); 7] = [
        ("enc.mel.stft_window", "encoder.feature_extractor.spectrogram.window"), ("enc.mel.filterbank", "encoder.feature_extractor.mel_scale.fb"), ("enc.mel.mean", "encoder.feature_extractor.mel_mean"),
        ("enc.mel.std", "encoder.feature_extractor.mel_std"), ("enc.layer_w", "layer_weight"), ("dec.tok_embd", "token_embedding.weight"), ("dec.pos_embd", "decoder.embed_positions.weight"),
    ];
    let (head, end) = own.rsplit_once('.')?;
    if let Some(w) = WHOLE.iter().find(|w| w.0 == own || (w.0 == head && end == "weight")) { return Some(w.1.into()); }
    match head { "enc.proj" => return Some(format!("encoder_projection.{end}")), "dec.norm_embd" => return Some(format!("decoder.layernorm_embedding.{end}")), _ => {} }
    let part = match head.rsplit_once('.')?.1 {
        "dw" => "depthwise_block.1", "norm" => "pointwise_block.0", "pw_up" => "pointwise_block.1", "grn" => "pointwise_block.3", "pw_down" => "pointwise_block.4", "down_norm" => "resampling_layer.0",
        "down_conv" => "resampling_layer.2", "ffn1_norm" => "ffn1_layer_norm", "ffn1_up" => "ffn1.w_1", "ffn1_down" => "ffn1.w_2", "ffn2_norm" => "ffn2_layer_norm", "ffn2_up" => "ffn2.w_1",
        "ffn2_down" => "ffn2.w_2", "attn_norm" => "attn_layer_norm", "attn_q" => "attn.query_proj", "attn_k" => "attn.key_proj", "attn_v" => "attn.value_proj", "attn_output" => "attn.out_proj",
        "conv_norm" => "conv_module.layer_norm", "conv_pw1" => "conv_module.conv_block.1", "conv_dw" => "conv_module.conv_block.3", "conv_dw_norm" => "conv_module.conv_block.4.1",
        "conv_pw2" => "conv_module.conv_block.6", "final_norm" => "final_layer_norm", "self_attn_norm" => "self_attn_layer_norm", "self_attn_q" => "self_attn.q_proj", "self_attn_k" => "self_attn.k_proj",
        "self_attn_v" => "self_attn.v_proj", "self_attn_output" => "self_attn.out_proj", "cross_attn_norm" => "encoder_attn_layer_norm", "cross_attn_q" => "encoder_attn.q_proj",
        "cross_attn_k" => "encoder_attn.k_proj", "cross_attn_v" => "encoder_attn.v_proj", "cross_attn_output" => "encoder_attn.out_proj", "ffn_up" => "fc1", "ffn_down" => "fc2",
        _ => return None,
    };
    let p: Vec<&str> = head.split('.').collect();
    let of = match p[..] {
        ["enc", "sub", s, "cnx", l, _] => format!("encoder.subsampling_module.{s}.convnext_layers.{l}"),
        ["enc", "sub", s, _] => format!("encoder.subsampling_module.{s}"),
        ["enc", "blk", l, _] => format!("encoder.layers.{l}"),
        ["dec", "blk", l, _] => format!("decoder.layers.{l}"),
        _ => return None,
    };
    Some(format!("{of}.{part}.{end}"))
}

/// A file's tensors by those names, where it lies, and what the request calls it.
pub struct Names<'a> { pub st: &'a Tensors, pub path: &'a str, pub file: &'a str, of: BTreeMap<String, &'a str> }
impl<'a> Names<'a> {
    pub fn of(st: &'a Tensors, path: &'a str, file: &'a str) -> Names<'a> {
        let mut of = BTreeMap::new();
        for own in st.shapes.keys() { if let Some(n) = canonical(own) { of.entry(n).or_insert(&own[..]); } }
        Names { st, path, file, of }
    }
    pub fn has(&self, n: &str) -> bool { self.of.contains_key(n) }
    pub fn tensor(&self, n: &str) -> Result<&'a str> { self.of.get(n).copied().ok_or_else(|| Error::new(format!("{}: no {n}", self.path))) }
    pub fn matrix(&self, n: &str) -> Result<&'a str> { let t = self.tensor(&format!("{n}.weight"))?; Ok(t.strip_suffix(".weight").unwrap_or(t)) }
    pub fn values(&self, n: &str) -> usize { self.of.get(n).and_then(|t| self.st.shapes.get(*t)).map_or(0, |s| s.iter().product()) }
    pub fn mert(&self) -> bool { self.has("encoder.layers.0.ffn1.w_1.weight") }
    pub fn sheet(&self) -> bool { ["decoder.layers.0.encoder_attn.q_proj.weight", "layer_weight", "encoder_projection.weight"].iter().all(|n| self.has(n)) }
}

/// How a matrix of an encoder is asked for (`Maker::matrix_told`).
pub fn told(file: &str, of: &[&str], lay: &str, pad: bool, bias: bool) -> Json { json!({"file": file, "of": of, "lay": lay, "pad": pad, "bias": bias}) }

// ---------------- the network ----------------
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Mert { pub layers: usize }

fn n(s: &str) -> At { At::from(format!("mert.{s}").as_str()) }
impl Mert {
    /// Its parts of the model. adapters: of a SheetSage2 that is a LoRA on its attention, the pairs of tensors and their factor, block by block and matrix by matrix.
    pub fn load(m: &mut Maker, st: &Names, adapters: Option<&Names>) -> Result<Mert> {
        let layers = (0..).take_while(|l| st.has(&format!("encoder.layers.{l}.ffn1.w_1.weight"))).count();
        let of = |x: &str| st.tensor(&format!("encoder.{x}"));
        let sized = |x: &str, want: usize| if st.values(&format!("encoder.{x}")) == want { of(x) } else { bail!("{}: {x} is not of the size known here", st.path) };
        for (name, x, size) in [("window", "spectrogram.window", 2048), ("bank", "mel_scale.fb", 1025 * MELS), ("mean", "mel_mean", MELS), ("std", "mel_std", MELS)] { m.vector(&format!("mert.{name}"), st.file, sized(&format!("feature_extractor.{x}"), size)?, 0); }
        // ---- the stages in front, on planes
        for s in 0..3 {
            let (p, c) = (format!("subsampling_module.{s}."), WIDTH[s]);
            if s > 0 {
                let i = WIDTH[s - 1];
                for e in ["weight", "bias"] { m.planes(&format!("mert.s{s}.{e}"), st.file, sized(&format!("{p}resampling_layer.0.{e}"), i)?); }
                sized(&format!("{p}resampling_layer.2.weight"), c * i * 2)?;
                m.conv_of(&format!("mert.s{s}.conv"), st.file, &[st.matrix(&format!("encoder.{p}resampling_layer.2"))?], Convolved { stride: 2, ..Convolved::default() });
            }
            for l in 0..DEPTH[s] {
                let (q, to) = (format!("{p}convnext_layers.{l}."), format!("mert.s{s}.{l}"));
                sized(&format!("{q}depthwise_block.1.weight"), 7 * c)?;
                m.depthwise(&format!("{to}.dw"), st.file, st.matrix(&format!("encoder.{q}depthwise_block.1"))?);
                for (name, x, size) in [("n", "0", c), ("g", "3", 4 * c)] { for e in ["weight", "bias"] { m.planes(&format!("{to}.{name}.{e}"), st.file, sized(&format!("{q}pointwise_block.{x}.{e}"), size)?); } }
                for (name, x) in [("up", "1"), ("down", "4")] {
                    sized(&format!("{q}pointwise_block.{x}.weight"), 4 * c * c)?;
                    m.conv_of(&format!("{to}.{name}"), st.file, &[st.matrix(&format!("encoder.{q}pointwise_block.{x}"))?], Convolved::default());
                }
            }
        }
        m.padded("mert.one", &vec![1.0; DIM]);
        m.data("mert.half", &vec![0.5; DIM]);
        let turn = turns(1e4, 64);
        m.data("mert.turns", &(0..LONGEST).flat_map(|r| turn.iter().flat_map(move |f| { let a = f64::from(r as f32 * f); [a.cos() as f32, a.sin() as f32] })).collect::<Vec<_>>());
        // ---- the blocks
        for i in 0..layers {
            let (b, to) = (format!("layers.{i}."), |x: &str| format!("mert.{i}.{x}"));
            for (name, x, size) in [
                ("up1", "ffn1.w_1", 4 * DIM * DIM), ("down1", "ffn1.w_2", 4 * DIM * DIM), ("glu", "conv_module.conv_block.1", 2 * DIM * DIM), ("point", "conv_module.conv_block.6", DIM * DIM), ("up2", "ffn2.w_1", 4 * DIM * DIM),
                ("down2", "ffn2.w_2", 4 * DIM * DIM),
            ] {
                sized(&format!("{b}{x}.weight"), size)?;
                m.matrix_told(&to(name), told(st.file, &[st.matrix(&format!("encoder.{b}{x}"))?], "plain", true, true));
            }
            for (name, x) in [("n1", "ffn1_layer_norm"), ("nc", "conv_module.layer_norm"), ("l", "conv_module.conv_block.4.1"), ("n2", "ffn2_layer_norm"), ("no", "final_layer_norm"), ("na", "attn_layer_norm")] {
                for e in ["weight", "bias"] { m.vector(&to(&format!("{name}.{e}")), st.file, sized(&format!("{b}{x}.{e}"), DIM)?, 0); }
            }
            sized(&format!("{b}conv_module.conv_block.3.weight"), 31 * DIM)?;
            m.depthwise(&to("taps"), st.file, st.matrix(&format!("encoder.{b}conv_module.conv_block.3"))?);
            for (name, parts, lay) in [("qkv", &["query_proj", "key_proj", "value_proj"][..], "qkv"), ("out", &["out_proj"][..], "tiles")] {
                let of = parts.iter().map(|x| st.matrix(&format!("encoder.{b}attn.{x}"))).collect::<Result<Vec<_>>>()?;
                let mut j = told(st.file, &of, lay, false, true);
                if let Some(a) = adapters {
                    let mut adds = Vec::new();
                    for (k, x) in parts.iter().enumerate() {
                        let at = |e: &str| a.tensor(&format!("adapter.layers.{i}.attn.{x}.lora_{e}.weight"));
                        // (lora_alpha 128 of the model's configuration)
                        adds.push(json!({"file": a.file, "a": at("A")?, "b": at("B")?, "scale": (128.0 / a.st.shape(at("A")?)?[0] as f64) as f32, "strength": 1, "row": k * DIM, "rows": DIM}));
                    }
                    j["adds"] = json!(adds);
                }
                m.matrix_told(&to(name), j);
            }
        }
        Ok(Mert { layers })
    }
    /// Rows of so many samples.
    pub fn rows(samples: usize) -> usize { samples / HOP / 4 }

    /// n samples `pcm` (more than 1024; what fills no row at the end is dropped) through the stages in front and the blocks [0, upto): rows x `[rows][LD]`. state: what is done with the rows behind the
    /// stages (0) and behind each block.
    pub fn run(&self, p: &mut Plan, pcm: &At, samples: usize, upto: usize, x: &At, mut state: Option<&mut dyn FnMut(&mut Plan, usize)>) {
        let rows = Mert::rows(samples);
        self.front(p, pcm, samples, x);
        if let Some(f) = state.as_deref_mut() { f(p, 0); }
        let (normed, v) = (p.buffer(rows.next_multiple_of(64) * (DIM + 64) / 2), p.buffer(rows.next_multiple_of(64) * DIM / 2));
        for i in 0..upto {
            let at = |x: &str| n(&format!("{i}.{x}"));
            let (w, b) = (|x: &str| at(&format!("{x}.weight")), |x: &str| at(&format!("{x}.bias")));
            let every = || [("rows", Field::from(rows)), ("ld", LD.into())];
            let forward = |p: &mut Plan, k: usize, ready: bool| {
                let (nw, nb, there) = if ready { (None, None, Some(normed.clone())) } else { (Some(w(&format!("n{k}"))), Some(b(&format!("n{k}"))), None) };
                let [r, ld] = every();
                p.op("feed_forward", &[("x", x.into()), ("w", nw.into()), ("b", nb.into()), ("normed", there.into()), ("up", at(&format!("up{k}")).into()), ("down", at(&format!("down{k}")).into()), ("times", n("half").into()), r, ld]);
            };
            // (behind another block: the norm was made with that one's last)
            forward(p, 1, i > 0 && state.is_none());
            let [r, ld] = every();
            p.op("attend_self", &[("x", x.into()), ("w", w("na").into()), ("b", b("na").into()), ("qkv", at("qkv").into()), ("out", at("out").into()), ("cs", n("turns").into()), ("v", (&v).into()), r, ld, ("heads", 16usize.into())]);
            let [r, ld] = every();
            p.op("conformer_mid", &[("x", x.into()), ("w", w("nc").into()), ("b", b("nc").into()), ("glu", at("glu").into()), ("taps", at("taps").into()), ("mid_w", w("l").into()), ("mid_b", b("l").into()), ("point", at("point").into()), r, ld]);
            forward(p, 2, false);
            let next = (i + 1 < upto && state.is_none()).then(|| (n(&format!("{}.n1.weight", i + 1)), n(&format!("{}.n1.bias", i + 1)), n(&format!("{}.up1", i + 1))));
            let (w2, b2, up) = next.map_or((None, None, None), |(w, b, u)| (Some(w), Some(b), Some(u)));
            let y = up.is_some().then(|| normed.clone());
            let [r, ld] = every();
            p.op("norm_twice", &[("x", x.into()), ("w1", w("no").into()), ("b1", b("no").into()), ("w2", w2.into()), ("b2", b2.into()), ("y", y.into()), ("next", up.into()), r, ld, ("h", DIM.into())]);
            if let Some(f) = state.as_deref_mut() { f(p, i + 1); }
        }
    }
    fn front(&self, p: &mut Plan, pcm: &At, samples: usize, x: &At) {
        // (the last frame of torchaudio's is left out)
        let mut t = samples / HOP;
        let mut y = p.buffer(MELS * t);
        p.op("log_mel", &[("x", pcm.into()), ("window", n("window").into()), ("bank", n("bank").into()), ("mean", n("mean").into()), ("std", n("std").into()), ("y", (&y).into()), ("n", samples.into()), ("hop", HOP.into()), ("frames", t.into())]);
        for s in 0..3 {
            let c = WIDTH[s];
            if s > 0 {
                let (i, at) = (WIDTH[s - 1], |e: &str| n(&format!("s{s}.{e}")));
                let (h, q) = (p.buffer(i * t), p.buffer(c * (t / 2)));
                p.layer_norm1d(&y, at("weight"), at("bias"), &h, [i, t], 1e-6);
                p.conv1d(&h, &format!("mert.s{s}.conv"), Some(at("conv.b")), &q, Conv::of(t));
                (t, y) = (t / 2, q);
            }
            let (h, m) = (p.buffer(c * t), p.buffer(4 * c * t));
            let mut z = p.buffer(c * t);
            for l in 0..DEPTH[s] {
                let (at, name) = (|e: &str| n(&format!("s{s}.{l}.{e}")), |e: &str| format!("mert.s{s}.{l}.{e}"));
                p.fuse(|g| {
                    let v = g.value();
                    g.depthwise1d(&y, at("dw"), Some(at("dw.b")), &v, [c, t], 7, 1, 3);
                    g.layer_norm1d(&v, at("n.weight"), at("n.bias"), &h, [c, t], 1e-6);
                });
                p.fuse(|g| {
                    let v = g.value();
                    g.conv1d(&h, &name("up"), Some(at("up.b")), &v, Conv::of(t));
                    g.gelu(&v, &m, 4 * c * t);
                });
                p.op("response_norm1d", &[("x", (&m).into()), ("w", at("g.weight").into()), ("b", at("g.bias").into()), ("c", (4 * c).into()), ("t", t.into())]);
                p.fuse(|g| {
                    let v = g.value();
                    g.conv1d(&m, &name("down"), Some(at("down.b")), &v, Conv::of(t));
                    g.scale_add1d(&v, n("one"), &y, &z, [c, t]);
                });
                std::mem::swap(&mut y, &mut z);
            }
        }
        p.op("planes_rows", &[("x", (&y).into()), ("y", x.into()), ("c", DIM.into()), ("t", t.into()), ("ld", LD.into())]);
    }
}
/// A recording is long enough, and all numbers of it are some.
pub fn heard(who: &str, x: &[f32], least: usize) -> Result {
    if x.len() < least { bail!("{who}: a recording of {} samples is too short", x.len()); }
    if x.iter().any(|v| !v.is_finite()) { bail!("the recording holds what is no number"); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_every_kind_of_file() {
        for (own, want) in [
            ("layers.3.attn.query_proj.weight", "encoder.layers.3.attn.query_proj.weight"), ("encoder.layers.3.ffn1.w_1.bias", "encoder.layers.3.ffn1.w_1.bias"), ("adapter.layers.0.attn.key_proj.lora_A.weight", "adapter.layers.0.attn.key_proj.lora_A.weight"),
            ("enc.mel.filterbank", "encoder.feature_extractor.mel_scale.fb"), ("enc.sub.1.cnx.2.pw_up.weight", "encoder.subsampling_module.1.convnext_layers.2.pointwise_block.1.weight"),
            ("enc.sub.2.down_conv.bias", "encoder.subsampling_module.2.resampling_layer.2.bias"), ("enc.blk.7.conv_dw_norm.weight", "encoder.layers.7.conv_module.conv_block.4.1.weight"),
            ("dec.blk.1.cross_attn_k.weight", "decoder.layers.1.encoder_attn.k_proj.weight"), ("dec.tok_embd.weight", "token_embedding.weight"), ("enc.proj.weight", "encoder_projection.weight"),
        ] { assert_eq!(canonical(own).as_deref(), Some(want), "{own}"); }
        for none in ["model.norm.weight", "enc.blk.0.what.weight", "x"] { assert_eq!(canonical(none), None, "{none}"); }
    }
}
