//! The files YuE2 comes in, under one set of names: those of m-a-p's checkpoint. One decoder with two weight sets a layer - `self_attn` / `mlp` write tokens (the score, then 25 codes a second),
//! `nar_self_attn` / `nar_mlp` make the sound's latents out of noise - and what they share. Published are
//! - m-a-p's own and the fine-tunes, merges and grown ones (38 layers) made from it: those names
//! - ComfyUI's, all in one with the decoder of the sound: `text_encoders.*` the one half, `model.diffusion_model.*` the other under the first one's names, q / k / v and gate / up fused
//! - GGUF: the checkpoint's names (yue2.cpp), with `model_weights/` in front (audio.cpp), llama.cpp's `blk.N.` (HOT-Step), or two files, the first half as a Qwen3 and the second in an "mmproj" (ggml-org)

use std::collections::BTreeMap;

use korat_plugin::model::{Engine, Tensors};
use korat_plugin::{Error, Json, Result, bail, json};

/// `<front>N.rest` -> N, rest
fn layer<'a>(s: &'a str, front: &str) -> Option<(usize, &'a str)> {
    let (n, rest) = s.strip_prefix(front)?.split_once('.')?;
    Some((n.parse().ok()?, rest))
}
/// A layer's part of the first half -> the second's.
fn to_nar(r: &str) -> Option<String> {
    if let Some(r) = r.strip_prefix("post_attention_layernorm.") { return Some(format!("nar_pre_mlp_layernorm.{r}")); }
    ["input_layernorm.", "self_attn.", "mlp."].iter().any(|p| r.starts_with(p)).then(|| format!("nar_{r}"))
}
/// llama.cpp's names of a layer's parts.
fn from_blk(r: &str) -> Option<String> {
    let (part, end) = r.rsplit_once('.')?;
    let to = match part {
        "attn_norm" => "input_layernorm", "ffn_norm" => "post_attention_layernorm", "attn_q" => "self_attn.q_proj", "attn_k" => "self_attn.k_proj", "attn_v" => "self_attn.v_proj", "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm", "attn_k_norm" => "self_attn.k_norm", "ffn_gate" => "mlp.gate_proj", "ffn_up" => "mlp.up_proj", "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("{to}.{end}"))
}
/// A tensor's name in m-a-p's checkpoint; none for what is no part of the two halves. Fused projections: `..qkv_proj` / `..gate_up_proj` behind the half's name.
pub fn canonical(in_file: &str) -> Option<String> {
    let of = |l: usize, r: Option<String>| r.map(|r| format!("model.layers.{l}.{r}"));
    let s = in_file.strip_prefix("model_weights/").unwrap_or(in_file);
    if let Some(s) = s.strip_prefix("model.diffusion_model.").or(s.strip_prefix("diffusion_model.")) {
        return match layer(s, "model.layers.") { Some((l, r)) => of(l, to_nar(r)), None => Some(s.into()) };
    }
    if let Some(s) = s.strip_prefix("text_encoders.") {
        if s.starts_with("yue2_tokenizer") { return None; }
        return Some(if s.starts_with("model.lm_head.") { s[6..].into() } else { s.into() });
    }
    if s.starts_with("vae.") || s.starts_with("a.gen.vae.") { return None; }
    if let Some(s) = s.strip_prefix("a.gen.nar.") {
        if let Some((l, r)) = layer(s, "blk.") { return of(l, from_blk(r).and_then(|r| to_nar(&r))); }
        for (from, to) in [("out.", "llm2vae."), ("inp.", "vae2llm."), ("output_norm.", "model.norm.")] {
            if let Some(r) = s.strip_prefix(from) { return Some(format!("{to}{r}")); }
        }
        return layer(s, "time.").map(|(l, r)| format!("time_embedder.mlp.{}.{r}", if l == 1 { 2 } else { l }));
    }
    if let Some((l, r)) = layer(s, "blk.") {
        return of(l, match r.strip_prefix("nar_") { Some(r) => from_blk(r).and_then(|r| to_nar(&r)), None => from_blk(r) });
    }
    for (from, to) in [("token_embd.", "model.embed_tokens."), ("output_norm.", "model.norm."), ("output.", "lm_head.")] {
        if let Some(r) = s.strip_prefix(from) { return Some(format!("{to}{r}")); }
    }
    if let Some((l, r)) = layer(s, "time_embd.").or(layer(s, "time_embedder.mlp.")) { return Some(format!("time_embedder.mlp.{}.{r}", if l == 1 { 2 } else { l })); }
    if s == "latent_pos_embed.weight" { return Some("latent_pos_embed.pe".into()); }
    let s = s.strip_prefix("model.language_model.").map_or_else(|| s.to_owned(), |r| format!("model.{r}"));
    ["model.layers.", "model.norm.", "model.embed_tokens.", "lm_head.", "vae2llm.", "llm2vae.", "latent_pos_embed."].iter().any(|p| s.starts_with(p)).then_some(s)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape { pub layers: usize, pub hidden: usize, pub heads: usize, pub kv: usize, pub ffn: usize, pub vocab: usize }

/// A file's tensors by m-a-p's names.
pub struct Names {
    pub path: String,
    /// -> (its name in the file, its shape)
    of: BTreeMap<String, (String, Vec<usize>)>,
}
impl Names {
    pub fn of(t: &Tensors, path: &str) -> Names {
        let mut of = BTreeMap::new();
        for (own, shape) in &t.shapes {
            // (a GGUF file of a known architecture lists its tensors under two names)
            if let Some(n) = canonical(own) { of.entry(n).or_insert_with(|| (own.clone(), shape.clone())); }
        }
        Names { path: path.into(), of }
    }
    pub fn read(engine: &Engine, path: &str) -> Result<Names> { Ok(Names::of(&engine.tensors(path, &[])?, path)) }
    pub fn has(&self, name: &str) -> bool { self.of.contains_key(name) }
    /// It has the half that writes tokens, the half that makes the sound.
    pub fn halves(&self) -> [bool; 2] {
        let layer = |p: &str| self.of.keys().any(|k| k.starts_with(p));
        [layer("model.layers.0.self_attn.") && self.has("model.embed_tokens.weight"), layer("model.layers.0.nar_self_attn.") && self.has("llm2vae.weight")]
    }
    fn get(&self, name: &str) -> Result<&(String, Vec<usize>)> { self.of.get(name).ok_or_else(|| Error::new(format!("{}: no {name}", self.path))) }
    /// The file's own name of a tensor.
    pub fn tensor(&self, name: &str) -> Result<&str> { Ok(&self.get(name)?.0) }
    pub fn shape_of(&self, name: &str) -> Result<&[usize]> { Ok(&self.get(name)?.1) }
    fn prefix(&self, name: &str) -> Result<&str> { let n = self.tensor(&format!("{name}.weight"))?; n.strip_suffix(".weight").ok_or_else(|| Error::new(format!("{n}: no matrix"))) }

    /// q, k and v of a layer's half one behind the other, as a request for a matrix has them ("nar_" or nothing); a gate with its up matrix. rows: of each part. apart: each a matrix of its own to
    /// whoever loads them, also where the file has them as one (what is added to 8-bit rows is rounded by the place of a row in its matrix).
    pub fn qkv(&self, l: usize, half: &str, rows: [usize; 3], apart: bool) -> Result<Json> { self.stacked(&format!("model.layers.{l}.{half}self_attn."), "qkv_proj", &["q_proj", "k_proj", "v_proj"], &rows, apart) }
    pub fn gate_up(&self, l: usize, half: &str, rows: [usize; 2], apart: bool) -> Result<Json> { self.stacked(&format!("model.layers.{l}.{half}mlp."), "gate_up_proj", &["gate_proj", "up_proj"], &rows, apart) }
    fn stacked(&self, at: &str, fused: &str, parts: &[&str], rows: &[usize], apart: bool) -> Result<Json> {
        if self.has(&format!("{at}{fused}.weight")) {
            let own = self.prefix(&format!("{at}{fused}"))?;
            return Ok(if apart { rows.iter().scan(0, |at, n| { *at += n; Some(json!([own, *at - n, n])) }).collect() } else { json!([own]) });
        }
        parts.iter().map(|p| self.prefix(&format!("{at}{p}")).map(|p| json!(p))).collect::<Result<Vec<_>>>().map(Json::Array)
    }
    pub fn one(&self, name: &str) -> Result<Json> { Ok(json!([self.prefix(name)?])) }
    /// ... rows of it.
    pub fn some(&self, name: &str, from: usize, rows: usize) -> Result<Json> { Ok(json!([[self.prefix(name)?, from, rows]])) }

    /// The tokens' half, or the sound's ("nar_").
    pub fn shape(&self, half: &str) -> Result<Shape> {
        let (a, m) = (|l: usize, n: &str| format!("model.layers.{l}.{half}self_attn.{n}"), format!("model.layers.0.{half}mlp.down_proj.weight"));
        let layers = (0..).take_while(|l| self.has(&a(*l, "o_proj.weight"))).count();
        if layers == 0 { bail!("{}: no layers of YuE2's {} half", self.path, if half.is_empty() { "token" } else { "sound" }); }
        let (o, down, d) = (self.shape_of(&a(0, "o_proj.weight"))?, self.shape_of(&m)?, self.shape_of(&a(0, "k_norm.weight"))?[0]);
        let k = if let Ok(f) = self.shape_of(&a(0, "qkv_proj.weight")) { (f[0] - o[1]) / 2 } else { self.shape_of(&a(0, "k_proj.weight"))?[0] };
        let s = Shape { layers, hidden: o[0], heads: o[1] / d, kv: k / d, ffn: down[1], vocab: self.shape_of("model.embed_tokens.weight").map_or(0, |v| v[0]) };
        if d != 128 || s.kv == 0 || s.heads % s.kv != 0 { bail!("{}: heads of {d}, {} of them over {} keys", self.path, s.heads, s.kv); }
        Ok(s)
    }
}

/// A module of the model by any trainer's name: which half, the layer (none: outside of them), the projection (`q_proj`, `qkv_proj`, `gate_up_proj` .., `vae2llm`, `llm2vae`, `time_embedder.mlp.0`,
/// `embed_tokens`, `lm_head`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Module { pub nar: bool, pub layer: Option<usize>, pub part: String }
pub fn module(key: &str) -> Option<Module> {
    fn cut<'a>(s: &mut &'a str, p: &str) -> bool { if let Some(r) = s.strip_prefix(p) { *s = r; true } else { false } }
    let mut k = key;
    cut(&mut k, "base_model.model.");
    cut(&mut k, "default.");
    let comfy = cut(&mut k, "model.diffusion_model.") || cut(&mut k, "diffusion_model.");
    // (sliders: adapters.model-layers-N-self_attn-k_proj)
    for p in ["text_encoders.", "text_encoder.", "adapters.", "lora_unet_", "lora_te_", "lora_te1_", "companion.", "io."] { cut(&mut k, p); }
    let mut k = k.replace('-', ".");
    if k.starts_with("model_layers_") || k.starts_with("layers_") {
        // kohya: every dot an underscore
        let r = k.strip_prefix("model_").unwrap_or(&k)[7..].to_owned();
        let (l, rest) = r.split_once('_')?;
        let rest = ["nar_self_attn_", "self_attn_", "nar_mlp_", "mlp_"].iter().find_map(|b| rest.strip_prefix(b).map(|r| format!("{}.{r}", &b[..b.len() - 1]))).unwrap_or_else(|| rest.into());
        k = format!("layers.{l}.{rest}");
    }
    let k = k.strip_prefix("model.").unwrap_or(&k);
    if let Some((l, r)) = layer(k, "layers.") {
        let (nar, r) = r.strip_prefix("nar_").map_or((comfy, r), |r| (true, r));
        let part = r.strip_prefix("self_attn.").or(r.strip_prefix("mlp."))?;
        return ["q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"].contains(&part).then(|| Module { nar, layer: Some(l), part: part.into() });
    }
    let nar = ["vae2llm", "llm2vae", "time_embedder.mlp.0", "time_embedder.mlp.2"].contains(&k);
    (nar || k == "embed_tokens" || k == "lm_head").then(|| Module { nar, layer: None, part: k.into() })
}

/// W += scale b a (alpha / rank; the strength is not in it).
#[derive(Clone, Debug)]
pub struct Pair { pub m: Module, pub a: String, pub b: String, pub scale: f32, pub rank: usize }
/// W += d, or W = d.
#[derive(Clone, Debug)]
pub struct Whole { pub m: Module, pub key: String, pub bias: bool, pub replace: bool }
pub struct Lora {
    pub path: String,
    pub st: Tensors,
    pub strength: f32,
    pub pairs: Vec<Pair>,
    pub whole: Vec<Whole>,
    /// a hum adapter's: layer, weight, bias of a linear 64 -> width
    pub hum: Vec<(usize, String, Option<String>)>,
}
const KINDS: [&str; 15] = [".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora_A", ".lora_B", ".lora_a", ".lora_b", ".alpha", ".diff_b", ".diff", ".weight", ".bias"];
impl Lora {
    /// beside: the trainer's adapter_config.json next to it, if there is one.
    pub fn read(engine: &Engine, path: &str, strength: f32, beside: Option<Json>) -> Result<Lora> {
        let st = engine.tensors(path, &["alpha", "lora_alpha", "ss_network_alpha", "yue2_lora_meta", "inject_layers"])?;
        let mut all = ["alpha", "lora_alpha", "ss_network_alpha"].iter().filter_map(|k| st.meta.get(*k)?.trim().parse::<f32>().ok()).last();
        if let Some(j) = &beside { all = ["lora_alpha", "alpha"].iter().find_map(|k| j[*k].as_f64()).map(|v| v as f32).or(all); }
        let told: Json = st.meta.get("yue2_lora_meta").and_then(|m| serde_json::from_str(m).ok()).unwrap_or_default();
        all = told["alpha"].as_f64().map(|v| v as f32).or(all).filter(|a| *a > 0.0);
        let mut at: Vec<usize> = st.meta.get("inject_layers").and_then(|m| serde_json::from_str(m).ok()).unwrap_or_default();
        let (mut pairs, mut wholes, mut hums) = (Vec::new(), Vec::new(), Vec::new());
        let mut mods: BTreeMap<String, [Option<String>; 3]> = BTreeMap::new();
        let mut hum: BTreeMap<usize, [Option<String>; 2]> = BTreeMap::new();
        for k in st.shapes.keys() {
            let (base, kind) = KINDS.iter().find_map(|s| k.strip_suffix(s).filter(|b| !b.is_empty()).map(|b| (b, *s))).unwrap_or(("", ""));
            if let Some((_, n)) = base.split_once("hum_proj.").filter(|_| [".weight", ".bias"].contains(&kind)) {
                let n = n.split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse().ok()).unwrap_or(0);
                hum.entry(n).or_default()[usize::from(kind == ".bias")] = Some(k.clone());
                continue;
            }
            if k.ends_with("inject_layers") && k.len() > 13 {
                at = engine.values(&st, &[k])?.remove(0).iter().map(|v| *v as usize).collect();
                continue;
            }
            // (what is nothing of YuE2 is passed over)
            let Some(m) = module(base).filter(|_| !base.is_empty()) else { continue };
            let whole = [".weight", ".bias"].contains(&kind);
            if whole || kind.starts_with(".diff") {
                // (whole layers: a checkpoint, no adapter)
                if !(whole && m.layer.is_some()) { wholes.push(Whole { m, key: k.clone(), bias: kind == ".diff_b" || kind == ".bias", replace: whole }); }
                continue;
            }
            let i = if kind == ".alpha" { 2 } else { usize::from(!(kind.starts_with(".lora_A") || kind == ".lora_a" || kind == ".lora_down.weight")) };
            mods.entry(base.into()).or_default()[i] = Some(k.clone());
        }
        let alphas: Vec<&str> = mods.values().filter_map(|m| m[2].as_deref()).collect();
        let mut values = if alphas.is_empty() { Vec::new() } else { engine.values(&st, &alphas)? }.into_iter();
        for (base, [a, b, alpha]) in mods {
            let own = alpha.and_then(|_| values.next()).and_then(|v| v.first().copied());
            let (Some(a), Some(b), Some(m)) = (a, b, module(&base)) else { continue };
            let rank = st.shape(&a)?[0];
            pairs.push(Pair { m, scale: own.or(all).unwrap_or(rank as f32) / rank as f32, a, b, rank });
        }
        for (i, [w, b]) in hum {
            let (Some(at), Some(w)) = (at.get(i).copied().or([0, 7, 14, 21].get(i).copied()), w) else { bail!("{path}: a hum adapter without the layers it goes to") };
            hums.push((at, w, b));
        }
        Ok(Lora { path: path.into(), st, strength, pairs, whole: wholes, hum: hums })
    }
    /// The halves it changes.
    pub fn halves(&self) -> [bool; 2] {
        let any = |nar: bool| self.pairs.iter().map(|p| &p.m).chain(self.whole.iter().map(|w| &w.m)).any(|m| m.nar == nar);
        [any(false), any(true) || !self.hum.is_empty()]
    }
}

/// What the LoRAs (the files `lora0`, `lora1` .. of the request) add to the matrix of these parts of a half's layer (none: outside of the layers): parts with the rows each has.
pub fn adds(loras: &[Lora], nar: bool, at: Option<usize>, parts: &[(&str, usize)], fused: &str) -> Result<Vec<Json>> {
    let all: usize = parts.iter().map(|p| p.1).sum();
    let mut out = Vec::new();
    for (i, l) in loras.iter().enumerate() {
        for p in l.pairs.iter().filter(|p| p.m.nar == nar && p.m.layer == at) {
            let (row, rows) = if p.m.part == fused { (0, all) } else {
                let Some(k) = parts.iter().position(|x| x.0 == p.m.part) else { continue };
                (parts[..k].iter().map(|x| x.1).sum(), parts[k].1)
            };
            let has = l.st.shape(&p.b)?[0];
            if has != rows { bail!("{}: {} has {has} rows, not {rows}", l.path, p.b); }
            let mut j = json!({"file": format!("lora{i:02}"), "a": p.a, "b": p.b, "scale": p.scale, "strength": l.strength, "row": row});
            if rows < all { j["rows"] = json!(rows); }
            out.push(j);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_every_kind_of_file() {
        for (own, want) in [
            ("model.layers.3.nar_mlp.up_proj.weight", "model.layers.3.nar_mlp.up_proj.weight"), ("model_weights/model.norm.weight", "model.norm.weight"),
            ("model.diffusion_model.model.layers.3.post_attention_layernorm.weight", "model.layers.3.nar_pre_mlp_layernorm.weight"), ("model.diffusion_model.vae2llm.bias", "vae2llm.bias"),
            ("text_encoders.model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.self_attn.qkv_proj.weight"), ("text_encoders.model.lm_head.weight", "lm_head.weight"),
            ("blk.7.nar_attn_output.weight", "model.layers.7.nar_self_attn.o_proj.weight"), ("blk.7.ffn_norm.weight", "model.layers.7.post_attention_layernorm.weight"), ("token_embd.weight", "model.embed_tokens.weight"),
            ("a.gen.nar.blk.2.ffn_norm.weight", "model.layers.2.nar_pre_mlp_layernorm.weight"), ("a.gen.nar.time.1.weight", "time_embedder.mlp.2.weight"), ("time_embd.1.bias", "time_embedder.mlp.2.bias"),
            ("latent_pos_embed.weight", "latent_pos_embed.pe"),
        ] { assert_eq!(canonical(own).as_deref(), Some(want), "{own}"); }
        for none in ["vae.decoder.layers.0.weight", "text_encoders.yue2_tokenizer", "model.diffusion_model.model.layers.0.other.weight", "blk.0.what.weight", "x"] { assert_eq!(canonical(none), None, "{none}"); }
    }

    #[test]
    fn modules_of_every_trainer() {
        let m = |nar, layer: usize, part: &str| Some(Module { nar, layer: Some(layer), part: part.into() });
        assert_eq!(module("base_model.model.model.layers.4.nar_self_attn.q_proj"), m(true, 4, "q_proj"));
        assert_eq!(module("diffusion_model.model.layers.4.self_attn.qkv_proj"), m(true, 4, "qkv_proj"));
        assert_eq!(module("text_encoders.model.layers.4.mlp.gate_up_proj"), m(false, 4, "gate_up_proj"));
        assert_eq!(module("lora_te_model_layers_11_self_attn_o_proj"), m(false, 11, "o_proj"));
        assert_eq!(module("adapters.model-layers-9-self_attn-k_proj"), m(false, 9, "k_proj"));
        assert_eq!(module("companion.vae2llm"), Some(Module { nar: true, layer: None, part: "vae2llm".into() }));
        assert_eq!(module("model.layers.4.input_layernorm"), None);
    }
}
