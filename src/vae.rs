//! YuE2's sound: 64 values a frame of 40 ms <-> 48 kHz stereo, 1920 samples a frame. After modeling_vae.py (the Oobleck of stable-audio-tools with SnakeBeta, strides 2 2 4 4 5 6, no tanh), fp32 on
//! planes. The decoders people use differ only in their weights (YuE2-Vae, -legacy, merges of the two) or have more residual units of the same kind (goldhub/YuE2-VAE-RS-x3: three at the frame rate, six
//! a block); decoders without an encoder have m-a-p's Standard one. Two files of goldhub's decode by a wider latent: one makes 128 values 50 times a second of the 64 (U1, read whole), the other is a
//! grown decoder of those (D256). All names they come under (m-a-p, ComfyUI's vae.*, yue2.cpp, HOT-Step, audio.cpp, llama.cpp's mmproj, the VAE-RS files) become diffusers' here.
//!
//! Long sounds go in pieces: every layer makes what the ones behind it read of it, and the pieces have the bits of the whole.

use std::collections::{BTreeMap, VecDeque};

use korat_planes::shape;
use korat_plugin::model::{At, Convolved, Engine, Field, Maker, Model, Ops, PAD, Plan, Running, Tensors};
use korat_plugin::{Result, bail};
use serde::{Deserialize, Serialize};

pub const LATENT: usize = 64;
pub const RATE: u32 = 48_000;
pub const HOP: usize = 1920;
/// Frames of a piece, and how many of them are under way at once.
const PIECE: usize = 64;
const AHEAD: usize = 4;

// ---------------- names ----------------
/// A tensor of a decoder or an encoder -> diffusers' AutoencoderOobleck, with res_unit4 .. 6 and pre.res_unit1 .. 3 for the units it does not know.
pub fn canonical(own: &str) -> Option<String> {
    let (s, dec) = if let Some(s) = own.strip_prefix("a.gen.vae.") { (s, true) } else { (own.strip_prefix("vae_weights/").or(own.strip_prefix("vae.")).unwrap_or(own), false) };
    let s = s.strip_suffix("parametrizations.weight.original0").map(|s| format!("{s}weight_g")).or_else(|| s.strip_suffix("parametrizations.weight.original1").map(|s| format!("{s}weight_v"))).unwrap_or_else(|| s.into());
    let s = if dec { format!("dec.{s}") } else { s };
    let mut p: Vec<&str> = s.split('.').collect();
    let end = p.pop().filter(|_| !p.is_empty())?;
    let num = |x: Option<&&str>| x.and_then(|x| x.parse::<usize>().ok());
    let unit = |u: usize| format!("res_unit{}.", u + 1);
    const PART: [&str; 4] = ["snake1", "conv1", "snake2", "conv2"];
    let h = match p[0] { "decoder" | "dec" => "decoder", "encoder" | "enc" => "encoder", _ => "" };
    if !h.is_empty() { p.remove(0); }
    let dec = h != "encoder";
    let first = *p.first()?;
    if !h.is_empty() && first == "layers" {
        // stable-audio-tools' lists: layers.I[.layers.J[.layers.K]]
        let i = num(p.get(1))?;
        if i == 0 || i > 6 { return Some(format!("{h}.{}.{end}", if i == 0 { "conv1" } else if i == 7 { "snake1" } else { "conv2" })); }
        let (j, k) = (num(p.get(3))?, num(p.get(5)).unwrap_or(3) & 3);
        let b = format!("{h}.block.{}.", i - 1);
        return Some(if dec { format!("{b}{}.{end}", match j { 0 => "snake1".into(), 1 => "conv_t1".into(), j => unit(j - 2) + PART[k] }) } else { format!("{b}{}.{end}", match j { 0..3 => unit(j) + PART[k], 3 => "snake1".into(), _ => "conv1".into() }) });
    }
    if !h.is_empty() && (["conv1", "conv2", "snake1"].contains(&first) || (first == "block" && p.len() > 2)) { return Some(format!("{h}.{}.{end}", p.join("."))); }
    // yue2.cpp's grown decoders: decoder.pre_unit1. / decoder.pre.1. / pre_res_unit1.
    if dec && first.starts_with("pre") && p.len() >= 2 {
        let digits: String = first.chars().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
        let u = if digits.is_empty() { num(p.get(1))? } else { digits.parse::<usize>().ok()?.checked_sub(1)? };
        return Some(format!("decoder.pre.{}{}.{end}", unit(u), p.last()?));
    }
    // HOT-Step and llama.cpp: conv_in, blk.N.{snake_pre | snake, upsample | up, res.M.*}, snake_out, conv_out
    if !h.is_empty() {
        return match first {
            "conv_in" => Some(format!("{h}.conv1.{end}")),
            "conv_out" => Some(format!("{h}.conv2.{end}")),
            "snake_out" => Some(format!("{h}.snake1.{end}")),
            "blk" if p.len() > 2 => {
                let b = format!("{h}.block.{}.", p[1]);
                Some(match p[2] {
                    "res" if p.len() > 4 => format!("{b}{}{}.{end}", unit(num(p.get(3))?), p[4]),
                    s if s.starts_with("snake") => format!("{b}snake1.{end}"),
                    "upsample" | "up" => format!("{b}conv_t1.{end}"),
                    "downsample" | "down" => format!("{b}conv1.{end}"),
                    _ => return None,
                })
            }
            _ => None,
        };
    }
    // the VAE-RS files: conv1, blocks.N.units.M.*, snake1, conv2
    match first {
        "conv1" | "conv2" | "snake1" => Some(format!("decoder.{first}.{end}")),
        "blocks" if p.len() > 2 => Some(format!("decoder.block.{}.{}.{end}", p[1], if p[2] == "units" && p.len() > 4 { unit(num(p.get(3))?) + p[4] } else { p[2].into() })),
        _ => None,
    }
}

/// A file's tensors by diffusers' names.
struct Names<'a> { st: &'a Tensors, of: BTreeMap<String, &'a str> }
/// What a file has of it. wide: the decoder reads the 128 values, for which the file that makes them is needed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Has { pub decoder: bool, pub encoder: bool, pub wide: bool }
impl<'a> Names<'a> {
    fn of(st: &'a Tensors) -> Names<'a> {
        let mut of = BTreeMap::new();
        for own in st.shapes.keys() { if let Some(n) = canonical(own) { of.entry(n).or_insert(&own[..]); } }
        Names { st, of }
    }
    fn has(&self, n: &str) -> bool { self.of.contains_key(n) }
    /// What the file calls a convolution, without the weight's own name.
    fn conv(&self, n: &str) -> Result<&'a str> {
        for e in ["weight_v", "weight"] {
            if let Some(own) = self.of.get(&format!("{n}.{e}")) { return Ok(own.strip_suffix(".parametrizations.weight.original1").or(own.strip_suffix(".weight_v")).or(own.strip_suffix(".weight")).unwrap_or(own)); }
        }
        bail!("no convolution {n}")
    }
    fn halves(&self) -> Has {
        let all = |h: &str| ["snake1.beta", "block.5.snake1.beta", "block.0.res_unit1.snake1.beta"].iter().all(|n| self.has(&format!("{h}.{n}")));
        let wide = self.conv("decoder.conv1").and_then(|c| shape(self.st, c)).is_ok_and(|s| s[1] == 2 * LATENT);
        Has { decoder: all("decoder"), encoder: all("encoder"), wide: all("decoder") && wide }
    }
}
pub fn has(st: &Tensors) -> Has { Names::of(st).halves() }
/// The file that makes the wider latent.
pub fn widens(st: &Tensors) -> bool { ["inp.weight", "skip.weight", "up.1.weight", "a.5.c1.weight", "b.3.c2.weight"].iter().all(|n| st.has(n)) }

// ---------------- layers ----------------
/// Values [a, b) of a plane.
type Span = (i64, i64);
fn n(s: Span) -> usize { (s.1 - s.0) as usize }

/// A convolution, or (up above 1) a transposed one: y's value i begins to read at i stride + off of x.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Conv { name: String, bias: bool, cin: usize, cout: usize, k: usize, dil: i64, stride: i64, up: i64, off: i64, /** zeros on both sides; y as long as x where it is None */ pads: Option<i64>, lost: i64 }
impl Conv {
    fn new(m: &mut Maker, st: &Tensors, name: String, file: &str, own: &str, c: Convolved) -> Result<Conv> {
        let s = shape(st, own)?;
        m.conv_of(&name, file, &[own], c);
        let (cin, cout) = if c.transposed { (s[0], s[1]) } else { (s[1], s[0]) };
        Ok(Conv { name, bias: st.has(&format!("{own}.bias")), cin: korat_planes::eights(cin), cout, k: s[2], dil: 1, stride: if c.transposed { 1 } else { c.stride as i64 }, up: 1, ..Conv::default() })
    }
    fn same(m: &mut Maker, st: &Tensors, name: String, file: &str, own: &str, dil: i64) -> Result<Conv> {
        let c = Conv::new(m, st, name, file, own, Convolved::default())?;
        Ok(Conv { dil, off: -(dil * (c.k as i64 - 1) / 2), ..c })
    }
    /// torch's Conv1d(stride, padding: as many zeros on both sides).
    fn strided(m: &mut Maker, st: &Tensors, name: String, file: &str, own: &str, stride: usize, pad: i64) -> Result<Conv> {
        let c = Conv::new(m, st, name, file, own, Convolved { stride, ..Convolved::default() })?;
        Ok(Conv { off: -pad, pads: Some(2 * pad), ..c })
    }
    fn transposed(m: &mut Maker, st: &Tensors, name: String, file: &str, own: &str, stride: usize, pad: i64, out_pad: i64) -> Result<Conv> {
        let c = Conv::new(m, st, name, file, own, Convolved { transposed: true, stride, ..Convolved::default() })?;
        Ok(Conv { up: stride as i64, off: pad, lost: 2 * pad - out_pad, ..c })
    }
    fn len(&self, l: i64) -> i64 {
        if self.up > 1 { return (l - 1) * self.up + self.k as i64 - self.lost; }
        self.pads.map_or(l, |p| (l + p - self.dil * (self.k as i64 - 1) - 1) / self.stride + 1)
    }
    /// What the values `out` of y read of x, which has `len`.
    fn reads(&self, out: Span, len: i64) -> Span {
        if self.up > 1 { return (0.max((out.0 + self.off) / self.up - ((self.k as i64 + self.up - 1) / self.up - 1)), len.min((out.1 - 1 + self.off) / self.up + 1)); }
        (0.max(out.0 * self.stride + self.off), len.min((out.1 - 1) * self.stride + self.off + self.dil * (self.k as i64 - 1) + 1))
    }
    /// y's values `out` of the piece `at` of x.
    fn piece(&self, p: &mut impl Ops, x: &At, y: &At, at: Span, out: Span) {
        let (l, m) = (at.1 - at.0, out.1 - out.0);
        let b = self.bias.then(|| At::from(format!("{}.b", self.name).as_str()));
        let all = [("x", x.into()), ("w", self.name.as_str().into()), ("b", b.into()), ("y", y.into()), ("l", Field::Int(l))];
        if self.up > 1 {
            let pad = out.0 + self.off - at.0 * self.up;
            let [x, w, b, y, l0] = all;
            p.op("conv_transpose1d", &[x, w, b, y, l0, ("padding", Field::Int(pad)), ("cut", Field::Int((l - 1) * self.up + self.k as i64 - 2 * pad - m))]);
        } else {
            let before = at.0 - out.0 * self.stride - self.off;
            let after = (m - 1) * self.stride + self.dil * (self.k as i64 - 1) + 1 - l - before;
            let [x, w, b, y, l0] = all;
            p.op("conv1d", &[x, w, b, y, l0, ("dilation", Field::Int(self.dil)), ("before", Field::Int(before)), ("after", Field::Int(after))]);
        }
    }
    /// ... and the Snake that stands in front of the next layer: s; y: the values before it, where somebody wants them.
    fn snaked(&self, p: &mut Plan, x: &At, y: Option<&At>, ab: &str, s: &At, at: Span, out: Span) {
        p.fuse(|g| {
            let v = y.cloned().unwrap_or_else(|| g.value());
            self.piece(g, x, &v, at, out);
            g.snake(&v, ab, s, [self.cout, n(out)]);
        });
    }
}

/// x + conv1(snake(conv7(snake(x))))
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Unit { act1: String, act2: String, c7: Conv, c1: Conv }
impl Unit {
    fn load(m: &mut Maker, names: &Names, file: &str, at: &str, name: &str, dil: i64) -> Result<Unit> {
        let u = Unit { act1: format!("{name}.act1"), act2: format!("{name}.act2"), c7: Conv::same(m, names.st, format!("{name}.c7"), file, names.conv(&format!("{at}conv1"))?, dil)?, c1: Conv::same(m, names.st, format!("{name}.c1"), file, names.conv(&format!("{at}conv2"))?, 1)? };
        let c = u.c7.cin;
        if u.c7.cout != c || u.c7.k != 7 || [u.c1.cin, u.c1.cout, u.c1.k] != [c, c, 1] { bail!("{at} is no residual unit"); }
        m.snake(&u.act1, file, names.of[&format!("{at}snake1.alpha")]);
        m.snake(&u.act2, file, names.of[&format!("{at}snake2.alpha")]);
        Ok(u)
    }
    /// The values a unit reads beside those it makes.
    fn more(l: &[Unit]) -> i64 { l.iter().map(|u| u.c7.dil * 3).sum() }
    /// Units one behind the other over l values: s: x behind its Snake, y: x. -> the last one's sum behind the Snake `next`
    fn all(l: &[Unit], p: &mut Plan, mut s: At, mut y: At, next: &str, len: usize) -> At {
        for (i, u) in l.iter().enumerate() {
            let (c, last) = (u.c7.cout, i + 1 == l.len());
            let (y2, s2) = (p.buffer(c * len), p.buffer(c * len));
            let whole = (0, len as i64);
            p.fuse(|g| {
                let (a, h, o) = (g.value(), g.value(), g.value());
                u.c7.piece(g, &s, &a, whole, whole);
                g.snake(&a, u.act2.as_str(), &h, [c, len]);
                u.c1.piece(g, &h, &o, whole, whole);
                let sum = if last { g.value() } else { y2.clone() };
                g.add(&y, &o, &sum, c * len);
                g.snake(&sum, if last { next } else { &l[i + 1].act1 }, &s2, [c, len]);
            });
            (y, s) = (y2, s2);
        }
        s
    }
}
fn widened(s: Span, by: i64, len: i64) -> Span { (0.max(s.0 - by), len.min(s.1 + by)) }

// ---------------- the decoder ----------------
/// A Snake, a transposed convolution and its residual units; the first one of a grown decoder: units alone.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Block { act: String, up: Option<Conv>, units: Vec<Unit> }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Decoder { first: Conv, last: Conv, act: String, blocks: Vec<Block>, wide: Option<Wide> }
impl Decoder {
    /// widener: the file that makes the wider latent, for a decoder that reads one.
    pub fn load(engine: &Engine, key: &str, path: &str, widener: Option<&str>) -> Result<(Decoder, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            let names = Names::of(&st);
            let has = names.halves();
            if !has.decoder { bail!("{path} has no decoder of YuE2's sound"); }
            m.file("own", path, &[], &[]);
            let (f, mut d) = ("own", Decoder { act: "act".into(), ..Decoder::default() });
            if has.wide {
                let Some(w) = widener else { bail!("{path} decodes a wider latent: the file that makes it (YuE2-VAE-RS-U1) is needed too") };
                m.file("wide", w, &[], &[]);
                d.wide = Some(Wide::load(engine, m, w)?);
                let own = names.conv("decoder.conv1")?;
                let k = shape(&st, own)?[2] as i64;
                d.first = Conv { pads: Some(k / 2 * 2), off: -(k / 2), ..Conv::new(m, &st, "first".into(), f, own, Convolved { stride: 2, ..Convolved::default() })? };
            } else {
                d.first = Conv::same(m, &st, "first".into(), f, names.conv("decoder.conv1")?, 1)?;
                if d.first.cin != LATENT { bail!("{path}: {} latent channels", d.first.cin); }
            }
            let units = |m: &mut Maker, at: String, name: &str| (0..).take_while(|u| names.has(&format!("{at}res_unit{}.snake1.alpha", u + 1))).map(|u| Unit::load(m, &names, f, &format!("{at}res_unit{}.", u + 1), &format!("{name}.{u}"), [1, 3, 9][u % 3])).collect::<Result<Vec<_>>>();
            let pre = units(m, "decoder.pre.".into(), "pre")?;
            let grown = !pre.is_empty();
            if grown { d.blocks.push(Block { units: pre, ..Block::default() }); }
            let mut hop = 1;
            for i in 0.. {
                let b = format!("decoder.block.{i}.");
                let Some(act) = names.of.get(&format!("{b}snake1.alpha")) else { break };
                let own = names.conv(&format!("{b}conv_t1"))?;
                let s = shape(&st, own)?[2] / 2;
                m.snake(&format!("{i}.act"), f, act);
                // (torch's padding is s / 2 rounded up; the grown decoders give the odd one's lost value back)
                let up = Conv::transposed(m, &st, format!("{i}.up"), f, own, s, s.div_ceil(2) as i64, if grown { (s % 2) as i64 } else { 0 })?;
                let units = units(m, b, &i.to_string())?;
                if units.is_empty() { bail!("{path}: a block without residual units"); }
                hop *= s;
                d.blocks.push(Block { act: format!("{i}.act"), up: Some(up), units });
            }
            m.snake("act", f, names.of["decoder.snake1.alpha"]);
            d.last = Conv::same(m, &st, "last".into(), f, names.conv("decoder.conv2")?, 1)?;
            if hop != HOP || d.last.cout != 2 { bail!("{path}: {hop} samples a frame, {} channels", d.last.cout); }
            m.host(serde_json::to_value(&d)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    /// Samples of so many frames: 1920 a frame, 64 fewer in all where the block of stride 5 gives one value less (m-a-p's; VAE-RS's gives them all).
    pub fn samples(&self, frames: usize) -> usize { self.blocks.iter().filter_map(|b| b.up.as_ref()).fold(frames as i64, |l, u| u.len(l)) as usize }

    /// Samples [a, b) of both sides, by turns, of the kept planes "z" of so many frames.
    fn range(&self, frames: usize, a: usize, b: usize) -> Plan {
        let count = self.blocks.len();
        let mut len = Vec::with_capacity(count);
        let mut l = frames as i64;
        for b in &self.blocks { l = b.up.as_ref().map_or(l, |u| u.len(l)); len.push(l); }
        let mut made = vec![(0, 0); count];
        let mut want = self.last.reads((a as i64, b as i64), len[count - 1]);
        for (i, b) in self.blocks.iter().enumerate().rev() {
            made[i] = widened(want, Unit::more(&b.units), len[i]);
            want = b.up.as_ref().map_or(made[i], |u| u.reads(made[i], if i > 0 { len[i - 1] } else { frames as i64 }));
        }
        let front = |i: usize| self.blocks.get(i).map_or(&self.act, |b| if b.up.is_some() { &b.act } else { &b.units[0].act1 });
        let mut p = Plan::new();
        // s: a layer's values behind the activation that follows; y: before it (what a residual unit adds to)
        let mut s = p.buffer(self.first.cout * n(want));
        let mut y = self.blocks[0].up.is_none().then(|| p.buffer(self.first.cout * n(want)));
        // (the wide latent has two values a frame)
        self.first.snaked(&mut p, &"z".into(), y.as_ref(), front(0), &s, (0, frames as i64 * self.first.stride), want);
        let mut have = want;
        for (i, b) in self.blocks.iter().enumerate() {
            let c = b.up.as_ref().map_or(self.first.cout, |u| u.cout);
            let l = n(made[i]);
            if let Some(u) = &b.up {
                let (y1, s1) = (p.buffer(c * l), p.buffer(c * l));
                u.snaked(&mut p, &s, Some(&y1), &b.units[0].act1, &s1, have, made[i]);
                (y, s) = (Some(y1), s1);
            }
            s = Unit::all(&b.units, &mut p, s, y.take().expect("made with s"), front(i + 1), l);
            have = made[i];
        }
        let (o, w) = (p.buffer(2 * (b - a)), p.buffer(2 * (b - a)));
        self.last.piece(&mut p, &s, &o, have, (a as i64, b as i64));
        p.op("weave", &[("x", (&o).into()), ("y", (&w).into()), ("c", 2usize.into()), ("t", (b - a).into())]);
        p.read(&w, 2 * (b - a));
        p
    }
    /// Latents `[frames][64]` -> samples of both sides by turns, within -1 .. 1.
    pub fn decode(&self, engine: &Engine, m: &Model, z: &[f32]) -> Result<Vec<f32>> {
        let frames = z.len() / LATENT;
        if frames == 0 || z.len() % LATENT > 0 { bail!("latents of {} numbers are no frames of {LATENT}", z.len()); }
        let planes = |pad: usize| -> Vec<f32> { (0..LATENT).flat_map(|c| (0..frames + 2 * pad).map(move |t| z[t.saturating_sub(pad).min(frames - 1) * LATENT + c])).collect() };
        let mut p = Plan::new();
        match &self.wide {
            None => { let x = p.input(&planes(0)); let to = p.kept("z", z.len()); p.copy(&x, &to, z.len()); }
            Some(w) => { let x = p.input(&planes(Wide::PAD)); let to = p.kept("z", 4 * z.len()); w.run(&mut p, &x, &to, frames); }
        }
        engine.send(m, p)?;
        let total = self.samples(frames);
        let mut out = Vec::with_capacity(2 * total);
        let mut sent: VecDeque<Running> = VecDeque::new();
        let mut next = 0;
        while next < frames || !sent.is_empty() {
            // (the next ones are made while this one is at work)
            while next < frames && sent.len() < AHEAD {
                let (a, b) = (next * HOP, if next + PIECE >= frames { total } else { total.min((next + PIECE) * HOP) });
                sent.push_back(engine.start(m, self.range(frames, a, b))?);
                next += PIECE;
            }
            out.extend(engine.end(sent.pop_front().expect("one is at work"))?.remove(0));
        }
        let mut p = Plan::new();
        p.let_go("z");
        engine.send(m, p)?;
        Ok(out)
    }
}

// ---------------- the wider latent ----------------
/// goldhub's U1: 64 values 25 times a second -> 128, 50 times, over the whole sound, its ends four frames longer.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Wide { inner: Conv, up: Conv, outer: Conv, skip: Conv, a: Vec<Res>, b: Vec<Res> }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Res { name: String, c1: Conv, c2: Conv }
impl Wide {
    const PAD: usize = 4;
    fn load(engine: &Engine, m: &mut Maker, path: &str) -> Result<Wide> {
        let st = engine.tensors(path, &[])?;
        if !widens(&st) { bail!("{path} makes no wider latent of YuE2's"); }
        let f = "wide";
        let res = |m: &mut Maker, at: &str, dils: &[i64]| dils.iter().enumerate().map(|(i, d)| {
            let q = format!("{at}.{i}.");
            m.planes(&format!("w.{q}n"), f, &format!("{q}n.weight"));
            m.planes(&format!("w.{q}n.b"), f, &format!("{q}n.bias"));
            Ok(Res { name: format!("w.{q}n"), c1: Conv::same(m, &st, format!("w.{q}c1"), f, &format!("{q}c1"), *d)?, c2: Conv::same(m, &st, format!("w.{q}c2"), f, &format!("{q}c2"), 1)? })
        }).collect::<Result<Vec<_>>>();
        // every value twice, then 5 taps: a transposed convolution whose even outputs see the taps (4), (2 3), (0 1) of the values next, here and before, the odd ones (3 4), (1 2), (0)
        let twice = |m: &mut Maker, of: &str| -> Result<Conv> {
            let (name, [o, i, k]) = (format!("w.{of}"), shape(&st, of)?);
            let v = engine.values(&st, &[&format!("{of}.weight"), &format!("{of}.bias")])?;
            let to = if k == 5 { 6 } else { 2 };
            let mut t = vec![0f32; i * o * to];
            for (x, a) in v[0].chunks_exact(k).enumerate() {
                let (c, i) = (x / i, x % i);
                let b = &mut t[(i * o + c) * to..][..to];
                if k == 5 { b.copy_from_slice(&[a[4], a[3] + a[4], a[2] + a[3], a[1] + a[2], a[0] + a[1], a[0]]); } else { b.fill(a[0]); }
            }
            m.conv_transpose1d(&name, &t, [i, o, to], 2);
            m.padded(&format!("{name}.b"), &v[1]);
            let pad = if k == 5 { 2 } else { 0 };
            Ok(Conv { name, bias: true, cin: korat_planes::eights(i), cout: o, k: to, dil: 1, stride: 1, up: 2, off: pad, lost: 2 * pad, pads: None })
        };
        let w = Wide { inner: Conv::same(m, &st, "w.inp".into(), f, "inp", 1)?, outer: Conv::same(m, &st, "w.out".into(), f, "out", 1)?, up: twice(m, "up.1")?, skip: twice(m, "skip")?, a: res(m, "a", &[1, 2, 4, 8, 1, 2])?, b: res(m, "b", &[1, 2, 4, 1])? };
        m.data("w.one", &vec![1.0; w.inner.cout.max(w.outer.cout) + PAD]);
        if w.inner.cin != LATENT || w.outer.cout != 2 * LATENT { bail!("{path}: {} values to {}", w.inner.cin, w.outer.cout); }
        Ok(w)
    }
    /// x: planes `[64][frames + 8]` -> y `[128][2 frames]`
    fn run(&self, p: &mut Plan, x: &At, y: &At, frames: usize) {
        let (t, c) = (frames + 2 * Wide::PAD, self.inner.cout);
        let conv = |p: &mut Plan, l: &Conv, x: &At, len: usize, onto: Option<&At>| {
            let (whole, m) = ((0, len as i64), l.len(len as i64));
            let y = p.buffer(l.cout * m as usize);
            match onto {
                None => l.piece(p, x, &y, whole, (0, m)),
                Some(r) => p.fuse(|g| { let v = g.value(); l.piece(g, x, &v, whole, (0, m)); g.scale_add1d(&v, "w.one", r, &y, [l.cout, m as usize]); }),
            }
            y
        };
        let units = |p: &mut Plan, l: &[Res], mut y: At, len: usize| {
            let silu = |p: &mut Plan, x: &At, norm: Option<&str>, y: &At| {
                let (w, b) = (norm.map(At::from), norm.map(|n| At::from(format!("{n}.b").as_str())));
                p.op("group_silu1d", &[("x", x.into()), ("w", w.into()), ("b", b.into()), ("y", y.into()), ("c", c.into()), ("t", len.into()), ("eps", 1e-5f32.into())]);
            };
            for r in l {
                let h = p.buffer(c * len);
                silu(p, &y, Some(&r.name), &h);
                let g = conv(p, &r.c1, &h, len, None);
                silu(p, &g, None, &g);
                y = conv(p, &r.c2, &g, len, Some(&y));
            }
            y
        };
        let h = conv(p, &self.inner, x, t, None);
        let h = units(p, &self.a, h, t);
        let h = conv(p, &self.up, &h, t, None);
        let h = units(p, &self.b, h, 2 * t);
        let k = conv(p, &self.skip, x, t, None);
        let o = conv(p, &self.outer, &h, 2 * t, Some(&k));
        // (without the frames put on)
        let at = p.input(&(0..2 * frames).map(|i| (i + 2 * Wide::PAD) as i32).collect::<Vec<_>>());
        p.gather1d(&o, &at, y, [2 * LATENT, 2 * t], 2 * frames);
    }
}

// ---------------- the encoder ----------------
/// Its residual units, a Snake, a convolution that halves (or more).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Down { units: Vec<Unit>, act: String, down: Conv }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Encoder { first: Conv, last: Conv, act: String, blocks: Vec<Down> }
impl Encoder {
    pub fn load(engine: &Engine, key: &str, path: &str) -> Result<(Encoder, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            let names = Names::of(&st);
            if !names.halves().encoder { bail!("{path} has no encoder: recordings need m-a-p's YuE2-Vae"); }
            m.file("own", path, &[], &[]);
            let (f, mut e) = ("own", Encoder { act: "act".into(), ..Encoder::default() });
            e.first = Conv::same(m, &st, "first".into(), f, names.conv("encoder.conv1")?, 1)?;
            for i in 0.. {
                let b = format!("encoder.block.{i}.");
                let Some(act) = names.of.get(&format!("{b}snake1.alpha")) else { break };
                let own = names.conv(&format!("{b}conv1"))?;
                let s = shape(&st, own)?[2] / 2;
                let units = (0..3).map(|u| Unit::load(m, &names, f, &format!("{b}res_unit{}.", u + 1), &format!("{i}.{u}"), [1, 3, 9][u])).collect::<Result<_>>()?;
                m.snake(&format!("{i}.act"), f, act);
                e.blocks.push(Down { units, act: format!("{i}.act"), down: Conv::strided(m, &st, format!("{i}.down"), f, own, s, s.div_ceil(2) as i64)? });
            }
            m.snake("act", f, names.of["encoder.snake1.alpha"]);
            e.last = Conv::same(m, &st, "last".into(), f, names.conv("encoder.conv2")?, 1)?;
            m.host(serde_json::to_value(&e)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    /// Samples of both sides, each on its own -> `[frames][128]`: means, which are the latents, and scales.
    pub fn encode(&self, engine: &Engine, m: &Model, sides: [&[f32]; 2]) -> Result<Vec<f32>> {
        let (total, c) = (sides[0].len(), self.last.cout);
        let frames = total / HOP;
        if frames == 0 { bail!("a sound of {total} samples is too short"); }
        let mut rows = vec![0f32; frames * c];
        let mut sent: VecDeque<(Running, usize, usize)> = VecDeque::new();
        let mut next = 0;
        while next < frames || !sent.is_empty() {
            while next < frames && sent.len() < AHEAD {
                let end = frames.min(next + PIECE);
                sent.push_back((engine.start(m, self.range(sides, next, end))?, next, end - next));
                next = end;
            }
            let (r, at, k) = sent.pop_front().expect("one is at work");
            let h = engine.end(r)?.remove(0);
            for (c0, l) in h.chunks_exact(k).enumerate() { for (t, v) in l.iter().enumerate() { rows[(at + t) * c + c0] = *v; } }
        }
        Ok(rows)
    }
    fn range(&self, sides: [&[f32]; 2], a: usize, b: usize) -> Plan {
        let count = self.blocks.len();
        let mut len = vec![sides[0].len() as i64];
        for b in &self.blocks { len.push(b.down.len(*len.last().expect("one"))); }
        let mut made = vec![(0, 0); count + 1];
        made[count] = self.last.reads((a as i64, b as i64), len[count]);
        for (i, b) in self.blocks.iter().enumerate().rev() { made[i] = widened(b.down.reads(made[i + 1], len[i]), Unit::more(&b.units), len[i]); }
        let at = self.first.reads(made[0], len[0]);
        let mut p = Plan::new();
        // (zeros in the channels the model has not)
        let x = p.buffer(self.first.cin * n(at));
        let own = p.input(&sides.iter().flat_map(|s| &s[at.0 as usize..at.1 as usize]).copied().collect::<Vec<_>>());
        p.copy(&own, &x, 2 * n(at));
        let l = n(made[0]);
        let (mut y, mut s) = (p.buffer(self.first.cout * l), p.buffer(self.first.cout * l));
        self.first.snaked(&mut p, &x, Some(&y), &self.blocks[0].units[0].act1, &s, at, made[0]);
        for (i, k) in self.blocks.iter().enumerate() {
            s = Unit::all(&k.units, &mut p, s, y, &k.act, n(made[i]));
            let l = k.down.cout * n(made[i + 1]);
            let (d, ds) = (p.buffer(l), p.buffer(l));
            let last = i + 1 == count;
            k.down.snaked(&mut p, &s, Some(&d), if last { &self.act } else { &self.blocks[i + 1].units[0].act1 }, &ds, made[i], made[i + 1]);
            (y, s) = (d, ds);
        }
        let o = p.buffer(self.last.cout * (b - a));
        self.last.piece(&mut p, &s, &o, made[count], (a as i64, b as i64));
        p.read(&o, self.last.cout * (b - a));
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_every_kind_of_file() {
        for (own, want) in [
            ("decoder.layers.0.parametrizations.weight.original1", "decoder.conv1.weight_v"), ("vae.decoder.layers.1.layers.1.weight_g", "decoder.block.0.conv_t1.weight_g"), ("vae_weights/decoder.layers.6.layers.4.layers.3.bias", "decoder.block.5.res_unit3.conv2.bias"),
            ("decoder.layers.7.beta", "decoder.snake1.beta"), ("encoder.layers.2.layers.3.alpha", "encoder.block.1.snake1.alpha"), ("encoder.layers.2.layers.4.bias", "encoder.block.1.conv1.bias"), ("decoder.block.5.snake1.beta", "decoder.block.5.snake1.beta"),
            ("a.gen.vae.conv_in.weight", "decoder.conv1.weight"), ("dec.blk.5.snake_pre.beta", "decoder.block.5.snake1.beta"), ("dec.blk.5.res.1.conv2.weight", "decoder.block.5.res_unit2.conv2.weight"), ("blocks.5.units.4.snake2.alpha", "decoder.block.5.res_unit5.snake2.alpha"),
            ("decoder.pre_unit2.conv1.weight", "decoder.pre.res_unit2.conv1.weight"), ("conv1.parametrizations.weight.original1", "decoder.conv1.weight_v"),
        ] { assert_eq!(canonical(own).as_deref(), Some(want), "{own}"); }
        for none in ["model.norm.weight", "inp.weight", "x"] { assert_eq!(canonical(none), None, "{none}"); }
    }
}
