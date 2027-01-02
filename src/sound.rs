//! The half of YuE2 that makes the sound: 64 values a frame of 40 ms out of noise by flow matching, all frames of the song together. After modeling_yue2.py (nar_velocity) and nar.py (CachedNAR) of
//! github multimodal-art-projection/YuE:
//! - rows [start | frames | end], start and end with zeros for values: linear 64 -> width, plus the time's row, plus a sinusoid of the row's number;
//! - the layers of a Qwen3 (RMSNorm, q / k norm, half-split RoPE, SwiGLU), 16 heads of 128 over 8 of keys. Every row sees all others and the whole token sequence [prompt, score, codes, end of music]: the
//!   keys and values the first half left for it in the same layer (`Lm::hold`), which stay the same over all steps;
//! - positions go on behind the tokens; the first half's final norm, linear width -> 64: noise - sound.
//!
//! A song longer than its context holds goes in runs of frames, each behind the prompt and its own codes alone. Hum adapters (Mothersuperior/YuE2-hum-to-song): the latents of a sine that follows a voice,
//! through a linear a place, added in front of some layers.

use std::collections::VecDeque;

use korat_plugin::model::{Act, At, Codes, Engine, Made, Maker, Model, Ops, Plan, Running, Sum, Tensors};
use korat_plugin::{Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::files::{Lora, Names, Shape, adds};
use crate::lm::CONTEXT;

pub const LATENT: usize = 64;
const HD: usize = 128;
const EPS: f32 = 1e-6;

/// Ways through the flow from noise (1) to sound (0) in even steps, after the makers' (midpoint) and yue2.cpp's / goldhub's (the others).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver { Midpoint, Euler, Heun, Ab2 }
impl Solver {
    pub fn of(name: &str) -> Result<Solver> {
        Ok(match name { "midpoint" => Solver::Midpoint, "euler" => Solver::Euler, "heun" => Solver::Heun, "ab2" => Solver::Ab2, n => bail!("unknown solver {n}") })
    }
    /// The times a step of n looks at.
    fn times(self, s: usize, n: usize) -> Vec<f64> {
        let (t, d) = (1.0 - s as f64 / n as f64, 1.0 / n as f64);
        match self { Solver::Midpoint => vec![t, t - 0.5 / n as f64], Solver::Heun => vec![t, t - d], _ => vec![t] }
    }
}

/// A hum adapter's linear (`nar.hum<i>`, its shift `.b`): the layer it goes in front of, how much of it.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct HumAt { layer: usize, much: f32 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sound {
    s: Shape,
    /// width of the time's sinusoid
    wide: usize,
    /// rows whose numbers the file has as sinusoids
    places: usize,
    hum: Vec<HumAt>,
}
impl Serialize for Shape { fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> { [self.layers, self.hidden, self.heads, self.kv, self.ffn, self.vocab].serialize(s) } }
impl<'a> Deserialize<'a> for Shape { fn deserialize<D: serde::Deserializer<'a>>(d: D) -> std::result::Result<Shape, D::Error> { <[usize; 6]>::deserialize(d).map(|[layers, hidden, heads, kv, ffn, vocab]| Shape { layers, hidden, heads, kv, ffn, vocab }) } }

/// Frames of a song that come behind their tokens.
pub struct Piece<'a> {
    /// what its tokens left: [`crate::lm::Lm::kept`] values a layer, of so many tokens
    pub front: &'a str,
    pub kept: usize,
    pub tokens: usize,
    pub frames: usize,
    /// q and k of the attention in 8 bits
    pub int8: bool,
    /// `[frames][64]`: a hum's latents, and how much of them (guidance)
    pub hum: Option<(&'a [f32], f32)>,
}

impl Sound {
    /// Its parts of the model: `own` and st the file it is in.
    pub fn load(engine: &Engine, m: &mut Maker, own: &str, st: &Names, t: &Tensors, precision: &Json, loras: &[Lora]) -> Result<Sound> {
        let s = st.shape("nar_")?;
        let d = s.hidden;
        let lead = st.gate_up(s.layers - 1, "nar_", [s.ffn; 2], false)?[0].clone();
        let put = |m: &mut Maker, name: &str, of: Json, lay: &str, glu: bool, pad: bool, adds: Vec<Json>| m.matrix_told(name, json!({"file": own, "of": of, "lay": lay, "glu": glu, "pad": pad, "lead": lead, "precision": precision, "adds": adds, "after": true}));
        for l in 0..s.layers {
            let n = |x: &str| format!("nar.{l}.{x}");
            for (part, of) in [("n1", "nar_input_layernorm"), ("n2", "nar_pre_mlp_layernorm"), ("qn", "nar_self_attn.q_norm"), ("kn", "nar_self_attn.k_norm")] { m.vector(&n(part), own, st.tensor(&format!("model.layers.{l}.{of}.weight"))?, 0); }
            let with = |parts: &[(&str, usize)], fused: &str| adds(loras, true, Some(l), parts, fused);
            put(m, &n("qkv"), st.qkv(l, "nar_", [s.heads * HD, s.kv * HD, s.kv * HD], false)?, "qkv", false, false, with(&[("q_proj", s.heads * HD), ("k_proj", s.kv * HD), ("v_proj", s.kv * HD)], "qkv_proj")?);
            put(m, &n("out"), st.one(&format!("model.layers.{l}.nar_self_attn.o_proj"))?, "tiles", false, false, with(&[("o_proj", d)], "")?);
            put(m, &n("up"), st.gate_up(l, "nar_", [s.ffn; 2], false)?, "tiles", true, false, with(&[("gate_proj", s.ffn), ("up_proj", s.ffn)], "gate_up_proj")?);
            put(m, &n("down"), st.one(&format!("model.layers.{l}.nar_mlp.down_proj"))?, "tiles", false, true, with(&[("down_proj", d)], "")?);
        }
        m.vector("nar.norm", own, st.tensor("model.norm.weight")?, 0);
        // the small linears around the layers: in 16 bits, whatever the file has
        for (name, of, [out, inner]) in [("nar.in", "vae2llm", [d, LATENT]), ("nar.last", "llm2vae", [LATENT, d])] {
            if st.shape_of(&format!("{of}.weight"))? != [out, inner] { bail!("{}: unexpected latents of YuE2", st.path); }
            let rows: Vec<usize> = (0..out).collect();
            let mut w = [engine.rows(&st.path, &[(st.tensor(&format!("{of}.weight"))?, &rows)])?.remove(0), engine.values(t, &[st.tensor(&format!("{of}.bias"))?])?.remove(0)];
            let now = w.clone();
            // (all changes together, then onto what is there: one rounding of the sum)
            let mut more = [vec![0f32; w[0].len()], vec![0f32; w[1].len()]];
            for l in loras {
                for c in l.whole.iter().filter(|c| c.m.part == of) {
                    let (v, i) = (engine.values(&l.st, &[&c.key])?.remove(0), usize::from(c.bias));
                    if v.len() != w[i].len() { bail!("{}: {} has {} values, not {}", l.path, c.key, v.len(), w[i].len()); }
                    for ((d, v), now) in more[i].iter_mut().zip(v).zip(&now[i]) { *d += l.strength * if c.replace { v - now } else { v }; }
                }
            }
            for (w, d) in w.iter_mut().flatten().zip(more.iter().flatten()) { *w += d; }
            let (v, b) = (m.numbers(&w[0]), m.numbers(&w[1]));
            m.matrix_told(name, json!({"values": v, "shape": [out, inner], "bias": b, "file": own, "lay": "plain", "after": true, "adds": adds(loras, true, None, &[(of, out)], "")?}));
        }
        for i in [0, 2] {
            let of = format!("time_embedder.mlp.{i}");
            m.matrix_told(&format!("nar.t{i}"), json!({"file": own, "of": st.one(&of)?, "lay": "plain", "bias": true, "precision": {"w": "bf16", "a": "bf16"}, "after": true, "adds": adds(loras, true, None, &[(of.as_str(), st.shape_of(&format!("{of}.weight"))?[0])], "")?}));
        }
        let places = st.shape_of("latent_pos_embed.pe").ok().filter(|p| p.len() == 2 && p[1] == d).map_or(0, |p| p[0]);
        if places > 0 { m.table("nar.places", own, &[st.tensor("latent_pos_embed.pe")?], None); }
        let mut hum = Vec::new();
        for (i, l) in loras.iter().enumerate() {
            for (layer, w, b) in &l.hum {
                let fits = |n: &str, want: usize| l.st.shape(n).is_ok_and(|s| s.iter().product::<usize>() == want);
                if *layer >= s.layers || !fits(w, d * LATENT) || b.as_ref().is_some_and(|b| !fits(b, d)) { bail!("{}: a hum adapter for another model", l.path); }
                let (n, file) = (format!("nar.hum{}", hum.len()), format!("lora{i:02}"));
                m.vector(&n, &file, w, 0);
                match b { Some(b) => m.vector(&format!("{n}.b"), &file, b, 0), None => m.data(&format!("{n}.b"), &vec![0.0; d]) }
                hum.push(HumAt { layer: *layer, much: l.strength });
            }
        }
        Ok(Sound { s, wide: st.shape_of("time_embedder.mlp.0.weight")?[1], places, hum })
    }
    pub fn layers(&self) -> usize { self.s.layers }
    /// A hum has an effect on it.
    pub fn hums(&self) -> bool { !self.hum.is_empty() }

    /// Runs of frames a song goes in: how many fit behind so many prompt tokens (chunk_ranges of protocol.py).
    pub fn runs(frames: usize, prompt: usize) -> Result<Vec<(usize, usize)>> {
        let size = CONTEXT.saturating_sub(prompt + 3) / 2;
        if frames < 1 || size < 1 { bail!("a prompt of {prompt} tokens leaves no room for sound"); }
        Ok((0..frames).step_by(size).map(|a| (a, (a + size).min(frames))).collect())
    }

    /// The rows of times, `[n][width]`: a sinusoid through two linears.
    fn times(&self, engine: &Engine, m: &Model, times: &[f64]) -> Result<Vec<f32>> {
        let (n, h, d) = (times.len(), self.wide / 2, self.s.hidden);
        let mut e = vec![0f32; n * self.wide];
        for (t, e) in times.iter().zip(e.chunks_exact_mut(self.wide)) {
            for i in 0..h {
                let g = f64::from(time_of(*t) as f32 * (f64::from(-(10000f64.ln()) as f32 * i as f32 / h as f32).exp() as f32));
                (e[i], e[h + i]) = (g.cos() as f32, g.sin() as f32);
            }
        }
        // (a row at a time: a product of one row is not the product of many)
        let through = |x: &[f32], wide: usize, w: &str| -> Result<Vec<f32>> {
            let mut p = Plan::new();
            let y = p.buffer(n * d);
            for (i, r) in x.chunks_exact(wide).enumerate() {
                let r = p.input(&halves(r));
                p.dense(&r, w, y.at(i * d), 1, Act::None, true);
            }
            p.read(&y, n * d);
            Ok(engine.run(m, p)?.remove(0))
        };
        let mut a = through(&e, self.wide, "nar.t0")?;
        for v in &mut a { *v /= 1.0 + f64::from(-*v).exp() as f32; }
        through(&a, d, "nar.t2")
    }

    /// `[frames + 2][width]` of what a hum's linear adds: for the rows of the frames their latents through it, for all its shift.
    fn hum_rows(&self, p: &mut Plan, i: usize, hum: Option<&At>, y: &At, rows: usize) {
        let (d, w) = (self.s.hidden, |e: &str| At::from(format!("nar.hum{i}{e}").as_str()));
        let mut put = |x: Option<At>, y: At, n: usize| p.op("scaled_dot_rows", &[("w", w("").into()), ("b", w(".b").into()), ("x", x.into()), ("y", y.into()), ("n", n.into()), ("h", d.into()), ("k", LATENT.into()), ("much", self.hum[i].much.into())]);
        put(None, y.clone(), rows);
        if let Some(z) = hum { put(Some(z.clone()), y.at(d), rows - 2); }
    }

    /// What is the same in every step: x, the turns of the rows, what goes onto them in front of the layers with the hum and (guided) without it. -> its names, to be let go of
    fn begin(&self, engine: &Engine, m: &Model, q: &Piece, x: &[f32], guided: bool) -> Result<Vec<String>> {
        let (n, d, rows) = (q.frames * LATENT, self.s.hidden, q.frames + 2);
        if q.frames < 1 || q.tokens + rows > CONTEXT { bail!("{} tokens and {} frames are more than YuE2's context of {CONTEXT}", q.tokens, q.frames); }
        if x.len() != n || q.hum.is_some_and(|h| h.0.len() != n) { bail!("{} values for {} frames", x.len(), q.frames); }
        let (mut p, mut names) = (Plan::new(), Vec::new());
        let mut kept = |p: &mut Plan, name: String, n: usize| { let a = p.kept(&name, n); names.push(name); a };
        { let v = p.input(x); let y = kept(&mut p, "flow.x".into(), n); p.copy(&v, &y, n); }
        for with in if guided { &[true, false][..] } else { &[true] } {
            let base = kept(&mut p, format!("flow.base{}", u8::from(*with)), rows * d);
            self.places(&mut p, &base, rows);
            // (an adapter's shift is there without a hum too)
            let z = q.hum.filter(|_| *with && self.hums()).map(|h| p.input(h.0));
            for (i, h) in self.hum.iter().enumerate() {
                let to = if h.layer == 0 { p.buffer(rows * d) } else { kept(&mut p, format!("flow.hum{}.{i}", u8::from(*with)), rows * d) };
                self.hum_rows(&mut p, i, z.as_ref(), &to, rows);
                if h.layer == 0 { p.add(&to, &base, &base, rows * d); }
            }
        }
        for v in ["flow.va", "flow.vb"] { kept(&mut p, v.into(), n); }
        engine.send(m, p)?;
        Ok(names)
    }

    /// Noise `[frames][64]` through the flow.
    pub fn flow(&self, engine: &Engine, m: &Model, q: &Piece, noise: &[f32], solver: Solver, steps: usize) -> Result<Vec<f32>> {
        let d = self.s.hidden;
        let times: Vec<f64> = (0..steps).flat_map(|s| solver.times(s, steps)).collect();
        let each = times.len() / steps;
        let guided = self.hums() && q.hum.is_some_and(|h| h.1 != 1.0);
        let kept = self.begin(engine, m, q, noise, guided)?;
        let rows = self.times(engine, m, &times)?;
        // the plans of a step: of the solver of two steps the first has nothing behind it, and then its two buffers change places
        let mut plans: [Option<(Made, Vec<At>)>; 3] = [None, None, None];
        let mut sent: VecDeque<Running> = VecDeque::new();
        for s in 0..steps {
            let kind = if solver == Solver::Ab2 && s > 0 { 2 - s % 2 } else { 0 };
            let row = |i: usize| &rows[(s * each + i) * d..(s * each + i + 1) * d];
            let (plan, t) = plans[kind].get_or_insert_with(|| {
                let mut p = Plan::new();
                let t: Vec<At> = (0..each).map(|i| p.input(row(i))).collect();
                self.step(&mut p, q, &t, solver, (1.0 / steps as f64) as f32, kind, guided);
                (engine.made(m, p), t)
            });
            t.iter().enumerate().for_each(|(i, t)| plan.set(t, row(i)));
            sent.push_back(engine.again(plan)?);
            // (enough stand in line)
            if sent.len() > 3 { engine.end(sent.pop_front().expect("some are under way"))?; }
        }
        for r in sent { engine.end(r)?; }
        let mut p = Plan::new();
        p.read(&"flow.x".into(), noise.len());
        kept.iter().for_each(|k| p.let_go(k));
        let z = engine.run(m, p)?.remove(0);
        if z.iter().any(|v| !v.is_finite()) { bail!("the sound half gave what is no number"); }
        Ok(z)
    }

    /// The rows' numbers as sinusoids.
    fn places(&self, p: &mut Plan, y: &At, rows: usize) {
        let d = self.s.hidden;
        let n = rows.min(self.places);
        if n > 0 {
            let (at, off) = (p.input(&(0..n as i32).collect::<Vec<_>>()), p.input(&[0i32]));
            p.sum_rows(Sum { codes: Some(Codes { tables: "nar.places".into(), tall: self.places, off, codes: at, books: 1, apart: 1 }), add: None }, y, [n, d]);
        }
        if rows > n {
            let more: Vec<f32> = (n..rows).flat_map(|i| (0..d).step_by(2).flat_map(move |k| {
                let a = f64::from(i as f32 * f64::from(k as f32 * (-(10000f64.ln()) / d as f64) as f32).exp() as f32);
                [half(a.sin() as f32), half(a.cos() as f32)]
            })).collect();
            let v = p.input(&more);
            p.copy(&v, y.at(n * d), more.len());
        }
    }

    /// What flows at x: v, all `[frames][64]`. t: the time's row; with: with the hum.
    fn velocity(&self, p: &mut Plan, q: &Piece, x: &At, t: &At, v: &At, with: bool) {
        let (rows, d, s) = (q.frames + 2, self.s.hidden, &self.s);
        // (zeros in the first row and the last: nobody writes there)
        let (xb, h) = (p.buffer(rows * LATENT / 2), p.buffer(rows * d));
        p.op("half_rows", &[("x", x.into()), ("y", xb.at(LATENT / 2).into()), ("n", (q.frames * LATENT).into())]);
        p.dense(&xb, "nar.in", &h, rows, Act::None, true);
        p.op("add_row", &[("x", (&h).into()), ("v", t.into()), ("rows", rows.into()), ("h", d.into())]);
        p.add(format!("flow.base{}", u8::from(with)).as_str(), &h, &h, rows * d);
        for l in 0..s.layers {
            for (i, _) in self.hum.iter().enumerate().filter(|u| l > 0 && u.1.layer == l) { p.add(format!("flow.hum{}.{i}", u8::from(with)).as_str(), &h, &h, rows * d); }
            let n = |x: &str| format!("nar.{l}.{x}");
            p.op("attend_behind", &[
                ("x", (&h).into()), ("norm", At::from(n("n1").as_str()).into()), ("qkv", n("qkv").as_str().into()), ("out", n("out").as_str().into()), ("q_norm", At::from(n("qn").as_str()).into()),
                ("k_norm", At::from(n("kn").as_str()).into()), ("cs", At::from("turns").at(q.tokens * HD).into()), ("before", At::from(q.front).at(l * q.kept).into()), ("rows", rows.into()), ("n", q.tokens.into()), ("heads", s.heads.into()),
                ("kv_heads", s.kv.into()), ("eps", EPS.into()), ("int8", q.int8.into()),
            ]);
            p.op("swiglu_onto", &[("x", (&h).into()), ("norm", At::from(n("n2").as_str()).into()), ("up", n("up").as_str().into()), ("down", n("down").as_str().into()), ("rows", rows.into()), ("eps", EPS.into())]);
        }
        let y = p.buffer(q.frames * d / 2);
        p.norm_rows(h.at(d), "nar.norm", &y, [q.frames, d], EPS);
        p.dense(&y, "nar.last", v, q.frames, Act::None, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn step(&self, p: &mut Plan, q: &Piece, t: &[At], solver: Solver, dt: f32, kind: usize, guided: bool) {
        let n = q.frames * LATENT;
        let onto = |p: &mut Plan, x: &At, a: f32, y: &At, b: f32| p.op("axpby", &[("x", x.into()), ("a", a.into()), ("y", y.into()), ("b", b.into()), ("n", n.into())]);
        let eval = |p: &mut Plan, x: &At, t: &At, v: &At| {
            self.velocity(p, q, x, t, v, true);
            if let Some((_, g)) = q.hum.filter(|_| guided) {
                let u = p.buffer(n);
                self.velocity(p, q, x, t, &u, false);
                onto(p, &u, 1.0 - g, v, g);
            }
        };
        let (x, a, b) = (At::from("flow.x"), At::from("flow.va"), At::from("flow.vb"));
        let moved = |p: &mut Plan, v: &At, dt: f32| { let y = p.buffer(n); p.copy(&x, &y, n); onto(p, v, -dt, &y, 1.0); y };
        match solver {
            Solver::Midpoint => {
                eval(p, &x, &t[0], &a);
                let y = moved(p, &a, dt / 2.0);
                eval(p, &y, &t[1], &b);
                onto(p, &b, -dt, &x, 1.0);
            }
            Solver::Heun => {
                eval(p, &x, &t[0], &a);
                let y = moved(p, &a, dt);
                eval(p, &y, &t[1], &b);
                onto(p, &a, -dt / 2.0, &x, 1.0);
                onto(p, &b, -dt / 2.0, &x, 1.0);
            }
            Solver::Euler => { eval(p, &x, &t[0], &a); onto(p, &a, -dt, &x, 1.0); }
            Solver::Ab2 => {
                let (now, before) = if kind == 1 { (&b, &a) } else { (&a, &b) };
                eval(p, &x, &t[0], now);
                onto(p, now, if kind == 0 { -dt } else { -1.5 * dt }, &x, 1.0);
                if kind > 0 { onto(p, before, 0.5 * dt, &x, 1.0); }
            }
        }
    }
    /// What flows at x at some times, with the hum and (guided) without it: for tests.
    pub fn look(&self, engine: &Engine, m: &Model, q: &Piece, x: &[f32], times: &[f64], with: bool) -> Result<Vec<Vec<f32>>> {
        let kept = self.begin(engine, m, q, x, !with)?;
        let t = self.times(engine, m, times)?;
        let mut out = Vec::new();
        for r in t.chunks_exact(self.s.hidden) {
            let mut p = Plan::new();
            let (t, v) = (p.input(r), p.buffer(x.len()));
            self.velocity(&mut p, q, &"flow.x".into(), &t, &v, with);
            p.read(&v, x.len());
            out.push(engine.run(m, p)?.remove(0));
        }
        let mut p = Plan::new();
        kept.iter().for_each(|k| p.let_go(k));
        engine.send(m, p)?;
        Ok(out)
    }
}

/// The nearest 16-bit value, ties to the even one, as fp32.
pub fn half(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b + 0x7fff + (b >> 16 & 1)) & 0xffff_0000)
}
/// ... two of them in a value of 32 bits
pub fn halves(v: &[f32]) -> Vec<u32> { v.chunks(2).map(|c| half(c[0]).to_bits() >> 16 | half(c.get(1).copied().unwrap_or(0.0)).to_bits() & 0xffff_0000).collect() }

/// A time as the model sees it: through a logit and a sigmoid of its own precision.
fn time_of(t: f64) -> f64 {
    let raw = if t >= 1.0 { 20.0 } else if t <= 0.0 { -20.0 } else { (t / (1.0 - t)).ln().clamp(-20.0, 20.0) };
    f64::from(half(1.0f32 / (1.0f32 + f64::from(-half(raw as f32)).exp() as f32)))
}
