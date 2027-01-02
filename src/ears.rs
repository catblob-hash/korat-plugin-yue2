//! The codes a recording would have been sung from: YuE2's makers did not publish what turns sound into codes, others trained heads for it on MERT-v2-FullSong (yue2-mothersuperior-realaudio-tokenizer-v4
//! and its successors, one structure): the state behind one block of MERT over pieces of 30 seconds, brought to 25 frames a second and normed a channel over the whole song, then a small transformer over
//! windows of 512 frames, half overlapping, the middle of each kept.

use korat_plugin::model::{At, Engine, Field, Maker, Model, Ops, Plan, Tensors};
use korat_plugin::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::mert::{DIM, LD, Mert, Names, RATE, ROWS_A_SECOND, heard, told};

const WINDOW: usize = 512;
const WIDTH: usize = 512;
const CODES: usize = 32_768;
/// Behind block 20, counted from 0.
const BLOCKS: usize = 21;
const PIECE: usize = 30 * RATE;
/// Windows side by side: none sees another.
const SIDE: usize = 8;

pub fn is(t: &Tensors) -> bool { ["inp.weight", "pos", "enc.layers.0.self_attn.in_proj_weight", "head.weight"].iter().all(|n| t.has(n)) }

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Ears { mert: Mert, layers: usize }

fn n(s: &str) -> At { At::from(format!("ears.{s}").as_str()) }
impl Ears {
    /// mert: MERT-v2-FullSong's own file (a merged SheetSage2's attention is another).
    pub fn load(engine: &Engine, key: &str, path: &str, mert: &str) -> Result<(Ears, Model)> {
        let m = engine.model(key, |m| {
            let (t, own) = (engine.tensors(mert, &[])?, engine.tensors(path, &[])?);
            let st = Names::of(&t, mert, "mert");
            if !is(&own) { bail!("{path} turns no sound into YuE2's codes"); }
            if !st.mert() || st.has("decoder.layers.0.fc1.weight") { bail!("{mert} is not MERT-v2-FullSong as it was published"); }
            m.file("mert", mert, &[], &[]);
            m.file("own", path, &[], &[]);
            let e = Ears { mert: Mert::load(m, &st, None)?, layers: Ears::parts(m, &own, path)? };
            if e.mert.layers < BLOCKS { bail!("{mert}: {} blocks", e.mert.layers); }
            m.host(serde_json::to_value(e)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    fn parts(m: &mut Maker, st: &Tensors, path: &str) -> Result<usize> {
        let layers = (0..).take_while(|l| st.has(&format!("enc.layers.{l}.linear1.weight"))).count();
        for (name, want) in [("inp.weight", &[WIDTH, DIM][..]), ("head.weight", &[CODES, WIDTH]), ("enc.layers.0.self_attn.in_proj_weight", &[3 * WIDTH, WIDTH]), ("enc.layers.0.linear2.weight", &[WIDTH, 4 * WIDTH])] {
            if st.shape(name)? != want { bail!("{path}: a head of another size"); }
        }
        if st.shape("pos")?.iter().product::<usize>() != WINDOW * WIDTH { bail!("{path}: a head of another size"); }
        for name in ["inp", "head"] { m.matrix_told(&format!("ears.{name}"), told("own", &[name], "plain", false, true)); }
        m.vector("ears.pos", "own", "pos", 0);
        for e in ["weight", "bias"] { m.vector(&format!("ears.norm.{e}"), "own", &format!("norm.{e}"), 0); }
        for l in 0..layers {
            let (b, to) = (format!("enc.layers.{l}."), |x: &str| format!("ears.{l}.{x}"));
            for (name, x) in [("n1", "norm1"), ("n2", "norm2")] { for e in ["weight", "bias"] { m.vector(&to(&format!("{name}.{e}")), "own", &format!("{b}{x}.{e}"), 0); } }
            // (torch's MultiheadAttention: in_proj_weight, in_proj_bias)
            m.matrix_told(&to("qkv"), told("own", &[&format!("{b}self_attn.in_proj")], "qkv", false, true));
            m.matrix_told(&to("out"), told("own", &[&format!("{b}self_attn.out_proj")], "tiles", false, true));
            m.matrix_told(&to("up"), told("own", &[&format!("{b}linear1")], "tiles", false, true));
            m.matrix_told(&to("down"), told("own", &[&format!("{b}linear2")], "tiles", true, true));
        }
        Ok(layers)
    }

    /// Mono at 24 kHz, at least a second -> a code a frame, 25 a second.
    pub fn codes(&self, engine: &Engine, m: &Model, pcm: &[f32]) -> Result<Vec<u32>> { self.head(engine, m, self.features(engine, m, pcm)?) }
    /// The rows the head reads stay on the card as "ears.rows", with one of zeros behind them. -> how many
    pub fn features(&self, engine: &Engine, m: &Model, pcm: &[f32]) -> Result<usize> {
        heard("what hears YuE2's codes", pcm, RATE)?;
        // (a last piece under a second is left out)
        let pieces: Vec<&[f32]> = pcm.chunks(PIECE).filter(|c| c.len() >= RATE).collect();
        let from: usize = pieces.iter().map(|c| Mert::rows(c.len())).sum();
        let rows = (pcm.len() as f64 / RATE as f64 * ROWS_A_SECOND as f64).round_ties_even() as usize;
        let mut at = 0;
        for c in pieces {
            let mut p = Plan::new();
            let all = if at == 0 { p.kept("ears.heard", from * LD) } else { "ears.heard".into() };
            let x = p.input(c);
            self.mert.run(&mut p, &x, c.len(), BLOCKS, &all.at(at * LD), None);
            engine.send(m, p)?;
            at += Mert::rows(c.len());
        }
        let mut p = Plan::new();
        let y = p.kept("ears.rows", (rows + 1) * DIM / 2);
        p.op("even_rows", &[("x", At::from("ears.heard").into()), ("y", (&y).into()), ("from", from.into()), ("ld", LD.into()), ("rows", rows.into()), ("c", DIM.into())]);
        p.let_go("ears.heard");
        engine.send(m, p)?;
        Ok(rows)
    }
    fn head(&self, engine: &Engine, m: &Model, t: usize) -> Result<Vec<u32>> {
        let past = t.saturating_sub(WINDOW);
        // a window every half of one, the last moved back until it ends with the rows
        let starts: Vec<usize> = (0..1 + past.div_ceil(WINDOW / 2)).map(|i| (i * WINDOW / 2).min(past)).collect();
        // the first row a window answers for: near its ends it knows one side only, so each takes over a quarter behind its start and keeps the rows until the next one does
        let first = |i: usize| if i == starts.len() { t } else if i > 0 { starts[i] + WINDOW / 4 } else { 0 };
        let mut sent = Vec::new();
        for part in starts.chunks(SIDE) {
            let rows = part.len() * WINDOW;
            let mut p = Plan::new();
            let (x, r, v) = (p.buffer(rows * WIDTH), p.buffer(rows * DIM / 2), p.buffer(rows * WIDTH / 2));
            let of: Vec<i32> = part.iter().flat_map(|s| (0..WINDOW).map(move |r| (s + r).min(t) as i32)).collect();
            let of = p.input(&of);
            p.op("take_half_rows", &[("x", At::from("ears.rows").into()), ("idx", (&of).into()), ("y", (&r).into()), ("n", rows.into()), ("tall", (t + 1).into()), ("h", DIM.into())]);
            let places: Vec<i32> = (0..rows).map(|r| (r % WINDOW) as i32).collect();
            let places = p.input(&places);
            p.op("sum_rows", &[("add", n("pos").into()), ("add_row", (&places).into()), ("y", (&x).into()), ("n", rows.into()), ("h", WIDTH.into()), ("all", WINDOW.into())]);
            p.op("project_rows", &[("x", (&r).into()), ("w", n("inp").into()), ("y", (&x).into()), ("rows", rows.into()), ("to", 2usize.into())]);
            let apart = (part.len() > 1).then(|| { let e = |k: usize| (0..rows).map(|r| ((r / WINDOW + k) * WINDOW) as i32).collect::<Vec<_>>(); (p.input(&e(0)), p.input(&e(1))) });
            let (lo, hi) = apart.map_or((None, None), |a| (Some(a.0), Some(a.1)));
            for l in 0..self.layers {
                let at = |e: &str| Field::from(n(&format!("{l}.{e}")));
                p.op("attend_self", &[("x", (&x).into()), ("w", at("n1.weight")), ("b", at("n1.bias")), ("qkv", at("qkv")), ("out", at("out")), ("lo", lo.clone().into()), ("hi", hi.clone().into()), ("v", (&v).into()), ("rows", rows.into()), ("heads", 8usize.into())]);
                p.op("feed_forward", &[("x", (&x).into()), ("w", at("n2.weight")), ("b", at("n2.bias")), ("up", at("up")), ("down", at("down")), ("rows", rows.into())]);
            }
            let (y, l, best) = (p.buffer(rows * WIDTH / 2), p.buffer(rows * CODES), p.buffer(rows));
            p.op("layer_norm_rows", &[("x", (&x).into()), ("w", n("norm.weight").into()), ("b", n("norm.bias").into()), ("y", (&y).into()), ("rows", rows.into()), ("h", WIDTH.into())]);
            p.op("project_rows", &[("x", (&y).into()), ("w", n("head").into()), ("y", (&l).into()), ("rows", rows.into()), ("to", 1usize.into())]);
            p.op("argmax_rows", &[("x", (&l).into()), ("y", (&best).into()), ("rows", rows.into()), ("v", CODES.into())]);
            p.read(&best, rows);
            sent.push(engine.start(m, p)?);
        }
        let mut out = vec![0; t];
        for (k, r) in sent.into_iter().enumerate() {
            let best = engine.end(r)?.remove(0);
            for (b, l) in best.chunks_exact(WINDOW).enumerate() {
                let i = k * SIDE + b;
                for t in first(i)..first(i + 1) { out[t] = l[t - starts[i]].to_bits(); }
            }
        }
        let mut p = Plan::new();
        p.let_go("ears.rows");
        engine.run(m, p)?;
        Ok(out)
    }
}
