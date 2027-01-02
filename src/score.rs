//! SheetSage2 (M-A-P): a recording -> the tokens of its lead sheet (`sheet.rs` says what they mean). MERT-v2-FullSong with adapters on its attention hears 300 seconds at a time, all its states mixed; a
//! BART decoder of six layers writes one event after the other, each norm behind its part, under a grammar of what may follow what.

use std::collections::VecDeque;

use korat_plugin::model::{At, Engine, Maker, Model, Ops, PAGE, Plan, To};
use korat_plugin::{Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::mert::{DIM, LD, Mert, Names, RATE, ROWS_A_SECOND, heard, told};
use crate::sheet::{CHORD, CONTEXT, END, GO_ON, KEY, KEYS_END, LENGTH, LENGTHS_END, METER, NOTE, OUT, PLACE, SECTION, STAMP, TASKS};

const WIDTH: usize = 512;
const HEADS: usize = 8;
const HD: usize = WIDTH / HEADS;
const FFN: usize = 2048;
const VOCAB: usize = LENGTHS_END as usize;
/// Values from one row of logits to the next.
const WIDE: usize = VOCAB.next_multiple_of(32);
/// Seconds it hears at a time.
pub const SECONDS: usize = 300;
/// Rows of a prompt at a time.
const PASS: usize = 64;

// ---------------- what may follow what ----------------
/// What happens at one moment is written in the order of its kinds' numbers. 0: a step to the next moment, 1 .. 8: what can happen there; none: what no score has.
fn kind(t: u32) -> Option<usize> {
    const FIRST: [u32; 10] = [GO_ON, STAMP, METER, PLACE, SECTION, KEY, CHORD, NOTE, LENGTH, LENGTHS_END];
    if t < FIRST[0] || t >= FIRST[9] || (KEYS_END..CHORD).contains(&t) { return None; }
    Some(FIRST.iter().rposition(|f| t >= *f).expect("not under the first"))
}
/// What a score may go on with hangs on the kind of its last token and, behind steps forward, on how many of them stand in a row. A state says both: 0 nothing yet, 1 .. STEPS so many steps (STEPS: or
/// more), then the other kinds in the order of their numbers.
const STEPS: usize = 4;
const STATES: usize = 1 + STEPS + 8;
/// Kinds of tokens for the card: those of [`kind`], an end, and what never comes.
const KINDS: usize = 11;
/// The state with a token of this kind behind it.
fn after(state: usize, k: usize) -> usize {
    match k { 0 => if state > STEPS { 1 } else { STEPS.min(state + 1) }, 1..9 => STEPS + k, _ => state }
}
fn may(state: usize, t: u32) -> bool {
    // (0: nothing has happened at this moment yet)
    let last = state.saturating_sub(STEPS);
    if t == END { return last > 0; }
    let Some(k) = kind(t) else { return false };
    if k == 0 { return state != STEPS; }
    match last {
        2 => k == 3, // a new meter begins at a place in its bar
        7 => k >= 7, // a chord's next note, or how long this one is
        8 => k == 7,
        _ => k > last && k <= 7,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sheet { mert: Mert, layers: usize, /** the shares of MERT's states */ mix: Vec<f32> }

fn n(s: &str) -> At { At::from(format!("sheet.{s}").as_str()) }
/// Pages of the sequence that is written, and of what it listens to.
const SELF: usize = CONTEXT.div_ceil(PAGE);
const CROSS: usize = (SECONDS * ROWS_A_SECOND).div_ceil(PAGE);

impl Sheet {
    /// mert: MERT-v2-FullSong's own file, where `path` holds only what was trained on top of it.
    pub fn load(engine: &Engine, key: &str, path: &str, mert: Option<&str>) -> Result<(Sheet, Model)> {
        let m = engine.model(key, |m| {
            let t = engine.tensors(path, &[])?;
            let st = Names::of(&t, path, "own");
            if !st.sheet() { bail!("{path} is no SheetSage2"); }
            m.file("own", path, &[], &[]);
            let net = if st.mert() { Mert::load(m, &st, None)? } else {
                let Some(p) = mert else { bail!("{path} holds what SheetSage2 adds to MERT-v2-FullSong: that model's own file is needed beside it") };
                let t = engine.tensors(p, &[])?;
                let parent = Names::of(&t, p, "mert");
                if !parent.mert() { bail!("{p} is no MERT-v2-FullSong"); }
                m.file("mert", p, &[], &[]);
                Mert::load(m, &parent, Some(&st))?
            };
            if net.layers != 24 { bail!("{path}: {} blocks", net.layers); }
            let w = engine.values(&t, &[st.tensor("layer_weight")?])?.remove(0);
            if w.len() != 25 { bail!("{path}: {} states mixed", w.len()); }
            let most = f64::from(w.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let e: Vec<f64> = w.iter().map(|v| (f64::from(*v) - most).exp()).collect();
            let sum: f64 = e.iter().sum();
            let s = Sheet { mert: net, layers: Sheet::parts(engine, m, &st)?, mix: e.iter().map(|v| (v / sum) as f32).collect() };
            m.host(serde_json::to_value(s)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    fn parts(engine: &Engine, m: &mut Maker, st: &Names) -> Result<usize> {
        let layers = (0..).take_while(|l| st.has(&format!("decoder.layers.{l}.fc1.weight"))).count();
        let sized = |x: &str, want: usize| if st.values(x) >= want { st.tensor(x) } else { bail!("{}: {x} is not of the size known here", st.path) };
        sized("encoder_projection.weight", WIDTH * DIM)?;
        m.matrix_told("sheet.proj", told("own", &[st.matrix("encoder_projection")?], "plain", false, true));
        for l in 0..layers {
            let (b, to) = (format!("decoder.layers.{l}."), |x: &str| format!("sheet.{l}.{x}"));
            for (name, x) in [("n1", "self_attn_layer_norm"), ("n2", "encoder_attn_layer_norm"), ("n3", "final_layer_norm")] {
                for e in ["weight", "bias"] { m.vector(&to(&format!("{name}.{e}")), "own", sized(&format!("{b}{x}.{e}"), WIDTH)?, 0); }
            }
            for (name, parts, rows, inner) in [
                ("qkv", &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"][..], WIDTH, WIDTH), ("o", &["self_attn.out_proj"], WIDTH, WIDTH), ("q", &["encoder_attn.q_proj"], WIDTH, WIDTH),
                ("kv", &["encoder_attn.k_proj", "encoder_attn.v_proj"], WIDTH, WIDTH), ("xo", &["encoder_attn.out_proj"], WIDTH, WIDTH), ("up", &["fc1"], FFN, WIDTH), ("down", &["fc2"], WIDTH, FFN),
            ] {
                for x in parts { sized(&format!("{b}{x}.weight"), rows * inner)?; }
                let of = parts.iter().map(|x| st.matrix(&format!("{b}{x}"))).collect::<Result<Vec<_>>>()?;
                // (the kernel of a step has no biases: the stage behind a matrix adds them)
                m.matrix_told(&to(name), told("own", &of, "steps", false, name == "kv"));
                if name == "kv" { continue; }
                let bias = parts.iter().map(|x| sized(&format!("{b}{x}.bias"), rows)).collect::<Result<Vec<_>>>()?;
                m.padded(&to(&format!("{name}.b")), &engine.values(st.st, &bias)?.concat());
            }
        }
        for e in ["weight", "bias"] { m.vector(&format!("sheet.en.{e}"), "own", sized(&format!("decoder.layernorm_embedding.{e}"), WIDTH)?, 0); }
        sized("token_embedding.weight", VOCAB * WIDTH)?;
        // (BART's positions begin at 2: their table lies behind the words')
        sized("decoder.embed_positions.weight", (CONTEXT + 2) * WIDTH)?;
        m.table("sheet.words", "own", &[st.tensor("token_embedding.weight")?, st.tensor("decoder.embed_positions.weight")?], None);
        m.matrix_told("sheet.head", json!({"file": "own", "of": [st.matrix("token_embedding")?], "lay": "table"}));
        let bias: Vec<f32> = (0..STATES).flat_map(|s| (0..VOCAB as u32).map(move |t| if may(s, t) { 0.0 } else { f32::NEG_INFINITY })).collect();
        m.data("sheet.may", &bias);
        m.data("sheet.kind", &(0..VOCAB as u32).map(|t| if t == END { 9.0 } else { kind(t).map_or(10.0, |k| k as f32) }).collect::<Vec<_>>());
        m.data("sheet.after", &(0..STATES).flat_map(|s| (0..KINDS).map(move |k| after(s, k) as f32)).collect::<Vec<_>>());
        Ok(layers)
    }

    /// Mono at 24 kHz, at most 300 s: what the decoder listens to from now on, until [`Sheet::gone`].
    pub fn hear(&self, engine: &Engine, m: &Model, pcm: &[f32]) -> Result {
        heard("SheetSage2", pcm, 1025)?;
        let all = SECONDS * RATE;
        if pcm.len() > all { bail!("SheetSage2 hears up to {SECONDS} seconds at a time"); }
        let rows = Mert::rows(all);
        let mut p = Plan::new();
        // (silence behind it, as the model was trained)
        let (x, came) = (p.buffer(all), p.input(pcm));
        p.copy(&came, &x, pcm.len());
        let (h, mixed) = (p.buffer(rows * LD), p.buffer(rows * LD));
        self.mert.run(&mut p, &x, all, self.mert.layers, &h, Some(&mut |p: &mut Plan, i: usize| {
            p.op("mix_onto", &[("x", (&h).into()), ("w", self.mix[i].into()), ("y", (&mixed).into()), ("n", (rows * LD).into()), ("first", (i == 0).into())]);
        }));
        let e = p.buffer(rows * WIDTH / 2);
        p.op("project_rows", &[("x", (&mixed).into()), ("w", n("proj").into()), ("y", (&e).into()), ("rows", rows.into()), ("ldx", LD.into()), ("full", true.into())]);
        let [k, v] = ["k", "v"].map(|x| p.kept(&format!("sheet.cross.{x}"), self.layers * CROSS * PAGE * WIDTH / 2));
        let zeros = p.input(&vec![0i32; rows]);
        let at = p.input(&(0..rows as i32).collect::<Vec<_>>());
        let table = p.input(&(0..CROSS as i32).collect::<Vec<_>>());
        for l in 0..self.layers {
            let kv = p.buffer(rows * WIDTH);
            p.op("project_rows", &[("x", (&e).into()), ("w", n(&format!("{l}.kv")).into()), ("y", (&kv).into()), ("rows", rows.into())]);
            let from = l * CROSS * PAGE * WIDTH / 2;
            p.op("keep_still", &[
                ("x", (&kv).into()), ("slot", (&zeros).into()), ("pos", (&at).into()), ("table", (&table).into()), ("k", k.at(from).into()), ("v", v.at(from).into()), ("rows", rows.into()), ("kv_heads", HEADS.into()), ("d", HD.into()),
                ("pages", CROSS.into()), ("slots", 1usize.into()), ("most", CROSS.into()),
            ]);
        }
        engine.send(m, p)
    }
    pub fn gone(&self, engine: &Engine, m: &Model) -> Result {
        let mut p = Plan::new();
        for x in ["cross.k", "cross.v", "self.k", "self.v", "next", "state"] { p.let_go(&format!("sheet.{x}")); }
        engine.run(m, p)?;
        Ok(())
    }

    /// Rows of tokens at places `at` ..: codes `[rows][2]` (a token, its place). -> the logits `[last][WIDE]` of so many of the last ones. The inputs that a loop sets anew: the places, how much each row
    /// sees.
    fn pass(&self, p: &mut Plan, codes: &At, at: usize, rows: usize, last: usize) -> (At, [At; 2]) {
        const W: usize = WIDTH;
        let here = |k: usize| (0..rows).map(|r| (at + r + k) as i32).collect::<Vec<_>>();
        let (pos, len) = (p.input(&here(0)), p.input(&here(1)));
        let slot = p.input(&vec![0i32; rows]);
        let long = p.input(&vec![(SECONDS * ROWS_A_SECOND) as i32; rows]);
        let off = p.input(&[0i32, VOCAB as i32 + 2]);
        let tables = [SELF, CROSS].map(|n| p.input(&(0..n as i32).collect::<Vec<_>>()));
        let out = p.buffer(last.max(1) * WIDE);
        p.step(rows, |p| {
            // x: a part's sum; its norm's rows are what the next one adds to
            let mut x = p.buffer(rows * W);
            p.op("sum_rows", &[("t", n("words").into()), ("off", (&off).into()), ("codes", codes.into()), ("y", (&x).into()), ("n", rows.into()), ("h", W.into()), ("books", 2usize.into()), ("ldc", 2usize.into()), ("tall", (VOCAB + CONTEXT + 2).into())]);
            let norm = |p: &mut Plan, x: &mut At, add: Option<At>, of: &str| {
                let y = p.buffer(rows * W);
                p.op("ln_full", &[("x", (&*x).into()), ("add", add.into()), ("w", n(&format!("{of}.weight")).into()), ("b", n(&format!("{of}.bias")).into()), ("y", (&y).into()), ("rows", rows.into()), ("h", W.into())]);
                *x = y;
            };
            let half = |p: &mut Plan, x: &At, b: Option<At>, f: usize, wide: usize| {
                let y = p.buffer(rows * wide / 2);
                p.op("act_rows", &[("x", x.into()), ("b", b.into()), ("y", (&y).into()), ("rows", rows.into()), ("n", wide.into()), ("fn", f.into())]);
                y
            };
            let pool = |what: &str, l: usize, pages: usize| ["k", "v"].map(|x| n(&format!("{what}.{x}")).at(l * pages * PAGE * W / 2));
            let attend = |p: &mut Plan, q: &At, [k, v]: [At; 2], table: &At, len: &At, pages: usize| {
                let o = p.buffer(rows * W / 2);
                p.op("attend", &[
                    ("q", q.into()), ("k", k.into()), ("v", v.into()), ("table", table.into()), ("slot", (&slot).into()), ("len", len.into()), ("o", (&o).into()), ("steps", rows.into()), ("rows", rows.into()), ("heads", HEADS.into()),
                    ("kv_heads", HEADS.into()), ("d", HD.into()), ("pages", pages.into()), ("slots", 1usize.into()), ("most", pages.into()),
                ]);
                o
            };
            norm(p, &mut x, None, "en");
            for l in 0..self.layers {
                let (w, b) = (|e: &str| format!("sheet.{l}.{e}"), |e: &str| n(&format!("{l}.{e}.b")));
                // ---- what is written so far
                let h = half(p, &x, None, 0, W);
                let (qkv, q) = (p.buffer(rows * 3 * W), p.buffer(rows * W / 2));
                p.linear(&h, None, &w("qkv"), &qkv, rows, To::Full(0));
                let [k, v] = pool("self", l, SELF);
                p.op("keep_still", &[
                    ("xf", (&qkv).into()), ("bias", b("qkv").into()), ("slot", (&slot).into()), ("pos", (&pos).into()), ("table", (&tables[0]).into()), ("k", (&k).into()), ("v", (&v).into()), ("q", (&q).into()), ("rows", rows.into()),
                    ("heads", HEADS.into()), ("kv_heads", HEADS.into()), ("d", HD.into()), ("pages", SELF.into()), ("slots", 1usize.into()), ("most", SELF.into()),
                ]);
                let o = attend(p, &q, [k, v], &tables[0], &len, SELF);
                p.linear(&o, None, &w("o"), &x, rows, To::Onto(0));
                norm(p, &mut x, Some(b("o")), &format!("{l}.n1"));
                // ---- the recording
                let h = half(p, &x, None, 0, W);
                let q = p.buffer(rows * W);
                p.linear(&h, None, &w("q"), &q, rows, To::Full(0));
                let q = half(p, &q, Some(b("q")), 0, W);
                let o = attend(p, &q, pool("cross", l, CROSS), &tables[1], &long, CROSS);
                p.linear(&o, None, &w("xo"), &x, rows, To::Onto(0));
                norm(p, &mut x, Some(b("xo")), &format!("{l}.n2"));
                // ---- the feed-forward
                let h = half(p, &x, None, 0, W);
                let f = p.buffer(rows * FFN);
                p.linear(&h, None, &w("up"), &f, rows, To::Full(0));
                let f = half(p, &f, Some(b("up")), 2, FFN);
                p.linear(&f, None, &w("down"), &x, rows, To::Onto(0));
                norm(p, &mut x, Some(b("down")), &format!("{l}.n3"));
            }
            if last == 0 { return; }
            let h = half(p, &x, None, 0, W);
            p.linear(h.at((rows - last) * W / 2), None, "sheet.head", &out, last, To::Full(0));
        });
        (out, [pos, len])
    }
    /// The token a row's logits give, and the state it leaves: `next` = (token, the place it stands at).
    fn pick(&self, p: &mut Plan, l: &At, place: usize) -> At {
        let count = p.input(&[place as i32]);
        let next = n("next");
        p.op("pick_on", &[
            ("x", l.into()), ("bias", n("may").into()), ("kind", n("kind").into()), ("next", n("after").into()), ("count", (&count).into()), ("state", n("state").into()), ("y", (&next).into()), ("v", VOCAB.into()),
            ("states", STATES.into()), ("kinds", KINDS.into()), ("below", CONTEXT.into()),
        ]);
        p.read(&next, 1);
        count
    }

    /// Tokens at places `at` .. as [`Sheet::pass`] reads them; with the first ones: the memory of all that follow.
    fn given(p: &mut Plan, layers: usize, ids: &[u32], at: usize, state: usize) -> At {
        if at == 0 {
            for x in ["k", "v"] { p.kept(&format!("sheet.self.{x}"), layers * SELF * PAGE * WIDTH / 2); }
            let (s, to) = (p.input(&[state as i32]), p.kept("sheet.state", 1));
            p.copy(&s, &to, 1);
            p.kept("sheet.next", 2);
        }
        p.input(&ids.iter().enumerate().flat_map(|(i, t)| [*t as i32, (at + i) as i32]).collect::<Vec<_>>())
    }
    /// The logits of a sequence's places, without the grammar (tests).
    pub fn logits(&self, engine: &Engine, m: &Model, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for (i, c) in ids.chunks(PASS).enumerate() {
            let mut p = Plan::new();
            let codes = Sheet::given(&mut p, self.layers, c, i * PASS, 0);
            let (l, _) = self.pass(&mut p, &codes, i * PASS, c.len(), c.len());
            p.read(&l, c.len() * WIDE);
            for r in engine.run(m, p)?.remove(0).chunks_exact(WIDE) { out.extend(&r[..VOCAB]); }
        }
        Ok(out)
    }

    /// From `prefix` (a start, the tasks, OUT, events ..) on, until an end, a time stamp of at least `stop` seconds (then an end behind it) or `most` tokens in all. token: each one as it comes.
    pub fn write(&self, engine: &Engine, m: &Model, prefix: &[u32], stop: f64, most: usize, token: &mut dyn FnMut(u32) -> Result) -> Result<Vec<u32>> {
        let mut out = prefix.to_vec();
        if out.last() == Some(&END) { out.pop(); }
        let Some(from) = out.iter().position(|t| *t == OUT).filter(|_| out[0] == TASKS[0]) else { bail!("SheetSage2: a beginning without its tasks") };
        let mut state = 0;
        for t in &out[from + 1..] {
            // (a finished score to go on from)
            if *t == END { continue; }
            let Some(k) = kind(*t) else { bail!("SheetSage2: token {t} has no place in a score") };
            state = after(state, k);
        }
        let most = most.min(CONTEXT);
        if out.len() >= most { bail!("SheetSage2: a beginning of {} tokens leaves no room", out.len()); }
        let mut sent = VecDeque::new();
        // ---- what is there already
        let mut at = 0;
        for c in out.chunks(PASS) {
            let mut p = Plan::new();
            let codes = Sheet::given(&mut p, self.layers, c, at, state);
            let end = at + c.len() == out.len();
            let (l, _) = self.pass(&mut p, &codes, at, c.len(), usize::from(end));
            at += c.len();
            if !end { engine.send(m, p)?; continue; }
            self.pick(&mut p, &l, at);
            sent.push_back(engine.start(m, p)?);
        }
        // ---- a token at a time, the next ones under way behind it
        let mut turn = None;
        let mut next = at;
        loop {
            while sent.len() < 6 && next < most - 1 {
                let (made, [pos, len, count]) = match turn.as_mut() {
                    Some(t) => t,
                    None => {
                        let mut p = Plan::new();
                        let (l, [pos, len]) = self.pass(&mut p, &n("next"), next, 1, 1);
                        let count = self.pick(&mut p, &l, next + 1);
                        turn.insert((engine.made(m, p), [pos, len, count]))
                    }
                };
                made.set(pos, &[next as i32]);
                made.set(len, &[next as i32 + 1]);
                made.set(count, &[next as i32 + 1]);
                sent.push_back(engine.again(made)?);
                next += 1;
            }
            let Some(r) = sent.pop_front() else { break };
            let t = engine.end(r)?.remove(0)[0].to_bits();
            out.push(t);
            token(t)?;
            if t == END || ((STAMP..METER).contains(&t) && f64::from(t - STAMP) / 100.0 >= stop) { break; }
        }
        for r in sent { engine.end(r)?; }
        if out.last() != Some(&END) { out.push(END); }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar() {
        // a step, then a time stamp, a meter with its place, a note with its length; no fourth step in a row behind three
        let mut s = 0;
        assert!(may(s, GO_ON) && may(s, STAMP) && !may(s, END) && !may(s, OUT) && !may(s, KEYS_END));
        for t in [GO_ON, STAMP, METER, PLACE, NOTE, LENGTH] {
            assert!(may(s, t), "{t}");
            s = after(s, kind(t).unwrap());
        }
        assert!(may(s, NOTE) && may(s, GO_ON) && may(s, END) && !may(s, CHORD) && !may(s, LENGTH));
        for i in 1..=STEPS { assert!(i == 1 || may(s, GO_ON)); s = after(s, 0); assert_eq!(s, i); }
        assert!(!may(s, GO_ON) && may(s, STAMP));
        assert_eq!(after(s, 9), s);
    }
}
