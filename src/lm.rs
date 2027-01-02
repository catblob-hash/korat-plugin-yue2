//! The half of YuE2 that writes: a Qwen3 whose words are a text's, a score's in the text's own tokens (ABC), and the 32768 codes a song's sound is written in, 25 a second. Each stage draws from a run of
//! the vocabulary. After sampling.py and protocol.py of github multimodal-art-projection/YuE; the guidance of style and words apart is goldhub's (YuE2-RS-FTW-4.6B, patches/dual-guidance).
//!
//! The card draws the tokens, so that the next step stands behind this one before anybody has read it. What the layers keep of a sequence is what the other half reads (`sound.rs`).

use std::collections::{BTreeMap, VecDeque};

use korat_plugin::model::{At, Engine, Made, Maker, Model, Ops, PAGE, Plan, Rows, Running, To};
use korat_plugin::nets::{Net, Pages, Step, turns};
use korat_plugin::{Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::draw::{BEST, How, Mt};
use crate::files::{Lora, Names, adds};

pub const END: u32 = 151_643;
pub const SCORE: u32 = 151_847;
pub const SCORE_END: u32 = 151_848;
pub const MUSIC: u32 = 151_851;
pub const MUSIC_END: u32 = 151_852;
pub const CODE0: u32 = 151_853;
pub const CODES: usize = 32_768;
pub const CONTEXT: usize = 24_576;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Score, Codes }
/// The rows of the head a stage reads: from `first` on, whole 64 of them.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct Cut { first: usize, rows: usize }
impl Stage {
    fn end(self) -> u32 { if self == Stage::Score { SCORE_END } else { MUSIC_END } }
    fn head(self) -> &'static str { if self == Stage::Score { "head.score" } else { "head.codes" } }
    /// tokens it draws from
    fn run(self) -> (usize, usize) { if self == Stage::Score { (0, SCORE_END as usize + 1) } else { (MUSIC_END as usize, CODES + 1) } }
    /// columns of `cut` that may come, the end among them or not
    fn may(self, cut: Cut, end: bool) -> ([usize; 2], Option<usize>) {
        match self {
            Stage::Score => ([0, END as usize], end.then_some(SCORE_END as usize)),
            Stage::Codes => ([MUSIC_END as usize + usize::from(!end) - cut.first, CODE0 as usize + CODES - cut.first], None),
        }
    }
}

/// A song on its way.
#[derive(Clone, Debug, Default)]
pub struct Take {
    /// all of it, up to the token the stage begins behind; what the song goes on from behind that
    pub prompt: Vec<u32>,
    /// the same without the lyrics, and without lyrics and style (guided stages)
    pub no_words: Vec<u32>,
    pub bare: Vec<u32>,
    pub seed: u64,
    /// so many of the prompt's last tokens are a song's beginning: they count for the penalty
    pub given: usize,
}
#[derive(Clone, Debug, Default)]
pub struct Song { /** without the token that ends the stage */ pub tokens: Vec<u32>, /** by that token, not by the budget */ pub ended: bool }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Lm { net: Net, vocab: usize, cuts: [Cut; 2] }

/// Steps under way at once: the card is busy while an answer goes through the queue and the sandbox and the next step comes back. Those behind a song's end are for nothing, so fewer of them where one
/// takes long.
fn ahead(layers: usize) -> usize { (84 / layers).clamp(2, 6) }
/// Rows of a prompt that go through at once.
const PASS: usize = 2048;
/// Rows a song has room for at first.
const ROOM: usize = 1024;

impl Lm {
    /// Its parts of the model: `own` is the file. The LoRAs are the files `lora00` .. of the request.
    pub fn load(m: &mut Maker, st: &Names, precision: &Json, loras: &[Lora]) -> Result<Lm> {
        let s = st.shape("")?;
        let net = Net { name: "lm".into(), h: s.hidden, layers: s.layers, heads: s.heads, kv: s.kv, d: 128, ffn: s.ffn, eps: 1e-6, qk_norm: true, window: 0, freq: turns(1e6, 128), ..Net::default() };
        if loras.iter().flat_map(|l| &l.pairs).any(|p| p.m.part == "embed_tokens") { bail!("a LoRA that changes the table of the words: not supported"); }
        let put = |m: &mut Maker, name: &str, of: Json, glu: bool, adds: Vec<Json>| m.matrix_told(name, json!({"file": "own", "of": of, "glu": glu, "precision": precision, "adds": adds}));
        for l in 0..s.layers {
            let (n, a) = (|x: &str| format!("lm.{l}.{x}"), |x: &str| st.tensor(&format!("model.layers.{l}.{x}.weight")));
            for (part, of) in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")] { m.vector(&n(part), "own", a(of)?, 0); }
            let own = |parts: &[(&str, usize)], fused: &str| adds(loras, false, Some(l), parts, fused);
            let (qkv, ffn) = ([s.heads * 128, s.kv * 128, s.kv * 128], [s.ffn; 2]);
            let more = own(&[("q_proj", qkv[0]), ("k_proj", qkv[1]), ("v_proj", qkv[2])], "qkv_proj")?;
            put(m, &n("qkv"), st.qkv(l, "", qkv, !more.is_empty())?, false, more);
            put(m, &n("o"), st.one(&format!("model.layers.{l}.self_attn.o_proj"))?, false, own(&[("o_proj", s.hidden)], "")?);
            let more = own(&[("gate_proj", s.ffn), ("up_proj", s.ffn)], "gate_up_proj")?;
            put(m, &n("up"), st.gate_up(l, "", ffn, !more.is_empty())?, true, more);
            put(m, &n("down"), st.one(&format!("model.layers.{l}.mlp.down_proj"))?, false, own(&[("down_proj", s.hidden)], "")?);
        }
        m.vector("lm.norm", "own", st.tensor("model.norm.weight")?, 0);
        // what every place turns a head by, for both halves: worked out once, not for every song
        let mut turned = Vec::with_capacity(CONTEXT * net.d);
        (0..CONTEXT).for_each(|i| net.rope(i, &mut turned));
        m.data("turns", &turned);
        m.table("words", "own", &[st.tensor("model.embed_tokens.weight")?], None);
        // (tied, where the file has no head of its own)
        let head = if st.has("lm_head.weight") { "lm_head" } else { "model.embed_tokens" };
        let mut cuts = [Cut::default(); 2];
        for (stage, cut) in [Stage::Score, Stage::Codes].into_iter().zip(&mut cuts) {
            let (lo, n) = stage.run();
            let first = lo / 64 * 64;
            *cut = Cut { first, rows: (lo + n - first).next_multiple_of(64).min(s.vocab - first) };
            if lo + n > s.vocab { bail!("a vocabulary of {}: not YuE2's", s.vocab); }
            let all = adds(loras, false, None, &[("lm_head", s.vocab)], "")?;
            let own = all.into_iter().map(|mut j| { (j["from"], j["rows"]) = (json!(first), json!(cut.rows)); j }).collect();
            put(m, stage.head(), st.some(head, first, cut.rows)?, false, own);
        }
        Ok(Lm { net, vocab: s.vocab, cuts })
    }
    pub fn layers(&self) -> usize { self.net.layers }

    /// The rows of tokens, x `[n][h]`.
    fn words(&self, p: &mut Plan, tokens: &At, x: &At, n: usize) {
        let (h, y) = (self.net.h, p.buffer(n * self.net.h / 2));
        p.op("take_half_rows", &[("x", At::from("words").into()), ("idx", tokens.into()), ("y", (&y).into()), ("n", n.into()), ("tall", self.vocab.into()), ("h", h.into())]);
        p.wide_rows(&y, x, [n, h]);
    }
    /// The first `upto` tokens of a sequence as a prompt's rows, into its place.
    fn feed(&self, engine: &Engine, m: &Model, kv: &mut Pages, slot: usize, ids: &[u32]) -> Result {
        for (i, c) in ids.chunks(PASS).enumerate() {
            let (n, at) = (c.len(), i * PASS);
            let mut p = Plan::new();
            kv.take(slot, at + n);
            kv.ready(&mut p);
            let (x, tokens) = (p.buffer(n * self.net.h), p.input(c));
            if n == 1 {
                // (a row alone is a step's)
                let s = Step::new(&mut p, &self.net, kv, &[(slot, at)]);
                p.step(1, |p| { self.words(p, &tokens, &x, 1); self.net.run(p, &x, &s.rows, kv, &s.table); });
            } else {
                let (slots, pos) = (p.input(&vec![slot as i32; n]), p.input(&(at as i32..(at + n) as i32).collect::<Vec<_>>()));
                let one = p.input(&[slot as i32, 0, n as i32, at as i32]);
                let r = Rows { rows: n, steps: 0, slot: slots, pos, len: None, cs: At::from("turns").at(at * self.net.d), runs: Some((one, 1)) };
                let table = p.input(kv.table());
                let does = |p: &mut Plan| { self.words(p, &tokens, &x, n); self.net.run(p, &x, &r, kv, &table); };
                if n <= 64 { p.step(n, does) } else { does(&mut p) }
            }
            engine.send(m, p)?;
        }
        Ok(())
    }

    /// Bytes a row of a sequence takes in the layers' keys and values.
    pub fn row(&self) -> usize { self.net.layers * self.net.kv * self.net.d * 4 }
    /// The next stage of each take, side by side. room: rows of all sequences together that there is memory for from the start (it grows if they become more). guide 1: the prompt alone; words: the lyrics' own guidance (`guide`: the same). `more`: every token as it is drawn.
    pub fn write(&self, engine: &Engine, m: &Model, stage: Stage, takes: &[Take], how: &How, guide: f32, words: f32, room: usize, more: &mut dyn FnMut(usize, u32) -> Result) -> Result<(Vec<Song>, Stats)> {
        let guided = guide != 1.0 || words != 1.0;
        let ways = if !guided { 1 } else if words != guide { 3 } else { 2 };
        let most = takes.iter().map(|t| t.prompt.len()).max().unwrap_or(0) + how.most;
        if takes.is_empty() || takes.len() * ways > 64 { bail!("{} songs of {ways} prompts", takes.len()); }
        if most > CONTEXT { bail!("a prompt of {} tokens and up to {} new ones are more than YuE2's context of {CONTEXT}", most - how.most, how.most); }
        let mut stats = Stats::default();
        let all: Vec<&[u32]> = takes.iter().flat_map(|t| [&t.prompt[..], if ways == 3 { &t.no_words } else { &t.bare }, &t.bare].into_iter().take(ways)).collect();
        if all.iter().any(|p| p.is_empty()) { bail!("an empty prompt"); }
        let mut kv = Pages::new("lm.kv", &self.net, all.len(), most, all.iter().map(|p| (p.len() + ROOM.min(how.most)).div_ceil(PAGE)).sum::<usize>().max(room.min(all.len() * most) / PAGE));
        for (slot, p) in all.iter().enumerate() {
            self.feed(engine, m, &mut kv, slot, &p[..p.len() - 1])?;
            stats.prompt += p.len() - 1;
        }
        let mut w = Writer { lm: self, engine, m, stage, how, guide, words, ways, cut: self.cuts[stage as usize], ring: how.window + 1, kv, turns: BTreeMap::new(), begun: false };
        // (what the penalty looks at: a beginning that was given counts)
        let mut songs: Vec<Writing> = takes.iter().enumerate().map(|(k, t)| Writing { k, last: t.prompt[t.prompt.len() - 1], history: t.prompt[t.prompt.len() - t.given..].to_vec(), given: t.given, rng: Mt::new(t.seed), drawn: Vec::new() }).collect();
        let lens: Vec<usize> = all.iter().map(|p| p.len() - 1).collect();
        let mut out: Vec<Song> = vec![Song::default(); takes.len()];
        let mut sent: VecDeque<Running> = VecDeque::new();
        let few = how.few(if stage == Stage::Score { (SCORE_END - END) as usize } else { 0 });
        // `done` steps are read, `next` are sent; a step whose card draw could be wrong is made again, its rows read whole
        let (mut done, mut next, mut fresh, mut whole) = (0, 0, true, !few);
        while !songs.is_empty() && done < how.most {
            while next < how.most && sent.len() < if whole { 1 } else { ahead(self.net.layers) } {
                if fresh && !whole { w.begin(&songs)?; }
                sent.push_back(w.step(&mut songs, &lens, next, if whole { Way::Whole } else if fresh { Way::First } else { Way::On })?);
                fresh = false;
                next += 1;
                stats.steps += 1;
            }
            let got = engine.end(sent.pop_front().expect("a step is under way"))?;
            let picks: Vec<u32> = if whole {
                let (cut, [a, b], end) = { let ([a, b], e) = stage.may(w.cut, done >= how.least); (w.cut, [a, b], e) };
                songs.iter_mut().zip(got[0].chunks_exact(cut.rows)).map(|(s, row)| {
                    let c = (a..b).chain(end).map(|i| (row[i], (cut.first + i) as u32)).filter(|c| c.0 != f32::NEG_INFINITY).collect();
                    let u = s.unit(done);
                    how.draw(c, &s.history, u)
                }).collect()
            } else {
                if got[1].iter().any(|v| v.to_bits() == 0) {
                    // (again, with all there is to see)
                    for r in sent.drain(..) { engine.end(r)?; }
                    (next, fresh, whole) = (done, true, true);
                    continue;
                }
                got[0].iter().step_by(ways).map(|v| v.to_bits()).collect()
            };
            done += 1;
            let before = songs.len();
            let mut at = picks.iter();
            let mut broke = Ok(());
            songs.retain_mut(|s| {
                let t = *at.next().expect("a token a song");
                if broke.is_ok() { broke = more(s.k, t); }
                stats.tokens += 1;
                if t == stage.end() { out[s.k].ended = true; return false; }
                out[s.k].tokens.push(t);
                s.history.push(t);
                s.last = t;
                true
            });
            broke?;
            if whole || songs.len() < before {
                // Who is over leaves, and the step behind this one is made again without them: a step's rows are those that go on
                for r in sent.drain(..) { engine.end(r)?; }
                (next, fresh, whole) = (done, true, !few);
            }
        }
        for r in sent { engine.end(r)?; }
        let mut p = Plan::new();
        w.kv.gone(&mut p);
        if w.begun { for n in ["tokens", "seen"] { p.let_go(n); } }
        engine.run(m, p)?;
        Ok((out, stats))
    }

    /// The keys and values of a sequence, run as a prompt, for `rows` rows of the other half behind it: kept under `name`, [`Lm::kept`] values a layer.
    pub fn hold(&self, engine: &Engine, m: &Model, ids: &[u32], rows: usize, int8: bool, name: &str) -> Result {
        let n = ids.len();
        let mut kv = Pages::new("lm.hold", &self.net, 1, n, n.div_ceil(PAGE));
        self.feed(engine, m, &mut kv, 0, ids)?;
        let mut p = Plan::new();
        let to = p.kept(name, self.net.layers * self.kept(n));
        let table = p.input(kv.table());
        for l in 0..self.net.layers {
            let k = kv.paged(l, &table);
            p.op("hand_keys", &[
                ("k", (&k.k).into()), ("v", (&k.v).into()), ("table", (&k.table).into()), ("y", to.at(l * self.kept(n)).into()), ("n", n.into()), ("rows", rows.into()), ("heads", self.net.heads.into()), ("kv_heads", self.net.kv.into()),
                ("pages", k.pages.into()), ("slots", k.slots.into()), ("most", k.most.into()), ("int8", int8.into()),
            ]);
        }
        kv.gone(&mut p);
        engine.send(m, p)
    }
    pub fn kept(&self, n: usize) -> usize { self.net.kv * n.next_multiple_of(64) * 128 }

    /// The logits of a prompt's last token over a stage's run.
    pub fn logits(&self, engine: &Engine, m: &Model, stage: Stage, ids: &[u32]) -> Result<Vec<f32>> {
        let mut kv = Pages::new("lm.kv", &self.net, 1, ids.len() + 1, ids.len().div_ceil(PAGE) + 1);
        self.feed(engine, m, &mut kv, 0, &ids[..ids.len() - 1])?;
        let (cut, mut p) = (self.cuts[stage as usize], Plan::new());
        kv.take(0, ids.len());
        kv.ready(&mut p);
        let (x, y, t) = (p.buffer(self.net.h), p.buffer(cut.rows), p.input(&ids[ids.len() - 1..]));
        let s = Step::new(&mut p, &self.net, &kv, &[(0, ids.len() - 1)]);
        p.step(1, |p| { self.words(p, &t, &x, 1); self.net.run(p, &x, &s.rows, &kv, &s.table); p.linear(&x, self.net.norm(), stage.head(), &y, 1, To::Full(0)); });
        p.read(&y, cut.rows);
        let v = engine.run(m, p)?.remove(0);
        let mut p = Plan::new();
        kv.gone(&mut p);
        engine.send(m, p)?;
        let (lo, n) = stage.run();
        Ok(v[lo - cut.first..lo - cut.first + n].to_vec())
    }
}

/// `prompt`: rows of prompts; `steps`: launches of a step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats { pub prompt: usize, pub steps: usize, pub tokens: usize }

struct Writing { k: usize, last: u32, history: Vec<u32>, given: usize, rng: Mt, drawn: Vec<f64> }
impl Writing {
    /// The number its draw i goes by: the same however often it is asked for.
    fn unit(&mut self, i: usize) -> f64 {
        while self.drawn.len() <= i { let u = self.rng.unit(); self.drawn.push(u); }
        self.drawn[i]
    }
}
/// Where a step has its tokens, and who draws the next ones: behind the step before it, from here (the first of a row of steps); from here, and all logits are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Way { On, First, Whole }
/// A step of so many songs, and what changes from one to the next.
struct Turn { made: Made, step: Step, how: Option<At>, tokens: Option<At> }
struct Writer<'a> { lm: &'a Lm, engine: &'a Engine<'a>, m: &'a Model, stage: Stage, how: &'a How, guide: f32, words: f32, ways: usize, cut: Cut, /** tokens that are remembered */ ring: usize, kv: Pages, turns: BTreeMap<(usize, Way), Turn>, begun: bool }
impl Writer<'_> {
    /// What the penalty of the next steps looks at: the tokens that came, number i at i % ring.
    fn begin(&mut self, songs: &[Writing]) -> Result {
        let mut p = Plan::new();
        let mut seen = vec![u32::MAX; songs.len() * self.ring];
        for (s, r) in songs.iter().zip(seen.chunks_exact_mut(self.ring)) {
            for i in s.history.len().saturating_sub(self.ring)..s.history.len() { r[i % self.ring] = s.history[i]; }
        }
        let v = p.input(&seen);
        let to = if self.begun { At::from("seen") } else { p.kept("tokens", songs.len() * self.ways); p.kept("seen", seen.len()) };
        p.copy(&v, &to, seen.len());
        self.begun = true;
        self.engine.send(self.m, p)
    }
    /// Sends step i.
    fn step(&mut self, songs: &mut [Writing], lens: &[usize], i: usize, way: Way) -> Result<Running> {
        let (n, ways) = (songs.len(), self.ways);
        let at: Vec<(usize, usize)> = songs.iter().flat_map(|s| (0..ways).map(move |w| s.k * ways + w)).map(|slot| (slot, lens[slot] + i)).collect();
        at.iter().for_each(|(slot, len)| self.kv.take(*slot, len + 1));
        if self.kv.grown() {
            let mut p = Plan::new();
            self.kv.ready(&mut p);
            self.turns.clear();
            self.engine.send(self.m, p)?;
        }
        let ([a, b], more) = self.stage.may(self.cut, i >= self.how.least);
        let told: Vec<u32> = songs.iter_mut().flat_map(|s| { let u = s.unit(i); self.how.told(u, [a, b], more, self.cut.first, s.given + i) }).collect();
        let last: Vec<u32> = songs.iter().flat_map(|s| std::iter::repeat_n(s.last, ways)).collect();
        if let Some(t) = self.turns.get_mut(&(n, way)) {
            if let Some(h) = &t.how { t.made.set(h, &told); }
            if let Some(x) = &t.tokens { t.made.set(x, &last); }
            t.step.set(&mut t.made, &self.lm.net, &self.kv, &at);
            return self.engine.again(&mut t.made);
        }
        let (net, rows, v) = (&self.lm.net, n * ways, self.cut.rows);
        let mut p = Plan::new();
        let step = Step::new(&mut p, net, &self.kv, &at);
        let how = (way != Way::Whole).then(|| p.input(&told));
        let tokens = (way != Way::On).then(|| p.input(&last));
        let fall = p.input(&self.how.falls());
        let (x, logits) = (p.buffer(rows * net.h), p.buffer(rows * v));
        let (val, idx, sure) = (p.buffer(n * BEST), p.buffer(n * BEST), p.buffer(n));
        let mixed = if ways > 1 { p.buffer(n * v) } else { logits.clone() };
        p.step(rows, |p| {
            self.lm.words(p, tokens.as_ref().unwrap_or(&"tokens".into()), &x, rows);
            net.run(p, &x, &step.rows, &self.kv, &step.table);
            p.linear(&x, net.norm(), self.stage.head(), &logits, rows, To::Full(0));
            if ways > 1 {
                let (lo, all) = self.stage.run();
                let a = lo - self.cut.first;
                p.op("guide_rows", &[("x", (&logits).into()), ("y", (&mixed).into()), ("n", n.into()), ("v", v.into()), ("ld", v.into()), ("ways", ways.into()), ("a", a.into()), ("b", (a + all).into()), ("style", self.guide.into()), ("words", self.words.into())]);
            }
            if let Some(how) = &how {
                p.op("best_rows", &[("x", (&mixed).into()), ("val", (&val).into()), ("idx", (&idx).into()), ("n", n.into()), ("v", v.into()), ("ld", v.into()), ("k", BEST.into()), ("pass", rows.into())]);
                p.op("draw_best", &[
                    ("val", (&val).into()), ("idx", (&idx).into()), ("how", how.into()), ("fall", (&fall).into()), ("seen", At::from("seen").into()), ("out", At::from("tokens").into()), ("sure", (&sure).into()), ("n", n.into()),
                    ("k", BEST.into()), ("v", v.into()), ("size", self.ring.into()), ("ways", ways.into()),
                ]);
            }
        });
        if way == Way::Whole { p.read(&mixed, n * v); } else { p.read(&"tokens".into(), rows); p.read(&sure, n); }
        let t = self.turns.entry((n, way)).or_insert(Turn { made: self.engine.made(self.m, p), step, how, tokens });
        self.engine.again(&mut t.made)
    }
}
