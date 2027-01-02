//! YuE2 whole: tokens to codes to latents (`lm.rs`, `sound.rs`), both halves one model on the card, since the one reads what the other's layers kept.

use korat_plugin::model::{Engine, Model};
use korat_plugin::{Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::files::{Lora, Names};
use crate::draw::How;
use crate::lm::{CODE0, CODES, CONTEXT, END, Lm, MUSIC, SCORE, SCORE_END, Stage, Stats, Take};
use crate::sound::{LATENT, Piece, Solver, Sound};

/// The files of a model: the half that writes, and the one that sounds where that is another file; the LoRAs with their strengths and what their trainer wrote beside them.
#[derive(Clone, Debug, Default)]
pub struct Files { pub lm: String, pub sound: Option<String>, pub loras: Vec<(String, f32, Option<Json>)> }
/// `{"w", "a"}` of a half; the sound's with "attn": "int8" where q and k of the attention are to be in 8 bits.
#[derive(Clone, Debug, Default)]
pub struct Precision { pub lm: Json, pub sound: Json }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Yue { pub lm: Lm, pub sound: Sound, int8: bool }

impl Yue {
    pub fn load(engine: &Engine, key: &str, f: &Files, precision: &Precision) -> Result<(Yue, Model)> {
        let m = engine.model(key, |m| {
            let loras = f.loras.iter().filter(|l| l.1 != 0.0).map(|(p, s, b)| Lora::read(engine, p, *s, b.clone())).collect::<Result<Vec<_>>>()?;
            m.file("own", &f.lm, &[], &[]);
            for (i, l) in loras.iter().enumerate() { m.file(&format!("lora{i:02}"), &l.path, &[], &[]); }
            let first = engine.tensors(&f.lm, &[])?;
            let names = Names::of(&first, &f.lm);
            if !names.halves()[0] { bail!("{} has no token half of YuE2", f.lm); }
            let lm = Lm::load(m, &names, &precision.lm, &loras)?;
            let sound = match &f.sound {
                None => Sound::load(engine, m, "own", &names, &first, &precision.sound, &loras)?,
                Some(p) => {
                    m.file("sound", p, &[], &[]);
                    let t = engine.tensors(p, &[])?;
                    let names = Names::of(&t, p);
                    if !names.halves()[1] { bail!("{p} has no sound half of YuE2"); }
                    Sound::load(engine, m, "sound", &names, &t, &precision.sound, &loras)?
                }
            };
            if sound.layers() != lm.layers() { bail!("a token half of {} layers and a sound half of {}", lm.layers(), sound.layers()); }
            m.host(serde_json::to_value(Yue { lm, sound, int8: precision.sound["attn"] == "int8" })?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }

    /// The latents `[frames][64]` of codes behind their text (up to the token the music begins behind), out of a seed's noise; hum: latents of a carrier, `[frames][64]` of the song's, and how much of it.
    #[allow(clippy::too_many_arguments)]
    pub fn latents(&self, engine: &Engine, m: &Model, front: &[u32], codes: &[u32], seed: u64, hum: Option<(&[f32], f32)>, solver: Solver, steps: usize) -> Result<Vec<f32>> {
        let (mut out, mut noise) = (Vec::with_capacity(codes.len() * LATENT), Vec::new());
        for (a, b) in Sound::runs(codes.len(), front.len())? {
            let (x, h) = (a * LATENT..b * LATENT, hum.map(|h| (&h.0[a * LATENT..b * LATENT], h.1)));
            out.extend(self.piece(engine, m, front, &codes[a..b], h, |q| {
                // (while the card reads the tokens; torch draws fewer than 16 numbers another way)
                if noise.is_empty() { noise = korat_planes::noise::randn(seed, (codes.len() * LATENT).max(16)); }
                self.sound.flow(engine, m, q, &noise[x.clone()], solver, steps)
            })?);
        }
        Ok(out)
    }
    /// Frames behind their tokens, while `with` has them.
    pub fn piece<T>(&self, engine: &Engine, m: &Model, front: &[u32], codes: &[u32], hum: Option<(&[f32], f32)>, with: impl FnOnce(&Piece) -> Result<T>) -> Result<T> {
        let ids: Vec<u32> = front.iter().copied().chain(codes.iter().map(|c| CODE0 + c)).chain([crate::lm::MUSIC_END]).collect();
        self.lm.hold(engine, m, &ids, codes.len() + 2, self.int8, "front")?;
        let v = with(&Piece { front: "front", kept: self.lm.kept(ids.len()), tokens: ids.len(), frames: codes.len(), int8: self.int8, hum })?;
        let mut p = korat_plugin::model::Plan::new();
        p.let_go("front");
        engine.send(m, p)?;
        Ok(v)
    }
    pub fn logits(&self, engine: &Engine, m: &Model, stage: Stage, ids: &[u32]) -> Result<Vec<f32>> { self.lm.logits(engine, m, stage, ids) }
}

/// What a song is made of, in tokens: its prompt, the same without the words and without both, for guidance; how it is drawn.
#[derive(Clone, Debug)]
pub struct Job {
    /// without a score
    pub off: bool,
    pub text: Vec<u32>,
    pub no_words: Vec<u32>,
    pub bare: Vec<u32>,
    /// a score for all takes; open: they go on with it, each its own way
    pub given: Vec<u32>,
    pub open: bool,
    /// codes all takes begin with
    pub before: Vec<u32>,
    pub score: How,
    pub codes: How,
    pub guide: f32,
    pub words: f32,
}
/// A song on its way: what is there of it is not made again.
#[derive(Clone, Debug, Default)]
pub struct Track { pub seed: u64, /** of the sound, where it is another */ pub noise: Option<u64>, pub score: Option<Vec<u32>>, pub codes: Option<Vec<u32>>, pub latent: Option<Vec<f32>>, /** the score, the codes came to an end by themselves */ pub ended: [bool; 2] }
impl Track { pub fn new(seed: u64) -> Track { Track { seed, ended: [true; 2], ..Track::default() } } }
/// Takes side by side at most.
const SIDE: usize = 4;

impl Job {
    /// The tokens up to where the codes begin.
    fn front(&self, text: &[u32], score: &[u32], plain: bool) -> Vec<u32> {
        // (without a score the makers' other prompt has not even an empty one)
        if self.off && plain { return [&[END], text, &[MUSIC]].concat(); }
        [&[END], text, &[SCORE], score, &[SCORE_END, MUSIC]].concat()
    }
    fn ways(&self) -> usize { if self.guide == 1.0 && self.words == 1.0 { 1 } else if self.words != self.guide { 3 } else { 2 } }
}
impl Yue {
    /// The scores and the codes that are not there yet, up to a stage. more: every token as it is drawn (stage, take). done: what a stage took.
    pub fn write(&self, engine: &Engine, m: &Model, j: &Job, tracks: &mut [Track], upto: Stage, more: &mut dyn FnMut(Stage, usize, u32) -> Result, done: &mut dyn FnMut(Stage, Stats)) -> Result {
        if j.off && !j.given.is_empty() { bail!("a score needs the mode full or melody"); }
        if let Some(c) = tracks.iter().flat_map(|t| t.codes.iter().flatten()).chain(&j.before).find(|c| **c as usize >= CODES) { bail!("code {c} of {CODES}"); }
        for t in tracks.iter_mut() {
            if t.codes.as_ref().is_some_and(Vec::is_empty) { bail!("a take without codes"); }
            if t.score.is_none() && (j.off || (!j.given.is_empty() && !j.open)) { t.score = Some(j.given.clone()); }
        }
        let codes = upto == Stage::Codes;
        let wants = |t: &Track| t.latent.is_none() && (t.score.is_none() || (codes && t.codes.is_none()));
        if !tracks.iter().any(wants) { return Ok(()); }
        if j.text.is_empty() { bail!("no text"); }
        let ways = if codes { j.ways() } else { 1 };
        // as many side by side as there is memory for, were every one as long as it may become
        let longest = (j.text.len() + if j.open { j.given.len() } else { 0 } + if j.off { 0 } else { j.score.most } + if codes { j.codes.most } else { 0 } + 4096).min(CONTEXT);
        let mut side = SIDE.min(tracks.len());
        let mut room = usize::MAX;
        if side * ways * longest * self.lm.row() > 2 << 30 {
            let mem = &engine.kernels()?["memory"];
            room = (mem["card"].as_f64().unwrap_or(0.0) - mem["models"].as_f64().unwrap_or(0.0) - 2.5 * f64::from(1 << 30)).max(0.0) as usize / self.lm.row();
            side = (room / (longest * ways)).clamp(1, side);
        }
        let all: Vec<usize> = (0..tracks.len()).collect();
        for part in all.chunks(side) {
            let who: Vec<usize> = part.iter().copied().filter(|k| tracks[*k].latent.is_none() && tracks[*k].score.is_none()).collect();
            if !who.is_empty() {
                let own: &[u32] = if j.open { &j.given } else { &[] };
                let prompt = [&[END], &j.text[..], &[SCORE], own].concat();
                let most = j.score.most.min(CONTEXT.saturating_sub(prompt.len() + 8));
                if most < 1 { bail!("text and score of {} tokens leave no room", prompt.len()); }
                let q: Vec<Take> = who.iter().map(|k| Take { prompt: prompt.clone(), seed: tracks[*k].seed, given: own.len(), ..Take::default() }).collect();
                let (r, s) = self.lm.write(engine, m, Stage::Score, &q, &How { most, ..j.score }, 1.0, 1.0, room, &mut |k, t| more(Stage::Score, who[k], t))?;
                for (k, r) in who.iter().zip(r) { (tracks[*k].score, tracks[*k].ended[0]) = (Some([own, &r.tokens].concat()), r.ended); }
                done(Stage::Score, s);
            }
            if !codes { continue; }
            let who: Vec<usize> = part.iter().copied().filter(|k| tracks[*k].latent.is_none() && tracks[*k].codes.is_none()).collect();
            if who.is_empty() { continue; }
            let q: Vec<Take> = who.iter().map(|k| {
                let score = tracks[*k].score.as_deref().expect("written above");
                let of = |text: &[u32], plain: bool| j.front(text, score, plain).into_iter().chain(j.before.iter().map(|c| CODE0 + c)).collect();
                Take { prompt: of(&j.text, false), no_words: of(&j.no_words, false), bare: of(&j.bare, true), seed: tracks[*k].seed, given: j.before.len() }
            }).collect();
            let longest = q.iter().map(|t| t.prompt.len()).max().unwrap_or(0);
            let most = j.codes.most.saturating_sub(j.before.len()).min(CONTEXT.saturating_sub(longest + 2));
            if most < 1 { bail!("text, score and beginning of {longest} tokens leave no room for music"); }
            let how = How { most, least: j.codes.least.saturating_sub(j.before.len()).min(most), ..j.codes };
            let (r, s) = self.lm.write(engine, m, Stage::Codes, &q, &how, j.guide, j.words, room, &mut |k, t| more(Stage::Codes, who[k], t))?;
            for (k, r) in who.iter().zip(r) {
                let c: Vec<u32> = j.before.iter().copied().chain(r.tokens.iter().map(|c| c - CODE0)).collect();
                if c.is_empty() { bail!("the model ended the song before it began"); }
                (tracks[*k].codes, tracks[*k].ended[1]) = (Some(c), r.ended);
            }
            done(Stage::Codes, s);
        }
        Ok(())
    }
    /// The latents of a song whose codes are there. hum: an encoder's rows of a carrier, the frame of the song it begins at, how much of it.
    pub fn sound(&self, engine: &Engine, m: &Model, j: &Job, t: &mut Track, steps: usize, solver: Solver, hum: Option<(&[f32], usize, f32)>) -> Result {
        if t.latent.is_some() { return Ok(()); }
        let (Some(score), Some(codes)) = (&t.score, &t.codes) else { bail!("a song without codes") };
        let hum = hum.map(|(r, at, much)| (hummed(r, at, codes.len()), much));
        t.latent = Some(self.latents(engine, m, &j.front(&j.text, score, false), codes, t.noise.unwrap_or(t.seed), hum.as_ref().map(|h| (&h.0[..], h.1)), solver, steps)?);
        Ok(())
    }
}

/// The latents of a hum's carrier (an encoder's rows `[n][128]`, the means of which count) as frames of a song of so many, from frame `at` on; zeros elsewhere.
pub fn hummed(rows: &[f32], at: usize, frames: usize) -> Vec<f32> {
    let l = LATENT;
    let mut out = vec![0f32; frames * l];
    for (r, to) in rows.chunks_exact(2 * l).zip(out.chunks_exact_mut(l).skip(at)) { to.copy_from_slice(&r[..l]); }
    out
}

/// `int8/bf16` as the engine reads it; nothing: as the file has it.
pub fn precision(p: &str, attn: bool) -> Json {
    let (w, a) = match p { "" | "自动" | "auto" => ("auto", "auto"), p => p.split_once('/').unwrap_or((p, p)) };
    let mut j = json!({"w": w, "a": a});
    if attn { j["attn"] = json!("int8"); }
    j
}
