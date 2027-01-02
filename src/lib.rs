//! YuE2 (M-A-P) as a plugin: songs out of a style and words. The model writes a score (ABC, two voices with chords: `abc.rs`), then the music's codes behind it (`lm.rs`), then the latents of the sound
//! (`sound.rs`), which a decoder turns into it (`vae.rs`); every one of these can be given instead, and comes out. A recording is heard as codes (`ears.rs`), as a score to be sung anew (`score.rs`,
//! `sheet.rs`), or as a hum beside the codes (`hum.rs`).

pub mod abc;
pub mod ask;
pub mod draw;
pub mod ears;
pub mod files;
pub mod find;
pub mod hum;
pub mod lm;
pub mod mert;
pub mod score;
pub mod sheet;
pub mod song;
pub mod sound;
#[cfg(test)]
mod tests;
pub mod vae;

use std::io::Read;

use ask::{Mode, RATE, Task, number, prompt, sampling, way};
use draw::How;
use find::{Folder, at, hash};
use korat_planes::latent;
use korat_plugin::model::Engine;
use korat_plugin::{Audio, Call, Error, Json, Ready, Result, bail, json, plugin};
use korat_speech::pcm;
use korat_tokens::Tokenizer;
use lm::{CONTEXT, Stage};
use song::{Job, Precision, Track, Yue, precision};
use sound::{LATENT, Solver};

plugin!("../plugin.json", { "sing" => sing, "edit-score" => edit }, warm: warm);

static WORDS: Ready<Tokenizer> = Ready::new();
const QWEN: &str = "qwen";
/// The text's own tokens, special ones read as text (tokenization_yue2.py: encode_ordinary over Qwen's ranks).
fn warm(_: &Call, what: &str) -> Result { WORDS.put(what, Tokenizer::qwen().map_err(ask::wrong)?); Ok(()) }

fn edit(call: &mut Call) -> Result {
    let all = call.texts("score");
    if all.iter().all(|s| s.trim().is_empty()) { bail!("no score"); }
    for s in all.iter().map(|s| ask::edited(s, call)).collect::<Result<Vec<_>>>()? { call.give("score", s); }
    Ok(())
}

/// Both sides of a recording at 48 kHz, one after the other (torchaudio's filter).
fn stereo(a: &Audio, what: &str, most: usize) -> Result<[Vec<f32>; 2]> {
    let c = a.channels.max(1);
    if a.samples.len() / c > most * a.rate as usize { bail!("{what} is longer than {most} seconds"); }
    let one = |k: usize| pcm::resample_kept(&a.samples.iter().skip(k).step_by(c).copied().collect::<Vec<_>>(), a.rate, vae::RATE);
    let left = one(0);
    if left.is_empty() { bail!("nothing is to be heard in {what}"); }
    Ok([left.clone(), if c > 1 { one(1) } else { left }])
}
/// ... as one channel at 24 kHz.
fn mono(a: &Audio, what: &str) -> Result<Vec<f32>> {
    const MOST: usize = 1800;
    let c = a.channels.max(1);
    if a.samples.len() / c > MOST * a.rate as usize { bail!("{what} is longer than {MOST} seconds"); }
    let x: Vec<f32> = if c == 1 { a.samples.clone() } else { a.samples.chunks_exact(c).map(|f| f.iter().sum::<f32>() / c as f32).collect() };
    let x = pcm::resample(&x, a.rate, mert::RATE as u32);
    if x.len() < mert::RATE { bail!("{what} is shorter than a second"); }
    if x.iter().all(|v| v.abs() < 1e-6) { bail!("nothing is to be heard in {what}"); }
    Ok(x)
}

/// The score of a recording, window by window (pipeline_sheetsage2.py).
fn hear_score(engine: &Engine, folder: &Folder, a: &Audio, chords: bool) -> Result<String> {
    let Some((sheet, mert)) = folder.ear(false)? else { bail!("hearing a score takes SheetSage2 (huggingface.co/m-a-p/SheetSage2 with m-a-p/MERT-v2-FullSong, or Comfy-Org/YuE2's sheetsage2_bf16.safetensors) in the folder music_models") };
    let x = mono(a, "the source sound")?;
    let key = format!("yue2|sheet|{}|{}", folder.state(&sheet), mert.as_deref().map_or("", |m| folder.state(m)));
    let (net, m) = score::Sheet::load(engine, &key, &at(&sheet), mert.map(|m| at(&m)).as_deref())?;
    let duration = x.len() as f64 / mert::RATE as f64;
    let mut done = Vec::new();
    for w in sheet::plan(duration) {
        let (prefix, base) = if done.is_empty() { None } else { sheet::beginning(&done, &w) }.unwrap_or((sheet::TASKS.to_vec(), 0));
        if prefix.len() + 128 >= sheet::CONTEXT { bail!("so much happens in this recording that its score cannot be heard in one go: give it in parts"); }
        let from = (w.start * mert::RATE as f64).round() as usize;
        net.hear(engine, &m, &x[from..x.len().min(from + score::SECONDS * mert::RATE)])?;
        let said = net.write(engine, &m, &prefix, w.stop, sheet::CONTEXT, &mut |_| Ok(()))?;
        net.gone(engine, &m)?;
        sheet::stitch(&mut done, &said, &w, base, duration);
    }
    sheet::score(&done, duration, chords).and_then(|s| s.write()).map_err(ask::wrong)
}
/// The codes a recording would have been sung from.
fn hear_codes(engine: &Engine, folder: &Folder, a: &Audio) -> Result<Vec<u32>> {
    let Some((head, Some(mert))) = folder.ear(true)? else {
        bail!("the codes of a recording are read by a model somebody trained for it, as Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4 with m-a-p/MERT-v2-FullSong, in the folder music_models; a song made here has its own: connect them")
    };
    let (e, m) = ears::Ears::load(engine, &format!("yue2|ears|{}|{}", folder.state(&head), folder.state(&mert)), &at(&head), &at(&mert))?;
    e.codes(engine, &m, &mono(a, "the source sound")?)
}

/// Codes as they stand in a text.
fn codes_of(text: &str) -> Result<Vec<u32>> {
    let c = text.split_whitespace().map(|n| n.parse().ok().filter(|c| (*c as usize) < lm::CODES).ok_or_else(|| Error::new(format!("{n:?} is no music token of YuE2's")))).collect::<Result<Vec<u32>>>()?;
    if c.is_empty() { bail!("no music tokens"); }
    Ok(c)
}
fn said(v: &[u32]) -> String { v.iter().map(u32::to_string).collect::<Vec<_>>().join(" ") }

/// What was written of a song: the same one with other steps, another decoder or noise is not written again.
struct Shelf<'a> { engine: &'a Engine<'a> }
impl Shelf<'_> {
    fn get(&self, key: &str) -> Option<Track> {
        let j = self.engine.model(key, |_| bail!("not there")).ok()?.about;
        let l = |k: &str| -> Option<Vec<u32>> { serde_json::from_value(j[k].clone()).ok() };
        Some(Track { score: l("score"), codes: l("codes"), ended: [j["ended"][0] != false, j["ended"][1] != false], ..Track::default() })
    }
    fn put(&self, key: &str, t: &Track) -> Result {
        self.engine.model(key, |m| { m.host(json!({"score": t.score, "codes": t.codes, "ended": t.ended}), &[]); Ok(()) }).map(|_| ())
    }
}

fn sing(call: &mut Call) -> Result {
    // ---- what is asked for
    let task = Task::of(&call.text("task").unwrap_or_default())?;
    let word = |k: &str| { let t = call.text(k).unwrap_or_default().trim().to_owned(); if ["自动", "无"].contains(&t.as_str()) { String::new() } else { t } };
    let lists = |k: &str| { let l = call.texts(k); if l.is_empty() { vec![call.text(k).unwrap_or_default()] } else { l } };
    let (texts, lyrics, mut scores) = (lists("text"), lists("lyrics"), call.texts("score"));
    let (codes, latents) = (call.texts("codes"), call.texts("latent"));
    let there = |l: &[String]| l.iter().any(|t| !t.trim().is_empty());
    let (mut mode, model, decoder, solver) = (word("mode"), word("model"), word("vae"), word("solver"));
    let [prec_lm, prec] = ["precision_lm", "precision"].map(|k| word(k));
    let attn8 = call.on("attn8");
    let loras: Vec<(String, f32)> = ["lora", "lora2", "lora3"].iter().map(|k| (word(k), call.number(&format!("{k}_strength")).unwrap_or(1.0) as f32)).filter(|l| !l.0.is_empty() && l.1 != 0.0).collect();
    let engine = call.engine();
    engine.free_rounding(call.on("free"));
    let folder = Folder::read(call, &engine)?;
    let f = folder.pick(&model, &decoder)?;
    let decode = |z: &[f32]| -> Result<Audio> {
        let (d, m) = vae::Decoder::load(&engine, &format!("yue2|decoder|{}|{}", folder.state(&f.vae), f.widener.as_deref().map_or("", |w| folder.state(w))), &at(&f.vae), f.widener.as_deref().map(at).as_deref())?;
        Ok(Audio { rate: vae::RATE, channels: 2, samples: d.decode(&engine, &m, z)? })
    };
    if there(&latents) {
        // (sounds that were made before: another decoder's, say)
        let made = latents.iter().map(|l| decode(&latent::read(l, LATENT, "YuE2")?)).collect::<Result<Vec<_>>>()?;
        for (k, a) in made.into_iter().enumerate() {
            call.give("audio", a);
            for (out, l) in [("score", &scores), ("codes", &codes), ("latent", &latents)] { call.give(out, l.get(k).cloned().unwrap_or_default()); }
        }
        return Ok(());
    }

    let (source, hum) = (call.audios("source").into_iter().next(), call.audios("hum").into_iter().next());
    if task == Task::Cover {
        if there(&scores) { bail!("a cover's score is the one heard in its source: give a score without this task"); }
        let Some(a) = &source else { bail!("a cover takes a source sound") };
        // (without its chords unless they are asked for: the new style brings its own, as the makers' covers do)
        scores = vec![hear_score(&engine, &folder, a, mode == "有和弦")?];
    }
    if !there(&texts) && !there(&lyrics) { bail!("no text: write the style (genre, instruments, voice, mood, tempo), and the words to sing below it"); }
    // ---- the codes it goes on from, or sings anew
    let goes = matches!(task, Task::On | Task::Again);
    if there(&codes) && !goes { bail!("music tokens are for the tasks that go on with a song or sing it anew"); }
    let own = if !goes { None } else if there(&codes) { Some(codes_of(&codes[0])?) } else {
        let Some(a) = &source else { bail!("this task takes a source sound, or a song's music tokens") };
        Some(hear_codes(&engine, &folder, a)?)
    };
    // (a stranger's recording has no score: the model is asked as for music without one)
    if goes && !there(&scores) && mode.is_empty() { mode = "不写谱".into(); }
    let mode = Mode::of(&mode, scores.first().map_or("", |s| s))?;
    if mode == Mode::Off && (task == Task::Score || there(&scores)) { bail!("a score needs a mode with one"); }

    // ---- how
    let loras = loras.into_iter().map(|(n, s)| {
        // (what its trainer wrote beside it)
        let mut b = Vec::new();
        let dir = n.rsplit_once('/').map_or(String::new(), |x| format!("{}/", x.0));
        let beside = call.open(&format!("{}/{dir}adapter_config.json", find::LORAS)).ok().and_then(|mut f| f.read_to_end(&mut b).ok()).and_then(|_| serde_json::from_slice::<Json>(&b).ok());
        (format!("{}/{n}", find::LORAS), s, beside)
    }).collect::<Vec<_>>();
    let changed: Vec<String> = call.list(find::LORAS).unwrap_or_default().iter().filter(|x| loras.iter().any(|l| l.0.ends_with(&x.name))).map(|x| format!("{}|{}", x.size, x.modified)).collect();
    let told = json!([loras.iter().map(|l| (&l.0, l.1, &l.2)).collect::<Vec<_>>(), changed]).to_string();
    let files = song::Files { lm: at(&f.lm), sound: (f.sound != f.lm).then(|| at(&f.sound)), loras };
    let key = format!("yue2|{}|{}|{prec_lm}|{prec}|{attn8}|{}", folder.state(&f.lm), folder.state(&f.sound), hash(&told));
    let (y, m) = Yue::load(&engine, &key, &files, &Precision { lm: precision(&prec_lm, false), sound: precision(&prec, attn8) })?;
    let w = way(y.lm.layers());
    let (takes, seed) = (number(call, "takes", 1.0, 1.0, 16.0)? as u64, call.number("seed").unwrap_or(0.0).max(0.0) as u64);
    let steps = number(call, "steps", w.steps as f64, 1.0, 200.0)? as usize;
    let solver = Solver::of(if solver.is_empty() { w.solver } else { &solver })?;
    let guide = number(call, "guidance", if mode == Mode::Off && w.guidance == 1.0 { 1.01 } else { w.guidance }, 0.0, 20.0)?;
    // (the words' own follows the other where only that is said)
    let words = number(call, "lyrics_guidance", if call.number("guidance").is_ok_and(|g| g != 0.0) || w.words == w.guidance { guide } else { w.words }, 0.0, 20.0)?;
    let how_score = sampling(call, "score_", w.score)?;
    let mut how = How { keep: if mode == Mode::Off { 3 } else { 1 }, ..sampling(call, "", w.codes)? };
    if let Some(s) = call.number("seconds").ok().filter(|s| *s > 0.0) {
        if !(1.0..=900.0).contains(&s) { bail!("{s} seconds: YuE2 makes 1 to 900"); }
        how.most = (s * RATE).round() as usize;
        how.least = how.least.min((s * RATE) as usize);
    }
    let (mut before, mut whole) = (Vec::new(), None);
    if let Some(c) = own {
        if task == Task::Again { whole = Some(c); } else {
            let end = call.number("start").ok().filter(|s| *s > 0.0).map_or(c.len(), |s| ((s * RATE) as usize).min(c.len()));
            before = c[..end].to_vec();
            // so many seconds more; else up to `seconds` in all
            if let Some(more) = call.number("more").ok().filter(|m| *m > 0.0) {
                (how.most, how.least) = (end + (more.min(900.0) * RATE).round() as usize, end);
            } else if how.most <= end { bail!("the source sound up to where it goes on is {:.1} s long: ask for more seconds in all", end as f64 / RATE); }
        }
    }

    // ---- a hum beside the codes, for a LoRA that hears one
    let mut carrier = None;
    if let Some(a) = hum.filter(|_| task != Task::Score) {
        if !y.sound.hums() { bail!("a hum goes to a LoRA that hears one (Mothersuperior/YuE2-hum-to-song); without it: let the task that covers a song hear the hum's score"); }
        let Some(e) = &f.encoder else { bail!("a hum needs an encoder: m-a-p's YuE2-Vae has one") };
        let [l, r] = stereo(&a, "the hum", 600)?;
        let c = hum::carrier(&l.iter().zip(&r).map(|(a, b)| (a + b) / 2.0).collect::<Vec<_>>()).ok_or_else(|| Error::new("no melody is to be heard in the hum"))?;
        let (e, em) = vae::Encoder::load(&engine, &format!("yue2|encoder|{}", folder.state(e)), &at(e))?;
        carrier = Some((e.encode(&engine, &em, [&c, &c])?, (call.number("hum_at").unwrap_or(0.0).max(0.0) * RATE).round() as usize, number(call, "hum_guidance", 1.0, 0.0, 20.0)? as f32));
    }

    // ---- the songs
    call.warm(warm, QWEN)?;
    let tok = WORDS.get(QWEN)?;
    let shelf = Shelf { engine: &engine };
    let one = |l: &[String], k: usize| if l.is_empty() { String::new() } else { l[k % l.len()].clone() };
    for k in 0..texts.len().max(lyrics.len()).max(scores.len()) {
        let (style, sung, score) = (one(&texts, k), one(&lyrics, k), one(&scores, k).replace("\r\n", "\n"));
        let (style, sung) = (style.trim(), sung.trim());
        let open = task == Task::Score;
        let given = if score.trim().is_empty() { Vec::new() } else { tok.encode(&if open { ask::open_end(&score) } else { score }) };
        let job = Job {
            off: mode == Mode::Off, text: tok.encode(&prompt(mode, style, sung)), no_words: tok.encode(&prompt(mode, style, "")), bare: tok.encode(mode.told()), given, open, before: before.clone(), score: how_score, codes: how,
            guide: guide as f32, words: words as f32,
        };
        if job.text.len() + job.given.len() + 64 > CONTEXT { bail!("text and score of {} tokens are more than YuE2 reads", job.text.len() + job.given.len()); }
        // what decides over the score, and over the codes behind it; what is written already is not written again
        let base = format!("{}|{prec_lm}|{}|{mode:?}|{:?}|{:?}|{}|{:?}", folder.state(&f.lm), hash(&told), job.text, job.given, open && !job.given.is_empty(), job.score);
        let further = format!("{base}|{:?}|{:?}|{}|{}", job.before, job.codes, job.guide, job.words);
        let names = |seed: u64| [format!("yue2|score|{seed}|{}", hash(&base)), format!("yue2|codes|{seed}|{}", hash(&further))];
        let keeps = mode != Mode::Off && (job.given.is_empty() || open);
        let mut tracks: Vec<Track> = (0..takes).map(|t| {
            let seed = seed.wrapping_add(t);
            let [s, c] = names(seed);
            let there = if whole.is_some() { Some(Track { score: Some(job.given.clone()), codes: whole.clone(), ended: [true; 2], ..Track::default() }) } else {
                (!open).then(|| shelf.get(&c)).flatten().or_else(|| shelf.get(&s).filter(|_| keeps).map(|t| Track { codes: None, ..t }))
            };
            Track { seed, ..there.unwrap_or(Track::new(seed)) }
        }).collect();
        let was: Vec<[bool; 2]> = tracks.iter().map(|t| [t.score.is_some(), t.codes.is_some()]).collect();
        y.write(&engine, &m, &job, &mut tracks, if open { Stage::Score } else { Stage::Codes }, &mut |_, _, _| Ok(()), &mut |_, _| ())?;
        for (t, was) in tracks.iter_mut().zip(was) {
            let [s, c] = names(t.seed);
            if keeps && !was[0] { shelf.put(&s, &Track { codes: None, ..t.clone() })?; }
            let told = if mode == Mode::Off { String::new() } else { tok.text(t.score.as_deref().unwrap_or(&[])) };
            if open { call.give("score", told); continue; }
            if !was[1] { shelf.put(&c, t)?; }
            y.sound(&engine, &m, &job, t, steps, solver, carrier.as_ref().map(|c| (&c.0[..], c.1, c.2)))?;
            let z = t.latent.as_deref().unwrap_or(&[]);
            let a = decode(z)?;
            call.give("audio", a);
            call.give("score", told);
            call.give("codes", said(t.codes.as_deref().unwrap_or(&[])));
            call.give("latent", latent::written(z, LATENT));
        }
    }
    Ok(())
}
