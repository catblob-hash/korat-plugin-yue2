//! What a song is asked for with: the makers' prompt, scores as they are read and changed, how a model writes and sounds when nobody says otherwise. After pipeline.py and protocol.py of github
//! multimodal-art-projection/YuE (Apache-2.0); the defaults of the grown models are their makers' (goldhub/YuE2-RS-FTW-4.6B).

use korat_plugin::{Call, Error, Result, bail};

use crate::abc::Score;
use crate::draw::How;

/// Codes, and frames of latents, a second.
pub const RATE: f64 = 25.0;
/// protocol.py's INSTRUCTIONS.
const FULL: &str = "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
const MELODY: &str = "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
const OFF: &str = "Generate music with codec tokens from the given conditions.";

pub fn wrong(e: anyhow::Error) -> Error { Error::new(format!("{e:#}")) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task { New, Score, On, Cover, Again }
impl Task {
    pub fn of(asked: &str) -> Result<Task> {
        Ok(match asked { "" | "文生音乐" => Task::New, "写谱" => Task::Score, "续写" => Task::On, "翻唱" => Task::Cover, "重新演绎" => Task::Again, t => bail!("YuE2 has no task {t:?}") })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Full, Melody, Off }
impl Mode {
    pub fn told(self) -> &'static str { match self { Mode::Full => FULL, Mode::Melody => MELODY, Mode::Off => OFF } }
    /// As asked; else what a given score is (one with chords, or a melody alone), else with chords.
    pub fn of(asked: &str, score: &str) -> Result<Mode> {
        let chords = score.lines().any(|l| !l.starts_with("V:") && l.contains('"'));
        Ok(match asked {
            "" | "自动" => if score.trim().is_empty() || chords { Mode::Full } else { Mode::Melody },
            "有和弦" => Mode::Full,
            "仅旋律" => Mode::Melody,
            "不写谱" => Mode::Off,
            m => bail!("unknown mode {m:?}"),
        })
    }
}
/// SongRequest.text() of protocol.py.
pub fn prompt(mode: Mode, style: &str, lyrics: &str) -> String { format!("{}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n", mode.told()) }

/// How a model writes and sounds when nobody says otherwise. least and most of `codes` are of a song of any length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way { pub score: How, pub codes: How, pub guidance: f64, pub words: f64, pub steps: usize, pub solver: &'static str }
/// yue2_generation_config.json; without a score the makers guide by 1.01.
const MAKERS: Way = Way {
    score: How { heat: 0.7, top_p: 0.9, top_k: 30, penalty: 1.005, window: 100, least: 32, most: 4096, keep: 1 }, codes: How { heat: 1.0, top_p: 0.95, top_k: 100, penalty: 1.2, window: 50, least: 200, most: 9000, keep: 1 },
    guidance: 1.0, words: 1.0, steps: 32, solver: "midpoint",
};
/// INTEGRATION.md of goldhub/YuE2-RS-FTW-4.6B ("the sampling we recommend").
const GROWN: Way = Way {
    score: How { heat: 0.98, top_p: 0.95, top_k: 50, penalty: 1.005, window: 100, least: 200, most: 6144, keep: 1 }, codes: How { heat: 0.92, top_p: 0.95, top_k: 100, penalty: 1.3, window: 100, least: 750, most: 12_000, keep: 1 },
    guidance: 2.4, words: 1.6, steps: 48, solver: "ab2",
};
/// By a model's layers: 28 as published; more: a grown one.
pub fn way(layers: usize) -> Way { if layers > 28 { GROWN } else { MAKERS } }

/// A number within its bounds (not given, or 0: `or`).
pub fn number(call: &Call, key: &str, or: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = call.number(key).ok().filter(|v| *v != 0.0).unwrap_or(or);
    if !(lo..=hi).contains(&v) { bail!("{key} lies between {lo} and {hi}"); }
    Ok(v)
}
/// How a stage is drawn: `p` stands in front of its options.
pub fn sampling(call: &Call, p: &str, d: How) -> Result<How> {
    // (what was typed is taken as fp32 through its shortest text, as the defaults are)
    let n = |k: &str, or: f32, lo: f64, hi: f64| -> Result<f32> { Ok(match call.number(&format!("{p}{k}")).unwrap_or(0.0) { 0.0 => or, _ => number(call, &format!("{p}{k}"), 0.0, lo, hi)? as f32 }) };
    Ok(How { heat: n("temperature", d.heat, 0.0, 5.0)?, top_p: n("top_p", d.top_p, 0.01, 1.0)?, top_k: number(call, &format!("{p}top_k"), d.top_k as f64, 1.0, 32_768.0)? as usize, penalty: n("repetition", d.penalty, 0.5, 5.0)?, ..d })
}

/// A score to go on from, its lines ended by `\n` alone. Bars of rest at its end only say where that recording stopped, and a model that reads them takes the song for finished: they go, with the names of
/// the voices that have nothing else to say.
pub fn open_end(score: &str) -> String {
    let silent = |line: &str| {
        let rest = line.strip_prefix('Z').and_then(|l| l.strip_suffix('|'));
        matches!(line, "" | "V: Vocal" | "V: Ins") || rest.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
    };
    let lines: Vec<&str> = score.trim().lines().collect();
    let kept = lines.iter().rposition(|l| !silent(l.trim())).map_or(0, |last| last + 1);
    lines[..kept].join("\n") + "\n"
}

/// A score changed by the options of its node.
pub fn edited(text: &str, call: &Call) -> Result<String> {
    let mut s = Score::read(text).map_err(wrong)?;
    let whole = |k: &str| call.number(k).unwrap_or(0.0).round() as i64;
    // a stretch of bars, counted from 1
    let (from, n) = (whole("from"), whole("bars"));
    if from > 1 || n > 0 {
        let a = (from.max(1) - 1) as usize;
        let b = if n > 0 { (a + n as usize).min(s.bars.len()) } else { s.bars.len() };
        s.cut(a, b, !call.on("cut")).map_err(wrong)?;
    }
    match call.text("melody").unwrap_or_default().as_str() {
        "" | "全部" => {}
        "人声" => s.keep(0),
        "乐器" => s.keep(1),
        "人声改为乐器" => s.instrumental(),
        m => bail!("unknown melody {m:?}"),
    }
    if call.text("chords").is_ok_and(|c| c == "false") { s.strip_chords(); }
    s.transpose(whole("transpose") as i32).map_err(wrong)?;
    if let Some(b) = call.number("bpm").ok().filter(|b| *b != 0.0) {
        if !(20.0..=400.0).contains(&b) { bail!("the tempo lies between 20 and 400"); }
        s.bpm = b.round() as u32;
    }
    s.write().map_err(wrong)
}
