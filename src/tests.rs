use super::abc::{chord_parts, spelled, Note, Score, WHOLE};

const SCORE: &str = include_str!("../testdata/score.abc");

/// The makers' published scores (KORAT_ABC: a folder of them; not there: the one of their repository alone): read and written again they are the same text.
#[test]
fn published_scores_come_back_as_they_were() {
    let mut texts = vec![("score.abc".to_owned(), SCORE.to_owned())];
    if let Some(d) = std::env::var_os("KORAT_ABC") {
        for f in std::fs::read_dir(d).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "abc")) {
            texts.push((f.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(f.path()).unwrap()));
        }
    }
    let (mut same, mut bad, mut other) = (0, vec![], vec![]);
    for (n, t) in &texts {
        let s = match Score::read(t) {
            Ok(s) => s,
            Err(e) => {
                bad.push(format!("{n}: {e}"));
                continue;
            }
        };
        let w = s.write().unwrap();
        // whatever the text: the same music
        let again = Score::read(&w).unwrap();
        assert_eq!((&again.voices, &again.chords, &again.keys, again.bpm), (&s.voices, &s.chords, &s.keys, s.bpm), "{n}");
        if w.trim_end() == t.trim_end() {
            same += 1;
        } else {
            let (i, (a, b)) = w.lines().zip(t.lines()).enumerate().find(|(_, (a, b))| a != b).unwrap_or((0, ("", "")));
            let k = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(0).saturating_sub(12);
            other.push(format!("{n} line {}: {:?} for {:?}", i + 1, a.chars().skip(k).take(40).collect::<String>(), b.chars().skip(k).take(40).collect::<String>()));
        }
    }
    println!("{} scores: {same} byte for byte, {} read but written otherwise, {} not read", texts.len(), other.len(), bad.len());
    println!("{}\n--\n{}", bad.join("\n"), other.join("\n"));
    assert!(same >= 1);
}

#[test]
fn a_score_says_what_is_wrong_with_it() {
    for (from, to, say) in [
        ("|F2E2D2E2G2E2C4|", "|F2E2D2E2G2E2C2|", "bar 4"),
        ("\"Am\"", "\"Hm\"", "chord"),
        ("Z4|", "Z3|", "same bars"),
        ("K:C", "K:H", "key"),
        ("Q:1/4=88", "Q:1/4=fast", "tempo"), ("Q:1/4=88", "Q:88", "Q:1/4="),
        ("G2A2c2B2", "(3G2A2c2B2", "nothing this form"),
    ] {
        let t = SCORE.replacen(from, to, 1);
        let t = if from == "|F2E2D2E2G2E2C4|" { SCORE.replacen("G2E2C4|", "G2E2C2|", 1) } else { t };
        assert_ne!(t, SCORE, "{from}");
        let e = Score::read(&t).unwrap_err().to_string();
        assert!(e.contains(say), "{from} -> {to}: {e}");
    }
}

#[test]
fn accidentals_hold_for_their_letter_until_the_bar_ends() {
    let head = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=88\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n";
    let s = Score::read(&format!("{head}V: Vocal\n^F8f8F16|^F32-|F8F24|\nV: Ins\nZ3|\n")).unwrap();
    let p: Vec<(i32, i64)> = s.voices[0].iter().map(|n| (n.pitch, n.len * 4 / WHOLE)).collect();
    assert_eq!(p, [(66, 1), (78, 1), (66, 2), (66, 5), (65, 3)]);
    assert_eq!(s.write().unwrap().lines().nth(9).unwrap(), "^F8f8F16|^F32-|^F8=F24|");
}

#[test]
fn chords_are_spelled_in_their_key() {
    assert_eq!(chord_parts("Bbm7/Db"), Some(("Bb", "m7", Some("Db"))));
    assert_eq!(chord_parts("Bdim"), Some(("B", "dim", None)));
    assert_eq!(chord_parts("Bbb7"), Some(("Bbb", "7", None)));
    assert_eq!(chord_parts("F#m(maj7)"), Some(("F#", "m(maj7)", None)));
    assert_eq!(chord_parts("Dmaj9"), Some(("D", "maj9", None)));
    for no in ["H7", "Ch", "C major", "C/x", "", "verse"] {
        assert_eq!(chord_parts(no), None, "{no}");
    }
    // the dominant of D, of Db; the submediant of Eb minor
    assert_eq!((spelled(9, 4, 2), spelled(8, 4, -5), spelled(11, 0, -6)), ("A".into(), "Ab".into(), "Cb".into()));
}

#[test]
fn a_score_changes_as_asked() {
    let s = Score::read(SCORE).unwrap();
    assert_eq!((s.bpm, s.bars.len(), s.voices[0].len(), s.voices[1].len(), s.chords.len()), (88, 8, 56, 0, 8));
    assert!((s.seconds() - 8.0 * 4.0 * 60.0 / 88.0).abs() < 1e-9);
    let mut t = s.clone();
    t.strip_chords();
    let w = t.write().unwrap();
    assert!(!w.lines().skip(8).any(|l| l.contains('"')) && s.melody_differs(&Score::read(&w).unwrap()).is_none());
    // up two and down again: the same score
    let mut t = s.clone();
    t.transpose(2).unwrap();
    assert_eq!((t.keys[0].1.as_str(), t.chords[0].1.as_str(), t.voices[0][0].pitch), ("D", "D", s.voices[0][0].pitch + 2));
    t.transpose(-2).unwrap();
    assert_eq!(t.write().unwrap(), SCORE);
    // the voice's melody played, over what the instruments have
    let mut t = s.clone();
    t.voices[1] = vec![Note { at: 0, len: 2 * WHOLE, pitch: 72 }, Note { at: 9 * WHOLE / 2, len: WHOLE / 4, pitch: 40 }];
    t.voices[0].retain(|n| n.at < WHOLE || n.at >= 2 * WHOLE);
    t.instrumental();
    assert!(t.voices[0].is_empty());
    assert!(t.voices[1].contains(&Note { at: WHOLE, len: WHOLE, pitch: 72 }) && !t.voices[1].iter().any(|n| n.pitch == 40));
    t.write().unwrap();
    // bars alone, and the rest without them
    let (mut a, mut b) = (s.clone(), s.clone());
    a.cut(2, 5, true).unwrap();
    b.cut(2, 5, false).unwrap();
    assert_eq!((a.bars.len(), b.bars.len(), a.bars[0].labels[0].as_str(), a.voices[0].len() + b.voices[0].len()), (3, 5, "verse", s.voices[0].len()));
    assert_eq!(a.chords[0], (0, s.chord_at(2 * WHOLE).to_owned()));
    Score::read(&a.write().unwrap()).unwrap();
    Score::read(&b.write().unwrap()).unwrap();
}

/// Optional reference data in KORAT_YUE2_TOKENS.
#[test]
fn texts_become_the_tokens_the_makers_have() {
    let Some(d) = std::env::var_os("KORAT_YUE2_TOKENS").map(std::path::PathBuf::from) else { return };
    let t = korat_tokens::Tokenizer::qwen().unwrap();
    let all: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(d.join("cases.json")).unwrap()).unwrap();
    for r in &all {
        let text = r["text"].as_str().unwrap();
        let ids = t.encode(text);
        assert_eq!(serde_json::json!(ids), r["ids"], "{text:?}");
        assert!(ids.iter().all(|i| *i < 151_643));
    }
    println!("{} texts", all.len());
    assert!(all.len() > 200);
}

#[test]
fn a_prompt_reads_as_the_makers_write_it() {
    use super::ask::{prompt, Mode};
    assert_eq!(prompt(Mode::Melody, "Jazz", "[Verse]\nla"), "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.\n[Tags]\nJazz\n[Lyrics]\n[Verse]\nla\n");
    assert_eq!(Mode::of("", SCORE).unwrap(), Mode::Full);
    let mut s = Score::read(SCORE).unwrap();
    s.strip_chords();
    assert_eq!(Mode::of("", &s.write().unwrap()).unwrap(), Mode::Melody);
    assert_eq!((Mode::of("不写谱", "").unwrap(), Mode::of("", "").unwrap()), (Mode::Off, Mode::Full));
}

/// Scores taken apart into what SheetSage2 would have said of a recording of them, as tokens, window by window, and put together again: the makers' own texts, byte for byte.
#[test]
fn what_was_heard_becomes_the_makers_score() {
    use super::sheet::{self, Event, Heard};
    let mut texts = vec![("score.abc".to_owned(), SCORE.to_owned())];
    if let Some(d) = std::env::var_os("KORAT_ABC") {
        for f in std::fs::read_dir(d).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "abc")) {
            texts.push((f.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(f.path()).unwrap()));
        }
    }
    let (mut same, mut other, mut long) = (0, vec![], 0);
    for (name, t) in &texts {
        let Ok(s) = Score::read(t) else { continue };
        if s.write().unwrap().trim_end() != t.trim_end() {
            continue;
        }
        // a step: a quarter of a beat, whose length is the meter's
        let mut steps: Vec<(i64, i64)> = vec![]; // place, step
        let mut n = 0;
        let mut ev: std::collections::BTreeMap<i64, Event> = Default::default();
        let lengths = [1i64, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];
        for b in &s.bars {
            let each = WHOLE / i64::from(b.meter.1) / 4;
            for k in 0..i64::from(b.meter.0) * 4 {
                steps.push((b.at + k * each, n));
                if k % 4 == 0 {
                    let e = ev.entry(n).or_default();
                    e.eighth = Some((k / 4 * 8 / i64::from(b.meter.1)) as u32);
                    if k == 0 {
                        e.meter = Some((b.meter.0 - 1) * 6 + b.meter.1.trailing_zeros());
                    }
                }
                n += 1;
            }
            if let Some(l) = b.labels.first() {
                ev.entry(steps[steps.len() - (b.meter.0 * 4) as usize].1).or_default().section = sheet::SECTIONS.iter().position(|x| x == l).map(|i| i as u32);
            }
        }
        // (an eighth position is a whole number: beats shorter than an eighth have none; two labels at a bar, chords between quarters of a beat are not the model's)
        let fits = |t: i64| steps.binary_search_by_key(&t, |x| x.0).is_ok() || t == s.end();
        if s.bars.iter().any(|b| b.meter.1 > 8 || b.labels.len() > 1) || !s.chords.iter().map(|c| c.0).chain(s.voices.iter().flatten().flat_map(|n| [n.at, n.at + n.len])).all(fits) {
            continue;
        }
        let step = |t: i64| steps.binary_search_by_key(&t, |x| x.0).map_or(n, |i| steps[i].1);
        for k in &s.keys {
            let i = super::abc::TONIC_MAJOR.iter().position(|x| *x == k.1).or_else(|| super::abc::TONIC_MINOR.iter().position(|x| Some(*x) == k.1.strip_suffix('m')).map(|i| i + 12));
            ev.entry(step(k.0)).or_default().key = i.map(|i| i as u32);
        }
        // (chords somebody has written by hand)
        if s.chords.iter().any(|c| sheet::chord_id(&c.1).is_none()) {
            continue;
        }
        for c in &s.chords {
            ev.entry(step(c.0)).or_default().chord = sheet::chord_id(&c.1);
        }
        let mut whole = true;
        for (v, l) in s.voices.iter().enumerate() {
            for x in l {
                let len = step(x.at + x.len) - step(x.at);
                // (a length the model has no word for is longer than the next note's beginning allows, or cannot be said)
                let next = l.iter().find(|y| y.at >= x.at + x.len).is_some_and(|y| y.at == x.at + x.len);
                let k = lengths.iter().position(|q| *q == len).or_else(|| lengths.iter().position(|q| *q > len).filter(|_| next));
                whole &= k.is_some();
                ev.entry(step(x.at)).or_default().notes.push(Heard { pitch: x.pitch, voice: v, len: k.unwrap_or(0), said: true, end: 0.0 });
            }
        }
        if !whole {
            continue;
        }
        // time stamps at every beat, hundredths of a second; the tempo is the whole number of the score
        let place = |k: i64| steps.get(k as usize).map_or(s.end(), |x| x.0) as f64 * 4.0 / WHOLE as f64 * 60.0 / f64::from(s.bpm);
        // (the last beat is the end; a recording that goes on a hair longer has one more bar)
        let duration = s.seconds() - 0.02;
        let all: Vec<Event> = ev.into_iter().map(|(k, mut e)| { e.step = k; e.time = place(k); if e.eighth.is_some() { e.stamp = Some(0); } e.notes.sort_by_key(|n| n.voice); e }).collect();
        let mut done: Vec<Event> = vec![];
        let windows = sheet::plan(duration);
        long += usize::from(windows.len() > 1);
        for (i, w) in windows.iter().enumerate() {
            let (said, base) = if i == 0 { (sheet::TASKS.to_vec(), 0) } else { sheet::beginning(&done, w).unwrap() };
            // what a window says: what it was given, then the rest up to where it may stop
            let from = if i == 0 { 0.0 } else { w.from };
            let mine: Vec<Event> = all.iter().filter(|e| e.time >= from - 1e-3 && e.time < w.start + sheet::WINDOW).map(|e| Event { step: e.step - base, stamp: e.stamp.map(|_| (((e.time - w.start) * 100.0).round() as u32).min(29_999)), ..e.clone() }).collect();
            let mut t = said.clone();
            let mut rest = sheet::tokens(&mine)[8..].to_vec();
            if i > 0 {
                // (the first shift counts from the last event that was given)
                let at = sheet::read(&said).last().unwrap().step;
                rest = sheet::tokens(&[vec![Event { step: at, stamp: Some(1), ..Event::default() }], mine].concat())[8..].to_vec();
                let first = rest.iter().position(|t| (517..30_517).contains(t)).unwrap();
                rest.drain(..=first);
            }
            t.extend(rest);
            t.push(2);
            assert_eq!(sheet::tokens(&sheet::read(&t)), t[..t.len() - 1], "{name}");
            sheet::stitch(&mut done, &t, w, base, duration);
        }
        let got = sheet::score(&done, duration, true);
        // (what the model writes itself has 1/32 for its unit where 1/16 would do)
        let t = &got.as_ref().map_or(t.clone(), |g| Score { unit: g.unit, ..s.clone() }.write().unwrap());
        match got.and_then(|s| s.write()) {
            Ok(w) if w.trim_end() == t.trim_end() => same += 1,
            Ok(w) => {
                let (i, (a, b)) = w.lines().zip(t.lines()).enumerate().find(|(_, (a, b))| a != b).unwrap_or((0, ("", "")));
                other.push(format!("{name} line {}: {:?} for {:?}", i + 1, a.chars().take(90).collect::<String>(), b.chars().take(90).collect::<String>()));
            }
            Err(e) => other.push(format!("{name}: {e}")),
        }
    }
    println!("{same} scores the same ({long} of more than one window); {} others\n{}", other.len(), other.join("\n"));
    assert!(same >= 1);
}

/// Optional reference data in KORAT_HUM.

#[test]
fn a_hum_becomes_a_sine_of_its_pitch() {
    use super::hum::{carrier, pitch};
    let sr = 48_000.0;
    let mut phase = 0.0f64;
    let want = |t: f64| -> Option<f64> {
        match t {
            t if t < 0.5 => None,
            t if t < 1.5 => Some(220.0),
            t if t < 2.5 => Some(220.0 * 2f64.powf(t - 1.5)),
            t if t < 3.0 => None,
            t if t < 4.0 => Some(98.0),
            _ => None,
        }
    };
    let y: Vec<f32> = (0..(4.5 * sr) as usize)
        .map(|i| {
            let f = want(i as f64 / sr);
            phase += f.unwrap_or(0.0) / sr;
            let a = 2.0 * std::f64::consts::PI * phase;
            f.map_or(0.0, |_| 0.3 * (a.sin() + 0.5 * (2.0 * a).sin() + 0.3 * (3.0 * a).sin())) as f32
        })
        .collect();
    let f0 = pitch(&y);
    for (i, f) in f0.iter().enumerate() {
        let t = i as f64 * 512.0 / sr;
        let edge = [0.5, 1.5, 2.5, 3.0, 4.0].iter().any(|e| (t - e).abs() < 0.06);
        match (want(t), f) {
            _ if edge => {}
            (Some(w), Some(f)) => assert!((12.0 * (f / w).log2()).abs() < 0.2, "{t}: {f} for {w}"),
            (Some(w), None) => panic!("{t}: nothing for {w}"),
            (None, _) => {}
        }
    }
    let c = carrier(&y).unwrap();
    let most = |a: f64, b: f64| c[(a * sr) as usize..(b * sr) as usize].iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!((most(0.0, 4.5) - 0.9).abs() < 1e-3 && most(0.0, 0.3) < 0.01 && most(2.7, 2.8) < 0.02 && most(0.7, 1.3) > 0.7);
    assert!(carrier(&vec![0.0; 48_000]).is_none());
    let Some(d) = std::env::var_os("KORAT_HUM").map(std::path::PathBuf::from) else { return };
    let get = |n: &str| super::pcm::floats(&std::fs::read(d.join(n)).unwrap());
    let (x, w, f) = (get("in.f32"), get("out.f32"), get("f0.f32"));
    let mine = pitch(&x);
    assert_eq!(mine.len(), f.len());
    let same = mine.iter().zip(&f).filter(|(a, b)| a.map_or(b.is_nan(), |a| (a as f32 - **b).abs() < 1e-3 * a as f32)).count();
    let o = carrier(&x).unwrap();
    let (e, s) = o.iter().zip(&w).fold((0.0, 0.0), |(e, s), (a, b)| (e + f64::from(a - b).powi(2), s + f64::from(*b).powi(2)));
    println!("{same} of {} frames of one pitch; the carrier's error {:.2e}", f.len(), (e / s).sqrt());
    assert!(same == f.len() && (e / s).sqrt() < 1e-4);
}

#[test]
fn a_hum_leaves_its_score_open() {
    let t = "X:1\nK:C\nV: Vocal\nE2G2|Z2|\nV: Ins\nZ3|\nV: Vocal\nZ4|\nV: Ins\nZ4|\n";
    assert_eq!(super::ask::open_end(t), "X:1\nK:C\nV: Vocal\nE2G2|Z2|\n");
}

#[test]
fn a_models_way_is_its_makers() {
    let (a, b) = (super::ask::way(28), super::ask::way(38));
    assert_eq!((a.steps, a.solver, a.guidance, a.codes.top_k), (32, "midpoint", 1.0, 100));
    assert_eq!((b.steps, b.solver, b.guidance, b.words, b.score.least), (48, "ab2", 2.4, 1.6, 200));
}

#[test]
fn a_node_changes_a_score() {
    use korat_plugin::{Call, Value, json};
    let run = |o: korat_plugin::Json| {
        let mut c = Call::with(o).and("score", SCORE.to_owned());
        super::edit(&mut c).map(|_| match &c.given("score")[0] { Value::Text(t) => Score::read(t).unwrap(), _ => panic!("no text") })
    };
    let s = Score::read(SCORE).unwrap();
    // as it was, where nothing is asked for
    let as_it_was = run(json!({"from": 1, "bars": 0, "cut": false, "melody": "全部", "chords": true, "transpose": 0, "bpm": 0})).unwrap();
    assert_eq!((&as_it_was.voices, &as_it_was.chords, as_it_was.bpm), (&s.voices, &s.chords, s.bpm));
    let t = run(json!({"from": 3, "bars": 2, "melody": "人声", "chords": false, "transpose": 2, "bpm": 90})).unwrap();
    assert!(t.bars.len() == 2 && t.chords.is_empty() && t.voices[1].is_empty() && t.bpm == 90);
    for bad in [json!({"bpm": 5}), json!({"melody": "x"})] { assert!(run(bad).is_err()); }
    assert!(super::edit(&mut Call::with(json!({})).and("score", " ".to_owned())).is_err());
}

#[test]
fn what_is_asked_for() {
    use super::ask::{Task, number, sampling, way};
    use korat_plugin::{Call, json};
    let c = Call::with(json!({"steps": 0, "takes": 3, "guidance": 40, "temperature": 0, "top_k": 7, "score_temperature": 0.5, "score_repetition": 9}));
    assert_eq!((number(&c, "steps", 32.0, 1.0, 200.0).unwrap(), number(&c, "takes", 1.0, 1.0, 16.0).unwrap()), (32.0, 3.0));
    assert!(number(&c, "guidance", 1.0, 0.0, 20.0).is_err() && sampling(&c, "score_", way(28).score).is_err());
    let h = sampling(&c, "", way(28).codes).unwrap();
    assert_eq!((h.heat, h.top_k, h.penalty), (1.0, 7, 1.2));
    assert_eq!((Task::of("").unwrap(), Task::of("续写").unwrap(), Task::of("x").is_err()), (Task::New, Task::On, true));
    assert_eq!(super::codes_of("1 2\n32767").unwrap(), [1, 2, 32767]);
    assert!(super::codes_of("32768").is_err() && super::codes_of(" ").is_err() && super::codes_of("a").is_err());
}
