//! Songs against the engine's own command (`engine/src/pipeline/engine_song.cpp`), on its jobs (tools/ref/yue2_job.py): song ENGINE JOBS.jsonl OUT [times]: writes OUT/<id>.<take>.f32 and says what
//! `yue2_job.py told` says.
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::{Json, Result};
use yue2::draw::How;
use yue2::lm::Stage;
use yue2::song::{Files, Job, Precision, Track, Yue, precision};
use yue2::sound::Solver;
use yue2::vae::{Decoder, Encoder};

fn list(v: &Json) -> Vec<u32> { v.as_array().into_iter().flatten().map(|i| i.as_u64().unwrap() as u32).collect() }
fn how(j: &Json, d: How) -> How {
    let (n, i) = (|k: &str, d: f32| j[k].as_f64().map_or(d, |v| v as f32), |k: &str, d: usize| j[k].as_u64().map_or(d, |v| v as usize));
    let h = How { heat: n("temperature", d.heat), top_p: n("top_p", d.top_p), top_k: i("top_k", d.top_k), penalty: n("penalty", d.penalty), window: i("window", d.window), least: i("min_tokens", d.least), most: i("max_tokens", d.most), keep: d.keep };
    How { least: h.least.min(h.most), ..h }
}

fn song(engine: &Engine, line: &Line, j: &Json, out: &str, loud: bool) -> Result {
    let s = |v: &Json| v.as_str().map(str::to_owned);
    let id = s(&j["id"]).unwrap_or_default();
    let p = |k: &str| { let p = &j["precision"][k]; let f = |k: &str| p[k].as_str().unwrap_or("auto").to_owned(); precision(&format!("{}/{}", f("w"), f("a")), p["attn"] == "int8") };
    let lm = s(&j["models"]["lm"]).unwrap();
    let f = Files { lm: lm.clone(), sound: s(&j["models"]["sound"]), loras: j["loras"].as_array().into_iter().flatten().map(|l| (s(&l["path"]).unwrap(), l["strength"].as_f64().unwrap_or(1.0) as f32, None)).collect() };
    let mode = j["mode"].as_str().unwrap_or("full");
    let off = mode == "off";
    let (text, no_words, bare, before) = (list(&j["text"]), list(&j["no_words"]), list(&j["bare"]), list(&j["before"]));
    let score = how(&j["score_sampling"], How { heat: 0.7, top_p: 0.9, penalty: 1.005, top_k: 30, window: 100, least: 32, most: 4096, keep: 1 });
    let codes = how(&j["sampling"], How { heat: 1.0, top_p: 0.95, penalty: 1.2, top_k: 100, window: 50, least: 200, most: 9000, keep: if off { 3 } else { 1 } });
    let guide = j["guidance"].as_f64().unwrap_or(1.0) as f32;
    let words = j["words"].as_f64().map_or(guide, |w| w as f32);
    let until = j["until"].as_str().unwrap_or("sound");
    let given = list(&j["score"]["tokens"]);
    let open = j["score"]["open"] == true;
    let takes = j["takes"].as_array().unwrap();
    let t0 = std::time::Instant::now();
    // (one session a song, as a call of the node has it: the counts of a stage are differences)
    line.turn();
    let mut before_it = line.runs();
    let mut runs = || { let (r, b) = (line.runs(), before_it); before_it = r; format!("{} plans, {} ops, {} launches", r.plans - b.plans, r.ops - b.ops, r.launches - b.launches) };
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut told = Vec::new();
    let (y, m) = Yue::load(engine, &format!("yue2|{}|{}", serde_json::to_string(&j["precision"]).unwrap(), j["loras"]), &f, &Precision { lm: p("lm"), sound: p("sound") })?;
    let raw = |p: &str| -> Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let job = Job { off, text, no_words, bare, given, open, before, score, codes, guide, words };
    let mut tracks = takes.iter().map(|t| {
        let tokens = |k: &str| t[k].is_array().then(|| list(&t[k]));
        Ok(Track { noise: t["noise_seed"].as_u64(), score: tokens("score"), codes: tokens("codes"), latent: t["latents"].as_str().map(raw).transpose()?, ..Track::new(t["seed"].as_u64().unwrap_or(0)) })
    }).collect::<Result<Vec<_>>>()?;
    let mut t = std::time::Instant::now();
    let upto = if until == "score" { Stage::Score } else { Stage::Codes };
    y.write(engine, &m, &job, &mut tracks, upto, &mut |_, _, _| Ok(()), &mut |s, st| { told.push(format!("{s:?} {:.1} ms, {st:?} {}", ms(t), runs())); t = std::time::Instant::now(); })?;
    let mut n = vec![0; takes.len()];
    if ["latents", "sound"].contains(&until) {
        let t = std::time::Instant::now();
        let solver = Solver::of(j["solver"].as_str().unwrap_or("midpoint"))?;
        // (a hum: raw stereo at 48 kHz)
        let mut rows = None;
        if let Some(p) = j["hum"]["path"].as_str() {
            let x = raw(p)?;
            let side = |k: usize| x.iter().skip(k).step_by(2).copied().collect::<Vec<_>>();
            let (e, em) = Encoder::load(engine, "encoder", j["models"]["encoder"].as_str().or(j["models"]["vae"].as_str()).unwrap_or(&lm))?;
            let t = std::time::Instant::now();
            rows = Some(e.encode(engine, &em, [&side(0), &side(1)])?);
            told.push(format!("hum {:.1} ms {}", ms(t), runs()));
        }
        let (at, much) = ((j["hum"]["at"].as_f64().unwrap_or(0.0) * 25.0).round() as usize, j["hum"]["guidance"].as_f64().unwrap_or(1.0) as f32);
        for (k, t) in tracks.iter_mut().enumerate() {
            y.sound(engine, &m, &job, t, j["steps"].as_u64().unwrap_or(32) as usize, solver, rows.as_ref().map(|r| (&r[..], at, much)))?;
            if let Some(p) = j["latent_outputs"][k].as_str() { std::fs::write(p, t.latent.iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?; }
        }
        told.push(format!("sound {:.1} ms {}", ms(t), runs()));
    }
    if until == "sound" {
        let t = std::time::Instant::now();
        let vae = s(&j["models"]["vae"]).unwrap_or(lm);
        let (d, dm) = Decoder::load(engine, &format!("vae|{vae}"), &vae, s(&j["models"]["vae_wide"]).as_deref())?;
        told.push(format!("vae there {:.1} ms", ms(t)));
        for (k, t) in tracks.iter().enumerate() {
            let x = d.decode(engine, &dm, t.latent.as_deref().unwrap_or(&[]))?;
            n[k] = x.len() / 2;
            std::fs::write(format!("{out}/{id}.{k}.f32"), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        told.push(format!("decode {:.1} ms {}", ms(t), runs()));
    }
    if loud {
        let py = |v: &[u32]| format!("[{}]", v.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
        for k in 0..takes.len() {
            let (s, c, ends) = (tracks[k].score.clone().unwrap_or_default(), tracks[k].codes.clone().unwrap_or_default(), tracks[k].ended);
            std::fs::write(format!("{out}/{id}.{k}.tokens"), format!("{}\n{}\n{} {} {}", py(&s), py(&c), ends[0], ends[1], n[k]))?;
        }
    }
    println!("{id}: {:.0} ms; {}", ms(t0), told.join("; "));
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    for l in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let j: Json = serde_json::from_str(l).unwrap();
        for i in 0..a.get(4).map_or(1, |n| n.parse().unwrap()) {
            if let Err(e) = song(&engine, &line, &j, &a[3], i == 0) { println!("{}: error {e:?}", j["id"]); }
        }
    }
}
