//! hear ENGINE ears FILE MERT DIR | sheet FILE PARENT|- DIR [n=TOKENS] [logits]: DIR/pcm.f32 (mono, 24 kHz) -> DIR/plan_codes.i32,
//! DIR/plan_tokens.i32.
use korat_plugin::Result;
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use yue2::ears::Ears;
use yue2::score::Sheet;
use yue2::sheet::TASKS;

fn put(path: String, v: &[u32]) { std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap(); }
fn main() -> Result {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1])?;
    let engine = Engine::new(Box::new(&line));
    let (file, parent, dir) = (&a[3], &a[4], &a[5]);
    let pcm: Vec<f32> = std::fs::read(format!("{dir}/pcm.f32"))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    if a[2] == "ears" {
        for _ in 0..a.get(6).and_then(|n| n.parse().ok()).unwrap_or(3) {
            line.turn();
            let (e, m) = Ears::load(&engine, "ears", file, parent)?;
            let t = std::time::Instant::now();
            let c = e.codes(&engine, &m, &pcm)?;
            println!("{} s of sound: {:.1} ms, {:?}", pcm.len() / 24_000, ms(t), line.runs());
            put(format!("{dir}/plan_codes.i32"), &c);
        }
    }
    if a[2] == "sheet" {
        if a.iter().any(|a| a == "logits") {
            let (s, m) = Sheet::load(&engine, "sheet", file, (parent != "-").then_some(&parent[..]))?;
            s.hear(&engine, &m, &pcm)?;
            let ids: Vec<u32> = std::fs::read(format!("{dir}/ids.i32"))?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let l: Vec<u32> = s.logits(&engine, &m, &ids)?.iter().map(|v| v.to_bits()).collect();
            put(format!("{dir}/plan_logits.f32"), &l);
            line.turn();
        }
        let n = a.iter().find_map(|a| a.strip_prefix("n=")).map_or(200, |n| n.parse().unwrap());
        for _ in 0..3 {
            line.turn();
            let (s, m) = Sheet::load(&engine, "sheet", file, (parent != "-").then_some(&parent[..]))?;
            let (t, mut heard) = (std::time::Instant::now(), 0.0);
            s.hear(&engine, &m, &pcm)?;
            let out = s.write(&engine, &m, &TASKS, 1e9, 8 + n, &mut |_| { if heard == 0.0 { heard = ms(t); } Ok(()) })?;
            println!("300 s heard in {heard:.1} ms with a first token, {} more in {:.1}; {:?}", out.len() - 10, ms(t) - heard, line.runs());
            s.gone(&engine, &m)?;
            put(format!("{dir}/plan_tokens.i32"), &out);
        }
    }
    Ok(())
}
