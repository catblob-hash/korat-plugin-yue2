//!
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::json;
use yue2::lm::Stage;
use yue2::song::{Files, Precision, Yue};

fn read(p: &str) -> Vec<u32> { std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn floats(p: &str) -> Vec<f32> { read(p).into_iter().map(f32::from_bits).collect() }
fn write(p: String, v: &[f32]) { std::fs::write(p, v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let (dir, out) = (&a[3], &a[4]);
    let get = |k: &str| a[5..].iter().filter_map(|x| x.strip_prefix(k)).map(str::to_owned).collect::<Vec<_>>();
    let (w, act) = (get("w=").pop().unwrap_or("auto".into()), get("a=").pop().unwrap_or("auto".into()));
    let mut p = json!({"w": w, "a": act});
    let lm = p.clone();
    if !get("attn8").is_empty() { p["attn"] = json!("int8"); }
    let loras = get("lora=").iter().map(|l| { let (p, s) = l.rsplit_once(':').unwrap(); (p.to_owned(), s.parse().unwrap(), None) }).collect();
    let f = Files { lm: a[2].clone(), sound: get("sound=").pop(), loras };
    let (y, m) = Yue::load(&engine, "yue2", &f, &Precision { lm, sound: p }).unwrap_or_else(|e| panic!("{e:?}"));
    line.turn();
    let ids = read(&format!("{dir}/ids.i32"));
    let z = floats(&format!("{dir}/z.f32"));
    write(format!("{out}/logits_codes.f32"), &y.logits(&engine, &m, Stage::Codes, &ids).unwrap_or_else(|e| panic!("{e:?}")));
    write(format!("{out}/logits_score.f32"), &y.logits(&engine, &m, Stage::Score, &ids[..ids.len() / 2]).unwrap_or_else(|e| panic!("{e:?}")));
    let times: Vec<f64> = std::fs::read_to_string(format!("{dir}/t.txt")).unwrap().split_whitespace().map(|t| t.parse().unwrap()).collect();
    let hum = std::fs::metadata(format!("{dir}/hum.f32")).ok().map(|_| floats(&format!("{dir}/hum.f32")));
    let steps: usize = get("steps=").pop().map_or(0, |s| s.parse().unwrap());
    let frames = z.len() / 64;
    // (the test's tokens stand as they are, the end among them, whatever they are)
    y.lm.hold(&engine, &m, &ids, frames + 2, !get("attn8").is_empty(), "front").unwrap_or_else(|e| panic!("{e:?}"));
    let q = yue2::sound::Piece { front: "front", kept: y.lm.kept(ids.len()), tokens: ids.len(), frames, int8: !get("attn8").is_empty(), hum: hum.as_ref().map(|h| (&h[..], 1.0)) };
    for (i, v) in y.sound.look(&engine, &m, &q, &z, &times, true).unwrap_or_else(|e| panic!("{e:?}")).iter().enumerate() { write(format!("{out}/v{i}.f32"), v); }
    if hum.is_some() { write(format!("{out}/v_nohum.f32"), &y.sound.look(&engine, &m, &q, &z, &times[..1], false).unwrap()[0]); }
    println!("{:?}", line.runs());
    if steps > 0 {
        line.turn();
        y.lm.hold(&engine, &m, &ids, frames + 2, !get("attn8").is_empty(), "front").unwrap();
        let _ = y.sound.flow(&engine, &m, &q, &z, yue2::sound::Solver::Euler, 2).unwrap();
        let t = std::time::Instant::now();
        let _ = y.sound.flow(&engine, &m, &q, &z, yue2::sound::Solver::Euler, steps).unwrap();
        println!("{frames} frames behind {} tokens: {:.2} ms an evaluation; {:?}", ids.len(), t.elapsed().as_secs_f64() * 1e3 / steps as f64, line.runs());
    }
}
