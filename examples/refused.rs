//! Plans that name what is not there: for every op of YuE2's a plan that runs, the same with each of its buffers a value short, and with places nobody has. Each of those is refused with words, and the engine
//! goes on. refused ENGINE YUE2 SHEETSAGE
use korat_plugin::line::Line;
use korat_plugin::model::{Engine, Field, Model, Ops, Plan};
use yue2::draw::{How, Mt};
use yue2::score::Sheet;
use yue2::song::{Files, Precision, Yue, precision};

#[derive(Clone)]
enum V { /** a buffer of so many values */ B(usize), /** the same, as numbers that came with the plan */ T(Vec<i32>), /** what a run before kept, vouched for */ W(&'static str), N(usize), F(f32) }
use V::*;
type Op = (&'static str, Vec<(&'static str, V)>);

/// Runs an op; short: this field's buffer lacks its last value.
fn run(engine: &Engine, m: &Model, op: &Op, short: Option<usize>) -> Result<(), String> {
    let mut p = Plan::new();
    let f: Vec<(&str, Field)> = op.1.iter().enumerate().map(|(i, (k, v))| {
        let less = usize::from(short == Some(i));
        (*k, match v {
            B(n) => p.buffer(n - less).into(),
            T(v) => p.input(&v[..v.len() - less]).into(),
            W(w) => korat_plugin::model::At::from(*w).into(),
            N(n) => (*n).into(),
            F(x) => (*x).into(),
        })
    }).collect();
    p.op(op.0, &f);
    engine.run(m, p).map(|_| ()).map_err(|e| e.words().to_owned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let auto = || Precision { lm: precision("", false), sound: precision("", false) };
    let (_, y) = Yue::load(&engine, "yue", &Files { lm: a[2].clone(), ..Files::default() }, &auto()).unwrap_or_else(|e| panic!("{e:?}"));
    let (_, s) = Sheet::load(&engine, "sheet", &a[3], None).unwrap_or_else(|e| panic!("{e:?}"));
    let how = How { heat: 1.0, top_p: 0.9, penalty: 1.1, top_k: 8, window: 4, least: 0, most: 10, keep: 1 };
    let draw = |to: usize| -> Vec<i32> { how.told(Mt::new(1).unit(), [0, to], None, 0, 0).iter().map(|v| *v as i32).collect() };
    let (d, r) = (1024, 70);
    let normed = 128 * (d + 64) / 2;
    let pick = |count: i32| ("pick_on", vec![("x", B(100)), ("bias", B(300)), ("kind", B(100)), ("next", B(12)), ("count", T(vec![count])), ("state", B(1)), ("y", B(2)), ("v", N(100)), ("states", N(3)), ("kinds", N(4)), ("below", N(9))]);
    let hand = |page: i32| ("hand_keys", vec![("k", B(2 * 8 * 64 * 64)), ("v", B(2 * 8 * 64 * 64)), ("table", T(vec![0, page])), ("y", B(8 * 128 * 128)), ("n", N(100)), ("rows", N(50)), ("heads", N(16)), ("kv_heads", N(8)), ("pages", N(2)), ("slots", N(1)), ("most", N(2))]);
    let own = |lo: i32, hi: i32| ("attend_self", vec![("x", B(r * d)), ("w", B(d)), ("b", B(d)), ("qkv", W("mert.0.qkv")), ("out", W("mert.0.out")), ("cs", B(r * 64)), ("lo", T(vec![lo; r])), ("hi", T(vec![hi; r])), ("v", B(128 * d / 2)), ("rows", N(r)), ("heads", N(16))]);
    let still = |pos: i32, page: i32| ("keep_still", vec![("xf", B(3 * 1536)), ("bias", B(1536)), ("slot", T(vec![0; 3])), ("pos", T(vec![0, 1, pos])), ("table", T(vec![1, page])), ("k", B(2 * 64 * 256)), ("v", B(2 * 64 * 256)), ("q", B(3 * 256)), ("rows", N(3)), ("heads", N(8)), ("kv_heads", N(8)), ("d", N(64)), ("pages", N(2)), ("slots", N(1)), ("most", N(2))]);
    let best = |to: usize| ("draw_best", vec![("val", B(32)), ("idx", T(vec![5; 32])), ("how", T(draw(to))), ("fall", B(5)), ("seen", B(5)), ("out", B(2)), ("sure", B(1)), ("n", N(1)), ("k", N(32)), ("v", N(100)), ("size", N(5)), ("ways", N(2))]);
    let take = |i: i32| ("take_half_rows", vec![("x", B(10 * 32)), ("idx", T(vec![0, i])), ("y", B(2 * 32)), ("n", N(2)), ("tall", N(10)), ("h", N(64))]);
    let (h, f) = (2048, 6144);
    // (the model, the op, whether it runs)
    let all: Vec<(&Model, Op, bool)> = vec![
        (&s, ("guide_rows", vec![("x", B(3 * 128)), ("y", B(128)), ("n", N(1)), ("v", N(128)), ("ld", N(128)), ("ways", N(3)), ("a", N(3)), ("b", N(100)), ("style", F(2.0)), ("words", F(1.5))]), true),
        (&s, ("guide_rows", vec![("x", B(2 * 128)), ("y", B(128)), ("n", N(1)), ("v", N(128)), ("ld", N(128)), ("ways", N(2)), ("a", N(3)), ("b", N(129)), ("style", F(2.0))]), false),
        (&s, ("best_rows", vec![("x", B(2 * 128)), ("val", B(64)), ("idx", B(64)), ("n", N(2)), ("v", N(128)), ("ld", N(128)), ("k", N(32))]), true),
        (&s, best(100), true), (&s, best(101), false), (&s, take(9), true), (&s, take(10), false), (&s, take(-1), false), (&s, pick(8), true), (&s, pick(9), false), (&s, pick(-1), false),
        (&s, hand(1), true), (&s, hand(2), false), (&s, hand(-1), false), (&s, still(127, 0), true), (&s, still(128, 0), false), (&s, still(-1, 0), false), (&s, still(64, 2), false),
        (&y, ("attend_behind", vec![("x", B(50 * h)), ("norm", B(h)), ("qkv", W("nar.0.qkv")), ("out", W("nar.0.out")), ("q_norm", B(128)), ("k_norm", B(128)), ("cs", B(50 * 128)), ("before", B(8 * 128 * 128)), ("rows", N(50)), ("n", N(100)), ("heads", N(16)), ("kv_heads", N(8))]), true),
        (&y, ("attend_behind", vec![("x", B(50 * h)), ("norm", B(h)), ("qkv", W("nar.0.out")), ("out", W("nar.0.out")), ("q_norm", B(128)), ("k_norm", B(128)), ("cs", B(50 * 128)), ("before", B(8 * 128 * 128)), ("rows", N(50)), ("n", N(100)), ("heads", N(16)), ("kv_heads", N(8))]), false),
        (&y, ("swiglu_onto", vec![("x", B(50 * h)), ("norm", B(h)), ("up", W("nar.0.up")), ("down", W("nar.0.down")), ("rows", N(50))]), true),
        (&y, ("swiglu_onto", vec![("x", B(50 * h)), ("norm", B(h)), ("up", W("nar.0.down")), ("down", W("nar.0.down")), ("rows", N(50))]), false),
        (&y, ("project_rows", vec![("x", B(9 * f / 2)), ("w", W("nar.0.down")), ("y", B(9 * h)), ("rows", N(9)), ("to", N(2))]), true),
        (&s, ("add_row", vec![("x", B(5 * 64)), ("v", B(64)), ("rows", N(5)), ("h", N(64))]), true),
        (&s, ("scaled_dot_rows", vec![("w", B(300 * 7)), ("b", B(300)), ("x", B(4 * 7)), ("y", B(4 * 300)), ("n", N(4)), ("h", N(300)), ("k", N(7)), ("much", F(0.5))]), true),
        (&s, ("half_rows", vec![("x", B(64)), ("y", B(32)), ("n", N(64))]), true),
        (&s, ("argmax_rows", vec![("x", B(3 * 100)), ("y", B(3)), ("rows", N(3)), ("v", N(100))]), true),
        (&s, ("project_rows", vec![("x", B(r * d)), ("w", W("sheet.proj")), ("y", B(r * 256)), ("rows", N(r)), ("full", N(1))]), true),
        (&s, ("project_rows", vec![("x", B(r * d)), ("w", W("mert.half")), ("y", B(r * 256)), ("rows", N(r)), ("full", N(1))]), false),
        (&s, ("layer_norm_rows", vec![("x", B(9 * 64)), ("w", B(64)), ("b", B(64)), ("y", B(9 * 32)), ("rows", N(9)), ("h", N(64))]), true),
        (&s, ("feed_forward", vec![("x", B(r * d)), ("w", B(d)), ("b", B(d)), ("up", W("mert.0.up1")), ("down", W("mert.0.down1")), ("times", B(d)), ("rows", N(r))]), true),
        (&s, ("feed_forward", vec![("x", B(r * d)), ("normed", B(normed)), ("up", W("mert.0.up1")), ("down", W("mert.0.down1")), ("times", B(d)), ("rows", N(r))]), true),
        (&s, ("feed_forward", vec![("x", B(r * d)), ("w", B(d)), ("b", B(d)), ("up", W("mert.0.down1")), ("down", W("mert.0.down1")), ("rows", N(r))]), false),
        (&s, ("norm_twice", vec![("x", B(r * d)), ("w1", B(d)), ("b1", B(d)), ("w2", B(d)), ("b2", B(d)), ("y", B(normed)), ("next", W("mert.1.up1")), ("rows", N(r)), ("h", N(d))]), true),
        (&s, ("conformer_mid", vec![("x", B(r * d)), ("w", B(d)), ("b", B(d)), ("glu", W("mert.0.glu")), ("taps", B(31 * d)), ("mid_w", B(d)), ("mid_b", B(d)), ("point", W("mert.0.point")), ("rows", N(r))]), true),
        (&s, own(0, r as i32), true), (&s, own(0, r as i32 + 1), false), (&s, own(-1, 5), false), (&s, own(5, 5), false),
        (&s, ("log_mel", vec![("x", B(24_000)), ("window", B(2048)), ("bank", B(1025 * 128)), ("mean", B(128)), ("std", B(128)), ("y", B(100 * 128)), ("n", N(24_000)), ("hop", N(240)), ("frames", N(100))]), true),
        (&s, ("log_mel", vec![("x", B(24_000)), ("window", B(2048)), ("bank", B(1025 * 128)), ("mean", B(128)), ("std", B(128)), ("y", B(102 * 128)), ("n", N(24_000)), ("hop", N(240)), ("frames", N(102))]), false),
        (&s, ("ln_full", vec![("x", B(9 * 64)), ("add", B(64)), ("w", B(64)), ("b", B(64)), ("y", B(9 * 64)), ("rows", N(9)), ("h", N(64))]), true),
        (&s, ("even_rows", vec![("x", B(8 * 70 + 64)), ("y", B(11 * 32)), ("from", N(9)), ("ld", N(70)), ("rows", N(11)), ("c", N(64))]), true),
        (&s, ("axpby", vec![("x", B(99)), ("a", F(2.0)), ("y", B(99)), ("n", N(99))]), true), (&s, ("mix_onto", vec![("x", B(99)), ("w", F(2.0)), ("y", B(99)), ("n", N(99))]), true),
        (&s, ("group_silu1d", vec![("x", B(64 * 9)), ("w", B(64)), ("b", B(64)), ("y", B(64 * 9)), ("c", N(64)), ("t", N(9))]), true),
        (&s, ("response_norm1d", vec![("x", B(128 * 9)), ("w", B(128)), ("b", B(128)), ("c", N(128)), ("t", N(9))]), true),
        (&s, ("planes_rows", vec![("x", B(64 * 9)), ("y", B(9 * 70)), ("c", N(64)), ("t", N(9)), ("ld", N(70))]), true), (&s, ("weave", vec![("x", B(18)), ("y", B(18)), ("c", N(2)), ("t", N(9))]), true),
    ];
    let (mut wrong, mut short) = (0, 0);
    let mut check = |what: String, r: Result<(), String>, good: bool| { if r.is_ok() != good { wrong += 1; println!("!! {what}: {}", r.err().unwrap_or("runs".into())); } else if let Err(e) = r { println!("   {what}: {e}"); } };
    for (m, op, good) in &all {
        check(op.0.into(), run(&engine, m, op, None), *good);
        if !good { continue; }
        for (i, (k, _)) in op.1.iter().enumerate().filter(|f| matches!(f.1.1, B(_) | T(_))) { short += 1; check(format!("{}, {k} a value short", op.0), run(&engine, m, op, Some(i)), false); }
    }
    println!("{} plans, {short} of a value less: {wrong} wrong", all.len());
}
