//! A hummed or sung melody as YuE2's hum adapters hear it: a sine that follows the voice's pitch and loudness, no words, no timbre. The pitch comes from pYIN (Mauch and
//! Dixon 2014: YIN's difference function under every threshold, then the likeliest way through the frames) with the settings and the order of steps of librosa's (ISC), 65 to
//! 1000 Hz: periods of SHORT to LONG samples, frames of 2048 every 512 samples at 48 kHz. The loudness is |x| through Butterworth low-passes, there and back.

const RATE: f64 = 48_000.0;
const HOP: usize = 512;
const FRAME: usize = 2048;
const LOW: f64 = 65.0;
/// Pitch bins of a tenth of a semitone; the periods looked at.
const PER_OCTAVE: f64 = 120.0;
const BINS: usize = 474;
const SHORT: usize = 48;
const LONG: usize = 739;

/// 48 kHz mono -> a sine of the same length, its peak at 0.9; None: there is no pitch in it.
pub fn carrier(y: &[f32]) -> Option<Vec<f32>> {
    let heard = pitch(y);
    // a frame without a pitch (a breath, a consonant, silence) holds the one before it, in front of the first the first
    let mut held = heard.iter().find_map(|p| *p)?;
    let hz: Vec<f64> = heard
        .into_iter()
        .map(|p| {
            held = p.unwrap_or(held);
            held
        })
        .collect();
    let loud = low_pass(low_pass(y.iter().map(|v| f64::from(*v).abs()).collect(), 4, 30.0), 2, 80.0);
    let mut sum = 0.0;
    let wave: Vec<f64> = loud
        .into_iter()
        .enumerate()
        .map(|(k, loud)| {
            // the pitch between two frames, on a line; the phase is the sum of it so far
            let (a, b) = (hz[k / HOP], hz[(k / HOP + 1).min(hz.len() - 1)]);
            sum += (b - a) * ((k % HOP) as f64 / HOP as f64) + a;
            loud.max(0.0) * (sum / RATE * std::f64::consts::TAU).sin()
        })
        .collect();
    let peak = wave.iter().fold(0.0f64, |m, v| m.max(v.abs())) + 1e-9;
    Some(wave.into_iter().map(|v| (v / peak * 0.9) as f32).collect())
}

/// librosa.pyin: the pitch of every frame (None: unvoiced). Frame i is centred on sample 512 i, silence outside.
pub fn pitch(y: &[f32]) -> Vec<Option<f64>> {
    let frames = 1 + y.len() / HOP;
    let beta = beta_steps();
    // what every frame says of each bin: (bin, probability); two frames at a time
    let w = turns();
    let mut seen: Vec<Vec<(usize, f64)>> = Vec::with_capacity(frames + 1);
    for i in (0..frames).step_by(2) {
        let x = [i, i + 1].map(|i| -> Vec<f64> { let at = i as i64 * HOP as i64 - FRAME as i64 / 2; (0..FRAME as i64).map(|k| usize::try_from(at + k).ok().and_then(|k| y.get(k)).map_or(0.0, |v| f64::from(*v))).collect() });
        let r = correlations(&x, &w);
        seen.extend((0..2).map(|k| frame(&x[k], &r[k], &beta)));
    }
    seen.truncate(frames);
    // ---- the likeliest way through them (Viterbi). From a bin to those within 25 of it, a triangle; between voiced and not: 1 in 100; what is less likely than 1e-4 never
    const WIDE: i64 = 25;
    let tri = |d: i64| (26 - d.abs()) as f64 / 26.0;
    let sums: Vec<f64> = (0..BINS as i64).map(|i| (-WIDE..=WIDE).filter(|d| (0..BINS as i64).contains(&(i + d))).map(tri).sum()).collect();
    let tiny = f64::MIN_POSITIVE.ln();
    // [same or other voicing][from - to + 25][to]: a step's weight; where no bin is to come from or the step is never made: -inf
    let step: [Vec<Vec<f64>>; 2] = [0.99, 0.01].map(|p| {
        (-WIDE..=WIDE).map(|d| (0..BINS as i64).map(|to| {
            let v = if (0..BINS as i64).contains(&(to + d)) { p * tri(d) / sums[(to + d) as usize] } else { 0.0 };
            if v >= 1e-4 { v.ln() } else { f64::NEG_INFINITY }
        }).collect()).collect()
    });
    let observe = |f: &[(usize, f64)]| -> Vec<f64> {
        let mut o = vec![0.0f64; 2 * BINS];
        for (b, p) in f {
            o[*b] = *p;
        }
        let voiced = o[..BINS].iter().sum::<f64>().clamp(0.0, 1.0);
        let not = (1.0 - voiced) / BINS as f64;
        o[BINS..].fill(not);
        o.iter().map(|p| if *p > 0.0 { p.ln() } else { tiny }).collect()
    };
    let start = (1.0 / (2 * BINS) as f64).ln();
    let mut value: Vec<f64> = observe(&seen[0]).into_iter().map(|v| v + start).collect();
    let mut from: Vec<Vec<u16>> = Vec::with_capacity(seen.len());
    // (room on both sides, so that a loop goes over all bins alike)
    const ROOM: usize = WIDE as usize;
    let mut wide = [[f64::NEG_INFINITY; BINS + 2 * ROOM]; 2];
    for f in &seen[1..] {
        let o = observe(f);
        for v in 0..2 { wide[v][ROOM..ROOM + BINS].copy_from_slice(&value[v * BINS..(v + 1) * BINS]); }
        let mut p = vec![0u16; 2 * BINS];
        for tv in 0..2 {
            let (mut best, mut which) = ([f64::NEG_INFINITY; BINS], [0f64; BINS]);
            for v in 0..2 {
                for (d, st) in step[usize::from(v != tv)].iter().enumerate() {
                    // (the first of equals, voiced ones first, then the lower bin)
                    if st[BINS / 2] == f64::NEG_INFINITY { continue; }
                    let (row, st): (&[f64; BINS], &[f64; BINS]) = (wide[v][d..d + BINS].try_into().expect("so many"), st[..].try_into().expect("so many"));
                    for to in 0..BINS {
                        let x = row[to] + st[to];
                        let more = x > best[to];
                        best[to] = if more { x } else { best[to] };
                        which[to] = if more { (v * 64 + d) as f64 } else { which[to] };
                    }
                }
            }
            for to in 0..BINS {
                let (v, d) = (which[to] as usize / 64, which[to] as usize % 64);
                p[tv * BINS + to] = (v * BINS + (to + d).saturating_sub(ROOM)) as u16;
                value[tv * BINS + to] = best[to] + o[tv * BINS + to];
            }
        }
        from.push(p);
    }
    let mut at = (0..2 * BINS).fold(0, |m, i| if value[i] > value[m] { i } else { m });
    let mut states = vec![at];
    for p in from.iter().rev() {
        at = p[at] as usize;
        states.push(at);
    }
    states.reverse();
    states.into_iter().map(|s| (s < BINS).then(|| LOW * 2f64.powf(s as f64 / PER_OCTAVE))).collect()
}

/// The mass of Beta(2, 18) between hundredths of the threshold: its distribution is 1 - (1 - x)^18 (1 + 18 x).
fn beta_steps() -> [f64; 100] {
    let c = |x: f64| 1.0 - (1.0 - x).powi(18) * (1.0 + 18.0 * x);
    std::array::from_fn(|i| c((i + 1) as f64 / 100.0) - c(i as f64 / 100.0))
}

/// The autocorrelations of two frames up to LONG: |spectrum|^2 and back, twice as long. The frames go as one complex signal, whose spectrum's even and odd halves are theirs; their powers are even and real,
/// and come back as its two parts.
fn correlations(x: &[Vec<f64>; 2], w: &Turns) -> [Vec<f64>; 2] {
    const N: usize = 2 * FRAME;
    let mut z = Planar { re: vec![0.0; N], im: vec![0.0; N] };
    (z.re[..FRAME].copy_from_slice(&x[0]), z.im[..FRAME].copy_from_slice(&x[1]));
    fft(&mut z, w);
    let mut p = Planar { re: vec![0.0; N], im: vec![0.0; N] };
    for k in 0..N {
        let c = (N - k) % N;
        let (a, b, d, e) = (z.re[k] + z.re[c], z.im[k] - z.im[c], z.im[k] + z.im[c], z.re[c] - z.re[k]);
        (p.re[k], p.im[k]) = ((a * a + b * b) * 0.25, (d * d + e * e) * 0.25);
    }
    fft(&mut p, w);
    [p.re, p.im].map(|v| v[..=LONG].iter().map(|v| v / N as f64).collect())
}

/// One frame x and its autocorrelation r: YIN's normalised difference, its troughs under every threshold.
fn frame(x: &[f64], r: &[f64], beta: &[f64; 100]) -> Vec<(usize, f64)> {
    let (mut energy, mut mean) = (0.0, 0.0);
    let mut d = Vec::with_capacity(LONG - SHORT + 1);
    for k in 1..=LONG {
        energy += x[k - 1] * x[k - 1];
        let v = 2.0 * (r[0] - r[k]) - energy;
        mean += v;
        if k >= SHORT {
            d.push(v / (mean / k as f64 + f64::from(f32::MIN_POSITIVE)));
        }
    }
    let n = d.len();
    let troughs: Vec<usize> = (0..n).filter(|&i| if i == 0 { d[0] < d[1] } else { d[i] < d[i - 1] && (i + 1 == n || d[i] <= d[i + 1]) }).collect();
    if troughs.is_empty() {
        return vec![];
    }
    let mut p = vec![0.0; troughs.len()];
    let lowest = (0..troughs.len()).fold(0, |m, i| if d[troughs[i]] < d[troughs[m]] { i } else { m });
    for (t, b) in beta.iter().enumerate() {
        let under = |i: &usize| d[troughs[*i]] < (t + 1) as f64 / 100.0;
        let some: Vec<usize> = (0..troughs.len()).filter(under).collect();
        // scipy's boltzmann(2, n): (1 - e^-2) e^-2k / (1 - e^-2n)
        let whole = (1.0 - (-2.0f64).exp()) / (1.0 - (-2.0 * some.len() as f64).exp());
        for (k, i) in some.iter().enumerate() {
            p[*i] += whole * (-2.0 * k as f64).exp() * b;
        }
        if !some.contains(&lowest) {
            p[lowest] += 0.01 * b;
        }
    }
    let mut out: Vec<(usize, f64)> = vec![];
    for (i, p) in troughs.into_iter().zip(p).filter(|x| x.1 != 0.0) {
        let mut shift = 0.0;
        if i > 0 && i + 1 < n {
            let (a, b) = (d[i + 1] + d[i - 1] - 2.0 * d[i], 0.5 * (d[i + 1] - d[i - 1]));
            if b.abs() < a.abs() {
                shift = -b / a;
            }
        }
        let bin = (PER_OCTAVE * (RATE / ((SHORT + i) as f64 + shift) / LOW).log2()).round_ties_even().clamp(0.0, BINS as f64) as usize;
        // (the later of two in one bin counts, as an assignment by index does; one past the last: with the unvoiced ones, which are set anew)
        if bin < BINS {
            out.retain(|o| o.0 != bin);
            out.push((bin, p));
        }
    }
    out
}

struct Planar { re: Vec<f64>, im: Vec<f64> }
/// The turns of every size of butterflies, one behind the other: 1, 2, 4 .. FRAME of them.
struct Turns { re: Vec<f64>, im: Vec<f64> }
fn turns() -> Turns {
    let all = || (0..=FRAME.trailing_zeros()).flat_map(|b| (0..1usize << b).map(move |i| -std::f64::consts::PI * (i << (FRAME.trailing_zeros() - b)) as f64 / FRAME as f64));
    Turns { re: all().map(f64::cos).collect(), im: all().map(f64::sin).collect() }
}
/// 4096 complex values in place.
fn fft(x: &mut Planar, w: &Turns) {
    let n = x.re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            x.re.swap(i, j);
            x.im.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let (wr, wi) = (&w.re[half - 1..2 * half - 1], &w.im[half - 1..2 * half - 1]);
        for (re, im) in x.re.chunks_exact_mut(2 * half).zip(x.im.chunks_exact_mut(2 * half)) {
            let ((ar, br), (ai, bi)) = (re.split_at_mut(half), im.split_at_mut(half));
            for ((((ar, ai), (br, bi)), wr), wi) in ar.iter_mut().zip(ai).zip(br.iter_mut().zip(bi)).zip(wr).zip(wi) {
                let (tr, ti) = (wr * *br - wi * *bi, wr * *bi + wi * *br);
                (*br, *bi) = (*ar - tr, *ai - ti);
                (*ar, *ai) = (*ar + tr, *ai + ti);
            }
        }
        half *= 2;
    }
}

/// scipy.signal.sosfiltfilt(butter(order, hz), x): there and back, the ends mirrored through their last value.
fn low_pass(x: Vec<f64>, order: usize, hz: f64) -> Vec<f64> {
    let n = x.len();
    let pad = (3 * (order + 1)).min(n.saturating_sub(1));
    let mut z: Vec<f64> = (1..=pad).rev().map(|i| 2.0 * x[0] - x[i]).collect();
    z.extend(&x);
    z.extend((1..=pad).map(|i| 2.0 * x[n - 1] - x[n - 1 - i]));
    let k = (std::f64::consts::PI * hz / RATE).tan();
    let run = |z: &mut Vec<f64>| {
        for s in 0..order / 2 {
            // the pair of poles at this angle
            let q = 1.0 / (2.0 * (std::f64::consts::PI * (2 * s + 1) as f64 / (2 * order) as f64).sin());
            let norm = 1.0 / (1.0 + k / q + k * k);
            let (b0, b1, b2) = (k * k * norm, 2.0 * k * k * norm, k * k * norm);
            let (a1, a2) = (2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm);
            // at rest on the first value (every section passes a constant as it is)
            let c = z[0];
            let (mut s1, mut s2) = ((1.0 - b0) * c, (b2 - a2) * c);
            for v in z.iter_mut() {
                let x = *v;
                let y = b0 * x + s1;
                s1 = b1 * x - a1 * y + s2;
                s2 = b2 * x - a2 * y;
                *v = y;
            }
        }
    };
    run(&mut z);
    z.reverse();
    run(&mut z);
    z.reverse();
    z[pad..pad + n].to_vec()
}
