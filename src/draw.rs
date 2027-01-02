//! How a token is drawn, as `distribution` of the makers' sampling.py makes it: a token's logit falls by the penalty as often as it stands among the last ones, then temperature, top_k (equals of the
//! last one stay), top_p. The card draws out of a row's largest values (arch/song.h DrawBest); here is the same for rows that have to be looked at whole, and what the card is told.

/// Most values a row's draw is made of on the card.
pub const BEST: usize = 1024;

/// of the score, of the codes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct How { pub heat: f32, pub top_p: f32, pub penalty: f32, pub top_k: usize, pub window: usize, pub least: usize, pub most: usize, /** likeliest tokens that stay whatever top_p says */ pub keep: usize }

/// std::mt19937_64, whose numbers the engine draws with.
pub struct Mt { s: [u64; 312], at: usize }
impl Mt {
    pub fn new(seed: u64) -> Mt {
        let mut s = [seed; 312];
        for i in 1..312 { s[i] = (s[i - 1] ^ (s[i - 1] >> 62)).wrapping_mul(6364136223846793005).wrapping_add(i as u64); }
        Mt { s, at: 312 }
    }
    fn next(&mut self) -> u64 {
        if self.at == 312 {
            for i in 0..312 {
                let x = (self.s[i] & 0xffff_ffff_8000_0000) | (self.s[(i + 1) % 312] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 156) % 312] ^ (x >> 1) ^ if x & 1 > 0 { 0xb502_6f5a_a966_19e9 } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= (y >> 29) & 0x5555_5555_5555_5555;
        y ^= (y << 17) & 0x71d6_7fff_eda6_0000;
        y ^= (y << 37) & 0xfff7_eee0_0000_0000;
        y ^ (y >> 43)
    }
    /// In [0, 1), 53 bits: std::uniform_real_distribution<double>.
    pub fn unit(&mut self) -> f64 {
        let u = self.next() as f64 / 18_446_744_073_709_551_616.0;
        if u < 1.0 { u } else { 1.0f64.next_down() }
    }
}

/// e^x for x <= 0, as arch/song.h song_exp has it.
fn exp(x: f64) -> f64 {
    if !(x > -700.0) { return 0.0; }
    let k = (x * 1.442_695_040_888_963_4 - 0.5) as i32;
    let (hi, lo) = (f64::from_bits(0x3fe6_2e42_fee0_0000), 1.908_214_929_270_587_7e-10);
    let r = (x - f64::from(k) * hi) - f64::from(k) * lo;
    let mut y = 1.0 / 6_227_020_800.0;
    for c in [1.0 / 479_001_600.0, 1.0 / 39_916_800.0, 1.0 / 3_628_800.0, 1.0 / 362_880.0, 1.0 / 40_320.0, 1.0 / 5_040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { y = y * r + c; }
    y * f64::from_bits(((k + 1023) as u64) << 52)
}

impl How {
    /// The penalty to the power of 0 .. window.
    pub fn falls(&self) -> Vec<f32> {
        let mut a = 1.0f64;
        (0..=self.window).map(|_| { let f = a as f32; a *= f64::from(self.penalty); f }).collect()
    }
    /// The card can draw: what can matter lies among a row's 1024 best, `never` of which may not come at all.
    pub fn few(&self, never: usize) -> bool { self.top_k + self.window + never + 128 < BEST && self.penalty >= 1.0 }

    /// Out of (logit, token), those that may come.
    pub fn draw(&self, mut c: Vec<(f32, u32)>, history: &[u32], u: f64) -> u32 {
        let falls = self.falls();
        let last = &history[history.len().saturating_sub(self.window)..];
        for (v, t) in &mut c {
            let n = last.iter().filter(|x| *x == t).count();
            if n > 0 { *v = if *v < 0.0 { *v * falls[n] } else { *v / falls[n] }; }
        }
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1));
        if self.heat == 0.0 { return c.iter().min_by(|a, b| order(a, b)).map_or(0, |x| x.1); }
        let k = self.top_k.clamp(1, c.len());
        // (all that is not below the k-th, the likeliest first)
        let least = c.select_nth_unstable_by(k - 1, order).1.0;
        c.retain(|x| x.0 >= least);
        c.sort_unstable_by(order);
        let p: Vec<f64> = c.iter().map(|x| exp((f64::from(x.0) - f64::from(c[0].0)) / f64::from(self.heat))).collect();
        let mut sum: f64 = p.iter().fold(0.0, |s, p| s + p);
        let mut m = p.len();
        if self.top_p < 1.0 {
            let mut cum = 0.0;
            m = p.iter().enumerate().position(|(i, p)| { if i >= self.keep && cum > f64::from(self.top_p) { return true; } cum += p / sum; false }).unwrap_or(p.len());
            sum = p[..m].iter().fold(0.0, |s, p| s + p);
        }
        let mut u = u * sum;
        for (x, p) in c[..m - 1].iter().zip(&p) {
            u -= p;
            if u < 0.0 { return x.1; }
        }
        c[m - 1].1
    }

    /// A row of `how` for the card: columns [a, b) and `more` may come, `first` is the token of column 0, `at` tokens came.
    pub fn told(&self, u: f64, [a, b]: [usize; 2], more: Option<usize>, first: usize, at: usize) -> [u32; 14] {
        let bits = u.to_bits();
        [bits as u32, (bits >> 32) as u32, self.heat.to_bits(), self.top_p.to_bits(), self.top_k as u32, self.keep as u32, a as u32, b as u32, more.map_or(u32::MAX, |m| m as u32), first as u32, self.window as u32, at as u32, 0, 0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_is_the_standard_s() {
        let mut r = Mt::new(5489);
        assert_eq!((0..10000).map(|_| r.next()).last(), Some(9981545732273789042));
    }

    #[test]
    fn a_draw_follows_its_numbers() {
        let how = How { heat: 1.0, top_p: 1.0, penalty: 2.0, top_k: 2, window: 3, least: 0, most: 1, keep: 1 };
        let c = vec![(0.0, 5), (2.0, 7), (2.0, 6), (-1.0, 8)];
        assert_eq!((how.draw(c.clone(), &[], 0.0), how.draw(c.clone(), &[], 0.6)), (6, 7));
        // 6 came twice: a quarter of its logit is left; the oldest one is forgotten
        assert_eq!(How { heat: 0.0, ..how }.draw(c.clone(), &[7, 6, 6, 1], 0.0), 7);
        // equals of the last one stay
        assert_eq!(How { top_k: 1, ..how }.draw(c.clone(), &[], 0.6), 7);
        assert_eq!(How { top_p: 0.4, ..how }.draw(c, &[], 0.99), 6);
        for i in 0..2000 { let x = -f64::from(i) * 0.037; assert!((exp(x) / x.exp() - 1.0).abs() < 1e-15, "{x}"); }
        assert_eq!(How { penalty: 1.5, ..how }.falls(), [1.0, 1.5, 2.25, 3.375]);
    }
}
