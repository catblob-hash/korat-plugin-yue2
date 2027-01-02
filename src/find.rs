//! Which files there are. Everything of YuE2 lies in the folder music_models, and what a file is its tensors say: the model (whole, as ComfyUI has it with the decoder, or its halves as two files), the
//! decoder of its sound, what hears recordings.

use std::collections::BTreeMap;

use korat_plugin::model::{Engine, Tensors};
use korat_plugin::{Call, Error, Listed, Result, bail};
use serde::{Deserialize, Serialize};

use crate::{ears, files, mert, vae};

pub const LIST: &str = "models/music_models";
pub const LORAS: &str = "models/loras";

/// What a file has in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct What {
    /// the half that writes tokens, the half that makes the latents of a sound
    pub tokens: bool,
    pub sound: bool,
    pub decoder: bool,
    pub encoder: bool,
    /// the decoder reads a wider latent; the file makes it
    pub wide: bool,
    pub widener: bool,
    /// SheetSage2, MERT-v2-FullSong (one file has both where they were merged), a head that reads codes
    pub sheet: bool,
    pub mert: bool,
    pub codes: bool,
}
impl What {
    pub fn of(t: &Tensors) -> What {
        let [tokens, sound] = files::Names::of(t, "").halves();
        let (v, m) = (vae::has(t), mert::Names::of(t, "", ""));
        What { tokens, sound, decoder: v.decoder, encoder: v.encoder, wide: v.wide, widener: vae::widens(t), sheet: m.sheet(), mert: m.mert(), codes: ears::is(t) }
    }
}

/// The folder's files with what they are.
pub struct Folder { pub all: Vec<(String, What)>, state: BTreeMap<String, String> }
/// A name for a text (FNV-1a, twice, from two beginnings).
pub fn hash(s: &str) -> String {
    let one = |h: u64| s.bytes().fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    format!("{:016x}{:016x}", one(0xcbf2_9ce4_8422_2325), one(0x9e37_79b9_7f4a_7c15))
}
fn state(f: &Listed) -> String { format!("{}|{}|{}", f.name, f.size, f.modified) }

impl Folder {
    pub fn read(call: &Call, engine: &Engine) -> Result<Folder> {
        let mut l: Vec<Listed> = call.list(LIST).unwrap_or_default().into_iter().filter(|f| [".safetensors", ".gguf"].iter().any(|e| f.name.ends_with(e))).collect();
        l.sort_by(|a, b| a.name.cmp(&b.name));
        let state: BTreeMap<String, String> = l.iter().map(|f| (f.name.clone(), state(f))).collect();
        // (a header is read once, until something in the folder changes)
        let m = engine.model(&format!("yue2|folder|{}", hash(&state.values().cloned().collect::<Vec<_>>().join("\n"))), |m| {
            // (a file nobody can read is nothing)
            let all: Vec<(String, What)> = l.iter().map(|f| (f.name.clone(), engine.tensors(&format!("{LIST}/{}", f.name), &[]).map_or(What::default(), |t| What::of(&t)))).collect();
            m.host(serde_json::to_value(all)?, &[]);
            Ok(())
        })?;
        Ok(Folder { all: serde_json::from_value(m.about)?, state })
    }
    fn what(&self, name: &str) -> What { self.all.iter().find(|f| f.0 == name).map_or(What::default(), |f| f.1) }
    /// The first that fits; of several the one that lies nearest to `by`.
    pub fn first(&self, by: &str, fits: impl Fn(What) -> bool) -> Option<&str> {
        let near = |n: &str| n.split('/').zip(by.split('/')).take_while(|(a, b)| a == b).count();
        self.all.iter().filter(|f| fits(f.1)).map(|f| &f.0[..]).rev().max_by_key(|n| near(n))
    }
    /// A file as it is now, for the names of what is made of it.
    pub fn state<'a>(&'a self, name: &'a str) -> &'a str { self.state.get(name).map_or(name, |s| s) }

    /// The files of a model and of its sound. model, decoder: as they were chosen, or nothing.
    pub fn pick(&self, model: &str, decoder: &str) -> Result<Files> {
        let lm = if model.is_empty() { self.first("", |w| w.tokens).ok_or_else(|| Error::new("no YuE2 in the folder music_models (huggingface.co/m-a-p/YuE2)"))? } else { model };
        let w = self.what(lm);
        if !w.tokens { bail!("{lm} is no YuE2"); }
        let dir = |n: &str| n.rsplit_once('/').map_or(String::new(), |x| x.0.to_owned());
        let sound = if w.sound { lm } else {
            self.all.iter().find(|f| f.1.sound && !f.1.tokens && dir(&f.0) == dir(lm)).map(|f| &f.0[..]).ok_or_else(|| Error::new(format!("{lm} is the half of YuE2 that writes: the file with the other half (mmproj-...gguf) belongs beside it")))?
        };
        let vae = if !decoder.is_empty() {
            if !self.what(decoder).decoder { bail!("{decoder} is no decoder of YuE2's sound: that is YuE2-Vae"); }
            decoder
        } else if w.decoder { lm } else if self.what(sound).decoder { sound } else {
            self.first(lm, |w| w.decoder && !w.sound && !w.wide).or_else(|| self.first(lm, |w| w.decoder && !w.sound)).or_else(|| self.first(lm, |w| w.decoder)).ok_or_else(|| Error::new("YuE2 needs its decoder (huggingface.co/m-a-p/YuE2-Vae) in the folder music_models"))?
        };
        let widener = if self.what(vae).wide { Some(self.first(vae, |w| w.widener).ok_or_else(|| Error::new(format!("{vae} needs the file that widens the latent (YuE2-VAE-RS-U1) beside it")))?) } else { None };
        let encoder = [vae, lm].into_iter().find(|n| self.what(n).encoder).or_else(|| self.first(lm, |w| w.encoder));
        let own = str::to_owned;
        Ok(Files { lm: own(lm), sound: own(sound), vae: own(vae), widener: widener.map(own), encoder: encoder.map(own) })
    }
    /// What hears a score (or codes), and MERT-v2-FullSong where that is a file of its own.
    pub fn ear(&self, codes: bool) -> Result<Option<(String, Option<String>)>> {
        let model = if codes { self.first("", |w| w.codes) } else { self.first("", |w| w.sheet && w.mert).or_else(|| self.first("", |w| w.sheet)) };
        let Some(model) = model else { return Ok(None) };
        if self.what(model).mert { return Ok(Some((model.into(), None))); }
        let mert = self.first(model, |w| w.mert && !w.sheet).ok_or_else(|| Error::new(format!("{model} needs MERT-v2-FullSong (huggingface.co/m-a-p/MERT-v2-FullSong) in the folder music_models")))?;
        Ok(Some((model.into(), Some(mert.into()))))
    }
}
pub fn at(name: &str) -> String { format!("{LIST}/{name}") }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Files {
    pub lm: String,
    pub sound: String,
    pub vae: String,
    /// what widens the latent, for a decoder that reads a wider one
    pub widener: Option<String>,
    /// for sounds that go in (none there: they cannot)
    pub encoder: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(l: &[(&str, What)]) -> Folder { Folder { all: l.iter().map(|f| (f.0.to_owned(), f.1)).collect(), state: BTreeMap::new() } }
    const NO: What = What { tokens: false, sound: false, decoder: false, encoder: false, wide: false, widener: false, sheet: false, mert: false, codes: false };
    const WHOLE: What = What { tokens: true, sound: true, ..NO };
    const VAE: What = What { decoder: true, encoder: true, ..NO };

    #[test]
    fn files_that_go_together() {
        let f = folder(&[
            ("a/ace.safetensors", NO), ("b/half.gguf", What { tokens: true, ..NO }), ("b/mmproj-half.gguf", What { sound: true, decoder: true, ..NO }), ("m/yue2.safetensors", WHOLE), ("vae/std.safetensors", VAE),
            ("vae/u1.safetensors", What { widener: true, ..NO }), ("vae/wide.safetensors", What { decoder: true, wide: true, ..NO }),
        ]);
        let p = f.pick("m/yue2.safetensors", "").unwrap();
        assert_eq!((p.sound.as_str(), p.vae.as_str(), p.encoder.as_deref(), p.widener), ("m/yue2.safetensors", "vae/std.safetensors", Some("vae/std.safetensors"), None));
        let p = f.pick("", "").unwrap();
        assert_eq!((p.lm.as_str(), p.sound.as_str(), p.vae.as_str(), p.encoder.as_deref()), ("b/half.gguf", "b/mmproj-half.gguf", "b/mmproj-half.gguf", Some("vae/std.safetensors")));
        assert_eq!(f.pick("m/yue2.safetensors", "vae/wide.safetensors").unwrap().widener.as_deref(), Some("vae/u1.safetensors"));
        assert!(f.pick("a/ace.safetensors", "").is_err() && f.pick("m/yue2.safetensors", "a/ace.safetensors").is_err() && f.ear(true).unwrap().is_none());
        // ComfyUI's one file
        assert_eq!(folder(&[("all.safetensors", What { decoder: true, encoder: true, ..WHOLE }), ("std.safetensors", VAE)]).pick("", "").unwrap().vae, "all.safetensors");
        // what hears: one file, or two
        let (sheet, mert, codes) = (What { sheet: true, ..NO }, What { mert: true, ..NO }, What { codes: true, ..NO });
        let f = folder(&[("codes.safetensors", codes), ("mert.safetensors", mert), ("part.safetensors", sheet)]);
        assert_eq!(f.ear(false).unwrap(), Some(("part.safetensors".into(), Some("mert.safetensors".into()))));
        assert_eq!(f.ear(true).unwrap(), Some(("codes.safetensors".into(), Some("mert.safetensors".into()))));
        assert_eq!(folder(&[("all.safetensors", What { mert: true, ..sheet })]).ear(false).unwrap(), Some(("all.safetensors".into(), None)));
        assert!(folder(&[("part.safetensors", sheet)]).ear(false).is_err());
    }
}
