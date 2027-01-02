# Third-party notices

Korat’s own integration code is available under [Apache-2.0](LICENSE). Third-party
code and data retain their respective licenses. References to models describe
compatibility. Model weights are distributed separately by their respective providers.

The following excerpts from the [Korat notices](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-NOTICES.md)
include shared code and context about other parts of the service. Source paths
are relative to that project. Its [third-party licenses](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md)
cover dependencies of the wider project.

## Tokenizers — Apache-2.0

**In:** the service packages' `data/`, each from a repository under Apache-2.0:

- `qwen3vl_tokenizer.json`: the tokenizer of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (`tokenizer.json`), which Qwen3-VL and Qwen-Image work with too,
  Copyright 2024 Alibaba Cloud, unmodified.
- `qwen35_tokenizer.json`: the Qwen3.5 tokenizer (Copyright 2026 Alibaba Cloud) as published with MOSS-Image (Copyright the OpenMOSS authors), from
  [unsloth/MOSS-Image-SFT-FP8](https://huggingface.co/unsloth/MOSS-Image-SFT-FP8) (`tokenizer/tokenizer.json`), unmodified.
- `t5_tokenizer.json`: the vocabulary of Google's [T5](https://huggingface.co/google-t5/t5-base), from [Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha)
  (`tokenizer_2/tokenizer.json`), Copyright 2025 Ostris, LLC. Changed: `prepend_scheme` of its pre-tokenizer is "first" instead of "always", and the file is written without spaces and line breaks.
- `muse_tokenizer.json`: the tokenizer of [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`tokenizer.json`), Meta, unmodified. Its chat template
  (`chat_template.jinja` there, `backend/src/muse.jinja` and `plugins/official/language-models/src/muse.jinja` here) is compiled into `korat-serve` and into the plugin of the language models.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

## YuE2, YuE2-VAE-RS, SheetSage2, librosa — Apache-2.0, MIT, CC BY-NC 4.0 (weights that are not part of Korat), ISC

The prompts, token layout and defaults of [YuE2](https://github.com/multimodal-art-projection/YuE) (Apache-2.0), its form of ABC and what its skill does with a score (`backend/src/song.rs`, `song/abc.rs`) are rewritten in Rust. How [SheetSage2](https://huggingface.co/m-a-p/SheetSage2)
is asked and which number means what is given by its weights (CC BY-NC 4.0); what turns its tokens into a score (`song/sheet.rs`) is a program of our own, written from a description of its results. `backend/src/testdata/song/score.abc` is the example of YuE's repository, unmodified. `song/hum.rs` follows the pYIN of [librosa](https://github.com/librosa/librosa) (ISC, Copyright (c) 2013--2023, librosa development team).

The halves of YuE2 that make its sound (`engine/src/models/yue2_{sound,vae,file}.*`) are written anew in C++ after the same repository. Its VAE is derived from [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools), Copyright (c) 2023 Stability AI, MIT, with the SnakeBeta of
[BigVGAN](https://github.com/NVIDIA/BigVGAN), Copyright (c) 2022 NVIDIA CORPORATION, MIT. The larger decoders and the wider latent (`load`, `widen` in `yue2_vae.cpp`) are after `yue2_vae_rs.py` and `yue2_vae_rs256.py` of
[YuE2-VAE-RS](https://huggingface.co/goldhub/YuE2-VAE-RS-x3), by Ruach Studio and Viktor Zhuromskyy, Apache-2.0, rewritten in December 2026; no weights are included. Its notice:

```text
YuE2-VAE-RS integration code
Copyright 2026 Viktor Zhuromskyy, Ruach Studio
https://github.com/igrbible/Ruach_Studio

This product includes software developed by Ruach Studio and Viktor Zhuromskyy:
yue2_vae_rs.py, yue2_vae_rs256.py (the 256 chain, U1 and D256), vae_rs_gguf.py, verify.py, the ComfyUI node pack comfyui-yue2-vae-rs, comfyui-native.patch and yue2_infer-pipeline.patch.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Attribution. Under section 4 (d) of the License, any redistribution of this code or of a work derived from it must include this NOTICE, and must credit "Ruach Studio and Viktor Zhuromskyy" in its NOTICE file, in its documentation, or where such third-party notices normally appear.

Third-party notices. The SnakeBeta activation and the Oobleck decoder layout follow stable-audio-tools (Stability AI, MIT License) and NVIDIA's BigVGAN (MIT License); their notices are shipped by m-a-p in YuE2-Vae/licenses/ and go along with this code.

The model weights are not covered by this NOTICE or by the Apache License. YuE2-VAE-RS-x3_v1, YuE2-VAE-RS-x3_v2 and the 256 chain, YuE2-VAE-RS-U1_v1 and YuE2-VAE-RS-D256_v1, are adaptations of m-a-p's YuE2-Vae and are licensed under CC BY-NC 4.0, as m-a-p's YuE2-3B and YuE2-Vae: non-commercial use; credit YuE2 and m-a-p, and Ruach Studio for VAE-RS.
```

The Apache-2.0 and MIT texts are in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

## OmniVoice text rules — Apache-2.0

`korat-serve` contains the language list, the weights of letters for the length estimate and the voice attributes of
[OmniVoice](https://github.com/k2-fsa/OmniVoice) (`omnivoice/utils`), rewritten in Rust (`plugins/official/speech/src/speech_text.rs`,
`speech_langs.tsv`). The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

---

## Numbers written out for speech, ZipEnhancer — Apache-2.0

- `plugins/official/speech/src/spoken/` writes numbers, dates, money, units and signs of Chinese and English texts out after the rules and tables of
  [WeTextProcessing](https://github.com/wenet-e2e/WeTextProcessing) (`tn/chinese`, `tn/english`; copyright 2022 Zhendong Peng and others, Apache-2.0), rewritten in Rust; where it differs is said in the head of `mod.rs`.
- `engine/src/models/zipenhancer.*` and `plugins/official/voxcpm/src/denoise.rs` run ZipEnhancer as [ModelScope](https://github.com/modelscope/modelscope) has it (`models/audio/ans/zipenhancer*`, `pipelines/audio/ans_pipeline.py`; copyright Alibaba, Inc.
  and its affiliates, Apache-2.0), rewritten. No weights are included.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

## Rust dependencies

The locked WebAssembly build includes the following dependency tree, including build tools. Where Apache-2.0 is one of several alternatives, this distribution uses that option. The [Apache license](LICENSE) is included at the repository root. Additional terms and notices follow.

| Crate | Version | Upstream license |
|---|---|---|
| aho-corasick | 1.1.5 | Unlicense OR MIT |
| anyhow | 1.0.105 | MIT OR Apache-2.0 |
| bit-set | 0.8.0 | Apache-2.0 OR MIT |
| bit-vec | 0.8.0 | Apache-2.0 OR MIT |
| fancy-regex | 0.14.0 | MIT |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| proc-macro2 | 1.0.113 | MIT OR Apache-2.0 |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| regex-automata | 0.4.19 | MIT OR Apache-2.0 |
| regex-syntax | 0.8.12 | MIT OR Apache-2.0 |
| serde | 1.0.230 | MIT OR Apache-2.0 |
| serde_core | 1.0.230 | MIT OR Apache-2.0 |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 |
| serde_json | 1.0.158 | MIT OR Apache-2.0 |
| syn | 3.0.15 | MIT OR Apache-2.0 |
| tinyvec | 1.13.3 | Zlib OR Apache-2.0 OR MIT |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-normalization | 0.1.26 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-segmentation | 1.14.0 | MIT OR Apache-2.0 |
| zmij | 1.0.23 | MIT |

### aho-corasick 1.1.5 LICENSE-MIT, memchr 2.8.4 LICENSE-MIT

````text
The MIT License (MIT)

Copyright (c) 2015 Andrew Gallant

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
````

### fancy-regex 0.14.0 LICENSE

````text
The MIT License

Copyright 2015 The Fancy Regex Authors.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
````

### tinyvec 1.13.3 LICENSE-ZLIB.md

````text
Copyright (c) 2019 Daniel "Lokathor" Gee.

This software is provided 'as-is', without any express or implied warranty. In no event will the authors be held liable for any damages arising from the use of this software.

Permission is granted to anyone to use this software for any purpose, including commercial applications, and to alter it and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.

2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.

3. This notice may not be removed or altered from any source distribution.
````

### unicode-ident 1.0.27 LICENSE-UNICODE, unicode-normalization 0.1.26 LICENSE-UNICODE

````text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
````

### unicode-normalization 0.1.26 COPYRIGHT, unicode-segmentation 1.14.0 COPYRIGHT

````text
Licensed under the Apache License, Version 2.0
<LICENSE-APACHE or
http://www.apache.org/licenses/LICENSE-2.0> or the MIT
license <LICENSE-MIT or http://opensource.org/licenses/MIT>,
at your option. All files in the project carrying such
notice may not be copied, modified, or distributed except
according to those terms.
````

### zmij 1.0.23 LICENSE-MIT

````text
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
````
