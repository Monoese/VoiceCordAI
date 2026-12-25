# Third-Party Notices

VoiceCordAI's original source code is licensed under the MIT License (see `LICENSE.md`).
The third-party model weights and assets listed below are **not** covered by VoiceCordAI's
MIT License and remain subject to their upstream terms.

---

## 1. Bundled Wake-Word Model (`assets/wakeword_models/alexa_v0.1.onnx`)

- **Component:** `alexa_v0.1.onnx` (unmodified binary redistribution)
- **SHA-256:** `6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e`
- **Upstream Project:** [openWakeWord](https://github.com/dscripka/openWakeWord) by David Scripka
- **License:** [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Modifications:** None. Redistributed verbatim from `openwakeword==0.4.0`.
- **Commercial Use Warning:** Because `alexa_v0.1.onnx` is licensed under **CC BY-NC-SA 4.0** (NonCommercial, ShareAlike), **commercial deployments must replace `assets/wakeword_models/alexa_v0.1.onnx`** with a permissively licensed or custom-trained openWakeWord-compatible ONNX model (or disable wake-word detection and use push-to-talk only).

---

## 2. Bundled Feature-Extraction Models (`assets/openwakeword/`)

Three ONNX files that every wake word shares, redistributed unmodified from
`openwakeword==0.4.0` ([openWakeWord](https://github.com/dscripka/openWakeWord),
Copyright David Scripka, **Apache License 2.0**; full text in
`assets/openwakeword/LICENSE`). `src/audio/wakeword_model.py` follows that package's
streaming inference.

- **`melspectrogram.onnx`** (Apache-2.0): ONNX export of `torchaudio.transforms.MelSpectrogram`.
  - **SHA-256:** `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f`
- **`embedding_model.onnx`** (Apache-2.0): re-implementation of Google's TFHub `speech_embedding/1`.
  - **SHA-256:** `ba754db3cd768a524c655ea90655ee5e6055a43b8dfd29366a11e93716ae9e51`
- **`silero_vad.onnx`** (MIT): voice activity detection from [Silero VAD](https://github.com/snakers4/silero-vad).
  - **SHA-256:** `a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28`

Silero VAD license:

> MIT License
> 
> Copyright (c) 2020-present Silero Team
> 
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
> 
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
> 
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
