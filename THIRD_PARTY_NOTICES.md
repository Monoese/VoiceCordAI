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

## 2. Runtime Feature-Extraction Models (`openwakeword==0.4.0`)

At runtime, VoiceCordAI loads ONNX models from the installed `openwakeword==0.4.0` package (**Apache License 2.0**, Copyright David Scripka). `src/audio/wakeword_model.py` follows that package's streaming inference:

- **`resources/models/melspectrogram.onnx`**
  - Fixed-parameter ONNX export of PyTorch's `torchaudio.transforms.MelSpectrogram` distributed in [openWakeWord](https://github.com/dscripka/openWakeWord) under **Apache-2.0**.
- **`resources/models/embedding_model.onnx`**
  - Re-implementation of Google's TFHub `speech_embedding/1` feature extractor distributed in [openWakeWord](https://github.com/dscripka/openWakeWord) under **Apache-2.0**.
- **`resources/models/silero_vad.onnx`**
  - Voice activity detection from [Silero VAD](https://github.com/snakers4/silero-vad) under **MIT**.
- **Note on additional files inside the `openwakeword` wheel:** The upstream `openwakeword==0.4.0` distribution also ships other pre-trained wake-word `.onnx` weights (licensed under **CC BY-NC-SA 4.0**). VoiceCordAI does **not** load them.
