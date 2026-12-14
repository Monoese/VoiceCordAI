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

At runtime, VoiceCordAI invokes the installed `openwakeword==0.4.0` package (whose Python source code is licensed under the **Apache License 2.0**, Copyright David Scripka), which loads its bundled ONNX audio feature-extraction backbone models:

- **`resources/models/melspectrogram.onnx`**
  - Fixed-parameter ONNX export of PyTorch's `torchaudio.transforms.MelSpectrogram` distributed in [openWakeWord](https://github.com/dscripka/openWakeWord) under **Apache-2.0**.
- **`resources/models/embedding_model.onnx`**
  - Re-implementation of Google's TFHub `speech_embedding/1` feature extractor distributed in [openWakeWord](https://github.com/dscripka/openWakeWord) under **Apache-2.0**.
- **Note on additional files inside the `openwakeword` wheel:** The upstream `openwakeword==0.4.0` distribution also ships other pre-trained wake-word `.onnx` weights (licensed under **CC BY-NC-SA 4.0**) and `silero_vad.onnx` (MIT, [Silero VAD](https://github.com/snakers4/silero-vad)). VoiceCordAI does **not** load those additional wake-word weights or Silero VAD in its default configuration.

---

## 3. Bundled Audio Cue (`assets/audio_cues/start_recording.mp3`)

- **File:** `assets/audio_cues/start_recording.mp3`
- **SHA-256:** `5be19a030c39e9fef9084d247e1bda23cb947e9e430abfc2e97376e04ff868b3`
- **Usage:** Short playback confirmation cue triggered when a wake-word recording starts.
