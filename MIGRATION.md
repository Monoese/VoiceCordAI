# VoiceCordAI migration plan

Restore Discord push-to-talk with OpenAI Realtime and Gemini Live on Python 3.13. A restored session captures a consented user's speech, plays one spoken reply per completed turn, supports interruption, and recovers after a disconnect. Wake-word recording uses the same provider path and gets its own verification before release.

## 1. Record the baseline and prepare a test guild

- Run `python -m pytest` from a clean Python 3.13 environment. Record the package versions and platform beside the result. The compatibility audit passed 166 tests with the existing bounds and also with temporary overrides for OpenAI 3.65.0, Google Gen AI 3.7.0, and websockets 17.4. The suite uses mocks for the hosted services.
- Identify the deployment's Linux architecture and prepare a private Discord test guild, a test bot token, and keys with access to both target models. The deployment architecture determines which wheels the Docker build must use. [CI workflow](.github/workflows/ci.yml) · [Dockerfile](Dockerfile)

**Pass when** the baseline is recorded, the deployment architecture is known, and the test guild and credentials are ready.

## 2. Restore Discord audio capture

- Evaluate a DAVE-capable receiver against a compatible `discord.py[voice]` version. Review the candidate and pin the verified release or commit. The current `discord-ext-voice-recv` handles transport encryption but lacks the inbound DAVE support needed to deliver decoded voice. [Discord DAVE rollout](https://discord.com/blog/bringing-dave-to-all-discord-platforms) · [Upstream receive issue](https://github.com/imayhaveborkedit/discord-ext-voice-recv/issues/64)
- Exercise the receiver with a stub provider. Preserve the PCM format and user identity consumed by the sink, consent filtering, and listener cleanup on leave and rejoin. Play back a known audio clip in the same channel to check the FFmpeg and Discord output path separately. [Voice connection manager](src/bot/session/voice_connection_manager.py) · [Audio sinks](src/audio/sinks.py) · [Playback](src/audio/playback.py)

**Pass when** the test guild produces intelligible PCM for a consented speaker, an unconsented speaker contributes no audio to the turn, and audio still works after a rejoin.

## 3. Restore OpenAI push-to-talk

- Switch to `client.realtime.connect()` and GA types. Set the default to `gpt-realtime-2.1-mini` and keep `OPENAI_REALTIME_MODEL_NAME` available as an override. Use `session.type`, nested `session.audio` settings, and `output_modalities: ["audio"]`. Wait for `session.updated` on every connection, including reconnects, before marking the adapter ready. Surface rejected setup and timeouts. [OpenAI adapter](src/ai_services/providers/openai/) · [Realtime migration guide](https://developers.openai.com/api/docs/guides/realtime#beta-to-ga-migration) · [Model](https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini)
- Keep manual turn control with `session.audio.input.turn_detection` set to `null`. Send the finished recording as 24 kHz mono PCM using append, commit, and response creation in that order. Handle `response.output_audio.delta`, `response.output_audio.done`, and `response.done`. Cancel in-flight generation and stop local playback on interruption. Truncate the unplayed tail using the played audio position when an interrupted reply remains in the conversation. [Realtime push-to-talk flow](https://developers.openai.com/api/docs/guides/realtime-conversations#push-to-talk)

**Pass when** contract tests cover rejected setup, audio completion, and cancellation, and a live Discord session completes two consecutive turns, an interrupted reply, and a new turn after reconnect. Test with the OpenAI and websockets versions intended for release and save this build as the first working rollout checkpoint.

## 4. Restore Gemini push-to-talk

- Set the default to `gemini-4-live`, keep `GEMINI_REALTIME_MODEL_NAME` available as an override, and explicitly select `v1beta`. Start with an audio-only setup and validate the optional voice and compression settings against the target model. Send PCM with `send_realtime_input(audio=...)`. Keep 16 kHz mono input and 24 kHz mono output. [Gemini adapter](src/ai_services/providers/gemini/) · [Gemini 4 Live](https://aistudio.google.com/docs/models/gemini-4-live) · [Live API reference](https://aistudio.google.com/api-reference/live) · [SDK v3 release](https://github.com/googleapis/python-genai/releases/tag/v3.0.0)
- Disable automatic activity detection. The bot uploads a finished recording, so send `activity_start` immediately before the first PCM chunk and `activity_end` after the last. Remove `audio_stream_end` from this manual mode. Handle `interrupted` by clearing queued playback, close each turn once, and reconnect cleanly on `go_away`. Keep the existing provider coordinator as the entry point. [Turn control and interruptions](https://aistudio.google.com/docs/live-api/capabilities) · [Audio turn coordinator](src/bot/session/ai_service_coordinator.py)

**Pass when** contract tests verify the `v1beta` connection, send order, and playback cleanup, and a live Discord session completes two consecutive turns, preserves a deliberate pause within one turn, handles an interruption, and accepts a fresh turn after reconnect. Run the live check with the Google Gen AI version intended for release.

## 5. Make installs and wake-word recording reproducible

- Update [requirements.txt](requirements.txt) to use the provider and websockets versions verified by the live checks. Record a reproducible dependency set for the supported deployment target. Document Python 3.13 as the initial support target and add the model overrides to [.env.example](.env.example). Keep FFmpeg in the Docker image. [README](README.md) · [audioop-lts](https://pypi.org/project/audioop-lts/)
- Select a wake-word version and ONNX model provisioning method that works on the deployment architecture. Bundle or provision the required feature extractor models before startup. Use installed package metadata or a tested fixed API for constructor selection. The audit reproduced missing model files on macOS and found that Linux x86-64 resolves an older `openwakeword` version because of the TensorFlow Lite wheel constraint. [Wake-word setup](src/audio/sinks.py) · [openWakeWord model setup](https://pypi.org/project/openwakeword/) · [TensorFlow Lite wheels](https://pypi.org/project/tflite-runtime/#files)

**Pass when** the Docker image builds from a clean environment on the target architecture, CI passes, and the bundled wake word starts exactly one recording that ends and returns a spoken reply.

## 6. Verify provider switching and roll out

- Run the final smoke test using the release image in the test guild. Join, consent, complete push-to-talk and wake-word turns on each provider, switch with `/set`, interrupt playback, simulate a dropped provider connection, and leave and rejoin. Confirm that audio from the prior provider cannot play after switching and that a failed connection attempt leaves the working provider available.
- Deploy the tested image and repeat one push-to-talk turn per provider in the deployment environment. If Gemini fails after rollout, restore the verified OpenAI checkpoint and select OpenAI while diagnosing it. Keep the image identifier and tested dependency versions with the release.

**Done when** both providers pass the smoke test from the deployable image, existing consent and controls work, and the OpenAI recovery build can be started with the documented configuration.

## Compatibility findings

- The published voice receive extension still exposes `VoiceRecvClient`, `AudioSink`, and `VoiceData.pcm`. Its receive path stops at transport decryption, and the open DAVE pull requests have no published upstream release. A local adapter can retain the existing sink API by using the DAVE session already managed by `discord.py`. [Published package](https://pypi.org/project/discord-ext-voice-recv/) · [DAVE receive issue](https://github.com/imayhaveborkedit/discord-ext-voice-recv/issues/64)
- `davey` 0.2.0 changed when commit and welcome messages install new DAVE keys. `discord.py` 2.7.1 uses the earlier transition contract, which is why this migration targets `davey` 0.1.7. Keep these versions paired until a live member join and leave check verifies a newer combination. [davey release notes](https://github.com/Snazzah/davey/releases)
- In the original connection lifecycle, OpenAI session configuration ran only on initial connect. A reconnect could restore server-side voice activity detection, and clearing readiness before the disconnect check suppressed the disconnect callback for both providers. The regression checks need to exercise a second socket as well as the first one. [Connection lifecycle](src/ai_services/base_connection.py) · [Provider manager](src/ai_services/base_manager.py)
