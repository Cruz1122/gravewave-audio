# Gravewave Audio

[![skills.sh](https://skills.sh/b/Cruz1122/gravewave-audio/gravewave-audio)](https://skills.sh/Cruz1122/gravewave-audio/gravewave-audio)
[![PyPI](https://img.shields.io/pypi/v/gravewave-audio.svg)](https://pypi.org/project/gravewave-audio/)
[![npm](https://img.shields.io/npm/v/gravewave-audio.svg)](https://www.npmjs.com/package/gravewave-audio)
[![release](https://img.shields.io/github/v/release/Cruz1122/gravewave-audio)](https://github.com/Cruz1122/gravewave-audio/releases/latest)
[![license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI downloads](https://img.shields.io/pypi/dm/gravewave-audio)](https://pypi.org/project/gravewave-audio/)
[![npm downloads](https://img.shields.io/npm/dm/gravewave-audio)](https://www.npmjs.com/package/gravewave-audio)

**Give your coding agent eyes for sound.** A generated WAV is easy to ship by accident. Gravewave gives the agent a reproducible cue, a spectrogram it can look at, and numbers it can check before it asks you to listen.

[![Animated waveform and low-frequency spectrogram for the raw and refined mechanical key](assets/readme/proof-loop.gif)](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/listen-ab.mp3)

[**Hear the six-second A/B**](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/listen-ab.mp3) · [Raw WAV](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/raw.wav) · [Refined WAV](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/refined.wav) · [Same raw WAV after repair](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/cleaned.wav)

## Let the agent run the sound pass

> Make a brittle mechanical keyboard cue for my game. Keep the seed and the timing of the keystrokes. Open both spectrograms with vision. If one has a steady low tone, bring it down without burying the key attacks. Give me the original, the revision, and the measurements so I can audition them.

1. **Generate.** The agent creates a dry cue from code, then a richer version from the same event schedule. Each key can have its own attack, body and release.
2. **Inspect.** `compare` gives it a waveform, a spectrogram and JSON for clipping, level, transients and energy by frequency band. The paired plots share the same units and scales.
3. **Revise.** The agent reads the image and checks the numbers, changes the synthesis or applies a targeted repair, then renders the same seed again. You get the paired WAVs to make the listening decision.

In the demo, the 20–60 Hz band drops from **−33.6 to −52.9 dBFS** between the raw and refined renders. Both use the same key timings and register zero clipped samples. [Low-frequency zoom](assets/readme/low-frequency-proof.webp) · [Full spectrogram](assets/readme/compare.png) · [Measurements](assets/readme/compare.json)

## Run it

**For a coding agent**

```sh
npx skills add Cruz1122/gravewave-audio --skill gravewave-audio
```

**For the local CLI**

```sh
pipx install 'gravewave-audio==0.1.1'
gravewave synth --preset keyboard --seed 7 --out out/keyboard
gravewave compare out/keyboard/raw.wav out/keyboard/refined.wav --out out/comparison
```

The CLI runs locally. A vision-capable agent can read the PNGs and use the JSON to verify details such as a peak, an onset or a change in the noise floor. The same files also work in a manual audio workflow.

<details>
<summary>Use a real recording for a cue</summary>

Take the [CC0 mechanical keyboard recording](https://raw.githubusercontent.com/Cruz1122/gravewave-audio/main/assets/readme/recorded.ogg) that ships in this repository and convert it to PCM WAV. This example uses FFmpeg for conversion and Gravewave to trim low room rumble.

```sh
mkdir -p out
ffmpeg -n -i assets/readme/recorded.ogg -c:a pcm_s16le out/recorded.wav
gravewave repair out/recorded.wav --highpass 80 --out out/recorded-alternative
```

[Recording and illustration credits](AUDIO-SOURCES.md)
</details>

<details>
<summary>Gravewave artwork</summary>

<img src="assets/readme/cover.webp" width="430" alt="Gothic engraving of a typewriter mechanism struck by a red waveform">
</details>

[Download the CLI and agent skill](https://github.com/Cruz1122/gravewave-audio/releases/latest) · [MIT license](LICENSE)
