# Ichos Piano

A modelled acoustic piano built on [Ichos](https://github.com/craigdanj/Ichos).
It runs as a standalone app and as a CLAP, VST3 or LV2 plugin. It uses no
samples: every note is calculated from a physical description of the piano.

## Pianos

| Piano | Character |
|---|---|
| Concert Grand | Nine-foot grand: deep, even, long sustain |
| Studio Grand | Seven-foot grand voiced bright to cut through a mix |
| Vienna Grand | Warm, dark European grand with a rich bass |
| Upright | Shorter, stiffer strings, boxy case, more action noise |
| Felt Piano | Felt between hammers and strings: soft, close, intimate |
| Honky-Tonk | An old upright with its unison strings drifted apart |
| From Recording | A piano fitted to your own recordings (see below) |

## How it works

- **Strings.** Every partial of every string is its own decaying
  oscillator. Partials are pitched by the string's stiffness
  (inharmonicity B) and by a tuner's octave stretch. Each partial has a
  prompt mode, plus one aftersound mode per string. Together they produce
  the double decay and unison beating of a real piano.
- **Hammers.** The felt gets harder the harder it is hit, so loud notes are
  brighter as well as louder. The point where the hammer strikes leaves some
  partials weak.
- **Soundboard.** A stereo response made of hundreds of board modes. The
  strings and each note's knock are convolved with it.
- **Dampers and pedals.**
  - Dampers stop notes when you release a key. The top octave and a half has
    no dampers, as on a real piano.
  - Sustain pedal (CC 64), including half-pedalling: lets the other strings
    ring in sympathy.
  - Soft pedal (CC 67): moves the hammers onto softer felt.
- **Voicing.** Each piano is levelled key by key, so the keyboard plays
  evenly.

## Build

```sh
cargo run --release                   # standalone app
cargo ichos bundle --release          # CLAP / VST3 / LV2 (cargo-ichos from the Ichos repo)
cargo run --release --example demo    # render demo WAVs of every piano
cargo test
```

This folder expects Ichos to be next to it (`../Ichos`).

## A piano from your recordings

```sh
cargo run --release --bin piano-analyze -- -b concert -o my-grand.ichospiano C2.wav C4.wav C6.wav
```

Name each file after its note (`C4.wav`, `F#3.wav`, `key60.wav`), or the tool
detects the pitch. `-v 0.75` sets how hard the notes were played. Add
`@0.4` after a file name to give that one note its own velocity.

In the plugin, choose **From Recording** and load the `.ichospiano` file.

To render demos of a fitted piano:

```sh
cargo run --release --example demo -- out --piano my-grand.ichospiano
```

### What gets measured

| From the recording | How reliable |
|---|---|
| String inharmonicity B | Accurate from one note |
| Hammer strike point | Accurate when about ten or more partials are clear |
| Tone, as a timbre correction | Matches the recorded note at its velocity |
| Hammer, action and case knock | Cut out of the recording and played back |
| Sustain | Fitted by playing the model and matching its decay to the recording's |
| High-frequency loss | Measured |
| Prompt and aftersound split, unison detune | Kept close to the base piano unless several notes agree |

### Recording tips

- Single notes, dry (no reverb or EQ).
- 48 kHz / 24-bit.
- Let each note ring to silence, or for at least 8 seconds.
- More notes help. Spread them across the range (for example A0, C2, C4,
  C6, C7), at a few dynamics, to pin down how the piano changes from bass to
  treble and from soft to loud.
