# Ichos Piano

A physically modelled acoustic piano built on [Ichos](https://github.com/craigdanj/Ichos).
It runs as a standalone app and as a CLAP, VST3 or LV2 plugin. It uses no
samples: every note is simulated from a physical description of the piano.
The window is resizable: drag its corner and the whole panel scales to fit,
keeping its shape, down to 75% of its full size.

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

- **Strings** are scaled across the keyboard like a real grand: length,
  mass, winding and tension. Every partial of every string is a damped
  oscillator at the stiff string's frequency.
- **Hammers** are felt that stiffens as it's squeezed (F = K·δᵖ, with
  hysteresis), simulated sample by sample against the strings' actual
  motion while they touch. K sets how hard the felt is and p how much harder
  it gets when struck hard, separately in the bass and the treble. Loudness, brightness and the shape of the attack
  all follow from how hard the key is struck.
- **Coupled unisons.** The 2–3 strings of a note pull on each other
  through the bridge. Moving together they lose energy to the soundboard
  quickly (the prompt sound); out of step they ring on (the aftersound).
  Their beating follows from the unison tuning.
- **Soundboard.** Over a thousand board modes set, for every partial of
  every key, how much energy it loses at the bridge (so each partial decays
  at its own rate), and how the sound radiates. The bass bridge couples more
  strongly at low frequencies, so bass notes lose their body quickly while
  their wound strings keep the upper partials ringing.
- **Longitudinal force.** Strings stretch as they swing; that extra tension
  pulls on the bridge too, giving loud bass notes their metallic edge.
- **Sympathetic resonance.** All 88 keys' strings are driven by the
  bridge. With the sustain pedal down every string rings along; with it
  up, only the top keys (which have no dampers) and keys held down silently.
- **Duplex.** The short lengths of treble wire beyond the bridge ring
  freely, near but never on the notes' harmonics: the shimmer between a
  treble note's partials. Below middle C they're mostly muted with cloth.
- **Dampers and pedals.**
  - Dampers settle on the strings as keys are released, partly when
    half-pedalling (sustain, CC 64).
  - Soft pedal (CC 67): the hammers strike one string fewer, with softer felt.
- **Microphones**: close (inside the lid), player, classical (out front) or
  hall, each with its own tone, width, reflections and amount of room.
- **Voicing.** Every key is levelled as it's heard through the soundboard
  and microphones, and the six pianos are voiced against recordings of real
  grands.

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

| From the recordings | How |
|---|---|
| String inharmonicity B | Measured directly |
| Octave stretch | Measured from the notes' tuning |
| Hammer strike point | From the pattern of weak partials |
| Hammer hardness | Fitted by playing the model until its brightness matches |
| String sustain (bass, middle, treble) and board coupling | Fitted by playing the model until its decay energy matches |
| Tone per key | What's left between each recorded partial and the model's |
| Hammer, action and case knock | Cut out of the recording and played back |
| Unison detune | Kept from the base piano unless several notes agree |

The analyser plays each note through the model and adjusts until it
matches, so it fits what you hear. From a single note the split between
string sustain and soundboard coupling is uncertain; several notes across
the keyboard pin it down.

### Recording tips

- Single notes, dry (no reverb or EQ).
- 48 kHz / 24-bit.
- Let each note ring to silence, or for at least 8 seconds.
- More notes help. Spread them across the range (for example A0, C2, C4,
  C6, C7), at a few dynamics, to pin down how the piano changes from bass to
  treble and from soft to loud.
