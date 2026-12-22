# Ichos Piano — notes for Claude Code

A physically modelled acoustic piano (standalone + CLAP/VST3/LV2) built on
the Ichos framework. The goal is a Pianoteq-class instrument: no samples,
every note simulated (hammer, coupled unison strings, soundboard, duplex,
sympathetic strings, mics, room).

## Building and testing

- Path dependency: `../Ichos/crates/ichos` (clone Ichos beside this repo).
- `cargo build --release` builds the app (`ichos-piano`) and `piano-analyze`.
- `cargo test --release` — the debug test run is slow (the analyser
  self-test fits a piano). `cargo fmt` and `cargo clippy --all-targets`
  must be clean.
- `cargo run --release --example note -- KEY VEL OUT.wav [SECONDS] [--piano NAME|FILE]`
  renders one note dry (room off).

## Working conventions

- **One commit per change**, each building and passing tests. Commit
  messages explain what was wrong, what changed, and the measured effect.
- Measure against real recordings before and after voicing changes (see
  below). Don't tune by ear alone; don't keep changes that measure worse.
- Piano files (`.ichospiano`) are versioned (`ichos-piano 3`). When adding a
  model field, give older files the value that keeps their old sound
  (`PianoModel::parse`, the `older` branch) and extend the
  `older_files_keep_their_hammers` test.
- The audio thread must not allocate (`ichos::audio_thread` guard in debug).

## Layout

- `src/physics.rs` — string scaling, felt hammer (`HammerSpec`), coupled
  unison modes, soundboard modes and admittance.
- `src/engine.rs` — modal banks, `PianoVoice` (hammer contact solved
  implicitly per sample), `Sympathetic` (free strings + duplex).
- `src/body.rs` — per-zone radiation impulse responses, per-key voicing.
- `src/model.rs` — `PianoModel`, the six built-in pianos, file format.
- `src/analysis.rs` — `piano-analyze`: fits a piano to recordings by
  playing the model and comparing (sustain, coupling, hammer stiffness per
  register, timbre per key, recorded knock).
- `src/mics.rs`, `src/lib.rs` (plugin, params).
- `src/ui/vello.rs` — the front panel ("Maketa"), drawn with Vello
  (`ichos::vello`); `src/ui/mod.rs` is the crug (egui) panel it falls back
  to without a GPU. `src/status.rs` feeds both levels, keys and pedals.
  `cargo run --release --example screenshot -- out.png` renders the Vello
  panel without a host (the egui preset bar/undo/CPU are left out).

## Comparing with recordings (`tools/compare/`)

Python 3 with numpy, scipy, soundfile, matplotlib; ffmpeg for mp3s.

1. Samples: Iowa MIS Steinway B (pp/mf/ff at C2, C4, C6) and Salamander
   Grand V3 (velocity layers 4/10/16 at C2, C4, C6). Trim each with
   `trim.py SRC DST SECONDS` into `$PIANO_SAMPLES/iowa_t/C4-mf.wav` etc.
2. `PIANO_SAMPLES=... tools/compare/pipeline.sh` fits both sets and renders
   every note stock and fitted into `$PIANO_SAMPLES/render2/`.
3. `PIANO_SAMPLES=... PIANO_COMPARE_OUT=out python3 tools/compare/compare.py`
   writes per-note plots, mp3s and `summary.json` (partial-level error).
4. Quicker loops: `stock.sh OUTDIR PIANO` + `score.py OUTDIR` (stock grand
   vs both sets), `res.py WAV KEY` (energy between partials by band: the
   duplex/sympathetic ring), `pd2.py` (per-partial levels and decay rates).

Latest results: median partial-level error 10.2 dB stock, 7.35 dB fitted.

## Where things stand (Dec 2026)

Done recently: denser soundboard, per-key voicing through the board,
treble felt exponent, bass coupling and HF loss, duplex strings, pedal
resonance, fitter matching the attack per register.

Last change: the **felt low-pass** (`felt_hz`, 2500 Hz at C6) that fixes
the buzzy treble. Diagnosis: the treble hammer's contact (1.3–2.3 ms at
C6) is longer than the string's period, so the fundamental falls near the
first null of the force spectrum and partials 3–6 came out only 20–30 dB
down (recordings: 35–70 dB). Stiffer felt didn't shorten contact enough
(heavy hammer, only ~8 modelled partials at C6). The comparison page
hasn't been re-run since this change.

### Still to do (CJ asked for all of these)

1. **Bass fundamental too strong.** Recordings' C2 fundamental is 8–20 dB
   below partial 2; the model's is level with it. Board radiation corner
   (`board.radiation_hz`, 90 Hz) is probably too low.
2. **Room impulse responses.** Load a real room IR (WAV) as the room;
   recordings include their room, the model is dry.
3. **Fit from a whole keyboard.** Salamander has every minor third; use
   many notes for per-key voicing.
4. **Fit the duplex level.** Attempted: a between-partials measure inside
   the analyser disagreed with `res.py` at C6 (few partials), so it's not
   fitted; instead a fitted piano's duplex is scaled by base/fitted
   coupling. Including the free strings in the fitter's trial notes broke
   the bass sustain fit (reverted).
5. **Unison beating fitted per note** (rate and depth).
6. **Instrument features:** per-note release sounds, sostenuto (CC 66),
   temperaments, a per-note voicing editor in the UI.
7. Loud treble still ~a third brighter than the recordings in the first
   moments; the fitted Salamander rings a little much around 1–2 kHz at C4.
