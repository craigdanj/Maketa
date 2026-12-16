//! Renders a short demo of every built-in piano to WAV files.
//!
//! ```text
//! cargo run --release --example demo -- [OUT_DIR] [--piano FILE.ichospiano]
//! ```
//!
//! Each piano plays the same little ballad (pedalled chords, a melody and a
//! low bass) followed by single notes across the keyboard at three dynamics.

use ichos::io::{AudioData, FileFormat, SampleFormat, write_file};
use ichos::prelude::*;
use ichos_piano::model::PianoModel;
use ichos_piano::{IchosPiano, LoadedPiano, Piano};
use std::path::PathBuf;

const SR: u32 = 48_000;

fn at(seconds: f32) -> u32 {
    (seconds * SR as f32) as u32
}

fn on(t: f32, key: u8, velocity: f32) -> Event {
    Event::new(
        at(t),
        EventKind::NoteOn {
            channel: 0,
            key,
            velocity,
            note_id: -1,
        },
    )
}

fn off(t: f32, key: u8) -> Event {
    Event::new(
        at(t),
        EventKind::NoteOff {
            channel: 0,
            key,
            velocity: 0.5,
            note_id: -1,
        },
    )
}

fn pedal(t: f32, down: bool) -> Event {
    Event::new(
        at(t),
        EventKind::ControlChange {
            channel: 0,
            cc: 64,
            value: if down { 1.0 } else { 0.0 },
        },
    )
}

/// One bar: bass note, chord, and melody notes as (beat, key, velocity).
type Bar = (u8, [u8; 3], &'static [(f32, u8, f32)]);

/// A slow ballad in C: four bars of pedalled chords with a melody on top.
fn ballad() -> (Vec<Event>, f32) {
    let beat = 0.75f32;
    let mut e = Vec::new();
    let bars: [Bar; 5] = [
        (
            36,
            [55, 60, 64],
            &[
                (0.0, 76, 0.62),
                (1.5, 74, 0.5),
                (2.0, 72, 0.55),
                (3.0, 79, 0.66),
            ],
        ),
        (
            33,
            [57, 60, 64],
            &[
                (0.0, 76, 0.6),
                (1.0, 72, 0.48),
                (2.0, 71, 0.5),
                (3.0, 72, 0.55),
            ],
        ),
        (
            29,
            [57, 60, 64],
            &[
                (0.0, 77, 0.66),
                (1.5, 76, 0.52),
                (2.0, 74, 0.55),
                (3.0, 72, 0.5),
            ],
        ),
        (
            31,
            [55, 59, 62],
            &[(0.0, 74, 0.62), (2.0, 71, 0.5), (3.0, 74, 0.58)],
        ),
        (24, [48, 55, 64], &[(0.0, 72, 0.7)]),
    ];
    let mut t = 0.3;
    for (bass, chord, melody) in bars.iter() {
        // change the pedal just after each new bass note, as pianists do
        e.push(pedal(t - 0.05, false));
        e.push(pedal(t + 0.08, true));
        e.push(on(t, *bass, 0.72));
        e.push(on(t, bass + 12, 0.6));
        for (j, k) in chord.iter().enumerate() {
            // a slightly rolled chord
            e.push(on(t + 0.012 * j as f32 + beat, *k, 0.42));
        }
        for &(b, k, v) in *melody {
            e.push(on(t + b * beat, k, v));
            e.push(off(t + (b + 0.9) * beat, k));
        }
        let len = 4.0 * beat;
        for k in [*bass, bass + 12].iter().chain(chord) {
            e.push(off(t + len - 0.1, *k));
        }
        t += len;
    }
    e.push(pedal(t + 2.5, false));
    (e, t + 4.0)
}

/// Single notes from A0 to C8 at pp, mf and ff.
fn range(start: f32) -> (Vec<Event>, f32) {
    let mut e = Vec::new();
    let mut t = start;
    for key in [21u8, 33, 45, 57, 60, 69, 81, 93, 108] {
        for v in [0.25, 0.6, 1.0] {
            e.push(on(t, key, v));
            e.push(off(t + 1.1, key));
            t += 1.3;
        }
        t += 0.4;
    }
    (e, t + 1.0)
}

fn render_piano(piano: &mut IchosPiano, events: &mut [Event], seconds: f32) -> AudioData {
    events.sort_by_key(|e| e.time);
    let frames = at(seconds) as usize;
    let mut audio = ichos::render(piano, SR as f64, 256, frames, events);
    // a little headroom normalisation so files compare at equal loudness
    let peak = audio.iter().flatten().fold(0.0f32, |a, s| a.max(s.abs()));
    if peak > 0.89 {
        for x in audio.iter_mut().flatten() {
            *x *= 0.89 / peak;
        }
    }
    AudioData {
        sample_rate: SR,
        channels: audio,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut out = PathBuf::from("demo");
    let mut fitted: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        if a == "--piano" {
            fitted = args.next().map(PathBuf::from);
        } else {
            out = a.into();
        }
    }
    std::fs::create_dir_all(&out).expect("can't create the output folder");
    let mut jobs: Vec<(String, Piano, Option<PianoModel>)> = Piano::ALL[..6]
        .iter()
        .enumerate()
        .map(|(i, p)| (<Piano as ParamEnum>::NAMES[i].to_string(), *p, None))
        .collect();
    if let Some(path) = fitted {
        let text = std::fs::read_to_string(&path).expect("can't read the piano file");
        let model = PianoModel::parse(&text).expect("not a valid piano file");
        jobs = vec![(model.name.clone(), Piano::Custom, Some(model))];
    }
    for (name, choice, model) in jobs {
        let slug = name.to_lowercase().replace(' ', "-");
        let make = || {
            let mut p = IchosPiano::default();
            p.params().piano.set(choice);
            if let Some(m) = &model {
                p.set_custom(LoadedPiano::new(m.clone(), SR).expect("loads"));
            }
            p
        };
        let (mut song, len) = ballad();
        let file = out.join(format!("{slug}-ballad.wav"));
        write_file(
            &file,
            &render_piano(&mut make(), &mut song, len),
            FileFormat::Wav(SampleFormat::Int24),
        )
        .expect("write failed");
        println!("wrote {}", file.display());
        let (mut notes, len) = range(0.2);
        let mut p = make();
        p.params().room.set_plain(0.08);
        let file = out.join(format!("{slug}-range.wav"));
        write_file(
            &file,
            &render_piano(&mut p, &mut notes, len),
            FileFormat::Wav(SampleFormat::Int24),
        )
        .expect("write failed");
        println!("wrote {}", file.display());
    }
}
