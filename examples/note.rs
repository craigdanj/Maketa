//! Renders one note to a WAV file, to compare with a recording of the same
//! note or to try `piano-analyze` on.
//!
//! ```text
//! cargo run --release --example note -- KEY VELOCITY OUT.wav [SECONDS] [--piano NAME|FILE.ichospiano]
//! ```
//!
//! NAME is one of the built-in pianos' names without spaces, such as
//! `ConcertGrand` or `Upright`.

use ichos::io::{AudioData, FileFormat, SampleFormat, write_file};
use ichos::prelude::*;
use ichos_piano::model::PianoModel;
use ichos_piano::{IchosPiano, LoadedPiano, Piano};

const SR: u32 = 48_000;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut piano = IchosPiano::default();
    piano.params().room.set_plain(0.0);
    if let Some(i) = args.iter().position(|a| a == "--piano") {
        let which = args.get(i + 1).cloned().unwrap_or_default();
        args.drain(i..(i + 2).min(args.len()));
        let names = <Piano as ParamEnum>::NAMES;
        if let Some(n) = names
            .iter()
            .position(|n| n.replace([' ', '-'], "").eq_ignore_ascii_case(&which))
        {
            piano.params().piano.set(Piano::from_index(n));
        } else {
            let text = std::fs::read_to_string(&which).expect("can't read the piano file");
            let model = PianoModel::parse(&text).expect("not a valid piano file");
            piano.params().piano.set(Piano::Custom);
            piano.set_custom(LoadedPiano::new(model, SR).expect("loads"));
        }
    }
    let (Some(key), Some(velocity), Some(out)) = (
        args.first().and_then(|k| k.parse::<u8>().ok()),
        args.get(1).and_then(|v| v.parse::<f32>().ok()),
        args.get(2),
    ) else {
        eprintln!("usage: note KEY VELOCITY OUT.wav [SECONDS] [--piano NAME|FILE]");
        std::process::exit(2);
    };
    let seconds: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let events = [Event::new(
        (0.05 * SR as f32) as u32,
        EventKind::NoteOn {
            channel: 0,
            key,
            velocity,
            note_id: -1,
        },
    )];
    let audio = ichos::render(
        &mut piano,
        SR as f64,
        256,
        (seconds * SR as f32) as usize,
        &events,
    );
    write_file(
        out,
        &AudioData {
            sample_rate: SR,
            channels: audio,
        },
        FileFormat::Wav(SampleFormat::Int24),
    )
    .expect("write failed");
    println!("wrote {out}");
}
