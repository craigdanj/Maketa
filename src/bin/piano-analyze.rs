//! Fits a piano to recordings of single notes.
//!
//! ```text
//! piano-analyze [options] NOTE.wav [NOTE.wav …]
//!   -o, --out FILE        where to write the piano (default: piano.ichospiano)
//!   -n, --name NAME       the piano's name (default: from the output file)
//!   -b, --base PIANO      start from: concert, studio, vienna, upright, felt, honky
//!   -v, --velocity V      how hard the notes were played, 0..1 (default 0.75)
//! ```
//!
//! A note's key is detected, or name the file after it: `C4.wav`, `A0-soft.wav`,
//! `key60.wav`. Add `@0.4` after a file to give that note its own velocity:
//! `C4-soft.wav@0.4`.

use ichos_piano::analysis::{analyse_note, fit_model, model_report, report, to_mono};
use ichos_piano::model;
use std::path::{Path, PathBuf};
use std::process::exit;

fn key_from_name(path: &Path) -> Option<f32> {
    let stem = path.file_stem()?.to_string_lossy().to_lowercase();
    if let Some(rest) = stem.strip_prefix("key") {
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        return digits.parse().ok();
    }
    let mut chars = stem.chars().peekable();
    let letter = chars.next()?;
    let base = match letter {
        'c' => 0,
        'd' => 2,
        'e' => 4,
        'f' => 5,
        'g' => 7,
        'a' => 9,
        'b' => 11,
        _ => return None,
    };
    let mut semis = base;
    match chars.peek() {
        Some('#') | Some('s') => {
            semis += 1;
            chars.next();
        }
        Some('b') if letter != 'b' => {
            semis -= 1;
            chars.next();
        }
        _ => {}
    }
    let octave: String = chars.take_while(|c| c.is_ascii_digit()).collect();
    let octave: i32 = octave.parse().ok()?;
    Some(((octave + 1) * 12 + semis) as f32)
}

fn usage() -> ! {
    eprintln!(
        "usage: piano-analyze [-o OUT] [-n NAME] [-b BASE] [-v VELOCITY] NOTE.wav[@VELOCITY] …\n\
         bases: concert, studio, vienna, upright, felt, honky"
    );
    exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut out = PathBuf::from("piano.ichospiano");
    let mut name = None;
    let mut base = model::concert_grand();
    let mut velocity = 0.75f32;
    let mut files = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--out" => out = args.next().unwrap_or_else(|| usage()).into(),
            "-n" | "--name" => name = Some(args.next().unwrap_or_else(|| usage())),
            "-v" | "--velocity" => {
                velocity = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "-b" | "--base" => {
                base = match args.next().unwrap_or_else(|| usage()).as_str() {
                    "concert" => model::concert_grand(),
                    "studio" => model::studio_grand(),
                    "vienna" => model::vienna_grand(),
                    "upright" => model::upright(),
                    "felt" => model::felt_piano(),
                    "honky" => model::honky_tonk(),
                    _ => usage(),
                }
            }
            "-h" | "--help" => usage(),
            _ => files.push(a),
        }
    }
    if files.is_empty() {
        usage();
    }
    let mut fits = Vec::new();
    for spec in &files {
        let (file, v) = match spec.rsplit_once('@') {
            Some((f, v)) => (f, v.parse().unwrap_or(velocity)),
            None => (spec.as_str(), velocity),
        };
        let path = Path::new(file);
        let audio = match ichos::io::read_file(path) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("{file}: {e}");
                exit(1);
            }
        };
        let mono = to_mono(&audio.channels);
        match analyse_note(&mono, audio.sample_rate, key_from_name(path), v, &base) {
            Ok(fit) => {
                println!("{file}: {}", report(&fit, &base));
                fits.push(fit);
            }
            // one unusable note shouldn't sink the rest
            Err(e) => eprintln!("{file}: skipped: {e}"),
        }
    }
    if fits.is_empty() {
        eprintln!("no note could be used");
        exit(1);
    }
    let name = name.unwrap_or_else(|| {
        out.file_stem().map_or("My Piano".into(), |s| {
            s.to_string_lossy().replace(['-', '_'], " ")
        })
    });
    println!("fitting (this plays each note through the model a few times)…");
    let piano = fit_model(&base, &name, &fits);
    println!("{}", model_report(&piano, &base));
    if let Err(e) = std::fs::write(&out, piano.to_text()) {
        eprintln!("{}: {e}", out.display());
        exit(1);
    }
    println!(
        "wrote {} — choose \"From Recording\" in Ichos Piano and load it",
        out.display()
    );
}
