//! What makes one piano sound different from another: the numbers the engine
//! plays from.
//!
//! Every built-in piano is a [`PianoModel`]. So is a piano fitted to a
//! recording by `piano-analyze`, which also carries a timbre correction and the
//! recorded hammer knock. Models are saved as small `.ichospiano` text files.

use std::fmt::Write as _;
use std::sync::Arc;

/// The lowest and highest keys of an 88-key piano (A0, C8).
pub const LOWEST_KEY: f32 = 21.0;
pub const HIGHEST_KEY: f32 = 108.0;

/// Natural log of 1000: decay rate (1/s) × T60 (s) for a fall of 60 dB.
pub const LN_1000: f32 = 6.907_755;

/// The soundboard and case, as a recipe for a stereo impulse response.
#[derive(Debug, Clone, PartialEq)]
pub struct BodySpec {
    /// Seed for the mode layout, so each piano's body is its own.
    pub seed: f32,
    /// The lowest soundboard mode (Hz); the board radiates little below it.
    pub low_hz: f32,
    /// Centre of the broad mid-range resonance (Hz) and its height (dB).
    pub peak_hz: f32,
    pub peak_db: f32,
    /// Where the response starts to roll off (Hz).
    pub high_hz: f32,
    /// Number of soundboard modes.
    pub modes: f32,
    /// T60 of the modes around 100 Hz (s); higher modes die faster.
    pub decay_s: f32,
    /// Length of the response (s).
    pub length_s: f32,
    /// 0 = the same on both sides, 1 = left and right fully different.
    pub width: f32,
}

/// One piano.
#[derive(Debug, Clone, PartialEq)]
pub struct PianoModel {
    pub name: String,

    // ---- strings ----
    /// log10 of the inharmonicity coefficient B at A0, at its minimum (see
    /// `inharmonicity_min_key`) and at C8.
    pub inharmonicity: [f32; 3],
    pub inharmonicity_min_key: f32,
    /// Aftersound T60 of middle C's fundamental (s).
    pub sustain: f32,
    /// T60 doubles every this many octaves down from middle C…
    pub sustain_bass_octaves: f32,
    /// …and halves every this many octaves up.
    pub sustain_treble_octaves: f32,
    /// Extra decay rate per kHz² of partial frequency (1/s): the strings and
    /// bridge lose highs faster than lows.
    pub hf_loss: f32,
    /// T60 of the prompt sound as a fraction of the aftersound's: piano notes
    /// fall quickly at first, then ring on more quietly.
    pub prompt_ratio: f32,
    /// The aftersound's share of each partial's amplitude.
    pub aftersound: f32,
    /// How far the 2–3 strings of a note are from each other (cents).
    pub unison_cents: f32,
    /// Keys below this have one string, keys from `triple_strings_from` three,
    /// keys between two.
    pub single_strings_below: f32,
    pub triple_strings_from: f32,
    /// Octave stretch (1 = a typical tuner's stretch for this size of piano).
    pub stretch: f32,
    /// The soundboard radiates poorly below this (Hz).
    pub radiation_hz: f32,

    // ---- hammers ----
    /// Where the hammer hits the string, as a fraction of its length.
    pub strike: f32,
    /// The hammer's spectral corner at middle C for the softest and hardest
    /// blows (Hz): felt hardens as it's compressed.
    pub hammer_soft_hz: f32,
    pub hammer_hard_hz: f32,
    /// Roll-off above the corner, in units of 6 dB/octave.
    pub hammer_slope: f32,
    /// Partials fall as 1/n^rolloff before the hammer's corner.
    pub rolloff: f32,
    /// Hammer–string contact at mezzo-forte, middle C (ms).
    pub contact_ms: f32,
    /// Level difference between the softest and hardest blows (dB).
    pub dynamic_db: f32,

    // ---- mechanics ----
    /// T60 of A0 once its damper falls (s); higher notes are damped faster.
    pub damper_s: f32,
    /// Keys from this one up have no dampers.
    pub undamped_from: f32,
    /// Hammer and action knock, release thud and pedal noise levels.
    pub knock: f32,
    pub release_noise: f32,
    pub pedal_noise: f32,
    /// Sympathetic resonance of the undamped strings with the pedal down.
    pub resonance: f32,
    /// T60 of that resonance (s).
    pub resonance_s: f32,

    // ---- sound ----
    /// Strings heard straight from the strings, and through the soundboard.
    pub direct_mix: f32,
    pub body_mix: f32,
    /// Stereo spread of the keyboard, bass left (0..1).
    pub key_spread: f32,
    pub level_db: f32,
    pub body: BodySpec,

    // ---- from a recording (piano-analyze) ----
    /// Timbre correction (Hz, dB), linear in log-frequency between points.
    pub timbre: Vec<(f32, f32)>,
    /// Timbre corrections measured at particular keys: (key, curve). Keys
    /// between them blend the nearest two; this overrides `timbre`.
    pub timbre_by_key: Vec<(f32, Vec<(f32, f32)>)>,
    /// The recorded knock (hammer, action and case, without the strings), at
    /// its own sample rate, played at the start of each note.
    pub knock_sample: Option<Arc<KnockSample>>,
}

/// A recorded knock, and the key and velocity it was recorded at.
#[derive(Debug, Clone, PartialEq)]
pub struct KnockSample {
    pub sample_rate: u32,
    pub key: f32,
    pub samples: Vec<f32>,
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// A (Hz, dB) curve at `hz`, linear in log-frequency between points.
fn curve_db(t: &[(f32, f32)], hz: f32) -> f32 {
    match t.len() {
        0 => 0.0,
        1 => t[0].1,
        _ => {
            if hz <= t[0].0 {
                return t[0].1;
            }
            for w in t.windows(2) {
                let ((f0, d0), (f1, d1)) = (w[0], w[1]);
                if hz <= f1 {
                    let x = (hz / f0).ln() / (f1 / f0).ln();
                    return lerp(d0, d1, x.clamp(0.0, 1.0));
                }
            }
            t[t.len() - 1].1
        }
    }
}

fn curve_text(curve: &[(f32, f32)]) -> String {
    curve
        .iter()
        .map(|(hz, db)| format!("{hz:.1}:{db:.2}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_curve(text: &str) -> Option<Vec<(f32, f32)>> {
    text.split_whitespace()
        .map(|pair| {
            let (hz, db) = pair.split_once(':')?;
            Some((hz.parse().ok()?, db.parse().ok()?))
        })
        .collect()
}

impl PianoModel {
    /// The inharmonicity coefficient B of `key` (MIDI note number).
    pub fn inharmonicity(&self, key: f32) -> f32 {
        let [lo, min, hi] = self.inharmonicity;
        let m = self.inharmonicity_min_key;
        let log_b = if key <= m {
            lerp(
                lo,
                min,
                ((key - LOWEST_KEY) / (m - LOWEST_KEY)).clamp(0.0, 1.0),
            )
        } else {
            // B rises faster towards the top: short, stiff strings
            let t = ((key - m) / (HIGHEST_KEY - m)).clamp(0.0, 1.2);
            lerp(min, hi, t.powf(1.3))
        };
        10f32.powf(log_b)
    }

    /// How far a tuner would stretch `key` from equal temperament (cents).
    /// Follows the Railsback curve: flat in the bass, sharp in the treble.
    pub fn stretch_cents(&self, key: f32) -> f32 {
        let octaves = (key - 69.0) / 12.0;
        let cents = if octaves < 0.0 {
            -2.0 * octaves * octaves
        } else {
            2.5 * octaves * octaves
        };
        cents * self.stretch
    }

    /// Aftersound T60 of the fundamental of `key` (s).
    pub fn sustain_t60(&self, key: f32) -> f32 {
        let octaves = (key - 60.0) / 12.0;
        if octaves < 0.0 {
            self.sustain * (-octaves / self.sustain_bass_octaves).exp2()
        } else {
            self.sustain * (-octaves / self.sustain_treble_octaves).exp2()
        }
    }

    /// Strings per note.
    pub fn strings(&self, key: f32) -> usize {
        if key < self.single_strings_below {
            1
        } else if key < self.triple_strings_from {
            2
        } else {
            3
        }
    }

    /// T60 of `key`'s fundamental once its damper is down (s).
    pub fn damper_t60(&self, key: f32) -> f32 {
        let octaves = (key - LOWEST_KEY).max(0.0) / 12.0;
        (self.damper_s * (-0.6 * octaves).exp2()).max(0.035)
    }

    /// The hammer's spectral corner for `key` at `velocity` (0..1) (Hz).
    pub fn hammer_hz(&self, key: f32, velocity: f32) -> f32 {
        let v = velocity.clamp(0.0, 1.0);
        let at_c4 = self.hammer_soft_hz * (self.hammer_hard_hz / self.hammer_soft_hz).powf(v);
        // treble hammers are smaller and harder
        at_c4 * ((key - 60.0) / 12.0 * 0.3).exp2()
    }

    /// Hammer contact time for `key` at `velocity` (s): longer for soft blows
    /// and heavy bass hammers. Sets how sharp the attack is.
    pub fn contact_s(&self, key: f32, velocity: f32) -> f32 {
        let v = velocity.clamp(0.0, 1.0);
        let key_scale = (-(key - 60.0) / 12.0 * 0.25).exp2();
        self.contact_ms * 1e-3 * (1.6 - 0.9 * v) * key_scale
    }

    /// The timbre correction at `hz` (dB), ignoring the key.
    pub fn timbre_db(&self, hz: f32) -> f32 {
        curve_db(&self.timbre, hz)
    }

    /// The timbre correction for `key` at `hz` (dB).
    pub fn timbre_at(&self, key: f32, hz: f32) -> f32 {
        let t = &self.timbre_by_key;
        if t.is_empty() {
            return self.timbre_db(hz);
        }
        if key <= t[0].0 {
            return curve_db(&t[0].1, hz);
        }
        for w in t.windows(2) {
            if key <= w[1].0 {
                let x = (key - w[0].0) / (w[1].0 - w[0].0).max(1e-3);
                return lerp(curve_db(&w[0].1, hz), curve_db(&w[1].1, hz), x);
            }
        }
        curve_db(&t[t.len() - 1].1, hz)
    }
}

// ------------------------------------------------------------------ pianos

/// A nine-foot concert grand: deep, long-sustaining, even.
pub fn concert_grand() -> PianoModel {
    PianoModel {
        name: "Concert Grand".into(),
        inharmonicity: [-3.75, -4.15, -1.75],
        inharmonicity_min_key: 40.0,
        sustain: 20.0,
        sustain_bass_octaves: 3.0,
        sustain_treble_octaves: 1.45,
        hf_loss: 0.42,
        prompt_ratio: 0.14,
        aftersound: 0.2,
        unison_cents: 0.7,
        single_strings_below: 29.0,
        triple_strings_from: 45.0,
        stretch: 1.0,
        radiation_hz: 75.0,
        strike: 0.118,
        hammer_soft_hz: 420.0,
        hammer_hard_hz: 4500.0,
        hammer_slope: 2.0,
        rolloff: 0.75,
        contact_ms: 2.2,
        dynamic_db: 38.0,
        damper_s: 0.55,
        undamped_from: 89.0,
        knock: 0.8,
        release_noise: 0.5,
        pedal_noise: 0.5,
        resonance: 0.9,
        resonance_s: 5.0,
        direct_mix: 0.55,
        body_mix: 0.85,
        key_spread: 0.55,
        level_db: 0.0,
        body: BodySpec {
            seed: 9.0,
            low_hz: 55.0,
            peak_hz: 260.0,
            peak_db: 3.0,
            high_hz: 3200.0,
            modes: 520.0,
            decay_s: 0.32,
            length_s: 0.42,
            width: 0.75,
        },
        timbre: Vec::new(),
        timbre_by_key: Vec::new(),
        knock_sample: None,
    }
}

/// A seven-foot studio grand voiced bright, to cut through a mix.
pub fn studio_grand() -> PianoModel {
    PianoModel {
        name: "Studio Grand".into(),
        inharmonicity: [-3.65, -4.05, -1.7],
        sustain: 16.0,
        sustain_treble_octaves: 1.4,
        hf_loss: 0.3,
        prompt_ratio: 0.16,
        aftersound: 0.18,
        unison_cents: 0.6,
        strike: 0.11,
        hammer_soft_hz: 650.0,
        hammer_hard_hz: 7000.0,
        hammer_slope: 1.7,
        rolloff: 0.65,
        contact_ms: 1.7,
        dynamic_db: 34.0,
        knock: 0.9,
        direct_mix: 0.7,
        body_mix: 0.7,
        key_spread: 0.7,
        level_db: 1.5,
        body: BodySpec {
            seed: 23.0,
            low_hz: 62.0,
            peak_hz: 420.0,
            peak_db: 2.0,
            high_hz: 4500.0,
            modes: 480.0,
            decay_s: 0.26,
            length_s: 0.36,
            width: 0.8,
        },
        ..concert_grand()
    }
}

/// A warm, dark European grand with a rich, extended bass.
pub fn vienna_grand() -> PianoModel {
    PianoModel {
        name: "Vienna Grand".into(),
        inharmonicity: [-3.85, -4.2, -1.8],
        sustain: 23.0,
        sustain_bass_octaves: 2.6,
        sustain_treble_octaves: 1.5,
        hf_loss: 0.55,
        prompt_ratio: 0.12,
        aftersound: 0.24,
        unison_cents: 0.8,
        strike: 0.125,
        hammer_soft_hz: 330.0,
        hammer_hard_hz: 3300.0,
        hammer_slope: 2.3,
        rolloff: 0.8,
        contact_ms: 2.6,
        dynamic_db: 40.0,
        knock: 0.6,
        resonance: 1.1,
        resonance_s: 6.0,
        direct_mix: 0.45,
        body_mix: 0.95,
        radiation_hz: 65.0,
        level_db: -0.8,
        body: BodySpec {
            seed: 41.0,
            low_hz: 48.0,
            peak_hz: 210.0,
            peak_db: 4.0,
            high_hz: 2600.0,
            modes: 560.0,
            decay_s: 0.38,
            length_s: 0.48,
            width: 0.7,
        },
        ..concert_grand()
    }
}

/// A tall upright: shorter, stiffer strings, a boxier case, more action noise.
pub fn upright() -> PianoModel {
    PianoModel {
        name: "Upright".into(),
        inharmonicity: [-3.1, -3.75, -1.55],
        inharmonicity_min_key: 44.0,
        sustain: 11.0,
        sustain_bass_octaves: 3.2,
        sustain_treble_octaves: 1.3,
        hf_loss: 0.65,
        prompt_ratio: 0.17,
        aftersound: 0.16,
        unison_cents: 1.0,
        single_strings_below: 26.0,
        triple_strings_from: 48.0,
        stretch: 1.35,
        radiation_hz: 120.0,
        strike: 0.13,
        hammer_soft_hz: 480.0,
        hammer_hard_hz: 5000.0,
        hammer_slope: 1.9,
        rolloff: 0.72,
        contact_ms: 2.0,
        dynamic_db: 32.0,
        damper_s: 0.4,
        undamped_from: 87.0,
        knock: 1.4,
        release_noise: 0.9,
        pedal_noise: 0.9,
        resonance: 0.7,
        resonance_s: 3.0,
        direct_mix: 0.35,
        body_mix: 1.0,
        key_spread: 0.4,
        level_db: 0.5,
        body: BodySpec {
            seed: 77.0,
            low_hz: 85.0,
            peak_hz: 380.0,
            peak_db: 6.0,
            high_hz: 2800.0,
            modes: 400.0,
            decay_s: 0.22,
            length_s: 0.3,
            width: 0.55,
        },
        ..concert_grand()
    }
}

/// An upright with a felt strip between hammers and strings: soft, close and
/// intimate, with the mechanism clearly heard.
pub fn felt_piano() -> PianoModel {
    PianoModel {
        name: "Felt Piano".into(),
        sustain: 9.0,
        hf_loss: 1.1,
        prompt_ratio: 0.2,
        aftersound: 0.22,
        hammer_soft_hz: 180.0,
        hammer_hard_hz: 1300.0,
        hammer_slope: 2.6,
        rolloff: 0.9,
        contact_ms: 4.5,
        dynamic_db: 26.0,
        knock: 2.2,
        release_noise: 1.6,
        pedal_noise: 1.5,
        resonance: 0.8,
        direct_mix: 0.75,
        body_mix: 0.8,
        key_spread: 0.65,
        level_db: -4.0,
        body: BodySpec {
            seed: 101.0,
            peak_hz: 320.0,
            peak_db: 5.0,
            high_hz: 2400.0,
            decay_s: 0.2,
            ..upright().body
        },
        ..upright()
    }
}

/// An old upright whose unison strings have drifted apart.
pub fn honky_tonk() -> PianoModel {
    PianoModel {
        level_db: 4.0,
        name: "Honky-Tonk".into(),
        unison_cents: 11.0,
        stretch: 1.6,
        hammer_soft_hz: 620.0,
        hammer_hard_hz: 6500.0,
        hammer_slope: 1.6,
        sustain: 8.0,
        knock: 1.6,
        body: BodySpec {
            seed: 131.0,
            peak_hz: 520.0,
            peak_db: 7.0,
            ..upright().body
        },
        ..upright()
    }
}

/// The built-in pianos, in [`crate::Piano`] order.
pub fn built_in() -> Vec<PianoModel> {
    vec![
        concert_grand(),
        studio_grand(),
        vienna_grand(),
        upright(),
        felt_piano(),
        honky_tonk(),
    ]
}

// ----------------------------------------------------------------- files

const MAGIC: &str = "ichos-piano 1";

impl PianoModel {
    /// Every number, by name, for saving and loading.
    fn fields_mut(&mut self) -> Vec<(&'static str, &mut f32)> {
        let [b0, b1, b2] = &mut self.inharmonicity;
        let body = &mut self.body;
        vec![
            ("inharmonicity_a0", b0),
            ("inharmonicity_min", b1),
            ("inharmonicity_c8", b2),
            ("inharmonicity_min_key", &mut self.inharmonicity_min_key),
            ("sustain", &mut self.sustain),
            ("sustain_bass_octaves", &mut self.sustain_bass_octaves),
            ("sustain_treble_octaves", &mut self.sustain_treble_octaves),
            ("hf_loss", &mut self.hf_loss),
            ("prompt_ratio", &mut self.prompt_ratio),
            ("aftersound", &mut self.aftersound),
            ("unison_cents", &mut self.unison_cents),
            ("single_strings_below", &mut self.single_strings_below),
            ("triple_strings_from", &mut self.triple_strings_from),
            ("stretch", &mut self.stretch),
            ("radiation_hz", &mut self.radiation_hz),
            ("strike", &mut self.strike),
            ("hammer_soft_hz", &mut self.hammer_soft_hz),
            ("hammer_hard_hz", &mut self.hammer_hard_hz),
            ("hammer_slope", &mut self.hammer_slope),
            ("rolloff", &mut self.rolloff),
            ("contact_ms", &mut self.contact_ms),
            ("dynamic_db", &mut self.dynamic_db),
            ("damper_s", &mut self.damper_s),
            ("undamped_from", &mut self.undamped_from),
            ("knock", &mut self.knock),
            ("release_noise", &mut self.release_noise),
            ("pedal_noise", &mut self.pedal_noise),
            ("resonance", &mut self.resonance),
            ("resonance_s", &mut self.resonance_s),
            ("direct_mix", &mut self.direct_mix),
            ("body_mix", &mut self.body_mix),
            ("key_spread", &mut self.key_spread),
            ("level_db", &mut self.level_db),
            ("body_seed", &mut body.seed),
            ("body_low_hz", &mut body.low_hz),
            ("body_peak_hz", &mut body.peak_hz),
            ("body_peak_db", &mut body.peak_db),
            ("body_high_hz", &mut body.high_hz),
            ("body_modes", &mut body.modes),
            ("body_decay_s", &mut body.decay_s),
            ("body_length_s", &mut body.length_s),
            ("body_width", &mut body.width),
        ]
    }

    /// The model as an `.ichospiano` file.
    pub fn to_text(&self) -> String {
        let mut copy = self.clone();
        let mut out = format!("{MAGIC}\nname = {}\n", self.name.replace('\n', " "));
        for (name, value) in copy.fields_mut() {
            let _ = writeln!(out, "{name} = {}", *value);
        }
        if !self.timbre.is_empty() {
            let _ = writeln!(out, "timbre = {}", curve_text(&self.timbre));
        }
        for (key, curve) in &self.timbre_by_key {
            let _ = writeln!(out, "timbre_at = {key} | {}", curve_text(curve));
        }
        if let Some(k) = &self.knock_sample {
            let _ = writeln!(out, "knock_rate = {}", k.sample_rate);
            let _ = writeln!(out, "knock_key = {}", k.key);
            out.push_str("knock_samples =");
            for s in &k.samples {
                let _ = write!(out, " {s:.6}");
            }
            out.push('\n');
        }
        out
    }

    /// Reads an `.ichospiano` file. Numbers it doesn't mention keep the
    /// concert grand's values, so older files still load.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next().map(str::trim) != Some(MAGIC) {
            return Err("not an Ichos piano file".into());
        }
        let mut model = concert_grand();
        model.name = "Custom Piano".into();
        let (mut knock_rate, mut knock_key, mut knock) = (0u32, 60.0f32, Vec::new());
        for (number, line) in lines.enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(format!("line {}: expected `name = value`", number + 2));
            };
            let (key, value) = (key.trim(), value.trim());
            let bad = |what: &str| format!("line {}: bad {what}", number + 2);
            match key {
                "name" => model.name = value.to_string(),
                "timbre" => model.timbre = parse_curve(value).ok_or_else(|| bad("timbre"))?,
                "timbre_at" => {
                    let (k, curve) = value.split_once('|').ok_or_else(|| bad("timbre_at"))?;
                    let k: f32 = k.trim().parse().map_err(|_| bad("timbre_at"))?;
                    let curve = parse_curve(curve).ok_or_else(|| bad("timbre_at"))?;
                    model.timbre_by_key.push((k, curve));
                    model.timbre_by_key.sort_by(|a, b| a.0.total_cmp(&b.0));
                }
                "knock_rate" => knock_rate = value.parse().map_err(|_| bad("knock_rate"))?,
                "knock_key" => knock_key = value.parse().map_err(|_| bad("knock_key"))?,
                "knock_samples" => {
                    knock = value
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .map_err(|_| bad("knock_samples"))?;
                }
                _ => {
                    let parsed: f32 = value.parse().map_err(|_| bad(key))?;
                    if !parsed.is_finite() {
                        return Err(bad(key));
                    }
                    // unknown names come from newer versions: skip them
                    if let Some((_, slot)) = model
                        .fields_mut()
                        .into_iter()
                        .find(|(name, _)| *name == key)
                    {
                        *slot = parsed;
                    }
                }
            }
        }
        if knock_rate > 0 && !knock.is_empty() {
            model.knock_sample = Some(Arc::new(KnockSample {
                sample_rate: knock_rate,
                key: knock_key,
                samples: knock,
            }));
        }
        model.validate()?;
        Ok(model)
    }

    /// Checks the numbers can be played.
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("sustain", self.sustain),
            ("sustain_bass_octaves", self.sustain_bass_octaves),
            ("sustain_treble_octaves", self.sustain_treble_octaves),
            ("prompt_ratio", self.prompt_ratio),
            ("hammer_soft_hz", self.hammer_soft_hz),
            ("hammer_hard_hz", self.hammer_hard_hz),
            ("contact_ms", self.contact_ms),
            ("damper_s", self.damper_s),
            ("body_low_hz", self.body.low_hz),
            ("body_high_hz", self.body.high_hz),
            ("body_decay_s", self.body.decay_s),
            ("body_length_s", self.body.length_s),
            ("body_peak_hz", self.body.peak_hz),
            ("resonance_s", self.resonance_s),
        ];
        for (name, v) in positive {
            if v.is_nan() || v <= 0.0 {
                return Err(format!("{name} must be above zero"));
            }
        }
        if !(0.02..=0.5).contains(&self.strike) {
            return Err("strike must be between 0.02 and 0.5".into());
        }
        if !(0.0..=1.0).contains(&self.aftersound) {
            return Err("aftersound must be between 0 and 1".into());
        }
        if self.body.length_s > 3.0 || self.body.modes > 4000.0 {
            return Err("the body is too large".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_round_trip() {
        let mut m = vienna_grand();
        m.timbre = vec![(100.0, 1.5), (1000.0, -2.25)];
        m.timbre_by_key = vec![(36.0, vec![(100.0, 3.0)]), (84.0, vec![(100.0, -3.0)])];
        m.knock_sample = Some(Arc::new(KnockSample {
            sample_rate: 44_100,
            key: 60.0,
            samples: vec![0.5, -0.25, 0.125],
        }));
        let back = PianoModel::parse(&m.to_text()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn every_built_in_is_valid() {
        for m in built_in() {
            m.validate().unwrap();
        }
    }

    #[test]
    fn piano_physics_go_the_right_way() {
        let m = concert_grand();
        assert!(m.inharmonicity(108.0) > 10.0 * m.inharmonicity(40.0));
        assert!(m.inharmonicity(21.0) > m.inharmonicity(40.0));
        assert!(m.stretch_cents(21.0) < -20.0 && m.stretch_cents(108.0) > 20.0);
        assert!(m.sustain_t60(36.0) > m.sustain_t60(60.0));
        assert!(m.sustain_t60(96.0) < m.sustain_t60(60.0) / 3.0);
        assert!(m.hammer_hz(60.0, 1.0) > 4.0 * m.hammer_hz(60.0, 0.0));
        assert_eq!(
            (m.strings(21.0), m.strings(35.0), m.strings(60.0)),
            (1, 2, 3)
        );
        assert!(upright().inharmonicity(30.0) > m.inharmonicity(30.0));
    }

    #[test]
    fn timbre_interpolates_in_log_frequency() {
        let mut m = concert_grand();
        m.timbre = vec![(100.0, 0.0), (400.0, 6.0)];
        assert!((m.timbre_db(200.0) - 3.0).abs() < 1e-4);
        assert_eq!(m.timbre_db(50.0), 0.0);
        assert_eq!(m.timbre_db(1000.0), 6.0);
        m.timbre_by_key = vec![(36.0, vec![(100.0, 4.0)]), (60.0, vec![(100.0, 0.0)])];
        assert!((m.timbre_at(48.0, 100.0) - 2.0).abs() < 1e-4);
        assert_eq!(m.timbre_at(20.0, 100.0), 4.0);
    }
}
