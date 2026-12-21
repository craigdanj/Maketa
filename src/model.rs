//! What makes one piano sound different from another: the physical
//! description the engine plays from.
//!
//! A piano is its strings (length, mass and tension across the keyboard,
//! stiffness, unison tuning), its hammers (mass, felt stiffness and how it
//! hardens, where they strike), its soundboard (modes, mass, damping), its
//! dampers and its mechanism. Each built-in piano is a [`PianoModel`]; so is
//! one fitted to recordings by `piano-analyze`, which adds a timbre
//! correction per key and the recorded knock. Models are saved as small
//! `.ichospiano` text files.

use std::fmt::Write as _;
use std::sync::Arc;

/// The lowest and highest keys of an 88-key piano (A0, C8).
pub const LOWEST_KEY: f32 = 21.0;
pub const HIGHEST_KEY: f32 = 108.0;

/// Natural log of 1000: decay rate (1/s) × T60 (s) for a fall of 60 dB.
pub const LN_1000: f32 = 6.907_755;

/// The soundboard.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardSpec {
    /// Seed for the mode layout, so each piano's board is its own.
    pub seed: f32,
    /// Number of modes up to 14 kHz.
    pub modes: f32,
    /// The lowest mode (Hz).
    pub low_hz: f32,
    /// Total board mass (kg); modes have a fraction of it each.
    pub mass: f32,
    /// Typical quality factor of the modes around 200 Hz.
    pub q: f32,
    /// How quickly mode shapes vary along the bridge (bigger board: more).
    pub size: f32,
    /// Admittance at high frequencies (s/kg).
    pub high_admittance: f32,
    /// The board radiates poorly below this (Hz).
    pub radiation_hz: f32,
}

/// One piano.
#[derive(Debug, Clone, PartialEq)]
pub struct PianoModel {
    pub name: String,

    // ---- strings ----
    /// Speaking length of middle C (m), and how it changes per octave
    /// (lengths ∝ 2^(−octaves × exponent)).
    pub length_c4: f32,
    pub length_bass_exp: f32,
    pub length_treble_exp: f32,
    /// Mass per metre of middle C's wire (g/m).
    pub mu_c4: f32,
    /// Keys below this are wound, getting heavier by `wound_exp` per octave.
    pub wound_below: f32,
    pub wound_exp: f32,
    /// log10 of the inharmonicity coefficient B at A0, at its minimum (at
    /// `inharmonicity_min_key`) and at C8.
    pub inharmonicity: [f32; 3],
    pub inharmonicity_min_key: f32,
    /// T60 of middle C's fundamental from the string's own losses alone
    /// (the bridge adds more) (s), and how that changes down and up the
    /// keyboard (doubling every so many octaves down, halving up).
    pub sustain: f32,
    pub sustain_bass_octaves: f32,
    pub sustain_treble_octaves: f32,
    /// Extra internal loss per kHz² of partial frequency (1/s), and how many
    /// times smaller it gets per octave below middle C: the bass's wound
    /// strings keep their upper partials ringing far longer.
    pub hf_loss: f32,
    pub hf_loss_bass: f32,
    /// Spread of a note's 2–3 strings (cents).
    pub unison_cents: f32,
    /// Keys below this have one string, from `triple_strings_from` three.
    pub single_strings_below: f32,
    pub triple_strings_from: f32,
    /// Octave stretch (1 = a typical tuner's stretch).
    pub stretch: f32,
    /// How strongly strings and soundboard couple (scales the bridge's pull),
    /// and how many times stronger per octave below middle C it gets for
    /// the low partials (below a few hundred Hz): the bass bridge drives the
    /// board's large low modes, so bass notes hand over their first energy
    /// faster while their upper partials ring on.
    pub coupling: f32,
    pub coupling_bass: f32,
    /// How much of a blow goes into the strings' sideways motion, which
    /// barely moves the bridge and so rings for a long time.
    pub polarization: f32,
    /// How much the strings' stretching (longitudinal force) reaches the
    /// bridge: the metallic edge of loud bass notes.
    pub longitudinal: f32,

    // ---- hammers ----
    /// Where the hammer strikes, as a fraction of the string length.
    pub strike: f32,
    /// Middle C's hammer mass (g).
    pub hammer_mass_c4: f32,
    /// Middle C's felt stiffness K (in N/mᵖ, with p = 2.5) and how log10 of
    /// the force for a 1 mm squeeze changes per octave below and above.
    pub hammer_k_c4: f32,
    pub hammer_k_slope_bass: f32,
    pub hammer_k_slope_treble: f32,
    /// How fast the felt's exponent p changes per octave below and above
    /// middle C (2.5 there). A higher p makes loud blows brighten more.
    pub hammer_p_slope: f32,
    pub hammer_p_slope_treble: f32,
    /// Felt hysteresis (s).
    pub hammer_hysteresis: f32,
    /// How the felt's own give smooths the blow the strings feel: the
    /// corner (Hz) of a gentle low-pass at C6, an octave higher for each
    /// octave away from it (0 for none). Without it treble notes buzz with upper
    /// partials real ones don't have.
    pub felt_hz: f32,
    /// Voicing: multiplies every hammer's stiffness.
    pub hammer_hardness: f32,
    /// Hammer speeds of the softest and hardest blows (m/s).
    pub speed_min: f32,
    pub speed_max: f32,

    // ---- mechanics ----
    /// T60 of A0 once its damper is down (s); higher notes damp faster.
    pub damper_s: f32,
    /// Keys from this one up have no dampers.
    pub undamped_from: f32,
    pub knock: f32,
    pub release_noise: f32,
    pub pedal_noise: f32,
    /// Level of the other strings ringing in sympathy.
    pub resonance: f32,
    /// How freely the duplex (the short, undamped lengths of treble wire
    /// beyond the bridge) rings along in the treble (from C4 up) and below
    /// it, where it's usually partly muted with cloth, and the lowest key
    /// that has one.
    pub duplex: f32,
    pub duplex_tenor: f32,
    pub duplex_from: f32,

    // ---- sound ----
    /// Stereo spread of the keyboard across the board (0..1).
    pub key_spread: f32,
    pub level_db: f32,
    pub board: BoardSpec,

    // ---- from recordings (piano-analyze) ----
    /// Timbre correction (Hz, dB) for every key.
    pub timbre: Vec<(f32, f32)>,
    /// Timbre corrections measured at particular keys: (key, curve). Keys
    /// between them blend the nearest two; this overrides `timbre`.
    pub timbre_by_key: Vec<(f32, Vec<(f32, f32)>)>,
    /// The recorded knock (hammer, action and case, without the strings).
    pub knock_sample: Option<Arc<KnockSample>>,
}

/// A recorded knock and the key it was recorded at.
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

    /// How far a tuner would stretch `key` from equal temperament (cents):
    /// the Railsback curve, flat in the bass, sharp in the treble.
    pub fn stretch_cents(&self, key: f32) -> f32 {
        let octaves = (key - 69.0) / 12.0;
        let cents = if octaves < 0.0 {
            -2.0 * octaves * octaves
        } else {
            2.5 * octaves * octaves
        };
        cents * self.stretch
    }

    /// T60 of `key`'s fundamental from the string's own losses (s).
    pub fn sustain_t60(&self, key: f32) -> f32 {
        let octaves = (key - 60.0) / 12.0;
        if octaves < 0.0 {
            self.sustain * (-octaves / self.sustain_bass_octaves).exp2()
        } else {
            self.sustain * (-octaves / self.sustain_treble_octaves).exp2()
        }
    }

    /// Extra internal loss per kHz² at `key`.
    pub fn hf_loss_at(&self, key: f32) -> f32 {
        let octaves = ((60.0 - key) / 12.0).max(0.0);
        self.hf_loss * (-octaves * self.hf_loss_bass).exp2()
    }

    /// The felt low-pass corner for `key` (Hz; 0 for none).
    pub fn felt_hz_at(&self, key: f32) -> f32 {
        if self.felt_hz <= 0.0 {
            return 0.0;
        }
        // above C6 it rises with the pitch again: the top notes' few
        // partials would otherwise lose their fundamental too
        self.felt_hz * ((84.0 - key).abs() / 12.0).exp2()
    }

    /// How freely `key`'s duplex rings (0 for none).
    pub fn duplex_at(&self, key: f32) -> f32 {
        if key < self.duplex_from {
            0.0
        } else if key < DUPLEX_TREBLE {
            self.duplex_tenor
        } else {
            self.duplex
        }
    }

    /// String–soundboard coupling at `key` for a partial at `hz`.
    pub fn coupling_at(&self, key: f32, hz: f32) -> f32 {
        let octaves = ((60.0 - key) / 12.0).max(0.0);
        let low = 1.0 / (1.0 + (hz / BASS_COUPLING_HZ).powi(2));
        self.coupling * (1.0 + ((octaves * self.coupling_bass).exp2() - 1.0) * low)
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

/// A nine-foot concert grand: long strings, a big board, even and deep.
pub fn concert_grand() -> PianoModel {
    PianoModel {
        name: "Concert Grand".into(),
        length_c4: 0.64,
        length_bass_exp: 0.5,
        length_treble_exp: 0.94,
        mu_c4: 6.3,
        wound_below: 42.0,
        wound_exp: 2.3,
        inharmonicity: [-3.75, -4.15, -1.75],
        inharmonicity_min_key: 40.0,
        sustain: 32.0,
        sustain_bass_octaves: 6.0,
        sustain_treble_octaves: 2.0,
        hf_loss: 0.06,
        hf_loss_bass: 1.0,
        unison_cents: 0.6,
        single_strings_below: 29.0,
        triple_strings_from: 45.0,
        stretch: 1.0,
        coupling: 1.6,
        // 0: with the sympathetic strings no longer leaking the bass's
        // fundamentals back, the bass's body falls away as fast as the
        // recordings' without any extra coupling
        coupling_bass: 0.0,
        polarization: 0.08,
        longitudinal: 1.0,
        strike: 0.118,
        hammer_mass_c4: 8.7,
        hammer_k_c4: 4.5e9,
        hammer_k_slope_bass: -0.05,
        hammer_k_slope_treble: -0.09,
        hammer_p_slope: 0.15,
        hammer_p_slope_treble: -0.15,
        hammer_hysteresis: 2.0e-4,
        felt_hz: 2500.0,
        hammer_hardness: 0.3,
        speed_min: 0.35,
        speed_max: 5.0,
        damper_s: 0.55,
        undamped_from: 89.0,
        knock: 0.8,
        release_noise: 0.5,
        pedal_noise: 0.5,
        resonance: 1.0,
        duplex: 1.0,
        duplex_tenor: 0.2,
        duplex_from: 46.0,
        key_spread: 0.55,
        level_db: 0.0,
        board: BoardSpec {
            seed: 9.0,
            modes: 1500.0,
            low_hz: 48.0,
            mass: 12.0,
            q: 35.0,
            size: 1.0,
            high_admittance: 6.0e-4,
            radiation_hz: 90.0,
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
        length_c4: 0.6,
        length_bass_exp: 0.47,
        inharmonicity: [-3.65, -4.05, -1.7],
        sustain: 26.0,
        hf_loss: 0.045,
        unison_cents: 0.5,
        strike: 0.112,
        hammer_hardness: 0.75,
        hammer_k_slope_bass: 0.01,
        hammer_k_slope_treble: -0.03,
        hammer_p_slope: 0.13,
        hammer_p_slope_treble: 0.0,
        knock: 0.9,
        key_spread: 0.7,
        level_db: -1.0,
        board: BoardSpec {
            seed: 23.0,
            modes: 1350.0,
            low_hz: 55.0,
            mass: 10.0,
            q: 30.0,
            size: 0.9,
            high_admittance: 7.0e-4,
            radiation_hz: 100.0,
        },
        ..concert_grand()
    }
}

/// A warm European grand: softer hammers, a large, rich-sounding board.
pub fn vienna_grand() -> PianoModel {
    PianoModel {
        name: "Vienna Grand".into(),
        length_c4: 0.66,
        length_bass_exp: 0.53,
        inharmonicity: [-3.85, -4.2, -1.8],
        sustain: 36.0,
        sustain_bass_octaves: 2.2,
        hf_loss: 0.08,
        unison_cents: 0.7,
        strike: 0.125,
        hammer_hardness: 0.18,
        hammer_hysteresis: 2.6e-4,
        knock: 0.6,
        resonance: 1.2,
        level_db: 0.5,
        board: BoardSpec {
            seed: 41.0,
            modes: 1600.0,
            low_hz: 42.0,
            mass: 13.5,
            q: 40.0,
            size: 1.1,
            high_admittance: 5.0e-4,
            radiation_hz: 80.0,
        },
        ..concert_grand()
    }
}

/// A tall upright: shorter, stiffer strings, a smaller board, more action noise.
pub fn upright() -> PianoModel {
    PianoModel {
        name: "Upright".into(),
        length_c4: 0.56,
        length_bass_exp: 0.42,
        mu_c4: 6.6,
        wound_below: 46.0,
        wound_exp: 2.6,
        inharmonicity: [-3.1, -3.75, -1.55],
        inharmonicity_min_key: 44.0,
        sustain: 20.0,
        sustain_bass_octaves: 2.8,
        sustain_treble_octaves: 1.8,
        hf_loss: 0.1,
        unison_cents: 1.0,
        single_strings_below: 26.0,
        triple_strings_from: 48.0,
        stretch: 1.35,
        coupling: 2.1,
        strike: 0.13,
        hammer_mass_c4: 7.0,
        hammer_hardness: 0.42,
        speed_max: 4.2,
        damper_s: 0.4,
        undamped_from: 87.0,
        knock: 1.4,
        release_noise: 0.9,
        pedal_noise: 0.9,
        resonance: 0.8,
        key_spread: 0.4,
        level_db: 0.5,
        board: BoardSpec {
            seed: 77.0,
            modes: 1100.0,
            low_hz: 75.0,
            mass: 7.0,
            q: 28.0,
            size: 0.8,
            high_admittance: 9.0e-4,
            radiation_hz: 130.0,
        },
        ..concert_grand()
    }
}

/// An upright with a felt strip between hammers and strings: soft, close,
/// intimate, the mechanism clearly heard.
pub fn felt_piano() -> PianoModel {
    PianoModel {
        name: "Felt Piano".into(),
        sustain: 14.0,
        hf_loss: 0.3,
        hammer_hardness: 0.03,
        hammer_hysteresis: 6.0e-4,
        hammer_mass_c4: 9.0,
        speed_max: 3.0,
        knock: 2.2,
        release_noise: 1.6,
        pedal_noise: 1.5,
        key_spread: 0.65,
        level_db: -3.0,
        board: BoardSpec {
            seed: 101.0,
            q: 24.0,
            ..upright().board
        },
        ..upright()
    }
}

/// An old upright whose unison strings have drifted apart.
pub fn honky_tonk() -> PianoModel {
    PianoModel {
        name: "Honky-Tonk".into(),
        unison_cents: 11.0,
        stretch: 1.6,
        hammer_hardness: 0.9,
        sustain: 14.0,
        knock: 1.6,
        level_db: 1.0,
        board: BoardSpec {
            seed: 131.0,
            q: 22.0,
            ..upright().board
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

/// Where the bass's extra coupling fades out (Hz).
const BASS_COUPLING_HZ: f32 = 400.0;

/// Where the treble's duplex (`PianoModel::duplex`) starts.
pub const DUPLEX_TREBLE: f32 = 64.0;

const MAGIC: &str = "ichos-piano 3";

impl PianoModel {
    /// Every number, by name, for saving and loading.
    fn fields_mut(&mut self) -> Vec<(&'static str, &mut f32)> {
        let [b0, b1, b2] = &mut self.inharmonicity;
        let board = &mut self.board;
        vec![
            ("length_c4", &mut self.length_c4),
            ("length_bass_exp", &mut self.length_bass_exp),
            ("length_treble_exp", &mut self.length_treble_exp),
            ("mu_c4", &mut self.mu_c4),
            ("wound_below", &mut self.wound_below),
            ("wound_exp", &mut self.wound_exp),
            ("inharmonicity_a0", b0),
            ("inharmonicity_min", b1),
            ("inharmonicity_c8", b2),
            ("inharmonicity_min_key", &mut self.inharmonicity_min_key),
            ("sustain", &mut self.sustain),
            ("sustain_bass_octaves", &mut self.sustain_bass_octaves),
            ("sustain_treble_octaves", &mut self.sustain_treble_octaves),
            ("hf_loss", &mut self.hf_loss),
            ("hf_loss_bass", &mut self.hf_loss_bass),
            ("unison_cents", &mut self.unison_cents),
            ("single_strings_below", &mut self.single_strings_below),
            ("triple_strings_from", &mut self.triple_strings_from),
            ("stretch", &mut self.stretch),
            ("coupling", &mut self.coupling),
            ("coupling_bass", &mut self.coupling_bass),
            ("polarization", &mut self.polarization),
            ("longitudinal", &mut self.longitudinal),
            ("strike", &mut self.strike),
            ("hammer_mass_c4", &mut self.hammer_mass_c4),
            ("hammer_k_c4", &mut self.hammer_k_c4),
            ("hammer_k_slope_bass", &mut self.hammer_k_slope_bass),
            ("hammer_k_slope_treble", &mut self.hammer_k_slope_treble),
            ("hammer_p_slope", &mut self.hammer_p_slope),
            ("hammer_p_slope_treble", &mut self.hammer_p_slope_treble),
            ("hammer_hysteresis", &mut self.hammer_hysteresis),
            ("felt_hz", &mut self.felt_hz),
            ("hammer_hardness", &mut self.hammer_hardness),
            ("speed_min", &mut self.speed_min),
            ("speed_max", &mut self.speed_max),
            ("damper_s", &mut self.damper_s),
            ("undamped_from", &mut self.undamped_from),
            ("knock", &mut self.knock),
            ("release_noise", &mut self.release_noise),
            ("pedal_noise", &mut self.pedal_noise),
            ("resonance", &mut self.resonance),
            ("duplex", &mut self.duplex),
            ("duplex_tenor", &mut self.duplex_tenor),
            ("duplex_from", &mut self.duplex_from),
            ("key_spread", &mut self.key_spread),
            ("level_db", &mut self.level_db),
            ("board_seed", &mut board.seed),
            ("board_modes", &mut board.modes),
            ("board_low_hz", &mut board.low_hz),
            ("board_mass", &mut board.mass),
            ("board_q", &mut board.q),
            ("board_size", &mut board.size),
            ("board_high_admittance", &mut board.high_admittance),
            ("board_radiation_hz", &mut board.radiation_hz),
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
    /// concert grand's values; files from the first engine (`ichos-piano 1`)
    /// keep what still applies: tuning, stiffness, strike, timbre and knock.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let older = match lines.next().map(str::trim) {
            Some(MAGIC) => false,
            Some("ichos-piano 1") | Some("ichos-piano 2") => true,
            _ => return Err("not an Ichos piano file".into()),
        };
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
                    // names from other versions are skipped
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
        if older {
            // these files predate the settings below: keep how they sounded
            model.hammer_p_slope_treble = model.hammer_p_slope;
            model.hammer_k_slope_bass -= 3.0 * model.hammer_p_slope;
            model.hammer_k_slope_treble -= 3.0 * model.hammer_p_slope;
            model.coupling_bass = 0.0;
            model.hf_loss_bass = 0.0;
            model.duplex = 0.0;
            model.duplex_tenor = 0.0;
            model.felt_hz = 0.0;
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
            ("length_c4", self.length_c4),
            ("mu_c4", self.mu_c4),
            ("sustain", self.sustain),
            ("sustain_bass_octaves", self.sustain_bass_octaves),
            ("sustain_treble_octaves", self.sustain_treble_octaves),
            ("hammer_mass_c4", self.hammer_mass_c4),
            ("hammer_k_c4", self.hammer_k_c4),
            ("hammer_hardness", self.hammer_hardness),
            ("speed_min", self.speed_min),
            ("speed_max", self.speed_max),
            ("damper_s", self.damper_s),
            ("board_low_hz", self.board.low_hz),
            ("board_mass", self.board.mass),
            ("board_q", self.board.q),
            ("board_radiation_hz", self.board.radiation_hz),
        ];
        for (name, v) in positive {
            if v.is_nan() || v <= 0.0 {
                return Err(format!("{name} must be above zero"));
            }
        }
        if !(0.02..=0.5).contains(&self.strike) {
            return Err("strike must be between 0.02 and 0.5".into());
        }
        if self.speed_max <= self.speed_min {
            return Err("speed_max must be above speed_min".into());
        }
        if self.board.modes > 4000.0 || self.board.modes < 8.0 {
            return Err("board_modes must be between 8 and 4000".into());
        }
        if !(0.0..=4.0).contains(&self.coupling) {
            return Err("coupling must be between 0 and 4".into());
        }
        if !(-1.0..=3.0).contains(&self.hf_loss_bass) {
            return Err("hf_loss_bass must be between -1 and 3".into());
        }
        if !(-1.0..=2.0).contains(&self.coupling_bass) {
            return Err("coupling_bass must be between -1 and 2".into());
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
    fn older_files_keep_their_hammers() {
        // version 2 tied the felt's stiffness to its exponent
        let old = "ichos-piano 2\nhammer_k_slope_bass = 0.4\nhammer_k_slope_treble = 0.36\nhammer_p_slope = 0.15\n";
        let m = PianoModel::parse(old).unwrap();
        assert_eq!(m.hammer_p_slope_treble, 0.15);
        assert!((m.hammer_k_slope_bass + 0.05).abs() < 1e-6);
        assert!((m.hammer_k_slope_treble + 0.09).abs() < 1e-6);
        assert_eq!(m.coupling_bass, 0.0);
        assert_eq!(m.hf_loss_bass, 0.0);
        assert_eq!(m.duplex, 0.0);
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
