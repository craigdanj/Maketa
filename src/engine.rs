//! One note: a bank of decaying oscillators, one for each partial of each
//! string, plus the hammer's knock and the damper's thud.
//!
//! Each partial of a struck string is two things at once. The strings start
//! moving together and push hard on the bridge, so that motion (the *prompt
//! sound*) is loud and dies quickly. Small differences between the 2–3
//! strings of a note soon put them out of step; their slower, quieter motion
//! (the *aftersound*) rings on. So every partial gets a prompt mode at the
//! strings' mean pitch and an aftersound mode per string at that string's own
//! pitch: the classic double decay, with the beating of real unisons.

use crate::model::{LN_1000, PianoModel};
use ichos::voices::{NoteState, Voice};
use std::f32::consts::{PI, TAU};

/// Most partials per string.
pub const MAX_PARTIALS: usize = 120;
/// Modes one strike adds: a prompt mode, then an aftersound mode per string.
pub const MODES_PER_STRIKE: usize = MAX_PARTIALS * 4;
const LANES: usize = 8;
/// Room for a fresh strike while the last one on the same key rings out.
const BLOCKS: usize = MODES_PER_STRIKE * 2 / LANES;
pub const MAX_MODES: usize = BLOCKS * LANES;
/// Most frames rendered in one go (the voice manager's control rate).
pub const MAX_CHUNK: usize = 64;
/// Modes below this amplitude are dropped (about −110 dBFS).
const SILENCE: f32 = 3e-6;
/// Samples between passes that drop silent modes.
const CULL_EVERY: u32 = 128;
/// Note level at full velocity before the model's and the user's gain.
const NOTE_LEVEL: f32 = 0.065;
/// Level of the synthetic knock and release noise against the notes.
const KNOCK_LEVEL: f32 = 0.05;
const RELEASE_LEVEL: f32 = 0.006;

/// A small, fast random generator (xorshift32).
#[derive(Debug, Clone, Copy)]
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        // mix the seed so nearby seeds give unrelated sequences
        let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
        x ^= x >> 16;
        Self(x.max(1))
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// `0.0..1.0`.
    #[inline]
    pub fn uniform(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// `-1.0..1.0`.
    #[inline]
    pub fn bipolar(&mut self) -> f32 {
        self.uniform() * 2.0 - 1.0
    }

    /// Roughly normal, mean 0, deviation 1 (sum of four uniforms).
    pub fn normal(&mut self) -> f32 {
        (self.uniform() + self.uniform() + self.uniform() + self.uniform() - 2.0) * 1.732
    }
}

/// Damped complex oscillators, eight to a block so the update vectorises.
/// Mode `i` is `(re, im)`, rotated and shrunk by `(c, s)` every sample;
/// the output is the sum of the `im` parts.
#[derive(Clone)]
struct Bank {
    re: Box<[[f32; LANES]]>,
    im: Box<[[f32; LANES]]>,
    c: Box<[[f32; LANES]]>,
    s: Box<[[f32; LANES]]>,
    len: usize,
}

impl std::fmt::Debug for Bank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bank").field("modes", &self.len).finish()
    }
}

impl Bank {
    fn new() -> Self {
        let zeros = || vec![[0.0f32; LANES]; BLOCKS].into_boxed_slice();
        Self {
            re: zeros(),
            im: zeros(),
            c: zeros(),
            s: zeros(),
            len: 0,
        }
    }

    fn clear(&mut self) {
        for b in 0..self.len.div_ceil(LANES) {
            self.re[b] = [0.0; LANES];
            self.im[b] = [0.0; LANES];
            self.c[b] = [0.0; LANES];
            self.s[b] = [0.0; LANES];
        }
        self.len = 0;
    }

    /// Adds a mode. `omega` in radians per sample, `decay` per sample.
    #[inline]
    fn push(&mut self, amp: f32, phase: f32, omega: f32, decay: f32) {
        if self.len == MAX_MODES {
            return;
        }
        let (b, l) = (self.len / LANES, self.len % LANES);
        self.re[b][l] = amp * phase.cos();
        self.im[b][l] = amp * phase.sin();
        self.c[b][l] = decay * omega.cos();
        self.s[b][l] = decay * omega.sin();
        self.len += 1;
    }

    /// Removes mode `i` by moving the last one into its place.
    fn remove(&mut self, i: usize) {
        let last = self.len - 1;
        let (b, l) = (i / LANES, i % LANES);
        let (lb, ll) = (last / LANES, last % LANES);
        self.re[b][l] = self.re[lb][ll];
        self.im[b][l] = self.im[lb][ll];
        self.c[b][l] = self.c[lb][ll];
        self.s[b][l] = self.s[lb][ll];
        self.re[lb][ll] = 0.0;
        self.im[lb][ll] = 0.0;
        self.c[lb][ll] = 0.0;
        self.s[lb][ll] = 0.0;
        self.len = last;
    }

    /// Adds `out.len()` (≤ [`MAX_CHUNK`]) samples of the bank's sound to `out`.
    #[inline(never)]
    fn render(&mut self, out: &mut [f32]) {
        let n = out.len().min(MAX_CHUNK);
        let blocks = self.len.div_ceil(LANES);
        // per-sample lane sums: keeps each block's state in registers across
        // the whole chunk, and sums lanes once at the end
        let mut acc = [[0.0f32; LANES]; MAX_CHUNK];
        let acc = &mut acc[..n];
        for (((re, im), c), s) in self.re[..blocks]
            .iter_mut()
            .zip(self.im[..blocks].iter_mut())
            .zip(self.c[..blocks].iter())
            .zip(self.s[..blocks].iter())
        {
            let (mut r, mut i) = (*re, *im);
            for a in acc.iter_mut() {
                for l in 0..LANES {
                    let nr = r[l] * c[l] - i[l] * s[l];
                    let ni = r[l] * s[l] + i[l] * c[l];
                    r[l] = nr;
                    i[l] = ni;
                    a[l] += ni;
                }
            }
            *re = r;
            *im = i;
        }
        for (o, a) in out.iter_mut().zip(acc.iter()) {
            *o += a.iter().sum::<f32>();
        }
    }

    /// Shortens every mode's decay by `extra(omega)` per sample.
    fn damp(&mut self, extra: impl Fn(f32) -> f32) {
        for i in 0..self.len {
            let (b, l) = (i / LANES, i % LANES);
            let (c, s) = (self.c[b][l], self.s[b][l]);
            let factor = (-extra(s.atan2(c).abs())).exp();
            self.c[b][l] = c * factor;
            self.s[b][l] = s * factor;
        }
    }

    /// Drops modes that have died away; returns the bank's level.
    fn cull(&mut self) -> f32 {
        let mut energy = 0.0;
        let mut i = 0;
        while i < self.len {
            let (b, l) = (i / LANES, i % LANES);
            let m = self.re[b][l] * self.re[b][l] + self.im[b][l] * self.im[b][l];
            if m < SILENCE * SILENCE {
                self.remove(i);
            } else {
                energy += m;
                i += 1;
            }
        }
        energy.sqrt()
    }
}

/// The partials of one strike, before scaling to the note's level.
#[derive(Debug, Clone, Copy)]
pub struct Partials {
    pub freq: [f32; MAX_PARTIALS],
    pub amp: [f32; MAX_PARTIALS],
    pub count: usize,
    /// Sum of the squared amplitudes.
    pub energy: f32,
}

/// The partials of an ideal stiff string struck by a felt hammer: `f1` the
/// first partial (Hz), `corner` the hammer's corner (Hz), `strike_at` where
/// it hits, `top` the highest frequency wanted.
pub fn partials(
    m: &PianoModel,
    key: f32,
    f1: f32,
    corner: f32,
    strike_at: f32,
    top: f32,
) -> Partials {
    let b = m.inharmonicity(key);
    let norm = (1.0 + b).sqrt();
    let slope = 2.0 * m.hammer_slope;
    let mut p = Partials {
        freq: [0.0; MAX_PARTIALS],
        amp: [0.0; MAX_PARTIALS],
        count: 0,
        energy: 0.0,
    };
    for n in 1..=MAX_PARTIALS {
        let nf = n as f32;
        // tuned so the first partial is in tune
        let f = f1 * nf * (1.0 + b * nf * nf).sqrt() / norm;
        if f >= top {
            break;
        }
        // the hammer can't excite partials with a node where it hits
        let position = (PI * nf * strike_at).sin().abs().max(0.03);
        let hammer = 1.0 / (1.0 + (f / corner).powf(slope)).sqrt();
        let r = f / m.radiation_hz;
        let radiation = r * r / (1.0 + r * r * r * r).sqrt();
        let timbre = 10f32.powf(m.timbre_at(key, f) / 20.0);
        let a = position / nf.powf(m.rolloff) * hammer * radiation * timbre;
        p.freq[p.count] = f;
        p.amp[p.count] = a;
        p.energy += a * a;
        p.count += 1;
    }
    p
}

/// A-weighting (linear, 1 at 1 kHz): how loud a frequency sounds.
fn a_weight(f: f32) -> f32 {
    let f2 = f * f;
    let num = 12_194.0f32.powi(2) * f2 * f2;
    let den = (f2 + 20.6f32.powi(2))
        * ((f2 + 107.7f32.powi(2)) * (f2 + 737.9f32.powi(2))).sqrt()
        * (f2 + 12_194.0f32.powi(2));
    num / den * 1.258_9
}

/// Per-key gains that make every key about as loud as middle C at a
/// mezzo-forte, through the direct sound and the board (`board_power(f)`,
/// the board's power gain at f): the evenness a piano technician voices in.
pub fn voicing(m: &PianoModel, board_power: impl Fn(f32) -> f32) -> [f32; 128] {
    let loudness = |key: f32| {
        let f1 = 440.0 * ((key - 69.0 + m.stretch_cents(key) / 100.0) / 12.0).exp2();
        let p = partials(m, key, f1, m.hammer_hz(key, 0.6), m.strike, 16_000.0);
        let mut e = 0.0;
        for (&f, &a) in p.freq[..p.count].iter().zip(&p.amp[..p.count]) {
            // a gentle loudness weighting: forte pianos are heard nearer flat
            let w = a_weight(f).powf(0.35);
            let heard = m.direct_mix * m.direct_mix + m.body_mix * m.body_mix * board_power(f);
            e += a * a * w * w * heard;
        }
        (e / p.energy.max(1e-12)).sqrt()
    };
    let reference = loudness(60.0);
    let mut gains = [1.0f32; 128];
    for (key, g) in gains.iter_mut().enumerate() {
        let k = (key as f32).clamp(21.0, 108.0);
        // keep a little of the natural fullness of the bass
        let tilt = (-(k - 60.0) / 12.0 * 0.5 / 20.0 * std::f32::consts::LN_10).exp();
        // never push the bass above where its physics puts it
        let most = if k < 60.0 { 1.0 } else { 6.0 };
        *g = (reference / loudness(k).max(1e-9) * tilt).clamp(0.1, most);
    }
    gains
}

/// How the player and the controls want notes played right now.
#[derive(Debug, Clone, Copy)]
pub struct PlayContext<'a> {
    pub model: &'a PianoModel,
    pub sample_rate: f32,
    /// The model's recorded knock at the host's rate, if it has one.
    pub knock: Option<&'a [f32]>,
    /// Hammer voicing, in octaves of the hammer's corner frequency.
    pub brightness: f32,
    /// Scales the model's dynamic range.
    pub dynamics: f32,
    /// Velocity curve exponent (below 1: easier to play loud).
    pub touch: f32,
    /// Scales decay times.
    pub sustain: f32,
    /// Scales the unison detuning.
    pub unison: f32,
    /// Scales the octave stretch.
    pub stretch: f32,
    /// Scales knock, release and pedal noises.
    pub mechanics: f32,
    /// Scales the keyboard's stereo spread.
    pub width: f32,
    /// The soft (una corda) pedal is down.
    pub una_corda: bool,
    /// Concert pitch relative to A4 = 440 Hz.
    pub tune: f32,
    /// Per-key gain that evens out the keyboard (see [`voicing`]).
    pub voicing: &'a [f32; 128],
}

/// A note to strike at the start of the next render.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Strike {
    key: u8,
    frequency: f32,
    velocity: f32,
}

/// One key of the piano.
#[derive(Debug, Clone)]
pub struct PianoVoice {
    bank: Bank,
    key: u8,
    strike: Option<Strike>,
    release: bool,
    /// The note's level at the last strike (for knock and release noises).
    strike_level: f32,
    /// The bank's measured level, for voice stealing.
    measured: f32,
    ramp_pos: u32,
    ramp_len: u32,
    pan: (f32, f32),
    // synthetic hammer knock: filtered noise burst
    knock_env: f32,
    knock_decay: f32,
    knock_lp: f32,
    knock_coef: f32,
    // recorded knock
    sample_pos: f32,
    sample_step: f32,
    sample_gain: f32,
    // damper thud
    release_env: f32,
    release_decay: f32,
    release_lp: f32,
    rng: Rng,
    cull_count: u32,
}

impl PianoVoice {
    pub fn new(index: usize) -> Self {
        Self {
            bank: Bank::new(),
            key: 0,
            strike: None,
            release: false,
            strike_level: 0.0,
            measured: 0.0,
            ramp_pos: 0,
            ramp_len: 0,
            pan: (0.707, 0.707),
            knock_env: 0.0,
            knock_decay: 0.0,
            knock_lp: 0.0,
            knock_coef: 0.0,
            sample_pos: f32::MAX,
            sample_step: 1.0,
            sample_gain: 0.0,
            release_env: 0.0,
            release_decay: 0.0,
            release_lp: 0.0,
            rng: Rng::new(index as u32 * 7 + 3),
            cull_count: 0,
        }
    }

    /// Strikes `key` at the start of the next render (for offline use; in the
    /// plugin the voice manager starts notes).
    pub fn strike_now(&mut self, key: u8, frequency: f32, velocity: f32) {
        self.strike = Some(Strike {
            key,
            frequency,
            velocity,
        });
        self.release = false;
    }

    /// Number of oscillators playing.
    pub fn modes(&self) -> usize {
        self.bank.len
    }

    /// Renders `strings_l.len()` samples (≤ [`MAX_CHUNK`]): the strings
    /// panned into `strings_l`/`strings_r`, and everything that drives the
    /// soundboard (strings and noises) into `board`.
    pub fn render(
        &mut self,
        ctx: &PlayContext<'_>,
        strings_l: &mut [f32],
        strings_r: &mut [f32],
        board: &mut [f32],
    ) {
        if let Some(strike) = self.strike.take() {
            self.start_note(ctx, strike);
        }
        if std::mem::take(&mut self.release) {
            self.damp(ctx);
        }
        let n = strings_l.len().min(MAX_CHUNK);
        let mut mono = [0.0f32; MAX_CHUNK];
        let mono = &mut mono[..n];
        if self.bank.len > 0 {
            self.bank.render(mono);
            // the hammer's contact softens the very start
            if self.ramp_pos < self.ramp_len {
                for m in mono.iter_mut() {
                    if self.ramp_pos >= self.ramp_len {
                        break;
                    }
                    let x = self.ramp_pos as f32 / self.ramp_len as f32;
                    *m *= 0.5 - 0.5 * (PI * x).cos();
                    self.ramp_pos += 1;
                }
            }
            let (gl, gr) = self.pan;
            for i in 0..n {
                strings_l[i] += mono[i] * gl;
                strings_r[i] += mono[i] * gr;
                board[i] += mono[i];
            }
        }
        // knocks and thuds drive the soundboard only
        if self.knock_env > 1e-7 {
            for b in board[..n].iter_mut() {
                self.knock_lp += self.knock_coef * (self.rng.bipolar() - self.knock_lp);
                *b += self.knock_lp * self.knock_env;
                self.knock_env *= self.knock_decay;
            }
        }
        if let (Some(knock), true) = (ctx.knock, self.sample_pos < f32::MAX) {
            // recorded through the real soundboard already: straight to the
            // output, centred, never through the modelled board
            let g =
                self.sample_gain * std::f32::consts::FRAC_1_SQRT_2 / ctx.model.direct_mix.max(0.05);
            for i in 0..n {
                let at = self.sample_pos as usize;
                if at.saturating_add(1) >= knock.len() {
                    self.sample_pos = f32::MAX;
                    break;
                }
                let t = self.sample_pos - at as f32;
                let k = (knock[at] + (knock[at + 1] - knock[at]) * t) * g;
                strings_l[i] += k;
                strings_r[i] += k;
                self.sample_pos += self.sample_step;
            }
        }
        if self.release_env > 1e-7 {
            for b in board[..n].iter_mut() {
                self.release_lp += 0.08 * (self.rng.bipolar() - self.release_lp);
                *b += self.release_lp * self.release_env;
                self.release_env *= self.release_decay;
            }
        }
        self.cull_count += n as u32;
        if self.cull_count >= CULL_EVERY {
            self.cull_count = 0;
            self.measured = self.bank.cull();
        }
    }

    fn start_note(&mut self, ctx: &PlayContext<'_>, strike: Strike) {
        let m = ctx.model;
        let sr = ctx.sample_rate;
        if self.bank.len > 0 {
            // the hammer lands on a string that's still moving: a re-struck
            // key stops its old motion over a moment, a stolen voice faster
            let t60 = if strike.key == self.key { 0.12 } else { 0.025 };
            let extra = LN_1000 / (t60 * sr);
            self.bank.damp(|_| extra);
            if self.bank.len + MODES_PER_STRIKE > MAX_MODES {
                self.bank.clear();
            }
        }
        self.key = strike.key;
        let key = strike.key as f32;
        let v = strike.velocity.clamp(0.0, 1.0).powf(ctx.touch);

        // the note's personality: which strings are sharp, by how much
        let mut rng = Rng::new(strike.key as u32 * 131);
        let strings = m.strings(key);
        let spread = m.unison_cents * ctx.unison;
        let mut detune = [0.0f32; 3];
        let mut weight = [1.0f32; 3];
        match strings {
            1 => detune[0] = 0.08 * (1.0 + rng.uniform()), // two polarisations
            2 => {
                let d = spread * (0.6 + 0.8 * rng.uniform()) * 0.5;
                detune[0] = -d;
                detune[1] = d;
            }
            _ => {
                detune[0] = -spread * (0.4 + 0.6 * rng.uniform());
                detune[1] = spread * 0.3 * rng.bipolar();
                detune[2] = spread * (0.4 + 0.6 * rng.uniform());
            }
        }
        // one string carries most of the aftersound; the others, slightly
        // off, add a gentle beat rather than deep swells
        for (i, w) in weight[..strings].iter_mut().enumerate() {
            *w = if i == 0 {
                1.0
            } else {
                0.15 + 0.1 * rng.uniform()
            };
        }
        let weight_norm = weight[..strings].iter().map(|w| w * w).sum::<f32>().sqrt();
        let ratios = detune.map(|c| (c / 1200.0).exp2());

        // the partials of an ideal stiff string, tuned so the first is in tune
        let f1 = strike.frequency * ctx.tune * (m.stretch_cents(key) * ctx.stretch / 1200.0).exp2();
        let top = (0.45 * sr).min(16_000.0);
        let corner =
            m.hammer_hz(key, v) * ctx.brightness.exp2() * if ctx.una_corda { 0.72 } else { 1.0 };
        let strike_at = m.strike * (1.0 + 0.06 * rng.bipolar());
        let sigma1 = LN_1000 / (m.sustain_t60(key) * ctx.sustain);
        let after = m.aftersound;

        let Partials {
            freq,
            amp,
            count,
            energy,
        } = partials(m, key, f1, corner, strike_at, top);
        if count == 0 || energy <= 0.0 {
            return;
        }
        let soft = if ctx.una_corda { 0.7 } else { 1.0 };
        let level = NOTE_LEVEL
            * 10f32.powf((m.level_db - m.dynamic_db * ctx.dynamics * (1.0 - v)) / 20.0)
            * soft
            * ctx.voicing[strike.key as usize & 127];
        self.strike_level = level;
        let scale = level / energy.sqrt();
        let loudest = amp[..count].iter().fold(0.0f32, |a, &b| a.max(b));
        let floor = loudest * 1e-4;
        let w = TAU / sr;
        // A struck string's partials all start in sine phase, but the bridge
        // and board shift each one differently before it's heard; without
        // that, low notes start with a click-like spike.
        let mut phases = Rng::new(strike.key as u32 * 977 + 5);
        for (n, (&f, &a)) in freq[..count].iter().zip(&amp[..count]).enumerate() {
            let phase = if n == 0 { 0.0 } else { phases.uniform() * TAU };
            if a < floor {
                continue;
            }
            let a = a * scale;
            let khz = f * 1e-3;
            let sigma_after = sigma1 + m.hf_loss * khz * khz;
            let sigma_prompt = sigma_after / m.prompt_ratio;
            let mean = ratios[..strings].iter().sum::<f32>() / strings as f32;
            self.bank.push(
                a * (1.0 - after),
                phase,
                w * f * mean,
                (-sigma_prompt / sr).exp(),
            );
            // The aftersound is the strings' motion *out of step* with each
            // other (in step, they're the prompt sound): random phases
            // between strings, levels adding as power, so the unisons beat
            // gently rather than cancelling.
            let decay = (-sigma_after / sr).exp();
            for s in 0..strings {
                self.bank.push(
                    a * after * weight[s] / weight_norm,
                    phase + phases.uniform() * TAU,
                    w * f * ratios[s],
                    decay,
                );
            }
            if strings == 1 {
                // the string's second polarisation
                self.bank.push(
                    a * after * 0.35,
                    phase + phases.uniform() * TAU,
                    w * f,
                    decay,
                );
            }
        }

        self.ramp_pos = 0;
        self.ramp_len = (m.contact_s(key, v) * sr).max(1.0) as u32;
        let x = ((key - 64.5) / 43.5 * m.key_spread * ctx.width).clamp(-1.0, 1.0);
        let angle = (x + 1.0) * PI / 4.0;
        self.pan = (angle.cos(), angle.sin());

        let noise = ctx.mechanics * level * v.sqrt();
        // a sharper knock for faster, harder blows
        self.knock_env = m.knock * noise * KNOCK_LEVEL / NOTE_LEVEL;
        self.knock_decay = (-1.0 / ((0.004 + 0.004 * (1.0 - v)) * sr)).exp();
        let knock_hz = 900.0 + 2600.0 * v;
        self.knock_coef = 1.0 - (-TAU * knock_hz / sr).exp();
        if let Some(sample) = &m.knock_sample {
            self.knock_env = 0.0;
            self.sample_pos = 0.0;
            // smaller hammers, higher knock
            self.sample_step = ((key - sample.key) / 12.0 * 0.25).exp2();
            self.sample_gain = noise * (v / 0.75).powf(0.5);
        } else {
            self.sample_pos = f32::MAX;
        }
        self.release_env = 0.0;
        self.measured = level;
        self.cull_count = 0;
    }

    fn damp(&mut self, ctx: &PlayContext<'_>) {
        let m = ctx.model;
        let key = self.key as f32;
        if key >= m.undamped_from {
            return; // the top of the piano has no dampers
        }
        let sr = ctx.sample_rate;
        let sigma = LN_1000 / m.damper_t60(key);
        // felt stops high partials faster than low ones
        let per_rad = sr / TAU * 1e-3 * 0.5;
        self.bank.damp(|omega| sigma * (1.0 + omega * per_rad) / sr);
        self.release_env = m.release_noise
            * ctx.mechanics
            * RELEASE_LEVEL
            * (0.4 + 0.6 * (self.strike_level / NOTE_LEVEL).sqrt());
        self.release_decay = (-1.0 / (0.012 * sr)).exp();
    }
}

impl Voice for PianoVoice {
    fn start(&mut self, note: &NoteState) {
        self.strike = Some(Strike {
            key: note.key,
            frequency: note.frequency(),
            velocity: note.velocity,
        });
        self.release = false;
    }

    fn release(&mut self, _: &NoteState) {
        self.release = true;
    }

    fn is_active(&self) -> bool {
        self.strike.is_some()
            || self.bank.len > 0
            || self.knock_env > 1e-7
            || self.release_env > 1e-7
            || self.sample_pos < f32::MAX
    }

    fn reset(&mut self) {
        self.bank.clear();
        self.strike = None;
        self.release = false;
        self.knock_env = 0.0;
        self.release_env = 0.0;
        self.sample_pos = f32::MAX;
        self.measured = 0.0;
    }

    fn level(&self) -> f32 {
        self.measured
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    fn ctx(m: &PianoModel) -> PlayContext<'_> {
        PlayContext {
            model: m,
            sample_rate: 48_000.0,
            knock: None,
            brightness: 0.0,
            dynamics: 1.0,
            touch: 1.0,
            sustain: 1.0,
            unison: 1.0,
            stretch: 1.0,
            mechanics: 1.0,
            width: 1.0,
            una_corda: false,
            tune: 1.0,
            voicing: &[1.0; 128],
        }
    }

    fn play(m: &PianoModel, key: u8, velocity: f32, frames: usize) -> Vec<f32> {
        let c = ctx(m);
        let mut v = PianoVoice::new(0);
        v.strike = Some(Strike {
            key,
            frequency: 440.0 * ((key as f32 - 69.0) / 12.0).exp2(),
            velocity,
        });
        // the strings alone (left), without the knock
        let mut out = vec![0.0; frames];
        let (mut r, mut board) = ([0.0; MAX_CHUNK], [0.0; MAX_CHUNK]);
        for chunk in out.chunks_mut(MAX_CHUNK) {
            let n = chunk.len();
            v.render(&c, chunk, &mut r[..n], &mut board[..n]);
        }
        out
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn bank_matches_a_decaying_sine() {
        let mut b = Bank::new();
        let (omega, decay) = (0.05f32, 0.9999f32);
        b.push(0.5, 0.0, omega, decay);
        let mut out = [0.0; 64];
        b.render(&mut out);
        for (t, o) in out.iter().enumerate() {
            let n = (t + 1) as f32;
            let want = 0.5 * decay.powf(n) * (omega * n).sin();
            assert!((o - want).abs() < 1e-5, "{t}: {o} vs {want}");
        }
    }

    #[test]
    fn notes_fall_quickly_then_ring_on() {
        let m = model::concert_grand();
        let x = play(&m, 48, 0.8, 48_000 * 4);
        let sr = 48_000;
        let early = rms(&x[sr / 20..sr / 10]);
        let mid = rms(&x[sr..sr + sr / 10]);
        let late = rms(&x[3 * sr..3 * sr + sr / 10]);
        let db = |a: f32, b: f32| 20.0 * (a / b).log10();
        // the prompt sound falls fast; the aftersound slowly (dB per second)
        let (fast, slow) = (db(early, mid) / 0.925, db(mid, late) / 2.0);
        assert!(fast > 1.5 * slow, "{fast} vs {slow} dB/s");
        assert!(late > 0.0);
    }

    #[test]
    fn harder_is_louder_and_brighter() {
        let m = model::concert_grand();
        let soft = play(&m, 60, 0.3, 9_600);
        let hard = play(&m, 60, 1.0, 9_600);
        assert!(rms(&hard) > 3.0 * rms(&soft));
        // brightness: share of energy in the sample-to-sample difference
        let hf = |x: &[f32]| rms(&x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()) / rms(x);
        assert!(
            hf(&hard) > 1.3 * hf(&soft),
            "{} vs {}",
            hf(&hard),
            hf(&soft)
        );
    }

    #[test]
    fn dampers_stop_notes_but_not_the_top_octave() {
        let m = model::concert_grand();
        let c = ctx(&m);
        for (key, damped) in [(60u8, true), (100, false)] {
            let mut v = PianoVoice::new(0);
            v.strike = Some(Strike {
                key,
                frequency: 440.0 * ((key as f32 - 69.0) / 12.0).exp2(),
                velocity: 0.8,
            });
            let mut buf = [0.0; MAX_CHUNK];
            let (mut l, mut r) = ([0.0; MAX_CHUNK], [0.0; MAX_CHUNK]);
            v.render(&c, &mut l, &mut r, &mut buf);
            v.release = true;
            for _ in 0..(48_000 / MAX_CHUNK) {
                v.render(&c, &mut l, &mut r, &mut buf);
            }
            assert_eq!(v.modes() == 0, damped, "key {key}: {} modes", v.modes());
        }
    }
}
