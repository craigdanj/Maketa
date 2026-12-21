//! One note, simulated: a felt hammer thrown at the note's 1–3 strings, the
//! strings ringing in their normal modes and pulling on the bridge, and the
//! bridge passing that force to the soundboard.
//!
//! - **Strings** are modal: every partial of every string is a damped
//!   oscillator at the stiff string's frequency. The 2–3 strings of a note
//!   are coupled through the bridge ([`physics::coupled_modes`]): moving
//!   together they lose energy to the board fast (the prompt sound); out of
//!   step they hardly move the bridge and ring on (the aftersound). How much
//!   of each, and how they beat, follows from the unison tuning and the
//!   board's admittance at each partial, which is bumpy, so every partial
//!   decays at its own rate, as in real pianos. A weak sideways
//!   (horizontal) polarisation adds a long, quiet tail.
//! - **The hammer** is simulated sample by sample (four sub-steps) while it
//!   touches the strings: felt that stiffens as it's squeezed (F = K·δᵖ,
//!   with hysteresis) pushing on the strings' actual motion. Brightness,
//!   attack shape and loudness all follow from how hard it's thrown;
//!   treble hammers can bounce and touch twice.
//! - **Longitudinal force**: a string stretches as it swings; the extra
//!   tension (∝ slope²) pulls on the bridge too, adding the metallic,
//!   inharmonic edge of loud bass notes and their "phantom" partials.

use crate::model::{LN_1000, PianoModel};
use crate::physics::{Board, C64, HammerSpec, StringSpec, coupled_modes, hammer_speed};
use ichos::voices::{NoteState, Voice};
use std::f32::consts::TAU;

/// Most partials per string.
pub const MAX_PARTIALS: usize = 120;
/// Modes one strike can add: per partial, one per string plus the sideways one.
pub const MODES_PER_STRIKE: usize = MAX_PARTIALS * 4;
const LANES: usize = 8;
/// Room for a fresh strike while the last one on the same key rings out.
const BLOCKS: usize = MODES_PER_STRIKE * 2 / LANES;
pub const MAX_MODES: usize = BLOCKS * LANES;
/// Most frames rendered in one go (the voice manager's control rate).
pub const MAX_CHUNK: usize = 64;
/// Modes below this amplitude are dropped.
const SILENCE: f32 = 2e-6;
const CULL_EVERY: u32 = 128;
/// Soundboard zones a note can feed: bass, middle and treble bridge.
pub const ZONES: usize = 3;
/// Keys at the centre of each zone.
pub const ZONE_KEYS: [f32; ZONES] = [33.0, 60.0, 87.0];

/// How much of a note at `key` reaches each soundboard zone.
pub fn zone_weights(key: f32) -> [f32; ZONES] {
    let k = key.clamp(ZONE_KEYS[0], ZONE_KEYS[2]);
    if k <= ZONE_KEYS[1] {
        let t = (k - ZONE_KEYS[0]) / (ZONE_KEYS[1] - ZONE_KEYS[0]);
        [1.0 - t, t, 0.0]
    } else {
        let t = (k - ZONE_KEYS[1]) / (ZONE_KEYS[2] - ZONE_KEYS[1]);
        [0.0, 1.0 - t, t]
    }
}

/// A small, fast random generator (xorshift32).
#[derive(Debug, Clone, Copy)]
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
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

    /// Roughly normal, mean 0, deviation 1.
    pub fn normal(&mut self) -> f32 {
        (self.uniform() + self.uniform() + self.uniform() + self.uniform() - 2.0) * 1.732
    }
}

type Lanes = Box<[[f32; LANES]]>;

/// Damped complex oscillators, eight to a block so updates vectorise.
///
/// Each mode's state z turns by its per-sample multiplier `(c, s)`. While a
/// hammer is in contact each mode is also driven (`inj`), and read with
/// complex weights: `ow` for the bridge force, `cw` for the displacement
/// the hammer feels. Once contact ends the output weights are folded into
/// the states, and the bridge force is just the sum of their imaginary parts.
#[derive(Clone)]
pub struct Bank {
    re: Lanes,
    im: Lanes,
    c: Lanes,
    s: Lanes,
    /// The mode's own rate: decay (≤ 0) and angular frequency (rad/s).
    rate_re: Lanes,
    rate_im: Lanes,
    ow_re: Lanes,
    ow_im: Lanes,
    cw_re: Lanes,
    cw_im: Lanes,
    in_re: Lanes,
    in_im: Lanes,
    len: usize,
    blocks: usize,
    /// Some modes still have output weights to fold.
    unfolded: bool,
}

impl std::fmt::Debug for Bank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bank").field("modes", &self.len).finish()
    }
}

#[inline]
fn at(i: usize) -> (usize, usize) {
    (i / LANES, i % LANES)
}

impl Bank {
    pub fn with_capacity(modes: usize) -> Self {
        let blocks = modes.div_ceil(LANES);
        let z = || vec![[0.0f32; LANES]; blocks].into_boxed_slice();
        Self {
            re: z(),
            im: z(),
            c: z(),
            s: z(),
            rate_re: z(),
            rate_im: z(),
            ow_re: z(),
            ow_im: z(),
            cw_re: z(),
            cw_im: z(),
            in_re: z(),
            in_im: z(),
            len: 0,
            blocks,
            unfolded: false,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.blocks * LANES
    }

    fn arrays(&mut self) -> [&mut Lanes; 12] {
        [
            &mut self.re,
            &mut self.im,
            &mut self.c,
            &mut self.s,
            &mut self.rate_re,
            &mut self.rate_im,
            &mut self.ow_re,
            &mut self.ow_im,
            &mut self.cw_re,
            &mut self.cw_im,
            &mut self.in_re,
            &mut self.in_im,
        ]
    }

    pub fn clear(&mut self) {
        let n = self.len.div_ceil(LANES);
        for a in self.arrays() {
            for b in a[..n].iter_mut() {
                *b = [0.0; LANES];
            }
        }
        self.len = 0;
        self.unfolded = false;
    }

    /// Adds a mode at rest. `rate` is its complex rate (1/s, rad/s).
    pub fn push(&mut self, rate: C64, sr: f32, ow: C64, cw: C64, inj: C64) -> bool {
        if self.len == self.capacity() {
            return false;
        }
        let (b, l) = at(self.len);
        self.re[b][l] = 0.0;
        self.im[b][l] = 0.0;
        self.rate_re[b][l] = rate.re as f32;
        self.rate_im[b][l] = rate.im as f32;
        let p = rate.scale(1.0 / sr as f64).exp();
        self.c[b][l] = p.re as f32;
        self.s[b][l] = p.im as f32;
        self.ow_re[b][l] = ow.re as f32;
        self.ow_im[b][l] = ow.im as f32;
        self.cw_re[b][l] = cw.re as f32;
        self.cw_im[b][l] = cw.im as f32;
        self.in_re[b][l] = inj.re as f32;
        self.in_im[b][l] = inj.im as f32;
        self.len += 1;
        self.unfolded = true;
        true
    }

    fn remove(&mut self, i: usize) {
        let last = self.len - 1;
        let (b, l) = at(i);
        let (lb, ll) = at(last);
        for a in self.arrays() {
            a[b][l] = a[lb][ll];
            a[lb][ll] = 0.0;
        }
        self.len = last;
    }

    /// One sample while being driven by `drive`: returns the weighted output
    /// and the weighted contact displacement.
    #[inline]
    pub fn step_driven(&mut self, drive: f32) -> (f32, f32) {
        let blocks = self.len.div_ceil(LANES);
        let mut out = [0.0f32; LANES];
        let mut con = [0.0f32; LANES];
        for b in 0..blocks {
            let (re, im) = (&mut self.re[b], &mut self.im[b]);
            let (c, s) = (&self.c[b], &self.s[b]);
            let (ir, ii) = (&self.in_re[b], &self.in_im[b]);
            let (or, oi) = (&self.ow_re[b], &self.ow_im[b]);
            let (cr, ci) = (&self.cw_re[b], &self.cw_im[b]);
            for l in 0..LANES {
                let r = re[l] + drive * ir[l];
                let i = im[l] + drive * ii[l];
                let nr = r * c[l] - i * s[l];
                let ni = r * s[l] + i * c[l];
                re[l] = nr;
                im[l] = ni;
                // Im(z·w) = Im z·Re w + Re z·Im w
                out[l] += ni * or[l] + nr * oi[l];
                con[l] += ni * cr[l] + nr * ci[l];
            }
        }
        (out.iter().sum(), con.iter().sum())
    }

    /// Where the contact point would be after this sample with no force,
    /// and how far one unit of force this sample moves it (for solving the
    /// hammer's force implicitly).
    pub fn contact_prediction(&self) -> (f32, f32) {
        let blocks = self.len.div_ceil(LANES);
        let (mut free, mut gain) = ([0.0f32; LANES], [0.0f32; LANES]);
        for b in 0..blocks {
            for l in 0..LANES {
                let (c, s) = (self.c[b][l], self.s[b][l]);
                let (cr, ci) = (self.cw_re[b][l], self.cw_im[b][l]);
                // Im((z·p)·w) and Im((inj·p)·w)
                let (r, i) = (self.re[b][l], self.im[b][l]);
                let (pr, pi) = (r * c - i * s, r * s + i * c);
                free[l] += pi * cr + pr * ci;
                let (r, i) = (self.in_re[b][l], self.in_im[b][l]);
                let (pr, pi) = (r * c - i * s, r * s + i * c);
                gain[l] += pi * cr + pr * ci;
            }
        }
        (free.iter().sum(), gain.iter().sum())
    }

    /// Folds the output weights into the states, so the plain renderer can
    /// sum imaginary parts; drops the contact and drive weights.
    pub fn fold(&mut self) {
        if !self.unfolded {
            return;
        }
        for i in 0..self.len {
            let (b, l) = at(i);
            let (r, im) = (self.re[b][l], self.im[b][l]);
            let (wr, wi) = (self.ow_re[b][l], self.ow_im[b][l]);
            self.re[b][l] = r * wr - im * wi;
            self.im[b][l] = r * wi + im * wr;
            self.ow_re[b][l] = 1.0;
            self.ow_im[b][l] = 0.0;
            self.cw_re[b][l] = 0.0;
            self.cw_im[b][l] = 0.0;
            self.in_re[b][l] = 0.0;
            self.in_im[b][l] = 0.0;
        }
        self.unfolded = false;
    }

    /// Adds `out.len()` (≤ [`MAX_CHUNK`]) samples of the folded bank to `out`.
    #[inline(never)]
    pub fn render(&mut self, out: &mut [f32]) {
        let n = out.len().min(MAX_CHUNK);
        let blocks = self.len.div_ceil(LANES);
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

    /// Like [`render`](Self::render), but driven every sample by
    /// `drive[t] · inj` (the folded weights stay as they are).
    pub fn render_driven(&mut self, drive: &[f32], out: &mut [f32]) {
        let blocks = self.len.div_ceil(LANES);
        for (o, &d) in out.iter_mut().zip(drive) {
            let mut acc = [0.0f32; LANES];
            for b in 0..blocks {
                let (re, im) = (&mut self.re[b], &mut self.im[b]);
                let (c, s) = (&self.c[b], &self.s[b]);
                let (ir, ii) = (&self.in_re[b], &self.in_im[b]);
                for l in 0..LANES {
                    let r = re[l] + d * ir[l];
                    let i = im[l] + d * ii[l];
                    let nr = r * c[l] - i * s[l];
                    let ni = r * s[l] + i * c[l];
                    re[l] = nr;
                    im[l] = ni;
                    acc[l] += ni;
                }
            }
            *o += acc.iter().sum::<f32>();
        }
    }

    /// Sets each mode in `range` to decay faster by `extra(angular freq)`
    /// (1/s) than its own rate.
    pub fn set_damping(
        &mut self,
        range: std::ops::Range<usize>,
        sr: f32,
        extra: impl Fn(f32) -> f32,
    ) {
        for i in range.start..range.end.min(self.len) {
            let (b, l) = at(i);
            let w = self.rate_im[b][l];
            let r = ((self.rate_re[b][l] - extra(w.abs())) / sr).exp();
            let (sn, cs) = (w / sr).sin_cos();
            self.c[b][l] = r * cs;
            self.s[b][l] = r * sn;
        }
    }

    /// Makes every mode decay faster by `extra` (1/s) from now on.
    pub fn add_damping(&mut self, sr: f32, extra: f32) {
        for i in 0..self.len {
            let (b, l) = at(i);
            self.rate_re[b][l] -= extra;
        }
        self.set_damping(0..self.len, sr, |_| 0.0);
    }

    /// Drops modes that have died away; returns the bank's level.
    pub fn cull(&mut self) -> f32 {
        if self.unfolded {
            return 1.0; // weights not folded yet: levels aren't comparable
        }
        let mut energy = 0.0;
        let mut i = 0;
        while i < self.len {
            let (b, l) = at(i);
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

    /// The modes' total amplitude.
    pub fn level(&self) -> f32 {
        let mut e = 0.0;
        for i in 0..self.len {
            let (b, l) = at(i);
            e += self.re[b][l] * self.re[b][l] + self.im[b][l] * self.im[b][l];
        }
        e.sqrt()
    }
}

/// How the player and the controls want notes played right now.
#[derive(Debug, Clone, Copy)]
pub struct PlayContext<'a> {
    pub model: &'a PianoModel,
    pub board: &'a Board,
    pub sample_rate: f32,
    /// The model's recorded knock at the host's rate, if it has one.
    pub knock: Option<&'a [f32]>,
    /// Multiplies hammer stiffness (voicing).
    pub hardness: f32,
    /// Widens or narrows the range of hammer speeds.
    pub dynamics: f32,
    /// Velocity curve exponent (below 1: easier to play loud).
    pub touch: f32,
    /// Scales the strings' own decay times.
    pub sustain: f32,
    /// Scales the unison detuning.
    pub unison: f32,
    /// Scales the octave stretch.
    pub stretch: f32,
    /// Scales string–soundboard coupling.
    pub coupling: f32,
    /// Scales knock, release and pedal noises.
    pub mechanics: f32,
    /// The soft (una corda) pedal is down.
    pub una_corda: bool,
    /// Concert pitch relative to A4 = 440 Hz.
    pub tune: f32,
    /// Per-key gain that evens out the keyboard.
    pub voicing: &'a [f32; 128],
    /// Overall gain from bridge force to output.
    pub level: f32,
}

/// The hammer, while it's near the strings.
#[derive(Debug, Clone, Copy, Default)]
struct Hammer {
    active: bool,
    y: f64,
    v: f64,
    mass: f64,
    k: f64,
    p: f64,
    alpha: f64,
    dp_prev: f64,
    touched: bool,
    apart: u32,
    elapsed: u32,
}

impl Hammer {
    /// The force over the next sample of `dt` seconds, solved together with
    /// the strings: they'd reach `free` without it, and every newton moves
    /// them `gain` further. Solving it implicitly keeps hard treble hammers
    /// stable.
    #[inline]
    fn force(&mut self, dt: f64, free: f64, gain: f64) -> f64 {
        // compression is a − c·F once the force has acted on both sides
        let a = self.y + self.v * dt - free;
        let c = dt * dt / self.mass + gain.max(0.0);
        let hyst = self.alpha / dt;
        let k1 = self.k * (1.0 + hyst);
        let back = self.k * hyst * self.dp_prev;
        let h = |f: f64| {
            let d = (a - c * f).max(0.0);
            f - (k1 * d.powf(self.p) - back)
        };
        let f = if a <= 0.0 || h(0.0) >= 0.0 {
            0.0
        } else {
            // h rises with F: bisect, with Newton where it helps
            let (mut lo, mut hi) = (0.0f64, a / c);
            let mut f = 0.5 * hi;
            for _ in 0..40 {
                let v = h(f);
                if v > 0.0 {
                    hi = f
                } else {
                    lo = f
                }
                let d = (a - c * f).max(1e-30);
                let slope = 1.0 + k1 * self.p * c * d.powf(self.p - 1.0);
                let next = f - v / slope;
                f = if next > lo && next < hi {
                    next
                } else {
                    0.5 * (lo + hi)
                };
                if hi - lo < 1e-9 * hi.max(1e-6) {
                    break;
                }
            }
            f
        };
        let d = (a - c * f).max(0.0);
        self.dp_prev = d.powf(self.p);
        self.v -= f / self.mass * dt;
        self.y += self.v * dt;
        f
    }
}

/// A one-pole resonance driven by a real input (for longitudinal modes).
#[derive(Debug, Clone, Copy, Default)]
struct Resonator {
    re: f32,
    im: f32,
    c: f32,
    s: f32,
    gain: f32,
}

impl Resonator {
    fn new(hz: f32, t60: f32, sr: f32) -> Self {
        let r = (-LN_1000 / (t60 * sr)).exp();
        let (s, c) = (TAU * hz / sr).sin_cos();
        Self {
            re: 0.0,
            im: 0.0,
            c: r * c,
            s: r * s,
            gain: 1.0 - r,
        }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let r = self.re + x * self.gain;
        let i = self.im;
        self.re = r * self.c - i * self.s;
        self.im = r * self.s + i * self.c;
        self.im
    }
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
    hammer: Hammer,
    /// Output gain for this key (voicing × level).
    gain: f32,
    zones: [f32; ZONES],
    /// The bank's level after the hammer left, for noises.
    strike_level: f32,
    measured: f32,
    damper: f32,
    // longitudinal force: tension² → DC blocker → resonances
    tension: f32,
    ea_half: f32,
    long_amount: f32,
    long_hp: f32,
    long_prev: f32,
    long: [Resonator; 3],
    // knocks and thuds
    knock_env: f32,
    knock_decay: f32,
    knock_lp: f32,
    knock_coef: f32,
    knock_pending: f32,
    sample_pos: f32,
    sample_step: f32,
    sample_gain: f32,
    release_env: f32,
    release_decay: f32,
    release_lp: f32,
    rng: Rng,
    cull_count: u32,
    speed: f32,
}

impl PianoVoice {
    pub fn new(index: usize) -> Self {
        Self {
            bank: Bank::with_capacity(MAX_MODES),
            key: 0,
            strike: None,
            hammer: Hammer::default(),
            gain: 0.0,
            zones: [0.0; ZONES],
            strike_level: 0.0,
            measured: 0.0,
            damper: 0.0,
            tension: 1.0,
            ea_half: 0.0,
            long_amount: 0.0,
            long_hp: 0.0,
            long_prev: 0.0,
            long: [Resonator::default(); 3],
            knock_env: 0.0,
            knock_decay: 0.0,
            knock_lp: 0.0,
            knock_coef: 0.0,
            knock_pending: 0.0,
            sample_pos: f32::MAX,
            sample_step: 1.0,
            sample_gain: 0.0,
            release_env: 0.0,
            release_decay: 0.0,
            release_lp: 0.0,
            rng: Rng::new(index as u32 * 7 + 3),
            cull_count: 0,
            speed: 0.0,
        }
    }

    /// Number of oscillators playing.
    pub fn modes(&self) -> usize {
        self.bank.len()
    }

    /// The key this voice last played.
    pub fn key(&self) -> u8 {
        self.key
    }

    /// Strikes `key` at the start of the next render (for offline use; in
    /// the plugin the voice manager starts notes).
    pub fn strike_now(&mut self, key: u8, frequency: f32, velocity: f32) {
        self.strike = Some(Strike {
            key,
            frequency,
            velocity,
        });
    }

    /// Sets how firmly the damper rests on the strings, 0 (lifted) to 1
    /// (down): released keys and half-pedalling.
    pub fn set_damper(&mut self, ctx: &PlayContext<'_>, engage: f32) {
        let m = ctx.model;
        let key = self.key as f32;
        let engage = if key >= m.undamped_from {
            0.0
        } else {
            engage.clamp(0.0, 1.0)
        };
        if (engage - self.damper).abs() < 0.02 && !(engage == 0.0 && self.damper > 0.0) {
            return;
        }
        let landing = engage >= 0.5 && self.damper < 0.5;
        self.damper = engage;
        let sigma = engage * LN_1000 / m.damper_t60(key);
        // felt stops high partials faster than low ones
        let per_rad = 1e-3 / TAU * 0.5;
        self.bank.set_damping(0..usize::MAX, ctx.sample_rate, |w| {
            sigma * (1.0 + w * per_rad)
        });
        if landing && !self.bank.is_empty() {
            self.release_env = m.release_noise * ctx.mechanics * self.strike_level * 0.03;
            self.release_decay = (-1.0 / (0.012 * ctx.sample_rate)).exp();
        }
    }

    /// Renders `zone_out[*].len()` samples (≤ [`MAX_CHUNK`]): what drives
    /// each soundboard zone (scaled to the output), the bridge force without
    /// any gain (`drive`, for the sympathetic strings), and recorded sound
    /// that bypasses the board (`direct`).
    pub fn render(
        &mut self,
        ctx: &PlayContext<'_>,
        zone_out: &mut [&mut [f32]; ZONES],
        drive: &mut [f32],
        direct: &mut [f32],
    ) {
        if let Some(strike) = self.strike.take() {
            self.start_note(ctx, strike);
        }
        let n = drive.len().min(MAX_CHUNK);
        let mut mono = [0.0f32; MAX_CHUNK];
        let mono = &mut mono[..n];
        if self.hammer.active {
            let dt = 1.0 / ctx.sample_rate as f64;
            for m in mono.iter_mut() {
                let (free, gain) = self.bank.contact_prediction();
                let f = self.hammer.force(dt, free as f64, gain as f64);
                let (out, _) = self.bank.step_driven(f as f32);
                *m = out;
                let h = &mut self.hammer;
                h.elapsed += 1;
                if f > 0.0 {
                    h.touched = true;
                    h.apart = 0;
                } else if h.touched {
                    h.apart += 1;
                }
                // done once it's been clear of the strings for 3 ms
                if (h.touched && h.apart as f32 > 0.003 * ctx.sample_rate)
                    || h.elapsed as f32 > 0.05 * ctx.sample_rate
                {
                    h.active = false;
                    self.bank.fold();
                    self.contact_over(ctx);
                    break;
                }
            }
            // whatever is left of the chunk, the plain way
            let done = mono.iter().rposition(|&x| x != 0.0).map_or(0, |i| i + 1);
            if !self.hammer.active && done < n {
                self.bank.render(&mut mono[done..]);
            }
        } else if !self.bank.is_empty() {
            self.bank.render(mono);
        }

        // longitudinal force from the strings' stretching
        if self.long_amount > 0.0 {
            let k = self.ea_half / (self.tension * self.tension);
            for m in mono.iter_mut() {
                let f = *m;
                let fl = k * f * f;
                // DC blocker
                let hp = fl - self.long_prev + 0.995 * self.long_hp;
                self.long_prev = fl;
                self.long_hp = hp;
                let res =
                    self.long[0].tick(hp) + self.long[1].tick(hp) + 0.6 * self.long[2].tick(hp);
                *m = f + self.long_amount * (0.35 * hp + res);
            }
        }

        for i in 0..n {
            drive[i] += mono[i];
        }
        // knocks and thuds go to the board too
        if self.knock_env > 1e-9 {
            for m in mono.iter_mut() {
                self.knock_lp += self.knock_coef * (self.rng.bipolar() - self.knock_lp);
                *m += self.knock_lp * self.knock_env;
                self.knock_env *= self.knock_decay;
            }
        }
        if self.release_env > 1e-9 {
            for m in mono.iter_mut() {
                self.release_lp += 0.08 * (self.rng.bipolar() - self.release_lp);
                *m += self.release_lp * self.release_env;
                self.release_env *= self.release_decay;
            }
        }
        for (z, w) in zone_out.iter_mut().zip(self.zones) {
            if w > 0.0 {
                let g = w * self.gain;
                for (o, m) in z[..n].iter_mut().zip(mono.iter()) {
                    *o += m * g;
                }
            }
        }
        if let (Some(knock), true) = (ctx.knock, self.sample_pos < f32::MAX) {
            let g = self.sample_gain;
            for o in direct[..n].iter_mut() {
                let at = self.sample_pos as usize;
                if at.saturating_add(1) >= knock.len() {
                    self.sample_pos = f32::MAX;
                    break;
                }
                let t = self.sample_pos - at as f32;
                *o += (knock[at] + (knock[at + 1] - knock[at]) * t) * g;
                self.sample_pos += self.sample_step;
            }
        }
        self.cull_count += n as u32;
        if self.cull_count >= CULL_EVERY && !self.hammer.active {
            self.cull_count = 0;
            self.measured = self.bank.cull() * self.gain;
        }
    }

    fn start_note(&mut self, ctx: &PlayContext<'_>, strike: Strike) {
        let m = ctx.model;
        let sr = ctx.sample_rate;
        if !self.bank.is_empty() {
            // a hammer landing on a moving string stops its old motion over
            // a moment; a stolen voice faster
            self.bank.fold();
            let t60 = if strike.key == self.key { 0.12 } else { 0.025 };
            self.bank.add_damping(sr, LN_1000 / t60);
            if self.bank.len() + MODES_PER_STRIKE > self.bank.capacity() {
                self.bank.clear();
            }
        }
        self.key = strike.key;
        self.damper = 0.0;
        let key = strike.key as f32;
        let v = strike.velocity.clamp(0.0, 1.0).powf(ctx.touch);

        // the note's unison: which strings are sharp, by how much
        let mut rng = Rng::new(strike.key as u32 * 131);
        let strings = m.strings(key);
        let spread = m.unison_cents * ctx.unison;
        let mut cents = [0.0f32; 3];
        match strings {
            1 => {}
            2 => {
                let d = spread * (0.6 + 0.8 * rng.uniform()) * 0.5;
                cents[0] = -d;
                cents[1] = d;
            }
            _ => {
                cents[0] = -spread * (0.4 + 0.6 * rng.uniform());
                cents[1] = spread * 0.3 * rng.bipolar();
                cents[2] = spread * (0.4 + 0.6 * rng.uniform());
            }
        }
        // the soft pedal shifts the hammers so they miss one string
        let mut struck = [true; 3];
        if ctx.una_corda && strings > 1 {
            struck[strings - 1] = false;
        }
        let n_struck = struck[..strings].iter().filter(|s| **s).count().max(1) as f64;

        let f1 = (strike.frequency
            * ctx.tune
            * (m.stretch_cents(key) * ctx.stretch / 1200.0).exp2()) as f64;
        let spec = StringSpec::new(m, key as f64, f1);
        let hardness =
            if ctx.una_corda { 0.6 } else { 1.0 } * ctx.hardness as f64 * m.hammer_hardness as f64;
        let hammer = HammerSpec::new(m, key as f64, hardness);
        let speed = hammer_speed(m, v as f64, ctx.dynamics as f64);
        self.speed = speed as f32;
        let b = m.inharmonicity(key) as f64;
        let norm = (1.0 + b).sqrt();
        let top = (0.45 * sr as f64).min(18_000.0);
        let sigma0 = LN_1000 as f64 / (m.sustain_t60(key) * ctx.sustain) as f64;
        let couple = spec.impedance * 2.0 * f1 * ctx.coupling as f64;
        let hf_loss = m.hf_loss_at(key) as f64;
        let modal_mass = spec.modal_mass();
        let pol = m.polarization as f64;
        let mut d = [C64::default(); 3];
        let felt_hz = m.felt_hz_at(key) as f64;

        for n in 1..=MAX_PARTIALS {
            let nf = n as f64;
            let f = f1 * nf * (1.0 + b * nf * nf).sqrt() / norm;
            if f >= top {
                break;
            }
            let w = 2.0 * std::f64::consts::PI * f;
            let khz = f * 1e-3;
            let sigma = sigma0 + hf_loss * khz * khz;
            for (s, dd) in d[..strings].iter_mut().enumerate() {
                let ratio = (cents[s] as f64 / 1200.0).exp2();
                *dd = C64::new(-sigma, w * ratio);
            }
            let y = ctx
                .board
                .admittance(key as f64, f)
                .scale(couple * m.coupling_at(key, f as f32) as f64);
            let shape = (std::f64::consts::PI * nf * spec.strike).sin();
            let bridge = spec.tension * nf * std::f64::consts::PI / spec.length
                * if n % 2 == 1 { 1.0 } else { -1.0 }
                * 10f64.powf(m.timbre_at(key, f as f32) as f64 / 20.0);
            // a force F shared by the struck strings, for one sample
            // the felt's own give smooths the blow the strings feel: a
            // gentle low-pass, lower up the treble
            let felt = if felt_hz > 0.0 {
                1.0 / (1.0 + (f / felt_hz).powi(2)).powi(2)
            } else {
                1.0
            };
            let unit = felt * shape / (modal_mass * n_struck * w) / sr as f64;
            let (modes, count) = coupled_modes(&d[..strings], y, &struck[..strings]);
            for mode in &modes[..count] {
                self.bank.push(
                    mode.rate,
                    sr,
                    mode.bridge.scale(bridge),
                    mode.hammer.scale(shape / n_struck),
                    mode.excite.scale(unit),
                );
            }
            // sideways motion: barely couples, rings long
            if pol > 0.0 {
                let mean = d[..strings].iter().map(|x| x.im).sum::<f64>() / strings as f64;
                self.bank.push(
                    C64::new(-sigma - 0.08 * y.re, mean),
                    sr,
                    C64::new(0.3 * bridge, 0.0),
                    C64::default(),
                    C64::new(pol * unit * strings as f64, 0.0),
                );
            }
        }

        self.hammer = Hammer {
            active: true,
            y: self.hammer_start(),
            v: speed,
            mass: hammer.mass,
            k: hammer.k,
            p: hammer.p,
            alpha: hammer.alpha,
            dp_prev: 0.0,
            touched: false,
            apart: 0,
            elapsed: 0,
        };
        self.gain =
            ctx.voicing[strike.key as usize & 127] * ctx.level * 10f32.powf(m.level_db / 20.0);
        self.zones = zone_weights(key);
        self.tension = spec.tension as f32;
        self.ea_half = (0.5 * spec.ea()) as f32;
        self.long_amount = m.longitudinal * 0.15;
        let fl = spec.longitudinal_hz() as f32;
        self.long = [1.0f32, 2.0, 3.0].map(|k| {
            let hz = (fl * k).min(0.45 * sr);
            Resonator::new(hz, 0.12 / k, sr)
        });
        self.long_hp = 0.0;
        self.long_prev = 0.0;
        self.release_env = 0.0;
        self.sample_pos = f32::MAX;
        self.knock_env = 0.0;
        self.cull_count = 0;
        self.measured = 1.0;
    }

    /// Where the hammer starts: just short of the strings' current position.
    fn hammer_start(&self) -> f64 {
        -1e-7
    }

    /// The hammer has left: start the knocks, now that the note's level is known.
    fn contact_over(&mut self, ctx: &PlayContext<'_>) {
        let m = ctx.model;
        let sr = ctx.sample_rate;
        self.strike_level = self.bank.level();
        let v = (self.speed / m.speed_max).clamp(0.0, 1.5);
        self.knock_env = m.knock * ctx.mechanics * self.strike_level * 0.08 * v.sqrt();
        self.knock_decay = (-1.0 / ((0.004 + 0.004 * (1.0 - v.min(1.0))) * sr)).exp();
        let knock_hz = 900.0 + 2600.0 * v.min(1.0);
        self.knock_coef = 1.0 - (-TAU * knock_hz / sr).exp();
        if let Some(sample) = &m.knock_sample {
            // recorded through the real board: it bypasses the modelled one
            self.knock_env = 0.0;
            self.sample_pos = 0.0;
            self.sample_step = ((self.key as f32 - sample.key) / 12.0 * 0.25).exp2();
            self.sample_gain = ctx.mechanics * self.strike_level * self.gain * v.sqrt();
        }
        self.knock_pending = 0.0;
    }
}

impl Voice for PianoVoice {
    fn start(&mut self, note: &NoteState) {
        self.strike = Some(Strike {
            key: note.key,
            frequency: note.frequency(),
            velocity: note.velocity,
        });
    }

    fn release(&mut self, _: &NoteState) {
        // dampers are set by the piano each block (pedals, half-pedalling)
    }

    fn is_active(&self) -> bool {
        self.strike.is_some()
            || self.hammer.active
            || !self.bank.is_empty()
            || self.knock_env > 1e-9
            || self.release_env > 1e-9
            || self.sample_pos < f32::MAX
    }

    fn reset(&mut self) {
        self.bank.clear();
        self.strike = None;
        self.hammer.active = false;
        self.knock_env = 0.0;
        self.release_env = 0.0;
        self.sample_pos = f32::MAX;
        self.measured = 0.0;
        self.damper = 0.0;
        self.long = [Resonator::default(); 3];
    }

    fn level(&self) -> f32 {
        self.measured
    }
}

/// Plays one note on the bare engine (no board, no noises): the bridge
/// force, mono, at gain 1. For voicing and analysis.
pub fn bridge_force(
    model: &PianoModel,
    board: &Board,
    key: u8,
    velocity: f32,
    sample_rate: f32,
    frames: usize,
) -> Vec<f32> {
    let voicing = [1.0f32; 128];
    let ctx = PlayContext {
        model,
        board,
        sample_rate,
        knock: None,
        hardness: 1.0,
        dynamics: 1.0,
        touch: 1.0,
        sustain: 1.0,
        unison: 1.0,
        stretch: 1.0,
        coupling: 1.0,
        mechanics: 0.0,
        una_corda: false,
        tune: 1.0,
        voicing: &voicing,
        level: 1.0,
    };
    let mut v = PianoVoice::new(0);
    v.strike_now(key, 440.0 * ((key as f32 - 69.0) / 12.0).exp2(), velocity);
    let mut out = vec![0.0f32; frames];
    let mut z = [[0.0f32; MAX_CHUNK]; ZONES];
    let mut direct = [0.0f32; MAX_CHUNK];
    for chunk in out.chunks_mut(MAX_CHUNK) {
        let n = chunk.len();
        let [a, b, c] = &mut z;
        v.render(
            &ctx,
            &mut [&mut a[..n], &mut b[..n], &mut c[..n]],
            chunk,
            &mut direct[..n],
        );
    }
    out
}

/// The undamped strings of every key, ringing in sympathy through the
/// bridge: with the sustain pedal down, all of them; otherwise only the
/// top keys (no dampers) and keys held down silently.
#[derive(Debug, Clone)]
pub struct Sympathetic {
    /// One bank per soundboard zone, so each feeds its own part of the board.
    banks: [Bank; ZONES],
    /// For each key: its zone and its modes' range in that bank.
    keys: Vec<(usize, std::ops::Range<usize>)>,
    /// Each key's current damper setting.
    damper: [f32; 128],
    /// Bridge velocity (high-passed) driving the strings.
    xi: f32,
    sample_rate: f32,
    /// Bridge admittance used to turn force into bridge velocity.
    y_mean: f32,
    /// The high-pass on the bridge's velocity: below the board's lowest
    /// mode it is stiff, so its motion stops growing as the pitch falls.
    xi_leak: f32,
    v_prev: f32,
    built_for: (f32, f32, f32, usize),
}

/// Partials per sympathetic string.
const SYM_PARTIALS: usize = 12;

/// How strongly the bridge's motion drives the other strings (not the
/// duplex, which was measured against recordings on its own). The
/// admittance used here is the strings' coupling figure, which keeps notes'
/// decays right but undersells how far the bridge actually moves: at 1 a
/// held middle C with the pedal down rang only 0.2 dB louder after a second
/// than without it. At 3 it rings about 6 dB louder, as on a real grand,
/// and the damped strings colour a dry note by about a decibel.
const SYM_DRIVE: f32 = 3.0;

/// Partials per duplex segment.
const DUPLEX_PARTIALS: usize = 3;

/// The duplex's own losses: T60 at middle C (s) and loss per kHz² (1/s),
/// those of the Concert Grand's strings.
const DUPLEX_T60: f32 = 32.0;
const DUPLEX_HF_LOSS: f64 = 0.06;

impl Default for Sympathetic {
    fn default() -> Self {
        let per_zone = 128 * (SYM_PARTIALS + DUPLEX_PARTIALS) / ZONES + 64;
        Self {
            banks: std::array::from_fn(|_| Bank::with_capacity(per_zone)),
            keys: Vec::new(),
            damper: [1.0; 128],
            xi: 0.0,
            sample_rate: 48_000.0,
            y_mean: 1e-3,
            xi_leak: 0.9995,
            v_prev: 0.0,
            built_for: (0.0, 0.0, 0.0, usize::MAX),
        }
    }
}

impl Sympathetic {
    /// Allocates for 88 keys. Off the audio thread.
    pub fn prepare(&mut self, sample_rate: f64) {
        *self = Self::default();
        self.sample_rate = sample_rate as f32;
        self.keys = Vec::with_capacity(128);
    }

    /// (Re)tunes every string to `model`: no allocation once prepared.
    /// `id` identifies the model, so it's redone only when something changed.
    pub fn tune(
        &mut self,
        model: &PianoModel,
        board: &Board,
        tune: f32,
        stretch: f32,
        sustain: f32,
        id: usize,
    ) {
        if self.built_for == (tune, stretch, sustain, id) && !self.keys.is_empty() {
            return;
        }
        self.built_for = (tune, stretch, sustain, id);
        for b in &mut self.banks {
            b.clear();
        }
        self.keys.clear();
        let sr = self.sample_rate;
        for key in 0..128u8 {
            let k = key as f32;
            if !(21.0..=108.0).contains(&k) {
                self.keys.push((0, 0..0));
                continue;
            }
            let zone = zone_weights(k)
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(1, |z| z.0);
            let bank = &mut self.banks[zone];
            let start = bank.len();
            let f1 = (tune
                * 440.0
                * ((k - 69.0 + model.stretch_cents(k) * stretch / 100.0) / 12.0).exp2())
                as f64;
            let spec = StringSpec::new(model, k as f64, f1);
            let b = model.inharmonicity(k) as f64;
            let norm = (1.0 + b).sqrt();
            let sigma0 = LN_1000 as f64 / (model.sustain_t60(k) * sustain) as f64;
            let couple = spec.impedance * 2.0 * f1;
            let mass = spec.modal_mass();
            for n in 1..=SYM_PARTIALS {
                let nf = n as f64;
                let f = f1 * nf * (1.0 + b * nf * nf).sqrt() / norm;
                if f > 0.45 * sr as f64 || f > 8000.0 {
                    break;
                }
                let w = 2.0 * std::f64::consts::PI * f;
                let sigma = sigma0 + model.hf_loss_at(k) as f64 * (f * 1e-3).powi(2);
                let y = board
                    .admittance(k as f64, f)
                    .scale(couple * model.coupling_at(k, f as f32) as f64);
                let bridge = spec.tension * nf * std::f64::consts::PI / spec.length
                    * if n % 2 == 1 { 1.0 } else { -1.0 };
                // moving the string's end drives each mode through the same
                // coupling it pulls on the bridge with (reciprocity); the
                // state holds the bridge force, so the drive is bridge²
                let inj = SYM_DRIVE as f64 * bridge * bridge / (mass * w) / sr as f64;
                bank.push(
                    C64::new(-sigma, w) - y,
                    sr,
                    C64::new(1.0, 0.0),
                    C64::default(),
                    by_velocity(inj, w),
                );
            }
            self.keys.push((zone, start..bank.len()));

            // the duplex: the short lengths of the same wire beyond the
            // bridge, left free to ring (no damper reaches them). Each is
            // cut to sound near a harmonic of its string, never exactly.
            if model.duplex_at(k) > 0.0 {
                let mut rng = Rng::new(model.board.seed as u32 * 977 + key as u32 * 131 + 3);
                let harmonic = [3.0, 4.0, 5.0, 6.0][(rng.uniform() * 3.999) as usize];
                let detune = 1.0 + 0.035 * rng.bipolar() as f64;
                let length = spec.length / (harmonic * detune);
                let fd = f1 * harmonic * detune;
                let dmass = spec.mu_core * length / 2.0;
                let couple = spec.impedance * 2.0 * fd;
                // the duplex's own losses, not the speaking strings': a piano
                // fitted to a recording can be given very long-ringing strings,
                // which would leave its duplex ringing far too loud
                let oct = (k - 60.0) / 12.0;
                let duplex_t60 = DUPLEX_T60 * (-oct / if oct > 0.0 { 2.0 } else { 6.0 }).exp2();
                let duplex_sigma0 = LN_1000 as f64 / (duplex_t60 * sustain) as f64;
                let duplex_hf = DUPLEX_HF_LOSS * oct.min(0.0).exp2() as f64;
                let amount = model.duplex_at(k) as f64;
                for n in 1..=DUPLEX_PARTIALS {
                    let f = fd * n as f64;
                    if f > 0.45 * sr as f64 || f > 12_000.0 {
                        break;
                    }
                    let w = 2.0 * std::f64::consts::PI * f;
                    let sigma = duplex_sigma0 + duplex_hf * (f * 1e-3).powi(2);
                    let y = board.admittance(k as f64, f).scale(couple);
                    let bridge = spec.tension * n as f64 * std::f64::consts::PI / length;
                    let inj = amount * bridge * bridge / (dmass * w) / sr as f64;
                    bank.push(
                        C64::new(-sigma, w) - y,
                        sr,
                        C64::new(1.0, 0.0),
                        C64::default(),
                        by_velocity(inj, w),
                    );
                }
            }
        }
        for b in &mut self.banks {
            // their output weights are 1: nothing to fold but the flag
            b.unfolded = false;
        }
        self.damper = [-1.0; 128];
        self.y_mean = (board.admittance(60.0, 500.0).abs() as f32).max(1e-4);
        self.xi_leak = (-TAU * model.board.low_hz / self.sample_rate).exp();
    }

    /// Sets each key's damper from `engage(key)`: 0 lifted, 1 down, and 2
    /// for keys already sounding as voices, which stay silent here.
    pub fn set_dampers(&mut self, model: &PianoModel, engage: impl Fn(usize) -> f32) {
        let sr = self.sample_rate;
        for (key, (zone, range)) in self.keys.iter().enumerate() {
            if range.is_empty() {
                continue;
            }
            let k = key as f32;
            let wanted = engage(key);
            // keys sounding as voices are muted here; the top keys have no dampers
            // (their strings are the voice's own: silence them here)
            let e = if wanted > 1.5 {
                2000.0
            } else if k >= model.undamped_from {
                0.0
            } else {
                wanted
            };
            if (e - self.damper[key]).abs() < 0.02 {
                continue;
            }
            self.damper[key] = e;
            // a sounding key's strings are silenced outright: damped very
            // hard, a mode stops ringing but still lets the bridge's motion
            // through
            let sigma = if e > 1.5 {
                f32::INFINITY
            } else {
                e * LN_1000 / model.damper_t60(k)
            };
            self.banks[*zone].set_damping(range.clone(), sr, |_| sigma);
        }
    }

    /// Rings the strings from the bridge force `drive` (unscaled), adding
    /// their sound to the zones, times `gain`.
    pub fn process(&mut self, drive: &[f32], gain: f32, zones: &mut [&mut [f32]; ZONES]) {
        if self.keys.is_empty() || gain <= 0.0 {
            return;
        }
        let n = drive.len().min(MAX_CHUNK);
        let mut xi = [0.0f32; MAX_CHUNK];
        for (x, &f) in xi[..n].iter_mut().zip(drive) {
            // bridge velocity = force × admittance, high-passed at the
            // board's lowest mode: below it the board is stiff, so loud
            // bass notes don't shake every string at once
            let v = f * self.y_mean;
            self.xi = self.xi_leak * (self.xi + v - self.v_prev);
            self.v_prev = v;
            *x = self.xi;
        }
        for (bank, zone) in self.banks.iter_mut().zip(zones.iter_mut()) {
            let mut out = [0.0f32; MAX_CHUNK];
            bank.render_driven(&xi[..n], &mut out[..n]);
            for (o, x) in zone[..n].iter_mut().zip(&out[..n]) {
                *o += x * gain;
            }
        }
    }

    pub fn reset(&mut self) {
        for b in &mut self.banks {
            for i in 0..b.len() {
                let (bb, l) = at(i);
                b.re[bb][l] = 0.0;
                b.im[bb][l] = 0.0;
            }
        }
        self.xi = 0.0;
        self.v_prev = 0.0;
    }
}

/// A mode's drive from the bridge's velocity, for `inj` per unit of its
/// displacement: the same at the mode's own frequency `w`, a quarter cycle
/// on (displacement = velocity / iω). Driven by displacement instead, every
/// mode also follows slow motion far below its pitch, and summed over a
/// thousand of them that fed bass notes' own fundamentals back to the board.
fn by_velocity(inj: f64, w: f64) -> C64 {
    C64::new(0.0, -inj / w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn bank_matches_a_decaying_sine() {
        let mut b = Bank::with_capacity(8);
        let sr = 48_000.0;
        let (sigma, w) = (2.0f64, 2.0 * std::f64::consts::PI * 400.0);
        b.push(
            C64::new(-sigma, w),
            sr,
            C64::new(1.0, 0.0),
            C64::default(),
            C64::default(),
        );
        // start it at amplitude 0.5 by hand
        b.re[0][0] = 0.5;
        b.fold();
        let mut out = [0.0; 64];
        b.render(&mut out);
        for (t, o) in out.iter().enumerate() {
            let n = (t + 1) as f64 / sr as f64;
            let want = 0.5 * (-sigma * n).exp() * (w * n).sin();
            assert!((*o as f64 - want).abs() < 1e-5, "{t}: {o} vs {want}");
        }
    }

    #[test]
    fn a_struck_note_is_loud_bright_and_decays() {
        let m = model::concert_grand();
        let board = Board::new(&m);
        let sr = 48_000.0;
        let soft = bridge_force(&m, &board, 60, 0.3, sr, 48_000);
        let hard = bridge_force(&m, &board, 60, 1.0, sr, 48_000);
        assert!(hard.iter().all(|x| x.is_finite()));
        let db = |a: f32, b: f32| 20.0 * (a / b).log10();
        assert!(
            db(rms(&hard[..4800]), rms(&soft[..4800])) > 15.0,
            "harder is louder"
        );
        let hf = |x: &[f32]| rms(&x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()) / rms(x);
        assert!(hf(&hard[..4800]) > 1.3 * hf(&soft[..4800]), "and brighter");
        assert!(rms(&hard[40_000..]) < 0.3 * rms(&hard[..4800]), "it decays");
    }

    #[test]
    fn treble_notes_dont_buzz_with_upper_partials() {
        // a C6's partials fall away steeply, as on real grands
        let m = model::concert_grand();
        let board = Board::new(&m);
        let x = bridge_force(&m, &board, 84, 0.6, 48_000.0, 4_800);
        let b = m.inharmonicity(84.0) as f64;
        let level = |n: f64| {
            // the strongest bin near the partial (DFT over 0.1 s)
            let f0 = 1046.5 * n * (1.0 + b * n * n).sqrt() / (1.0 + b).sqrt();
            (-30..=30)
                .map(|i| {
                    let f = f0 + i as f64;
                    let (mut re, mut im) = (0.0f64, 0.0f64);
                    for (t, v) in x.iter().enumerate() {
                        let ph = std::f64::consts::TAU * f * t as f64 / 48_000.0;
                        re += *v as f64 * ph.cos();
                        im += *v as f64 * ph.sin();
                    }
                    (re * re + im * im).sqrt()
                })
                .fold(0.0, f64::max)
        };
        let db = 20.0 * (level(4.0) / level(1.0)).log10();
        assert!(db < -25.0, "4th partial only {db:.1} dB below the 1st");
    }

    /// Energy the free strings give back after a burst of `key` played elsewhere.
    fn sympathy(m: &PianoModel, key: u8, damper: f32) -> f32 {
        let board = Board::new(m);
        let mut s = Sympathetic::default();
        s.prepare(48_000.0);
        s.tune(m, &board, 1.0, 1.0, 1.0, 0);
        s.set_dampers(m, |_| damper);
        let x = bridge_force(m, &board, key, 0.8, 48_000.0, 4_800);
        let mut zones = [[0.0f32; MAX_CHUNK]; ZONES];
        let mut energy = 0.0;
        for block in 0..400 {
            let mut drive = [0.0f32; MAX_CHUNK];
            for (i, d) in drive.iter_mut().enumerate() {
                *d = x.get(block * MAX_CHUNK + i).copied().unwrap_or(0.0);
            }
            for z in &mut zones {
                z.fill(0.0);
            }
            let [a, b, c] = &mut zones;
            s.process(&drive, 1.0, &mut [&mut a[..], &mut b[..], &mut c[..]]);
            if block > 200 {
                energy += zones.iter().flatten().map(|v| v * v).sum::<f32>();
            }
        }
        energy
    }

    #[test]
    fn sympathetic_strings_ring_only_with_dampers_up() {
        let m = PianoModel {
            duplex: 0.0,
            ..model::concert_grand()
        };
        let (up, down) = (sympathy(&m, 48, 0.0), sympathy(&m, 48, 1.0));
        assert!(up > 0.0 && up.is_finite());
        assert!(up > 100.0 * down, "{up} vs {down}");
    }

    #[test]
    fn the_duplex_rings_when_every_string_is_silenced() {
        let with = model::concert_grand();
        let without = PianoModel {
            duplex: 0.0,
            ..with.clone()
        };
        let (a, b) = (sympathy(&with, 84, 2.0), sympathy(&without, 84, 2.0));
        assert!(a.is_finite() && a > 2.0 * b, "{a} vs {b}");
    }

    #[test]
    fn every_key_is_stable() {
        let m = model::concert_grand();
        let board = Board::new(&m);
        for key in (21..=108).step_by(5) {
            for v in [0.05, 0.5, 1.0] {
                let x = bridge_force(&m, &board, key, v, 48_000.0, 9_600);
                let peak = x.iter().fold(0.0f32, |a, s| a.max(s.abs()));
                assert!(peak.is_finite() && peak > 0.0, "key {key} v {v}: {peak}");
            }
        }
    }
}
