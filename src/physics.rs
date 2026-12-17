//! The physics behind each note: how a piano's strings are scaled across the
//! keyboard, what its hammers are like, how its soundboard responds at the
//! bridge, and how the 1–3 strings of a note pull on each other through it.
//!
//! Units are SI throughout: metres, kilograms, seconds, newtons.

use crate::engine::Rng;
use crate::model::PianoModel;
use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Young's modulus and density of piano wire.
pub const STEEL_E: f64 = 2.0e11;
pub const STEEL_RHO: f64 = 7850.0;

/// A small complex number in f64, for the few calculations made per note.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
    pub fn exp(self) -> Self {
        let m = self.re.exp();
        Self::new(m * self.im.cos(), m * self.im.sin())
    }
    pub fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
    pub fn recip(self) -> Self {
        let d = self.norm_sqr().max(1e-300);
        Self::new(self.re / d, -self.im / d)
    }
}

impl Add for C64 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C64 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for C64 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Div for C64 {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let d = o.norm_sqr().max(1e-300);
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}
impl Neg for C64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

// ------------------------------------------------------------------ strings

/// One key's strings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StringSpec {
    /// Speaking length (m).
    pub length: f64,
    /// Mass per metre, winding included (kg/m).
    pub mu: f64,
    /// Mass per metre of the steel core alone (kg/m).
    pub mu_core: f64,
    /// Tension (N), from length, mass and pitch.
    pub tension: f64,
    /// Wave impedance √(T·μ) (kg/s).
    pub impedance: f64,
    /// Where the hammer strikes, as a fraction of the length.
    pub strike: f64,
}

impl StringSpec {
    /// The strings of `key` tuned to `f1` Hz on `m`'s scale.
    pub fn new(m: &PianoModel, key: f64, f1: f64) -> Self {
        let oct = (key - 60.0) / 12.0;
        // lengths halve a little less than once per octave up; the bass is
        // foreshortened (and wound to make up the mass)
        let exp = if oct >= 0.0 {
            m.length_treble_exp as f64
        } else {
            m.length_bass_exp as f64
        };
        let length = m.length_c4 as f64 * (-oct * exp).exp2();
        let mu_core = m.mu_c4 as f64 * 1e-3 * (-oct * 0.18).exp2();
        let below = (m.wound_below as f64 - key).max(0.0) / 12.0;
        let mu = mu_core * (below * m.wound_exp as f64).exp2();
        let c = 2.0 * length * f1;
        let tension = mu * c * c;
        Self {
            length,
            mu,
            mu_core,
            tension,
            impedance: mu * c,
            strike: m.strike as f64 * (1.0 + 0.002 * (key - 60.0)),
        }
    }

    /// Modal mass of one string (kg).
    pub fn modal_mass(&self) -> f64 {
        0.5 * self.mu * self.length
    }

    /// Cross-section stiffness of the steel core (N).
    pub fn ea(&self) -> f64 {
        STEEL_E * self.mu_core / STEEL_RHO
    }

    /// Frequency of the first longitudinal mode (Hz): the "clang" of loud
    /// bass notes. Windings add mass but not stiffness.
    pub fn longitudinal_hz(&self) -> f64 {
        (STEEL_E / STEEL_RHO).sqrt() * (self.mu_core / self.mu).sqrt() / (2.0 * self.length)
    }
}

// ------------------------------------------------------------------ hammers

/// One key's hammer: felt that gets stiffer the more it's squeezed
/// (F = K·δᵖ), with a little hysteresis so it gives back less than it takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HammerSpec {
    pub mass: f64,
    pub k: f64,
    pub p: f64,
    /// Hysteresis time constant (s).
    pub alpha: f64,
}

impl HammerSpec {
    /// Interpolates measured hammers (Chaigne & Askenfelt): C2 10.1 g,
    /// p = 2.3, K = 4·10⁸; C4 8.7 g, 2.5, 4.5·10⁹; C7 6.8 g, 3.0, 10¹².
    pub fn new(m: &PianoModel, key: f64, hardness: f64) -> Self {
        let oct = (key - 60.0) / 12.0;
        let mass = (m.hammer_mass_c4 as f64 * 1e-3 * (1.0 - 0.075 * oct)).max(0.004);
        let p_slope = if oct < 0.0 {
            m.hammer_p_slope
        } else {
            m.hammer_p_slope_treble
        };
        let p = (2.5 + oct * p_slope as f64).clamp(2.0, 3.6);
        // K's unit depends on p: keep the force for a 1 mm squeeze in line
        // with the measured hammers as p changes
        let slope = if oct < 0.0 {
            m.hammer_k_slope_bass
        } else {
            m.hammer_k_slope_treble
        };
        // F = K·δᵖ with δ in metres: rescale K with p so a 1 mm squeeze
        // pushes back the same however p changes
        let log_k = (m.hammer_k_c4 as f64).log10() + oct * slope as f64 + 3.0 * (p - 2.5);
        let k = 10f64.powf(log_k) * hardness;
        Self {
            mass,
            k,
            p,
            alpha: m.hammer_hysteresis as f64,
        }
    }
}

/// Hammer speed (m/s) for a velocity in `0..=1`.
pub fn hammer_speed(m: &PianoModel, velocity: f64, dynamics: f64) -> f64 {
    let lo = m.speed_min as f64;
    let hi = m.speed_max as f64;
    // the dynamics control widens or narrows the range around its middle
    let mid = (lo * hi).sqrt();
    let span = (hi / lo).ln() * dynamics;
    mid * (span * (velocity.clamp(0.0, 1.0) - 0.5)).exp()
}

// ------------------------------------------------------- coupled unisons

/// The normal modes of `strings` coupled at the bridge.
///
/// Each string alone moves at complex rate `d[s]` (−decay + i·2πf). The
/// bridge adds the same term `y` to every pair of strings (y = impedance ×
/// c/L × bridge admittance): `A = diag(d) − y·11ᵀ`. Its eigenvalues are the
/// roots of the secular equation, eigenvectors `v_s ∝ 1/(d_s − λ)`.
///
/// Returns, per normal mode: its rate λ; `excite`, how much a unit blow
/// shared by the `struck` strings excites it; `bridge`, the sum of all the
/// strings' motion in it (what the bridge feels); and `hammer`, the sum
/// over the struck strings (what the hammer feels).
pub fn coupled_modes(d: &[C64], y: C64, struck: &[bool]) -> ([NormalMode; 3], usize) {
    let s = d.len().min(3);
    let one = C64::new(1.0, 0.0);
    let mut out = [NormalMode {
        rate: C64::default(),
        excite: one,
        bridge: one,
        hammer: one,
    }; 3];
    if s == 1 {
        out[0].rate = d[0] - y;
        return (out, 1);
    }
    // det(D − λ − y11ᵀ) = Π(d−λ) − y·Σ Π_{t≠s}(d_t−λ): roots by Durand–Kerner
    let poly = |l: C64| {
        let mut prod = one;
        for &dd in &d[..s] {
            prod = prod * (dd - l);
        }
        let mut sum = C64::default();
        for i in 0..s {
            let mut p = one;
            for (j, &dd) in d[..s].iter().enumerate() {
                if j != i {
                    p = p * (dd - l);
                }
            }
            sum = sum + p;
        }
        // monic in λ: (−1)^s · (…)
        let v = prod - y * sum;
        if s % 2 == 1 { -v } else { v }
    };
    let mut roots = [C64::default(); 3];
    for (i, r) in roots[..s].iter_mut().enumerate() {
        *r = d[i] - y.scale(1.0 / s as f64) + C64::new(1e-3 * (i as f64 + 1.0), 0.37e-3 * i as f64);
    }
    for _ in 0..200 {
        let mut moved = 0.0;
        for i in 0..s {
            let mut den = one;
            for j in 0..s {
                if j != i {
                    den = den * (roots[i] - roots[j]);
                }
            }
            if den.norm_sqr() < 1e-300 {
                continue;
            }
            let step = poly(roots[i]) / den;
            roots[i] = roots[i] - step;
            moved += step.abs();
        }
        if moved < 1e-12 {
            break;
        }
    }
    for (k, &l) in roots[..s].iter().enumerate() {
        let mut v = [C64::default(); 3];
        for (vi, &dd) in v[..s].iter_mut().zip(&d[..s]) {
            *vi = (dd - l).recip();
        }
        // A is complex symmetric: left eigenvectors are the right ones
        let vv = v[..s].iter().fold(C64::default(), |a, &x| a + x * x);
        let vf = v[..s]
            .iter()
            .zip(struck)
            .filter(|(_, s)| **s)
            .fold(C64::default(), |a, (&x, _)| a + x);
        let sum = v[..s].iter().fold(C64::default(), |a, &x| a + x);
        out[k] = NormalMode {
            rate: l,
            excite: vf / vv,
            bridge: sum,
            hammer: vf,
        };
    }
    (out, s)
}

/// One normal mode of a note's coupled strings (see [`coupled_modes`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalMode {
    pub rate: C64,
    pub excite: C64,
    pub bridge: C64,
    pub hammer: C64,
}

// --------------------------------------------------------------- soundboard

/// One mode of the soundboard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoardMode {
    pub hz: f64,
    /// Modal mass (kg).
    pub mass: f64,
    /// Decay rate (1/s).
    pub sigma: f64,
    /// Shape along the bridge: φ(x) = sin(π(a + b·x)).
    pub a: f64,
    pub b: f64,
}

impl BoardMode {
    pub fn shape(&self, x: f64) -> f64 {
        (PI * (self.a + self.b * x)).sin()
    }
}

/// Where `key` meets the bridge, 0 (lowest bass) to 1 (top treble).
pub fn bridge_position(key: f64) -> f64 {
    ((key - 21.0) / 87.0).clamp(0.0, 1.0)
}

/// The bridge and the ribs stiffen the board where the strings meet it:
/// its admittance there is this fraction of the bare plate's.
const BRIDGE_IMPEDANCE_FACTOR: f64 = 0.16;

/// Points along the bridge with precomputed admittance (every few keys).
pub const ADMITTANCE_POINTS: usize = 23;
/// Frequencies per admittance curve, log-spaced 20 Hz to 20 kHz.
pub const ADMITTANCE_BINS: usize = 768;

/// The soundboard: its modes, and its admittance at the bridge.
#[derive(Debug, Clone)]
pub struct Board {
    pub modes: Vec<BoardMode>,
    /// Admittance at high frequency, where modes blur together (s/kg).
    pub y_high: f64,
    /// `[point][bin]` complex admittance (s/kg).
    table: Vec<C64>,
}

impl Board {
    /// Builds `m`'s soundboard. Off the audio thread.
    pub fn new(m: &PianoModel) -> Self {
        let mut board = Self::modes_only(m);
        board.table = (0..ADMITTANCE_POINTS)
            .flat_map(|p| {
                let x = p as f64 / (ADMITTANCE_POINTS - 1) as f64;
                (0..ADMITTANCE_BINS)
                    .map(|i| board.admittance_exact(x, bin_hz(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        board
    }

    /// The board's modes without the admittance table (quick: for its
    /// sound alone, not for strings).
    pub fn modes_only(m: &PianoModel) -> Self {
        let b = &m.board;
        let mut rng = Rng::new(b.seed as u32 * 2654 + 11);
        let top = 14_000.0f64;
        let count = (b.modes as usize).max(16);
        let low = b.low_hz as f64;
        // more modes share the same board: each carries less of it, so the
        // bridge's average admittance doesn't depend on how many there are
        let share = count as f64 / 520.0;
        let mut modes = Vec::with_capacity(count);
        for i in 0..count {
            let hz = if i < 10 {
                low * (1.0 + 0.55 * i as f64 + 0.25 * rng.uniform() as f64)
            } else {
                // a plate's modes are about evenly spread in frequency; ribs
                // stiffen the board, thinning the modes out higher up
                let u = rng.uniform() as f64;
                low * 4.0 + (top - low * 4.0) * u.powf(1.25)
            };
            let q = b.q as f64 * (0.7 + 0.6 * rng.uniform() as f64) * (hz / 200.0).powf(-0.15);
            let order = (hz / low).sqrt();
            modes.push(BoardMode {
                hz,
                mass: b.mass as f64 * share * (0.12 + 0.2 * rng.uniform() as f64),
                sigma: PI * hz / q.max(4.0),
                a: rng.uniform() as f64,
                b: order * b.size as f64 * (0.6 + 0.8 * rng.uniform() as f64),
            });
        }
        modes.sort_by(|a, b| a.hz.total_cmp(&b.hz));
        Self {
            modes,
            y_high: b.high_admittance as f64,
            table: Vec::new(),
        }
    }

    /// Admittance at bridge position `x` and `hz`, summed over every mode.
    pub fn admittance_exact(&self, x: f64, hz: f64) -> C64 {
        let w = 2.0 * PI * hz;
        let mut y = C64::default();
        for m in &self.modes {
            let wm = 2.0 * PI * m.hz;
            let phi = m.shape(x);
            // velocity per force: iω / (M(ωm² − ω² + 2iσω))
            let den = C64::new(wm * wm - w * w, 2.0 * m.sigma * w).scale(m.mass);
            y = y + C64::new(0.0, w * phi * phi) / den;
        }
        // above the modes the board acts like an infinite plate: resistive
        (y + C64::new(self.y_high * (hz / (hz + 3000.0)), 0.0)).scale(BRIDGE_IMPEDANCE_FACTOR)
    }

    /// Admittance at `key`'s place on the bridge, from the table.
    pub fn admittance(&self, key: f64, hz: f64) -> C64 {
        let x = bridge_position(key) * (ADMITTANCE_POINTS - 1) as f64;
        let p = (x as usize).min(ADMITTANCE_POINTS - 2);
        let tp = x - p as f64;
        let fb = ((hz.max(20.0) / 20.0).ln() / (1000f64).ln() * (ADMITTANCE_BINS - 1) as f64)
            .clamp(0.0, (ADMITTANCE_BINS - 1) as f64);
        let i = (fb as usize).min(ADMITTANCE_BINS - 2);
        let ti = fb - i as f64;
        let at = |p: usize, i: usize| self.table[p * ADMITTANCE_BINS + i];
        let lerp = |a: C64, b: C64, t: f64| a + (b - a).scale(t);
        lerp(
            lerp(at(p, i), at(p, i + 1), ti),
            lerp(at(p + 1, i), at(p + 1, i + 1), ti),
            tp,
        )
    }
}

fn bin_hz(i: usize) -> f64 {
    20.0 * 1000f64.powf(i as f64 / (ADMITTANCE_BINS - 1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    #[test]
    fn string_scaling_is_like_a_real_grand() {
        let m = model::concert_grand();
        for (key, f, t_lo, t_hi) in [
            (21.0, 27.5, 900.0, 2600.0),
            (60.0, 261.6, 500.0, 1000.0),
            (108.0, 4186.0, 300.0, 1000.0),
        ] {
            let s = StringSpec::new(&m, key, f);
            assert!(
                (t_lo..t_hi).contains(&s.tension),
                "key {key}: tension {} N, length {} m, mu {} kg/m",
                s.tension,
                s.length,
                s.mu
            );
        }
        let bass = StringSpec::new(&m, 21.0, 27.5);
        assert!((200.0..2000.0).contains(&bass.longitudinal_hz()));
    }

    #[test]
    fn coupled_unisons_have_a_fast_and_a_slow_mode() {
        // two strings a cent apart, coupled through a resistive bridge
        let w = 2.0 * PI * 261.6;
        let d = [
            C64::new(-0.3, w),
            C64::new(-0.3, w * 2f64.powf(1.0 / 1200.0)),
        ];
        let y = C64::new(1.0, 0.0);
        let (modes, n) = coupled_modes(&d, y, &[true, true]);
        let modes = &modes[..n];
        let mut decays: Vec<f64> = modes.iter().map(|m| -m.rate.re).collect();
        decays.sort_by(f64::total_cmp);
        // the in-step mode takes nearly all of the coupling's loss
        assert!(decays[1] > 1.5 && decays[0] < 0.7, "{decays:?}");
        // and the blow mostly excites the fast one
        let fast = modes
            .iter()
            .max_by(|a, b| (-a.rate.re).total_cmp(&(-b.rate.re)))
            .unwrap();
        let slow = modes
            .iter()
            .min_by(|a, b| (-a.rate.re).total_cmp(&(-b.rate.re)))
            .unwrap();
        assert!((fast.excite * fast.bridge).abs() > 3.0 * (slow.excite * slow.bridge).abs());
    }

    #[test]
    fn single_string_coupling_is_just_extra_damping() {
        let d = [C64::new(-0.5, 1000.0)];
        let (m, _) = coupled_modes(&d, C64::new(2.0, 0.1), &[true]);
        assert!((m[0].rate.re + 2.5).abs() < 1e-12);
    }

    #[test]
    fn board_admittance_is_passive_and_bumpy() {
        let b = Board::new(&model::concert_grand());
        let ys: Vec<C64> = (0..200)
            .map(|i| b.admittance(60.0, 100.0 + 10.0 * i as f64))
            .collect();
        assert!(
            ys.iter().all(|y| y.re >= 0.0),
            "a passive board only takes energy"
        );
        let mags: Vec<f64> = ys.iter().map(|y| y.abs()).collect();
        let max = mags.iter().cloned().fold(0.0, f64::max);
        let min = mags.iter().cloned().fold(f64::MAX, f64::min);
        assert!(max > 5.0 * min, "resonances make it uneven: {min} .. {max}");
    }
}
