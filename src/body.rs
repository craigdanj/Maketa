//! What the soundboard does with the bridge force: radiate it. And the
//! per-key voicing that evens out the keyboard.
//!
//! The board's modes ([`physics::Board`]) shape a stereo impulse response
//! per bridge zone (bass, middle, treble): each mode rings with the strength
//! its shape has at that zone, radiates according to its frequency, and
//! reaches the two microphones with its own strength and phase.

use crate::engine::{Rng, ZONE_KEYS, ZONES, bridge_force, zone_weights};
use crate::model::{LN_1000, PianoModel};
use crate::physics::{Board, bridge_position};
use ichos::dsp::{Complex32, Convolver, Fft};
use std::f32::consts::{PI, TAU};

/// Middle C's loudness at mezzo-forte that every piano is voiced to (the
/// natural log of [`voicing`]'s measure).
const MIDDLE_C_LEVEL: f32 = 10.5;

/// Length of the board's impulse responses (s).
const IR_SECONDS: f32 = 0.45;

/// A piano's board, ready to play: its admittance for the strings, its
/// voicing, and its sound through the microphones.
pub struct Body {
    pub board: Board,
    pub voicing: [f32; 128],
    /// One input (the zone's bridge force), two outputs.
    pub zones: [Convolver; ZONES],
}

impl std::fmt::Debug for Body {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Body")
            .field("board_modes", &self.board.modes.len())
            .finish()
    }
}

impl Body {
    /// Builds everything for `model` at `sample_rate`. Allocates and takes a
    /// while (tens of milliseconds): off the audio thread.
    pub fn build(model: &PianoModel, sample_rate: f32) -> Result<Self, String> {
        let board = Board::new(model);
        let irs: Vec<[Vec<f32>; 2]> = (0..ZONES)
            .map(|z| radiation_ir(model, &board, z, sample_rate))
            .collect();
        let voicing = voicing(model, &board, &irs, sample_rate);
        let mut zones = Vec::with_capacity(ZONES);
        for ir in &irs {
            zones.push(Convolver::new(ir).map_err(|e| format!("soundboard: {e:?}"))?);
        }
        let zones: [Convolver; ZONES] = zones.try_into().map_err(|_| "zones".to_string())?;
        Ok(Self {
            board,
            voicing,
            zones,
        })
    }

    pub fn reset(&mut self) {
        for z in &mut self.zones {
            z.reset();
        }
    }
}

/// The sound of bridge force at zone `zone` reaching a spaced pair of
/// microphones over the open lid: a stereo impulse response.
pub fn radiation_ir(
    model: &PianoModel,
    board: &Board,
    zone: usize,
    sample_rate: f32,
) -> [Vec<f32>; 2] {
    let sr = sample_rate;
    let len = (IR_SECONDS * sr) as usize;
    let mut out = [vec![0.0f32; len], vec![0.0f32; len]];
    let x = bridge_position(ZONE_KEYS[zone] as f64);
    let mut rng = Rng::new(model.board.seed as u32 * 31 + zone as u32 * 7 + 5);
    let fr = model.board.radiation_hz;
    // bass zone sits nearer the left microphone
    let pan = ((x as f32 - 0.5) * model.key_spread).clamp(-0.9, 0.9);
    let angle = (pan + 1.0) * PI / 4.0;
    let (gl, gr) = (angle.cos(), angle.sin());
    let offset = (pan * 0.0004 * sr).round() as i32; // up to 0.4 ms between the mics
    let width = 0.7f32;
    for m in &board.modes {
        let f = m.hz as f32;
        if f >= 0.45 * sr {
            break;
        }
        let r = f / fr;
        let rad = r * r / (1.0 + r * r);
        // acceleration radiates: velocity response × ω, for a modal mass
        let a = m.shape(x) as f32 * rad / m.mass as f32 * (f / 1000.0);
        let t60 = (LN_1000 / m.sigma as f32).min(IR_SECONDS);
        let decay = (-(m.sigma as f32) / sr).exp();
        let omega = TAU * f / sr;
        let shared = rng.normal().abs();
        let phase = rng.uniform() * TAU;
        for (ch, side) in [gl, gr].into_iter().enumerate() {
            let g = shared + width * (rng.normal().abs() - shared);
            let ph = phase + width * rng.bipolar() * PI;
            let amp = a * g * side;
            let shift = if ch == 0 {
                (-offset).max(0)
            } else {
                offset.max(0)
            } as usize;
            let frames = ((t60 * 1.2 * sr) as usize).min(len.saturating_sub(shift));
            let (rc, rs) = (decay * omega.cos(), decay * omega.sin());
            let (mut re, mut im) = (amp * ph.cos(), amp * ph.sin());
            for y in &mut out[ch][shift..shift + frames] {
                *y += im;
                let nr = re * rc - im * rs;
                im = re * rs + im * rc;
                re = nr;
            }
        }
    }
    // the open lid reflects towards the microphones
    for ch in &mut out {
        let copy = ch.clone();
        let mut lp = 0.0f32;
        let d = (0.0016 * sr) as usize;
        let coef = 1.0 - (-TAU * 3000.0 / sr).exp();
        for i in d..len {
            lp += coef * (copy[i - d] - lp);
            ch[i] += 0.45 * lp;
        }
    }
    let fade = len / 6;
    for ch in &mut out {
        for (i, x) in ch[len - fade..].iter_mut().enumerate() {
            *x *= 0.5 + 0.5 * (PI * i as f32 / fade as f32).cos();
        }
    }
    let energy: f32 = out.iter().flatten().map(|x| x * x).sum::<f32>() / 2.0;
    let scale = 1.0 / energy.sqrt().max(1e-20);
    for x in out.iter_mut().flatten() {
        *x *= scale;
    }
    out
}

/// Per-key gains that make every key about as loud as middle C at a
/// mezzo-forte: a technician's voicing. Measured by playing every key
/// on the bare engine and through the soundboard's own sound at the
/// microphones (`irs`, one stereo response per zone), so a key that lands
/// on a quiet stretch of the board is brought up like any other. The bass
/// keeps a little of its natural fullness.
pub fn voicing(
    model: &PianoModel,
    board: &Board,
    irs: &[[Vec<f32>; 2]],
    sample_rate: f32,
) -> [f32; 128] {
    const N: usize = 32_768;
    let frames = ((0.2 * sample_rate) as usize).min(N / 3);
    let skip = (0.005 * sample_rate) as usize;
    let spectrum = |x: &[f32]| {
        let mut buf = vec![Complex32::default(); N];
        for (b, s) in buf.iter_mut().zip(x) {
            b.re = *s;
        }
        let mut fft = Fft::new(N).expect("valid size");
        fft.forward(&mut buf).expect("right length");
        buf
    };
    // the board's sound per zone and microphone, cut to fit the transform
    let keep = N - frames;
    let heard: Vec<[Vec<Complex32>; 2]> = irs
        .iter()
        .map(|[l, r]| {
            [
                spectrum(&l[..l.len().min(keep)]),
                spectrum(&r[..r.len().min(keep)]),
            ]
        })
        .collect();
    let loudness = |key: u8| {
        let x = bridge_force(model, board, key, 0.6, sample_rate, frames);
        let mut x = x;
        x[..skip.min(frames)].iter_mut().for_each(|s| *s = 0.0);
        let f = spectrum(&x);
        let w = zone_weights(key as f32);
        let mut e = 0.0f32;
        for ch in 0..2 {
            for (i, fi) in f.iter().enumerate().take(N / 2) {
                let mut h = Complex32::default();
                for (z, zone) in heard.iter().enumerate() {
                    h += zone[ch][i] * w[z];
                }
                e += (*fi * h).norm_sqr();
            }
        }
        e.sqrt().max(1e-20)
    };
    // neighbouring keys can land on very different stretches of the board,
    // so every key is measured
    let keys: Vec<u8> = (21..=108).collect();
    let levels: Vec<(f32, f32)> = keys.iter().map(|&k| (k as f32, loudness(k).ln())).collect();
    let at = |k: f32| {
        let i = levels
            .iter()
            .rposition(|l| l.0 <= k)
            .unwrap_or(0)
            .min(levels.len() - 2);
        let (a, b) = (levels[i], levels[i + 1]);
        let t = ((k - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
        a.1 + (b.1 - a.1) * t
    };
    // every piano plays middle C equally loud (the Concert Grand's level);
    // `level_db` then sets each one's own loudness
    let reference = MIDDLE_C_LEVEL;
    let mut gains = [1.0f32; 128];
    for (key, g) in gains.iter_mut().enumerate() {
        let k = (key as f32).clamp(21.0, 108.0);
        let level = at(k);
        // keep half a dB per octave of the bass's natural weight
        let tilt = -(k - 60.0) / 12.0 * 0.5 / 20.0 * std::f32::consts::LN_10;
        *g = (reference - level + tilt).exp().clamp(0.03, 30.0);
    }
    gains
}

/// Centres of the third-octave bands from 25 Hz to 16 kHz.
pub fn third_octaves() -> Vec<f32> {
    (0..29).map(|i| 25.0 * (i as f32 / 3.0).exp2()).collect()
}

/// The power gain of `ir` in each [`third_octaves`] band.
pub fn band_power(ir: &[f32], sample_rate: f32) -> Vec<f32> {
    let n = ir.len().next_power_of_two().clamp(1024, 32_768);
    let mut buf = vec![Complex32::default(); n];
    for (b, x) in buf.iter_mut().zip(ir) {
        b.re = *x;
    }
    let mut fft = Fft::new(n).expect("valid size");
    fft.forward(&mut buf).expect("right length");
    let bin = sample_rate / n as f32;
    third_octaves()
        .iter()
        .map(|&c| {
            let lo = ((c * 0.891 / bin) as usize).max(1);
            let hi = ((c * 1.122 / bin) as usize).clamp(lo + 1, n / 2);
            buf[lo..hi].iter().map(|z| z.norm_sqr()).sum::<f32>() / (hi - lo) as f32
        })
        .collect()
}

/// Looks up `bands` (from [`band_power`]) at `hz`.
pub fn band_at(bands: &[f32], hz: f32) -> f32 {
    let x = (3.0 * (hz / 25.0).log2()).clamp(0.0, (bands.len() - 1) as f32);
    let i = (x as usize).min(bands.len().saturating_sub(2));
    let t = x - i as f32;
    bands[i] + (bands[i + 1] - bands[i]) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    #[test]
    fn radiation_is_stereo_and_unit_energy() {
        let m = model::concert_grand();
        let board = Board::new(&m);
        let [l, r] = radiation_ir(&m, &board, 1, 48_000.0);
        let e = |x: &[f32]| x.iter().map(|s| s * s).sum::<f32>();
        assert!(((e(&l) + e(&r)) / 2.0 - 1.0).abs() < 1e-3);
        let corr: f32 = l.iter().zip(&r).map(|(a, b)| a * b).sum::<f32>() / (e(&l) * e(&r)).sqrt();
        assert!(corr < 0.95, "left and right should differ: {corr}");
    }

    #[test]
    fn voicing_evens_out_the_keyboard() {
        let m = model::concert_grand();
        let board = Board::new(&m);
        let irs: Vec<_> = (0..ZONES)
            .map(|z| radiation_ir(&m, &board, z, 48_000.0))
            .collect();
        let v = voicing(&m, &board, &irs, 48_000.0);
        assert!((v[60] - 1.0).abs() < 0.1, "{}", v[60]);
        assert!(v.iter().all(|g| g.is_finite() && *g > 0.0));
    }
}
