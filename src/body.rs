//! The soundboard and case, and the strings that ring in sympathy.

use crate::engine::Rng;
use crate::model::{BodySpec, LN_1000, PianoModel};
use ichos::dsp::{Complex32, Fft};
use std::f32::consts::{PI, TAU};

/// A stereo impulse response for `spec` at `sample_rate`: hundreds of
/// decaying soundboard modes, spread evenly in frequency (a plate's modes
/// are), shaped by the board's radiation, its broad mid-range resonance and
/// the high-frequency roll-off. Left and right hear the same modes with
/// different strengths and phases, like two microphones over the lid.
pub fn body_ir(spec: &BodySpec, sample_rate: f32) -> [Vec<f32>; 2] {
    let sr = sample_rate;
    let len = ((spec.length_s * sr) as usize).max(64);
    let mut out = [vec![0.0f32; len], vec![0.0f32; len]];
    let mut rng = Rng::new(spec.seed as u32 * 7919 + 17);
    let top = (spec.high_hz * 4.0).min(0.45 * sr);
    let modes = spec.modes.max(8.0) as usize;
    let peak = 10f32.powf(spec.peak_db / 20.0) - 1.0;
    let gain = |f: f32| {
        let r = f / spec.low_hz;
        let low = r * r / (1.0 + r * r * r * r).sqrt();
        let oct = (f / spec.peak_hz).log2();
        let mid = 1.0 + peak * (-(oct * oct) / (2.0 * 0.6 * 0.6)).exp();
        let high = 1.0 / (1.0 + (f / spec.high_hz).powi(3)).sqrt();
        low * mid * high
    };
    for i in 0..modes {
        let f = if i < 8 {
            // the board's few lowest modes
            spec.low_hz * (1.0 + i as f32 * 0.45 + rng.uniform() * 0.3)
        } else {
            spec.low_hz + rng.uniform() * (top - spec.low_hz)
        };
        let t60 = (spec.decay_s * (100.0 / f).powf(0.6)).clamp(0.008, spec.length_s);
        let decay = (-LN_1000 / (t60 * sr)).exp();
        let omega = TAU * f / sr;
        let g = gain(f);
        let amp_l = g * rng.normal().abs();
        let phase_l = rng.uniform() * TAU;
        // low frequencies reach both microphones alike; the differences
        // between them grow with frequency (and the board's size)
        let x = ((f - 120.0) / 600.0).clamp(0.0, 1.0);
        let width = spec.width * x * x * (3.0 - 2.0 * x);
        let amp_r = amp_l + width * (g * rng.normal().abs() - amp_l);
        let phase_r = phase_l + width * rng.bipolar() * PI;
        // −80 dB is plenty for a few hundred modes summed
        let frames = ((t60 * 80.0 / 60.0 * sr) as usize).min(len);
        let (rot_c, rot_s) = (decay * omega.cos(), decay * omega.sin());
        for (ch, (amp, phase)) in [(amp_l, phase_l), (amp_r, phase_r)].into_iter().enumerate() {
            let (mut re, mut im) = (amp * phase.cos(), amp * phase.sin());
            for x in &mut out[ch][..frames] {
                *x += im;
                let nr = re * rot_c - im * rot_s;
                im = re * rot_s + im * rot_c;
                re = nr;
            }
        }
    }
    // fade the tail, then scale both sides to unit energy together
    let fade = len / 6;
    for ch in &mut out {
        for (i, x) in ch[len - fade..].iter_mut().enumerate() {
            let t = i as f32 / fade as f32;
            *x *= 0.5 + 0.5 * (PI * t).cos();
        }
    }
    let energy: f32 = out.iter().flatten().map(|x| x * x).sum::<f32>() / 2.0;
    let scale = 1.0 / energy.sqrt().max(1e-12);
    for x in out.iter_mut().flatten() {
        *x *= scale;
    }
    out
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

/// The voicing for `model` with the stereo soundboard `ir`.
pub fn voicing_for(model: &PianoModel, ir: &[Vec<f32>; 2], sample_rate: f32) -> [f32; 128] {
    let l = band_power(&ir[0], sample_rate);
    let r = band_power(&ir[1], sample_rate);
    let mean: Vec<f32> = l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect();
    crate::engine::voicing(model, |hz| band_at(&mean, hz))
}

/// Lowest and highest keys given a sympathetic string.
const FIRST_KEY: usize = 28;
const LAST_KEY: usize = 64;
const STRINGS: usize = LAST_KEY - FIRST_KEY + 1;

#[derive(Debug, Clone)]
struct SympatheticString {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    delay: f32,
    lp: f32,
    /// Loop gains with the dampers up (pedal down) and down.
    g_free: f32,
    g_damped: f32,
}

/// The undamped strings that ring along when the sustain pedal is down: a
/// tuned feedback comb filter per key, fed by the soundboard. With the
/// pedal up only a faint halo is left.
#[derive(Debug, Clone)]
pub struct Sympathetic {
    strings: Vec<SympatheticString>,
    sample_rate: f32,
    pedal: f32,
    input_gain: f32,
}

impl Default for Sympathetic {
    fn default() -> Self {
        Self {
            strings: Vec::new(),
            sample_rate: 48_000.0,
            pedal: 0.0,
            input_gain: 0.0,
        }
    }
}

/// The loop's low-pass: a one-pole that darkens each round trip.
const LOOP_LP: f32 = 0.45;

impl Sympathetic {
    /// Allocates the strings. Call off the audio thread.
    pub fn prepare(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate as f32;
        let lowest = 440.0 * ((FIRST_KEY as f32 - 69.0 - 0.5) / 12.0).exp2();
        let max_delay = (self.sample_rate / lowest) as usize + 4;
        let size = max_delay.next_power_of_two();
        self.strings = (0..STRINGS)
            .map(|_| SympatheticString {
                buf: vec![0.0; size],
                mask: size - 1,
                write: 0,
                delay: 100.0,
                lp: 0.0,
                g_free: 0.0,
                g_damped: 0.0,
            })
            .collect();
        self.reset();
    }

    pub fn reset(&mut self) {
        for s in &mut self.strings {
            s.buf.fill(0.0);
            s.lp = 0.0;
        }
        self.pedal = 0.0;
    }

    /// Tunes the strings to `model` (no allocation).
    pub fn set_model(&mut self, model: &PianoModel, tune_hz: f32, stretch: f32) {
        let sr = self.sample_rate;
        for (i, s) in self.strings.iter_mut().enumerate() {
            let key = (FIRST_KEY + i) as f32;
            let f =
                tune_hz * ((key - 69.0 + model.stretch_cents(key) * stretch / 100.0) / 12.0).exp2();
            // the loop low-pass adds about (1-a)/a samples of delay at low frequencies
            let lp_delay = (1.0 - LOOP_LP) / LOOP_LP;
            s.delay = (sr / f - lp_delay).clamp(2.0, (s.mask - 2) as f32);
            let loop_len = sr / f;
            let gain = |t60: f32| 10f32.powf(-3.0 * loop_len / (sr * t60));
            s.g_free = gain(model.resonance_s);
            s.g_damped = gain(0.08);
        }
        // a resonance peak of about 1 for a free string
        let g = self.strings.first().map_or(0.0, |s| s.g_free);
        self.input_gain = (1.0 - g) * 2.5;
    }

    /// Adds the strings' sound for `input` to `out_l`/`out_r`, scaled by
    /// `amount`. `pedal` is the sustain pedal, `0..=1` (half-pedalling works).
    pub fn process(
        &mut self,
        input: &[f32],
        pedal: f32,
        amount: f32,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        if self.strings.is_empty() {
            return;
        }
        // the dampers take a moment to lift and fall
        let frames = input.len() as f32;
        let k = 1.0 - (-frames / (0.03 * self.sample_rate)).exp();
        self.pedal += k * (pedal.clamp(0.0, 1.0) - self.pedal);
        let lift = self.pedal * self.pedal;
        let in_gain = self.input_gain;
        for (i, s) in self.strings.iter_mut().enumerate() {
            // interpolate the loop's decay time between damped and free
            let g = s.g_damped * (s.g_free / s.g_damped).powf(lift);
            let mask = s.mask;
            let d = s.delay;
            let di = d as usize;
            let frac = d - di as f32;
            let side = if i % 2 == 0 { (0.9, 0.45) } else { (0.45, 0.9) };
            let (gl, gr) = (side.0 * amount, side.1 * amount);
            for t in 0..input.len() {
                let a = s.buf[(s.write.wrapping_sub(di)) & mask];
                let b = s.buf[(s.write.wrapping_sub(di + 1)) & mask];
                let y = a + (b - a) * frac;
                s.lp += LOOP_LP * (y - s.lp);
                let v = input[t] * in_gain + g * s.lp;
                // flush tiny values so the loops never go denormal
                s.buf[s.write & mask] = if v.abs() < 1e-20 { 0.0 } else { v };
                s.write = s.write.wrapping_add(1);
                out_l[t] += s.lp * gl;
                out_r[t] += s.lp * gr;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model;

    #[test]
    fn body_is_stereo_and_unit_energy() {
        let [l, r] = body_ir(&model::concert_grand().body, 48_000.0);
        let e = |x: &[f32]| x.iter().map(|s| s * s).sum::<f32>();
        assert!(((e(&l) + e(&r)) / 2.0 - 1.0).abs() < 1e-3);
        let corr: f32 = l.iter().zip(&r).map(|(a, b)| a * b).sum::<f32>() / (e(&l) * e(&r)).sqrt();
        assert!(corr.abs() < 0.8, "left and right should differ: {corr}");
    }

    #[test]
    fn strings_ring_longer_with_the_pedal_down() {
        let m = model::concert_grand();
        let tail = |pedal: f32| {
            let mut s = Sympathetic::default();
            s.prepare(48_000.0);
            s.set_model(&m, 440.0, 1.0);
            let mut input = vec![0.0f32; 256];
            let (mut l, mut r) = (vec![0.0; 256], vec![0.0; 256]);
            // let the dampers settle
            for _ in 0..50 {
                s.process(&input, pedal, 1.0, &mut l, &mut r);
            }
            input[0] = 1.0;
            s.process(&input, pedal, 1.0, &mut l, &mut r);
            input[0] = 0.0;
            // the energy left half a second later
            let mut energy = 0.0;
            for block in 0..200 {
                l.fill(0.0);
                r.fill(0.0);
                s.process(&input, pedal, 1.0, &mut l, &mut r);
                if block >= 94 {
                    energy += l.iter().map(|x| x * x).sum::<f32>();
                }
            }
            energy
        };
        assert!(
            tail(1.0) > 1000.0 * tail(0.0),
            "{} vs {}",
            tail(1.0),
            tail(0.0)
        );
    }
}
