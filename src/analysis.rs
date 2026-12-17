//! Fitting a [`PianoModel`] to recordings of single piano notes.
//!
//! For each recording:
//!
//! 1. find the onset and the pitch (or take the key you give);
//! 2. find the partials in a long spectrum and fit the string's
//!    inharmonicity B to their frequencies (`(fₙ/n)² = F²(1 + B·n²)`);
//! 3. follow each partial's amplitude over time (heterodyne + smoothing) and
//!    fit the prompt and aftersound decays, and the unison beat rate;
//! 4. fit the hammer (strike point, felt corner and slope) to the partials'
//!    starting amplitudes; what the hammer can't explain, less the
//!    soundboard's own colour, becomes a timbre correction;
//! 5. cut the strings out of the first half-second (spectral masking around
//!    every partial) to keep the knock: hammer, action and case.
//!
//! [`fit_model`] then moves a base model towards what was measured. One
//! note gives a piano with that note's character everywhere; notes across
//! the range pin down how the piano changes from bass to treble.

use crate::body::{Body, band_power, radiation_ir, third_octaves};
use crate::engine::{MAX_CHUNK, MAX_PARTIALS, PianoVoice, PlayContext, Sympathetic, ZONES};
use crate::model::{KnockSample, LN_1000, PianoModel};
use crate::physics::Board;
use ichos::dsp::{Complex32, Fft};
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::sync::Arc;

/// Long spectrum for finding partials.
const PEAK_FFT: usize = 32_768;
/// How much of the start is kept for the knock (s).
const KNOCK_SECONDS: f32 = 0.5;

/// What was measured on one partial.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialFit {
    pub n: usize,
    pub freq: f32,
    /// Amplitude at the onset (prompt + aftersound).
    pub amp: f32,
    /// Mean amplitude 20-100 ms in: the attack as it's heard.
    pub early: f32,
    /// Decay rates (1/s), if the partial lasted long enough to measure.
    pub sigma_prompt: Option<f32>,
    pub sigma_after: Option<f32>,
    /// Aftersound share of `amp`.
    pub aftersound: Option<f32>,
    /// Beat rate of the aftersound (Hz), if it beats.
    pub beat_hz: Option<f32>,
}

/// What was measured on one note.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteFit {
    pub key: f32,
    /// Velocity the note was played at, as you described it.
    pub velocity: f32,
    pub f1: f32,
    pub b: f32,
    pub partials: Vec<PartialFit>,
    /// Aftersound T60 of the fundamental (s) and extra loss per kHz².
    pub sustain_t60: f32,
    pub hf_loss: f32,
    pub prompt_ratio: f32,
    pub aftersound: f32,
    pub unison_cents: Option<f32>,
    pub strike: f32,
    pub hammer_hz: f32,
    pub hammer_slope: f32,
    /// Partial levels the model can't explain (Hz, dB).
    pub residual: Vec<(f32, f32)>,
    /// The note without its strings, scaled for the engine.
    pub knock: Vec<f32>,
    pub sample_rate: u32,
    /// Length of the recording from the onset (s).
    pub seconds: f32,
    /// How the first partials decay together (see [`DecayShape`]).
    pub shape: DecayShape,
}

/// The decay of the first dozen partials together, each relative to its own
/// start. Beating between unison strings makes single partials' decays
/// unreliable; together they average out, and the engine's notes can be
/// measured the same way to compare like with like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayShape {
    /// Slope over the first 0.35 s (dB/s): the prompt sound.
    pub early_db_s: f32,
    /// Slope over the later half (dB/s): the aftersound.
    pub late_db_s: f32,
    /// Where the aftersound's line meets the start, below the start (dB).
    pub knee_db: f32,
    /// The later slope of the lowest three partials alone (dB/s).
    pub low_late_db_s: f32,
    /// How far the lowest three partials fall in their first second (dB).
    pub low_drop_db: f32,
    /// The lowest three partials' energy still to come 1, 2 and 4 s in,
    /// against the whole note's (dB; NaN too near the end of the recording).
    pub low_at: [f32; 3],
}

/// `noise` is the noise floor in the same units as `power`.
fn decay_shape(times: &[f32], power: &[f32], noise: f32, skip_s: f32) -> Option<DecayShape> {
    if power.is_empty() {
        return None;
    }
    let db: Vec<f32> = power.iter().map(|p| 10.0 * p.max(1e-14).log10()).collect();
    let start = times.iter().position(|&t| t >= skip_s)?;
    let top = db[start..(start + 3).min(db.len())]
        .iter()
        .fold(f32::MIN, |a, &b| a.max(b));
    // stop at 50 dB down, near the noise floor, or the end of the recording
    let floor_db = 10.0 * noise.max(1e-14).log10() + 8.0;
    let end = (start..db.len())
        .find(|&i| db[i] < (top - 50.0).max(floor_db))
        .unwrap_or(db.len() - 1);
    if times[end] - times[start] < 0.8 {
        return None;
    }
    let early: Vec<_> = (start..end)
        .filter(|&i| times[i] <= times[start] + 0.35)
        .map(|i| (times[i] as f64, db[i] as f64, 1.0))
        .collect();
    let late_from = times[start] + 0.5 * (times[end] - times[start]);
    let late: Vec<_> = (start..=end)
        .filter(|&i| times[i] >= late_from)
        .map(|i| (times[i] as f64, db[i] as f64, 1.0))
        .collect();
    let (_, early_slope) = fit_line(&early)?;
    let (intercept, late_slope) = fit_line(&late)?;
    Some(DecayShape {
        early_db_s: early_slope as f32,
        late_db_s: late_slope as f32,
        knee_db: intercept as f32 - top,
        low_late_db_s: late_slope as f32,
        low_drop_db: {
            let at = times
                .iter()
                .position(|&t| t >= times[start] + 1.0)
                .unwrap_or(end)
                .min(end);
            // average a few frames: beating wobbles single ones
            let lo = at.saturating_sub(2).max(start);
            let hi = (at + 3).min(db.len());
            db[lo..hi].iter().sum::<f32>() / (hi - lo) as f32 - top
        },
        low_at: {
            // the energy still to come from each moment on (Schroeder's
            // backward integral): beating averages out of it
            let mut edc = vec![0.0f64; end + 1 - start];
            let mut acc = 0.0f64;
            for i in (start..=end).rev() {
                acc += power[i] as f64;
                edc[i - start] = acc;
            }
            let first = edc[0].max(1e-30);
            [1.0f32, 2.0, 4.0].map(|t| {
                match (start..=end).find(|&i| times[i] - times[start] >= t) {
                    Some(i) if times[end] - times[start] >= t + 0.5 => {
                        (10.0 * (edc[i - start] / first).max(1e-30).log10()) as f32
                    }
                    _ => f32::NAN,
                }
            })
        },
    })
}

/// Mixes to mono.
pub fn to_mono(channels: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = channels.first() else {
        return Vec::new();
    };
    let n = channels.len() as f32;
    (0..first.len())
        .map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / n)
        .collect()
}

fn key_of(f: f32) -> f32 {
    69.0 + 12.0 * (f / 440.0).log2()
}

fn freq_of(key: f32) -> f32 {
    440.0 * ((key - 69.0) / 12.0).exp2()
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    Some(v[v.len() / 2])
}

/// Weighted least squares line through `(x, y, w)`: `(intercept, slope)`.
fn fit_line(points: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y, w) in points {
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }
    let det = sw * sxx - sx * sx;
    if points.len() < 2 || det.abs() < 1e-18 {
        return None;
    }
    let slope = (sw * sxy - sx * sy) / det;
    Some(((sy - slope * sx) / sw, slope))
}

/// [`fit_line`] that ignores outliers: refits without the points furthest
/// from the line (beating can throw single partials' decays far off).
fn robust_line(points: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
    let mut pts = points.to_vec();
    let mut line = fit_line(&pts)?;
    for _ in 0..4 {
        let resid: Vec<f32> = pts
            .iter()
            .map(|&(x, y, _)| (y - (line.0 + line.1 * x)).abs() as f32)
            .collect();
        let mad = median(resid.clone()).unwrap_or(0.0).max(0.01) as f64;
        let kept: Vec<_> = pts
            .iter()
            .zip(&resid)
            .filter(|(_, r)| (**r as f64) <= 2.5 * mad)
            .map(|(p, _)| *p)
            .collect();
        if kept.len() < 3 || kept.len() == pts.len() {
            break;
        }
        pts = kept;
        line = fit_line(&pts)?;
    }
    Some(line)
}

/// Magnitude spectrum of a Hann-windowed stretch: `(bins, Hz per bin)`.
fn spectrum(x: &[f32], start: usize, sr: f32) -> (Vec<f32>, f32) {
    let mut buf = vec![Complex32::default(); PEAK_FFT];
    let len = PEAK_FFT.min(x.len().saturating_sub(start));
    for (i, b) in buf.iter_mut().enumerate().take(len) {
        let w = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / len as f32).cos();
        b.re = x[start + i] * w;
    }
    let mut fft = Fft::new(PEAK_FFT).expect("valid size");
    fft.forward(&mut buf).expect("right length");
    let mags = buf[..PEAK_FFT / 2].iter().map(|c| c.norm()).collect();
    (mags, sr / PEAK_FFT as f32)
}

/// The strongest peak within `width` Hz of `f`: (Hz, magnitude), refined
/// by fitting a parabola to the log magnitudes around it.
fn peak_near(mags: &[f32], bin_hz: f32, f: f32, width: f32) -> Option<(f32, f32)> {
    let lo = ((f - width) / bin_hz).floor().max(1.0) as usize;
    let hi = (((f + width) / bin_hz).ceil() as usize).min(mags.len() - 2);
    if lo >= hi {
        return None;
    }
    let i = (lo..=hi).max_by(|&a, &b| mags[a].total_cmp(&mags[b]))?;
    if i == lo || i == hi || mags[i] <= 0.0 {
        return None; // the slope of something outside the window
    }
    let (a, b, c) = (
        mags[i - 1].max(1e-12).ln(),
        mags[i].ln(),
        mags[i + 1].max(1e-12).ln(),
    );
    let d = 0.5 * (a - c) / (a - 2.0 * b + c);
    let d = if d.is_finite() {
        d.clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(((i as f32 + d) * bin_hz, (b - 0.25 * (a - c) * d).exp()))
}

/// Median magnitude around `f`: the local noise floor.
fn floor_near(mags: &[f32], bin_hz: f32, f: f32) -> f32 {
    let lo = ((f * 0.85) / bin_hz) as usize;
    let hi = (((f * 1.15) / bin_hz) as usize)
        .min(mags.len() - 1)
        .max(lo + 1);
    median(mags[lo..hi].to_vec()).unwrap_or(0.0)
}

/// Guesses the fundamental from a harmonic sum over the spectrum.
fn detect_pitch(mags: &[f32], bin_hz: f32) -> Option<f32> {
    let mut best = (0.0f32, None);
    let mut key = 21.0f32;
    while key <= 108.0 {
        let f = freq_of(key);
        let mut score = 0.0;
        for n in 1..=8 {
            let h = f * n as f32;
            match peak_near(mags, bin_hz, h, f * 0.03 + bin_hz * 2.0) {
                Some((_, m)) => {
                    let floor = floor_near(mags, bin_hz, h).max(1e-12);
                    score += (m / floor).ln().clamp(0.0, 12.0);
                }
                // a missing harmonic says the true pitch is higher
                None => score -= 4.0,
            }
        }
        if score > best.0 {
            best = (score, Some(f));
        }
        key += 0.25;
    }
    best.1
}

/// Partial frequencies and starting magnitudes, and the fitted B and first
/// partial: `(partials, f1, b)`.
/// Partials found in a spectrum: (number, Hz, magnitude).
type Peaks = Vec<(usize, f32, f32)>;

fn find_partials(mags: &[f32], bin_hz: f32, f_guess: f32, sr: f32) -> Option<(Peaks, f32, f32)> {
    let top = 0.45 * sr;
    let (mut f0, mut b) = (f_guess, 0.0f32);
    let mut found: Vec<(usize, f32, f32)> = Vec::new();
    let mut misses = 0;
    for n in 1..=MAX_PARTIALS {
        let nf = n as f32;
        let predicted = f0 * nf * (1.0 + b * nf * nf).sqrt();
        if predicted > top {
            break;
        }
        let width = (0.25 * f0).min(predicted * 0.04).max(bin_hz * 3.0);
        match peak_near(mags, bin_hz, predicted, width) {
            Some((f, m)) if m > 6.0 * floor_near(mags, bin_hz, predicted) => {
                found.push((n, f, m));
                misses = 0;
            }
            _ => {
                misses += 1;
                if misses > 6 && n > 10 {
                    break;
                }
            }
        }
        // refit F and B as partials come in
        if found.len() >= 3 {
            let pts: Vec<_> = found
                .iter()
                .map(|&(n, f, m)| {
                    let n = n as f64;
                    (n * n, (f as f64 / n).powi(2), (m as f64).sqrt())
                })
                .collect();
            if let Some((a, s)) = fit_line(&pts) {
                if a > 0.0 {
                    f0 = a.sqrt() as f32;
                    b = (s / a).clamp(0.0, 0.05) as f32;
                }
            }
        }
    }
    if found.len() < 3 {
        return None;
    }
    // f0 is F, the ideal flexible string; the first partial is F·√(1+B)
    Some((found, f0 * (1.0 + b).sqrt(), b))
}

/// The amplitude envelope of the partial at `freq`: `(frame times, amplitudes)`.
fn envelope(x: &[f32], sr: f32, freq: f32, smooth_s: f32) -> (Vec<f32>, Vec<f32>) {
    let len = ((smooth_s * sr) as usize).max(8);
    let hop = (len / 4).max(1);
    // heterodyne to DC, then two passes of a moving average (a triangle)
    let w = TAU * freq as f64 / sr as f64;
    let (rc, rs) = (w.cos(), w.sin());
    let (mut pc, mut ps) = (1.0f64, 0.0f64);
    let mut base = Vec::with_capacity(x.len());
    for (i, &s) in x.iter().enumerate() {
        base.push((s as f64 * pc, -(s as f64) * ps));
        let npc = pc * rc - ps * rs;
        ps = pc * rs + ps * rc;
        pc = npc;
        if i % 4096 == 0 {
            let m = (pc * pc + ps * ps).sqrt();
            pc /= m;
            ps /= m;
        }
    }
    let average = |v: &[(f64, f64)]| {
        let mut out = Vec::with_capacity(v.len());
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &(a, b)) in v.iter().enumerate() {
            re += a;
            im += b;
            if i >= len {
                re -= v[i - len].0;
                im -= v[i - len].1;
            }
            out.push((re / len as f64, im / len as f64));
        }
        out
    };
    let smoothed = average(&average(&base));
    let mut times = Vec::new();
    let mut amps = Vec::new();
    // the two averages delay the envelope by `len` samples
    let mut i = len;
    while i < smoothed.len() {
        let (re, im) = smoothed[i];
        times.push((i - len) as f32 / sr);
        amps.push(2.0 * (re * re + im * im).sqrt() as f32);
        i += hop;
    }
    (times, amps)
}

/// Fits the prompt and aftersound decays to one envelope.
/// A partial's decays: prompt and aftersound rates, aftersound share, beat rate.
type Decay = (f32, f32, f32, Option<f32>);

fn fit_decay(times: &[f32], amps: &[f32], floor: f32, skip_s: f32) -> (f32, Option<Decay>) {
    // the start: the most the partial reaches in its first few frames
    let start = times.iter().position(|&t| t >= skip_s).unwrap_or(0);
    let amp0 = amps[..(start + 3).min(amps.len())]
        .iter()
        .fold(0.0f32, |a, &b| a.max(b));
    let usable_end = amps.iter().rposition(|&a| a > floor * 4.0).unwrap_or(0);
    if usable_end <= start + 8 || times[usable_end] - times[start] < 0.35 {
        return (amp0, None);
    }
    let span = times[usable_end] - times[start];
    let db = |a: f32| 20.0 * a.max(1e-12).log10();
    // aftersound: a straight line in dB over the later half
    let late_from = times[start] + 0.5 * span;
    let late: Vec<_> = (start..=usable_end)
        .filter(|&i| times[i] >= late_from)
        .map(|i| (times[i] as f64, db(amps[i]) as f64, 1.0))
        .collect();
    let Some((intercept, slope)) = fit_line(&late) else {
        return (amp0, None);
    };
    let sigma_after = (-slope * 10f64.ln() / 20.0).max(0.01) as f32;
    let after0 = 10f32.powf(intercept as f32 / 20.0);
    // beating: how often the late envelope crosses its fitted line
    let residual: Vec<f32> = late
        .iter()
        .map(|&(t, y, _)| (y - (intercept + slope * t)) as f32)
        .collect();
    let spread = (residual.iter().map(|r| r * r).sum::<f32>() / residual.len() as f32).sqrt();
    let beat = if spread > 0.6 && late.len() > 8 {
        let crossings = residual
            .windows(2)
            .filter(|w| w[0].signum() != w[1].signum())
            .count();
        let dur = (late[late.len() - 1].0 - late[0].0) as f32;
        let hz = crossings as f32 / (2.0 * dur);
        (hz > 0.05).then_some(hz)
    } else {
        None
    };
    // prompt: what's left over the aftersound early on
    let early: Vec<_> = (start..=usable_end)
        .filter(|&i| times[i] < late_from)
        .filter_map(|i| {
            let t = times[i];
            let rest = amps[i] - after0 * (-sigma_after * t).exp();
            (rest > 0.15 * amps[i]).then(|| (t as f64, (rest as f64).ln(), 1.0))
        })
        .collect();
    let (sigma_prompt, prompt0) = match fit_line(&early) {
        Some((a, s)) if early.len() >= 3 && -s > sigma_after as f64 * 1.5 => {
            ((-s) as f32, (a as f32).exp())
        }
        // no separate prompt sound: one decay throughout
        _ => (sigma_after * 4.0, (amp0 - after0).max(0.0)),
    };
    let total = (prompt0 + after0).max(1e-12);
    // the start as heard, never the fits' extrapolation back to it
    (
        amp0,
        Some((
            sigma_prompt,
            sigma_after,
            (after0 / total).clamp(0.0, 1.0),
            beat,
        )),
    )
}

/// The model's partial level shape (dB) with a given strike point and hammer.
/// (A simple stand-in for the physics, good enough to find where the
/// hammer strikes from the pattern of weak partials.)
fn shape_db(n: usize, f: f32, strike: f32, corner: f32, slope: f32) -> f32 {
    let nf = n as f32;
    let position = (std::f32::consts::PI * nf * strike).sin().abs().max(0.03);
    let hammer = 1.0 / (1.0 + (f / corner).powf(2.0 * slope)).sqrt();
    let r = f / 90.0;
    let radiation = r * r / (1.0 + r * r * r * r).sqrt();
    20.0 * (position / nf.powf(0.75) * hammer * radiation)
        .max(1e-9)
        .log10()
}

/// The soundboard's average colour (dB per band, from
/// [`third_octaves`]), so the timbre correction doesn't apply it twice.
fn board_colour(base: &PianoModel, sr: f32) -> Vec<f32> {
    let board = Board::modes_only(base);
    let [l, _] = radiation_ir(base, &board, 1, sr);
    let power: Vec<f32> = band_power(&l, sr)
        .into_iter()
        .map(|p| 10.0 * p.max(1e-12).log10())
        .collect();
    let mean = power.iter().sum::<f32>() / power.len() as f32;
    power.into_iter().map(|p| p - mean).collect()
}

/// Where the note starts: the first 5 ms stretch at a quarter of the
/// loudest, then back to where the rise began. (A fixed threshold on single
/// samples trips on background noise before quiet notes.)
fn onset(samples: &[f32], sr: f32) -> usize {
    let win = ((0.005 * sr) as usize).max(1);
    let rms: Vec<f32> = samples
        .chunks(win)
        .map(|c| (c.iter().map(|s| s * s).sum::<f32>() / c.len() as f32).sqrt())
        .collect();
    let top = rms.iter().fold(0.0f32, |a, &b| a.max(b));
    let mut i = rms.iter().position(|&r| r >= 0.25 * top).unwrap_or(0);
    let limit = i.saturating_sub(8);
    while i > limit && rms[i - 1] < rms[i] && rms[i - 1] > 0.03 * top {
        i -= 1;
    }
    (i * win).saturating_sub((0.002 * sr) as usize)
}

/// Measures one recorded note. `key` if you know it (else it's detected),
/// `velocity` (0..1) how hard it was played.
pub fn analyse_note(
    samples: &[f32],
    sample_rate: u32,
    key: Option<f32>,
    velocity: f32,
    base: &PianoModel,
) -> Result<NoteFit, String> {
    let sr = sample_rate as f32;
    let peak = samples.iter().fold(0.0f32, |a, &s| a.max(s.abs()));
    if peak < 1e-4 {
        return Err("the recording is silent".into());
    }
    let onset = onset(samples, sr);
    let x = &samples[onset..];
    if (x.len() as f32) < 1.0 * sr {
        return Err("the note must ring for at least a second".into());
    }

    // ---- pitch and inharmonicity
    let (mags, bin_hz) = spectrum(x, (0.03 * sr) as usize, sr);
    let f_guess = match key {
        Some(k) => freq_of(k),
        None => detect_pitch(&mags, bin_hz).ok_or("couldn't find the pitch")?,
    };
    let (found, f1, b) = find_partials(&mags, bin_hz, f_guess, sr)
        .ok_or("couldn't find the partials: is it a single piano note?")?;
    let key = key.unwrap_or_else(|| key_of(f1).round());

    // ---- decays
    let smooth = (0.01f32).max(3.0 / f1).min(0.12);
    let mut partials = Vec::new();
    // the first partials' envelopes, each relative to its start, summed
    let mut shape: Vec<f32> = Vec::new();
    let mut shape_times: Vec<f32> = Vec::new();
    let mut shape_count = 0;
    let mut low: Vec<f32> = Vec::new();
    // and their noise floors, on the same scale
    let (mut shape_noise, mut low_noise) = (0.0f32, 0.0f32);
    for &(n, f, _) in &found {
        let (times, amps) = envelope(x, sr, f, smooth);
        if amps.is_empty() {
            continue;
        }
        // the noise floor near this partial: what's between it and the next
        let (_, between) = envelope(x, sr, f + 0.5 * f1, smooth);
        let floor = median(between[between.len() * 2 / 3..].to_vec())
            .unwrap_or(0.0)
            .max(1e-7);
        let (amp, decay) = fit_decay(&times, &amps, floor, smooth);
        let early = {
            let v: Vec<f32> = times
                .iter()
                .zip(&amps)
                .filter(|(t, _)| (0.02..=0.1).contains(*t))
                .map(|(_, a)| *a)
                .collect();
            if v.is_empty() {
                amps[0]
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        if shape_count < 12 && amp > floor * 30.0 {
            if shape.is_empty() {
                shape = vec![0.0; amps.len()];
                shape_times = times.clone();
            }
            for (s, a) in shape.iter_mut().zip(&amps) {
                *s += (a / amp).powi(2);
            }
            shape_noise += (floor / amp).powi(2);
            if shape_count < 3 {
                low.resize(amps.len(), 0.0);
                for (s, a) in low.iter_mut().zip(&amps) {
                    *s += (a / amp).powi(2);
                }
                low_noise += (floor / amp).powi(2);
            }
            shape_count += 1;
        }
        let (sigma_prompt, sigma_after, aftersound, beat_hz) = match decay {
            Some((p, a, w, beat)) => (Some(p), Some(a), Some(w), beat),
            None => (None, None, None, None),
        };
        partials.push(PartialFit {
            n,
            freq: f,
            amp,
            early,
            sigma_prompt,
            sigma_after,
            aftersound,
            beat_hz,
        });
    }
    if partials.is_empty() {
        return Err("no partial could be followed".into());
    }
    let mut envelope_shape = decay_shape(&shape_times, &shape, shape_noise, smooth)
        .ok_or("the note is too short to measure how it decays")?;
    // the lowest partials alone say most about the strings' own sustain
    if let Some(low) = decay_shape(&shape_times, &low, low_noise, smooth) {
        envelope_shape.low_late_db_s = low.late_db_s;
        envelope_shape.low_drop_db = low.low_drop_db;
        envelope_shape.low_at = low.low_at;
    }

    // ---- decay model: σ(f) = σ₁ + hf·(f/1 kHz)²
    let decays: Vec<_> = partials
        .iter()
        .filter_map(|p| {
            p.sigma_after.map(|s| {
                let khz = p.freq as f64 * 1e-3;
                (khz * khz, s as f64, (p.amp as f64).sqrt())
            })
        })
        .collect();
    let (sigma1, hf_loss) = match robust_line(&decays) {
        Some((a, s)) if decays.len() >= 3 && a > 0.0 => (a as f32, (s as f32).max(0.0)),
        _ => {
            let s = partials
                .iter()
                .find_map(|p| p.sigma_after)
                .ok_or("the note died away too fast to measure its decay")?;
            (s, base.hf_loss)
        }
    };
    let first = |f: &dyn Fn(&PartialFit) -> Option<f32>| {
        median(partials.iter().take(16).filter_map(f).collect())
    };
    let prompt_ratio = first(&|p| Some(p.sigma_after? / p.sigma_prompt?))
        .unwrap_or(0.15)
        .clamp(0.03, 0.6);
    let aftersound = first(&|p| p.aftersound).unwrap_or(0.2).clamp(0.03, 0.6);
    let unison_cents =
        first(&|p| Some(1200.0 * (1.0 + p.beat_hz? / p.freq).log2())).map(|c| c.clamp(0.05, 25.0));

    // ---- hammer: strike point, corner and slope that best explain the
    // levels, once the soundboard's own colour is taken out
    let colour = board_colour(base, sr);
    let colour_at = |f: f32| crate::body::band_at(&colour, f);
    let measured: Vec<(usize, f32, f32)> = partials
        .iter()
        .map(|p| {
            (
                p.n,
                p.freq,
                20.0 * p.amp.max(1e-12).log10() - colour_at(p.freq),
            )
        })
        .collect();
    let loudest = measured.iter().fold(f32::MIN, |a, m| a.max(m.2));
    let usable: Vec<_> = measured
        .iter()
        .filter(|m| m.2 > loudest - 60.0)
        .copied()
        .collect();
    let error = |strike: f32, corner: f32, slope: f32| {
        let diffs: Vec<f32> = usable
            .iter()
            .map(|&(n, f, db)| db - shape_db(n, f, strike, corner, slope))
            .collect();
        let offset = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let err = diffs.iter().map(|d| (d - offset).powi(2)).sum::<f32>();
        (err, offset)
    };
    // the strike point shows only in the pattern of weak partials: with
    // fewer than ten partials, keep the base piano's
    let strikes: Vec<f32> = if usable.len() >= 10 {
        (0..=36).map(|i| 0.08 + 0.0025 * i as f32).collect()
    } else {
        vec![base.strike]
    };
    let mut best = (f32::MAX, base.strike, 1500.0, 2.0);
    for &strike in &strikes {
        for c in 0..48 {
            let corner = 150.0 * (c as f32 / 6.0).exp2();
            for slope in [1.2, 1.6, 2.0, 2.4, 2.8, 3.2] {
                let (e, _) = error(strike, corner, slope);
                if e < best.0 {
                    best = (e, strike, corner, slope);
                }
            }
        }
    }
    let (_, strike, hammer_hz, hammer_slope) = best;
    let (_, offset) = error(strike, hammer_hz, hammer_slope);

    // ---- what the hammer can't explain becomes a timbre correction
    let residual: Vec<(f32, f32)> = third_octaves()
        .iter()
        .filter_map(|&c| {
            let near: Vec<f32> = usable
                .iter()
                .filter(|m| (m.1 / c).log2().abs() <= 1.0 / 3.0)
                .map(|&(n, f, db)| db - shape_db(n, f, strike, hammer_hz, hammer_slope) - offset)
                .collect();
            (!near.is_empty()).then(|| {
                let mean = near.iter().sum::<f32>() / near.len() as f32;
                (c, mean.clamp(-12.0, 12.0))
            })
        })
        .collect();

    // ---- knock: the start with every partial masked out
    let string_energy = partials.iter().map(|p| p.amp * p.amp).sum::<f32>().sqrt();
    let mut knock = knock(x, sr, &partials);
    // stored relative to the strings' level, and to the engine's knock
    // scaling at this velocity (see `PianoVoice::start_note`)
    let v = velocity.clamp(0.05, 1.0);
    let scale = 1.0 / (string_energy.max(1e-9) * v.sqrt() * (v / 0.75).sqrt());
    for s in &mut knock {
        *s *= scale;
    }

    Ok(NoteFit {
        key,
        velocity,
        f1,
        b,
        partials,
        sustain_t60: LN_1000 / sigma1.max(1e-3),
        hf_loss,
        prompt_ratio,
        aftersound,
        unison_cents,
        strike,
        hammer_hz,
        hammer_slope,
        residual,
        knock,
        sample_rate,
        seconds: x.len() as f32 / sr,
        shape: envelope_shape,
    })
}

/// The first half-second of `x` with the partials removed: STFT, zero the
/// bins around every partial, overlap-add back.
fn knock(x: &[f32], sr: f32, partials: &[PartialFit]) -> Vec<f32> {
    const N: usize = 2048;
    const HOP: usize = N / 4;
    let len = ((KNOCK_SECONDS * sr) as usize).min(x.len());
    let mut out = vec![0.0f32; len + N];
    let mut norm = vec![0.0f32; len + N];
    let window: Vec<f32> = (0..N)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos())
        .collect();
    let bin_hz = sr / N as f32;
    let mut mask = vec![1.0f32; N / 2 + 1];
    for p in partials {
        let centre = p.freq / bin_hz;
        let width = (centre * 0.006).max(2.5);
        let lo = (centre - width).floor().max(0.0) as usize;
        let hi = ((centre + width).ceil() as usize).min(N / 2);
        for m in &mut mask[lo..=hi] {
            *m = 0.0;
        }
    }
    let mut fft = Fft::new(N).expect("valid size");
    let mut buf = vec![Complex32::default(); N];
    let mut start = 0;
    while start < len {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = Complex32::new(x.get(start + i).copied().unwrap_or(0.0) * window[i], 0.0);
        }
        fft.forward(&mut buf).expect("right length");
        for k in 0..N {
            let m = mask[if k <= N / 2 { k } else { N - k }];
            buf[k] *= m;
        }
        fft.inverse(&mut buf).expect("right length");
        for i in 0..N {
            out[start + i] += buf[i].re / N as f32 * window[i];
            norm[start + i] += window[i] * window[i];
        }
        start += HOP;
    }
    out.truncate(len);
    for (o, n) in out.iter_mut().zip(&norm) {
        if *n > 1e-3 {
            *o /= n;
        }
    }
    // fade out over the last fifth
    let fade = len / 5;
    for (i, o) in out[len - fade..].iter_mut().enumerate() {
        *o *= 1.0 - i as f32 / fade as f32;
    }
    out
}

/// Moves `base` towards what `notes` measured.
pub fn fit_model(base: &PianoModel, name: &str, notes: &[NoteFit]) -> PianoModel {
    let mut m = base.clone();
    m.name = name.to_string();
    if notes.is_empty() {
        return m;
    }
    // inharmonicity: shift each anchor by the nearby notes' differences
    let anchors = [21.0, base.inharmonicity_min_key, 108.0];
    for (a, &k) in anchors.iter().enumerate() {
        let (mut sum, mut wsum) = (0.0, 0.0);
        for n in notes {
            let delta = n.b.max(1e-7).log10() - base.inharmonicity(n.key).log10();
            let w = 1.0 / (1.0 + ((n.key - k) / 12.0).powi(2));
            sum += w * delta;
            wsum += w;
        }
        m.inharmonicity[a] += sum / wsum;
    }
    // the sustain starts from the base piano's: a raw decay reading off a
    // beating note is too rough to start from (calibrate sets it)
    let med = |f: &dyn Fn(&NoteFit) -> Option<f32>| median(notes.iter().filter_map(f).collect());
    let within = |v: f32, base: f32, by: f32| v.clamp(base / by, base * by);
    // each note's reading, as the loss it implies at middle C
    if let Some(v) = med(&|n| Some(n.hf_loss * base.hf_loss / base.hf_loss_at(n.key).max(1e-9))) {
        // real pianos vary a lot here: let the measurement through
        m.hf_loss = v.clamp(base.hf_loss / 8.0, base.hf_loss * 3.0);
    }

    // beat rates read off a few seconds are too rough to trust over the
    // base piano's unison tuning unless they agree across notes
    if notes.len() >= 3 {
        if let Some(v) = med(&|n| n.unison_cents) {
            m.unison_cents = within(v, base.unison_cents, 2.0);
        }
    }
    if let Some(v) = med(&|n| Some(n.strike)) {
        m.strike = v;
    }
    // octave stretch: how far each note sits from equal temperament, less
    // a common offset (the recording's concert pitch)
    if notes.len() >= 2 {
        let shape = |k: f32| base.stretch_cents(k) / base.stretch.max(1e-3);
        let pts: Vec<(f64, f64, f64)> = notes
            .iter()
            .map(|n| {
                (
                    shape(n.key) as f64,
                    (1200.0 * (n.f1 / freq_of(n.key)).log2()) as f64,
                    1.0,
                )
            })
            .collect();
        let spread = pts.iter().map(|p| p.0).fold(f64::MIN, f64::max)
            - pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
        if spread > 2.0 {
            if let Some((_, s)) = fit_line(&pts) {
                m.stretch = (s as f32).clamp(0.0, 3.0);
            }
        }
    }
    // the knock of the note nearest middle C
    if let Some(n) = notes
        .iter()
        .filter(|n| !n.knock.is_empty())
        .min_by(|a, b| (a.key - 60.0).abs().total_cmp(&(b.key - 60.0).abs()))
    {
        m.knock_sample = Some(Arc::new(KnockSample {
            sample_rate: n.sample_rate,
            key: n.key,
            samples: n.knock.clone(),
        }));
    }
    calibrate(&mut m, base, notes);
    // a piano whose strings hand their energy to the board faster moves its
    // bridge more, and would ring its duplex louder against its notes than
    // the base piano does; keep that balance as the base piano's
    let keep = (base.coupling / m.coupling.max(1e-3)).min(1.0);
    m.duplex *= keep;
    m.duplex_tenor *= keep;
    m
}

/// What the engine plays for `key` at `velocity` with model `m`: the
/// bridge force alone, mono.
pub fn engine_note(
    m: &PianoModel,
    key: f32,
    velocity: f32,
    sample_rate: u32,
    seconds: f32,
) -> Vec<f32> {
    let board = Board::new(m);
    crate::engine::bridge_force(
        m,
        &board,
        key.round().clamp(0.0, 127.0) as u8,
        velocity,
        sample_rate as f32,
        (seconds * sample_rate as f32) as usize,
    )
}

/// What the whole piano plays for `key` at `velocity` with model `m`
/// (strings, knock and soundboard, no room or sympathetic strings), mono:
/// the sound to compare with a recording.
pub fn piano_note(
    m: &PianoModel,
    key: f32,
    velocity: f32,
    sample_rate: u32,
    seconds: f32,
) -> Vec<f32> {
    match Body::build(m, sample_rate as f32) {
        Ok(mut body) => render_note(m, &mut body, key, velocity, sample_rate, seconds),
        Err(_) => Vec::new(),
    }
}

/// [`piano_note`] with a board already built (any board of the same piano:
/// the level doesn't matter to the analysis).
fn render_note(
    m: &PianoModel,
    body: &mut Body,
    key: f32,
    velocity: f32,
    sample_rate: u32,
    seconds: f32,
) -> Vec<f32> {
    body.reset();
    let sr = sample_rate as f32;
    let knock = m
        .knock_sample
        .as_ref()
        .map(|k| ichos::io::resample(&k.samples, k.sample_rate, sample_rate));
    let Body {
        board,
        voicing,
        zones,
    } = body;
    let ctx = PlayContext {
        model: m,
        board,
        sample_rate: sr,
        knock: knock.as_deref(),
        hardness: 1.0,
        dynamics: 1.0,
        touch: 1.0,
        sustain: 1.0,
        unison: 1.0,
        stretch: 1.0,
        coupling: 1.0,
        mechanics: 1.0,
        una_corda: false,
        tune: 1.0,
        voicing,
        level: 1.0,
    };
    let mut voice = PianoVoice::new(0);
    voice.strike_now(key.round().clamp(0.0, 127.0) as u8, freq_of(key), velocity);
    // the other strings and the duplex ring along, as in the instrument
    let mut free = Sympathetic::default();
    free.prepare(sr as f64);
    free.tune(m, board, 1.0, 1.0, 1.0, 0);
    let played = key.round() as usize;
    free.set_dampers(m, |k| if k == played { 2.0 } else { 1.0 });
    let frames = (seconds * sr) as usize;
    let mut out = vec![0.0f32; frames];
    let mut start = 0;
    while start < frames {
        let n = (frames - start).min(MAX_CHUNK);
        let mut z = [[0.0f32; MAX_CHUNK]; ZONES];
        let mut drive = [0.0f32; MAX_CHUNK];
        let mut direct = [0.0f32; MAX_CHUNK];
        {
            let [a, b, c] = &mut z;
            voice.render(
                &ctx,
                &mut [&mut a[..n], &mut b[..n], &mut c[..n]],
                &mut drive[..n],
                &mut direct[..n],
            );
            free.process(
                &drive[..n],
                m.resonance,
                &mut [&mut a[..n], &mut b[..n], &mut c[..n]],
            );
        }
        for (conv, zone) in zones.iter_mut().zip(&z) {
            let (mut l, mut r) = ([0.0f32; MAX_CHUNK], [0.0f32; MAX_CHUNK]);
            conv.process(&zone[..n], &mut [&mut l[..n], &mut r[..n]]);
            for i in 0..n {
                out[start + i] += 0.5 * (l[i] + r[i]);
            }
        }
        for i in 0..n {
            out[start + i] += direct[i] * std::f32::consts::FRAC_1_SQRT_2;
        }
        start += n;
    }
    out
}

/// Analysis by synthesis for the sustain. What the analyser measures isn't
/// exactly what the model's numbers say (unison beating and the soundboard
/// both change how a decay looks), so play each note with the whole piano,
/// measure it the same way as the recording, and correct the sustain by the
/// difference. (The split between prompt sound and aftersound is too
/// tangled up with beating to pin down from a few notes; it keeps the base
/// piano's, scaled by what was measured.)
fn calibrate(m: &mut PianoModel, base: &PianoModel, notes: &[NoteFit]) {
    if notes.is_empty() {
        return;
    }
    m.timbre.clear();
    m.timbre_by_key.clear();
    let sr = notes[0].sample_rate;
    let Ok(mut body) = Body::build(m, sr as f32) else {
        return;
    };
    // brightness: how much the partials' attack levels in `a` exceed those
    // in `b`, per octave of partial number (dB/oct), over the partials both
    // have. An energy-weighted mean frequency hardly sees the upper
    // partials, so it left fitted pianos with too soft a hammer.
    let brighter_by = |a: &NoteFit, b: &NoteFit| {
        // the partials that are heard: within 40 dB of the strongest
        let top = a.partials.iter().map(|p| p.early).fold(0.0f32, f32::max);
        // weighted by how loud each is in the recording: the strongest
        // partials set how bright a note sounds
        let pts: Vec<(f64, f64, f64)> = a
            .partials
            .iter()
            .filter(|p| p.early > top * 0.01 && p.n <= 24)
            .filter_map(|p| {
                let q = b.partials.iter().find(|q| q.n == p.n)?;
                let d = 20.0 * (p.early.max(1e-12) / q.early.max(1e-12)).log10();
                Some(((p.n as f64).log2(), d as f64, (p.early / top) as f64))
            })
            .collect();
        if pts.len() < 3 {
            return None;
        }
        let w: f64 = pts.iter().map(|p| p.2).sum();
        let (mx, my) = (
            pts.iter().map(|p| p.0 * p.2).sum::<f64>() / w,
            pts.iter().map(|p| p.1 * p.2).sum::<f64>() / w,
        );
        let sxy: f64 = pts.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
        let sxx: f64 = pts.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
        (sxx > 1e-9).then(|| (sxy / sxx) as f32)
    };
    let play = |m: &PianoModel, body: &mut Body, n: &NoteFit| {
        let x = render_note(m, body, n.key, n.velocity, sr, n.seconds.clamp(1.5, 10.0));
        analyse_note(&x, sr, Some(n.key), n.velocity, m).ok()
    };
    for _ in 0..14 {
        // per note: how much louder the recording is than the piano at 2 and
        // 4 s (sustain), and how much brighter it starts (hammer hardness)
        let (mut late, mut early, mut brighter) = (Vec::new(), Vec::new(), Vec::new());
        for n in notes {
            let Some(e) = play(m, &mut body, n) else {
                continue;
            };
            let (r, p) = (n.shape.low_at, e.shape.low_at);
            let d: Vec<f32> = [1, 2]
                .iter()
                .map(|&i| r[i] - p[i])
                .filter(|d| d.is_finite())
                .collect();
            if !d.is_empty() {
                late.push((n.key, d.iter().sum::<f32>() / d.len() as f32));
            }
            if (r[0] - p[0]).is_finite() {
                early.push(r[0] - p[0]);
            }
            if let Some(d) = brighter_by(n, &e) {
                brighter.push(((n.key - 60.0) / 12.0, d));
            }
        }
        // sustain by key: a level at middle C plus a slope each side, so the
        // treble and bass can decay faster or slower than the base piano's
        if !late.is_empty() {
            // 10 dB short → sustain ×1.7
            let pts: Vec<(f32, f32)> = late
                .iter()
                .map(|&(k, d)| ((k - 60.0) / 12.0, 0.75 * (d / 10.0).clamp(-1.0, 1.0)))
                .collect();
            let (a, bass, treble) = piecewise_fit(&pts);
            m.sustain = (m.sustain * a.exp2()).clamp(base.sustain / 4.0, base.sustain * 4.0);
            let retune = |octaves: f32, slope: f32| (1.0 / (1.0 / octaves - slope)).clamp(0.6, 8.0);
            if bass != 0.0 {
                m.sustain_bass_octaves = retune(m.sustain_bass_octaves, bass);
            }
            if treble != 0.0 {
                m.sustain_treble_octaves = retune(m.sustain_treble_octaves, treble);
            }
        }
        if let Some(d) = median(early) {
            // louder a second in than the piano: it loses less to the board
            m.coupling = (m.coupling * (-0.5 * d.clamp(-10.0, 10.0) / 10.0).exp2())
                .clamp(base.coupling / 6.0, (base.coupling * 4.0).min(4.0));
        }
        if !brighter.is_empty() {
            // a harder hammer tilts the partials up: about 3 dB per octave
            // for each doubling of its stiffness. Fitted like the sustain,
            // as a level at middle C and a slope each side (a damped step),
            // since one piano's bass can be voiced softer and its treble
            // harder than another's.
            let pts: Vec<(f32, f32)> = brighter
                .iter()
                .map(|&(x, d)| (x, (0.5 * d / 3.0).clamp(-0.5, 0.5)))
                .collect();
            let (a, bass, treble) = piecewise_fit(&pts);
            m.hammer_hardness = (m.hammer_hardness * a.exp2())
                .clamp(base.hammer_hardness / 40.0, base.hammer_hardness * 40.0);
            let log2 = std::f32::consts::LOG10_2;
            m.hammer_k_slope_bass = (m.hammer_k_slope_bass + log2 * bass).clamp(-1.0, 1.5);
            m.hammer_k_slope_treble = (m.hammer_k_slope_treble + log2 * treble).clamp(-1.0, 1.5);
        }
    }
    // timbre: what's left between each recorded partial and the piano's,
    // per key (dynamics of one key averaged), by third-octave band
    let mut by_key: Vec<(f32, Vec<Vec<f32>>)> = Vec::new();
    for n in notes {
        let Some(e) = play(m, &mut body, n) else {
            continue;
        };
        let diffs: Vec<(f32, f32)> = n
            .partials
            .iter()
            .filter_map(|p| {
                let q = e.partials.iter().find(|q| q.n == p.n)?;
                Some((p.freq, 20.0 * (p.amp / q.amp.max(1e-12)).max(1e-12).log10()))
            })
            .collect();
        if diffs.len() < 3 {
            continue;
        }
        let mean = diffs.iter().map(|d| d.1).sum::<f32>() / diffs.len() as f32;
        let slot = match by_key.iter_mut().position(|(k, _)| *k == n.key) {
            Some(i) => i,
            None => {
                by_key.push((n.key, vec![Vec::new(); third_octaves().len()]));
                by_key.len() - 1
            }
        };
        for (b, c) in third_octaves().iter().enumerate() {
            for &(f, d) in &diffs {
                if (f / c).log2().abs() <= 1.0 / 6.0 {
                    by_key[slot].1[b].push(d - mean);
                }
            }
        }
    }
    by_key.sort_by(|a, b| a.0.total_cmp(&b.0));
    m.timbre_by_key = by_key
        .into_iter()
        .map(|(k, bands)| {
            let curve = third_octaves()
                .iter()
                .zip(&bands)
                .filter(|(_, v)| !v.is_empty())
                .map(|(&c, v)| {
                    (
                        c,
                        (v.iter().sum::<f32>() / v.len() as f32).clamp(-15.0, 15.0),
                    )
                })
                .collect();
            (k, curve)
        })
        .filter(|(_, c): &(f32, Vec<(f32, f32)>)| !c.is_empty())
        .collect();
}

/// Fits `y = a + bass·min(x, 0) + treble·max(x, 0)` to `(x, y)` by least
/// squares, leaving a slope at 0 when no point is on its side.
#[allow(clippy::needless_range_loop)]
fn piecewise_fit(points: &[(f32, f32)]) -> (f32, f32, f32) {
    let has_bass = points.iter().any(|p| p.0 < -0.25);
    let has_treble = points.iter().any(|p| p.0 > 0.25);
    let cols = |x: f32| {
        [
            1.0,
            if has_bass { x.min(0.0) } else { 0.0 },
            if has_treble { x.max(0.0) } else { 0.0 },
        ]
    };
    // normal equations, 3×3, with a little ridge so missing sides stay at 0
    let mut ata = [[0.0f64; 3]; 3];
    let mut aty = [0.0f64; 3];
    for &(x, y) in points {
        let c = cols(x);
        for i in 0..3 {
            aty[i] += (c[i] * y) as f64;
            for j in 0..3 {
                ata[i][j] += (c[i] * c[j]) as f64;
            }
        }
    }
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += 1e-3;
    }
    // Gaussian elimination
    let mut a = ata;
    let mut b = aty;
    for i in 0..3 {
        let p = a[i][i];
        for j in (i + 1)..3 {
            let f = a[j][i] / p;
            for k in i..3 {
                a[j][k] -= f * a[i][k];
            }
            b[j] -= f * b[i];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let s: f64 = ((i + 1)..3).map(|k| a[i][k] * x[k]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    (x[0] as f32, x[1] as f32, x[2] as f32)
}

/// A readable summary of one note's measurements: the ones a single note
/// can be trusted for.
pub fn report(fit: &NoteFit, base: &PianoModel) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "key {} ({:.2} Hz), {} partials",
        fit.key,
        fit.f1,
        fit.partials.len()
    );
    let _ = writeln!(
        s,
        "  inharmonicity B   {:.2e}  (base piano {:.2e})",
        fit.b,
        base.inharmonicity(fit.key)
    );
    let _ = writeln!(
        s,
        "  decay             {:.1} dB/s at first, {:.1} dB/s later",
        -fit.shape.early_db_s, -fit.shape.low_late_db_s
    );
    let _ = writeln!(
        s,
        "  hammer            strikes at 1/{:.1} of the string, corner {:.0} Hz",
        1.0 / fit.strike,
        fit.hammer_hz
    );
    let _ = writeln!(
        s,
        "  knock             {} ms kept",
        fit.knock.len() * 1000 / fit.sample_rate as usize
    );
    s
}

/// A readable summary of a fitted piano against the one it started from.
pub fn model_report(fitted: &PianoModel, base: &PianoModel) -> String {
    let mut s = format!(
        "{} (from the {}):
",
        fitted.name, base.name
    );
    for (key, name) in [(36.0, "C2"), (60.0, "C4"), (84.0, "C6")] {
        let _ = writeln!(
            s,
            "  {name}: B {:.2e} (base {:.2e}), string sustain {:.1} s (base {:.1} s)",
            fitted.inharmonicity(key),
            base.inharmonicity(key),
            fitted.sustain_t60(key),
            base.sustain_t60(key),
        );
    }
    let _ = writeln!(
        s,
        "  hammers {:.2}× as hard, strike point 1/{:.1}, timbre measured at {} keys, {}",
        fitted.hammer_hardness / base.hammer_hardness,
        1.0 / fitted.strike,
        fitted.timbre_by_key.len(),
        if fitted.knock_sample.is_some() {
            "recorded knock"
        } else {
            "modelled knock"
        }
    );
    s
}
