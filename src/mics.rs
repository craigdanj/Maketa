//! Where the microphones are: tone, stereo width, the reflections they
//! catch (floor, walls) and how much of the room they hear.
//!
//! The soundboard's response ([`crate::body`]) is what a spaced pair just
//! over the open lid hears. Each position here reshapes that in real time,
//! so it can change while playing.

use ichos::params::ParamEnum;
use std::f32::consts::PI;

/// Microphone positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mic {
    /// A spaced pair inside the lid, over the strings: bright, wide, dry.
    Close,
    /// What the pianist hears: the lid reflects the highs away.
    Player,
    /// A pair a few metres out in front of the open lid.
    Classical,
    /// Far out in a hall: more room than piano.
    Hall,
}

impl Mic {
    pub const ALL: [Mic; 4] = [Mic::Close, Mic::Player, Mic::Classical, Mic::Hall];

    fn spec(self) -> MicSpec {
        match self {
            Mic::Close => MicSpec {
                low_db: 1.5,
                high_db: 2.0,
                air_hz: 20_000.0,
                width: 1.2,
                reflections: &[],
                room: 0.45,
                predelay_ms: 4.0,
            },
            Mic::Player => MicSpec {
                low_db: 0.5,
                high_db: -3.5,
                air_hz: 16_000.0,
                width: 0.8,
                reflections: &[(3.4, 3.9, 0.22)],
                room: 1.0,
                predelay_ms: 8.0,
            },
            Mic::Classical => MicSpec {
                low_db: 0.0,
                high_db: -1.0,
                air_hz: 13_000.0,
                width: 0.9,
                reflections: &[(5.6, 6.3, 0.28), (12.5, 15.1, 0.2)],
                room: 2.0,
                predelay_ms: 14.0,
            },
            Mic::Hall => MicSpec {
                low_db: -1.0,
                high_db: -2.5,
                air_hz: 9_000.0,
                width: 0.7,
                reflections: &[(9.0, 10.4, 0.3), (17.2, 22.8, 0.26), (26.0, 31.0, 0.2)],
                room: 3.5,
                predelay_ms: 24.0,
            },
        }
    }

    /// How much more (or less) room this position hears than the player.
    pub fn room(self) -> f32 {
        self.spec().room
    }

    /// Reverb predelay for this position (ms).
    pub fn predelay_ms(self) -> f32 {
        self.spec().predelay_ms
    }
}

impl ParamEnum for Mic {
    const NAMES: &'static [&'static str] = &["Close", "Player", "Classical", "Hall"];
    fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }
    fn index(self) -> usize {
        self as usize
    }
}

struct MicSpec {
    low_db: f32,
    high_db: f32,
    /// Air absorption: a gentle low-pass corner (Hz).
    air_hz: f32,
    width: f32,
    /// Reflections: (left ms, right ms, gain), each darker than the direct sound.
    reflections: &'static [(f32, f32, f32)],
    room: f32,
    predelay_ms: f32,
}

/// A biquad, direct form I.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl Biquad {
    fn shelf(sr: f32, hz: f32, db: f32, high: bool) -> Self {
        // RBJ shelving, slope 1
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * hz / sr;
        let (sn, cs) = w.sin_cos();
        let alpha = sn / 2.0 * 2f32.sqrt();
        let k = 2.0 * a.sqrt() * alpha;
        let (b0, b1, b2, a0, a1, a2) = if high {
            (
                a * ((a + 1.0) + (a - 1.0) * cs + k),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cs),
                a * ((a + 1.0) + (a - 1.0) * cs - k),
                (a + 1.0) - (a - 1.0) * cs + k,
                2.0 * ((a - 1.0) - (a + 1.0) * cs),
                (a + 1.0) - (a - 1.0) * cs - k,
            )
        } else {
            (
                a * ((a + 1.0) - (a - 1.0) * cs + k),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cs),
                a * ((a + 1.0) - (a - 1.0) * cs - k),
                (a + 1.0) + (a - 1.0) * cs + k,
                -2.0 * ((a - 1.0) + (a + 1.0) * cs),
                (a + 1.0) + (a - 1.0) * cs - k,
            )
        };
        Self {
            b: [b0 / a0, b1 / a0, b2 / a0],
            a: [a1 / a0, a2 / a0],
            ..Default::default()
        }
    }

    fn lowpass(sr: f32, hz: f32) -> Self {
        let w = 2.0 * PI * hz.min(0.45 * sr) / sr;
        let (sn, cs) = w.sin_cos();
        let alpha = sn / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b: [
                (1.0 - cs) / 2.0 / a0,
                (1.0 - cs) / a0,
                (1.0 - cs) / 2.0 / a0,
            ],
            a: [-2.0 * cs / a0, (1.0 - alpha) / a0],
            ..Default::default()
        }
    }

    /// Takes over another filter's settings, keeping this one's state.
    fn retune(&mut self, other: Self) {
        self.b = other.b;
        self.a = other.a;
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// Longest reflection delay (ms).
const MAX_DELAY_MS: f32 = 40.0;

/// The microphone stage for one stereo pair.
#[derive(Debug, Clone, Default)]
pub struct Mics {
    sr: f32,
    current: Option<Mic>,
    eq: [[Biquad; 3]; 2],
    width: f32,
    delay: [Vec<f32>; 2],
    pos: usize,
    taps: [(usize, usize, f32); 3],
    taps_used: usize,
    tap_lp: [[f32; 3]; 2],
    tap_coef: f32,
}

impl Mics {
    /// Allocates the delay lines. Off the audio thread.
    pub fn prepare(&mut self, sample_rate: f64) {
        self.sr = sample_rate as f32;
        let len = ((MAX_DELAY_MS * 1e-3 * self.sr) as usize + 2).next_power_of_two();
        self.delay = [vec![0.0; len], vec![0.0; len]];
        self.current = None;
        self.tap_coef = 1.0 - (-2.0 * PI * 2500.0 / self.sr).exp();
    }

    pub fn reset(&mut self) {
        for d in &mut self.delay {
            d.fill(0.0);
        }
        self.tap_lp = [[0.0; 3]; 2];
        for ch in &mut self.eq {
            for f in ch {
                f.x = [0.0; 2];
                f.y = [0.0; 2];
            }
        }
    }

    fn set(&mut self, mic: Mic) {
        if self.current == Some(mic) || self.delay[0].is_empty() {
            return;
        }
        self.current = Some(mic);
        let s = mic.spec();
        let sr = self.sr;
        for ch in &mut self.eq {
            ch[0].retune(Biquad::shelf(sr, 150.0, s.low_db, false));
            ch[1].retune(Biquad::shelf(sr, 3500.0, s.high_db, true));
            ch[2].retune(Biquad::lowpass(sr, s.air_hz));
        }
        self.width = s.width;
        self.taps_used = s.reflections.len().min(3);
        for (t, r) in self.taps.iter_mut().zip(s.reflections) {
            let ms = |m: f32| ((m.min(MAX_DELAY_MS) * 1e-3 * sr) as usize).max(1);
            *t = (ms(r.0), ms(r.1), r.2);
        }
    }

    /// Processes a stereo block in place, for `mic` with the stereo width
    /// control `width` (1 = as recorded).
    pub fn process(&mut self, mic: Mic, width: f32, left: &mut [f32], right: &mut [f32]) {
        self.set(mic);
        if self.delay[0].is_empty() {
            return;
        }
        let mask = self.delay[0].len() - 1;
        let side_gain = self.width * width;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (dl, dr) = (*l, *r);
            self.delay[0][self.pos] = dl;
            self.delay[1][self.pos] = dr;
            // reflections: each side hears the opposite side's sound too,
            // a little darker
            let (mut el, mut er) = (0.0, 0.0);
            for (i, &(tl, tr, g)) in self.taps[..self.taps_used].iter().enumerate() {
                let a = self.delay[1][(self.pos + mask + 1 - tl) & mask];
                let b = self.delay[0][(self.pos + mask + 1 - tr) & mask];
                self.tap_lp[0][i] += self.tap_coef * (a - self.tap_lp[0][i]);
                self.tap_lp[1][i] += self.tap_coef * (b - self.tap_lp[1][i]);
                el += g * self.tap_lp[0][i];
                er += g * self.tap_lp[1][i];
            }
            self.pos = (self.pos + 1) & mask;
            let (mut a, mut b) = (dl + el, dr + er);
            for f in &mut self.eq[0] {
                a = f.tick(a);
            }
            for f in &mut self.eq[1] {
                b = f.tick(b);
            }
            let (mid, side) = (0.5 * (a + b), 0.5 * (a - b) * side_gain);
            *l = mid + side;
            *r = mid - side;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energy(x: &[f32]) -> f32 {
        x.iter().map(|v| v * v).sum()
    }

    #[test]
    fn positions_differ_in_tone_and_width() {
        let run = |mic: Mic| {
            let mut m = Mics::default();
            m.prepare(48_000.0);
            // decorrelated noise, as a stereo piano gives
            let mut seed = 1u32;
            let mut noise = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
            };
            let (mut l, mut r): (Vec<f32>, Vec<f32>) =
                (0..48_000).map(|_| (noise(), noise())).unzip();
            m.process(mic, 1.0, &mut l, &mut r);
            let hf = |x: &[f32]| {
                energy(&x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()) / energy(x)
            };
            let side: Vec<f32> = l.iter().zip(&r).map(|(a, b)| a - b).collect();
            let mid: Vec<f32> = l.iter().zip(&r).map(|(a, b)| a + b).collect();
            (hf(&l), energy(&side) / energy(&mid))
        };
        let (close, player, hall) = (run(Mic::Close), run(Mic::Player), run(Mic::Hall));
        assert!(
            close.0 > player.0 && player.0 > hall.0,
            "brightness {close:?} {player:?} {hall:?}"
        );
        assert!(close.1 > player.1, "width");
        assert!(
            Mic::Hall.room() > Mic::Classical.room() && Mic::Classical.room() > Mic::Close.room()
        );
    }
}
