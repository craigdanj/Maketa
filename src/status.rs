//! What the audio thread shows the panel: output levels and the keys down.
//! Plain atomics, so neither side ever waits for the other.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

#[derive(Debug, Default)]
struct AtomicF32(AtomicU32);

impl AtomicF32 {
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }
    fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Relaxed);
    }
}

#[derive(Debug, Default)]
pub struct Status {
    peak_l: AtomicF32,
    peak_r: AtomicF32,
    held: [AtomicU64; 2],
    sustain: AtomicF32,
    soft: AtomicU32,
}

impl Status {
    /// Records a block of output's peaks.
    pub fn record(&self, left: &[f32], right: &[f32]) {
        let peak = |x: &[f32]| x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        self.peak_l.set(self.peak_l.get().max(peak(left)));
        self.peak_r.set(self.peak_r.get().max(peak(right)));
    }

    /// Peaks since the last call.
    pub fn take_peaks(&self) -> (f32, f32) {
        let p = (self.peak_l.get(), self.peak_r.get());
        self.peak_l.set(0.0);
        self.peak_r.set(0.0);
        p
    }

    /// The keys down, from MIDI or the panel.
    pub fn set_keys(&self, down: &[bool; 128]) {
        for (word, b) in self.held.iter().enumerate() {
            let mut v = 0u64;
            for i in 0..64 {
                if down[word * 64 + i] {
                    v |= 1 << i;
                }
            }
            b.store(v, Relaxed);
        }
    }

    /// Keys down.
    pub fn held(&self, into: &mut Vec<u8>) {
        into.clear();
        for (word, b) in self.held.iter().enumerate() {
            let v = b.load(Relaxed);
            for i in 0..64 {
                if v & (1 << i) != 0 {
                    into.push((word * 64 + i) as u8);
                }
            }
        }
    }

    pub fn set_pedals(&self, sustain: f32, soft: bool) {
        self.sustain.set(sustain);
        self.soft.store(soft as u32, Relaxed);
    }

    /// The sustain pedal (0..1) and whether the soft pedal is down.
    pub fn pedals(&self) -> (f32, bool) {
        (self.sustain.get(), self.soft.load(Relaxed) != 0)
    }
}
