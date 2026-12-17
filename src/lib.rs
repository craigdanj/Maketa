//! Ichos Piano: a physically modelled acoustic piano.
//!
//! No samples: every note is simulated from a physical description of the
//! piano ([`model::PianoModel`]):
//!
//! - **Hammers and strings** ([`engine`]): a felt hammer, simulated while it
//!   touches the strings, sets the strings' modes ringing; the 2–3 strings
//!   of a note are coupled through the bridge, which gives the prompt sound,
//!   the aftersound and their beating; stretching strings add the edge of
//!   loud bass notes.
//! - **Soundboard** ([`physics`], [`body`]): hundreds of board modes set how
//!   each partial loses energy at the bridge and how the sound radiates to a
//!   spaced pair of microphones over the lid; [`mics`] then places them:
//!   close inside the lid, at the player, out front, or far in a hall.
//! - **Dampers and pedals**: dampers settle on the strings as keys are
//!   released, partly when half-pedalling; with them lifted every other
//!   string rings in sympathy through the bridge (keys held down silently
//!   too); the soft pedal (CC 67) shifts the hammers to strike one string
//!   fewer, with softer felt.
//!
//! Six pianos are built in, and `piano-analyze` fits a seventh to your own
//! recordings ([`analysis`]).

pub mod analysis;
pub mod body;
pub mod engine;
pub mod mics;
pub mod model;
pub mod physics;

use body::Body;
use engine::{MAX_CHUNK, PianoVoice, PlayContext, Rng, Sympathetic, ZONES};
use ichos::dsp::{Reverb, Smoother, db_to_gain};
use ichos::gui::{
    FileDialog, Keyboard, PresetBar, cpu_meter, create_editor, egui, file_slot, param_choice,
    param_slider, undo_buttons,
};
use ichos::prelude::*;
use ichos::voices::{Stealing, Voice, VoiceConfig, Voices};
use ichos::{
    EventReceiver, EventSender, LoadReceiver, LoadStatus, Loader, PluginState, Preset,
    PresetLibrary, event_queue, loader,
};
use mics::{Mic, Mics};
use model::PianoModel;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// Enough for fast passages with the sustain pedal down.
const VOICES: usize = 64;
const CUSTOM_IDLE: &str = "No recording loaded (plays the Concert Grand)";
/// Output gain from bridge force, so a mezzo-forte middle C sits well below
/// full scale.
const NOTE_LEVEL: f32 = 0.0055;

/// Which piano plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Piano {
    ConcertGrand,
    StudioGrand,
    ViennaGrand,
    Upright,
    FeltPiano,
    HonkyTonk,
    /// Fitted to a recording by `piano-analyze`.
    Custom,
}

impl Piano {
    pub const ALL: [Piano; 7] = [
        Piano::ConcertGrand,
        Piano::StudioGrand,
        Piano::ViennaGrand,
        Piano::Upright,
        Piano::FeltPiano,
        Piano::HonkyTonk,
        Piano::Custom,
    ];
}

impl ParamEnum for Piano {
    const NAMES: &'static [&'static str] = &[
        "Concert Grand",
        "Studio Grand",
        "Vienna Grand",
        "Upright",
        "Felt Piano",
        "Honky-Tonk",
        "From Recording",
    ];
    fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }
    fn index(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Params)]
pub struct PianoParams {
    pub piano: EnumParam<Piano>,
    pub volume: FloatParam,
    pub tune: FloatParam,
    /// Hammer hardness, in steps of doubling the felt's stiffness.
    pub brightness: FloatParam,
    pub dynamics: FloatParam,
    pub touch: FloatParam,
    pub sustain: FloatParam,
    pub unison: FloatParam,
    pub stretch: FloatParam,
    pub resonance: FloatParam,
    /// String–soundboard coupling.
    pub soundboard: FloatParam,
    pub mechanics: FloatParam,
    pub mic: EnumParam<Mic>,
    pub width: FloatParam,
    pub room: FloatParam,
    pub room_size: FloatParam,
}

impl Default for PianoParams {
    fn default() -> Self {
        let amount = |id, name, default, max| {
            FloatParam::new(id, name, default, FloatRange::Linear { min: 0.0, max })
                .with_decimals(2)
        };
        Self {
            piano: EnumParam::new("piano", "Piano", Piano::ConcertGrand),
            volume: FloatParam::new(
                "volume",
                "Volume",
                0.0,
                FloatRange::Linear {
                    min: -48.0,
                    max: 12.0,
                },
            )
            .with_unit(" dB")
            .with_decimals(1),
            tune: FloatParam::new(
                "tune",
                "A4",
                440.0,
                FloatRange::Linear {
                    min: 415.0,
                    max: 466.0,
                },
            )
            .with_unit(" Hz")
            .with_decimals(1),
            brightness: FloatParam::new(
                "brightness",
                "Hammer Hardness",
                0.0,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_decimals(2),
            dynamics: FloatParam::new(
                "dynamics",
                "Dynamic Range",
                1.0,
                FloatRange::Linear { min: 0.3, max: 1.6 },
            )
            .with_decimals(2),
            touch: FloatParam::new(
                "touch",
                "Touch",
                1.0,
                FloatRange::skewed_around(0.4, 2.5, 1.0),
            )
            .with_decimals(2),
            sustain: FloatParam::new(
                "sustain",
                "Sustain",
                1.0,
                FloatRange::skewed_around(0.25, 2.5, 1.0),
            )
            .with_unit("×")
            .with_decimals(2),
            unison: amount("unison", "Unison Detune", 1.0, 4.0),
            stretch: amount("stretch", "Stretch Tuning", 1.0, 2.0),
            resonance: amount("resonance", "String Resonance", 1.0, 2.0),
            soundboard: FloatParam::new(
                "soundboard",
                "Soundboard Coupling",
                1.0,
                FloatRange::Linear {
                    min: 0.25,
                    max: 2.0,
                },
            )
            .with_decimals(2),
            mechanics: amount("mechanics", "Mechanical Noise", 1.0, 3.0),
            mic: EnumParam::new("mic", "Microphones", Mic::Player),
            width: amount("width", "Stereo Width", 1.0, 1.5),
            room: amount("room", "Room", 0.15, 1.0),
            room_size: FloatParam::new(
                "room_size",
                "Room Size",
                1.8,
                FloatRange::skewed_around(0.4, 8.0, 2.0),
            )
            .with_unit(" s")
            .with_decimals(1),
        }
    }
}

const FACTORY_PRESETS: [&str; 7] = [
    include_str!("../presets/concert-hall.ichospreset"),
    include_str!("../presets/pop-ballad.ichospreset"),
    include_str!("../presets/chamber-recital.ichospreset"),
    include_str!("../presets/living-room-upright.ichospreset"),
    include_str!("../presets/late-night-felt.ichospreset"),
    include_str!("../presets/saloon.ichospreset"),
    include_str!("../presets/dry-close-mic.ichospreset"),
];

/// The presets that ship with the piano.
pub fn factory_presets() -> Vec<Preset> {
    FACTORY_PRESETS
        .iter()
        .map(|text| Preset::parse(text).expect("factory presets are valid"))
        .collect()
}

/// A piano fitted to a recording, ready to play at the host's rate.
#[derive(Debug)]
pub struct LoadedPiano {
    pub model: PianoModel,
    body: Body,
    knock: Vec<f32>,
}

impl LoadedPiano {
    /// Builds the soundboard and resamples the knock. Off the audio thread.
    pub fn new(model: PianoModel, sample_rate: u32) -> Result<Self, String> {
        let body = Body::build(&model, sample_rate as f32)?;
        let knock = model
            .knock_sample
            .as_ref()
            .map(|k| ichos::io::resample(&k.samples, k.sample_rate, sample_rate))
            .unwrap_or_default();
        Ok(Self { model, body, knock })
    }
}

/// What the editor, the saved state and the plugin share.
#[derive(Debug)]
pub struct Shared {
    loader: Loader<LoadedPiano>,
    path: Mutex<Option<PathBuf>>,
    sample_rate: AtomicU32,
}

impl Shared {
    /// Loads an `.ichospiano` file on the loader's thread.
    pub fn request(&self, path: Option<PathBuf>) {
        *self.path.lock().unwrap_or_else(|e| e.into_inner()) = path.clone();
        let sr = self.sample_rate.load(Ordering::Acquire);
        let Some(path) = path else { return };
        if sr == 0 {
            return; // `prepare` loads it once the rate is known
        }
        let label = path.file_stem().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        self.loader.load(label, move || {
            let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            LoadedPiano::new(PianoModel::parse(&text)?, sr)
        });
    }

    pub fn path(&self) -> Option<PathBuf> {
        self.path.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn status(&self) -> LoadStatus {
        self.loader.status()
    }
}

/// Saves the fitted piano's path with the host's project.
struct SavedPath(Arc<Shared>);

impl PluginState for SavedPath {
    fn save(&self) -> Vec<u8> {
        self.0
            .path()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default()
            .into_bytes()
    }

    fn load(&self, data: &[u8]) -> bool {
        let Ok(text) = std::str::from_utf8(data) else {
            return false;
        };
        self.0
            .request((!text.is_empty()).then(|| PathBuf::from(text)));
        true
    }
}

/// Noise of the pedal mechanism: dampers lifting or landing.
#[derive(Debug, Clone, Copy)]
struct PedalNoise {
    env: f32,
    decay: f32,
    lp: f32,
    rng: Rng,
}

impl PedalNoise {
    fn render(&mut self, out: &mut [f32]) {
        if self.env < 1e-9 {
            return;
        }
        for o in out {
            self.lp += 0.02 * (self.rng.bipolar() - self.lp);
            *o += self.lp * self.env;
            self.env *= self.decay;
        }
    }
}

/// How far the sustain pedal lifts the dampers, from its position: dampers
/// start leaving the strings a quarter of the way down and are clear at
/// three quarters.
fn pedal_lift(pedal: f32) -> f32 {
    let x = ((pedal - 0.25) / 0.5).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

pub struct IchosPiano {
    params: Arc<PianoParams>,
    models: Vec<PianoModel>,
    voices: Voices<PianoVoice>,
    sample_rate: f64,
    /// The built-in pianos' boards, made in `prepare`.
    bodies: Vec<Body>,
    custom: Option<LoadedPiano>,
    shared: Arc<Shared>,
    receiver: LoadReceiver<LoadedPiano>,
    sympathetic: Sympathetic,
    mics: Mics,
    reverb: Reverb,
    gain: Smoother,
    current: usize,
    sustain_pedal: f32,
    pedal_smooth: f32,
    soft_pedal: bool,
    keys_down: [bool; 128],
    pedal_noise: PedalNoise,
    // scratch, sized in `prepare`
    zones: [Vec<f32>; ZONES],
    drive: Vec<f32>,
    direct: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    keyboard_tx: Arc<Mutex<EventSender>>,
    keyboard_rx: EventReceiver,
    snap: bool,
}

impl std::fmt::Debug for IchosPiano {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IchosPiano").finish_non_exhaustive()
    }
}

impl Default for IchosPiano {
    fn default() -> Self {
        let (loader, receiver) = loader();
        let (tx, rx) = event_queue(256);
        Self {
            params: Arc::new(PianoParams::default()),
            models: model::built_in(),
            voices: Voices::new(
                VoiceConfig {
                    polyphony: VOICES,
                    stealing: Stealing::Quietest,
                    control_frames: MAX_CHUNK,
                    ..VoiceConfig::default()
                },
                48_000.0,
                PianoVoice::new,
            ),
            sample_rate: 48_000.0,
            bodies: Vec::new(),
            custom: None,
            shared: Arc::new(Shared {
                loader,
                path: Mutex::new(None),
                sample_rate: AtomicU32::new(0),
            }),
            receiver,
            sympathetic: Sympathetic::default(),
            mics: Mics::default(),
            reverb: Reverb::default(),
            gain: Smoother::new(20.0),
            current: usize::MAX,
            sustain_pedal: 0.0,
            pedal_smooth: 0.0,
            soft_pedal: false,
            keys_down: [false; 128],
            pedal_noise: PedalNoise {
                env: 0.0,
                decay: 0.0,
                lp: 0.0,
                rng: Rng::new(99),
            },
            zones: Default::default(),
            drive: Vec::new(),
            direct: Vec::new(),
            out_l: Vec::new(),
            out_r: Vec::new(),
            keyboard_tx: Arc::new(Mutex::new(tx)),
            keyboard_rx: rx,
            snap: true,
        }
    }
}

impl IchosPiano {
    /// The state the editor and saved projects share.
    pub fn shared(&self) -> Arc<Shared> {
        self.shared.clone()
    }

    /// Plays `piano` as "From Recording" from now on. For tests and offline
    /// rendering: the editor loads files with [`Shared::request`].
    pub fn set_custom(&mut self, piano: LoadedPiano) {
        self.custom = Some(piano);
        self.current = usize::MAX;
    }

    /// Oscillators playing across all notes.
    pub fn active_modes(&mut self) -> usize {
        self.voices.voices_mut().map(|v| v.modes()).sum()
    }

    fn note_event(&mut self, kind: &EventKind) {
        match *kind {
            EventKind::NoteOn { key, .. } => self.keys_down[key as usize & 127] = true,
            EventKind::NoteOff { key, .. } => self.keys_down[key as usize & 127] = false,
            _ => {}
        }
    }
}

impl Plugin for IchosPiano {
    const INFO: PluginInfo = PluginInfo {
        name: "Ichos Piano",
        vendor: "Ichos",
        id: "dev.ichos.piano",
        version: env!("CARGO_PKG_VERSION"),
        ..PluginInfo::instrument()
    };
    type Params = PianoParams;

    fn params(&self) -> Arc<PianoParams> {
        self.params.clone()
    }

    fn factory_presets() -> Vec<Preset> {
        factory_presets()
    }

    fn state(&mut self) -> Option<Arc<dyn PluginState>> {
        Some(Arc::new(SavedPath(self.shared.clone())))
    }

    fn tail(&self) -> Tail {
        Tail::Samples((self.sample_rate * 10.0) as u32)
    }

    fn prepare(&mut self, config: &ProcessConfig) -> bool {
        if !(1..=2).contains(&config.output_channels) {
            return false;
        }
        let rebuild = self.bodies.is_empty() || self.sample_rate != config.sample_rate;
        self.sample_rate = config.sample_rate;
        let sr = config.sample_rate as f32;
        self.voices.set_sample_rate(config.sample_rate);
        self.gain.set_sample_rate(config.sample_rate);
        if rebuild {
            // each piano's soundboard takes a moment: build them side by side
            self.bodies = std::thread::scope(|scope| {
                let jobs: Vec<_> = self
                    .models
                    .iter()
                    .map(|m| scope.spawn(move || Body::build(m, sr)))
                    .collect();
                jobs.into_iter()
                    .map(|j| {
                        j.join()
                            .expect("soundboard thread")
                            .expect("built-in pianos build")
                    })
                    .collect()
            });
        }
        self.reverb.prepare(config.sample_rate, 2);
        self.sympathetic.prepare(config.sample_rate);
        self.mics.prepare(config.sample_rate);
        let n = config.max_block_frames.max(1);
        for buf in self.zones.iter_mut().chain([
            &mut self.drive,
            &mut self.direct,
            &mut self.out_l,
            &mut self.out_r,
        ]) {
            *buf = vec![0.0; n];
        }
        self.pedal_noise.decay = (-1.0 / (0.05 * sr)).exp();
        self.current = usize::MAX;
        let rate = config.sample_rate.round() as u32;
        self.shared.sample_rate.store(rate, Ordering::Release);
        // a fitted piano was made for the old rate: make it again
        if rebuild && let Some(old) = self.custom.take() {
            self.custom = LoadedPiano::new(old.model, rate).ok();
        }
        let _ = self.receiver.try_recv();
        if let Some(path) = self.shared.path() {
            self.shared.request(Some(path));
        }
        true
    }

    fn reset(&mut self) {
        self.voices.reset();
        self.sympathetic.reset();
        self.mics.reset();
        self.reverb.reset();
        for b in &mut self.bodies {
            b.reset();
        }
        if let Some(c) = &mut self.custom {
            c.body.reset();
        }
        self.sustain_pedal = 0.0;
        self.pedal_smooth = 0.0;
        self.soft_pedal = false;
        self.keys_down = [false; 128];
        self.snap = true;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer<'_, '_>,
        context: &mut ProcessContext<'_>,
    ) -> ProcessStatus {
        if self.bodies.is_empty() {
            return ProcessStatus::Error("not prepared");
        }
        while let Some(event) = self.keyboard_rx.try_recv() {
            self.note_event(&event);
            self.voices.handle(&event);
        }
        if let Some(next) = self.receiver.try_recv() {
            if let Some(old) = self.custom.replace(next) {
                self.receiver.retire(old);
            }
            self.current = usize::MAX;
        }
        let mut pedal_hit = None;
        for e in context.events.iter() {
            self.note_event(&e.kind);
            if let EventKind::ControlChange { cc, value, .. } = e.kind {
                match cc {
                    64 => {
                        let was_down = self.sustain_pedal >= 0.5;
                        self.sustain_pedal = value;
                        if was_down != (value >= 0.5) {
                            // lifting the dampers is louder than letting them land
                            pedal_hit = Some(if value >= 0.5 { 0.004 } else { 0.0025 });
                        }
                    }
                    67 => self.soft_pedal = value >= 0.5,
                    120 | 121 | 123 => {
                        self.sustain_pedal = 0.0;
                        self.soft_pedal = false;
                    }
                    _ => {}
                }
            }
        }

        let p = &*self.params;
        let choice = p.piano.value();
        let use_custom = choice == Piano::Custom && self.custom.is_some();
        let index = if choice == Piano::Custom {
            0
        } else {
            choice as usize
        };
        let id = if use_custom {
            Piano::Custom as usize
        } else {
            index
        };
        if self.current != id {
            match (use_custom, &mut self.custom) {
                (true, Some(c)) => c.body.reset(),
                _ => self.bodies[index].reset(),
            }
            self.current = id;
        }
        let (model, body, knock): (&PianoModel, &mut Body, Option<&[f32]>) =
            match (use_custom, &mut self.custom) {
                (true, Some(c)) => (
                    &c.model,
                    &mut c.body,
                    (!c.knock.is_empty()).then_some(&c.knock[..]),
                ),
                _ => (&self.models[index], &mut self.bodies[index], None),
            };
        let Body {
            board,
            voicing,
            zones: convolvers,
        } = body;
        if let Some(level) = pedal_hit {
            self.pedal_noise.env = level * model.pedal_noise * p.mechanics.value() * 0.02;
        }
        let ctx = PlayContext {
            model,
            board,
            sample_rate: self.sample_rate as f32,
            knock,
            hardness: (p.brightness.value() * 2.0).exp2(),
            dynamics: p.dynamics.value(),
            touch: p.touch.value(),
            sustain: p.sustain.value(),
            unison: p.unison.value(),
            stretch: p.stretch.value(),
            coupling: p.soundboard.value(),
            mechanics: p.mechanics.value(),
            una_corda: self.soft_pedal,
            tune: p.tune.value() / 440.0,
            voicing,
            level: NOTE_LEVEL,
        };
        let target = db_to_gain(p.volume.value());
        if std::mem::take(&mut self.snap) {
            self.gain.reset(target);
        }
        self.gain.set_target(target);
        // the further the microphones, the more of the room they hear
        let mic = p.mic.value();
        let room = (p.room.value() * mic.room()).min(1.0);
        let _ = self.reverb.set(
            p.room_size.value().clamp(0.1, 15.0),
            room * 0.5,
            7000.0,
            mic.predelay_ms(),
            0.75,
            0.25,
        );

        let frames = buffer.frames().min(self.drive.len());
        // dampers: on released keys, lifted by the pedal (half-pedalling too)
        let k = 1.0 - (-(frames as f32) / (0.03 * self.sample_rate as f32)).exp();
        self.pedal_smooth += k * (self.sustain_pedal - self.pedal_smooth);
        let lift = pedal_lift(self.pedal_smooth);
        let keys_down = self.keys_down;
        let mut sounding = [false; 128];
        for v in self.voices.voices_mut() {
            let engage = if keys_down[v.key() as usize] {
                0.0
            } else {
                1.0 - lift
            };
            v.set_damper(&ctx, engage);
            if v.is_active() {
                sounding[v.key() as usize] = true;
            }
        }
        // every other string: free with the pedal, or held down silently
        self.sympathetic
            .tune(model, board, ctx.tune, ctx.stretch, ctx.sustain, id);
        self.sympathetic.set_dampers(model, |key| {
            if sounding[key] {
                2.0
            } else if keys_down[key] {
                0.0
            } else {
                1.0 - lift
            }
        });

        let [z0, z1, z2] = &mut self.zones;
        let (z0, z1, z2) = (&mut z0[..frames], &mut z1[..frames], &mut z2[..frames]);
        let drive = &mut self.drive[..frames];
        let direct = &mut self.direct[..frames];
        for b in [&mut *z0, &mut *z1, &mut *z2, &mut *drive, &mut *direct] {
            b.fill(0.0);
        }
        self.voices
            .process(context.events, frames, |voices, range| {
                for (v, _) in voices.active_mut() {
                    v.render(
                        &ctx,
                        &mut [
                            &mut z0[range.clone()],
                            &mut z1[range.clone()],
                            &mut z2[range.clone()],
                        ],
                        &mut drive[range.clone()],
                        &mut direct[range.clone()],
                    );
                }
            });
        self.pedal_noise.render(z1);
        let resonance = NOTE_LEVEL * model.resonance * p.resonance.value();
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(MAX_CHUNK);
            let r = start..start + n;
            self.sympathetic.process(
                &drive[r.clone()],
                resonance,
                &mut [&mut z0[r.clone()], &mut z1[r.clone()], &mut z2[r]],
            );
            start += n;
        }

        let (ol, or) = (&mut self.out_l[..frames], &mut self.out_r[..frames]);
        ol.fill(0.0);
        or.fill(0.0);
        let mut tmp_l = [0.0f32; 1024];
        let mut tmp_r = [0.0f32; 1024];
        for (conv, zone) in convolvers.iter_mut().zip([&*z0, &*z1, &*z2]) {
            let mut start = 0;
            while start < frames {
                let n = (frames - start).min(1024);
                conv.process(
                    &zone[start..start + n],
                    &mut [&mut tmp_l[..n], &mut tmp_r[..n]],
                );
                for i in 0..n {
                    ol[start + i] += tmp_l[i];
                    or[start + i] += tmp_r[i];
                }
                start += n;
            }
        }
        // recorded knock (already through the real board), centred
        let dg = std::f32::consts::FRAC_1_SQRT_2;
        for i in 0..frames {
            let g = self.gain.next_sample();
            ol[i] = g * (ol[i] + direct[i] * dg);
            or[i] = g * (or[i] + direct[i] * dg);
        }
        self.mics.process(mic, p.width.value(), ol, or);
        if room > 0.0 {
            self.reverb.process(&mut [&mut *ol, &mut *or]);
        }
        self.voices
            .take_note_ends(context.output_events, frames.saturating_sub(1) as u32);

        let channels = buffer.channel_count();
        let mut outs = buffer.channels_mut();
        if channels == 1 {
            if let Some(o) = outs.next() {
                for (i, x) in o[..frames].iter_mut().enumerate() {
                    *x = 0.5 * (ol[i] + or[i]);
                }
            }
        } else {
            for (o, src) in outs.zip([&*ol, &*or]) {
                o[..frames].copy_from_slice(&src[..frames]);
            }
        }
        ProcessStatus::Normal
    }

    fn editor(&mut self) -> Option<Box<dyn Editor>> {
        let view = View {
            params: self.params.clone(),
            shared: self.shared.clone(),
            dialog: FileDialog::new("Load a fitted piano").filter("Ichos piano", &["ichospiano"]),
            presets: PresetBar::new(PresetLibrary::new(&Self::INFO, Self::factory_presets())),
            keyboard_tx: self.keyboard_tx.clone(),
            keyboard: Keyboard::default(),
        };
        Some(create_editor((680, 600), view, |ui, v| {
            ui.horizontal(|ui| {
                ui.heading(Self::INFO.name);
                undo_buttons(ui, &*v.params);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    cpu_meter(ui);
                });
            });
            v.presets.show(ui, &*v.params, None);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                param_choice(ui, &v.params.piano);
                param_slider(ui, &v.params.volume);
            });
            if v.params.piano.value() == Piano::Custom {
                ui.horizontal(|ui| {
                    if let Some(path) =
                        file_slot(ui, &mut v.dialog, &v.shared.status(), CUSTOM_IDLE)
                    {
                        v.shared.request(Some(path));
                    }
                });
                if matches!(v.shared.status(), LoadStatus::Loading(_)) {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(50));
                }
                ui.small("Make a fitted piano from your recordings with the piano-analyze tool.");
            }
            ui.add_space(8.0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.strong("Hammers & touch");
                    param_slider(ui, &v.params.brightness);
                    param_slider(ui, &v.params.dynamics);
                    param_slider(ui, &v.params.touch);
                    param_slider(ui, &v.params.mechanics);
                });
                ui.separator();
                ui.vertical(|ui| {
                    ui.strong("Strings & tuning");
                    param_slider(ui, &v.params.sustain);
                    param_slider(ui, &v.params.unison);
                    param_slider(ui, &v.params.stretch);
                    param_slider(ui, &v.params.resonance);
                    param_slider(ui, &v.params.tune);
                });
                ui.separator();
                ui.vertical(|ui| {
                    ui.strong("Body & room");
                    param_choice(ui, &v.params.mic);
                    param_slider(ui, &v.params.soundboard);
                    param_slider(ui, &v.params.width);
                    param_slider(ui, &v.params.room);
                    param_slider(ui, &v.params.room_size);
                });
            });
            ui.add_space(8.0);
            ui.label("Play with the mouse, a MIDI keyboard, or A–L on your keyboard (Z / X change octave). Sustain pedal: CC 64, soft pedal: CC 67.");
            if let Ok(mut tx) = v.keyboard_tx.lock() {
                v.keyboard.show(ui, &mut tx);
            }
        }))
    }
}

struct View {
    params: Arc<PianoParams>,
    shared: Arc<Shared>,
    dialog: FileDialog,
    presets: PresetBar,
    keyboard_tx: Arc<Mutex<EventSender>>,
    keyboard: Keyboard,
}

ichos::clap::export_clap!(IchosPiano);
ichos::vst3::export_vst3!(IchosPiano);
ichos::lv2::export_lv2!(IchosPiano);
