//! Ichos Piano: a modelled acoustic piano.
//!
//! No samples: every note is computed from a physical description of the
//! piano ([`model::PianoModel`]):
//!
//! - **Strings** ([`engine`]): each partial of each string is a decaying
//!   oscillator, pitched by the string's stiffness (inharmonicity) and the
//!   tuner's octave stretch. A prompt mode and one aftersound mode per string
//!   give the double decay and unison beating of real pianos.
//! - **Hammers**: felt that hardens the harder it's hit, so loud notes are
//!   brighter as well as louder; where it strikes leaves some partials weak.
//! - **Soundboard** ([`body`]): a stereo impulse response of hundreds of board
//!   modes, convolved with the strings and with each note's knock.
//! - **Dampers and pedals**: dampers stop notes (except the top octave and a
//!   half, which has none); the sustain pedal (CC 64, half-pedalling too) lets
//!   the other strings ring in sympathy; the soft pedal (CC 67) shifts the
//!   hammers to fresher, softer felt.
//!
//! Six pianos are built in, and `piano-analyze` fits a seventh to your own
//! recordings ([`analysis`]).

pub mod analysis;
pub mod body;
pub mod engine;
pub mod model;

use body::{Sympathetic, body_ir, voicing_for};
use engine::{MAX_CHUNK, PianoVoice, PlayContext, Rng};
use ichos::dsp::{Convolver, Reverb, Smoother, db_to_gain};
use ichos::gui::{
    FileDialog, Keyboard, PresetBar, cpu_meter, create_editor, egui, file_slot, param_choice,
    param_slider, undo_buttons,
};
use ichos::prelude::*;
use ichos::voices::{Stealing, VoiceConfig, Voices};
use ichos::{
    EventReceiver, EventSender, LoadReceiver, LoadStatus, Loader, PluginState, Preset,
    PresetLibrary, event_queue, loader,
};
use model::PianoModel;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// Enough for fast passages with the sustain pedal down.
const VOICES: usize = 64;
const CUSTOM_IDLE: &str = "No recording loaded (plays the Concert Grand)";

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
    pub brightness: FloatParam,
    pub dynamics: FloatParam,
    pub touch: FloatParam,
    pub sustain: FloatParam,
    pub unison: FloatParam,
    pub stretch: FloatParam,
    pub resonance: FloatParam,
    pub soundboard: FloatParam,
    pub mechanics: FloatParam,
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
                "Hammer Voicing",
                0.0,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_decimals(2),
            dynamics: amount("dynamics", "Dynamic Range", 1.0, 1.6),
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
            soundboard: amount("soundboard", "Soundboard", 1.0, 2.0),
            mechanics: amount("mechanics", "Mechanical Noise", 1.0, 3.0),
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
    /// Moved out to the plugin while this piano plays.
    body: Option<Convolver>,
    knock: Vec<f32>,
    voicing: [f32; 128],
}

impl LoadedPiano {
    /// Builds the soundboard and resamples the knock. Allocates: call off
    /// the audio thread.
    pub fn new(model: PianoModel, sample_rate: u32) -> Result<Self, String> {
        let ir = body_ir(&model.body, sample_rate as f32);
        let voicing = voicing_for(&model, &ir, sample_rate as f32);
        let body = Convolver::new(&ir).map_err(|e| format!("soundboard: {e:?}"))?;
        let knock = model
            .knock_sample
            .as_ref()
            .map(|k| ichos::io::resample(&k.samples, k.sample_rate, sample_rate))
            .unwrap_or_default();
        Ok(Self {
            model,
            body: Some(body),
            knock,
            voicing,
        })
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
        if self.env < 1e-7 {
            return;
        }
        for o in out {
            self.lp += 0.02 * (self.rng.bipolar() - self.lp);
            *o += self.lp * self.env;
            self.env *= self.decay;
        }
    }
}

#[derive(Debug)]
pub struct IchosPiano {
    params: Arc<PianoParams>,
    models: Vec<PianoModel>,
    voices: Voices<PianoVoice>,
    sample_rate: f64,
    /// Soundboards of the built-in pianos, made in `prepare`.
    bodies: Vec<Convolver>,
    /// Per-key evenness of the built-in pianos, made in `prepare`.
    voicings: Vec<[f32; 128]>,
    custom: Option<LoadedPiano>,
    /// The fitted piano's soundboard (borrowed from `custom`).
    custom_body: Option<Convolver>,
    shared: Arc<Shared>,
    receiver: LoadReceiver<LoadedPiano>,
    sympathetic: Sympathetic,
    reverb: Reverb,
    gain: Smoother,
    /// The model the sympathetic strings are tuned to: (piano, tune, stretch).
    tuned_to: (usize, f32, f32),
    current_body: usize,
    sustain_pedal: f32,
    soft_pedal: bool,
    pedal_noise: PedalNoise,
    // scratch, sized in `prepare`
    strings_l: Vec<f32>,
    strings_r: Vec<f32>,
    board: Vec<f32>,
    body_l: Vec<f32>,
    body_r: Vec<f32>,
    keyboard_tx: Arc<Mutex<EventSender>>,
    keyboard_rx: EventReceiver,
    snap: bool,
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
            voicings: Vec::new(),
            custom: None,
            custom_body: None,
            shared: Arc::new(Shared {
                loader,
                path: Mutex::new(None),
                sample_rate: AtomicU32::new(0),
            }),
            receiver,
            sympathetic: Sympathetic::default(),
            reverb: Reverb::default(),
            gain: Smoother::new(20.0),
            tuned_to: (usize::MAX, 0.0, 0.0),
            current_body: usize::MAX,
            sustain_pedal: 0.0,
            soft_pedal: false,
            pedal_noise: PedalNoise {
                env: 0.0,
                decay: 0.0,
                lp: 0.0,
                rng: Rng::new(99),
            },
            strings_l: Vec::new(),
            strings_r: Vec::new(),
            board: Vec::new(),
            body_l: Vec::new(),
            body_r: Vec::new(),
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

    /// Plays `piano` from now on, until another is loaded. For tests and
    /// offline rendering: the editor loads files with [`Shared::request`].
    pub fn set_custom(&mut self, mut piano: LoadedPiano) {
        self.custom_body = piano.body.take();
        self.custom = Some(piano);
        self.current_body = usize::MAX;
        self.tuned_to.0 = usize::MAX;
    }

    /// Oscillators playing across all notes (for tests and the editor).
    pub fn active_modes(&mut self) -> usize {
        self.voices.voices_mut().map(|v| v.modes()).sum()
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
        self.sample_rate = config.sample_rate;
        let sr = config.sample_rate as f32;
        self.voices.set_sample_rate(config.sample_rate);
        self.gain.set_sample_rate(config.sample_rate);
        self.bodies.clear();
        self.voicings.clear();
        for m in &self.models {
            let ir = body_ir(&m.body, sr);
            self.voicings.push(voicing_for(m, &ir, sr));
            self.bodies
                .push(Convolver::new(&ir).expect("built-in bodies are valid"));
        }
        self.sympathetic.prepare(config.sample_rate);
        self.reverb.prepare(config.sample_rate, 2);
        let n = config.max_block_frames.max(1);
        for buf in [
            &mut self.strings_l,
            &mut self.strings_r,
            &mut self.board,
            &mut self.body_l,
            &mut self.body_r,
        ] {
            *buf = vec![0.0; n];
        }
        self.pedal_noise.decay = (-1.0 / (0.05 * sr)).exp();
        self.tuned_to.0 = usize::MAX;
        self.current_body = usize::MAX;
        let rate = config.sample_rate.round() as u32;
        self.shared.sample_rate.store(rate, Ordering::Release);
        // a fitted piano was made for the old rate: make it again
        if self.custom.is_some() || self.shared.path().is_some() {
            if let Some(old) = self.custom.take() {
                if let Ok(mut fresh) = LoadedPiano::new(old.model, rate) {
                    self.custom_body = fresh.body.take();
                    self.custom = Some(fresh);
                }
            }
            let _ = self.receiver.try_recv();
            if let Some(path) = self.shared.path() {
                self.shared.request(Some(path));
            }
        }
        true
    }

    fn reset(&mut self) {
        self.voices.reset();
        self.sympathetic.reset();
        self.reverb.reset();
        for b in &mut self.bodies {
            b.reset();
        }
        if let Some(b) = &mut self.custom_body {
            b.reset();
        }
        self.sustain_pedal = 0.0;
        self.soft_pedal = false;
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
            self.voices.handle(&event);
        }
        if let Some(mut next) = self.receiver.try_recv() {
            let body = next.body.take();
            if let Some(mut old) = self.custom.replace(next) {
                // freed on the loader's thread, never here
                old.body = std::mem::replace(&mut self.custom_body, body);
                self.receiver.retire(old);
            } else {
                self.custom_body = body;
            }
            self.current_body = usize::MAX;
            self.tuned_to.0 = usize::MAX;
        }
        // pedals: the voice manager holds notes for the sustain pedal; the
        // strings' resonance and the soft pedal are the piano's business
        let mut pedal_hit = None;
        for e in context.events.iter() {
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
                    121 => {
                        self.sustain_pedal = 0.0;
                        self.soft_pedal = false;
                    }
                    _ => {}
                }
            }
        }

        let p = &*self.params;
        let choice = p.piano.value();
        let (piano, model, knock, voicing): (usize, &PianoModel, Option<&[f32]>, &[f32; 128]) =
            match (choice, &self.custom) {
                (Piano::Custom, Some(c)) => (
                    Piano::Custom as usize,
                    &c.model,
                    (!c.knock.is_empty()).then_some(&c.knock[..]),
                    &c.voicing,
                ),
                (Piano::Custom, None) => (0, &self.models[0], None, &self.voicings[0]),
                (other, _) => {
                    let i = other as usize;
                    (i, &self.models[i], None, &self.voicings[i])
                }
            };
        if let Some(level) = pedal_hit {
            self.pedal_noise.env = level * model.pedal_noise * p.mechanics.value();
        }
        let tune = p.tune.value();
        let stretch = p.stretch.value();
        if self.tuned_to != (piano, tune, stretch) {
            self.sympathetic.set_model(model, tune, stretch);
            self.tuned_to = (piano, tune, stretch);
        }
        if self.current_body != piano {
            match (piano == Piano::Custom as usize, &mut self.custom_body) {
                (true, Some(b)) => b.reset(),
                _ => self.bodies[piano.min(Piano::Custom as usize - 1)].reset(),
            }
            self.current_body = piano;
        }
        let ctx = PlayContext {
            model,
            sample_rate: self.sample_rate as f32,
            knock,
            brightness: p.brightness.value(),
            dynamics: p.dynamics.value(),
            touch: p.touch.value(),
            sustain: p.sustain.value(),
            unison: p.unison.value(),
            stretch,
            mechanics: p.mechanics.value(),
            width: p.width.value(),
            una_corda: self.soft_pedal,
            tune: tune / 440.0,
            voicing,
        };
        let direct = model.direct_mix;
        let board_mix = model.body_mix * p.soundboard.value();
        let resonance = model.resonance * p.resonance.value();
        let target = db_to_gain(p.volume.value());
        if std::mem::take(&mut self.snap) {
            self.gain.reset(target);
        }
        self.gain.set_target(target);
        let room = p.room.value();
        let _ = self.reverb.set(
            p.room_size.value().clamp(0.1, 15.0),
            room * 0.5,
            7000.0,
            14.0,
            0.75,
            0.25,
        );

        let frames = buffer.frames().min(self.board.len());
        let (sl, sr) = (&mut self.strings_l[..frames], &mut self.strings_r[..frames]);
        let board = &mut self.board[..frames];
        sl.fill(0.0);
        sr.fill(0.0);
        board.fill(0.0);
        self.voices
            .process(context.events, frames, |voices, range| {
                for (v, _) in voices.active_mut() {
                    v.render(
                        &ctx,
                        &mut sl[range.clone()],
                        &mut sr[range.clone()],
                        &mut board[range.clone()],
                    );
                }
            });
        self.pedal_noise.render(board);
        self.sympathetic
            .process(board, self.sustain_pedal, resonance, sl, sr);
        let (bl, br) = (&mut self.body_l[..frames], &mut self.body_r[..frames]);
        let body = match (piano == Piano::Custom as usize, &mut self.custom_body) {
            (true, Some(b)) => b,
            _ => &mut self.bodies[piano.min(Piano::Custom as usize - 1)],
        };
        body.process(board, &mut [&mut *bl, &mut *br]);

        let mut out = [&mut *sl, &mut *sr];
        for i in 0..frames {
            let g = self.gain.next_sample();
            out[0][i] = g * (direct * out[0][i] + board_mix * bl[i]);
            out[1][i] = g * (direct * out[1][i] + board_mix * br[i]);
        }
        if room > 0.0 {
            self.reverb.process(&mut out);
        }
        self.voices
            .take_note_ends(context.output_events, frames.saturating_sub(1) as u32);

        let channels = buffer.channel_count();
        let mut outs = buffer.channels_mut();
        if channels == 1 {
            if let Some(o) = outs.next() {
                for (i, x) in o[..frames].iter_mut().enumerate() {
                    *x = 0.5 * (out[0][i] + out[1][i]);
                }
            }
        } else {
            for (o, src) in outs.zip(out.iter()) {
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
