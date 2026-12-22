//! The piano's front panel built with crug (egui): the fallback for the
//! Vello panel in [`vello`], for machines where Vello can't run.

pub mod controls;
pub mod vello;

use crate::mics::Mic;
use crate::status::Status;
use crate::{CUSTOM_IDLE, Piano, PianoParams, Shared};
use controls::{knob, segmented};
use crug::prelude::*;
use ichos::gui::egui::{self, Align2, Color32, FontId, Key, Pos2, Ui, Vec2};
use ichos::gui::{EguiEditor, FileDialog, PresetBar, cpu_meter, file_slot, undo_buttons};
use ichos::prelude::*;
use ichos::{EventSender, LoadStatus, PresetLibrary};
use std::sync::Mutex;

/// Window size.
pub const SIZE: (u32, u32) = (1200, 650);

/// Accents: ivory-gold for the piano, steel blue for the strings, sage for
/// the room, ember for the pedals.
const GOLD: Color32 = Color32::from_rgb(0xE8, 0xC1, 0x7A);
const STEEL: Color32 = Color32::from_rgb(0x6F, 0xA8, 0xDC);
const SAGE: Color32 = Color32::from_rgb(120, 180, 150);
const EMBER: Color32 = Color32::from_rgb(230, 110, 70);

/// The whole keyboard: A0 to C8.
const LOW_KEY: u8 = 21;
const HIGH_KEY: u8 = 108;

/// The computer keys that play notes, a semitone apart from C.
const PLAY_KEYS: [Key; 17] = [
    Key::A,
    Key::W,
    Key::S,
    Key::E,
    Key::D,
    Key::F,
    Key::T,
    Key::G,
    Key::Y,
    Key::H,
    Key::U,
    Key::J,
    Key::K,
    Key::O,
    Key::L,
    Key::P,
    Key::Semicolon,
];

/// Everything the panel keeps between frames.
pub struct Panel {
    params: Arc<PianoParams>,
    shared: Arc<Shared>,
    status: Arc<Status>,
    tx: Arc<Mutex<EventSender>>,
    presets: PresetBar,
    dialog: FileDialog,
    /// Keys down from anywhere (MIDI, mouse, computer keys).
    held: Vec<u8>,
    /// Computer keys down, with the note each started.
    typing: Vec<(Key, u8)>,
    octave: i32,
    /// How hard the computer keys strike.
    velocity: f32,
    /// Pedals as the panel last sent them.
    sustain: bool,
    soft: bool,
    /// Space bar held: sustain pedal down while it's held.
    space: bool,
    meter: (f32, f32),
}

impl std::fmt::Debug for Panel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Panel").finish_non_exhaustive()
    }
}

impl Panel {
    pub fn new(
        params: Arc<PianoParams>,
        shared: Arc<Shared>,
        status: Arc<Status>,
        tx: Arc<Mutex<EventSender>>,
        library: PresetLibrary,
    ) -> Self {
        Self {
            params,
            shared,
            status,
            tx,
            presets: PresetBar::new(library),
            dialog: FileDialog::new("Load a fitted piano").filter("Ichos piano", &["ichospiano"]),
            held: Vec::with_capacity(128),
            typing: Vec::new(),
            octave: 0,
            velocity: 0.7,
            sustain: false,
            soft: false,
            space: false,
            meter: (0.0, 0.0),
        }
    }

    fn send(&self, kind: EventKind) {
        if let Ok(mut tx) = self.tx.lock() {
            tx.send(kind);
        }
    }

    fn note(&self, key: u8, velocity: Option<f32>) {
        self.send(match velocity {
            Some(velocity) => EventKind::NoteOn {
                channel: 0,
                key,
                velocity,
                note_id: -1,
            },
            None => EventKind::NoteOff {
                channel: 0,
                key,
                velocity: 0.0,
                note_id: -1,
            },
        });
    }

    fn pedal(&self, cc: u8, down: bool) {
        self.send(EventKind::ControlChange {
            channel: 0,
            cc,
            value: if down { 1.0 } else { 0.0 },
        });
    }

    /// Plays notes from the computer keyboard (A W S E D … ;), Z and X
    /// changing octave, the space bar as the sustain pedal. Not while a text
    /// field has the keyboard.
    fn computer_keys(&mut self, ui: &Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let events = ui.input(|i| i.events.clone());
        for e in events {
            let egui::Event::Key {
                key,
                pressed,
                repeat,
                modifiers,
                ..
            } = e
            else {
                continue;
            };
            if repeat || modifiers.command || modifiers.ctrl || modifiers.alt {
                continue;
            }
            if key == Key::Space {
                if pressed != self.space {
                    self.space = pressed;
                    self.pedal(64, pressed || self.sustain);
                }
                continue;
            }
            if pressed {
                match key {
                    Key::Z => self.octave = (self.octave - 1).max(-3),
                    Key::X => self.octave = (self.octave + 1).min(3),
                    _ => {
                        if let Some(i) = PLAY_KEYS.iter().position(|k| *k == key) {
                            let note = (60 + 12 * self.octave + i as i32).clamp(0, 127) as u8;
                            if !self.typing.iter().any(|(k, _)| *k == key) {
                                self.typing.push((key, note));
                                self.note(note, Some(self.velocity));
                            }
                        }
                    }
                }
            } else if let Some(i) = self.typing.iter().position(|(k, _)| *k == key) {
                let (_, note) = self.typing.swap_remove(i);
                self.note(note, None);
            }
        }
        // the window lost focus with keys down: let them go
        if !ui.input(|i| i.focused) {
            for (_, note) in std::mem::take(&mut self.typing) {
                self.note(note, None);
            }
            if self.space {
                self.space = false;
                self.pedal(64, self.sustain);
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui) {
        let theme = Theme::skeuomorphic().with_palette(Palette::graphite());
        theme.apply_to_egui(ui.ctx());
        crug::set_theme(ui.ctx(), theme.clone());
        self.computer_keys(ui);
        self.status.held(&mut self.held);
        let peaks = self.status.take_peaks();
        let fall = 0.9;
        self.meter = (
            peaks.0.max(self.meter.0 * fall),
            peaks.1.max(self.meter.1 * fall),
        );
        // meters and keys follow the audio
        ui.ctx().request_repaint();

        let rect = ui.max_rect();
        ui.painter()
            .rect_filled(rect, 0.0, theme.palette.background);
        ui.spacing_mut().item_spacing = Vec2::new(12.0, 12.0);

        Chassis::new().margin(16).radius(14.0).show(ui, |ui| {
            ui.set_width(ui.available_width() - 4.0);
            self.header(ui);
            ui.horizontal_top(|ui| {
                self.piano(ui);
                self.output(ui);
            });
            ui.horizontal_top(|ui| {
                self.hammers(ui);
                self.strings(ui);
                self.room(ui);
            });
            self.keys(ui);
        });
    }

    fn dim(ui: &Ui, text: &str) -> egui::RichText {
        egui::RichText::new(text)
            .size(10.5)
            .color(crug::theme(ui.ctx()).palette.text_dim)
    }

    fn header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::new(130.0, 30.0), egui::Sense::hover());
            ui.painter().text(
                r.left_center(),
                Align2::LEFT_CENTER,
                "MAKETA",
                FontId::proportional(24.0),
                Color32::from_rgb(0xF4, 0xEC, 0xDC),
            );
            ui.label(Self::dim(ui, "PHYSICALLY MODELLED").size(11.0));
            ui.add_space(16.0);
            self.presets.show(ui, &*self.params, None);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                cpu_meter(ui);
                undo_buttons(ui, &*self.params);
            });
        });
    }

    fn piano(&mut self, ui: &mut Ui) {
        let p = self.params.clone();
        Module::new("PIANO").show(ui, |ui| {
            segmented(
                ui,
                &p.piano,
                &[
                    "CONCERT",
                    "STUDIO",
                    "VIENNA",
                    "UPRIGHT",
                    "FELT",
                    "HONKY-TONK",
                    "RECORDING",
                ],
                GOLD,
                98.0,
            );
            let piano = p.piano.value();
            if piano == Piano::Custom {
                ui.horizontal(|ui| {
                    if let Some(path) =
                        file_slot(ui, &mut self.dialog, &self.shared.status(), CUSTOM_IDLE)
                    {
                        self.shared.request(Some(path));
                    }
                });
                if matches!(self.shared.status(), LoadStatus::Loading(_)) {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(50));
                }
                ui.label(Self::dim(
                    ui,
                    "Make a fitted piano from your recordings with the piano-analyze tool.",
                ));
            } else {
                ui.label(Self::dim(ui, describe(piano)));
            }
        });
    }

    fn output(&mut self, ui: &mut Ui) {
        let p = self.params.clone();
        let (l, r) = self.meter;
        Module::new("OUTPUT").show(ui, |ui| {
            ui.set_min_width(ui.available_width() - 4.0);
            ui.horizontal_top(|ui| {
                knob(ui, &p.volume, "VOLUME", GOLD, false);
                ui.add(
                    Knob::new(&mut self.velocity, 0.1..=1.0)
                        .diameter(46.0)
                        .label("KEY VEL")
                        .accent(GOLD)
                        .default_value(0.7)
                        .formatter(|v| format!("{:.0}%", v * 100.0)),
                );
                let to_meter =
                    |x: f32| ((20.0 * x.max(1e-6).log10() + 48.0) / 54.0).clamp(0.0, 1.0);
                let h = Vec2::new(10.0, 76.0);
                ui.add(Meter::new(to_meter(l)).size(h).segments(16));
                ui.add(Meter::new(to_meter(r)).size(h).segments(16));
            });
        });
    }

    fn hammers(&mut self, ui: &mut Ui) {
        let p = self.params.clone();
        Module::new("HAMMERS & TOUCH").show(ui, |ui| {
            ui.horizontal(|ui| {
                knob(ui, &p.brightness, "HARDNESS", GOLD, false);
                knob(ui, &p.dynamics, "DYNAMICS", GOLD, false);
                knob(ui, &p.touch, "TOUCH", GOLD, true);
                knob(ui, &p.mechanics, "ACTION", GOLD, false);
            });
            ui.label(Self::dim(
                ui,
                "Harder felt: brighter. Touch: how\nquickly loudness follows velocity.",
            ));
        });
    }

    fn strings(&mut self, ui: &mut Ui) {
        let p = self.params.clone();
        Module::new("STRINGS & TUNING").show(ui, |ui| {
            ui.horizontal(|ui| {
                knob(ui, &p.sustain, "SUSTAIN", STEEL, true);
                knob(ui, &p.unison, "UNISON", STEEL, false);
                knob(ui, &p.stretch, "STRETCH", STEEL, false);
                knob(ui, &p.resonance, "RESONANCE", STEEL, false);
                knob(ui, &p.soundboard, "BOARD", STEEL, false);
                knob(ui, &p.tune, "A4", STEEL, false);
            });
            ui.label(Self::dim(
                ui,
                "Unison: detune within each note. Resonance: other strings ringing along.",
            ));
        });
    }

    fn room(&mut self, ui: &mut Ui) {
        let p = self.params.clone();
        Module::new("MICS & ROOM").show(ui, |ui| {
            ui.set_min_width(ui.available_width() - 4.0);
            segmented(
                ui,
                &p.mic,
                &["CLOSE", "PLAYER", "CLASSICAL", "HALL"],
                SAGE,
                74.0,
            );
            ui.horizontal(|ui| {
                knob(ui, &p.width, "WIDTH", SAGE, false);
                knob(ui, &p.room, "ROOM", SAGE, false);
                knob(ui, &p.room_size, "SIZE", SAGE, true);
            });
            ui.label(Self::dim(ui, mic_hint(p.mic.value())));
        });
    }

    fn keys(&mut self, ui: &mut Ui) {
        let (midi_sustain, midi_soft) = self.status.pedals();
        Module::new("")
            .margin(egui::Margin::symmetric(16, 12))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width() - 4.0);
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        // lit by the pedal itself: from here, a MIDI pedal or the space bar
                        let mut sustain_lit = self.sustain || midi_sustain >= 0.5;
                        let r = ui.add(
                            PillButton::toggle("SUSTAIN", &mut sustain_lit)
                                .accent(EMBER)
                                .size(Vec2::new(84.0, 40.0)),
                        );
                        if r.clicked() {
                            self.sustain = !(self.sustain || midi_sustain >= 0.5);
                            self.pedal(64, self.sustain || self.space);
                        }
                        let mut soft_lit = self.soft || midi_soft;
                        let r = ui.add(
                            PillButton::toggle("SOFT", &mut soft_lit)
                                .accent(EMBER)
                                .size(Vec2::new(84.0, 40.0)),
                        );
                        if r.clicked() {
                            self.soft = !(self.soft || midi_soft);
                            self.pedal(67, self.soft);
                        }
                    });
                    let width = ui.available_width();
                    let whites =
                        (LOW_KEY..=HIGH_KEY).filter(|n| !crug::is_black(*n)).count() as f32;
                    let (_, events) = crug::Keyboard::new(LOW_KEY..=HIGH_KEY)
                        .held(&self.held)
                        .key_width((width / whites).floor())
                        .height(120.0)
                        .highlight_color(GOLD)
                        .show(ui);
                    for e in events {
                        match e {
                            NoteEvent::On { note, velocity } => self.note(note, Some(velocity)),
                            NoteEvent::Off { note } => self.note(note, None),
                        }
                    }
                });
                let octave = if self.octave == 0 {
                    String::new()
                } else {
                    format!("  (octave {:+})", self.octave)
                };
                let hint = format!(
                    "Click the keys (lower on a key plays louder), or type A W S E D F T G Y H U J K O L P ;  —  Z / X octave{octave}  —  hold SPACE for the sustain pedal"
                );
                let at = Pos2::new(ui.min_rect().center().x, ui.cursor().top() + 2.0);
                ui.painter().text(
                    at,
                    Align2::CENTER_TOP,
                    hint,
                    FontId::proportional(11.0),
                    crug::theme(ui.ctx()).palette.text_dim,
                );
                ui.add_space(16.0);
            });
    }
}

/// A line about each piano.
fn describe(piano: Piano) -> &'static str {
    match piano {
        Piano::ConcertGrand => "Nine-foot grand: deep, even, long sustain.",
        Piano::StudioGrand => "Seven-foot grand voiced bright to cut through a mix.",
        Piano::ViennaGrand => "Warm, dark European grand with a rich bass.",
        Piano::Upright => "Shorter, stiffer strings, a boxy case, more action noise.",
        Piano::FeltPiano => "Felt between hammers and strings: soft, close, intimate.",
        Piano::HonkyTonk => "An old upright with its unison strings drifted apart.",
        Piano::Custom => "A piano fitted to your own recordings.",
    }
}

fn mic_hint(mic: Mic) -> &'static str {
    match mic {
        Mic::Close => "Inside the lid: bright, wide, dry.",
        Mic::Player => "What the pianist hears.",
        Mic::Classical => "A pair out in front of the open lid.",
        Mic::Hall => "Far out in a hall: more room than piano.",
    }
}

/// The editor: the panel in a window or a host's plugin view.
pub fn editor(panel: Panel) -> Box<dyn Editor> {
    EguiEditor::new(SIZE, panel, |ui, panel| panel.show(ui)).boxed()
}
