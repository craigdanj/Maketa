//! The piano's front panel drawn with Vello: GPU vector graphics in the
//! Ichos skeuomorphic skin on the graphite palette. The crug panel in
//! [`super`] opens instead where Vello can't run.

use crate::mics::Mic;
use crate::status::Status;
use crate::{CUSTOM_IDLE, Piano, PianoParams, Shared};
use ichos::gui::egui::{self, Key};
use ichos::gui::{FileDialog, PresetBar, cpu_meter, file_slot, undo_buttons};
use ichos::params::{Param, ParamEnum};
use ichos::prelude::*;
use ichos::vello::skin::{ButtonLook, ButtonShape, Interaction, KeyLook};
use ichos::vello::{
    Align2, Chassis, Choice, Color32, Knob, Meter, Module, Palette, Pos2, Rect, Segmented, Theme,
    Ui, Vec2, VelloEditor, layout,
};
use ichos::{EventSender, PresetLibrary};
use std::sync::Mutex;

/// Window size (logical pixels).
pub const SIZE: (u32, u32) = (1200, 660);

/// The smallest the window can be scaled to, as a fraction of [`SIZE`].
const MIN_SCALE: f32 = 0.75;

/// Accents: ivory-gold for the piano, steel blue for the strings, sage for
/// the room, ember for the pedals.
const GOLD: Color32 = Color32::from_rgb(0xE8, 0xC1, 0x7A);
const STEEL: Color32 = Color32::from_rgb(0x6F, 0xA8, 0xDC);
const SAGE: Color32 = Color32::from_rgb(120, 180, 150);
const EMBER: Color32 = Color32::from_rgb(230, 110, 70);

/// The whole keyboard: A0 to C8.
const LOW_KEY: u8 = 21;
const HIGH_KEY: u8 = 108;

/// Short names for the pianos, in [`Piano`]'s order.
const PIANOS: [&str; 7] = [
    "CONCERT",
    "STUDIO",
    "VIENNA",
    "UPRIGHT",
    "FELT",
    "HONKY-TONK",
    "RECORDING",
];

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

/// The theme the panel is drawn in.
pub fn theme() -> Theme {
    Theme::skeuomorphic().with_palette(Palette::graphite())
}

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
    /// The key the mouse is holding down.
    mouse_note: Option<u8>,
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
            mouse_note: None,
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

    /// Draws the whole panel; called every frame.
    pub fn show(&mut self, ui: &mut Ui<'_>) {
        self.computer_keys(ui);
        self.status.held(&mut self.held);
        let peaks = self.status.take_peaks();
        self.meter = (
            peaks.0.max(self.meter.0 * 0.9),
            peaks.1.max(self.meter.1 * 0.9),
        );

        let inside = Chassis::new().show(ui, ui.rect());
        let (header, rest) = layout::split_top(inside, 30.0, 12.0);
        let (top, rest) = layout::split_top(rest, 150.0, 12.0);
        let (middle, keys) = layout::split_top(rest, 196.0, 12.0);
        self.header(ui, header);
        let [piano, output] = layout::columns_weighted(top, &[3.0, 1.15], 12.0)[..] else {
            return;
        };
        self.piano(ui, piano);
        self.output(ui, output);
        let [hammers, strings, room] = layout::columns_weighted(middle, &[4.0, 6.0, 3.6], 12.0)[..]
        else {
            return;
        };
        self.hammers(ui, hammers);
        self.strings(ui, strings);
        self.room(ui, room);
        self.keys(ui, keys);
    }

    fn header(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let theme = ui.theme().clone();
        let title = theme
            .typography
            .heading(1.5)
            .color(Color32::from_rgb(0xF4, 0xEC, 0xDC));
        let end = ui.text(rect.left_center(), Align2::LEFT_CENTER, "MAKETA", &title);
        let dim = theme.typography.label().color(theme.palette.text_dim);
        let end = ui.text(
            end.right_center() + Vec2::new(14.0, 1.0),
            Align2::LEFT_CENTER,
            "PHYSICALLY MODELLED PIANO",
            &dim,
        );
        let (rest, cpu) = layout::split_right(rect, 90.0, 8.0);
        let (rest, undo) = layout::split_right(rest, 70.0, 8.0);
        let presets = Rect::from_min_max(Pos2::new(end.right() + 24.0, rest.top()), rest.max);
        let presets = Rect::from_min_size(
            presets.min,
            Vec2::new(presets.width().min(420.0), presets.height()),
        );
        let (params, bar) = (&self.params, &mut self.presets);
        ui.egui_in("presets", presets, |ui| bar.show(ui, &**params, None));
        ui.egui_in("undo", undo, |ui| undo_buttons(ui, &**params));
        ui.egui_in("cpu", cpu, |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), cpu_meter)
        });
    }

    fn piano(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let p = self.params.clone();
        let module = Module::new("PIANO").show(ui, rect);
        let (choice, below) = layout::split_top(module.body, 34.0, 14.0);
        segmented_param(ui, &p.piano, &PIANOS, choice, GOLD);
        ui.tooltip(
            choice,
            "The piano to play. Custom loads one fitted to your own recordings",
        );
        let piano = p.piano.value();
        let theme = ui.theme().clone();
        let dim = theme.typography.label().color(theme.palette.text_dim);
        if piano == Piano::Custom {
            let (slot, hint) = layout::split_top(below, 24.0, 6.0);
            let (dialog, shared) = (&mut self.dialog, &self.shared);
            ui.egui_in("file", slot, |ui| {
                ui.horizontal(|ui| {
                    if let Some(path) = file_slot(ui, dialog, &shared.status(), CUSTOM_IDLE) {
                        shared.request(Some(path));
                    }
                })
            });
            ui.text(
                hint.left_top(),
                Align2::LEFT_TOP,
                "Make a fitted piano from your recordings with the piano-analyze tool.",
                &dim,
            );
        } else {
            ui.text(below.left_top(), Align2::LEFT_TOP, describe(piano), &dim);
        }
    }

    fn output(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let p = self.params.clone();
        let module = Module::new("OUTPUT").show(ui, rect);
        let (knobs, meters) = layout::split_right(module.body, 34.0, 10.0);
        let cells = layout::columns(knobs, 2, 8.0);
        Knob::new(&p.volume)
            .arc(true)
            .accent(GOLD)
            .label("VOLUME")
            .tooltip("Output level")
            .show_labelled(ui, cells[0]);
        Knob::value(&mut self.velocity, 0.1..=1.0)
            .arc(true)
            .accent(GOLD)
            .label("KEY VEL")
            .tooltip("How hard notes play from the mouse and the computer keyboard")
            .default_value(0.7)
            .formatter(|v| format!("{:.0}%", v * 100.0))
            .show_labelled(ui, cells[1]);
        let bars = layout::columns(meters, 2, 4.0);
        let db = |x: f32| 20.0 * x.max(1e-6).log10();
        Meter::db(db(self.meter.0), -48.0)
            .segments(16)
            .show(ui, bars[0]);
        Meter::db(db(self.meter.1), -48.0)
            .segments(16)
            .show(ui, bars[1]);
    }

    fn hammers(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let p = self.params.clone();
        let module = Module::new("HAMMERS & TOUCH").show(ui, rect);
        let (knobs, hint) = layout::split_bottom(module.body, 16.0, 6.0);
        knob_row(
            ui,
            knobs,
            &[
                (
                    &p.brightness as &dyn Param,
                    "HARDNESS",
                    "How hard the hammer felt is: harder felt sounds brighter and more percussive",
                ),
                (
                    &p.dynamics as &dyn Param,
                    "DYNAMICS",
                    "How far apart soft and loud notes are in level",
                ),
                (
                    &p.touch as &dyn Param,
                    "TOUCH",
                    "How strongly loudness and brightness follow how hard you play",
                ),
                (
                    &p.mechanics as &dyn Param,
                    "ACTION",
                    "Key, hammer and damper noises from the mechanism",
                ),
            ],
            GOLD,
        );
        hint_text(
            ui,
            hint,
            "Harder felt: brighter. Touch: how loudness follows velocity.",
        );
    }

    fn strings(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let p = self.params.clone();
        let module = Module::new("STRINGS & TUNING").show(ui, rect);
        let (knobs, hint) = layout::split_bottom(module.body, 16.0, 6.0);
        knob_row(
            ui,
            knobs,
            &[
                (
                    &p.sustain as &dyn Param,
                    "SUSTAIN",
                    "How long notes ring before they fade",
                ),
                (
                    &p.unison as &dyn Param,
                    "UNISON",
                    "Detuning between the two or three strings of each note: more gives a livelier, chorused sound",
                ),
                (
                    &p.stretch as &dyn Param,
                    "STRETCH",
                    "Stretch tuning: high notes tuned a little sharp and low notes a little flat, as a real piano is tuned",
                ),
                (
                    &p.resonance as &dyn Param,
                    "RESONANCE",
                    "Other strings ringing along in sympathy, more with the sustain pedal down",
                ),
                (
                    &p.soundboard as &dyn Param,
                    "BOARD",
                    "How strongly the strings drive the soundboard: more is fuller and blooms faster but rings shorter",
                ),
                (
                    &p.tune as &dyn Param,
                    "A4",
                    "Concert pitch: the frequency of the A above middle C",
                ),
            ],
            STEEL,
        );
        hint_text(
            ui,
            hint,
            "Unison: detune within each note. Resonance: other strings ringing along.",
        );
    }

    fn room(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let p = self.params.clone();
        let module = Module::new("MICS & ROOM").show(ui, rect);
        let (choice, rest) = layout::split_top(module.body, 28.0, 8.0);
        segmented_param(
            ui,
            &p.mic,
            &["CLOSE", "PLAYER", "CLASSICAL", "HALL"],
            choice,
            SAGE,
        );
        ui.tooltip(choice, "Where the microphones stand: close over the strings, at the player, or out in the hall");
        let (knobs, hint) = layout::split_bottom(rest, 16.0, 4.0);
        knob_row(
            ui,
            knobs,
            &[
                (
                    &p.width as &dyn Param,
                    "WIDTH",
                    "Stereo width of the microphones",
                ),
                (
                    &p.room as &dyn Param,
                    "ROOM",
                    "How much of the room you hear",
                ),
                (
                    &p.room_size as &dyn Param,
                    "SIZE",
                    "How large the room is, and so how long it rings",
                ),
            ],
            SAGE,
        );
        hint_text(ui, hint, mic_hint(p.mic.value()));
    }

    fn keys(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let module = Module::new("").show(ui, rect);
        let (body, hint) =
            layout::split_bottom(module.rect.shrink2(Vec2::new(16.0, 12.0)), 16.0, 8.0);
        let (pedals, keyboard) = layout::split_left(body, 92.0, 14.0);

        // pedals: lit by the pedal itself, from here, MIDI or the space bar
        let (midi_sustain, midi_soft) = self.status.pedals();
        let rows: Vec<Rect> = layout::rows(pedals, 2, 10.0)
            .into_iter()
            .map(|r| Rect::from_center_size(r.center(), Vec2::new(r.width(), 34.0)))
            .collect();
        let sustain_lit = self.sustain || self.space || midi_sustain >= 0.5;
        if pedal_button(ui, rows[0], "SUSTAIN", sustain_lit) {
            self.sustain = !sustain_lit;
            self.pedal(64, self.sustain || self.space);
        }
        let soft_lit = self.soft || midi_soft;
        if pedal_button(ui, rows[1], "SOFT", soft_lit) {
            self.soft = !soft_lit;
            self.pedal(67, self.soft);
        }

        self.keyboard(ui, keyboard);

        let octave = if self.octave == 0 {
            String::new()
        } else {
            format!("  (octave {:+})", self.octave)
        };
        hint_text(
            ui,
            hint,
            &format!(
                "Click the keys (lower on a key plays louder), or type A W S E D F T G Y H U J K O L P ;  —  Z / X octave{octave}  —  hold SPACE for the sustain pedal"
            ),
        );
    }

    /// 88 keys, drawn by the skin; the mouse plays them.
    fn keyboard(&mut self, ui: &mut Ui<'_>, rect: Rect) {
        let whites = (LOW_KEY..=HIGH_KEY).filter(|n| !is_black(*n)).count() as f32;
        let w = (rect.width() / whites).floor();
        let left = rect.left() + (rect.width() - w * whites) / 2.0;
        let key_rect = |n: u8| -> Rect {
            let white_index = (LOW_KEY..n).filter(|k| !is_black(*k)).count() as f32;
            if is_black(n) {
                let bw = w * 0.62;
                Rect::from_min_size(
                    Pos2::new(left + white_index * w - bw / 2.0, rect.top()),
                    Vec2::new(bw, rect.height() * 0.62),
                )
            } else {
                Rect::from_min_size(
                    Pos2::new(left + white_index * w, rect.top()),
                    Vec2::new(w - 1.0, rect.height()),
                )
            }
        };

        // what the mouse is over: black keys sit on top
        let pointer = ui.input().pointer;
        let over = pointer.and_then(|p| {
            (LOW_KEY..=HIGH_KEY)
                .filter(|n| is_black(*n))
                .chain((LOW_KEY..=HIGH_KEY).filter(|n| !is_black(*n)))
                .find(|n| key_rect(*n).contains(p))
        });
        let down = ui.input().primary_down;
        let pressed_here = ui.input().pressed.is_some_and(|p| rect.contains(p));
        let playing = if down && (pressed_here || self.mouse_note.is_some()) {
            over
        } else {
            None
        };
        if playing != self.mouse_note {
            if let Some(old) = self.mouse_note.take() {
                self.note(old, None);
            }
            if let (Some(n), Some(p)) = (playing, pointer) {
                // lower on the key plays louder
                let r = key_rect(n);
                let t = ((p.y - r.top()) / r.height()).clamp(0.0, 1.0);
                self.note(n, Some(0.25 + 0.75 * t));
                self.mouse_note = Some(n);
            }
        }

        let theme = ui.theme().clone();
        let (pal, skin) = (&theme.palette, theme.skin.clone());
        for black in [false, true] {
            for n in (LOW_KEY..=HIGH_KEY).filter(|n| is_black(*n) == black) {
                let held = self.held.contains(&n) || self.mouse_note == Some(n);
                skin.key(
                    &mut ui.painter(),
                    &KeyLook {
                        rect: key_rect(n),
                        black,
                        pressed: held,
                        highlight: held.then_some(GOLD),
                        state: Interaction {
                            hovered: over == Some(n),
                            ..Interaction::idle()
                        },
                    },
                    pal,
                );
            }
        }
        // octave names under the Cs
        let small = theme.typography.scale().color(Color32::from_gray(120));
        for c in (24..=HIGH_KEY).step_by(12) {
            let r = key_rect(c);
            ui.text(
                Pos2::new(r.center().x, r.bottom() - 6.0),
                Align2::CENTER_BOTTOM,
                &format!("C{}", c / 12 - 1),
                &small,
            );
        }
    }

    /// Notes from the computer keyboard (A W S E D … ;), Z and X changing
    /// octave, the space bar as the sustain pedal. Not while a text field
    /// has the keyboard.
    fn computer_keys(&mut self, ui: &mut Ui<'_>) {
        let ctx = ui.egui().clone();
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (events, focused) = ctx.input(|i| (i.events.clone(), i.focused));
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
        if !focused {
            for (_, note) in std::mem::take(&mut self.typing) {
                self.note(note, None);
            }
            if self.space {
                self.space = false;
                self.pedal(64, self.sustain);
            }
        }
    }
}

/// Whether MIDI note `n` is a black key.
fn is_black(n: u8) -> bool {
    matches!(n % 12, 1 | 3 | 6 | 8 | 10)
}

/// Knobs for `params` side by side across `rect`.
fn knob_row(ui: &mut Ui<'_>, rect: Rect, params: &[(&dyn Param, &str, &str)], accent: Color32) {
    let cells = layout::columns(rect, params.len(), 6.0);
    for ((param, label, tip), cell) in params.iter().zip(cells) {
        Knob::new(*param)
            .arc(true)
            .accent(accent)
            .label(*label)
            .tooltip(*tip)
            .show_labelled(ui, cell);
    }
}

/// A segmented switch for a choice parameter, with our own short labels;
/// a click is one edit for the host and undo.
fn segmented_param<E: ParamEnum + Copy>(
    ui: &mut Ui<'_>,
    param: &EnumParam<E>,
    labels: &[&str],
    rect: Rect,
    accent: Color32,
) {
    let mut i = param.value().index();
    let response = Segmented::new(Choice::index(&mut i, labels))
        .accent(accent)
        .show(ui, rect);
    if response.changed {
        let steps = (E::NAMES.len() - 1).max(1) as f32;
        let host = ui.host();
        host.begin_edit(param);
        host.set_param(param, i as f32 / steps);
        host.end_edit(param);
    }
}

/// A latching pill for a pedal; returns whether it was clicked.
fn pedal_button(ui: &mut Ui<'_>, rect: Rect, label: &str, on: bool) -> bool {
    let clicked = ui.pressed_in(rect);
    let theme = ui.theme().clone();
    let look = ButtonLook {
        rect,
        shape: ButtonShape::Pill,
        on,
        accent: EMBER,
        state: Interaction {
            hovered: ui.hovers(rect),
            active: clicked,
            ..Interaction::idle()
        },
    };
    let ink = theme.skin.button(&mut ui.painter(), &look, &theme.palette);
    ui.text_in(
        rect,
        Align2::CENTER_CENTER,
        label,
        &theme.typography.label().color(ink),
    );
    clicked
}

fn hint_text(ui: &mut Ui<'_>, rect: Rect, text: &str) {
    let theme = ui.theme().clone();
    let dim = theme.typography.label().color(theme.palette.text_dim);
    ui.text_in(rect, Align2::LEFT_CENTER, text, &dim);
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

/// The editor: the Vello panel, with the crug panel as its fallback.
pub fn editor(panel: Panel, fallback: Box<dyn Editor>) -> Box<dyn Editor> {
    VelloEditor::new(SIZE, panel, |ui, panel| panel.show(ui))
        .with_theme(theme())
        // Drag the window's corner to scale the whole panel, down to 75%.
        .with_scaling(MIN_SCALE)
        .with_fallback(fallback)
        .boxed()
}
