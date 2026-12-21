//! crug controls bound to Ichos parameters.
//!
//! crug widgets edit plain values; these read the parameter, show the
//! widget, and send any change through the editor's host as an automation
//! gesture (begin, set…, end), so DAWs record it and undo sees one step per
//! drag. Right-click offers MIDI learn.

use crug::prelude::*;
use ichos::gui::egui::{Color32, Response, Ui};
use ichos::gui::{gui_host, midi_learn_menu};
use ichos::params::{EnumParam, FloatParam, Param, ParamEnum};

/// Knob diameter across the panel.
const KNOB: f32 = 46.0;

/// Sends a drag as one gesture, or a click, wheel step or reset as a whole
/// gesture of its own.
fn send(ui: &Ui, response: &Response, param: &dyn Param, normalized: f32) {
    let host = gui_host(ui.ctx());
    if response.drag_started() {
        host.begin_edit(param);
        host.set_param(param, normalized);
    } else if response.drag_stopped() {
        host.set_param(param, normalized);
        host.end_edit(param);
    } else if response.dragged() {
        if response.changed() {
            host.set_param(param, normalized);
        }
    } else if response.changed() {
        host.begin_edit(param);
        host.set_param(param, normalized);
        host.end_edit(param);
    }
}

/// A knob for a float parameter. `log` for ranges skewed towards the low
/// end (sustain, touch, room size).
pub fn knob(ui: &mut Ui, param: &FloatParam, label: &str, accent: Color32, log: bool) -> Response {
    let range = param.range();
    let mut v = param.value();
    let unit = param.unit().trim().to_string();
    let mut k = Knob::new(&mut v, range.min()..=range.max())
        .diameter(KNOB)
        .label(label)
        .accent(accent)
        .default_value(param.default_value())
        .formatter(move |x| {
            let n = param.normalized_of(x);
            format!("{} {unit}", param.format_normalized(n))
                .trim()
                .to_string()
        });
    if log {
        k = k.logarithmic();
    }
    let response = ui.add(k);
    send(ui, &response, param, param.normalized_of(v));
    midi_learn_menu(ui, &response, param);
    response
}

/// A segmented switch for a choice parameter.
pub fn segmented<E: ParamEnum + Copy>(
    ui: &mut Ui,
    param: &EnumParam<E>,
    labels: &[&str],
    accent: Color32,
    width: f32,
) -> Response {
    let mut i = param.value().index();
    let response = ui.add(
        Segmented::new(&mut i, labels)
            .accent(accent)
            .segment_width(width)
            .height(28.0),
    );
    let steps = (E::NAMES.len() - 1).max(1) as f32;
    send(ui, &response, param, i as f32 / steps);
    midi_learn_menu(ui, &response, param);
    response
}
