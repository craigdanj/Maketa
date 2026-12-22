//! Renders the front panel once and saves it as a PNG, for checking the
//! layout without a host: `cargo run --release --example screenshot -- panel.png`.
//! Needs a GPU. The egui parts (preset bar, undo, CPU) are left out.

use ichos::prelude::Plugin;
use ichos_piano::IchosPiano;
use ichos_piano::status::Status;
use ichos_piano::ui::vello::{Panel, SIZE, theme};
use std::sync::{Arc, Mutex};

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "panel.png".into());
    let piano = IchosPiano::default();
    let (tx, _rx) = ichos::event_queue(16);
    let library = ichos::PresetLibrary::new(&IchosPiano::INFO, ichos_piano::factory_presets());
    let mut panel = Panel::new(
        piano.params(),
        piano.shared(),
        Arc::new(Status::default()),
        Arc::new(Mutex::new(tx)),
        library,
    );
    let Some(shot) = ichos::vello::offscreen::render(SIZE, 2.0, theme(), |ui| panel.show(ui))
    else {
        eprintln!("no GPU to draw with");
        std::process::exit(1);
    };
    shot.save_png(path.as_ref()).expect("write screenshot");
    println!("wrote {path}");
}
