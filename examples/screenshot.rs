//! Renders the front panel once and saves it, for checking the layout
//! without a host: `cargo run --release --example screenshot -- panel.ppm`.

use ichos::gui::egui;
use ichos::prelude::Plugin;
use ichos_piano::IchosPiano;
use ichos_piano::status::Status;
use ichos_piano::ui::{Panel, SIZE};
use std::sync::{Arc, Mutex};

fn main() -> eframe::Result {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "panel.ppm".into());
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
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([SIZE.0 as f32, SIZE.1 as f32])
            .with_title("Maketa screenshot"),
        ..Default::default()
    };
    let mut frame = 0;
    eframe::run_ui_native("Maketa screenshot", options, move |ui, _| {
        frame += 1;
        panel.show(ui);
        if frame == 8 {
            let path = path.clone();
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::Screenshot(
                    egui::ScreenshotCallback::new(move |img| {
                        let [w, h] = img.resolution();
                        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                        for px in img.pixels() {
                            out.extend_from_slice(&[px.r(), px.g(), px.b()]);
                        }
                        std::fs::write(&path, out).expect("write screenshot");
                        std::process::exit(0);
                    }),
                ));
        }
        ui.ctx().request_repaint();
    })
}
