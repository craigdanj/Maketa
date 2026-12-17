//! End-to-end checks: the plugin plays, the pedals work, `process` never
//! allocates, and the analyser finds a piano's numbers again in its own sound.

use ichos::params::{load_state, save_state, validate};
use ichos::prelude::*;
use ichos::{EventOutput, OfflineRender, OwnedBuffer, Transport, render, render_offline};
use ichos_piano::analysis::{analyse_note, fit_model, to_mono};
use ichos_piano::{IchosPiano, LoadedPiano, Piano, model};

const SR: f64 = 48_000.0;

fn note_on(time: u32, key: u8, velocity: f32) -> Event {
    Event::new(
        time,
        EventKind::NoteOn {
            channel: 0,
            key,
            velocity,
            note_id: -1,
        },
    )
}

fn note_off(time: u32, key: u8) -> Event {
    Event::new(
        time,
        EventKind::NoteOff {
            channel: 0,
            key,
            velocity: 0.5,
            note_id: -1,
        },
    )
}

fn cc(time: u32, cc: u8, value: f32) -> Event {
    Event::new(
        time,
        EventKind::ControlChange {
            channel: 0,
            cc,
            value,
        },
    )
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

/// A piano with no room, so tails are the piano's own.
fn dry() -> IchosPiano {
    let piano = IchosPiano::default();
    piano.params().room.set_plain(0.0);
    piano
}

#[test]
fn parameters_are_valid() {
    validate(&*IchosPiano::default().params()).unwrap();
}

#[test]
fn factory_presets_set_only_real_parameters() {
    let piano = IchosPiano::default();
    let params = piano.params();
    for preset in ichos_piano::factory_presets() {
        for (id, plain) in ichos::params::parse_state(&preset.params).unwrap() {
            let p = params
                .find(id)
                .unwrap_or_else(|| panic!("{}: unknown parameter {id}", preset.name));
            assert!(
                (p.plain_of(p.normalized_of(plain)) - plain).abs() <= plain.abs() * 1e-3 + 1e-3,
                "{}: {id} = {plain} is out of range",
                preset.name
            );
        }
    }
}

#[test]
fn every_piano_plays_and_the_dampers_stop_it() {
    for piano in &Piano::ALL[..6] {
        let mut p = dry();
        p.params().piano.set(*piano);
        let out = render(
            &mut p,
            SR,
            256,
            96_000,
            &[note_on(0, 60, 0.8), note_off(24_000, 60)],
        );
        let (l, r) = (&out[0], &out[1]);
        let playing = rms(&l[2_400..12_000]);
        let after = rms(&l[84_000..96_000]);
        assert!(playing > 0.01, "{piano:?} too quiet: {playing}");
        assert!(
            after < playing * 0.01,
            "{piano:?} rings on: {after} vs {playing}"
        );
        assert!(l != r, "{piano:?} should be stereo");
        let peak = l.iter().chain(r).fold(0.0f32, |a, s| a.max(s.abs()));
        assert!(peak < 1.0, "{piano:?} clips at {peak}");
    }
}

#[test]
fn the_sustain_pedal_holds_notes() {
    let tail = |pedal: bool| {
        let mut p = dry();
        let mut events = vec![note_on(0, 60, 0.8), note_off(4_800, 60)];
        if pedal {
            events.insert(0, cc(0, 64, 1.0));
        }
        let out = render(&mut p, SR, 256, 72_000, &events);
        rms(&out[0][48_000..72_000])
    };
    let (held, damped) = (tail(true), tail(false));
    assert!(held > 30.0 * damped, "held {held}, damped {damped}");
}

#[test]
fn harder_notes_are_louder() {
    let level = |v: f32| {
        let mut p = dry();
        rms(&render(&mut p, SR, 256, 24_000, &[note_on(0, 60, v)])[0])
    };
    let (soft, loud) = (level(0.2), level(1.0));
    let db = 20.0 * (loud / soft).log10();
    assert!((20.0..50.0).contains(&db), "dynamic range {db} dB");
}

#[test]
fn chords_with_the_pedal_dont_clip() {
    let mut p = IchosPiano::default();
    let mut events = vec![cc(0, 64, 1.0)];
    for (i, k) in [24u8, 36, 43, 48, 52, 55, 60, 64, 67, 72]
        .iter()
        .enumerate()
    {
        events.push(note_on(i as u32 * 40, *k, 1.0));
    }
    let out = render(&mut p, SR, 256, 96_000, &events);
    let peak = out.iter().flatten().fold(0.0f32, |a, s| a.max(s.abs()));
    assert!(peak < 1.0, "ten fortissimo notes peak at {peak}");
    assert!(peak > 0.2, "and they should be loud: {peak}");
}

#[test]
fn state_round_trips() {
    let a = IchosPiano::default();
    a.params().piano.set(Piano::ViennaGrand);
    a.params().brightness.set_plain(0.4);
    let saved = save_state(&*a.params());
    let b = IchosPiano::default();
    load_state(&*b.params(), &saved).unwrap();
    assert_eq!(b.params().piano.value(), Piano::ViennaGrand);
    assert!((b.params().brightness.value() - 0.4).abs() < 1e-4);
}

#[test]
fn process_never_allocates() {
    let mut piano = IchosPiano::default();
    let config = ProcessConfig {
        sample_rate: SR,
        max_block_frames: 512,
        input_channels: 0,
        output_channels: 2,
        realtime: true,
    };
    assert!(piano.prepare(&config));
    piano.reset();
    let mut buffer = OwnedBuffer::new(2, 512);
    let mut events: Vec<Event> = vec![cc(0, 64, 1.0), cc(0, 67, 1.0)];
    events.extend((0..40).map(|i| note_on(i * 10, 30 + i as u8, 0.9)));
    events.push(note_on(450, 50, 0.5)); // a re-strike
    events.push(cc(480, 64, 0.0));
    events.push(note_off(500, 40));
    let transport = Transport::default();
    let mut output_events = EventOutput::with_capacity(128);
    let before = ichos::audio_thread::violations();
    for block in 0..60 {
        if block == 30 {
            piano.params().piano.set(Piano::Upright);
        }
        let block_events = if block == 0 { &events[..] } else { &[][..] };
        let mut context =
            ProcessContext::new(block_events, &mut output_events, SR).with_transport(transport);
        buffer.with_buffer(512, |b| {
            let guard = ichos::audio_thread::enter();
            piano.process(b, &mut context);
            drop(guard);
        });
    }
    assert_eq!(
        ichos::audio_thread::violations(),
        before,
        "process() allocated on the audio thread"
    );
}

#[test]
fn the_analyser_finds_a_pianos_numbers_in_its_sound() {
    // record the concert grand…
    let mut p = dry();
    p.params().resonance.set_plain(0.0);
    let key = 48u8;
    let velocity = 0.75;
    let out = render(
        &mut p,
        SR,
        256,
        7 * 48_000,
        &[note_on(2_000, key, velocity)],
    );
    let mono = to_mono(&out);
    // …and fit it starting from the same piano badly voiced: strings that
    // ring too short, a board that pulls too hard, soft hammers, wrong
    // stiffness (one note can't tell two different boards apart)
    let mut base = model::concert_grand();
    base.sustain *= 0.5;
    base.coupling *= 1.6;
    base.hammer_hardness *= 0.4;
    for b in &mut base.inharmonicity {
        *b += 0.3;
    }
    let fit = analyse_note(&mono, SR as u32, None, velocity, &base).unwrap();
    let truth = model::concert_grand();
    println!("{}", ichos_piano::analysis::report(&fit, &base));
    assert_eq!(fit.key, key as f32, "pitch detection");
    let b_ratio = fit.b / truth.inharmonicity(key as f32);
    assert!((0.7..1.4).contains(&b_ratio), "B off by {b_ratio}");
    assert!(
        (fit.strike - truth.strike).abs() < 0.02,
        "strike {} vs {}",
        fit.strike,
        truth.strike
    );
    let fitted = fit_model(&base, "Fitted", std::slice::from_ref(&fit));
    fitted.validate().unwrap();
    // the strings' own sustain and the board's pull trade off against each
    // other, so check what's heard: …
    // …the fitted piano decays the way the recording does
    let replay = ichos_piano::analysis::piano_note(&fitted, 48.0, velocity, 48_000, 7.0);
    let heard = analyse_note(&replay, 48_000, Some(48.0), velocity, &fitted).unwrap();
    for i in 0..3 {
        let gap = (heard.shape.low_at[i] - fit.shape.low_at[i]).abs();
        assert!(
            gap < 3.0,
            "energy {} s in differs by {gap} dB",
            [1, 2, 4][i]
        );
    }
    let bright = |h: f32, t: f32| (h / t).log2().abs();
    assert!(
        bright(fitted.hammer_hardness, truth.hammer_hardness) < 1.0,
        "hammer hardness {} vs {}",
        fitted.hammer_hardness,
        truth.hammer_hardness
    );
    // the fitted piano's strings are now much closer to the grand's
    let gap = |m: &model::PianoModel| {
        (m.inharmonicity(48.0) / truth.inharmonicity(48.0))
            .log10()
            .abs()
    };
    assert!(gap(&fitted) < gap(&base) / 2.0);
    let back = model::PianoModel::parse(&fitted.to_text()).unwrap();
    // and it plays
    let mut q = dry();
    q.params().piano.set(Piano::Custom);
    q.set_custom(LoadedPiano::new(back, 48_000).unwrap());
    let out = render(&mut q, SR, 256, 24_000, &[note_on(0, 60, 0.8)]);
    assert!(rms(&out[0]) > 0.005);
}

#[test]
fn polyphony_cpu_load() {
    // twenty notes under the pedal for 5 s
    let mut p = IchosPiano::default();
    let mut events = vec![cc(0, 64, 1.0)];
    events.extend((0..20).map(|i| note_on(i * 2_400, 36 + 2 * i as u8, 0.8)));
    let rendered = render_offline(
        &mut p,
        &OfflineRender {
            block_frames: 256,
            frames: 240_000,
            events: &events,
            ..Default::default()
        },
    );
    println!(
        "20 pedalled notes, 256-frame blocks: {} ({} oscillators at the end)",
        rendered.load,
        p.active_modes()
    );
}

#[test]
fn keys_are_evenly_voiced() {
    // one piano, many keys: render once so the soundboards are built once
    let mut p = dry();
    p.params().resonance.set_plain(0.0);
    let keys: Vec<u8> = (30..=100).step_by(7).collect();
    let gap = 14_400u32;
    let events: Vec<Event> = keys
        .iter()
        .enumerate()
        .flat_map(|(i, &k)| {
            let t = i as u32 * gap;
            [note_on(t, k, 0.6), note_off(t + 12_000, k)]
        })
        .collect();
    let out = render(&mut p, SR, 256, keys.len() * gap as usize, &events);
    let levels: Vec<f32> = (0..keys.len())
        .map(|i| {
            let s = i * gap as usize + 240;
            let e = rms(&out[0][s..s + 9_600]) + rms(&out[1][s..s + 9_600]);
            20.0 * e.log10()
        })
        .collect();
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let median = sorted[sorted.len() / 2];
    for (k, l) in keys.iter().zip(&levels) {
        assert!(
            (l - median).abs() < 5.0,
            "key {k} at {l:.1} dB, median {median:.1}: {levels:?}"
        );
    }
}

#[test]
fn the_pedal_lets_the_other_strings_ring_along() {
    let tail = |pedal: bool| {
        let mut p = dry();
        let mut events = vec![note_on(10, 60, 0.7)];
        if pedal {
            events.insert(0, cc(0, 64, 1.0));
        }
        let out = render(&mut p, SR, 256, 96_000, &events);
        rms(&out[0][48_000..])
    };
    let (up, down) = (tail(false), tail(true));
    let db = 20.0 * (down / up).log10();
    assert!(
        (3.0..12.0).contains(&db),
        "pedal adds {db} dB after a second"
    );
}
