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

pub mod body;
pub mod engine;
pub mod model;
