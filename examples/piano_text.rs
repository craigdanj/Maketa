//! Prints a built-in piano as an `.ichospiano` file, to edit and play with
//! `--piano FILE` (in `note`, `demo` or the plugin's From Recording):
//! `cargo run --release --example piano_text -- [NAME] > my.ichospiano`.

use ichos_piano::model::built_in;

fn main() {
    let name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "ConcertGrand".into());
    let pianos = built_in();
    let Some(m) = pianos
        .iter()
        .find(|m| m.name.replace([' ', '-'], "").eq_ignore_ascii_case(&name))
    else {
        let names: Vec<_> = pianos
            .iter()
            .map(|m| m.name.replace([' ', '-'], ""))
            .collect();
        eprintln!("no built-in piano {name}; try one of {}", names.join(", "));
        std::process::exit(2);
    };
    print!("{}", m.to_text());
}
