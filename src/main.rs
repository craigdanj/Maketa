fn main() {
    if let Err(e) = ichos::standalone::run::<ichos_piano::IchosPiano>() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
