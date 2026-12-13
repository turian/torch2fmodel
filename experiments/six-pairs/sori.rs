use sori_metrics::{twof_score, wav};
use std::{env, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let reference = wav::read(Path::new(&args[1]))?;
    let test = wav::read(Path::new(&args[2]))?;
    assert_eq!((reference.sample_rate, reference.channels), (48_000, 2));
    assert_eq!((test.sample_rate, test.channels), (48_000, 2));
    let result = twof_score(&reference.samples, &test.samples, 48_000, 2)?;
    println!("{} {} {}", result.mushra, result.adb, result.avg_mod_diff1);
    Ok(())
}
