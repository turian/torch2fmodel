//! Arguments: reference and test paths, pair after pair. Each input line lists pair indices to score.
use sori_metrics::{twof_score, wav};
use std::{env, io, io::BufRead, path::Path};

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let pairs: Vec<_> = args
        .chunks(2)
        .map(|p| (wav::read(Path::new(&p[0])).unwrap(), wav::read(Path::new(&p[1])).unwrap()))
        .collect();
    for line in io::stdin().lock().lines() {
        for index in line.unwrap().split_whitespace() {
            let (reference, test) = &pairs[index.parse::<usize>().unwrap()];
            let result = twof_score(&reference.samples, &test.samples, 48_000, 2).unwrap();
            print!("{} ", result.mushra);
        }
        println!();
    }
}
