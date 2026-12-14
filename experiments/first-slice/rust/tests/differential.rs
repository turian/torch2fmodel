//! Independent, finite test baseline for the Rust-to-Lean trial.
use pcm_start::{LengthMismatch, Start, five_sample_hit, publications_start};

fn sum_of_magnitudes(samples: &[i16]) -> i64 {
    samples.iter().map(|&sample| i64::from(sample).abs()).sum()
}

fn check_predicate(tuple: [i16; 5]) {
    let [a, b, c, d, e] = tuple;
    let expected = sum_of_magnitudes(&tuple) > 200;
    assert_eq!(five_sample_hit(a, b, c, d, e), expected, "tuple={tuple:?}");
}

#[test]
fn scalar_matches_integer_sum() {
    check_predicate([-39, 40, -40, 40, -40]);
    check_predicate([-40, 40, -40, 40, -40]);
    check_predicate([-41, 40, -40, 40, -40]);
    check_predicate([i16::MIN, 0, 0, 0, 0]);

    let alphabet = [i16::MIN, -201, -41, -40, 0, 40, 41, 201, i16::MAX];
    let mut product_cases = 0;
    for mut index in 0..alphabet.len().pow(5) {
        let tuple = std::array::from_fn(|_| {
            let sample = alphabet[index % alphabet.len()];
            index /= alphabet.len();
            sample
        });
        check_predicate(tuple);
        product_cases += 1;
    }

    let mut single_coordinate_cases = 0;
    for slot in 0..5 {
        for sample in i16::MIN..=i16::MAX {
            let mut tuple = [0; 5];
            tuple[slot] = sample;
            check_predicate(tuple);
            single_coordinate_cases += 1;
        }
    }
    println!("scalar cases: 4 anchors, {product_cases} product, {single_coordinate_cases} single-coordinate");
}

// Search each channel separately. Compute the frame by enumerating the
// file-origin grid and checking frame coverage of the chosen sample.
fn oracle(left: &[i16], right: &[i16]) -> Result<Option<Start>, LengthMismatch> {
    if left.len() != right.len() {
        return Err(LengthMismatch);
    }
    let sample = [left, right]
        .iter()
        .filter_map(|channel| channel.windows(5).position(|w| sum_of_magnitudes(w) > 200))
        .min();
    Ok(sample.map(|sample| {
        let frame = (0..left.len())
            .step_by(1024)
            .position(|start| (start..start + 2048).contains(&sample))
            .expect("a file sample belongs to a grid frame");
        Start { sample, frame }
    }))
}

fn compare_scan(left: &[i16], right: &[i16], case: &str) {
    assert_eq!(publications_start(left, right), oracle(left, right), "case={case}");
}

// A loud sample at j can qualify a complete window starting four samples earlier.
#[test]
fn distinguish_the_first_loud_sample_from_the_first_qualifying_window() {
    let silent = vec![0_i16; 2048];
    let mut reference = silent.clone();
    reference[1024..=1028].fill(201);

    let early = Start { sample: 1020, frame: 0 };
    assert_eq!(oracle(&reference, &silent), Ok(Some(early)));
    assert_eq!(publications_start(&reference, &silent), Ok(Some(early)));

    // Leave only the last loud sample. The earliest qualifying window now starts at the hop.
    reference[1024..1028].fill(0);
    let at_hop = Start { sample: 1024, frame: 0 };
    assert_eq!(oracle(&reference, &silent), Ok(Some(at_hop)));
    let start = publications_start(&reference, &silent).unwrap().unwrap();
    assert_eq!(start.sample, at_hop.sample);
    assert_eq!(start.frame, at_hop.frame, "the isolated impulse must retain the preceding frame");
}

#[test]
fn borrowed_onset_matches_independent_windows_and_frames() {
    compare_scan(&[0, 41, 41, 41, 41, 41], &[0; 6], "only-start-1");
    compare_scan(&[0; 5], &[41; 5], "right-only-start-0");
    compare_scan(&[0; 5], &[0; 4], "short-right");
    compare_scan(&[0; 4], &[0; 5], "short-left");

    let alphabet = [(0, 0), (-41, 0), (0, 41), (40, -40)];
    let mut short_cases = 0;
    for len in 0..=6 {
        for encoding in 0..alphabet.len().pow(len) {
            let mut index = encoding;
            let (left, right): (Vec<_>, Vec<_>) = (0..len)
                .map(|_| {
                    let pair = alphabet[index % alphabet.len()];
                    index /= alphabet.len();
                    pair
                })
                .unzip();
            compare_scan(&left, &right, &format!("length={len}, encoding={encoding}"));
            short_cases += 1;
        }
    }

    let mut placed_cases = 0;
    for first in [0, 1, 2, 1022, 1023, 1024, 1025, 2043, 2044, 2047, 2048, 2049, 4096] {
        for gap in [0, 1, 5, 1024] {
            let mut a = vec![0; first + gap + 5];
            let mut b = vec![0; a.len()];
            a[first..first + 5].fill(41);
            b[first + gap..].fill(-41);
            for (swapped, (left, right)) in [(&a, &b), (&b, &a)].into_iter().enumerate() {
                compare_scan(left, right, &format!("first={first}, gap={gap}, swapped={swapped}"));
                placed_cases += 1;
            }
        }
    }
    println!("scanner cases: 4 anchors, {short_cases} short stereo sequences, {placed_cases} placed stereo onsets");
}
