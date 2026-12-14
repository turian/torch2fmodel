use pcm_start::{
    LengthMismatch, McGillStart, Start, five_sample_hit, mcgill_start, pcm_magnitude,
    publications_end_from_reversed, publications_start,
};

fn start(sample: usize, frame: usize) -> Start {
    Start { sample, frame }
}

#[test]
fn strict_threshold_and_widened_magnitude() {
    assert!(!five_sample_hit(-39, 40, -40, 40, -40));
    assert!(!five_sample_hit(-40, 40, -40, 40, -40));
    assert!(five_sample_hit(-41, 40, -40, 40, -40));
    assert_eq!(pcm_magnitude(i16::MIN), 32768);
    assert!(five_sample_hit(0, 0, 0, 0, i16::MIN));
    assert!(five_sample_hit(i16::MIN, i16::MIN, i16::MIN, i16::MIN, i16::MIN));
}

#[test]
fn absence_and_zero_sentinel_differ_from_a_hit_at_zero() {
    let at_threshold = [-40; 5];
    for quiet in [&[][..], &at_threshold[..]] {
        assert_eq!(publications_start(quiet, quiet), Ok(None));
        assert_eq!(mcgill_start(quiet, quiet), Ok(McGillStart::ZeroSentinel));
    }
    // Exact equality remains quiet even with activity in both channels.
    let above = [-40, -40, -40, -40, -41];
    assert_eq!(publications_start(&at_threshold, &above), Ok(Some(start(0, 0))));
    let hit = mcgill_start(&at_threshold, &above).unwrap();
    assert_eq!(hit, McGillStart::Hit {
        start: start(0, 0), block_start: 0, left_start: None, right_start: Some(0),
    });
    assert_eq!(hit.source_start(), McGillStart::ZeroSentinel.source_start());
}

#[test]
fn short_prefix_is_eligible_only_in_mcgill() {
    let left = [0; 4];
    let right = [-50, 50, -50, 51];
    assert_eq!(publications_start(&left, &right), Ok(None));
    assert_eq!(mcgill_start(&left, &right), Ok(McGillStart::Hit {
        start: start(0, 0), block_start: 0, left_start: None, right_start: Some(0),
    }));
}

#[test]
fn later_channel_in_first_block_selects_1500() {
    let left = vec![400; 32768];
    let mut right = vec![0; 32768];
    right[1504..].fill(400);
    for (a, b, a_start, b_start) in [
        (&left[..], &right[..], 0, 1500),
        (&right[..], &left[..], 1500, 0),
    ] {
        assert_eq!(publications_start(a, b), Ok(Some(start(0, 0))));
        assert_eq!(mcgill_start(a, b), Ok(McGillStart::Hit {
            start: start(1500, 1), block_start: 0,
            left_start: Some(a_start), right_start: Some(b_start),
        }));
    }
    // Force the same selected sample, isolating the two frame-alignment rules.
    assert_eq!(publications_start(&right, &right), Ok(Some(start(1500, 0))));
    assert_eq!(mcgill_start(&right, &right).unwrap().source_start(), start(1500, 1));
}

#[test]
fn delayed_channel_in_a_later_block_is_ignored_for_mcgill_start() {
    let left = vec![400; 32768];
    let mut right = vec![0; 32768];
    right[4096..].fill(400);
    assert_eq!(publications_start(&left, &right), Ok(Some(start(0, 0))));
    assert_eq!(mcgill_start(&left, &right), Ok(McGillStart::Hit {
        start: start(0, 0), block_start: 0, left_start: Some(0), right_start: None,
    }));
    // Confirm that the omitted channel has a real hit in a later block.
    assert_eq!(publications_start(&right, &right), Ok(Some(start(4092, 2))));
    assert_eq!(mcgill_start(&right, &right), Ok(McGillStart::Hit {
        start: start(4092, 3), block_start: 4088,
        left_start: Some(4092), right_start: Some(4092),
    }));
}

#[test]
fn extending_partial_block_from_eight_to_nine_moves_only_mcgill_sample() {
    let left = [400, 0, 0, 0, 0, 0, 0, 0, 0];
    let right = [0, 0, 0, 0, 0, 0, 0, 0, 400];
    for (len, expected_sample, right_start) in [(8, 0, None), (9, 4, Some(4))] {
        let (a, b) = (&left[..len], &right[..len]);
        assert_eq!(publications_start(a, b), Ok(Some(start(0, 0))));
        assert_eq!(mcgill_start(a, b), Ok(McGillStart::Hit {
            start: start(expected_sample, 0), block_start: 0,
            left_start: Some(0), right_start,
        }));
    }
}

#[test]
fn four_sample_overlap_preserves_the_only_qualifying_window() {
    let left = [0; 2049];
    let mut right = [0; 2049];
    right[2044..2049].fill(41);
    assert_eq!(publications_start(&left, &right), Ok(Some(start(2044, 0))));
    assert_eq!(mcgill_start(&left, &right), Ok(McGillStart::Hit {
        start: start(2044, 1), block_start: 2044, left_start: None, right_start: Some(2044),
    }));
}

#[test]
fn reject_mismatched_lengths_in_both_orders() {
    for (a, b) in [(&[0][..], &[][..]), (&[][..], &[0][..])] {
        assert_eq!(publications_start(a, b), Err(LengthMismatch));
        assert_eq!(mcgill_start(a, b), Err(LengthMismatch));
    }
}

#[test]
fn reversed_search_reports_original_inclusive_end() {
    // Original-time right pulses at 0 and 7, followed by seven quiet samples.
    // The first and last qualifying windows start at 0 and 7; the end is 11.
    let left = [0; 15];
    let mut right = [0; 15];
    right[0] = 201;
    right[7] = 201;
    assert_eq!(publications_start(&left, &right), Ok(Some(start(0, 0))));
    right.reverse();
    assert_eq!(publications_end_from_reversed(&left, &right), Ok(Some(11)));
    assert_eq!(publications_end_from_reversed(&left, &left), Ok(None));
    assert_eq!(publications_end_from_reversed(&right[..4], &left[..4]), Ok(None));
    assert_eq!(publications_end_from_reversed(&[], &left), Err(LengthMismatch));
}

#[test]
fn delaying_one_channel_across_a_block_edge_moves_the_historical_onset_earlier() {
    let mut left = vec![0; 16384];
    left[2048..12288].fill(400);
    for (onset, expected, right_hit) in [(4091, start(4087, 3), Some(4087)), (4092, start(2044, 1), None)] {
        let mut right = vec![0; left.len()];
        right[onset..12288].fill(400);
        assert_eq!(mcgill_start(&left, &right), Ok(McGillStart::Hit {
            start: expected, block_start: 2044, left_start: Some(2044), right_start: right_hit,
        }));
    }
}

#[test]
fn inclusive_upper_remap_at_threshold() {
    let mut left = [201, 0, 0, 0, 0, 0];
    left.reverse();
    let actual = [40, 41].map(|last| {
        let mut right = [0, 40, 40, 40, 40, last];
        right.reverse();
        publications_end_from_reversed(&left, &right)
    });
    assert_eq!(actual, [Ok(Some(4)), Ok(Some(5))]);
}
