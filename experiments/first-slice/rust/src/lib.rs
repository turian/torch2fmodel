//! Boundary search on two reference channels in signed PCM16 counts.
//! Sample and FFT frame indices are zero-based. Both profiles assume the first
//! reference sample is sample zero. The publications profile also exposes the
//! inclusive high sample using borrowed input supplied in reverse time order.

#![forbid(unsafe_code)]

const WINDOW: usize = 5;
const BLOCK: usize = 2048;
const STRIDE: usize = BLOCK - (WINDOW - 1);
const HOP: usize = 1024;
const THRESHOLD: i32 = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LengthMismatch;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Start {
    pub sample: usize,
    pub frame: usize,
}

/// The winning block and each channel's first qualifying file-relative start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McGillStart {
    Hit {
        start: Start,
        block_start: usize,
        left_start: Option<usize>,
        right_start: Option<usize>,
    },
    ZeroSentinel,
}

impl McGillStart {
    /// McGill exposes sample zero for silence as well as for a true hit there.
    pub fn source_start(self) -> Start {
        match self {
            Self::Hit { start, .. } => start,
            Self::ZeroSentinel => Start { sample: 0, frame: 0 },
        }
    }
}

pub fn pcm_magnitude(sample: i16) -> i32 {
    let wide = sample as i32;
    if wide < 0 { -wide } else { wide }
}

/// The sum is at most 5 × 32768 = 163840, including five i16::MIN values.
pub fn five_sample_hit(a: i16, b: i16, c: i16, d: i16, e: i16) -> bool {
    let sum = pcm_magnitude(a) + pcm_magnitude(b) + pcm_magnitude(c)
        + pcm_magnitude(d) + pcm_magnitude(e);
    sum > THRESHOLD
}

fn full_window_hit(channel: &[i16], i: usize) -> bool {
    five_sample_hit(
        channel[i],
        channel[i + 1],
        channel[i + 2],
        channel[i + 3],
        channel[i + 4],
    )
}

/// Earliest complete qualifying window in either channel. The frame grid has
/// zero origin, 2048 samples per frame and 1024 per hop. All frame starts
/// before EOF are candidates (right padding allowed). Return the first frame
/// overlapping the onset, including the preceding hop when it covers the hit.
pub fn publications_start(left: &[i16], right: &[i16]) -> Result<Option<Start>, LengthMismatch> {
    if left.len() != right.len() {
        return Err(LengthMismatch);
    }
    let mut i = 0;
    while left.len() - i >= WINDOW {
        if full_window_hit(left, i) || full_window_hit(right, i) {
            let hop = i / HOP;
            let frame = if hop == 0 { 0 } else { hop - 1 };
            return Ok(Some(Start { sample: i, frame }));
        }
        i += 1;
    }
    Ok(None)
}

/// Inclusive original-time end of the last complete qualifying window. Each
/// input slice must already be in reverse chronological order. Both share one
/// time axis. This function does not copy or modify either slice.
pub fn publications_end_from_reversed(
    left: &[i16],
    right: &[i16],
) -> Result<Option<usize>, LengthMismatch> {
    match publications_start(left, right) {
        Ok(Some(hit)) => Ok(Some(left.len() - 1 - hit.sample)),
        Ok(None) => Ok(None),
        Err(mismatch) => Err(mismatch),
    }
}

fn mcgill_channel_start(channel: &[i16], begin: usize, end: usize) -> Option<usize> {
    let mut i = begin;
    if end - begin < WINDOW {
        // PQ_DataStart tests the sum of the available prefix even for N < 5.
        let mut sum = 0;
        while i < end {
            sum += pcm_magnitude(channel[i]);
            i += 1;
        }
        return if sum > THRESHOLD { Some(begin) } else { None };
    }
    let last_start = end - WINDOW;
    while i <= last_start {
        if full_window_hit(channel, i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Forward half of McGill v1r0 PQdataBoundary, with StartS = 0 and Ns equal to
/// the channel length. Select the later eligible channel start in the first
/// active block. PQ_Bounds aligns that sample down to its hop (Fstart).
pub fn mcgill_start(left: &[i16], right: &[i16]) -> Result<McGillStart, LengthMismatch> {
    if left.len() != right.len() {
        return Err(LengthMismatch);
    }
    let mut begin = 0;
    while begin < left.len() {
        let remaining = left.len() - begin;
        let end = if remaining > BLOCK { begin + BLOCK } else { left.len() };
        let left_start = mcgill_channel_start(left, begin, end);
        let right_start = mcgill_channel_start(right, begin, end);
        let sample = match (left_start, right_start) {
            (Some(l), Some(r)) => Some(if l > r { l } else { r }),
            (Some(i), None) | (None, Some(i)) => Some(i),
            (None, None) => None,
        };
        if let Some(i) = sample {
            return Ok(McGillStart::Hit {
                start: Start { sample: i, frame: i / HOP },
                block_start: begin,
                left_start,
                right_start,
            });
        }
        if remaining <= STRIDE {
            break;
        }
        begin += STRIDE;
    }
    Ok(McGillStart::ZeroSentinel)
}
