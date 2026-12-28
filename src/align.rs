use std::f64::consts::PI;
use std::fmt;
use std::str::FromStr;

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;

use crate::audio::AudioBuffer;
use crate::error::AudiffError;

/// Alignment offset of the instrumental track relative to the full track.
///
/// Sign convention:
/// - Positive offset: the instrumental starts *later* on the full track's timeline
///   (`full[t]` aligns with `inst[t - offset]`).
/// - Negative offset: the instrumental has extra lead-in before the full track begins
///   (`full[t]` aligns with `inst[t + |offset|]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Offset {
    /// Offset specified in seconds (may be fractional or negative).
    Seconds(f64),
    /// Offset specified directly in sample frames at the full track's sample rate.
    Samples(i64),
}

impl Offset {
    /// Converts the offset to a (potentially fractional) number of sample frames.
    pub fn to_samples(self, sample_rate: u32) -> f64 {
        match self {
            Self::Seconds(secs) => secs * f64::from(sample_rate),
            Self::Samples(samples) => samples as f64,
        }
    }

    /// Converts the offset to seconds.
    pub fn to_secs(self, sample_rate: u32) -> f64 {
        match self {
            Self::Seconds(secs) => secs,
            Self::Samples(samples) => samples as f64 / f64::from(sample_rate),
        }
    }
}

impl fmt::Display for Offset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Seconds(s) => write!(f, "{s:+.6}s"),
            Self::Samples(n) => write!(f, "{n:+}smp"),
        }
    }
}

impl FromStr for Offset {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_offset(s)
    }
}

/// Parses a human-friendly offset string.
///
/// Accepted formats:
/// - Seconds: `1.5`, `-0.25s`, `+2s`
/// - Milliseconds: `250ms`, `-12.5ms`
/// - Samples: `4410smp`, `-512samples`
/// - Timestamp: `1:02.5`, `-0:03.250`, `0:01:02.5`
pub fn parse_offset(input: &str) -> Result<Offset, AudiffError> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err(AudiffError::InvalidOption(
            "offset cannot be empty".to_string(),
        ));
    }

    let lower = raw.to_ascii_lowercase();

    if let Some(num) = lower
        .strip_suffix("samples")
        .or_else(|| lower.strip_suffix("sample"))
        .or_else(|| lower.strip_suffix("smp"))
    {
        let n: i64 = num
            .trim()
            .parse()
            .map_err(|_| AudiffError::InvalidOption(format!("invalid sample offset '{input}'")))?;
        return Ok(Offset::Samples(n));
    }

    if let Some(num) = lower.strip_suffix("ms") {
        let ms: f64 = num.trim().parse().map_err(|_| {
            AudiffError::InvalidOption(format!("invalid millisecond offset '{input}'"))
        })?;
        if !ms.is_finite() {
            return Err(AudiffError::InvalidOption(format!(
                "offset must be finite: '{input}'"
            )));
        }
        return Ok(Offset::Seconds(ms / 1_000.0));
    }

    if lower.contains(':') {
        let (sign, rest) = if let Some(r) = lower.strip_prefix('-') {
            (-1.0, r)
        } else if let Some(r) = lower.strip_prefix('+') {
            (1.0, r)
        } else {
            (1.0, lower.as_str())
        };
        let parts: Vec<&str> = rest.split(':').collect();
        let secs = match parts.as_slice() {
            [mm, ss] => {
                let m: f64 = mm.parse().map_err(|_| {
                    AudiffError::InvalidOption(format!("invalid timestamp offset '{input}'"))
                })?;
                let s: f64 = ss.parse().map_err(|_| {
                    AudiffError::InvalidOption(format!("invalid timestamp offset '{input}'"))
                })?;
                m * 60.0 + s
            }
            [hh, mm, ss] => {
                let h: f64 = hh.parse().map_err(|_| {
                    AudiffError::InvalidOption(format!("invalid timestamp offset '{input}'"))
                })?;
                let m: f64 = mm.parse().map_err(|_| {
                    AudiffError::InvalidOption(format!("invalid timestamp offset '{input}'"))
                })?;
                let s: f64 = ss.parse().map_err(|_| {
                    AudiffError::InvalidOption(format!("invalid timestamp offset '{input}'"))
                })?;
                h * 3600.0 + m * 60.0 + s
            }
            _ => {
                return Err(AudiffError::InvalidOption(format!(
                    "invalid timestamp offset '{input}'"
                )));
            }
        };
        if !secs.is_finite() {
            return Err(AudiffError::InvalidOption(format!(
                "offset must be finite: '{input}'"
            )));
        }
        return Ok(Offset::Seconds(sign * secs));
    }

    let num = lower.strip_suffix('s').unwrap_or(&lower).trim();
    let secs: f64 = num
        .parse()
        .map_err(|_| AudiffError::InvalidOption(format!("invalid offset '{input}'")))?;
    if !secs.is_finite() {
        return Err(AudiffError::InvalidOption(format!(
            "offset must be finite: '{input}'"
        )));
    }
    Ok(Offset::Seconds(secs))
}

/// Result of automatic cross-correlation alignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignmentResult {
    /// Total detected offset in samples (integer + fractional).
    pub offset_samples: f64,
    /// Nearest integer sample offset.
    pub integer_offset: i64,
    /// Sub-sample fractional remainder in `[-0.5, 0.5]`.
    pub fractional_offset: f64,
    /// Total detected offset in seconds.
    pub offset_secs: f64,
    /// Peak-to-sidelobe ratio (higher = stronger alignment lock; >8 is typically solid).
    pub confidence: f32,
    /// `true` if the correlation peak had negative sign (inverted instrumental polarity).
    pub inverted_polarity: bool,
}

/// Estimates the exact sample offset aligning `inst` to `full` using two-stage
/// regularized GCC-PHAT FFT cross-correlation.
///
/// Both buffers must share the same `sample_rate`.
pub fn find_alignment(
    full: &AudioBuffer,
    inst: &AudioBuffer,
    center_offset_samples: f64,
    search_window_secs: f64,
    sub_sample: bool,
) -> Result<AlignmentResult, AudiffError> {
    if full.is_empty() {
        return Err(AudiffError::EmptyAudio("full"));
    }
    if inst.is_empty() {
        return Err(AudiffError::EmptyAudio("instrumental"));
    }
    if full.sample_rate != inst.sample_rate {
        return Err(AudiffError::InvalidOption(format!(
            "buffers must share a sample rate before alignment ({} vs {})",
            full.sample_rate, inst.sample_rate
        )));
    }
    if !search_window_secs.is_finite() || search_window_secs < 0.0 {
        return Err(AudiffError::InvalidOption(
            "search window must be a non-negative finite number".to_string(),
        ));
    }

    let sr = full.sample_rate;
    let full_mono = full.to_mono();
    let inst_mono = inst.to_mono();
    let center = center_offset_samples.round() as i64;
    let search_samples = (search_window_secs * f64::from(sr)).round() as i64;

    // Stage 1: Coarse search at 8x decimation over up to 60s of energetic instrumental audio.
    const DECIM: usize = 8;
    let coarse_offset =
        if search_samples > 2_048 && full_mono.len() > DECIM * 64 && inst_mono.len() > DECIM * 64 {
            let full_dec = decimate_box(&full_mono, DECIM);
            let inst_dec = decimate_box(&inst_mono, DECIM);
            let sr_dec = (sr as usize / DECIM).max(1);
            let max_win_dec = sr_dec * 60;
            let (inst_seg_start, inst_seg_len) = select_energetic_window(&inst_dec, max_win_dec);

            let center_dec = center / DECIM as i64;
            let search_dec = (search_samples / DECIM as i64) + 16;

            if let Some((lag_dec, _, _)) = gcc_phat_search(
                &full_dec,
                &inst_dec,
                inst_seg_start,
                inst_seg_len,
                center_dec,
                search_dec,
                false,
            ) {
                lag_dec.round() as i64 * DECIM as i64
            } else {
                center
            }
        } else {
            center
        };

    // Stage 2: Fine search at full sample rate around the coarse estimate.
    let fine_max_win = (sr as usize) * 30;
    let (inst_seg_start, inst_seg_len) = select_energetic_window(&inst_mono, fine_max_win);
    let fine_radius = search_samples.min((DECIM as i64) * 256).max(256);

    let (offset_samples, confidence, inverted_polarity) = gcc_phat_search(
        &full_mono,
        &inst_mono,
        inst_seg_start,
        inst_seg_len,
        coarse_offset,
        fine_radius,
        sub_sample,
    )
    .ok_or_else(|| AudiffError::NoOverlap {
        offset_samples: center,
        full_frames: full.num_frames(),
        inst_frames: inst.num_frames(),
    })?;

    let integer_offset = offset_samples.round() as i64;
    let fractional_offset = if sub_sample {
        offset_samples - integer_offset as f64
    } else {
        0.0
    };

    Ok(AlignmentResult {
        offset_samples: integer_offset as f64 + fractional_offset,
        integer_offset,
        fractional_offset,
        offset_secs: (integer_offset as f64 + fractional_offset) / f64::from(sr),
        confidence,
        inverted_polarity,
    })
}

/// Applies a fractional sample shift in `[-0.5, 0.5]` using a 31-tap Blackman-Harris
/// windowed-sinc interpolation kernel.
///
/// Positive `frac_samples` delays (shifts right) the signal so `out[t] = in[t - frac]`.
pub fn apply_fractional_shift(buffer: &AudioBuffer, frac_samples: f64) -> AudioBuffer {
    if frac_samples.abs() < 1e-4 || buffer.is_empty() {
        return buffer.clone();
    }

    const HALF_TAPS: isize = 15;
    const TAPS: usize = (HALF_TAPS as usize) * 2 + 1;

    let mut kernel = [0.0_f64; TAPS];
    let mut sum = 0.0_f64;
    for (idx, k_val) in kernel.iter_mut().enumerate() {
        let k = idx as isize - HALF_TAPS;
        let x = k as f64 - frac_samples;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        };
        let window = blackman_harris_centered(x, HALF_TAPS as f64 + 0.5);
        let coeff = sinc * window;
        *k_val = coeff;
        sum += coeff;
    }

    let kernel_f32: [f32; TAPS] = kernel.map(|c| (c / sum) as f32);
    let frames = buffer.num_frames();

    let shifted_channels = buffer
        .channels
        .iter()
        .map(|ch| {
            let mut out = vec![0.0_f32; frames];
            for (n, dst) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let n_isize = n as isize;
                for (tap_idx, &coeff) in kernel_f32.iter().enumerate() {
                    let src_idx = n_isize - (tap_idx as isize - HALF_TAPS);
                    if src_idx >= 0 && (src_idx as usize) < frames {
                        acc += ch[src_idx as usize] * coeff;
                    }
                }
                *dst = acc;
            }
            out
        })
        .collect();

    AudioBuffer {
        sample_rate: buffer.sample_rate,
        channels: shifted_channels,
    }
}

fn blackman_harris_centered(x: f64, half_width: f64) -> f64 {
    if x.abs() >= half_width {
        return 0.0;
    }
    let u = (x + half_width) / (2.0 * half_width); // in [0, 1]
    const A0: f64 = 0.35875;
    const A1: f64 = 0.48829;
    const A2: f64 = 0.14128;
    const A3: f64 = 0.01168;
    A0 - A1 * (2.0 * PI * u).cos() + A2 * (4.0 * PI * u).cos() - A3 * (6.0 * PI * u).cos()
}

fn decimate_box(samples: &[f32], factor: usize) -> Vec<f32> {
    let inv = 1.0 / factor as f32;
    samples
        .chunks_exact(factor)
        .map(|chunk| chunk.iter().copied().sum::<f32>() * inv)
        .collect()
}

/// Selects a contiguous window of up to `max_len` samples with the highest RMS energy.
fn select_energetic_window(samples: &[f32], max_len: usize) -> (usize, usize) {
    let n = samples.len();
    if n <= max_len {
        return (0, n);
    }

    let step = (max_len / 4).max(1);
    let mut best_start = 0_usize;
    let mut best_energy = -1.0_f64;

    let mut start = 0_usize;
    while start + max_len <= n {
        let energy: f64 = samples[start..start + max_len]
            .iter()
            .step_by(4)
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        if energy > best_energy {
            best_energy = energy;
            best_start = start;
        }
        start += step;
    }

    (best_start, max_len)
}

/// Runs regularized GCC-PHAT cross-correlation between a window of `inst` and the
/// search slice of `full` around `center_offset ± search_radius`.
///
/// Returns `(offset_samples, confidence_psr, inverted_polarity)`.
fn gcc_phat_search(
    full: &[f32],
    inst: &[f32],
    inst_seg_start: usize,
    inst_seg_len: usize,
    center_offset: i64,
    search_radius: i64,
    sub_sample: bool,
) -> Option<(f64, f32, bool)> {
    if full.is_empty() || inst_seg_len == 0 {
        return None;
    }

    let full_len = full.len() as i64;
    let inst_start = inst_seg_start as i64;
    let inst_len = inst_seg_len as i64;

    // Candidate offset `d` means `full[t]` aligns with `inst[t - d]`,
    // so `inst[inst_start .. inst_start + inst_len]` aligns with
    // `full[inst_start + d .. inst_start + inst_len + d]`.
    let min_offset = center_offset - search_radius;
    let max_offset = center_offset + search_radius;

    // Slice of `full` covering all candidate alignments.
    let full_slice_start = (inst_start + min_offset).max(0);
    let full_slice_end = (inst_start + inst_len + max_offset).min(full_len);
    if full_slice_end <= full_slice_start {
        return None;
    }

    let full_slice = &full[full_slice_start as usize..full_slice_end as usize];
    let inst_slice = &inst[inst_seg_start..inst_seg_start + inst_seg_len];

    // Linear cross-correlation requires FFT size >= len(A) + len(B) - 1.
    let fft_len = (full_slice.len() + inst_slice.len())
        .next_power_of_two()
        .max(64);

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    let mut full_buf = vec![0.0_f32; fft_len];
    full_buf[..full_slice.len()].copy_from_slice(full_slice);

    let mut inst_buf = vec![0.0_f32; fft_len];
    inst_buf[..inst_slice.len()].copy_from_slice(inst_slice);

    let mut full_spec = r2c.make_output_vec();
    let mut inst_spec = r2c.make_output_vec();

    r2c.process(&mut full_buf, &mut full_spec).ok()?;
    r2c.process(&mut inst_buf, &mut inst_spec).ok()?;

    // Cross-power spectrum with regularized PHAT whitening.
    let mut cross: Vec<Complex<f32>> = full_spec
        .iter()
        .zip(inst_spec.iter())
        .map(|(&f, &i)| f * i.conj())
        .collect();

    let mean_mag: f32 = cross.iter().map(|c| c.norm()).sum::<f32>() / (cross.len().max(1) as f32);
    let eps = (mean_mag * 1e-2).max(1e-12);

    for c in &mut cross {
        let mag = c.norm();
        *c /= mag + eps;
    }
    // Real-valued inverse FFT requires DC and Nyquist bins to have zero imaginary part.
    cross[0].im = 0.0;
    if let Some(last) = cross.last_mut() {
        last.im = 0.0;
    }

    let mut corr = vec![0.0_f32; fft_len];
    c2r.process(&mut cross, &mut corr).ok()?;

    // In circular correlation `corr[k]` corresponds to signed lag `k` (if `k < fft_len/2`)
    // or `k - fft_len` (if `k >= fft_len/2`), where `lag = full_idx - inst_idx` inside the slices.
    // Mapping slice lag back to global offset:
    //   full_slice[lag] == full[full_slice_start + lag] aligns with inst[inst_start],
    //   so global_offset = full_slice_start + lag - inst_start.
    let lag_bias = full_slice_start - inst_start;
    let valid_min_lag = (min_offset - lag_bias).max(-(inst_len - 1));
    let valid_max_lag = (max_offset - lag_bias).min(full_slice.len() as i64 - 1);
    if valid_min_lag > valid_max_lag {
        return None;
    }

    let fft_len_i64 = fft_len as i64;
    let lag_to_idx = |lag: i64| -> usize { lag.rem_euclid(fft_len_i64) as usize };

    let mut best_lag = valid_min_lag;
    let mut best_val = 0.0_f32;
    let mut best_abs = -1.0_f32;

    for lag in valid_min_lag..=valid_max_lag {
        let v = corr[lag_to_idx(lag)];
        let a = v.abs();
        if a > best_abs {
            best_abs = a;
            best_val = v;
            best_lag = lag;
        }
    }

    // Compute peak-to-sidelobe ratio (confidence) over the searched range excluding ±16 samples.
    let mut side_sq_sum = 0.0_f64;
    let mut side_count = 0_usize;
    for lag in valid_min_lag..=valid_max_lag {
        if (lag - best_lag).abs() > 16 {
            let v = f64::from(corr[lag_to_idx(lag)]);
            side_sq_sum += v * v;
            side_count += 1;
        }
    }
    let side_rms = if side_count > 0 {
        (side_sq_sum / side_count as f64).sqrt() as f32
    } else {
        1e-9
    };
    let confidence = best_abs / side_rms.max(1e-9);

    let frac = if sub_sample && best_lag > valid_min_lag && best_lag < valid_max_lag {
        refine_sub_sample_peak(&corr, best_lag, fft_len_i64, best_val >= 0.0)
    } else {
        0.0
    };

    let global_offset = (best_lag + lag_bias) as f64 + frac;
    Some((global_offset, confidence, best_val < 0.0))
}

/// Refines an integer cross-correlation peak to sub-sample accuracy in `[-0.5, 0.5]`
/// by maximizing the Blackman-Harris windowed-sinc interpolation of the correlation peak.
fn refine_sub_sample_peak(corr: &[f32], peak_lag: i64, fft_len: i64, positive: bool) -> f64 {
    const HALF_TAPS: isize = 16;
    let sign = if positive { 1.0_f64 } else { -1.0_f64 };

    let eval = |delta: f64| -> f64 {
        let mut acc = 0.0_f64;
        for k in -HALF_TAPS..=HALF_TAPS {
            let idx = (peak_lag + k as i64).rem_euclid(fft_len) as usize;
            let x = k as f64 - delta;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                let px = PI * x;
                px.sin() / px
            };
            let w = blackman_harris_centered(x, HALF_TAPS as f64 + 0.5);
            acc += f64::from(corr[idx]) * sinc * w;
        }
        sign * acc
    };

    // Coarse scan across [-0.5, 0.5] in 0.05-sample steps to bracket the maximum cleanly.
    const STEPS: usize = 20;
    let mut best_i = STEPS / 2;
    let mut best_y = f64::NEG_INFINITY;
    for i in 0..=STEPS {
        let d = -0.5 + (i as f64) / (STEPS as f64);
        let y = eval(d);
        if y > best_y {
            best_y = y;
            best_i = i;
        }
    }

    let step = 1.0 / (STEPS as f64);
    let mut lo = (-0.5 + (best_i as f64 - 1.0) * step).max(-0.5);
    let mut hi = (-0.5 + (best_i as f64 + 1.0) * step).min(0.5);

    // Golden-section search for <0.001-sample precision.
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = hi - (hi - lo) * INV_PHI;
    let mut d = lo + (hi - lo) * INV_PHI;
    let mut fc = eval(c);
    let mut fd = eval(d);

    for _ in 0..18 {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - (hi - lo) * INV_PHI;
            fc = eval(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + (hi - lo) * INV_PHI;
            fd = eval(d);
        }
    }

    (0.5 * (lo + hi)).clamp(-0.5, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_various_offset_formats() {
        assert_eq!(parse_offset("1.5").unwrap(), Offset::Seconds(1.5));
        assert_eq!(parse_offset("-0.25s").unwrap(), Offset::Seconds(-0.25));
        assert_eq!(parse_offset("+250ms").unwrap(), Offset::Seconds(0.25));
        assert_eq!(parse_offset("-12.5ms").unwrap(), Offset::Seconds(-0.0125));
        assert_eq!(parse_offset("4410smp").unwrap(), Offset::Samples(4410));
        assert_eq!(parse_offset("-512samples").unwrap(), Offset::Samples(-512));
        assert_eq!(parse_offset("1:02.5").unwrap(), Offset::Seconds(62.5));
        assert_eq!(parse_offset("-0:03.25").unwrap(), Offset::Seconds(-3.25));
        assert!(parse_offset("").is_err());
        assert!(parse_offset("abc").is_err());
    }

    fn pseudo_noise(seed: u64, len: usize) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            out.push(u * 0.4);
        }
        out
    }

    #[test]
    fn auto_align_finds_positive_and_negative_offsets_with_vocals() {
        let sr = 44_100;
        let inst_raw = pseudo_noise(12345, sr as usize * 3);
        let vocals = pseudo_noise(99999, sr as usize * 4);

        // Case 1: instrumental starts 15,321 samples into full track.
        let shift_pos = 15_321_usize;
        let mut full_pos = vocals.clone();
        for (i, &s) in inst_raw.iter().enumerate() {
            full_pos[shift_pos + i] += s;
        }
        let full_buf = AudioBuffer::new(sr, vec![full_pos]).unwrap();
        let inst_buf = AudioBuffer::new(sr, vec![inst_raw.clone()]).unwrap();

        let res = find_alignment(&full_buf, &inst_buf, 0.0, 5.0, false).unwrap();
        assert_eq!(res.integer_offset, shift_pos as i64);
        assert!(
            res.confidence > 10.0,
            "expected strong confidence, got {}",
            res.confidence
        );
        assert!(!res.inverted_polarity);

        // Case 2: instrumental starts 8,765 samples BEFORE full track, and is polarity-inverted.
        let shift_neg = 8_765_usize;
        let mut full_neg = vocals[..sr as usize * 3].to_vec();
        for (i, dst) in full_neg.iter_mut().enumerate() {
            if let Some(&s) = inst_raw.get(i + shift_neg) {
                *dst -= 0.8 * s;
            }
        }
        let full_buf_neg = AudioBuffer::new(sr, vec![full_neg]).unwrap();
        let res_neg = find_alignment(&full_buf_neg, &inst_buf, 0.0, 5.0, false).unwrap();
        assert_eq!(res_neg.integer_offset, -(shift_neg as i64));
        assert!(res_neg.inverted_polarity);
    }

    #[test]
    fn fractional_shift_and_sub_sample_align() {
        let sr = 44_100;
        let inst_raw = pseudo_noise(42, sr as usize * 2);
        let inst_buf = AudioBuffer::new(sr, vec![inst_raw]).unwrap();

        // Shift instrumental right by +0.35 samples and embed inside full at +500 samples.
        let shifted = apply_fractional_shift(&inst_buf, 0.35);
        let mut full = vec![0.0_f32; sr as usize * 2 + 1_000];
        full[500..500 + shifted.num_frames()].copy_from_slice(&shifted.channels[0]);
        let full_buf = AudioBuffer::new(sr, vec![full]).unwrap();

        let res = find_alignment(&full_buf, &inst_buf, 0.0, 1.0, true).unwrap();
        assert!(
            (res.offset_samples - 500.35).abs() < 0.08,
            "expected ~500.35, got {}",
            res.offset_samples
        );
    }
}
