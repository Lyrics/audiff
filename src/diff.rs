use std::f32::consts::PI;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use realfft::RealFftPlanner;

use crate::align::{Offset, apply_fractional_shift, find_alignment};
use crate::audio::{AudioBuffer, decode_file};
use crate::error::AudiffError;

/// Vocal extraction algorithm used to diff the full track against the voiceless track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffMode {
    /// Phase-coherent time-domain subtraction (`full - gain * voiceless`).
    ///
    /// Produces the cleanest possible result when both files share the same lossless master.
    #[default]
    Subtract,
    /// Phase-tolerant STFT Wiener spectral subtraction.
    ///
    /// Works better when comparing lossy files (MP3/AAC) or tracks with minor EQ/phase drift.
    Spectral,
}

impl fmt::Display for DiffMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Subtract => f.write_str("subtract"),
            Self::Spectral => f.write_str("spectral"),
        }
    }
}

impl FromStr for DiffMode {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "subtract" | "phase" | "time" => Ok(Self::Subtract),
            "spectral" | "wiener" | "stft" => Ok(Self::Spectral),
            other => Err(AudiffError::InvalidOption(format!(
                "unsupported diff mode '{other}' (expected 'subtract' or 'spectral')"
            ))),
        }
    }
}

/// Controls the output duration when the full and voiceless tracks differ in length or offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffLength {
    /// Preserve the full track's full duration and timeline (un-overlapped regions are kept intact).
    #[default]
    Full,
    /// Output only the overlapping segment where both tracks are present.
    Overlap,
}

impl fmt::Display for DiffLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => f.write_str("full"),
            Self::Overlap => f.write_str("overlap"),
        }
    }
}

impl FromStr for DiffLength {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "keep" => Ok(Self::Full),
            "overlap" | "trim" => Ok(Self::Overlap),
            other => Err(AudiffError::InvalidOption(format!(
                "unsupported length mode '{other}' (expected 'full' or 'overlap')"
            ))),
        }
    }
}

/// Configuration for diffing a full track against a voiceless (instrumental) track.
#[derive(Debug, Clone)]
pub struct DiffOptions {
    /// Manual offset of the voiceless track relative to the full track.
    ///
    /// When combined with `auto_align = true`, serves as the search center.
    pub offset: Option<Offset>,
    /// Automatically detect the exact sample offset using GCC-PHAT cross-correlation.
    pub auto_align: bool,
    /// Search radius in seconds around `offset` (or `0.0`) when `auto_align` is enabled.
    pub search_window_secs: f64,
    /// Enable sub-sample fractional delay alignment (windowed-sinc interpolation).
    pub sub_sample: bool,
    /// Manual gain multiplier for the voiceless track.
    ///
    /// When `None`, the optimal least-squares gain is fitted automatically per channel.
    pub gain: Option<f32>,
    /// Flip the polarity of the voiceless track before diffing.
    pub invert_phase: bool,
    /// Diffing algorithm (`Subtract` or `Spectral`).
    pub mode: DiffMode,
    /// Over-subtraction strength in `Spectral` mode (default `1.0`).
    pub spectral_strength: f32,
    /// Minimum spectral gain floor in `Spectral` mode (default `0.02`).
    pub spectral_floor: f32,
    /// Output length policy (`Full` or `Overlap`).
    pub length: DiffLength,
    /// Mix output down to a single mono channel.
    pub mono: bool,
    /// Peak-normalize the output to -1 dBFS (`~0.891`).
    pub normalize: bool,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            offset: None,
            auto_align: false,
            search_window_secs: 30.0,
            sub_sample: true,
            gain: None,
            invert_phase: false,
            mode: DiffMode::Subtract,
            spectral_strength: 1.0,
            spectral_floor: 0.02,
            length: DiffLength::Full,
            mono: false,
            normalize: false,
        }
    }
}

/// Diagnostic metrics produced alongside a diffed audio buffer.
#[derive(Debug, Clone)]
pub struct DiffReport {
    pub sample_rate: u32,
    pub channels: usize,
    pub output_frames: usize,
    pub overlap_frames: usize,
    pub offset_samples: f64,
    pub offset_secs: f64,
    pub auto_aligned: bool,
    pub alignment_confidence: Option<f32>,
    pub channel_gains: Vec<f32>,
    pub input_rms_db: f64,
    pub output_rms_db: f64,
    pub attenuation_db: f64,
}

/// Result of diffing two tracks: the isolated audio buffer and diagnostic report.
#[derive(Debug, Clone)]
pub struct DiffOutput {
    pub buffer: AudioBuffer,
    pub report: DiffReport,
}

/// Decodes two audio files from disk and computes their vocal-isolated diff.
pub fn diff_files(
    full_path: &Path,
    voiceless_path: &Path,
    options: &DiffOptions,
) -> Result<DiffOutput, AudiffError> {
    let full = decode_file(full_path)?;
    let voiceless = decode_file(voiceless_path)?;
    diff_buffers(&full, &voiceless, options)
}

/// Computes the vocal-isolated diff between two decoded `AudioBuffer`s.
pub fn diff_buffers(
    full: &AudioBuffer,
    voiceless: &AudioBuffer,
    options: &DiffOptions,
) -> Result<DiffOutput, AudiffError> {
    if full.is_empty() {
        return Err(AudiffError::EmptyAudio("full"));
    }
    if voiceless.is_empty() {
        return Err(AudiffError::EmptyAudio("voiceless"));
    }
    if options.spectral_strength < 0.0 || !options.spectral_strength.is_finite() {
        return Err(AudiffError::InvalidOption(
            "spectral_strength must be a non-negative finite number".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&options.spectral_floor) || !options.spectral_floor.is_finite() {
        return Err(AudiffError::InvalidOption(
            "spectral_floor must be within [0.0, 1.0]".to_string(),
        ));
    }

    let sr = full.sample_rate;
    let voiceless_resampled = if voiceless.sample_rate != sr {
        voiceless.resample(sr)?
    } else {
        voiceless.clone()
    };
    let voiceless_matched = voiceless_resampled.match_channels(full.num_channels())?;

    let hint_samples = options.offset.map_or(0.0, |o| o.to_samples(sr));
    let (integer_offset, fractional_offset, alignment_confidence) = if options.auto_align {
        let aligned = find_alignment(
            full,
            &voiceless_matched,
            hint_samples,
            options.search_window_secs,
            options.sub_sample,
        )?;
        (
            aligned.integer_offset,
            aligned.fractional_offset,
            Some(aligned.confidence),
        )
    } else {
        let int_off = hint_samples.round() as i64;
        let frac_off = if options.sub_sample {
            hint_samples - int_off as f64
        } else {
            0.0
        };
        (int_off, frac_off, None)
    };

    let voiceless_aligned = if options.sub_sample && fractional_offset.abs() >= 1e-4 {
        apply_fractional_shift(&voiceless_matched, fractional_offset)
    } else {
        voiceless_matched
    };

    let full_frames = full.num_frames();
    let voiceless_frames = voiceless_aligned.num_frames();

    let full_start = integer_offset.max(0) as usize;
    let voiceless_start = (-integer_offset).max(0) as usize;

    if full_start >= full_frames || voiceless_start >= voiceless_frames {
        return Err(AudiffError::NoOverlap {
            offset_samples: integer_offset,
            full_frames,
            voiceless_frames,
        });
    }

    let overlap_frames = (full_frames - full_start).min(voiceless_frames - voiceless_start);
    let n_ch = full.num_channels();

    // Determine per-channel gain factor.
    let mut channel_gains = Vec::with_capacity(n_ch);
    for ch in 0..n_ch {
        let f_slice = &full.channels[ch][full_start..full_start + overlap_frames];
        let v_slice =
            &voiceless_aligned.channels[ch][voiceless_start..voiceless_start + overlap_frames];
        let mut gain = match options.gain {
            Some(g) => g,
            None => estimate_least_squares_gain(f_slice, v_slice),
        };
        if options.invert_phase {
            gain = -gain;
        }
        channel_gains.push(gain);
    }

    // Perform diffing over the overlapping region.
    let mut overlap_channels = Vec::with_capacity(n_ch);
    for (ch, &gain) in channel_gains.iter().enumerate() {
        let f_slice = &full.channels[ch][full_start..full_start + overlap_frames];
        let v_slice =
            &voiceless_aligned.channels[ch][voiceless_start..voiceless_start + overlap_frames];

        let diffed = match options.mode {
            DiffMode::Subtract => subtract_time_domain(f_slice, v_slice, gain),
            DiffMode::Spectral => subtract_spectral_wiener(
                f_slice,
                v_slice,
                gain,
                options.spectral_strength,
                options.spectral_floor,
            ),
        };
        overlap_channels.push(diffed);
    }

    // Compute RMS energy diagnostics over the overlap region before normalization.
    let input_rms = slice_rms(&full.channels, full_start, overlap_frames);
    let output_rms = slice_rms(&overlap_channels, 0, overlap_frames);
    let input_rms_db = amplitude_to_db(input_rms);
    let output_rms_db = amplitude_to_db(output_rms);
    let attenuation_db = input_rms_db - output_rms_db;

    // Assemble output buffer according to length policy.
    let mut out_channels = match options.length {
        DiffLength::Overlap => overlap_channels,
        DiffLength::Full => {
            let mut result = full.channels.clone();
            const XFADE: usize = 128;
            for (dst, src) in result.iter_mut().zip(overlap_channels.iter()) {
                dst[full_start..full_start + overlap_frames].copy_from_slice(src);
            }
            // Apply tiny per-channel edge crossfades where overlap meets un-diffed audio.
            for (ch, dst) in result.iter_mut().enumerate() {
                let fade = XFADE.min(overlap_frames / 2);
                if full_start > 0 && fade > 0 {
                    for (i, &diff_sample) in overlap_channels[ch].iter().enumerate().take(fade) {
                        let t = i as f32 / fade as f32;
                        let idx = full_start + i;
                        dst[idx] = full.channels[ch][idx] * (1.0 - t) + diff_sample * t;
                    }
                }
                let full_end = full_start + overlap_frames;
                if full_end < full_frames && fade > 0 {
                    for i in 0..fade {
                        let t = i as f32 / fade as f32;
                        let local = overlap_frames - fade + i;
                        let idx = full_start + local;
                        dst[idx] =
                            overlap_channels[ch][local] * (1.0 - t) + full.channels[ch][idx] * t;
                    }
                }
            }
            result
        }
    };

    if options.mono && out_channels.len() > 1 {
        let tmp = AudioBuffer {
            sample_rate: sr,
            channels: out_channels,
        };
        out_channels = vec![tmp.to_mono()];
    }

    let mut buffer = AudioBuffer {
        sample_rate: sr,
        channels: out_channels,
    };

    if options.normalize {
        // -1.0 dBFS target peak for clean headroom.
        const TARGET_PEAK: f32 = 0.891_250_9;
        buffer.normalize_peak(TARGET_PEAK);
    }

    let total_offset_samples = integer_offset as f64 + fractional_offset;
    let report = DiffReport {
        sample_rate: sr,
        channels: buffer.num_channels(),
        output_frames: buffer.num_frames(),
        overlap_frames,
        offset_samples: total_offset_samples,
        offset_secs: total_offset_samples / f64::from(sr),
        auto_aligned: options.auto_align,
        alignment_confidence,
        channel_gains,
        input_rms_db,
        output_rms_db,
        attenuation_db,
    };

    Ok(DiffOutput { buffer, report })
}

fn estimate_least_squares_gain(full: &[f32], inst: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut energy = 0.0_f64;
    for (&f, &i) in full.iter().zip(inst.iter()) {
        let fv = f64::from(f);
        let iv = f64::from(i);
        dot += fv * iv;
        energy += iv * iv;
    }
    if energy <= 1e-12 {
        1.0
    } else {
        (dot / energy) as f32
    }
}

fn subtract_time_domain(full: &[f32], inst: &[f32], gain: f32) -> Vec<f32> {
    full.iter()
        .zip(inst.iter())
        .map(|(&f, &i)| f - gain * i)
        .collect()
}

/// Phase-tolerant STFT Wiener spectral subtraction.
///
/// Uses a 2048-point Hann-windowed STFT with 75% overlap (COLA = 1.5) and light
/// temporal power smoothing to suppress musical noise while remaining invariant
/// to codec/EQ phase drift.
fn subtract_spectral_wiener(
    full: &[f32],
    inst: &[f32],
    gain: f32,
    strength: f32,
    floor: f32,
) -> Vec<f32> {
    const FFT_SIZE: usize = 2048;
    const HOP: usize = FFT_SIZE / 4; // 75% overlap
    const COLA_NORM: f32 = 1.5; // sum of Hann^2 at 75% overlap

    let len = full.len();
    if len == 0 {
        return Vec::new();
    }

    let window: Vec<f32> = (0..FFT_SIZE)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / FFT_SIZE as f32).cos()))
        .collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(FFT_SIZE);
    let c2r = planner.plan_fft_inverse(FFT_SIZE);

    let bins = FFT_SIZE / 2 + 1;
    let mut full_frame = vec![0.0_f32; FFT_SIZE];
    let mut inst_frame = vec![0.0_f32; FFT_SIZE];
    let mut full_spec = r2c.make_output_vec();
    let mut inst_spec = r2c.make_output_vec();
    let mut out_frame = vec![0.0_f32; FFT_SIZE];

    let mut smooth_f_pow = vec![0.0_f32; bins];
    let mut smooth_i_pow = vec![0.0_f32; bins];
    let mut first_frame = true;

    // Pad with FFT_SIZE on both ends so edge frames satisfy COLA cleanly.
    let pad = FFT_SIZE;
    let padded_len = len + 2 * pad;
    let mut out_acc = vec![0.0_f32; padded_len + FFT_SIZE];

    let scale = 1.0 / (FFT_SIZE as f32 * COLA_NORM);
    let eps = 1e-12_f32;
    let alpha_smooth = 0.7_f32;

    let mut pos = 0_usize;
    while pos + FFT_SIZE <= padded_len {
        for n in 0..FFT_SIZE {
            let src_idx = (pos + n) as isize - pad as isize;
            let (f_s, i_s) = if src_idx >= 0 && (src_idx as usize) < len {
                let idx = src_idx as usize;
                (full[idx], inst[idx] * gain)
            } else {
                (0.0, 0.0)
            };
            let w = window[n];
            full_frame[n] = f_s * w;
            inst_frame[n] = i_s * w;
        }

        let _ = r2c.process(&mut full_frame, &mut full_spec);
        let _ = r2c.process(&mut inst_frame, &mut inst_spec);

        for k in 0..bins {
            let fp = full_spec[k].norm_sqr();
            let ip = inst_spec[k].norm_sqr();
            if first_frame {
                smooth_f_pow[k] = fp;
                smooth_i_pow[k] = ip;
            } else {
                smooth_f_pow[k] = alpha_smooth * fp + (1.0 - alpha_smooth) * smooth_f_pow[k];
                smooth_i_pow[k] = alpha_smooth * ip + (1.0 - alpha_smooth) * smooth_i_pow[k];
            }

            let mask =
                (1.0 - strength * (smooth_i_pow[k] / (smooth_f_pow[k] + eps))).clamp(floor, 1.0);
            full_spec[k] *= mask;
        }
        first_frame = false;

        full_spec[0].im = 0.0;
        full_spec[bins - 1].im = 0.0;

        let _ = c2r.process(&mut full_spec, &mut out_frame);

        for n in 0..FFT_SIZE {
            out_acc[pos + n] += out_frame[n] * window[n] * scale;
        }

        pos += HOP;
    }

    out_acc[pad..pad + len].to_vec()
}

fn slice_rms(channels: &[Vec<f32>], start: usize, len: usize) -> f64 {
    if channels.is_empty() || len == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for ch in channels {
        for &s in &ch[start..start + len] {
            let v = f64::from(s);
            sum_sq += v * v;
        }
    }
    (sum_sq / (channels.len() * len) as f64).sqrt()
}

fn amplitude_to_db(rms: f64) -> f64 {
    if rms <= 1e-12 {
        -240.0
    } else {
        20.0 * rms.log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, sr: u32, frames: usize, amp: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| amp * (2.0 * PI * freq * i as f32 / sr as f32).sin())
            .collect()
    }

    #[test]
    fn exact_cancellation_recovers_vocals() {
        let sr = 44_100;
        let frames = sr as usize * 2;
        let inst_l = tone(220.0, sr, frames, 0.5);
        let inst_r = tone(330.0, sr, frames, 0.5);
        let vocal = tone(880.0, sr, frames, 0.25);

        let full_l: Vec<f32> = inst_l
            .iter()
            .zip(&vocal)
            .map(|(i, v)| 0.8 * i + v)
            .collect();
        let full_r: Vec<f32> = inst_r
            .iter()
            .zip(&vocal)
            .map(|(i, v)| 0.8 * i + v)
            .collect();

        let full = AudioBuffer::new(sr, vec![full_l, full_r]).unwrap();
        let inst = AudioBuffer::new(sr, vec![inst_l, inst_r]).unwrap();

        let out = diff_buffers(&full, &inst, &DiffOptions::default()).unwrap();
        assert_eq!(out.buffer.num_frames(), frames);
        assert!((out.report.channel_gains[0] - 0.8).abs() < 1e-3);
        assert!((out.report.channel_gains[1] - 0.8).abs() < 1e-3);

        for i in 0..frames {
            assert!((out.buffer.channels[0][i] - vocal[i]).abs() < 1e-3);
            assert!((out.buffer.channels[1][i] - vocal[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn manual_offset_and_overlap_length() {
        let sr = 44_100;
        let inst_len = sr as usize;
        let offset = 10_000_usize;
        let full_len = inst_len + offset + 5_000;

        let inst_sig = tone(300.0, sr, inst_len, 0.4);
        let vocal_sig = tone(900.0, sr, full_len, 0.2);
        let mut full_sig = vocal_sig.clone();
        for (i, &s) in inst_sig.iter().enumerate() {
            full_sig[offset + i] += s;
        }

        let full = AudioBuffer::new(sr, vec![full_sig]).unwrap();
        let inst = AudioBuffer::new(sr, vec![inst_sig]).unwrap();

        let opts = DiffOptions {
            offset: Some(Offset::Samples(offset as i64)),
            length: DiffLength::Overlap,
            ..Default::default()
        };
        let out = diff_buffers(&full, &inst, &opts).unwrap();
        assert_eq!(out.buffer.num_frames(), inst_len);

        for i in 0..inst_len {
            assert!((out.buffer.channels[0][i] - vocal_sig[offset + i]).abs() < 1e-3);
        }
    }

    #[test]
    fn spectral_mode_attenuates_phase_shifted_instrumental() {
        let sr = 44_100;
        let frames = sr as usize * 2;
        // Deliberately shift instrumental phase by 90 degrees so naive subtraction fails,
        // while spectral Wiener subtraction still cancels the 220 Hz backing tone!
        let inst_in_full = tone(220.0, sr, frames, 0.5);
        let inst_shifted: Vec<f32> = (0..frames)
            .map(|i| 0.5 * (2.0 * PI * 220.0 * i as f32 / sr as f32 + PI / 2.0).sin())
            .collect();
        let vocal = tone(1200.0, sr, frames, 0.25);

        let full_sig: Vec<f32> = inst_in_full
            .iter()
            .zip(&vocal)
            .map(|(i, v)| i + v)
            .collect();

        let full = AudioBuffer::new(sr, vec![full_sig]).unwrap();
        let inst = AudioBuffer::new(sr, vec![inst_shifted]).unwrap();

        let opts = DiffOptions {
            mode: DiffMode::Spectral,
            gain: Some(1.0),
            ..Default::default()
        };
        let out = diff_buffers(&full, &inst, &opts).unwrap();

        // Backing energy is 4x vocal energy; spectral subtraction should attenuate strongly.
        assert!(
            out.report.attenuation_db > 5.0,
            "expected strong spectral attenuation, got {:.2} dB",
            out.report.attenuation_db
        );
    }
}
