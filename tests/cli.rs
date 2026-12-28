use std::f32::consts::PI;
use std::process::Command;

use audiff::{AudioBuffer, BitDepth, OutputFormat, decode_file, write_file};
use tempfile::tempdir;

fn make_sine(freq: f32, sr: u32, frames: usize, amp: f32) -> Vec<f32> {
    (0..frames)
        .map(|i| amp * (2.0 * PI * freq * i as f32 / sr as f32).sin())
        .collect()
}

fn make_broadband(seed: u64, frames: usize, amp: f32) -> Vec<f32> {
    let mut x = seed;
    let mut out = Vec::with_capacity(frames);
    for _ in 0..frames {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((x >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(u * amp);
    }
    out
}

#[test]
fn cli_diffs_flac_with_manual_offset_to_wav() {
    let dir = tempdir().unwrap();
    let sr = 44_100;
    let inst_frames = sr as usize * 2;
    let offset_samples = 4_410_usize; // +0.1s
    let full_frames = inst_frames + offset_samples + 2_205;

    let inst_l = make_sine(220.0, sr, inst_frames, 0.45);
    let inst_r = make_sine(330.0, sr, inst_frames, 0.45);
    let vocal = make_sine(880.0, sr, full_frames, 0.25);

    let mut full_l = vocal.clone();
    let mut full_r = vocal.clone();
    for i in 0..inst_frames {
        full_l[offset_samples + i] += inst_l[i];
        full_r[offset_samples + i] += inst_r[i];
    }

    let full_path = dir.path().join("full.flac");
    let voiceless_path = dir.path().join("voiceless.flac");
    let out_path = dir.path().join("vocals.wav");

    write_file(
        &AudioBuffer::new(sr, vec![full_l, full_r]).unwrap(),
        &full_path,
        OutputFormat::Flac,
        BitDepth::Int24,
    )
    .unwrap();
    write_file(
        &AudioBuffer::new(sr, vec![inst_l, inst_r]).unwrap(),
        &voiceless_path,
        OutputFormat::Flac,
        BitDepth::Int24,
    )
    .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_audiff"))
        .args([
            full_path.to_str().unwrap(),
            voiceless_path.to_str().unwrap(),
            "-t",
            "100ms",
            "-l",
            "overlap",
            "-o",
            out_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "audiff CLI exited with failure");

    let decoded = decode_file(&out_path).unwrap();
    assert_eq!(decoded.sample_rate, sr);
    assert_eq!(decoded.num_channels(), 2);
    assert_eq!(decoded.num_frames(), inst_frames);

    // Check extracted vocals match the original vocal track closely.
    let mut max_err = 0.0_f32;
    for i in 0..inst_frames {
        let err = (decoded.channels[0][i] - vocal[offset_samples + i]).abs();
        max_err = max_err.max(err);
    }
    assert!(max_err < 2e-3, "unexpected residual error: {max_err}");
}

#[test]
fn cli_auto_aligns_negative_offset_and_outputs_flac() {
    let dir = tempdir().unwrap();
    let sr = 44_100;
    let inst_frames = sr as usize * 3;
    let lead_in = 11_025_usize; // instrumental starts 0.25s earlier than full (-0.25s)
    let full_frames = sr as usize * 2;

    let inst_mono = make_broadband(777, inst_frames, 0.4);
    let vocal = make_sine(1000.0, sr, full_frames, 0.2);

    let mut full_mono = vocal.clone();
    for (i, dst) in full_mono.iter_mut().enumerate() {
        *dst += 0.9 * inst_mono[i + lead_in];
    }

    let full_path = dir.path().join("full.wav");
    let voiceless_path = dir.path().join("voiceless.wav");
    let out_path = dir.path().join("vocals.flac");

    write_file(
        &AudioBuffer::new(sr, vec![full_mono]).unwrap(),
        &full_path,
        OutputFormat::Wav,
        BitDepth::Int24,
    )
    .unwrap();
    write_file(
        &AudioBuffer::new(sr, vec![inst_mono]).unwrap(),
        &voiceless_path,
        OutputFormat::Wav,
        BitDepth::Int24,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_audiff"))
        .args([
            full_path.to_str().unwrap(),
            voiceless_path.to_str().unwrap(),
            "--auto-align",
            "-o",
            out_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let decoded = decode_file(&out_path).unwrap();
    assert_eq!(decoded.num_frames(), full_frames);

    // Interior should match the pure vocal tone after cancelling broadband backing.
    let mut err_sq = 0.0_f64;
    let mut count = 0_usize;
    for i in 1000..(full_frames - 1000) {
        let e = f64::from(decoded.channels[0][i] - vocal[i]);
        err_sq += e * e;
        count += 1;
    }
    let rmse = (err_sq / count as f64).sqrt();
    assert!(rmse < 5e-3, "auto-aligned residual RMSE too high: {rmse}");
}

#[test]
fn cli_outputs_mp3_and_rejects_unknown_extension() {
    let dir = tempdir().unwrap();
    let sr = 44_100;
    let frames = sr as usize * 2;

    let inst_l = make_sine(220.0, sr, frames, 0.45);
    let inst_r = make_sine(330.0, sr, frames, 0.45);
    let vocal = make_sine(880.0, sr, frames, 0.25);

    let full_l: Vec<f32> = inst_l.iter().zip(&vocal).map(|(i, v)| i + v).collect();
    let full_r: Vec<f32> = inst_r.iter().zip(&vocal).map(|(i, v)| i + v).collect();

    let full_path = dir.path().join("full.wav");
    let voiceless_path = dir.path().join("voiceless.wav");
    let out_mp3 = dir.path().join("vocals.mp3");
    let out_bad = dir.path().join("vocals.xyz");

    write_file(
        &AudioBuffer::new(sr, vec![full_l, full_r]).unwrap(),
        &full_path,
        OutputFormat::Wav,
        BitDepth::Int16,
    )
    .unwrap();
    write_file(
        &AudioBuffer::new(sr, vec![inst_l, inst_r]).unwrap(),
        &voiceless_path,
        OutputFormat::Wav,
        BitDepth::Int16,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_audiff"))
        .args([
            full_path.to_str().unwrap(),
            voiceless_path.to_str().unwrap(),
            "--bitrate",
            "256",
            "-o",
            out_mp3.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let decoded = decode_file(&out_mp3).unwrap();
    assert_eq!(decoded.sample_rate, sr);
    assert_eq!(decoded.num_channels(), 2);
    assert!(decoded.num_frames() >= frames - 4_096);

    // Unknown output extension without explicit --format should fail cleanly.
    let bad = Command::new(env!("CARGO_BIN_EXE_audiff"))
        .args([
            full_path.to_str().unwrap(),
            voiceless_path.to_str().unwrap(),
            "-o",
            out_bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
}

#[test]
fn cli_diffs_two_wavs_with_mismatched_rates_to_wav() {
    let dir = tempdir().unwrap();
    let sr_full = 48_000;
    let sr_voiceless = 44_100;
    let full_frames = sr_full as usize * 2;
    let voiceless_frames = sr_voiceless as usize * 2;

    let backing_48 = make_sine(220.0, sr_full, full_frames, 0.45);
    let backing_44 = make_sine(220.0, sr_voiceless, voiceless_frames, 0.45);
    let vocal_48 = make_sine(880.0, sr_full, full_frames, 0.25);

    let full_sig: Vec<f32> = backing_48
        .iter()
        .zip(&vocal_48)
        .map(|(b, v)| b + v)
        .collect();

    let full_path = dir.path().join("full_48k.wav");
    let voiceless_path = dir.path().join("voiceless_44k.wav");
    let out_wav = dir.path().join("vocals.wav");

    write_file(
        &AudioBuffer::new(sr_full, vec![full_sig]).unwrap(),
        &full_path,
        OutputFormat::Wav,
        BitDepth::Float32,
    )
    .unwrap();
    write_file(
        &AudioBuffer::new(sr_voiceless, vec![backing_44]).unwrap(),
        &voiceless_path,
        OutputFormat::Wav,
        BitDepth::Int16,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_audiff"))
        .args([
            full_path.to_str().unwrap(),
            voiceless_path.to_str().unwrap(),
            "-o",
            out_wav.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let decoded = decode_file(&out_wav).unwrap();
    assert_eq!(decoded.sample_rate, sr_full);
    assert_eq!(decoded.num_channels(), 1);
    assert_eq!(decoded.num_frames(), full_frames);

    // Check interior away from resampler edge transients.
    let mut max_err = 0.0_f32;
    for i in 4_000..(full_frames - 4_000) {
        max_err = max_err.max((decoded.channels[0][i] - vocal_48[i]).abs());
    }
    assert!(
        max_err < 1e-2,
        "WAV-to-WAV residual error too high: {max_err}"
    );
}
