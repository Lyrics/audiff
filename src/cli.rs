use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

use clap::Parser;

use audiff::{
    AudiffError, BitDepth, DiffLength, DiffMode, DiffOptions, Mp3Bitrate, Offset, OutputFormat,
    diff_files, encode_flac, encode_mp3, encode_wav_bytes, write_file_with_bitrate,
};

const ASCII: &str = "\
  ___  _   _  ____  _  _____ _____
 / _ \\| | | ||  _ \\(_)|  ___|  ___|
| |_| | | | || | | | || |_  | |_
|  _  | |_| || |_| | ||  _| |  _|
|_| |_|\\___/ |____/|_||_|   |_|
";

#[derive(Parser)]
#[command(name = env!("CARGO_PKG_NAME"))]
#[command(version)]
#[command(about = ASCII.to_owned() + "\n" + env!("CARGO_PKG_NAME") + " " + env!("CARGO_PKG_VERSION") + "\n\n" + env!("CARGO_PKG_DESCRIPTION"), long_about = None)]
struct Cli {
    /// Full audio file (with vocals)
    full: PathBuf,

    /// Instrumental / backing audio file
    instrumental: PathBuf,

    /// Output file path (use "-" to write encoded audio to stdout; defaults to <full>_vocals.<ext>)
    #[arg(short = 'o', long = "output", value_name = "FILE")]
    output: Option<PathBuf>,

    /// Instrumental offset relative to full track (e.g. 1.5s, -250ms, 4410smp, 1:02.5).
    /// Positive values mean the instrumental starts later on the full track's timeline.
    #[arg(
        short = 't',
        long = "offset",
        value_name = "OFFSET",
        allow_hyphen_values = true
    )]
    offset: Option<Offset>,

    /// Automatically detect exact sample offset via FFT cross-correlation (GCC-PHAT).
    /// When combined with --offset, searches around the given offset.
    #[arg(short = 'a', long = "auto-align")]
    auto_align: bool,

    /// Search radius in seconds for --auto-align
    #[arg(
        short = 'w',
        long = "search-window",
        value_name = "SECS",
        default_value_t = 30.0
    )]
    search_window: f64,

    /// Disable sub-sample fractional delay refinement
    #[arg(long = "no-sub-sample")]
    no_sub_sample: bool,

    /// Manual gain multiplier for the instrumental track (default: auto-fit per channel)
    #[arg(
        short = 'g',
        long = "gain",
        value_name = "FACTOR",
        allow_hyphen_values = true
    )]
    gain: Option<f32>,

    /// Invert polarity of the instrumental track
    #[arg(short = 'p', long = "invert-phase")]
    invert_phase: bool,

    /// Extraction algorithm: subtract (default, best for lossless) or spectral (best for MP3/mismatched masters)
    #[arg(
        short = 'm',
        long = "mode",
        value_name = "MODE",
        default_value = "subtract"
    )]
    mode: DiffMode,

    /// Over-subtraction strength in spectral mode
    #[arg(
        long = "spectral-strength",
        value_name = "VALUE",
        default_value_t = 1.0
    )]
    spectral_strength: f32,

    /// Minimum gain floor [0.0..1.0] in spectral mode
    #[arg(long = "spectral-floor", value_name = "VALUE", default_value_t = 0.02)]
    spectral_floor: f32,

    /// Output length policy: full (keep full track timeline) or overlap (overlapping region only)
    #[arg(
        short = 'l',
        long = "length",
        value_name = "MODE",
        default_value = "full"
    )]
    length: DiffLength,

    /// Output format: wav, flac, or mp3 (inferred from --output extension when omitted)
    #[arg(short = 'F', long = "format", value_name = "FORMAT")]
    format: Option<OutputFormat>,

    /// Output bit depth for WAV/FLAC: 16, 24 (default), or 32f (WAV only)
    #[arg(
        short = 'b',
        long = "bit-depth",
        value_name = "BITS",
        default_value = "24"
    )]
    bit_depth: BitDepth,

    /// Output CBR bitrate in kbps for MP3: 96, 128, 160, 192 (default), 256, or 320
    #[arg(
        short = 'B',
        long = "bitrate",
        value_name = "KBPS",
        default_value = "192"
    )]
    bitrate: Mp3Bitrate,

    /// Downmix output to mono
    #[arg(short = 'M', long = "mono")]
    mono: bool,

    /// Peak-normalize output to -1 dBFS
    #[arg(short = 'n', long = "normalize")]
    normalize: bool,

    /// Suppress diagnostic summary on stderr
    #[arg(short = 'q', long = "quiet")]
    quiet: bool,
}

fn default_output_path(full: &Path, format: OutputFormat) -> PathBuf {
    let stem = full
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("output");
    PathBuf::from(format!("{stem}_vocals.{}", format.extension()))
}

fn run(cli: Cli) -> Result<(), AudiffError> {
    let is_stdout = cli.output.as_deref() == Some(Path::new("-"));

    let format = match cli.format {
        Some(fmt) => fmt,
        None => match cli.output.as_deref().filter(|p| *p != Path::new("-")) {
            Some(path) if path.extension().is_some() => {
                OutputFormat::from_path(path).ok_or_else(|| {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    AudiffError::InvalidOption(format!(
                        "unsupported output extension '.{ext}' (expected .wav, .flac, or .mp3, or specify --format)"
                    ))
                })?
            }
            _ => OutputFormat::Wav,
        },
    };

    let options = DiffOptions {
        offset: cli.offset,
        auto_align: cli.auto_align,
        search_window_secs: cli.search_window,
        sub_sample: !cli.no_sub_sample,
        gain: cli.gain,
        invert_phase: cli.invert_phase,
        mode: cli.mode,
        spectral_strength: cli.spectral_strength,
        spectral_floor: cli.spectral_floor,
        length: cli.length,
        mono: cli.mono,
        normalize: cli.normalize,
    };

    let output = diff_files(&cli.full, &cli.instrumental, &options)?;

    if is_stdout {
        let bytes = match format {
            OutputFormat::Wav => encode_wav_bytes(&output.buffer, cli.bit_depth)?,
            OutputFormat::Flac => encode_flac(&output.buffer, cli.bit_depth)?,
            OutputFormat::Mp3 => encode_mp3(&output.buffer, cli.bitrate)?,
        };
        let mut stdout = io::stdout().lock();
        stdout.write_all(&bytes)?;
        stdout.flush()?;
    } else {
        let out_path = cli
            .output
            .unwrap_or_else(|| default_output_path(&cli.full, format));
        write_file_with_bitrate(
            &output.buffer,
            &out_path,
            format,
            cli.bit_depth,
            cli.bitrate,
        )?;
        if !cli.quiet {
            eprintln!("Wrote: {}", out_path.display());
        }
    }

    if !cli.quiet {
        let r = &output.report;
        let gains: Vec<String> = r.channel_gains.iter().map(|g| format!("{g:.4}")).collect();
        eprintln!(
            "Rate: {} Hz | Channels: {} | Output: {:.2}s ({} frames)",
            r.sample_rate,
            r.channels,
            r.output_frames as f64 / f64::from(r.sample_rate),
            r.output_frames,
        );
        if let Some(conf) = r.alignment_confidence {
            eprintln!(
                "Offset: {:+.2} samples ({:+.4}s) [auto-aligned, confidence {:.1}]",
                r.offset_samples, r.offset_secs, conf
            );
        } else {
            eprintln!(
                "Offset: {:+.2} samples ({:+.4}s)",
                r.offset_samples, r.offset_secs
            );
        }
        eprintln!(
            "Gain: [{}] | Overlap RMS: {:.1} dB -> {:.1} dB ({:+.1} dB attenuation)",
            gains.join(", "),
            r.input_rms_db,
            r.output_rms_db,
            r.attenuation_db,
        );
    }

    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
