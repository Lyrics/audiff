# audiff

CLI tool and Rust library for isolating vocals by diffing a full track against its voiceless (instrumental) version.

Built as a lightweight, compiled, zero-runtime-dependency helper for lyrics transcription.

## Features

- **Wide input format support** via pure-Rust [`symphonia`](https://github.com/pdeljanov/Symphonia): MP3, FLAC, WAV, OGG/Vorbis, AAC, ALAC, AIFF.
- **Pure-Rust output formats**: 16-bit / 24-bit / 32-bit-float WAV, 16-bit / 24-bit FLAC, and CBR MP3 (`--bitrate 96..320`, default `192` kbps) — plus stdout piping via `-o -`.
- **Flexible offsets**: manual offsets in seconds (`1.5s`), milliseconds (`-250ms`), samples (`4410smp`), or timestamps (`1:02.5`), plus `--auto-align` using two-stage regularized GCC-PHAT FFT cross-correlation and sub-sample windowed-sinc refinement.
- **Mismatched tracks handled automatically**: resamples differing sample rates (with filter-delay compensation), adapts mono/stereo mismatches, and fits optimal per-channel least-squares gain (including inverted polarity).
- **Two diffing modes**:
  - `subtract` (default): phase-coherent time-domain subtraction (`full - gain * voiceless`) — sharpest results on matching lossless masters.
  - `spectral`: phase-tolerant STFT Wiener spectral subtraction — helpful for MP3/AAC files or tracks with slight EQ/phase drift.
- **Library-first architecture**: `src/lib.rs` exposes the full DSP & I/O API with `cli` gated behind an optional Cargo feature (`default-features = false` builds the pure library).

## Usage

```bash
# Auto-align and subtract two FLAC/MP3/WAV files
audiff song.flac voiceless.flac --auto-align -o vocals.flac

# Specify a manual offset (voiceless track starts 1.25s later in the full track)
audiff song.mp3 voiceless.mp3 -t 1.25s -o vocals.wav

# Voiceless track has 350ms of extra lead-in before the full song starts
audiff song.mp3 voiceless.mp3 -t -350ms -o vocals.wav

# Use spectral mode for lossy MP3s, normalize output, mix to mono, and save as MP3
audiff song.mp3 voiceless.mp3 -a -m spectral -M -n -o vocals.mp3

# Keep only the overlapping region where both files are present
audiff song.flac voiceless.flac -a -l overlap -o vocals.flac
```

### Offset Sign Convention

- **Positive offset** (`+1.5s`, `4410smp`): the voiceless track starts *later* on the full track's timeline (`full[t]` aligns with `voiceless[t - offset]`).
- **Negative offset** (`-250ms`, `-0:02.5`): the voiceless track has extra audio *before* the full track starts (`full[t]` aligns with `voiceless[t + |offset|]`).

## Using as a Rust Library

```toml
[dependencies]
audiff = { path = "../audiff", default-features = false }
```

```rust
use std::path::Path;
use audiff::{BitDepth, DiffOptions, OutputFormat, diff_files, write_file};

let options = DiffOptions {
    auto_align: true,
    normalize: true,
    ..Default::default()
};

let output = diff_files(
    Path::new("song.flac"),
    Path::new("voiceless.flac"),
    &options,
)?;

write_file(&output.buffer, Path::new("vocals.flac"), OutputFormat::Flac, BitDepth::Int24)?;
```

## Building & Testing

With a local Rust toolchain:

```bash
make TEST
make LINT
make BUILD
```

Or isolated inside Docker/Podman (no host Rust toolchain required):

```bash
make test
make lint
make build
```

## License

0BSD — see [LICENSE](LICENSE).
