//! `audiff` — isolate vocals by diffing a full track against its instrumental.
//!
//! The core library decodes common audio formats (MP3, FLAC, WAV, OGG/Vorbis, AAC,
//! ALAC, AIFF), handles mismatched sample rates and channel layouts, supports both
//! manual offsets and automatic GCC-PHAT FFT alignment (with sub-sample precision),
//! and performs either phase-coherent time-domain subtraction or phase-tolerant STFT
//! Wiener spectral subtraction.

pub mod align;
pub mod audio;
pub mod diff;
pub mod error;

pub use crate::align::{
    AlignmentResult, Offset, apply_fractional_shift, find_alignment, parse_offset,
};
pub use crate::audio::{
    AudioBuffer, BitDepth, OutputFormat, decode_bytes, decode_file, encode_flac, encode_wav,
    encode_wav_bytes, write_file,
};
pub use crate::diff::{
    DiffLength, DiffMode, DiffOptions, DiffOutput, DiffReport, diff_buffers, diff_files,
};
pub use crate::error::AudiffError;
