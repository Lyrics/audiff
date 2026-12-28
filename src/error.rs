use std::fmt;
use std::io;

/// Errors produced by `audiff` library operations.
#[derive(Debug)]
pub enum AudiffError {
    /// Filesystem or stream I/O failure.
    Io(io::Error),
    /// Audio decoding failure or unsupported input format.
    Decode(String),
    /// Audio encoding failure.
    Encode(String),
    /// Sample-rate conversion failure.
    Resample(String),
    /// Invalid option, offset specification, or incompatible parameters.
    InvalidOption(String),
    /// One of the input audio buffers contains zero frames or zero channels.
    EmptyAudio(&'static str),
    /// The two tracks do not overlap at the requested offset.
    NoOverlap {
        offset_samples: i64,
        full_frames: usize,
        voiceless_frames: usize,
    },
}

impl fmt::Display for AudiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Decode(msg) => write!(f, "decode error: {msg}"),
            Self::Encode(msg) => write!(f, "encode error: {msg}"),
            Self::Resample(msg) => write!(f, "resample error: {msg}"),
            Self::InvalidOption(msg) => write!(f, "invalid option: {msg}"),
            Self::EmptyAudio(which) => write!(f, "{which} audio contains no samples"),
            Self::NoOverlap {
                offset_samples,
                full_frames,
                voiceless_frames,
            } => write!(
                f,
                "tracks do not overlap at offset {offset_samples} samples \
                 (full: {full_frames} frames, voiceless: {voiceless_frames} frames)"
            ),
        }
    }
}

impl std::error::Error for AudiffError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for AudiffError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
