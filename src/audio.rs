use std::fmt;
use std::fs::File;
use std::io::{Cursor, Seek, Write};
use std::path::Path;
use std::str::FromStr;

use audio2mp3_core::{Bitrate as LameBitrate, EncoderConfig, Mp3Encoder};
use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use flacenc::source::MemSource;
use hound::{SampleFormat, WavSpec, WavWriter};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::AudiffError;

/// Decoded audio stored as planar 32-bit floating-point PCM in `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl AudioBuffer {
    /// Creates a new planar `AudioBuffer`, validating that all channels have equal length.
    pub fn new(sample_rate: u32, channels: Vec<Vec<f32>>) -> Result<Self, AudiffError> {
        if sample_rate == 0 {
            return Err(AudiffError::InvalidOption(
                "sample rate must be greater than zero".to_string(),
            ));
        }
        if let Some(first_len) = channels.first().map(Vec::len)
            && channels.iter().any(|ch| ch.len() != first_len)
        {
            return Err(AudiffError::InvalidOption(
                "all audio channels must have the same frame count".to_string(),
            ));
        }
        Ok(Self {
            sample_rate,
            channels,
        })
    }

    /// Number of audio channels (e.g. 1 for mono, 2 for stereo).
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Number of sample frames per channel.
    pub fn num_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Returns `true` if there are zero channels or zero frames.
    pub fn is_empty(&self) -> bool {
        self.num_channels() == 0 || self.num_frames() == 0
    }

    /// Duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.num_frames() as f64 / f64::from(self.sample_rate)
    }

    /// Downmixes all channels to a single mono `Vec<f32>` by averaging.
    pub fn to_mono(&self) -> Vec<f32> {
        let frames = self.num_frames();
        let ch_count = self.num_channels();
        if frames == 0 || ch_count == 0 {
            return Vec::new();
        }
        if ch_count == 1 {
            return self.channels[0].clone();
        }
        let scale = 1.0 / ch_count as f32;
        let mut mono = vec![0.0_f32; frames];
        for ch in &self.channels {
            for (dst, &src) in mono.iter_mut().zip(ch.iter()) {
                *dst += src * scale;
            }
        }
        mono
    }

    /// Converts this buffer into a 1-channel mono `AudioBuffer`.
    pub fn into_mono(self) -> Self {
        if self.num_channels() <= 1 {
            return self;
        }
        let mono = self.to_mono();
        Self {
            sample_rate: self.sample_rate,
            channels: vec![mono],
        }
    }

    /// Adapts channel count to match `target_channels`.
    ///
    /// - Mono -> N channels: duplicates channel 0.
    /// - N channels -> Mono: averages all channels.
    /// - Otherwise truncates or pads extra channels with the mono downmix.
    pub fn match_channels(&self, target_channels: usize) -> Result<Self, AudiffError> {
        if target_channels == 0 {
            return Err(AudiffError::InvalidOption(
                "target channel count must be at least 1".to_string(),
            ));
        }
        if self.num_channels() == target_channels {
            return Ok(self.clone());
        }
        if target_channels == 1 {
            return Ok(Self {
                sample_rate: self.sample_rate,
                channels: vec![self.to_mono()],
            });
        }
        if self.num_channels() == 1 {
            return Ok(Self {
                sample_rate: self.sample_rate,
                channels: vec![self.channels[0].clone(); target_channels],
            });
        }

        let mut out = Vec::with_capacity(target_channels);
        let mono = self.to_mono();
        for ch in 0..target_channels {
            if ch < self.num_channels() {
                out.push(self.channels[ch].clone());
            } else {
                out.push(mono.clone());
            }
        }
        Ok(Self {
            sample_rate: self.sample_rate,
            channels: out,
        })
    }

    /// Interleaves planar channels into `[L0, R0, L1, R1, ...]`.
    ///
    /// Useful for output encoders and real-time audio playback backends.
    pub fn to_interleaved_f32(&self) -> Vec<f32> {
        let ch_count = self.num_channels();
        let frames = self.num_frames();
        let mut out = Vec::with_capacity(frames * ch_count);
        for frame in 0..frames {
            for ch in &self.channels {
                out.push(ch[frame]);
            }
        }
        out
    }

    /// Maximum absolute sample value across all channels.
    pub fn peak_amplitude(&self) -> f32 {
        self.channels
            .iter()
            .flat_map(|ch| ch.iter())
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()))
    }

    /// Root-mean-square amplitude across all channels and frames.
    pub fn rms(&self) -> f64 {
        let total = self.num_channels() * self.num_frames();
        if total == 0 {
            return 0.0;
        }
        let sum_sq: f64 = self
            .channels
            .iter()
            .flat_map(|ch| ch.iter())
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        (sum_sq / total as f64).sqrt()
    }

    /// Peak-normalizes the buffer in place so its peak reaches `target_peak`.
    pub fn normalize_peak(&mut self, target_peak: f32) {
        let peak = self.peak_amplitude();
        if peak <= f32::EPSILON || target_peak <= 0.0 {
            return;
        }
        let scale = target_peak / peak;
        for ch in &mut self.channels {
            for sample in ch.iter_mut() {
                *sample *= scale;
            }
        }
    }

    /// Resamples the buffer to `target_rate` using a high-quality FFT resampler,
    /// compensating for internal filter latency so sample alignment is preserved.
    pub fn resample(&self, target_rate: u32) -> Result<Self, AudiffError> {
        if target_rate == 0 {
            return Err(AudiffError::InvalidOption(
                "target sample rate must be greater than zero".to_string(),
            ));
        }
        if self.sample_rate == target_rate || self.is_empty() {
            return Ok(Self {
                sample_rate: target_rate,
                channels: self.channels.clone(),
            });
        }

        let n_ch = self.num_channels();
        let in_frames = self.num_frames();
        let chunk_size = 1024_usize;

        let mut resampler = FftFixedIn::<f32>::new(
            self.sample_rate as usize,
            target_rate as usize,
            chunk_size,
            2,
            n_ch,
        )
        .map_err(|e| AudiffError::Resample(e.to_string()))?;

        let delay = resampler.output_delay();
        let expected_out = ((in_frames as f64) * f64::from(target_rate)
            / f64::from(self.sample_rate))
        .round() as usize;

        let mut out_channels: Vec<Vec<f32>> = vec![Vec::with_capacity(expected_out + delay); n_ch];

        let mut pos = 0_usize;
        while pos + chunk_size <= in_frames {
            let chunk: Vec<&[f32]> = self
                .channels
                .iter()
                .map(|ch| &ch[pos..pos + chunk_size])
                .collect();
            let block = resampler
                .process(&chunk, None)
                .map_err(|e| AudiffError::Resample(e.to_string()))?;
            for (dst, src) in out_channels.iter_mut().zip(block) {
                dst.extend_from_slice(&src);
            }
            pos += chunk_size;
        }

        if pos < in_frames {
            let tail: Vec<&[f32]> = self.channels.iter().map(|ch| &ch[pos..]).collect();
            let block = resampler
                .process_partial(Some(&tail), None)
                .map_err(|e| AudiffError::Resample(e.to_string()))?;
            for (dst, src) in out_channels.iter_mut().zip(block) {
                dst.extend_from_slice(&src);
            }
        }

        // Flush remaining filter tail so output covers the full input duration.
        while out_channels[0].len() < expected_out + delay {
            let block = resampler
                .process_partial(None::<&[&[f32]]>, None)
                .map_err(|e| AudiffError::Resample(e.to_string()))?;
            let produced = block.first().map_or(0, Vec::len);
            if produced == 0 {
                break;
            }
            for (dst, src) in out_channels.iter_mut().zip(block) {
                dst.extend_from_slice(&src);
            }
        }

        for ch in &mut out_channels {
            if delay < ch.len() {
                ch.drain(0..delay);
            } else {
                ch.clear();
            }
            ch.truncate(expected_out);
            if ch.len() < expected_out {
                ch.resize(expected_out, 0.0);
            }
        }

        Ok(Self {
            sample_rate: target_rate,
            channels: out_channels,
        })
    }
}

/// Supported output audio container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Wav,
    Flac,
    Mp3,
}

impl OutputFormat {
    /// Infers the output format from a file path extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "wav" | "wave" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            "mp3" => Some(Self::Mp3),
            _ => None,
        }
    }

    /// Standard file extension for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
        }
    }
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wav => f.write_str("wav"),
            Self::Flac => f.write_str("flac"),
            Self::Mp3 => f.write_str("mp3"),
        }
    }
}

impl FromStr for OutputFormat {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "wav" | "wave" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "mp3" => Ok(Self::Mp3),
            other => Err(AudiffError::InvalidOption(format!(
                "unsupported output format '{other}' (expected 'wav', 'flac', or 'mp3')"
            ))),
        }
    }
}

/// Constant bitrate (CBR) options for MP3 output encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mp3Bitrate {
    Kbps96,
    Kbps128,
    Kbps160,
    #[default]
    Kbps192,
    Kbps256,
    Kbps320,
}

impl Mp3Bitrate {
    /// Bitrate value in kilobits per second.
    pub fn kbps(self) -> u16 {
        match self {
            Self::Kbps96 => 96,
            Self::Kbps128 => 128,
            Self::Kbps160 => 160,
            Self::Kbps192 => 192,
            Self::Kbps256 => 256,
            Self::Kbps320 => 320,
        }
    }

    fn to_encoder_bitrate(self) -> LameBitrate {
        match self {
            Self::Kbps96 => LameBitrate::Kbps96,
            Self::Kbps128 => LameBitrate::Kbps128,
            Self::Kbps160 => LameBitrate::Kbps160,
            Self::Kbps192 => LameBitrate::Kbps192,
            Self::Kbps256 => LameBitrate::Kbps256,
            Self::Kbps320 => LameBitrate::Kbps320,
        }
    }
}

impl fmt::Display for Mp3Bitrate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kbps())
    }
}

impl FromStr for Mp3Bitrate {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim().to_ascii_lowercase();
        let num = trimmed
            .strip_suffix("kbps")
            .or_else(|| trimmed.strip_suffix('k'))
            .unwrap_or(&trimmed)
            .trim();
        match num {
            "96" => Ok(Self::Kbps96),
            "128" => Ok(Self::Kbps128),
            "160" => Ok(Self::Kbps160),
            "192" => Ok(Self::Kbps192),
            "256" => Ok(Self::Kbps256),
            "320" => Ok(Self::Kbps320),
            _ => Err(AudiffError::InvalidOption(format!(
                "unsupported MP3 bitrate '{s}' (expected 96, 128, 160, 192, 256, or 320)"
            ))),
        }
    }
}

/// Output sample bit depth / representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitDepth {
    Int16,
    #[default]
    Int24,
    Float32,
}

impl fmt::Display for BitDepth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int16 => f.write_str("16"),
            Self::Int24 => f.write_str("24"),
            Self::Float32 => f.write_str("32f"),
        }
    }
}

impl FromStr for BitDepth {
    type Err = AudiffError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "16" | "16i" | "i16" => Ok(Self::Int16),
            "24" | "24i" | "i24" => Ok(Self::Int24),
            "32" | "32f" | "f32" => Ok(Self::Float32),
            other => Err(AudiffError::InvalidOption(format!(
                "unsupported bit depth '{other}' (expected '16', '24', or '32f')"
            ))),
        }
    }
}

/// Decodes an audio file from disk (MP3, FLAC, WAV, OGG/Vorbis, AAC, ALAC, AIFF, etc.).
pub fn decode_file(path: &Path) -> Result<AudioBuffer, AudiffError> {
    let file = File::open(path)?;
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    decode_stream(mss, &hint)
}

/// Decodes an audio file from an in-memory byte buffer.
pub fn decode_bytes(
    bytes: Vec<u8>,
    hint_extension: Option<&str>,
) -> Result<AudioBuffer, AudiffError> {
    let mut hint = Hint::new();
    if let Some(ext) = hint_extension {
        hint.with_extension(ext);
    }
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    decode_stream(mss, &hint)
}

fn decode_stream(mss: MediaSourceStream, hint: &Hint) -> Result<AudioBuffer, AudiffError> {
    let probed = symphonia::default::get_probe()
        .format(
            hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| AudiffError::Decode(e.to_string()))?;

    let mut format = probed.format;

    let track = format
        .default_track()
        .filter(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .or_else(|| {
            format
                .tracks()
                .iter()
                .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        })
        .ok_or_else(|| AudiffError::Decode("no supported audio track found".to_string()))?;

    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudiffError::Decode(e.to_string()))?;

    let mut sample_rate: Option<u32> = track.codec_params.sample_rate;
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => return Err(AudiffError::Decode(err.to_string())),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(AudiffError::Decode(err.to_string())),
        };

        let spec = *decoded.spec();
        let ch_count = spec.channels.count();
        if ch_count == 0 {
            continue;
        }
        if sample_rate.is_none() {
            sample_rate = Some(spec.rate);
        }
        if channels.is_empty() {
            channels = vec![Vec::new(); ch_count];
        }

        let capacity = decoded.capacity() as u64;
        let needs_new_buf = match &sample_buf {
            Some(buf) => buf.capacity() < decoded.frames() * ch_count,
            None => true,
        };
        if needs_new_buf {
            sample_buf = Some(SampleBuffer::<f32>::new(capacity, spec));
        }

        let buf = sample_buf.as_mut().expect("sample buffer initialized");
        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();

        let n_out = channels.len();
        for frame in interleaved.chunks_exact(ch_count) {
            for (ch_idx, dst) in channels.iter_mut().enumerate().take(n_out) {
                let sample = frame.get(ch_idx).copied().unwrap_or(0.0);
                dst.push(sample);
            }
        }
    }

    let sample_rate = sample_rate
        .ok_or_else(|| AudiffError::Decode("could not determine sample rate".to_string()))?;

    if channels.is_empty() || channels[0].is_empty() {
        return Err(AudiffError::Decode(
            "decoded zero audio frames from input".to_string(),
        ));
    }

    Ok(AudioBuffer {
        sample_rate,
        channels,
    })
}

/// Encodes an `AudioBuffer` as WAV into any seekable writer.
pub fn encode_wav<W: Write + Seek>(
    buffer: &AudioBuffer,
    writer: W,
    bit_depth: BitDepth,
) -> Result<(), AudiffError> {
    if buffer.is_empty() {
        return Err(AudiffError::EmptyAudio("output"));
    }

    let channels = u16::try_from(buffer.num_channels())
        .map_err(|_| AudiffError::Encode("too many audio channels for WAV".to_string()))?;

    let (bits_per_sample, sample_format) = match bit_depth {
        BitDepth::Int16 => (16, SampleFormat::Int),
        BitDepth::Int24 => (24, SampleFormat::Int),
        BitDepth::Float32 => (32, SampleFormat::Float),
    };

    let spec = WavSpec {
        channels,
        sample_rate: buffer.sample_rate,
        bits_per_sample,
        sample_format,
    };

    let mut wav = WavWriter::new(writer, spec).map_err(|e| AudiffError::Encode(e.to_string()))?;

    let frames = buffer.num_frames();
    match bit_depth {
        BitDepth::Int16 => {
            for frame in 0..frames {
                for ch in &buffer.channels {
                    let s = quantize_i16(ch[frame]);
                    wav.write_sample(s)
                        .map_err(|e| AudiffError::Encode(e.to_string()))?;
                }
            }
        }
        BitDepth::Int24 => {
            for frame in 0..frames {
                for ch in &buffer.channels {
                    let s = quantize_i24(ch[frame]);
                    wav.write_sample(s)
                        .map_err(|e| AudiffError::Encode(e.to_string()))?;
                }
            }
        }
        BitDepth::Float32 => {
            for frame in 0..frames {
                for ch in &buffer.channels {
                    wav.write_sample(ch[frame])
                        .map_err(|e| AudiffError::Encode(e.to_string()))?;
                }
            }
        }
    }

    wav.finalize()
        .map_err(|e| AudiffError::Encode(e.to_string()))
}

/// Encodes an `AudioBuffer` as WAV bytes in memory.
pub fn encode_wav_bytes(buffer: &AudioBuffer, bit_depth: BitDepth) -> Result<Vec<u8>, AudiffError> {
    let mut cursor = Cursor::new(Vec::new());
    encode_wav(buffer, &mut cursor, bit_depth)?;
    Ok(cursor.into_inner())
}

/// Encodes an `AudioBuffer` as FLAC bytes in memory.
pub fn encode_flac(buffer: &AudioBuffer, bit_depth: BitDepth) -> Result<Vec<u8>, AudiffError> {
    if buffer.is_empty() {
        return Err(AudiffError::EmptyAudio("output"));
    }

    let bits_per_sample = match bit_depth {
        BitDepth::Int16 => 16_usize,
        BitDepth::Int24 => 24_usize,
        BitDepth::Float32 => {
            return Err(AudiffError::InvalidOption(
                "FLAC does not support 32-bit float; use bit depth 16 or 24".to_string(),
            ));
        }
    };

    let ch_count = buffer.num_channels();
    let frames = buffer.num_frames();
    let mut interleaved = Vec::with_capacity(frames * ch_count);

    match bit_depth {
        BitDepth::Int16 => {
            for frame in 0..frames {
                for ch in &buffer.channels {
                    interleaved.push(i32::from(quantize_i16(ch[frame])));
                }
            }
        }
        BitDepth::Int24 => {
            for frame in 0..frames {
                for ch in &buffer.channels {
                    interleaved.push(quantize_i24(ch[frame]));
                }
            }
        }
        BitDepth::Float32 => unreachable!(),
    }

    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| AudiffError::Encode(format!("FLAC encoder config error: {e:?}")))?;

    let source = MemSource::from_samples(
        &interleaved,
        ch_count,
        bits_per_sample,
        buffer.sample_rate as usize,
    );

    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| AudiffError::Encode(format!("FLAC encode failed: {e:?}")))?;

    // Per RFC 9639 §8.2, fixed-blocksize streams set min == max block size (excluding the
    // final frame). `flacenc` includes the truncated final frame in `min_block_size`, which
    // causes strict decoders (including Symphonia) to reject the stream.
    let block_size = config.block_size;
    stream
        .stream_info_mut()
        .set_block_sizes(block_size, block_size)
        .map_err(|e| AudiffError::Encode(format!("FLAC streaminfo error: {e:?}")))?;

    let mut sink = ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| AudiffError::Encode(format!("FLAC serialization failed: {e:?}")))?;

    Ok(sink.as_slice().to_vec())
}

/// Encodes an `AudioBuffer` as MPEG-1 Layer III (MP3) bytes in memory using a pure-Rust encoder.
///
/// MPEG-1 Layer III supports 32 kHz, 44.1 kHz, and 48 kHz mono/stereo audio; buffers with
/// other sample rates or more than 2 channels are automatically resampled / adapted.
pub fn encode_mp3(buffer: &AudioBuffer, bitrate: Mp3Bitrate) -> Result<Vec<u8>, AudiffError> {
    if buffer.is_empty() {
        return Err(AudiffError::EmptyAudio("output"));
    }

    let adapted_rate = match buffer.sample_rate {
        32_000 | 44_100 | 48_000 => buffer.clone(),
        sr if sr > 44_100 => buffer.resample(48_000)?,
        _ => buffer.resample(44_100)?,
    };

    let prepared = if adapted_rate.num_channels() > 2 {
        adapted_rate.match_channels(2)?
    } else {
        adapted_rate
    };

    let ch_count = prepared.num_channels();
    let frames = prepared.num_frames();
    let mut pcm = Vec::with_capacity(frames * ch_count);
    for frame in 0..frames {
        for ch in &prepared.channels {
            pcm.push(quantize_i16(ch[frame]));
        }
    }

    let config = EncoderConfig {
        sample_rate: prepared.sample_rate,
        channels: ch_count as u8,
        bitrate: bitrate.to_encoder_bitrate(),
    };

    let mut encoder = Mp3Encoder::new(config)
        .map_err(|e| AudiffError::Encode(format!("MP3 init failed: {e}")))?;

    let mut mp3_bytes = Vec::new();
    let info_frame_enabled = encoder.enable_info_frame().is_ok();
    if info_frame_enabled {
        mp3_bytes.resize(encoder.info_frame_size(), 0);
    }

    encoder
        .encode(&pcm, &mut mp3_bytes)
        .map_err(|e| AudiffError::Encode(format!("MP3 encode failed: {e}")))?;
    encoder
        .flush(&mut mp3_bytes)
        .map_err(|e| AudiffError::Encode(format!("MP3 flush failed: {e}")))?;

    if info_frame_enabled {
        let info_len = encoder.info_frame_size();
        if mp3_bytes.len() >= info_len {
            encoder
                .info_frame_into(&mut mp3_bytes[..info_len])
                .map_err(|e| AudiffError::Encode(format!("MP3 info frame failed: {e}")))?;
        }
    }

    Ok(mp3_bytes)
}

/// Writes an `AudioBuffer` to disk in the requested format and bit depth
/// (using the default 192 kbps bitrate for MP3 output).
pub fn write_file(
    buffer: &AudioBuffer,
    path: &Path,
    format: OutputFormat,
    bit_depth: BitDepth,
) -> Result<(), AudiffError> {
    write_file_with_bitrate(buffer, path, format, bit_depth, Mp3Bitrate::default())
}

/// Writes an `AudioBuffer` to disk with explicit bit depth (WAV/FLAC) and bitrate (MP3).
pub fn write_file_with_bitrate(
    buffer: &AudioBuffer,
    path: &Path,
    format: OutputFormat,
    bit_depth: BitDepth,
    mp3_bitrate: Mp3Bitrate,
) -> Result<(), AudiffError> {
    match format {
        OutputFormat::Wav => {
            let file = File::create(path)?;
            let writer = std::io::BufWriter::new(file);
            encode_wav(buffer, writer, bit_depth)
        }
        OutputFormat::Flac => {
            let bytes = encode_flac(buffer, bit_depth)?;
            std::fs::write(path, bytes)?;
            Ok(())
        }
        OutputFormat::Mp3 => {
            let bytes = encode_mp3(buffer, mp3_bitrate)?;
            std::fs::write(path, bytes)?;
            Ok(())
        }
    }
}

#[inline]
fn quantize_i16(sample: f32) -> i16 {
    let clamped = sample.clamp(-1.0, 1.0);
    (clamped * f32::from(i16::MAX)).round() as i16
}

#[inline]
fn quantize_i24(sample: f32) -> i32 {
    const MAX_I24: f32 = 8_388_607.0;
    let clamped = sample.clamp(-1.0, 1.0);
    (clamped * MAX_I24).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_buffer(freq: f32, sample_rate: u32, frames: usize, channels: usize) -> AudioBuffer {
        let mut chs = Vec::with_capacity(channels);
        for c in 0..channels {
            let phase_shift = c as f32 * 0.5;
            let data: Vec<f32> = (0..frames)
                .map(|i| {
                    let t = i as f32 / sample_rate as f32;
                    0.5 * (2.0 * std::f32::consts::PI * freq * t + phase_shift).sin()
                })
                .collect();
            chs.push(data);
        }
        AudioBuffer {
            sample_rate,
            channels: chs,
        }
    }

    #[test]
    fn wav_and_flac_roundtrip_decode() {
        let buf = sine_buffer(440.0, 44_100, 4_410, 2);

        let wav_bytes = encode_wav_bytes(&buf, BitDepth::Int24).unwrap();
        let decoded_wav = decode_bytes(wav_bytes, Some("wav")).unwrap();
        assert_eq!(decoded_wav.sample_rate, 44_100);
        assert_eq!(decoded_wav.num_channels(), 2);
        assert_eq!(decoded_wav.num_frames(), 4_410);

        let flac_bytes = encode_flac(&buf, BitDepth::Int16).unwrap();
        let decoded_flac = decode_bytes(flac_bytes, Some("flac")).unwrap();
        assert_eq!(decoded_flac.sample_rate, 44_100);
        assert_eq!(decoded_flac.num_channels(), 2);
        assert_eq!(decoded_flac.num_frames(), 4_410);

        for ch in 0..2 {
            for i in 0..4_410 {
                assert!((decoded_wav.channels[ch][i] - buf.channels[ch][i]).abs() < 1e-4);
                assert!((decoded_flac.channels[ch][i] - buf.channels[ch][i]).abs() < 2e-4);
            }
        }
    }

    #[test]
    fn resample_preserves_duration_and_phase() {
        let buf_44 = sine_buffer(440.0, 44_100, 44_100, 2);
        let buf_48 = buf_44.resample(48_000).unwrap();
        assert_eq!(buf_48.sample_rate, 48_000);
        assert_eq!(buf_48.num_channels(), 2);
        assert_eq!(buf_48.num_frames(), 48_000);

        let ref_48 = sine_buffer(440.0, 48_000, 48_000, 2);
        // Check interior away from boundary transients.
        let mut max_err = 0.0_f32;
        for i in 4_000..44_000 {
            let err = (buf_48.channels[0][i] - ref_48.channels[0][i]).abs();
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 5e-3,
            "resample phase/amplitude error too high: {max_err}"
        );
    }

    #[test]
    fn mp3_roundtrip_decode_stereo_and_resampled() {
        // Stereo 44.1 kHz
        let buf = sine_buffer(440.0, 44_100, 44_100, 2);
        let mp3_bytes = encode_mp3(&buf, Mp3Bitrate::Kbps192).unwrap();
        assert!(!mp3_bytes.is_empty());

        let decoded = decode_bytes(mp3_bytes, Some("mp3")).unwrap();
        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.num_channels(), 2);
        assert!(decoded.num_frames() >= 40_000);
        assert!(decoded.rms() > 0.25);

        // Non-MPEG-1 sample rate (22.05 kHz mono) auto-resamples to 44.1 kHz.
        let low_sr = sine_buffer(440.0, 22_050, 22_050, 1);
        let mp3_low = encode_mp3(&low_sr, Mp3Bitrate::Kbps128).unwrap();
        let decoded_low = decode_bytes(mp3_low, Some("mp3")).unwrap();
        assert_eq!(decoded_low.sample_rate, 44_100);
        assert_eq!(decoded_low.num_channels(), 1);
        assert!(decoded_low.rms() > 0.25);
    }
}
