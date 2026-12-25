use anyhow::{Context, Result};

use symphonia::core::audio::Signal;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::units::{Time, TimeBase};

pub struct FileReader {
    track_id: u32,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
    format: Box<dyn symphonia::core::formats::FormatReader>,
    start_ts: u64,
    duration: Time,
    time_base: TimeBase,
    sample_rate: u32,
    channels: usize,
}

fn conv<T>(
    pcm_data: &mut [Vec<f32>],
    data: std::borrow::Cow<symphonia::core::audio::AudioBuffer<T>>,
) where
    T: symphonia::core::sample::Sample,
    f32: symphonia::core::conv::FromSample<T>,
{
    use symphonia::core::conv::FromSample;
    for (channel_index, pcm_data) in pcm_data.iter_mut().enumerate() {
        pcm_data.extend(data.chan(channel_index).iter().map(|v| f32::from_sample(*v)))
    }
}

fn conv_s<T>(
    pcm_data: &mut [Vec<f32>],
    data: std::borrow::Cow<symphonia::core::audio::AudioBuffer<T>>,
    to_skip: usize,
    samples_to_read: usize,
) -> usize
where
    T: symphonia::core::sample::Sample,
    f32: symphonia::core::conv::FromSample<T>,
{
    use symphonia::core::conv::FromSample;
    let mut remaining_to_skip = 0;
    for (channel_index, pcm_data) in pcm_data.iter_mut().enumerate() {
        let data = data.chan(channel_index);
        if to_skip < data.len() {
            let data = &data[to_skip..];
            let missing_samples = samples_to_read.saturating_sub(pcm_data.len());
            let data = &data[..usize::min(data.len(), missing_samples)];
            pcm_data.extend(data.iter().map(|v| f32::from_sample(*v)));
        } else {
            remaining_to_skip = to_skip - data.len()
        }
    }
    remaining_to_skip
}

pub trait IntoTime {
    fn into_time(self) -> Time;
}

impl IntoTime for Time {
    fn into_time(self) -> Time {
        self
    }
}

impl IntoTime for f64 {
    fn into_time(self) -> Time {
        let self_u64 = self as u64;
        Time::new(self_u64, self.fract())
    }
}

fn wav_clamped_n_frames(path: &std::path::Path, channels: usize, n_frames: u64) -> Option<u64> {
    use std::io::{Read, Seek, SeekFrom};

    if channels == 0 {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();

    let mut header = [0u8; 12];
    file.read_exact(&mut header).ok()?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return None;
    }

    let mut block_align: Option<u64> = None;
    let mut chunk_header = [0u8; 8];
    while file.read_exact(&mut chunk_header).is_ok() {
        let chunk_id = &chunk_header[0..4];
        let chunk_size = u32::from_le_bytes([
            chunk_header[4],
            chunk_header[5],
            chunk_header[6],
            chunk_header[7],
        ]) as u64;
        if chunk_id == b"fmt " {
            let mut fmt_buf = [0u8; 16];
            if chunk_size >= 16 && file.read_exact(&mut fmt_buf).is_ok() {
                let align = u16::from_le_bytes([fmt_buf[12], fmt_buf[13]]) as u64;
                if align > 0 {
                    block_align = Some(align);
                } else {
                    let bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]) as u64;
                    if bits_per_sample > 0 {
                        block_align = Some((bits_per_sample / 8).saturating_mul(channels as u64));
                    }
                }
                let remaining = chunk_size - 16;
                let padded = remaining + (chunk_size & 1);
                file.seek(SeekFrom::Current(padded as i64)).ok()?;
            } else {
                let padded = chunk_size + (chunk_size & 1);
                file.seek(SeekFrom::Current(padded as i64)).ok()?;
            }
        } else if chunk_id == b"data" {
            let data_start = file.stream_position().ok()?;
            let actual_data_bytes = file_len.saturating_sub(data_start);
            if chunk_size > actual_data_bytes {
                let align = block_align?;
                if align > 0 {
                    let clamped_frames = actual_data_bytes / align;
                    return Some(n_frames.min(clamped_frames));
                }
            }
            return None;
        } else {
            let padded = chunk_size + (chunk_size & 1);
            file.seek(SeekFrom::Current(padded as i64)).ok()?;
        }
    }
    None
}

impl FileReader {
    pub fn new<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let src = std::fs::File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(src), Default::default());
        let mut hint = Hint::new();
        if let Some(extension) = path.extension().and_then(|v| v.to_str()) {
            hint.with_extension(extension);
        }

        // Use the default options for metadata and format readers.
        let meta_opts: MetadataOptions = Default::default();
        let fmt_opts: FormatOptions = Default::default();

        // Probe the media source.
        let probed = symphonia::default::get_probe().format(&hint, mss, &fmt_opts, &meta_opts)?;

        // Get the instantiated format reader.
        let format = probed.format;

        // Find the first audio track with a known (decodeable) codec.
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .context("no useable codec")?;
        let time_base = track.codec_params.time_base.context("no time-base")?;
        let sample_rate = track.codec_params.sample_rate.context("no sample-rate")?;
        let channels = match track.codec_params.channels {
            Some(c) => c.count(),
            None => match track.codec_params.channel_layout {
                None => anyhow::bail!("no channel"),
                Some(symphonia::core::audio::Layout::Mono) => 1,
                Some(symphonia::core::audio::Layout::Stereo) => 2,
                Some(l) => anyhow::bail!("unsupported layout {l:?}"),
            },
        };
        let n_frames = track.codec_params.n_frames.context("no n-frames")?;
        let n_frames = wav_clamped_n_frames(path, channels, n_frames).unwrap_or(n_frames);
        let start_ts = track.codec_params.start_ts;
        let duration = time_base.calc_time(n_frames);

        // Use the default options for the decoder.
        let dec_opts: DecoderOptions = Default::default();

        // Create a decoder for the track.
        let decoder = symphonia::default::get_codecs().make(&track.codec_params, &dec_opts)?;

        // Store the track identifier, it will be used to filter packets.
        let track_id = track.id;
        Ok(Self { track_id, decoder, format, time_base, start_ts, duration, sample_rate, channels })
    }

    pub fn duration_sec(&self) -> f64 {
        self.duration.seconds as f64 + self.duration.frac
    }

    pub fn decode<I1: IntoTime, I2: IntoTime>(
        &mut self,
        start_time: I1,
        duration: I2,
        pad_with_zeros: bool,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let start_time = start_time.into_time();
        let duration = duration.into_time();
        let start_ts = self.time_base.calc_timestamp(start_time);
        let samples_to_read = self.time_base.calc_timestamp(duration) as usize;
        let mut pcm_data = vec![Vec::with_capacity(samples_to_read); self.channels];
        // Somehow using Time rather than TimeStamp in the seek below doesn't seem to have much
        // effects.
        let seeked_to = self.format.seek(
            symphonia::core::formats::SeekMode::Accurate,
            symphonia::core::formats::SeekTo::TimeStamp { ts: start_ts, track_id: self.track_id },
        )?;
        self.decoder.reset();
        let mut to_skip = start_ts.saturating_sub(seeked_to.actual_ts) as usize;

        while pcm_data[0].len() < samples_to_read {
            // Get the next packet from the media format.
            let packet = match self.format.next_packet() {
                Ok(packet) => packet,
                Err(Error::IoError(ioerr)) if ioerr.kind() == std::io::ErrorKind::UnexpectedEof => {
                    break
                }
                Err(err) => Err(err)?,
            };
            while !self.format.metadata().is_latest() {
                self.format.metadata().pop();
            }
            if packet.track_id() != self.track_id {
                continue;
            }

            // Decode the packet into audio samples.
            let decoded = self.decoder.decode(&packet)?;
            to_skip = match decoded {
                symphonia::core::audio::AudioBufferRef::F32(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::U8(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::U16(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::U24(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::U32(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::S8(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::S16(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::S24(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::S32(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
                symphonia::core::audio::AudioBufferRef::F64(data) => {
                    conv_s(&mut pcm_data, data, to_skip, samples_to_read)
                }
            };
        }
        let unpaded_len = if pcm_data.is_empty() { 0 } else { pcm_data[0].len() };
        if pad_with_zeros && unpaded_len < samples_to_read {
            for pcm_data in pcm_data.iter_mut() {
                pcm_data.resize(samples_to_read, 0f32)
            }
        }
        Ok((pcm_data, unpaded_len))
    }

    pub fn decode_all(&mut self) -> Result<Vec<Vec<f32>>> {
        let mut pcm_data = vec![vec![]; self.channels];
        self.format.seek(
            symphonia::core::formats::SeekMode::Accurate,
            symphonia::core::formats::SeekTo::TimeStamp {
                ts: self.start_ts,
                track_id: self.track_id,
            },
        )?;
        self.decoder.reset();

        loop {
            // Get the next packet from the media format.
            let packet = match self.format.next_packet() {
                Ok(packet) => packet,
                Err(Error::IoError(ioerr)) if ioerr.kind() == std::io::ErrorKind::UnexpectedEof => {
                    break
                }
                Err(err) => Err(err)?,
            };
            // Consume any new metadata that has been read since the last packet.
            while !self.format.metadata().is_latest() {
                // Pop the old head of the metadata queue.
                self.format.metadata().pop();

                // Consume the new metadata at the head of the metadata queue.
            }

            if packet.track_id() != self.track_id {
                continue;
            }

            // Decode the packet into audio samples.
            let decoded = self.decoder.decode(&packet)?;
            match decoded {
                symphonia::core::audio::AudioBufferRef::F32(data) => {
                    for (channel_index, pcm_data) in pcm_data.iter_mut().enumerate() {
                        pcm_data.extend_from_slice(data.chan(channel_index))
                    }
                }
                symphonia::core::audio::AudioBufferRef::U8(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::U16(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::U24(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::U32(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::S8(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::S16(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::S24(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::S32(data) => conv(&mut pcm_data, data),
                symphonia::core::audio::AudioBufferRef::F64(data) => conv(&mut pcm_data, data),
            };
        }
        Ok(pcm_data)
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }
}

pub fn resample(pcm_in: &[f32], sr_in: usize, sr_out: usize) -> anyhow::Result<Vec<f32>> {
    use rubato::Resampler;

    if sr_in == sr_out {
        return Ok(pcm_in.to_vec());
    }

    let mut pcm_out =
        Vec::with_capacity((pcm_in.len() as f64 * sr_out as f64 / sr_in as f64) as usize + 1024);

    let mut resampler = rubato::FftFixedInOut::<f32>::new(sr_in, sr_out, 1024, 1)?;
    let mut output_buffer = resampler.output_buffer_allocate(true);
    let mut pos_in = 0;
    while pos_in + resampler.input_frames_next() < pcm_in.len() {
        let (in_len, out_len) =
            resampler.process_into_buffer(&[&pcm_in[pos_in..]], &mut output_buffer, None)?;
        pos_in += in_len;
        pcm_out.extend_from_slice(&output_buffer[0][..out_len]);
    }

    if pos_in < pcm_in.len() {
        let (_in_len, out_len) = resampler.process_partial_into_buffer(
            Some(&[&pcm_in[pos_in..]]),
            &mut output_buffer,
            None,
        )?;
        pcm_out.extend_from_slice(&output_buffer[0][..out_len]);
    }

    Ok(pcm_out)
}

pub fn resample2(
    pcm_in: &[Vec<f32>],
    sr_in: usize,
    sr_out: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    pcm_in
        .iter()
        .map(|data| {
            let data = resample(data, sr_in, sr_out)?;
            Ok::<_, anyhow::Error>(data)
        })
        .collect::<Result<Vec<_>, _>>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_wav(
        path: &std::path::Path,
        sample_rate: u32,
        channels: u16,
        actual_frames: usize,
        header_riff_size: Option<u32>,
        header_data_size: Option<u32>,
    ) {
        let mut buf = Vec::new();
        let samples = vec![0i16; actual_frames * channels as usize];
        crate::wav::write_multi(&mut buf, &samples, channels, sample_rate).unwrap();
        if let Some(riff_size) = header_riff_size {
            buf[4..8].copy_from_slice(&riff_size.to_le_bytes());
        }
        if let Some(data_size) = header_data_size {
            buf[40..44].copy_from_slice(&data_size.to_le_bytes());
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn wav_duration_with_u32_max_data_size() {
        let path = std::env::temp_dir().join("sphn_test_u32_max.wav");
        write_test_wav(&path, 24000, 1, 24000 * 3, Some(u32::MAX), Some(u32::MAX));
        let reader = FileReader::new(&path).unwrap();
        let dur = reader.duration_sec();
        let _ = std::fs::remove_file(&path);
        assert!((dur - 3.0).abs() < 1e-6, "expected 3.0s, got {dur}");
    }

    #[test]
    fn wav_duration_normal_file() {
        let path = std::env::temp_dir().join("sphn_test_normal.wav");
        write_test_wav(&path, 24000, 1, 24000, None, None);
        let reader = FileReader::new(&path).unwrap();
        let dur = reader.duration_sec();
        let _ = std::fs::remove_file(&path);
        assert!((dur - 1.0).abs() < 1e-6, "expected 1.0s, got {dur}");
    }

    #[test]
    fn wav_duration_truncated_data_chunk() {
        let path = std::env::temp_dir().join("sphn_test_truncated.wav");
        let data_size = 24000 * 10 * 4;
        write_test_wav(&path, 24000, 2, 12000, Some(data_size + 36), Some(data_size));
        let reader = FileReader::new(&path).unwrap();
        let dur = reader.duration_sec();
        let _ = std::fs::remove_file(&path);
        assert!((dur - 0.5).abs() < 1e-6, "expected 0.5s, got {dur}");
    }
}
