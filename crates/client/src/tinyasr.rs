use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use flate2::read::GzDecoder;
use futures::StreamExt;
use sha2::{Digest, Sha256};

use crate::error::{ClientError, Result};

const MODEL_ID: &str = "tinyasr-vi";
const MODEL_NAME: &str = "TinyASR Vietnamese";
const HF_REPO: &str = "TelegramMessenger/TinyASR";
const HF_REV: &str = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239";
const LANG_CODE: &str = "vi";

struct ModelFileSpec {
    local_name: &'static str,
    remote_path: &'static str,
    unpacked_name: &'static str,
    size: u64,
    sha256: &'static str,
}

const FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        local_name: "vi.tzf.gz",
        remote_path: "models/vi.tzf.gz",
        unpacked_name: "vi.tzf",
        size: 36_794_068,
        sha256: "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe",
    },
    ModelFileSpec {
        local_name: "silero_vad.onnx.gz",
        remote_path: "models/silero_vad.onnx.gz",
        unpacked_name: "silero_vad.onnx",
        size: 1_936_861,
        sha256: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
    },
];

const TOTAL_SIZE: u64 = 36_794_068 + 1_936_861;
const CHUNK_SAMPLES: usize = 16_000;
const MAX_GLOSSARY_ITEMS: usize = 64;
const MAX_GLOSSARY_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TinyAsrStatus {
    pub model_id: String,
    pub name: String,
    pub installed: bool,
    pub size_bytes: u64,
}

fn model_dir(models_dir: &Path) -> PathBuf {
    models_dir.join(MODEL_ID)
}

fn marker_text() -> String {
    FILES
        .iter()
        .map(|f| format!("{}  {}\n", f.sha256, f.local_name))
        .collect()
}

fn cached_models() -> &'static Mutex<Option<(PathBuf, Arc<tinyasr::Models>)>> {
    static CACHE: OnceLock<Mutex<Option<(PathBuf, Arc<tinyasr::Models>)>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

pub fn status(models_dir: &Path) -> TinyAsrStatus {
    let dir = model_dir(models_dir);
    let ok = FILES.iter().all(|f| {
        std::fs::metadata(dir.join(f.local_name)).is_ok_and(|m| m.len() == f.size)
            && std::fs::metadata(dir.join(f.unpacked_name)).is_ok_and(|m| m.len() > 0)
    }) && std::fs::read_to_string(dir.join("verified")).is_ok_and(|s| s == marker_text());
    TinyAsrStatus {
        model_id: MODEL_ID.to_owned(),
        name: MODEL_NAME.to_owned(),
        installed: ok,
        size_bytes: TOTAL_SIZE,
    }
}

pub async fn download(models_dir: &Path) -> Result<TinyAsrStatus> {
    let root = models_dir.to_owned();
    crate::runtime::run(async move {
        let dir = model_dir(&root);
        std::fs::create_dir_all(&dir)
            .map_err(|e| ClientError::Internal(format!("create tinyasr dir failed: {e}")))?;
        let _ = std::fs::remove_file(dir.join("verified"));

        for spec in FILES {
            let gz_path = dir.join(spec.local_name);
            let already_valid =
                std::fs::metadata(&gz_path).is_ok_and(|m| m.len() == spec.size) && {
                    sha256_file(&gz_path).ok().as_deref() == Some(spec.sha256)
                };
            if !already_valid {
                let url = format!("https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{}", spec.remote_path);
                let part = dir.join(format!("{}.part", spec.local_name));
                let resp = tokio::time::timeout(
                    Duration::from_secs(30),
                    crate::auth::http().get(&url).send(),
                )
                .await
                .map_err(|_| ClientError::Network(format!("Timed out connecting for {}", spec.local_name)))?
                .map_err(|e| ClientError::Network(format!("Download failed for {}: {e}", spec.local_name)))?
                .error_for_status()
                .map_err(|e| ClientError::Network(format!("Download HTTP error for {}: {e}", spec.local_name)))?;

                let mut out = std::fs::File::create(&part)
                    .map_err(|e| ClientError::Internal(format!("create part file failed: {e}")))?;
                let mut stream = resp.bytes_stream();
                let mut hasher = Sha256::new();
                let mut written = 0u64;
                while let Some(chunk) = tokio::time::timeout(Duration::from_secs(30), stream.next())
                    .await
                    .map_err(|_| ClientError::Network(format!("Timed out reading {}", spec.local_name)))?
                {
                    let chunk = chunk
                        .map_err(|e| ClientError::Network(format!("Stream error for {}: {e}", spec.local_name)))?;
                    written += chunk.len() as u64;
                    if written > spec.size {
                        let _ = std::fs::remove_file(&part);
                        return Err(ClientError::Internal(format!("Unexpected size for {}", spec.local_name)));
                    }
                    hasher.update(&chunk);
                    out.write_all(&chunk)
                        .map_err(|e| ClientError::Internal(format!("write failed: {e}")))?;
                }
                let digest = format!("{:x}", hasher.finalize());
                if written != spec.size || digest != spec.sha256 {
                    let _ = std::fs::remove_file(&part);
                    return Err(ClientError::Internal(format!(
                        "Checksum verification failed for {}",
                        spec.local_name
                    )));
                }
                out.sync_all()
                    .map_err(|e| ClientError::Internal(format!("sync failed: {e}")))?;
                drop(out);
                std::fs::rename(&part, &gz_path)
                    .map_err(|e| ClientError::Internal(format!("rename failed: {e}")))?;
            }

            let unpacked_path = dir.join(spec.unpacked_name);
            let gz_clone = gz_path.clone();
            tokio::task::spawn_blocking(move || gunzip_file(&gz_clone, &unpacked_path))
                .await
                .map_err(|e| ClientError::Internal(format!("unpack task failed: {e}")))??;
        }

        std::fs::write(dir.join("verified"), marker_text())
            .map_err(|e| ClientError::Internal(format!("write marker failed: {e}")))?;
        Ok(status(&root))
    })
    .await
}

pub fn remove(models_dir: &Path) -> Result<()> {
    let dir = model_dir(models_dir);
    {
        let mut guard = crate::lock(cached_models());
        if guard.as_ref().is_some_and(|(p, _)| *p == dir) {
            *guard = None;
        }
    }
    if dir.exists() {
        std::fs::remove_dir_all(&dir)
            .map_err(|e| ClientError::Internal(format!("remove tinyasr failed: {e}")))?;
    }
    Ok(())
}

pub async fn transcribe_pcm16_le(
    models_dir: &Path,
    pcm_i16_le: Vec<u8>,
    glossary: Vec<String>,
) -> Result<String> {
    let root = models_dir.to_owned();
    if !status(&root).installed {
        return Err(ClientError::InvalidArgument(
            "TinyASR Vietnamese isn't downloaded yet. Download it in Settings -> Prompt & Voice."
                .into(),
        ));
    }
    let samples = pcm16_le_to_f32(&pcm_i16_le);
    if samples.len() < 3_200 || samples.iter().all(|s| s.abs() < 0.0001) {
        return Ok(String::new());
    }
    crate::runtime::run(async move {
        tokio::task::spawn_blocking(move || {
            let dir = model_dir(&root);
            let models = load_cached_models(&dir)?;
            let mut tr = tinyasr::Transcription::new(&models, LANG_CODE, tinyasr::DEFAULT_BEAM)
                .map_err(|e| ClientError::Internal(format!("TinyASR start failed: {e}")))?;
            let cleaned = sanitize_glossary(&glossary);
            if !cleaned.is_empty() {
                let refs: Vec<&str> = cleaned.iter().map(String::as_str).collect();
                tr.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
            }
            for chunk in samples.chunks(CHUNK_SAMPLES) {
                tr.push(chunk);
            }
            tr.finish();
            let words: Vec<tinyasr::Word> = tr.flatten().collect();
            Ok(join_words(&words))
        })
        .await
        .map_err(|e| ClientError::Internal(format!("TinyASR worker failed: {e}")))?
    })
    .await
}

fn load_cached_models(dir: &Path) -> Result<Arc<tinyasr::Models>> {
    {
        let guard = crate::lock(cached_models());
        if let Some((path, models)) = guard.as_ref()
            && path == dir
        {
            return Ok(Arc::clone(models));
        }
    }
    let tzf = dir.join(FILES[0].unpacked_name);
    let vad = dir.join(FILES[1].unpacked_name);
    let mut loaded = tinyasr::Models::load_file(&tzf, &vad)
        .map_err(|e| ClientError::Internal(format!("Could not load TinyASR Vietnamese: {e}")))?;
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4));
    loaded.set_threads(threads);
    let arc = Arc::new(loaded);
    let mut guard = crate::lock(cached_models());
    *guard = Some((dir.to_owned(), Arc::clone(&arc)));
    Ok(arc)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| ClientError::Internal(format!("open failed: {e}")))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| ClientError::Internal(format!("read failed: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn gunzip_file(gz_path: &Path, out_path: &Path) -> Result<()> {
    let parent = out_path
        .parent()
        .ok_or_else(|| ClientError::Internal("tinyasr unpacked path has no parent".into()))?;
    let part = parent.join(format!(
        "{}.part",
        out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tinyasr")
    ));
    let res = (|| -> Result<()> {
        let src = std::fs::File::open(gz_path)
            .map_err(|e| ClientError::Internal(format!("open gz failed: {e}")))?;
        let mut decoder = GzDecoder::new(src);
        let mut dst = std::fs::File::create(&part)
            .map_err(|e| ClientError::Internal(format!("create unpacked failed: {e}")))?;
        let mut buf = [0u8; 64 * 1024];
        let mut written = 0u64;
        loop {
            let n = decoder
                .read(&mut buf)
                .map_err(|e| ClientError::Internal(format!("gunzip failed: {e}")))?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])
                .map_err(|e| ClientError::Internal(format!("write unpacked failed: {e}")))?;
            written += n as u64;
        }
        if written == 0 {
            return Err(ClientError::Internal("gunzipped TinyASR file is empty".into()));
        }
        dst.sync_all()
            .map_err(|e| ClientError::Internal(format!("sync unpacked failed: {e}")))?;
        drop(dst);
        std::fs::rename(&part, out_path)
            .map_err(|e| ClientError::Internal(format!("rename unpacked failed: {e}")))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    res
}

fn pcm16_le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(sample as f32 / 32768.0);
    }
    out
}

fn sanitize_glossary(items: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in items {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.chars().count() > MAX_GLOSSARY_CHARS {
            continue;
        }
        if seen.insert(trimmed.to_lowercase()) {
            out.push(trimmed.to_owned());
            if out.len() >= MAX_GLOSSARY_ITEMS {
                break;
            }
        }
    }
    out
}

fn join_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_missing_reports_uninstalled_and_exact_size() {
        let tmp = tempfile::tempdir().unwrap();
        let st = status(tmp.path());
        assert_eq!(st.model_id, "tinyasr-vi");
        assert!(!st.installed);
        assert_eq!(st.size_bytes, TOTAL_SIZE);
    }

    #[test]
    fn pcm16_le_converts_cleanly_and_drops_trailing_odd_byte() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0i16.to_le_bytes());
        bytes.extend_from_slice(&16384i16.to_le_bytes());
        bytes.extend_from_slice(&(-32768i16).to_le_bytes());
        bytes.push(0xFF);
        let out = pcm16_le_to_f32(&bytes);
        assert_eq!(out, vec![0.0, 0.5, -1.0]);
    }

    #[test]
    fn join_words_formats_spaces_and_punctuation() {
        let words = vec![
            tinyasr::Word {
                text: "Sửa".into(),
                start: 0.0,
                end: 0.2,
                join: false,
            },
            tinyasr::Word {
                text: "lỗi".into(),
                start: 0.2,
                end: 0.4,
                join: false,
            },
            tinyasr::Word {
                text: ".".into(),
                start: 0.4,
                end: 0.45,
                join: true,
            },
        ];
        assert_eq!(join_words(&words), "Sửa lỗi.");
    }
}
