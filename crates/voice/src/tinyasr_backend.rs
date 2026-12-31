use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::Path;

use crate::Manifest;

const CHUNK_SAMPLES: usize = 16_000;
const MAX_GLOSSARY_ITEMS: usize = 64;
const MAX_GLOSSARY_CHARS: usize = 80;

pub(crate) struct TinyAsrRecognizer {
    models: tinyasr::Models,
    lang: String,
}

impl TinyAsrRecognizer {
    pub(crate) fn load(dir: &Path, manifest: &Manifest) -> Result<Self> {
        let primary = manifest
            .files
            .iter()
            .find(|f| f.role.as_deref() != Some("vad") && f.name.ends_with(".tzf.gz"))
            .context("TinyASR manifest missing primary .tzf.gz file")?;
        let vad_file = manifest
            .files
            .iter()
            .find(|f| f.role.as_deref() == Some("vad"))
            .context("TinyASR manifest missing silero VAD file")?;

        let primary_gz = dir.join(&primary.name);
        let vad_gz = dir.join(&vad_file.name);
        let primary_raw = dir.join(primary.name.trim_end_matches(".gz"));
        let vad_raw = dir.join(vad_file.name.trim_end_matches(".gz"));

        ensure_gunzipped(&primary_gz, &primary_raw)
            .with_context(|| format!("unpacking {}", primary.name))?;
        ensure_gunzipped(&vad_gz, &vad_raw)
            .with_context(|| format!("unpacking {}", vad_file.name))?;

        let mut models = tinyasr::Models::load_file(&primary_raw, &vad_raw)
            .map_err(|e| anyhow::anyhow!("Could not load {}: {e}", manifest.name))?;
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4));
        models.set_threads(threads);

        let lang = if manifest.languages.len() == 1 {
            manifest.languages[0].clone()
        } else {
            crate::spoken(sys_locale::get_locales(), &manifest.languages)
                .into_iter()
                .next()
                .unwrap_or_else(|| manifest.languages[0].clone())
        };

        Ok(Self { models, lang })
    }

    pub(crate) fn transcribe_until(
        &self,
        pcm16k: &[f32],
        glossary: &[String],
        cancel: &transcribe_cpp::CancelToken,
    ) -> Result<String> {
        let mut tr = tinyasr::Transcription::new(&self.models, &self.lang, tinyasr::DEFAULT_BEAM)
            .map_err(|e| anyhow::anyhow!("TinyASR failed to start: {e}"))?;
        let cleaned = sanitize_glossary(glossary);
        if !cleaned.is_empty() {
            let refs: Vec<&str> = cleaned.iter().map(String::as_str).collect();
            tr.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
        }

        for chunk in pcm16k.chunks(CHUNK_SAMPLES) {
            if cancel.is_cancelled() {
                return Ok(String::new());
            }
            tr.push(chunk);
        }
        if cancel.is_cancelled() {
            return Ok(String::new());
        }
        tr.finish();

        let mut words = Vec::new();
        for piece in tr {
            if cancel.is_cancelled() {
                return Ok(String::new());
            }
            words.extend(piece);
        }
        Ok(join_words(&words))
    }
}

pub(crate) fn ensure_gunzipped(gz_path: &Path, out_path: &Path) -> Result<()> {
    let gz_meta = std::fs::metadata(gz_path)
        .with_context(|| format!("missing archive {}", gz_path.display()))?;
    if let Ok(out_meta) = std::fs::metadata(out_path)
        && out_meta.len() > 0
        && let (Ok(gz_mod), Ok(out_mod)) = (gz_meta.modified(), out_meta.modified())
        && out_mod >= gz_mod
    {
        return Ok(());
    }

    let parent = out_path.parent().context("output path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let part = parent.join(format!(
        "{}.part",
        out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tinyasr")
    ));

    let res = (|| -> Result<()> {
        let src = std::fs::File::open(gz_path)?;
        let mut decoder = GzDecoder::new(src);
        let mut dst = std::fs::File::create(&part)?;
        let mut buf = [0u8; 64 * 1024];
        let mut written = 0u64;
        loop {
            let n = decoder.read(&mut buf)?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])?;
            written += n as u64;
        }
        if written == 0 {
            bail!("gunzipped archive is empty");
        }
        dst.sync_all()?;
        drop(dst);
        std::fs::rename(&part, out_path)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    res
}

pub(crate) fn sanitize_glossary(items: &[String]) -> Vec<String> {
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

pub(crate) fn join_words(words: &[tinyasr::Word]) -> String {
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
    fn join_words_respects_join_flag_and_trims() {
        let words = vec![
            tinyasr::Word {
                text: "Xin".into(),
                start: 0.0,
                end: 0.2,
                join: false,
            },
            tinyasr::Word {
                text: "chào".into(),
                start: 0.2,
                end: 0.4,
                join: false,
            },
            tinyasr::Word {
                text: ",".into(),
                start: 0.4,
                end: 0.45,
                join: true,
            },
            tinyasr::Word {
                text: "Zeron".into(),
                start: 0.5,
                end: 0.8,
                join: false,
            },
        ];
        assert_eq!(join_words(&words), "Xin chào, Zeron");
    }

    #[test]
    fn sanitize_glossary_dedupes_trims_and_caps() {
        let input: Vec<String> = std::iter::once("  Zeron  ".into())
            .chain(std::iter::once("zeron".into()))
            .chain(std::iter::once("   ".into()))
            .chain(std::iter::once("x".repeat(MAX_GLOSSARY_CHARS + 1)))
            .chain((0..80).map(|i| format!("term-{i}")))
            .collect();
        let got = sanitize_glossary(&input);
        assert_eq!(got.len(), MAX_GLOSSARY_ITEMS);
        assert_eq!(got[0], "Zeron");
        assert_eq!(got[1], "term-0");
    }

    #[test]
    fn ensure_gunzipped_round_trips_and_skips_when_fresh() {
        let tmp = tempfile::tempdir().unwrap();
        let gz_path = tmp.path().join("sample.tzf.gz");
        let out_path = tmp.path().join("sample.tzf");
        let payload = b"tinyasr-payload-12345";
        {
            let mut f = std::fs::File::create(&gz_path).unwrap();
            // Valid gzip frame via GzEncoder is not enabled? Check flate2 write.
            let mut enc = flate2::write::GzEncoder::new(&mut f, flate2::Compression::fast());
            enc.write_all(payload).unwrap();
            enc.finish().unwrap();
        }
        ensure_gunzipped(&gz_path, &out_path).unwrap();
        assert_eq!(std::fs::read(&out_path).unwrap(), payload);
        // Second call hits fast-path skip cleanly.
        ensure_gunzipped(&gz_path, &out_path).unwrap();
        assert_eq!(std::fs::read(&out_path).unwrap(), payload);
    }
}
