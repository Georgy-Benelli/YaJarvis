//! Проверяем только локальный хвост слова, не читаем микрофон и не пишем звук на диск.
use jarvis_dsp::{Wake, oww::Oww};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_millis(1200);
const TAIL: usize = 16000 * 13 / 10;
const MIN: usize = 16000 / 4;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Name {
    Jarvis,
    Alice,
    Yandex,
}

pub(super) fn required(check: bool, source: &str, phrase: &str) -> Option<Name> {
    if !check {
        return None;
    }
    match source {
        "алиса" => Some(Name::Alice),
        "яндекс" => Some(Name::Yandex),
        "слово" if phrase.trim().to_lowercase() == "джарвис" => Some(Name::Jarvis),
        _ => None, // ручная кнопка, плагины и чужие обученные слова
    }
}

pub(super) fn prefix(pcm: &[i16], verified: bool) -> &[i16] {
    if verified {
        &pcm[pcm.len().saturating_sub(16000 / 4)..]
    } else {
        pcm
    }
}

type Verdict = Result<f32, &'static str>;

pub(super) struct Check {
    start: Instant,
    result: std::sync::mpsc::Receiver<Verdict>,
}

impl Check {
    pub(super) fn start(name: Name, data: &Path, clip: &[i16]) -> Self {
        let start = Instant::now();
        let data = data.to_owned();
        let tail = clip[clip.len().saturating_sub(TAIL)..].to_vec();
        let (tx, result) = std::sync::mpsc::sync_channel(1);
        // Ошибка запуска или паника закрывает канал. Разрешение только по явному успеху.
        let _ = std::thread::Builder::new()
            .name("local-name".into())
            .stack_size(512 * 1024)
            .spawn(move || {
                let v = verify(name, &data, &tail);
                let _ = tx.send(v);
            });
        Self { start, result }
    }

    pub(super) fn finish(self) -> Verdict {
        self.result
            .recv_timeout(LIMIT.saturating_sub(self.start.elapsed()))
            .map_err(|_| "timeout_or_worker")?
    }
}

fn verify(name: Name, data: &Path, tail: &[i16]) -> Verdict {
    if tail.len() < MIN || !tail.iter().any(|x| x.unsigned_abs() > 8) {
        return Err("no_signal");
    }
    match name {
        Name::Jarvis => jarvis(tail),
        Name::Alice => native(data, "alisa", "алиса", tail),
        Name::Yandex => native(data, "yandex", "яндекс", tail),
    }
}

// Основной детектор использует JKWS. Здесь — независимая сеть openWakeWord.
// Нули прогревают контекст и завершают окно, не ждём следующих слов из комнаты.
fn jarvis(tail: &[i16]) -> Verdict {
    let mut model = Oww::load(
        include_bytes!("../../../models/oww.bin"),
        include_bytes!("../../../models/wake_oww.bin"),
        Box::new(|| 6),
    )
    .map_err(|_| "model")?;
    let mut buf = vec![0i16; 1280 * 40];
    let end = 1280 * 32;
    buf[end - tail.len()..end].copy_from_slice(tail);
    let mut peak = 0.0_f32;
    for (i, chunk) in buf.chunks_exact(1280).enumerate() {
        model.feed(chunk);
        if i >= 28 {
            peak = peak.max(model.last_prob());
        }
    }
    if peak >= 0.50 {
        Ok(peak)
    } else {
        Err("not_jarvis")
    }
}

// Для штатных имён повторяем распознавание только основного канала с чистым
// контекстом, без предыдущих фраз и второго усиленного канала.
fn native(data: &Path, key: &str, word: &str, tail: &[i16]) -> Verdict {
    let model = crate::cmdspot::activation_model_dir_for(key).ok_or("model")?;
    let mut child = Command::new(data.join("spotcmd"))
        .arg(model)
        .env_remove("JARVIS_SPOT_CH3")
        .env(
            "LD_LIBRARY_PATH",
            crate::cmdspot::runtime_ld_library_path(
                std::env::var("LD_LIBRARY_PATH").ok().as_deref(),
            ),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "spawn")?;
    let start = Instant::now();
    let tail = &tail[tail.len().saturating_sub(16000)..];
    let mut buf = vec![0u8; 1600];
    for s in tail {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf.resize(buf.len() + 4800, 0);
    let mut stdin = child.stdin.take().expect("piped stdin");
    let writer = std::thread::Builder::new()
        .name("name-pcm".into())
        .spawn(move || stdin.write_all(&buf));
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if writer.is_ok() && start.elapsed() < Duration::from_millis(1050) => {
                std::thread::sleep(Duration::from_millis(3))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("spotter_timeout");
            }
        }
    }
    if !matches!(writer.map(|h| h.join()), Ok(Ok(Ok(())))) {
        return Err("pipe");
    }
    let out = child.wait_with_output().map_err(|_| "spotter_io")?;
    if !out.status.success() {
        return Err("spotter_failed");
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(crate::cmdspot::parse_hit_line)
        .filter(|(p, _)| matches_name(p, word, key))
        .map(|(_, score)| score.unwrap_or(0.0))
        .next()
        .ok_or("not_named")
}

fn matches_name(p: &str, word: &str, key: &str) -> bool {
    p.to_lowercase()
        .split_whitespace()
        .any(|s| s == word || s == key || (key == "alisa" && s == "alice"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limit_only_pre_activation_audio_after_verification() {
        let pcm: Vec<i16> = (0..16000).collect();
        assert_eq!(prefix(&pcm, true), &pcm[12000..]);
        assert_eq!(prefix(&pcm, false), &pcm[..]);
        assert_eq!(prefix(&pcm[..120], true), &pcm[..120]);
        assert!(prefix(&[], true).is_empty());
    }
    #[test]
    fn verify_also_firmware_names_but_not_button_or_disabled() {
        assert_eq!(required(true, "слово", "Джарвис"), Some(Name::Jarvis));
        assert_eq!(required(true, "алиса", "Алиса"), Some(Name::Alice));
        assert_eq!(required(true, "яндекс", "Яндекс"), Some(Name::Yandex));
        assert_eq!(required(false, "слово", "Джарвис"), None);
        assert_eq!(required(true, "кнопка", "Джарвис"), None);
    }
    #[test]
    fn reject_empty_audio_missing_worker_and_missing_model() {
        let path = Path::new("/no-such-data");
        assert!(Check::start(Name::Jarvis, path, &[]).finish().is_err());
        assert!(
            Check::start(Name::Alice, path, &[0; 16000])
                .finish()
                .is_err()
        );
        assert!(
            Check::start(Name::Alice, path, &[128; 16000])
                .finish()
                .is_err()
        );
        let (tx, result) = std::sync::mpsc::channel();
        drop(tx);
        assert!(
            Check {
                start: Instant::now(),
                result
            }
            .finish()
            .is_err()
        );
        let (_tx, result) = std::sync::mpsc::channel();
        assert!(
            Check {
                start: Instant::now() - LIMIT,
                result
            }
            .finish()
            .is_err()
        );
    }
    #[test]
    fn reject_empty_or_ambiguous_spotter_output() {
        for p in ["", "SIL", "<speech_started>", "яндекс", "алисам", "алис"] {
            assert!(!matches_name(p, "алиса", "alisa"));
        }
        assert!(matches_name("Алиса", "алиса", "alisa"));
    }
}
