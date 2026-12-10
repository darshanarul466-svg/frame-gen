//! Reads event files (JSON lines). Each path can be a file or a folder; folders are scanned for
//! new *.jsonl files. Only complete lines are read, so a file that is still being written is safe.

use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Event {
    pub t: f64,
    pub kind: String,
    pub v: Value,
}

impl Event {
    pub fn str(&self, key: &str) -> String {
        match self.v.get(key) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        }
    }
    pub fn num(&self, key: &str) -> Option<f64> {
        self.v.get(key).and_then(|x| x.as_f64())
    }
    pub fn boolean(&self, key: &str) -> bool {
        self.v.get(key).and_then(|x| x.as_bool()).unwrap_or(false)
    }
}

pub fn parse_line(line: &str) -> Option<Event> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let v: Value = serde_json::from_str(line).ok()?;
    let kind = v.get("kind")?.as_str()?.to_string();
    let t = v.get("t").and_then(|x| x.as_f64()).unwrap_or(0.0);
    Some(Event { t, kind, v })
}

pub struct Feed {
    roots: Vec<PathBuf>,
    offsets: HashMap<PathBuf, u64>,
    partial: HashMap<PathBuf, String>,
    pub bad_lines: usize,
}

impl Feed {
    pub fn new(roots: Vec<PathBuf>) -> Self {
        Feed { roots, offsets: HashMap::new(), partial: HashMap::new(), bad_lines: 0 }
    }

    fn files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for r in &self.roots {
            collect(r, &mut out, 0);
        }
        out.sort();
        out
    }

    /// New events since the last call, sorted by time.
    pub fn poll(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        for f in self.files() {
            let off = *self.offsets.get(&f).unwrap_or(&0);
            let Ok(mut file) = File::open(&f) else { continue };
            let len = file.metadata().map(|m| m.len()).unwrap_or(0);
            if len < off {
                // file was replaced or truncated: read it again from the start
                self.offsets.insert(f.clone(), 0);
                self.partial.remove(&f);
                continue;
            }
            if len == off || file.seek(SeekFrom::Start(off)).is_err() {
                continue;
            }
            let mut buf = Vec::new();
            if file.take(8 * 1024 * 1024).read_to_end(&mut buf).is_err() {
                continue;
            }
            self.offsets.insert(f.clone(), off + buf.len() as u64);
            let mut text = self.partial.remove(&f).unwrap_or_default();
            text.push_str(&String::from_utf8_lossy(&buf));
            let complete = text.ends_with('\n');
            let mut lines: Vec<&str> = text.split('\n').collect();
            let rest = if complete { String::new() } else { lines.pop().unwrap_or("").to_string() };
            for l in lines {
                if l.trim().is_empty() {
                    continue;
                }
                match parse_line(l) {
                    Some(e) => events.push(e),
                    None => self.bad_lines += 1,
                }
            }
            if !rest.is_empty() {
                self.partial.insert(f, rest);
            }
        }
        events.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        events
    }
}

fn collect(p: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if p.is_file() {
        out.push(p.to_path_buf());
    } else if p.is_dir() && depth < 4 {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let q = e.path();
                if q.is_dir() {
                    collect(&q, out, depth + 1);
                } else if q.extension().map(|x| x == "jsonl").unwrap_or(false) {
                    out.push(q);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_skips_bad_lines() {
        assert!(parse_line(r#"{"t": 1.5, "kind": "judge", "accepted": true}"#).is_some());
        assert!(parse_line("not json").is_none());
        assert!(parse_line(r#"{"t": 1}"#).is_none());
    }

    #[test]
    fn tails_only_complete_lines() {
        let dir = std::env::temp_dir().join(format!("gfs_viz_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.jsonl");
        std::fs::write(&f, "{\"t\":1,\"kind\":\"round\"}\n{\"t\":2,\"ki").unwrap();
        let mut feed = Feed::new(vec![dir.clone()]);
        assert_eq!(feed.poll().len(), 1);
        use std::io::Write;
        let mut h = std::fs::OpenOptions::new().append(true).open(&f).unwrap();
        h.write_all(b"nd\":\"round\"}\n").unwrap();
        let ev = feed.poll();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].t, 2.0);
        std::fs::remove_dir_all(&dir).ok();
    }
}
