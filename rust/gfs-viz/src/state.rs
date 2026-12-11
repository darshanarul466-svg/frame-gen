//! What the screen shows, built only from events. Applying the same events in the same order
//! always gives the same state, which is what makes replay work.

use crate::feed::Event;
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};

pub const LAYERS: usize = 35;
pub const ROWS: usize = 64;
pub const EXPERTS: usize = 16;

#[derive(Clone, Default)]
pub struct Layer {
    pub top: Vec<(u32, f32)>,     // most active neurons on the probe prompts, strongest first
    pub experts: Vec<f32>,        // router counts per expert (carved layers only)
    pub accepted: u32,            // accepted edits that touched this layer
    pub pending: u32,             // candidates being judged
    pub flash_at: f64,            // last revert involving this layer
    pub carved: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Status {
    Pending,
    Accepted,
    Rejected,
    Reverted,
}

#[derive(Clone)]
pub struct Candidate {
    pub editor: String,
    pub layers: Vec<usize>,
    pub status: Status,
    pub control: bool,
    pub reason: String,
}

#[derive(Clone, Default)]
pub struct Editor {
    pub hypothesis_id: String,
    pub hypothesis: String,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
    pub checks: u32,
    pub best_delta: i64,
    pub submitted: u32,
    pub accepted: u32,
    pub last: String,
    pub active_at: f64,
}

#[derive(Clone)]
pub struct Particle {
    pub editor: String,
    pub layer: usize,
    pub row: usize,
    pub born: f64,
    pub life: f64,
    pub strength: f32,
    pub hue: f32,
}

#[derive(Clone)]
pub struct Score {
    pub t: f64,
    pub set: String,
    pub version: String,
    pub value: f64,
}

#[derive(Default)]
pub struct State {
    pub layers: Vec<Layer>,
    pub editors: BTreeMap<String, Editor>,
    pub candidates: BTreeMap<String, Candidate>,
    pub particles: Vec<Particle>,
    pub scores: Vec<Score>,
    pub versions: Vec<(String, String, String)>, // version, parent, edit
    pub last_good: String,
    pub arm: String,
    pub round: i64,
    pub cost_usd: f64,
    pub log: VecDeque<(f64, String)>,
    pub max_particles: usize,
    pub events_applied: usize,
}

pub fn hue_for(name: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for b in name.bytes() {
        h = (h ^ b as u32).wrapping_mul(16777619);
    }
    (h % 360) as f32 / 360.0
}

fn layer_of(v: &Value) -> Option<usize> {
    v.get("layer").and_then(|x| x.as_u64()).map(|x| x as usize).filter(|&l| l < LAYERS)
}

impl State {
    pub fn new(max_particles: usize) -> Self {
        let mut s = State { max_particles, last_good: "v0".into(), ..Default::default() };
        s.layers = vec![Layer::default(); LAYERS];
        s
    }

    fn note(&mut self, t: f64, msg: String) {
        self.log.push_front((t, msg));
        self.log.truncate(300);
    }

    pub fn row_for(&self, layer: usize, neuron: u32) -> usize {
        self.layers[layer]
            .top
            .iter()
            .position(|(n, _)| *n == neuron)
            .unwrap_or(neuron as usize % ROWS)
    }

    pub fn apply(&mut self, e: &Event) {
        self.events_applied += 1;
        let t = e.t;
        match e.kind.as_str() {
            "probe" => {
                if let Some(Value::Array(ls)) = e.v.get("layers") {
                    for l in ls {
                        let Some(i) = layer_of(l) else { continue };
                        let mut top: Vec<(u32, f32)> = l
                            .get("top")
                            .and_then(|x| x.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|p| {
                                        let p = p.as_array()?;
                                        Some((p.first()?.as_u64()? as u32, p.get(1)?.as_f64()? as f32))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        top.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                        top.truncate(ROWS);
                        self.layers[i].top = top;
                    }
                }
                if let Some(Value::Array(xs)) = e.v.get("experts") {
                    for x in xs {
                        let Some(i) = layer_of(x) else { continue };
                        let counts: Vec<f32> = x
                            .get("counts")
                            .and_then(|c| c.as_array())
                            .map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect())
                            .unwrap_or_default();
                        self.layers[i].experts = counts;
                        self.layers[i].carved = true;
                    }
                }
                if let Some(Value::Array(c)) = e.v.get("carved") {
                    for x in c {
                        if let Some(i) = x.as_u64().map(|i| i as usize).filter(|&i| i < LAYERS) {
                            self.layers[i].carved = true;
                        }
                    }
                }
                let a = e.str("arm");
                if !a.is_empty() {
                    self.arm = a;
                }
            }
            "round" => {
                self.round = e.num("round").unwrap_or(self.round as f64) as i64;
                // cost_usd is the cumulative spend for the run so far, not a per-round amount
                if let Some(c) = e.num("cost_usd") {
                    self.cost_usd = self.cost_usd.max(c);
                }
                let a = e.str("arm");
                if !a.is_empty() {
                    self.arm = a;
                }
                let msg = format!("round {} {}", self.round, e.str("status"));
                self.note(t, msg);
            }
            "assign" => {
                let id = e.str("editor");
                let ed = self.editors.entry(id.clone()).or_default();
                ed.hypothesis_id = e.str("hypothesis_id");
                ed.hypothesis = e.str("hypothesis");
                ed.layer = layer_of(&e.v);
                ed.expert = e.num("expert").map(|x| x as usize);
                ed.active_at = t;
                ed.last = "assigned".into();
                let at = match (ed.layer, ed.expert) {
                    (Some(l), Some(x)) => format!("layer {} expert {}", l, x),
                    (Some(l), None) => format!("layer {}", l),
                    _ => "no layer yet".to_string(),
                };
                let msg = format!("{} gets {} at {}", id, ed.hypothesis_id, at);
                self.note(t, msg);
            }
            "practice" => {
                let id = e.str("editor");
                let d = e.num("delta").unwrap_or(0.0) as i64;
                let ed = self.editors.entry(id.clone()).or_default();
                ed.checks += 1;
                ed.best_delta = if ed.checks == 1 { d } else { ed.best_delta.max(d) };
                ed.active_at = t;
                ed.last = format!("practice {:+} (check batch {})", d, e.str("check"));
                if let Some(l) = ed.layer {
                    let hue = hue_for(&id);
                    for k in 0..12 {
                        self.particles.push(Particle {
                            editor: id.clone(), layer: l, row: (k * 5) % ROWS, born: t, life: 1.2,
                            strength: 0.3, hue,
                        });
                    }
                }
            }
            "submit" => {
                let id = e.str("editor");
                let ed = self.editors.entry(id.clone()).or_default();
                ed.submitted += 1;
                ed.last = "submitted".into();
                ed.active_at = t;
            }
            "edit" => {
                let cid = e.str("candidate");
                let editor = e.str("editor");
                let control = e.boolean("control");
                let hue = if control { 0.0 } else { hue_for(&editor) };
                let mut layers = Vec::new();
                let mut spawn = Vec::new();
                if let Some(Value::Array(ts)) = e.v.get("tensors") {
                    for tv in ts {
                        let Some(l) = layer_of(tv) else { continue };
                        layers.push(l);
                        let rel = tv.get("rel").and_then(|x| x.as_f64()).unwrap_or(0.01) as f32;
                        let n = ((rel * 4000.0) as usize).clamp(20, 300);
                        let tops: Vec<u32> = tv
                            .get("top")
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|p| p.as_array()?.first()?.as_u64()).map(|x| x as u32).collect())
                            .unwrap_or_default();
                        for k in 0..n {
                            let row = if tops.is_empty() { k % ROWS } else { self.row_for(l, tops[k % tops.len()]) };
                            spawn.push(Particle {
                                editor: editor.clone(), layer: l, row, born: t + (k as f64) * 0.004,
                                life: 1.6, strength: (rel * 20.0).clamp(0.2, 1.0), hue,
                            });
                        }
                    }
                }
                layers.sort();
                layers.dedup();
                for &l in &layers {
                    self.layers[l].pending += 1;
                }
                self.particles.extend(spawn);
                self.candidates.insert(
                    cid.clone(),
                    Candidate { editor: editor.clone(), layers, status: Status::Pending, control, reason: String::new() },
                );
                let msg = format!("{} candidate {} from {}", if control { "control" } else { "agent" }, cid, editor);
                self.note(t, msg);
            }
            "judge" => {
                let cid = e.str("candidate");
                // a random control is never accepted; the judge reports whether it would have been
                let accepted = e.boolean("accepted") || e.boolean("would_accept");
                let reason = e.str("reason");
                let mut touched = Vec::new();
                let mut ed_name = String::new();
                let mut was_control = false;
                if let Some(c) = self.candidates.get_mut(&cid) {
                    if c.status == Status::Pending {
                        touched = c.layers.clone();
                    }
                    c.status = if accepted { Status::Accepted } else { Status::Rejected };
                    c.reason = reason.clone();
                    ed_name = c.editor.clone();
                    was_control = c.control;
                }
                for &l in &touched {
                    let ly = &mut self.layers[l];
                    ly.pending = ly.pending.saturating_sub(1);
                    if accepted && !was_control {
                        ly.accepted += 1;
                    }
                }
                if !was_control {
                    if let Some(ed) = self.editors.get_mut(&ed_name) {
                        if accepted {
                            ed.accepted += 1;
                            ed.last = "accepted".into();
                        } else {
                            ed.last = "rejected".into();
                        }
                    }
                }
                let v = e.str("version_after");
                if accepted && !was_control && !v.is_empty() {
                    self.last_good = v;
                }
                let msg = format!(
                    "judge: {} {} ({}){}",
                    cid,
                    match (accepted, was_control) {
                        (true, false) => "accepted",
                        (false, false) => "rejected",
                        (true, true) => "would pass",
                        (false, true) => "would fail",
                    },
                    reason,
                    if was_control { " [control]" } else { "" }
                );
                self.note(t, msg);
            }
            "version" => {
                let v = e.str("version");
                self.versions.push((v.clone(), e.str("parent"), e.str("edit")));
                if !e.boolean("control") {
                    self.last_good = v;
                }
            }
            "revert" => {
                let from = e.str("from");
                let to = e.str("to");
                if let Some(Value::Array(ls)) = e.v.get("layers") {
                    for l in ls {
                        if let Some(i) = l.as_u64().map(|i| i as usize).filter(|&i| i < LAYERS) {
                            self.layers[i].flash_at = t;
                            self.layers[i].accepted = self.layers[i].accepted.saturating_sub(1);
                        }
                    }
                }
                if let Some(Value::Array(ids)) = e.v.get("candidates") {
                    for id in ids.iter().filter_map(|x| x.as_str()) {
                        if let Some(c) = self.candidates.get_mut(id) {
                            c.status = Status::Reverted;
                        }
                    }
                }
                self.last_good = to.clone();
                let msg = format!("REVERT {} -> {}: {}", from, to, e.str("reason"));
                self.note(t, msg);
            }
            "score" => {
                if let Some(value) = e.num("value") {
                    self.scores.push(Score { t, set: e.str("set"), version: e.str("version"), value });
                }
            }
            _ => {}
        }
        if self.particles.len() > self.max_particles {
            let extra = self.particles.len() - self.max_particles;
            self.particles.drain(0..extra);
        }
    }

    /// Drop particles that have finished. `scale` stretches their life in event time (see App::life_scale).
    pub fn expire(&mut self, now: f64, scale: f64) {
        self.particles.retain(|p| now < p.born + p.life * scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::parse_line;

    fn ev(s: &str) -> Event {
        parse_line(s).unwrap()
    }

    #[test]
    fn accept_and_revert_flow() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"probe","arm":"M","layers":[{"layer":20,"top":[[5,2.0],[9,3.0]]}],"experts":[{"layer":20,"counts":[1,2,3]}]}"#));
        assert_eq!(s.layers[20].top[0].0, 9);
        assert!(s.layers[20].carved);
        s.apply(&ev(r#"{"t":2,"kind":"assign","editor":"e1","hypothesis_id":"h1","layer":20,"expert":3}"#));
        s.apply(&ev(r#"{"t":3,"kind":"edit","candidate":"c1","editor":"e1","tensors":[{"layer":20,"rel":0.02,"top":[[9,0.1]]}]}"#));
        assert_eq!(s.layers[20].pending, 1);
        assert!(!s.particles.is_empty());
        s.apply(&ev(r#"{"t":4,"kind":"judge","candidate":"c1","accepted":true,"reason":"selection p=0.03","version_after":"v1"}"#));
        assert_eq!(s.layers[20].pending, 0);
        assert_eq!(s.layers[20].accepted, 1);
        assert_eq!(s.last_good, "v1");
        assert_eq!(s.editors["e1"].accepted, 1);
        s.apply(&ev(r#"{"t":5,"kind":"revert","from":"v1","to":"v0","reason":"merge test","layers":[20]}"#));
        assert_eq!(s.last_good, "v0");
        assert_eq!(s.layers[20].accepted, 0);
        s.expire(100.0, 1.0);
        assert!(s.particles.is_empty());
    }

    #[test]
    fn control_never_moves_last_good() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"edit","candidate":"r1","editor":"random","control":true,"tensors":[{"layer":3}]}"#));
        s.apply(&ev(r#"{"t":2,"kind":"judge","candidate":"r1","accepted":true,"version_after":"v9"}"#));
        assert_eq!(s.last_good, "v0");
        assert_eq!(s.layers[3].accepted, 0);
    }

    #[test]
    fn cost_is_cumulative_not_summed() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"round","round":1,"status":"done","cost_usd":4.2}"#));
        s.apply(&ev(r#"{"t":2,"kind":"round","round":2,"status":"start","cost_usd":4.2}"#));
        s.apply(&ev(r#"{"t":3,"kind":"round","round":2,"status":"done","cost_usd":8.4}"#));
        assert!((s.cost_usd - 8.4).abs() < 1e-9);
    }

    #[test]
    fn control_that_would_pass_is_counted_but_never_moves_last_good() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"edit","candidate":"r1","editor":"random","control":true,"tensors":[{"layer":3}]}"#));
        s.apply(&ev(r#"{"t":2,"kind":"judge","candidate":"r1","accepted":false,"would_accept":true,"control":true,"reason":"passed every test","version_after":"v0"}"#));
        assert_eq!(s.candidates["r1"].status, Status::Accepted);
        assert_eq!(s.last_good, "v0");
        assert!(s.log.iter().any(|(_, m)| m.contains("would pass")));
    }
}
