//! gfs-viz: live and replay view of Gradient-Free Surgery runs.
//!
//!   gfs-viz [--replay] [--max-particles N] PATH...
//!
//! PATH is a .jsonl event file or a folder that is scanned for them (for example the orchestrator's
//! gfs_state/viz.jsonl and the worker events it pulls into gfs_queue/viz/). The app only reads files;
//! it never connects to the network or to Kaggle.

mod feed;
mod state;
mod view;

use feed::{Event, Feed};
use state::State;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(PartialEq, Clone, Copy)]
pub enum Mode {
    Live,
    Replay,
}

pub struct App {
    pub feed: Feed,
    pub events: Vec<Event>,
    pub state: State,
    pub mode: Mode,
    pub replay_t: f64,
    pub applied_upto: f64,
    pub applied_count: usize,
    pub playing: bool,
    pub speed: f64,
    pub max_particles: usize,
    pub last_poll: Instant,
    pub last_frame: Instant,
    pub fps: f32,
    pub paths: Vec<PathBuf>,
}

pub fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

impl App {
    pub fn new(paths: Vec<PathBuf>, replay: bool, max_particles: usize) -> Self {
        let mut app = App {
            feed: Feed::new(paths.clone()),
            events: Vec::new(),
            state: State::new(max_particles),
            mode: if replay { Mode::Replay } else { Mode::Live },
            replay_t: 0.0,
            applied_upto: f64::MIN,
            applied_count: 0,
            playing: false,
            speed: 10.0,
            max_particles,
            last_poll: Instant::now() - Duration::from_secs(10),
            last_frame: Instant::now(),
            fps: 0.0,
            paths,
        };
        app.poll();
        if let Some(first) = app.events.first() {
            app.replay_t = first.t;
        }
        app
    }

    pub fn t_range(&self) -> (f64, f64) {
        match (self.events.first(), self.events.last()) {
            (Some(a), Some(b)) => (a.t, b.t.max(a.t + 1.0)),
            _ => (0.0, 1.0),
        }
    }

    /// Read new events from disk. In live mode they are applied at once.
    pub fn poll(&mut self) {
        let new = self.feed.poll();
        if new.is_empty() {
            return;
        }
        let in_order = self.events.last().map(|l| new[0].t >= l.t).unwrap_or(true);
        self.events.extend(new);
        if !in_order {
            self.events.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
            if self.mode == Mode::Live {
                self.rebuild_until(f64::MAX);
                return;
            }
        }
        if self.mode == Mode::Live {
            self.apply_until(f64::MAX);
        }
    }

    pub fn rebuild_until(&mut self, t: f64) {
        self.state = State::new(self.max_particles);
        self.applied_count = 0;
        self.applied_upto = f64::MIN;
        self.apply_until(t);
    }

    pub fn apply_until(&mut self, t: f64) {
        while self.applied_count < self.events.len() && self.events[self.applied_count].t <= t {
            let e = self.events[self.applied_count].clone();
            self.state.apply(&e);
            self.applied_count += 1;
        }
        self.applied_upto = t;
    }

    pub fn clock(&self) -> f64 {
        match self.mode {
            Mode::Live => unix_now(),
            Mode::Replay => self.replay_t,
        }
    }

    pub fn tick(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        if dt > 0.0 {
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) as f32;
        }
        if self.last_poll.elapsed() > Duration::from_millis(250) {
            self.poll();
            self.last_poll = Instant::now();
        }
        if self.mode == Mode::Replay {
            let (lo, hi) = self.t_range();
            if self.playing {
                self.replay_t = (self.replay_t + dt * self.speed).min(hi);
                if self.replay_t >= hi {
                    self.playing = false;
                }
            }
            self.replay_t = self.replay_t.clamp(lo, hi);
            if self.replay_t < self.applied_upto {
                self.rebuild_until(self.replay_t);
            } else {
                self.apply_until(self.replay_t);
            }
        }
        let c = self.clock();
        self.state.expire(c);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        self.tick();
        view::draw(self, ui);
        ui.ctx().request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let mut paths = Vec::new();
    let mut replay = false;
    let mut max_particles = 20_000usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--replay" => replay = true,
            "--max-particles" => {
                max_particles = args.next().and_then(|x| x.parse().ok()).unwrap_or(max_particles);
            }
            "-h" | "--help" => {
                println!("usage: gfs-viz [--replay] [--max-particles N] PATH...\n  PATH: a .jsonl event file or a folder of them");
                return Ok(());
            }
            _ => paths.push(PathBuf::from(a)),
        }
    }
    if paths.is_empty() {
        paths.push(PathBuf::from("gfs_state"));
        paths.push(PathBuf::from("gfs_queue/viz"));
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 760.0])
            .with_title("Gradient-Free Surgery"),
        ..Default::default()
    };
    eframe::run_native(
        "gfs-viz",
        options,
        Box::new(move |_cc| Ok(Box::new(App::new(paths, replay, max_particles)))),
    )
}
