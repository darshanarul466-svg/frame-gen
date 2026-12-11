//! Drawing. The network is a web of thin lines between the layer columns, drawn as one additive mesh,
//! so lines that cross add up from deep orange to yellow, the way light does. Everything that moves is
//! eased over real time (not jumped), and every big mesh is reused from frame to frame, so a UHD 630
//! and an i3 stay smooth.

use crate::state::{hue_for, Status, EXPERTS, LAYERS, ROWS};
use crate::{App, Mode};
use eframe::egui::{self, epaint::Vertex, Align2, Color32, FontId, Mesh, Pos2, Rect, Shape, Stroke, Vec2};
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

const WHITE_UV: Pos2 = egui::epaint::WHITE_UV;
const NAVY: Color32 = Color32::from_rgb(9, 14, 34);
const NODE_FILL: Color32 = Color32::from_rgb(232, 228, 214);
const INK: Color32 = Color32::from_rgb(150, 170, 215);
const AMBER: (f32, f32, f32) = (1.0, 0.72, 0.18);
const GREEN: (f32, f32, f32) = (0.32, 0.95, 0.55);
const RED: (f32, f32, f32) = (1.0, 0.25, 0.22);

/// One line of the web, between two neurons (by rank) of neighbouring layers.
#[derive(Clone, Copy)]
struct Conn {
    l: u8,
    d: u8,
    a: u8,
    b: u8,
    v: f32, // a fixed random 0..1, so some strands run warmer or brighter than others
}

#[derive(Default, Clone, Copy)]
struct EdAnim {
    busy: f32,
    seen: f32,
}

/// Everything the view eases from frame to frame. It never changes the run's state.
pub struct Anim {
    start: Instant,
    last: Instant,
    time: f32,
    dt: f32,
    conns: Vec<Conn>,
    slot: [u8; ROWS], // where on the column the neuron of each rank sits
    act: Vec<f32>,    // eased activation per (layer, rank), 0..1
    flare: Vec<f32>,  // eased "an edit just landed here" per (layer, rank)
    node: Vec<Pos2>,  // node positions this frame
    pend: [f32; LAYERS],
    acc: [f32; LAYERS],
    flash: [f32; LAYERS],
    eds: BTreeMap<String, EdAnim>,
    ed_pos: Vec<Pos2>,
    layer_labels: Vec<String>,
    bg: Arc<Mesh>,
    web: Arc<Mesh>,
    fx: Arc<Mesh>,
    lines_drawn: usize,
}

fn hash(a: u32, b: u32, c: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

impl Anim {
    pub fn new(max_lines: usize) -> Self {
        // spread the ranks along the column, so the strongest neurons are not all bunched at the top
        let mut order: Vec<usize> = (0..ROWS).collect();
        order.sort_by(|&x, &y| {
            let fx = (x as f32 * 0.618_034).fract();
            let fy = (y as f32 * 0.618_034).fract();
            fx.partial_cmp(&fy).unwrap()
        });
        let mut slot = [0u8; ROWS];
        let mut rank_at = [0u8; ROWS];
        for (s, &r) in order.iter().enumerate() {
            slot[r] = s as u8;
            rank_at[s] = r as u8;
        }
        // each neuron fans out to `m` neurons one, two or three layers on, spread up and down the
        // column, so long lines cross over the columns between them like a woven web
        let pairs = (LAYERS - 1) * ROWS;
        let m = (max_lines / pairs).clamp(2, 16);
        let mut conns = Vec::with_capacity(pairs * m);
        for l in 0..LAYERS - 1 {
            for s in 0..ROWS {
                for k in 0..m {
                    let d = 1 + (k % 3).min(LAYERS - 2 - l);
                    let span = 12.0 + 10.0 * d as f32;
                    let u = (k as f32 + 0.5) / m as f32 - 0.5;
                    let jit = (hash(l as u32, s as u32, k as u32) - 0.5) * 2.0 * span / m as f32;
                    let mut t = s as f32 + u * 2.0 * span + jit;
                    if t < 0.0 {
                        t = -t;
                    }
                    if t > (ROWS - 1) as f32 {
                        t = 2.0 * (ROWS - 1) as f32 - t;
                    }
                    let t = (t.round() as usize).min(ROWS - 1);
                    conns.push(Conn { l: l as u8, d: d as u8, a: rank_at[s], b: rank_at[t], v: hash(s as u32, l as u32, 99 + k as u32) });
                }
            }
        }
        Anim {
            start: Instant::now(),
            last: Instant::now(),
            time: 0.0,
            dt: 0.016,
            conns,
            slot,
            act: vec![0.0; LAYERS * ROWS],
            flare: vec![0.0; LAYERS * ROWS],
            node: vec![Pos2::ZERO; LAYERS * ROWS],
            pend: [0.0; LAYERS],
            acc: [0.0; LAYERS],
            flash: [0.0; LAYERS],
            eds: BTreeMap::new(),
            ed_pos: Vec::new(),
            layer_labels: (0..LAYERS).map(|l| l.to_string()).collect(),
            bg: Arc::new(Mesh::default()),
            web: Arc::new(Mesh::default()),
            fx: Arc::new(Mesh::default()),
            lines_drawn: 0,
        }
    }

    pub fn lines(&self) -> usize {
        self.lines_drawn
    }
}

/// Exponential easing toward a target, the same speed at any frame rate.
fn ease(v: &mut f32, target: f32, rate: f32, dt: f32) {
    *v += (target - *v) * (1.0 - (-rate * dt).exp());
}

fn hsv(h: f32, s: f32, v: f32, a: f32) -> Color32 {
    Color32::from(egui::ecolor::Hsva::new(h, s, v, a))
}

/// A colour that adds light instead of covering what is under it (premultiplied with alpha 0).
fn add(r: f32, g: f32, b: f32, k: f32) -> Color32 {
    let c = |x: f32| (x * k * 255.0).clamp(0.0, 255.0) as u8;
    Color32::from_rgba_premultiplied(c(r), c(g), c(b), 0)
}

fn add_hue(h: f32, k: f32) -> Color32 {
    let c = egui::ecolor::Rgba::from(hsv(h, 0.75, 1.0, 1.0));
    add(c.r(), c.g(), c.b(), k)
}

fn tint(rgb: (f32, f32, f32), a: f32) -> Color32 {
    let a = a.clamp(0.0, 1.0);
    Color32::from_rgba_premultiplied((rgb.0 * a * 255.0) as u8, (rgb.1 * a * 255.0) as u8, (rgb.2 * a * 255.0) as u8, (a * 255.0) as u8)
}

fn vtx(m: &mut Mesh, pos: Pos2, color: Color32) -> u32 {
    let i = m.vertices.len() as u32;
    m.vertices.push(Vertex { pos, uv: WHITE_UV, color });
    i
}

/// A soft line: bright along the middle, fading to nothing at the edges (anti-aliased for free).
fn soft_line(m: &mut Mesh, a: Pos2, b: Pos2, half: f32, ca: Color32, cb: Color32) {
    let d = b - a;
    let len = d.length();
    if len < 0.01 {
        return;
    }
    let n = Vec2::new(-d.y, d.x) * (half / len);
    let z = Color32::TRANSPARENT;
    let i = vtx(m, a - n, z);
    vtx(m, a, ca);
    vtx(m, a + n, z);
    vtx(m, b - n, z);
    vtx(m, b, cb);
    vtx(m, b + n, z);
    m.indices.extend_from_slice(&[i, i + 1, i + 4, i, i + 4, i + 3, i + 1, i + 2, i + 5, i + 1, i + 5, i + 4]);
}

/// A round glow: bright centre, fading out to the rim.
fn glow(m: &mut Mesh, c: Pos2, r: f32, col: Color32) {
    const N: u32 = 14;
    let i = vtx(m, c, col);
    for k in 0..N {
        let a = k as f32 / N as f32 * TAU;
        vtx(m, c + Vec2::new(a.cos(), a.sin()) * r, Color32::TRANSPARENT);
    }
    for k in 0..N {
        m.indices.extend_from_slice(&[i, i + 1 + k, i + 1 + (k + 1) % N]);
    }
}

fn quad_bezier(a: Pos2, c: Pos2, b: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    Pos2::new(u * u * a.x + 2.0 * u * t * c.x + t * t * b.x, u * u * a.y + 2.0 * u * t * c.y + t * t * b.y)
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ease_in_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
    }
}

struct Layout {
    r: Rect,
}

impl Layout {
    fn at(&self, x: f32, y: f32) -> Pos2 {
        Pos2::new(self.r.left() + x * self.r.width(), self.r.top() + y * self.r.height())
    }
    fn opus(&self) -> Pos2 {
        self.at(0.5, 0.065)
    }
    fn editor(&self, i: usize, n: usize) -> Pos2 {
        if n <= 1 {
            return self.at(0.5, 0.165);
        }
        let u = 2.0 * i as f32 / (n - 1) as f32 - 1.0;
        let spread = if n <= 4 { 0.22 } else { 0.38 };
        self.at(0.5 + u * spread, 0.125 + 0.045 * (1.0 - u * u))
    }
    fn col_x(&self, layer: usize) -> f32 {
        0.03 + 0.94 * layer as f32 / (LAYERS - 1) as f32
    }
    fn col_dx(&self) -> f32 {
        self.r.width() * 0.94 / (LAYERS - 1) as f32
    }
    fn web_top(&self) -> f32 {
        0.30
    }
    fn web_bottom(&self) -> f32 {
        0.855
    }
    fn header(&self, layer: usize) -> Pos2 {
        self.at(self.col_x(layer), 0.265)
    }
    fn slot_pos(&self, layer: usize, slot: usize) -> Pos2 {
        let y = self.web_top() + (self.web_bottom() - self.web_top()) * slot as f32 / (ROWS - 1) as f32;
        self.at(self.col_x(layer), y)
    }
    fn expert_box(&self, layer: usize, e: usize) -> Rect {
        let w = (self.col_dx() * 0.8).min(30.0);
        let cell = w / 4.0;
        let c = self.at(self.col_x(layer), 0.885);
        let x = c.x - w / 2.0 + (e % 4) as f32 * cell;
        let y = c.y + (e / 4) as f32 * cell;
        Rect::from_min_size(Pos2::new(x, y), Vec2::splat(cell * 0.82))
    }
}

/// Apply the dark navy look to the panels and widgets once, at start.
pub fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::from_rgb(10, 15, 34);
    v.window_fill = Color32::from_rgb(12, 18, 40);
    v.extreme_bg_color = Color32::from_rgb(6, 9, 22);
    v.faint_bg_color = Color32::from_rgb(16, 23, 50);
    v.selection.bg_fill = Color32::from_rgb(170, 95, 20);
    v.selection.stroke = Stroke::new(1.0, Color32::from_rgb(255, 200, 110));
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(30, 42, 80));
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(185, 195, 222));
    v.widgets.inactive.bg_fill = Color32::from_rgb(22, 32, 66);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(22, 32, 66);
    v.widgets.hovered.bg_fill = Color32::from_rgb(36, 50, 96);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(36, 50, 96);
    v.widgets.active.bg_fill = Color32::from_rgb(190, 110, 25);
    ctx.set_visuals(v);
}

pub fn draw(app: &mut App, root: &mut egui::Ui) {
    let clock = app.clock();
    {
        let a = &mut app.anim;
        let now = Instant::now();
        a.dt = now.duration_since(a.last).as_secs_f32().clamp(0.0, 0.1);
        a.last = now;
        a.time = now.duration_since(a.start).as_secs_f32();
    }

    egui::Panel::bottom("controls").show(root, |ui| {
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let live = app.mode == Mode::Live;
            if ui.selectable_label(live, "Live").clicked() && !live {
                app.mode = Mode::Live;
                app.rebuild_until(f64::MAX);
            }
            if ui.selectable_label(!live, "Replay").clicked() && live {
                app.mode = Mode::Replay;
                app.replay_t = app.t_range().0;
                app.rebuild_until(app.replay_t);
            }
            if app.mode == Mode::Replay {
                let (lo, hi) = app.t_range();
                if ui.button(if app.playing { "Pause" } else { "Play" }).clicked() {
                    if !app.playing && app.replay_t >= hi {
                        app.replay_t = lo;
                    }
                    app.playing = !app.playing;
                }
                ui.add(egui::Slider::new(&mut app.speed, 0.25..=600.0).logarithmic(true).text("x speed"));
                let w = ui.available_width() - 300.0;
                ui.spacing_mut().slider_width = w.max(120.0);
                ui.add(egui::Slider::new(&mut app.replay_t, lo..=hi).show_value(false));
                ui.label(format!("{:.0} s in", app.replay_t - lo));
            }
            ui.separator();
            ui.weak(format!(
                "{} events · {} lines · {:.0} fps",
                app.events.len(),
                app.anim.lines(),
                app.fps
            ));
            if app.feed.bad_lines > 0 {
                ui.colored_label(Color32::YELLOW, format!("{} unreadable lines", app.feed.bad_lines));
            }
        });
        ui.add_space(2.0);
    });

    egui::Panel::right("panels").default_size(340.0).show(root, |ui| side_panel(ui, app));

    egui::CentralPanel::default().frame(egui::Frame::NONE).show(root, |ui| {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
        network(app, &painter, Layout { r: resp.rect }, clock);
    });
}

fn side_panel(ui: &mut egui::Ui, app: &App) {
    let s = &app.state;
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(format!("ARM {}   ·   ROUND {}", if s.arm.is_empty() { "?" } else { &s.arm }, s.round))
            .size(17.0)
            .strong()
            .color(Color32::from_rgb(255, 196, 110)),
    );
    ui.label(format!("last good {}   ·   spend so far (SDK estimate) ${:.2}", s.last_good, s.cost_usd));
    ui.separator();
    ui.label(egui::RichText::new("Scores (judge only)").strong());
    timeline(ui, app);
    ui.separator();
    ui.label(egui::RichText::new(format!("Opus lead  →  {} Haiku editors", s.editors.len())).strong());
    egui::ScrollArea::vertical().id_salt("eds").max_height(230.0).show(ui, |ui| {
        for (id, e) in &s.editors {
            let col = hsv(hue_for(id), 0.65, 1.0, 1.0);
            let busy = app.anim.eds.get(id).map(|x| x.busy).unwrap_or(0.0);
            ui.horizontal(|ui| {
                let (r, p) = ui.allocate_painter(Vec2::new(12.0, 14.0), egui::Sense::hover());
                let c = r.rect.center();
                p.circle_filled(c, 3.5 + 1.5 * busy, col);
                if busy > 0.05 {
                    p.circle_stroke(c, 5.5, Stroke::new(1.0, col.gamma_multiply(busy)));
                }
                ui.label(egui::RichText::new(id).color(col).strong().monospace());
                let target = match (e.layer, e.expert) {
                    (Some(l), Some(x)) => format!("L{} E{}", l, x),
                    (Some(l), None) => format!("L{}", l),
                    _ => "-".into(),
                };
                ui.label(egui::RichText::new(format!("{} {}", e.hypothesis_id, target)).monospace());
            });
            ui.horizontal(|ui| {
                ui.add_space(18.0);
                ui.weak(format!(
                    "checks {}  best {:+}  sub {}  acc {}  ·  {}",
                    e.checks, e.best_delta, e.submitted, e.accepted, e.last
                ));
            });
        }
    });
    ui.separator();
    ui.label(egui::RichText::new("Versions").strong());
    egui::ScrollArea::vertical().id_salt("vers").max_height(110.0).show(ui, |ui| {
        for (v, p, ed) in s.versions.iter().rev().take(40) {
            if *v == s.last_good {
                ui.colored_label(Color32::from_rgb(110, 230, 150), format!("{} ← {} ({})  ◀ last good", v, p, ed));
            } else {
                ui.label(format!("{} ← {} ({})", v, p, ed));
            }
        }
    });
    ui.separator();
    ui.label(egui::RichText::new("Log").strong());
    let t0 = app.t_range().0;
    egui::ScrollArea::vertical().id_salt("log").show(ui, |ui| {
        for (t, m) in s.log.iter().take(150) {
            let col = if m.starts_with("REVERT") {
                Color32::from_rgb(255, 110, 100)
            } else if m.contains(" accepted") {
                Color32::from_rgb(120, 230, 150)
            } else if m.contains("would pass") {
                Color32::from_rgb(255, 200, 90)
            } else {
                ui.visuals().text_color()
            };
            ui.colored_label(col, format!("{:>6.0}s  {}", t - t0, m));
        }
    });
}

fn network(app: &mut App, painter: &egui::Painter, lay: Layout, clock: f64) {
    let s = &app.state;
    let a = &mut app.anim;
    let (dt, time) = (a.dt, a.time);
    // event-time windows stretch with the replay speed, so a flash lasts the same on screen
    let scale = app.life_scale;

    // ---- ease everything toward what the state says now
    for l in 0..LAYERS {
        let ly = &s.layers[l];
        let maxv = ly.top.iter().map(|x| x.1.abs()).fold(1e-6f32, f32::max);
        for r in 0..ROWS {
            let target = ly.top.get(r).map(|x| x.1.abs() / maxv).unwrap_or(0.0);
            ease(&mut a.act[l * ROWS + r], target, 3.0, dt);
            let f = &mut a.flare[l * ROWS + r];
            *f *= (-2.2 * dt).exp();
        }
        ease(&mut a.pend[l], if ly.pending > 0 { 1.0 } else { 0.0 }, 5.0, dt);
        ease(&mut a.acc[l], (ly.accepted.min(4) as f32) / 4.0, 3.0, dt);
        let flashing = clock - ly.flash_at < 2.5 * scale;
        ease(&mut a.flash[l], if flashing { 1.0 } else { 0.0 }, if flashing { 12.0 } else { 1.5 }, dt);
    }
    for (id, e) in &s.editors {
        let ea = a.eds.entry(id.clone()).or_default();
        let busy = clock - e.active_at < 4.0 * scale;
        ease(&mut ea.busy, if busy { 1.0 } else { 0.0 }, if busy { 8.0 } else { 1.2 }, dt);
        ease(&mut ea.seen, 1.0, 2.5, dt);
    }
    a.eds.retain(|id, _| s.editors.contains_key(id));

    // ---- positions
    for l in 0..LAYERS {
        for r in 0..ROWS {
            a.node[l * ROWS + r] = lay.slot_pos(l, a.slot[r] as usize);
        }
    }
    let n_ed = s.editors.len();
    a.ed_pos.clear();
    for i in 0..n_ed {
        a.ed_pos.push(lay.editor(i, n_ed));
    }
    let opus = lay.opus();

    // ---- background: navy, a little lighter toward the bottom, with faint guide rules
    {
        let bg = Arc::make_mut(&mut a.bg);
        bg.clear();
        let r = lay.r;
        let top = Color32::from_rgb(5, 8, 22);
        let mid = Color32::from_rgb(10, 18, 52);
        let bot = Color32::from_rgb(16, 28, 80);
        let pts = [(r.top(), top), (r.top() + r.height() * 0.45, mid), (r.bottom(), bot)];
        for w in pts.windows(2) {
            let i = vtx(bg, Pos2::new(r.left(), w[0].0), w[0].1);
            vtx(bg, Pos2::new(r.right(), w[0].0), w[0].1);
            vtx(bg, Pos2::new(r.right(), w[1].0), w[1].1);
            vtx(bg, Pos2::new(r.left(), w[1].0), w[1].1);
            bg.indices.extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
        }
        let rule = Color32::from_rgba_premultiplied(18, 26, 52, 0);
        for k in 1..8 {
            let x = r.left() + r.width() * k as f32 / 8.0;
            soft_line(bg, Pos2::new(x, r.top()), Pos2::new(x, r.bottom()), 0.8, rule, rule);
        }
    }
    painter.add(Shape::Mesh(a.bg.clone()));
    let mono = FontId::monospace(10.5);
    let ink_dim = INK.gamma_multiply(0.55);
    painter.text(lay.at(0.012, 0.012), Align2::LEFT_TOP, "Model: Gemma 4 E2B   ·   MLP activation (top 64 per layer)", mono.clone(), ink_dim);
    painter.text(
        lay.at(0.988, 0.012),
        Align2::RIGHT_TOP,
        format!("Arm {}   ·   last good {}", if s.arm.is_empty() { "?" } else { &s.arm }, s.last_good),
        mono.clone(),
        ink_dim,
    );

    // ---- particles: where they are, and which neurons light up as they land
    let mut fx_count = 0usize;
    {
        let fx = Arc::make_mut(&mut a.fx);
        fx.clear();
        let n_p = s.particles.len();
        let stride = (n_p / 4000).max(1);
        let ed_index: BTreeMap<&String, usize> = s.editors.keys().enumerate().map(|(i, k)| (k, i)).collect();
        for (pi, p) in s.particles.iter().enumerate() {
            let life = p.life * scale;
            let age = ((clock - p.born) / life) as f32;
            if !(0.0..1.0).contains(&age) {
                continue;
            }
            let idx = p.layer * ROWS + p.row.min(ROWS - 1);
            if age > 0.82 {
                a.flare[idx] = (a.flare[idx] + dt * 6.0 * p.strength).min(1.6);
            }
            if pi % stride != 0 {
                continue;
            }
            let from = ed_index.get(&p.editor).map(|&i| a.ed_pos[i]).unwrap_or(opus);
            let to = a.node[idx];
            let h = hash(pi as u32, p.row as u32, p.layer as u32) - 0.5;
            let mid = from.lerp(to, 0.5);
            let ctrl = mid + Vec2::new(h * 220.0, -40.0 - 60.0 * h.abs());
            let t = ease_in_out(age);
            let fade = smooth(age / 0.12) * (1.0 - smooth((age - 0.85) / 0.15));
            let k = fade * (0.45 + 0.55 * p.strength);
            let col = if p.hue == 0.0 { add(0.8, 0.82, 0.9, 0.55 * k) } else { add_hue(p.hue, 0.6 * k) };
            // comet tail
            let mut prev = quad_bezier(from, ctrl, to, ease_in_out((age - 0.09).max(0.0)));
            for seg in 1..=3 {
                let tt = ease_in_out((age - 0.09 + 0.03 * seg as f32).max(0.0));
                let q = quad_bezier(from, ctrl, to, tt);
                let f = seg as f32 / 3.0;
                soft_line(fx, prev, q, 0.8 + 1.0 * f, col.gamma_multiply(0.25 + 0.3 * f), col.gamma_multiply(0.3 + 0.6 * f));
                prev = q;
            }
            let head = quad_bezier(from, ctrl, to, t);
            glow(fx, head, 3.0 + 2.5 * p.strength, col);
            fx_count += 1;
        }
    }

    // ---- the web: every neuron fans out to neurons of the next layer
    let mut lines = 0usize;
    {
        let web = Arc::make_mut(&mut a.web);
        web.clear();
        web.reserve_vertices(a.conns.len() * 6);
        web.reserve_triangles(a.conns.len() * 4);
        let half = (lay.col_dx() * 0.045).clamp(0.9, 1.4);
        for c in &a.conns {
            let l = c.l as usize;
            let (ia, ib) = (l * ROWS + c.a as usize, (l + c.d as usize) * ROWS + c.b as usize);
            let (va, vb) = (a.act[ia], a.act[ib]);
            // a slow wave of brightness that runs from the first layer to the last
            let wave = (0.5 + 0.5 * (time * 1.3 - l as f32 * 0.42).sin()).powi(3);
            let w = (0.22 + 0.78 * (va * vb).sqrt()) * (0.8 + 0.45 * wave);
            let fa = a.flare[ia].min(1.0);
            let fb = a.flare[ib].min(1.0);
            let warm = c.v;
            let lit = |v: f32, f: f32| {
                let k = (0.23 + 0.2 * warm) * w * (0.5 + 0.5 * v) + 0.4 * f;
                let g = 0.22 + 0.42 * warm * warm + 0.25 * v * w + 0.45 * f;
                add(1.0, g, 0.02 + 0.16 * warm.powi(3) + 0.35 * f, k)
            };
            soft_line(web, a.node[ia], a.node[ib], half, lit(va, fa), lit(vb, fb));
            lines += 1;
        }
    }
    a.lines_drawn = lines;
    painter.add(Shape::Mesh(a.web.clone()));

    // ---- tint whole columns by verdict: amber being judged, green accepted, red reverted
    for l in 0..LAYERS {
        let (p, ac, fl) = (a.pend[l], a.acc[l], a.flash[l]);
        if p + ac + fl < 0.02 {
            continue;
        }
        let top = lay.slot_pos(l, 0) - Vec2::new(0.0, 8.0);
        let bot = lay.slot_pos(l, ROWS - 1) + Vec2::new(0.0, 8.0);
        let w = (lay.col_dx() * 0.42).max(5.0);
        let rect = Rect::from_min_max(Pos2::new(top.x - w, top.y), Pos2::new(top.x + w, bot.y));
        let pulse = 0.75 + 0.25 * (time * 5.0).sin();
        if fl > 0.02 {
            painter.rect_filled(rect, 4.0, tint(RED, 0.30 * fl));
            painter.rect_stroke(rect, 4.0, Stroke::new(1.5, tint(RED, 0.9 * fl)), egui::StrokeKind::Outside);
        } else if p > 0.02 {
            painter.rect_filled(rect, 4.0, tint(AMBER, 0.12 * p * pulse));
            painter.rect_stroke(rect, 4.0, Stroke::new(1.3, tint(AMBER, 0.85 * p * pulse)), egui::StrokeKind::Outside);
        } else {
            painter.rect_stroke(rect, 4.0, Stroke::new(1.2, tint(GREEN, 0.25 + 0.6 * ac)), egui::StrokeKind::Outside);
        }
    }

    // ---- links: Opus to each editor, and each editor to the layer it works on
    {
        let fx = Arc::make_mut(&mut a.fx);
        for (i, (id, e)) in s.editors.iter().enumerate() {
            let ea = a.eds.get(id).copied().unwrap_or_default();
            let p = a.ed_pos[i];
            let h = hue_for(id);
            let ctrl = Pos2::new((opus.x + p.x) * 0.5, opus.y + 8.0);
            let k = ea.seen * (0.10 + 0.35 * ea.busy);
            let mut prev = opus;
            for seg in 1..=10 {
                let q = quad_bezier(opus, ctrl, p, seg as f32 / 10.0);
                soft_line(fx, prev, q, 1.1, add_hue(h, k), add_hue(h, k));
                prev = q;
            }
            // data flowing out from the lead
            for d in 0..2 {
                let t = (time * (0.35 + 0.4 * ea.busy) + d as f32 * 0.5 + h).fract();
                let q = quad_bezier(opus, ctrl, p, t);
                glow(fx, q, 3.0 + 2.0 * ea.busy, add_hue(h, ea.seen * (0.25 + 0.6 * ea.busy) * smooth(t * 5.0) * smooth((1.0 - t) * 5.0)));
            }
            if let Some(l) = e.layer {
                let hd = lay.header(l) - Vec2::new(0.0, 10.0);
                let kk = ea.seen * (0.05 + 0.30 * ea.busy);
                soft_line(fx, p + Vec2::new(0.0, 10.0), hd, 1.0, add_hue(h, kk), add_hue(h, kk * 0.3));
            }
        }
    }
    painter.add(Shape::Mesh(a.fx.clone()));

    // ---- nodes: cream beads with a navy rim, a little bigger when active or just edited
    for l in 0..LAYERS {
        let empty = s.layers[l].top.is_empty();
        for r in 0..ROWS {
            let i = l * ROWS + r;
            let p = a.node[i];
            let v = a.act[i];
            let f = a.flare[i].min(1.0);
            let rad = 1.15 + 2.0 * v * v.sqrt() + 1.6 * f;
            let fill = if empty {
                Color32::from_rgb(60, 70, 100)
            } else {
                let k = 0.35 + 0.65 * v;
                Color32::from_rgb(
                    (NODE_FILL.r() as f32 * k) as u8,
                    (NODE_FILL.g() as f32 * k + 20.0 * f).min(255.0) as u8,
                    (NODE_FILL.b() as f32 * k - 60.0 * f).max(0.0) as u8,
                )
            };
            painter.circle(p, rad, fill, Stroke::new(0.7, Color32::from_rgba_premultiplied(6, 9, 24, 200)));
        }
    }

    // ---- layer headers: dark triangles with the layer number, coloured by verdict
    let dx = lay.col_dx();
    let tw = (dx * 0.42).clamp(6.0, 12.0);
    for l in 0..LAYERS {
        let c = lay.header(l);
        let (p, ac, fl) = (a.pend[l], a.acc[l], a.flash[l]);
        let base = egui::Rgba::from(Color32::from_rgb(20, 28, 62));
        let mix = |c0: egui::Rgba, rgb: (f32, f32, f32), t: f32| {
            let t = t.clamp(0.0, 1.0);
            egui::Rgba::from_rgb(c0.r() + (rgb.0 - c0.r()) * t, c0.g() + (rgb.1 - c0.g()) * t, c0.b() + (rgb.2 - c0.b()) * t)
        };
        let mut col = mix(base, GREEN, 0.55 * ac);
        col = mix(col, AMBER, 0.85 * p);
        col = mix(col, RED, fl);
        let pts = vec![c + Vec2::new(-tw, -tw * 0.8), c + Vec2::new(tw, -tw * 0.8), c + Vec2::new(0.0, tw * 0.9)];
        painter.add(Shape::convex_polygon(pts, Color32::from(col), Stroke::new(1.0, Color32::from_rgb(120, 140, 190))));
        let txt = if p + ac + fl > 0.3 { Color32::from_rgb(10, 14, 30) } else { Color32::from_rgb(210, 220, 245) };
        painter.text(c - Vec2::new(0.0, tw * 0.18), Align2::CENTER_CENTER, &a.layer_labels[l], FontId::monospace(8.5), txt);
        if s.layers[l].carved {
            painter.text(c - Vec2::new(0.0, tw * 0.8 + 3.0), Align2::CENTER_BOTTOM, "MoE", FontId::monospace(8.0), ink_dim);
        }
    }

    // ---- carved layers: 4x4 router heat per expert
    for l in 0..LAYERS {
        let ly = &s.layers[l];
        if !ly.carved {
            continue;
        }
        let maxc = ly.experts.iter().cloned().fold(1e-6f32, f32::max);
        for e in 0..EXPERTS {
            let v = ly.experts.get(e).map(|c| c / maxc).unwrap_or(0.0);
            let col = if e < 2 {
                Color32::from_rgb(95, 110, 160)
            } else {
                Color32::from_rgb((60.0 + 195.0 * v) as u8, (25.0 + 175.0 * v * v) as u8, (20.0 + 30.0 * v) as u8)
            };
            painter.rect_filled(lay.expert_box(l, e), 1.0, col);
        }
    }

    // ---- the agents: Opus leads, the Haiku editors sit on an arc under it
    agents(app, painter, opus);

    // ---- what the candidates are doing right now
    let s = &app.state;
    let pending = s.candidates.values().filter(|c| c.status == Status::Pending).count();
    let acc = s.candidates.values().filter(|c| c.status == Status::Accepted && !c.control).count();
    let ctrl_acc = s.candidates.values().filter(|c| c.status == Status::Accepted && c.control).count();
    let ctrl = s.candidates.values().filter(|c| c.control).count();
    painter.text(
        lay.at(0.012, 0.988),
        Align2::LEFT_BOTTOM,
        format!(
            "being judged {}   ·   agent edits accepted {}   ·   random controls that would pass {}/{}",
            pending, acc, ctrl_acc, ctrl
        ),
        FontId::monospace(11.0),
        INK,
    );
    let _ = fx_count;
}

fn agents(app: &mut App, painter: &egui::Painter, opus: Pos2) {
    let s = &app.state;
    let a = &app.anim;
    let time = a.time;
    let any_busy = a.eds.values().map(|e| e.busy).fold(0.0f32, f32::max);

    // glows go in their own small additive mesh
    let mut m = Mesh::default();
    glow(&mut m, opus, 46.0 + 6.0 * (time * 1.6).sin(), add(1.0, 0.55, 0.15, 0.32 + 0.2 * any_busy));
    glow(&mut m, opus, 18.0, add(1.0, 0.8, 0.45, 0.5));
    for (i, id) in s.editors.keys().enumerate() {
        let ea = a.eds.get(id).copied().unwrap_or_default();
        glow(&mut m, a.ed_pos[i], 14.0 + 12.0 * ea.busy, add_hue(hue_for(id), ea.seen * (0.18 + 0.45 * ea.busy)));
    }
    painter.add(Shape::mesh(m));

    // Opus: a bright core inside two rings, with one orbiting bead per editor
    painter.circle(opus, 11.0, Color32::from_rgb(255, 190, 105), Stroke::new(1.5, Color32::from_rgb(255, 232, 190)));
    painter.circle_filled(opus, 4.5, Color32::from_rgb(255, 250, 235));
    painter.circle_stroke(opus, 19.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 200, 120, 110)));
    painter.circle_stroke(opus, 27.0, Stroke::new(0.7, Color32::from_rgba_unmultiplied(255, 200, 120, 45)));
    let n = s.editors.len().max(1);
    for (i, id) in s.editors.keys().enumerate() {
        let ang = time * 0.55 + i as f32 / n as f32 * TAU;
        let q = opus + Vec2::new(ang.cos(), ang.sin() * 0.85) * 19.0;
        painter.circle_filled(q, 2.2, hsv(hue_for(id), 0.6, 1.0, 1.0));
    }
    painter.text(opus + Vec2::new(36.0, -7.0), Align2::LEFT_CENTER, "OPUS", FontId::monospace(13.0), Color32::from_rgb(255, 214, 150));
    painter.text(
        opus + Vec2::new(36.0, 8.0),
        Align2::LEFT_CENTER,
        format!("lead  ·  round {}", s.round),
        FontId::monospace(10.0),
        INK.gamma_multiply(0.8),
    );

    // the editors
    let small = s.editors.len() > 16;
    for (i, (id, e)) in s.editors.iter().enumerate() {
        let ea = a.eds.get(id).copied().unwrap_or_default();
        let p = a.ed_pos[i];
        let h = hue_for(id);
        let col = hsv(h, 0.7, 1.0, 1.0);
        let r = if small { 5.0 } else { 7.5 };
        painter.circle(p, r + 1.5 * ea.busy, NAVY, Stroke::new(1.6, col.gamma_multiply(0.55 + 0.45 * ea.busy)));
        painter.circle_filled(p, 2.8 + 2.0 * ea.busy, col);
        if ea.busy > 0.03 {
            // a spinning arc while the editor is working
            let start = time * 3.2 + h * TAU;
            let rr = r + 5.0;
            let pts: Vec<Pos2> = (0..=12).map(|k| {
                let t = start + k as f32 / 12.0 * TAU * 0.35;
                p + Vec2::new(t.cos(), t.sin()) * rr
            }).collect();
            painter.add(Shape::line(pts, Stroke::new(1.6, col.gamma_multiply(ea.busy))));
        }
        if small {
            continue;
        }
        painter.text(p + Vec2::new(0.0, r + 4.0), Align2::CENTER_TOP, id.as_str(), FontId::monospace(10.5), col);
        let target = match (e.layer, e.expert) {
            (Some(l), Some(x)) => format!("L{}·E{}", l, x),
            (Some(l), None) => format!("L{}", l),
            _ => "idle".into(),
        };
        painter.text(p + Vec2::new(0.0, r + 17.0), Align2::CENTER_TOP, target, FontId::monospace(9.0), INK.gamma_multiply(0.85));
        // a small badge for what it just did
        let (badge, bc) = if e.last == "accepted" {
            (format!("✔ {}", e.accepted), Color32::from_rgb(110, 235, 150))
        } else if e.last == "rejected" {
            ("✗ rejected".to_string(), Color32::from_rgb(255, 130, 110))
        } else if e.last == "submitted" {
            ("judging".to_string(), Color32::from_rgb(255, 195, 90))
        } else if e.last.starts_with("practice") {
            (format!("try {:+}", e.best_delta), INK)
        } else {
            (String::new(), INK)
        };
        if !badge.is_empty() {
            painter.text(p + Vec2::new(0.0, -r - 4.0), Align2::CENTER_BOTTOM, badge, FontId::monospace(8.5), bc.gamma_multiply(0.6 + 0.4 * ea.busy));
        }
    }
}

fn timeline(ui: &mut egui::Ui, app: &App) {
    let (resp, painter) = ui.allocate_painter(Vec2::new(ui.available_width(), 120.0), egui::Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 4.0, Color32::from_rgb(7, 11, 27));
    let s = &app.state;
    let mut sets: Vec<&str> = Vec::new();
    for sc in &s.scores {
        if !sets.contains(&sc.set.as_str()) && sets.len() < 4 {
            sets.push(&sc.set);
        }
    }
    const COLS: [Color32; 4] = [
        Color32::from_rgb(255, 180, 80),
        Color32::from_rgb(120, 230, 150),
        Color32::from_rgb(120, 180, 255),
        Color32::from_rgb(220, 130, 220),
    ];
    for (k, set) in sets.iter().enumerate() {
        let pts: Vec<&crate::state::Score> = s.scores.iter().filter(|x| x.set == *set).collect();
        let lo0 = pts.iter().map(|x| x.value).fold(f64::MAX, f64::min);
        let hi0 = pts.iter().map(|x| x.value).fold(f64::MIN, f64::max);
        let pad = ((hi0 - lo0) * 0.15).max(hi0.abs().max(1e-3) * 0.02);
        let (lo, hi) = (lo0 - pad, hi0 + pad);
        let y = |v: f64| r.bottom() - 6.0 - ((v - lo) / (hi - lo)) as f32 * (r.height() - 12.0);
        let x = |i: usize| r.left() + 6.0 + (r.width() - 12.0) * i as f32 / (pts.len().max(2) - 1) as f32;
        let col = COLS[k];
        let base = y(pts[0].value);
        painter.line_segment([Pos2::new(r.left(), base), Pos2::new(r.right(), base)], Stroke::new(0.5, col.gamma_multiply(0.4)));
        for i in 1..pts.len() {
            painter.line_segment([Pos2::new(x(i - 1), y(pts[i - 1].value)), Pos2::new(x(i), y(pts[i].value))], Stroke::new(1.8, col));
        }
        for (i, p) in pts.iter().enumerate() {
            painter.circle_filled(Pos2::new(x(i), y(p.value)), 2.5, col);
        }
        let last = pts[pts.len() - 1];
        painter.text(
            Pos2::new(r.left() + 6.0, r.top() + 4.0 + 14.0 * k as f32),
            Align2::LEFT_TOP,
            format!("{}: {} ({}; v0 {})", set, last.value, last.version, pts[0].value),
            FontId::monospace(10.5),
            col,
        );
    }
}
