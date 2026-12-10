//! Drawing. Everything is painted with egui's own painter: one mesh for all particles, simple shapes
//! for nodes, so it stays light on an Intel UHD 630.

use crate::state::{hue_for, Status, EXPERTS, LAYERS, ROWS};
use crate::{App, Mode};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};

fn hsv(h: f32, s: f32, v: f32, a: f32) -> Color32 {
    let c = egui::ecolor::Hsva::new(h, s, v, a);
    Color32::from(c)
}

struct Layout {
    r: Rect,
}

impl Layout {
    fn at(&self, x: f32, y: f32) -> Pos2 {
        Pos2::new(self.r.left() + x * self.r.width(), self.r.top() + y * self.r.height())
    }
    fn opus(&self) -> Pos2 {
        self.at(0.5, 0.045)
    }
    fn editor(&self, i: usize, n: usize) -> Pos2 {
        let x = if n <= 1 { 0.5 } else { 0.04 + 0.92 * i as f32 / (n - 1) as f32 };
        self.at(x, 0.13)
    }
    fn col_x(&self, layer: usize) -> f32 {
        0.03 + 0.94 * layer as f32 / (LAYERS - 1) as f32
    }
    fn node(&self, layer: usize, row: usize) -> Pos2 {
        self.at(self.col_x(layer), 0.21 + 0.62 * row as f32 / (ROWS - 1) as f32)
    }
    fn expert_box(&self, layer: usize, e: usize) -> Rect {
        let w = self.r.width() * 0.94 / (LAYERS - 1) as f32 * 0.8;
        let cell = w / 4.0;
        let c = self.at(self.col_x(layer), 0.87);
        let x = c.x - w / 2.0 + (e % 4) as f32 * cell;
        let y = c.y + (e / 4) as f32 * cell;
        Rect::from_min_size(Pos2::new(x, y), Vec2::splat(cell * 0.85))
    }
}

pub fn draw(app: &mut App, root: &mut egui::Ui) {
    let clock = app.clock();

    egui::Panel::bottom("controls").show(root, |ui| {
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
                    app.playing = !app.playing;
                }
                ui.add(egui::Slider::new(&mut app.speed, 1.0..=600.0).logarithmic(true).text("x speed"));
                let w = ui.available_width() - 260.0;
                ui.spacing_mut().slider_width = w.max(120.0);
                ui.add(egui::Slider::new(&mut app.replay_t, lo..=hi).show_value(false));
                ui.label(format!("{:.0} s in", app.replay_t - lo));
            }
            ui.separator();
            ui.label(format!(
                "{} events | {} particles | {:.0} fps",
                app.events.len(),
                app.state.particles.len(),
                app.fps
            ));
            if app.feed.bad_lines > 0 {
                ui.colored_label(Color32::YELLOW, format!("{} unreadable lines", app.feed.bad_lines));
            }
        });
    });

    egui::Panel::right("panels").default_size(330.0).show(root, |ui| {
        let s = &app.state;
        ui.heading(format!("Arm {}  ·  round {}", if s.arm.is_empty() { "?" } else { &s.arm }, s.round));
        ui.label(format!("last good: {}   ·   spend so far (SDK estimate): ${:.2}", s.last_good, s.cost_usd));
        ui.separator();
        ui.strong("Scores (judge only)");
        timeline(ui, app);
        ui.separator();
        ui.strong("Haiku editors");
        egui::ScrollArea::vertical().id_salt("eds").max_height(220.0).show(ui, |ui| {
            for (id, e) in &s.editors {
                let col = hsv(hue_for(id), 0.7, 0.95, 1.0);
                ui.horizontal(|ui| {
                    ui.colored_label(col, id);
                    let target = match (e.layer, e.expert) {
                        (Some(l), Some(x)) => format!("L{} E{}", l, x),
                        (Some(l), None) => format!("L{}", l),
                        _ => "-".into(),
                    };
                    ui.label(format!(
                        "{} {} | checks {} best {:+} | sub {} acc {} | {}",
                        e.hypothesis_id, target, e.checks, e.best_delta, e.submitted, e.accepted, e.last
                    ));
                });
            }
        });
        ui.separator();
        ui.strong("Versions");
        egui::ScrollArea::vertical().id_salt("vers").max_height(120.0).show(ui, |ui| {
            for (v, p, ed) in s.versions.iter().rev().take(40) {
                let mark = if *v == s.last_good { "  ◀ last good" } else { "" };
                ui.label(format!("{} ← {} ({}){}", v, p, ed, mark));
            }
        });
        ui.separator();
        ui.strong("Log");
        egui::ScrollArea::vertical().id_salt("log").show(ui, |ui| {
            for (t, m) in s.log.iter().take(150) {
                let col = if m.starts_with("REVERT") { Color32::from_rgb(240, 90, 90) } else { ui.visuals().text_color() };
                ui.colored_label(col, format!("{:>6.0}s  {}", t - app.t_range().0, m));
            }
        });
    });

    egui::CentralPanel::default().show(root, |ui| {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
        let lay = Layout { r: resp.rect };
        let s = &app.state;
        painter.rect_filled(lay.r, 0.0, Color32::from_rgb(10, 12, 18));

        // Opus and the editors
        let opus = lay.opus();
        painter.circle_filled(opus, 13.0, Color32::from_rgb(230, 170, 90));
        painter.text(opus + Vec2::new(0.0, -20.0), Align2::CENTER_BOTTOM, "Opus (lead)", FontId::proportional(12.0), Color32::LIGHT_GRAY);
        let ids: Vec<&String> = s.editors.keys().collect();
        let n = ids.len();
        for (i, id) in ids.iter().enumerate() {
            let p = lay.editor(i, n);
            let e = &s.editors[*id];
            let busy = (clock - e.active_at) < 5.0;
            let col = hsv(hue_for(id), 0.7, if busy { 1.0 } else { 0.55 }, 1.0);
            painter.line_segment([opus, p], Stroke::new(0.5, Color32::from_gray(45)));
            painter.circle_filled(p, if busy { 6.0 } else { 4.5 }, col);
            if n <= 30 {
                painter.text(p + Vec2::new(0.0, 8.0), Align2::CENTER_TOP, id.as_str(), FontId::proportional(9.0), Color32::GRAY);
            }
        }

        // layers: most active neurons, carved experts
        for l in 0..LAYERS {
            let ly = &s.layers[l];
            let top_x = lay.node(l, 0).x;
            painter.text(Pos2::new(top_x, lay.at(0.0, 0.185).y), Align2::CENTER_CENTER, format!("{}", l), FontId::monospace(9.0), Color32::GRAY);
            let flash = (clock - ly.flash_at) < 2.5;
            if ly.accepted > 0 || ly.pending > 0 || flash {
                let r = Rect::from_two_pos(lay.node(l, 0) - Vec2::new(5.0, 6.0), lay.node(l, ROWS - 1) + Vec2::new(5.0, 6.0));
                let col = if flash {
                    Color32::from_rgba_unmultiplied(240, 60, 60, 200)
                } else if ly.pending > 0 {
                    Color32::from_rgba_unmultiplied(240, 190, 60, 160)
                } else {
                    Color32::from_rgba_unmultiplied(80, 220, 140, (60 + 40 * ly.accepted.min(4)) as u8)
                };
                painter.rect_stroke(r, 3.0, Stroke::new(1.5, col), egui::StrokeKind::Outside);
            }
            let maxv = ly.top.iter().map(|x| x.1.abs()).fold(1e-6f32, f32::max);
            for row in 0..ROWS {
                let p = lay.node(l, row);
                let v = ly.top.get(row).map(|x| x.1.abs() / maxv).unwrap_or(0.0);
                let col = if ly.top.is_empty() { Color32::from_gray(35) } else { hsv(0.55 - 0.45 * v, 0.8, 0.25 + 0.75 * v, 1.0) };
                painter.circle_filled(p, 1.6 + 1.4 * v, col);
            }
            if ly.carved {
                let maxc = ly.experts.iter().cloned().fold(1e-6f32, f32::max);
                for e in 0..EXPERTS {
                    let v = ly.experts.get(e).map(|c| c / maxc).unwrap_or(0.0);
                    let col = if e < 2 { Color32::from_rgb(120, 120, 160) } else { hsv(0.08, 0.85, 0.2 + 0.8 * v, 1.0) };
                    painter.rect_filled(lay.expert_box(l, e), 1.0, col);
                }
            }
        }

        // particles: from the editor that made the edit to the neurons it changed
        let pos_of: std::collections::HashMap<&String, Pos2> = ids.iter().enumerate().map(|(i, id)| (*id, lay.editor(i, n))).collect();
        let mut mesh = egui::Mesh::default();
        for p in &s.particles {
            let age = ((clock - p.born) / p.life) as f32;
            if !(0.0..1.0).contains(&age) {
                continue;
            }
            let from = pos_of.get(&p.editor).copied().unwrap_or(opus);
            let to = lay.node(p.layer, p.row);
            let ease = 1.0 - (1.0 - age).powi(3);
            let jitter = ((p.row as f32 * 12.9898 + p.born as f32 * 78.233).sin() * 43758.545).fract() - 0.5;
            let mid = from.lerp(to, ease) + Vec2::new(jitter * 30.0 * (1.0 - ease), 0.0);
            let a = (1.0 - age) * p.strength;
            let col = if p.hue == 0.0 { Color32::from_rgba_unmultiplied(200, 200, 200, (a * 200.0) as u8) } else { hsv(p.hue, 0.8, 1.0, a) };
            let sz = 1.5 + 2.0 * p.strength;
            mesh.add_colored_rect(Rect::from_center_size(mid, Vec2::splat(sz)), col);
        }
        painter.add(egui::Shape::mesh(mesh));

        // what the candidates are doing right now
        let pending = s.candidates.values().filter(|c| c.status == Status::Pending).count();
        let acc = s.candidates.values().filter(|c| c.status == Status::Accepted && !c.control).count();
        let ctrl_acc = s.candidates.values().filter(|c| c.status == Status::Accepted && c.control).count();
        let ctrl = s.candidates.values().filter(|c| c.control).count();
        painter.text(
            lay.at(0.01, 0.99),
            Align2::LEFT_BOTTOM,
            format!(
                "candidates being judged {} | agent edits accepted {} | random controls that would pass {}/{}",
                pending, acc, ctrl_acc, ctrl
            ),
            FontId::proportional(12.0),
            Color32::LIGHT_GRAY,
        );
    });
}

fn timeline(ui: &mut egui::Ui, app: &App) {
    let (resp, painter) = ui.allocate_painter(Vec2::new(ui.available_width(), 120.0), egui::Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 2.0, Color32::from_gray(20));
    let s = &app.state;
    // one line per score set, in order of first appearance (at most 4)
    let mut sets: Vec<String> = Vec::new();
    for sc in &s.scores {
        if !sets.contains(&sc.set) && sets.len() < 4 {
            sets.push(sc.set.clone());
        }
    }
    const COLS: [Color32; 4] = [
        Color32::from_rgb(120, 180, 255),
        Color32::from_rgb(120, 230, 150),
        Color32::from_rgb(240, 190, 90),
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
        painter.line_segment([Pos2::new(r.left(), base), Pos2::new(r.right(), base)], Stroke::new(0.5, col.gamma_multiply(0.5)));
        for i in 1..pts.len() {
            painter.line_segment([Pos2::new(x(i - 1), y(pts[i - 1].value)), Pos2::new(x(i), y(pts[i].value))], Stroke::new(1.5, col));
        }
        let last = pts[pts.len() - 1];
        painter.text(
            Pos2::new(r.left() + 6.0, r.top() + 4.0 + 14.0 * k as f32),
            Align2::LEFT_TOP,
            format!("{}: {} ({}; v0 {})", set, last.value, last.version, pts[0].value),
            FontId::proportional(11.0),
            col,
        );
    }
}
