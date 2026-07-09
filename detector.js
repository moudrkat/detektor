// Collision-chamber renderer. Two canvases: `residue` accumulates long-exposure
// traces of past events; `live` draws the wireframe + the animated current event.
// One generated token = one event: vertex flash, energy wave over the rings
// (= layer norms), curved tracks to earlier tokens (= attention), lens labels
// (= logit lens), and the token escaping at the rim.

const GOLDEN = Math.PI * (3 - Math.sqrt(5));       // token angular spacing
const EVENT_MS = 1400;

let live, res, lctx, rctx, W, H, CX, CY, R0, R1;
let nRings = 30;
let tokens = [];                                    // {text, angle}
let events = [];                                    // active animations
let maxEnergy = 1e-6;                               // running normalizer

export function initDetector(rings = 30) {
  nRings = rings;
  live = document.getElementById("live");
  res = document.getElementById("residue");
  lctx = live.getContext("2d");
  rctx = res.getContext("2d");
  addEventListener("resize", resize);
  resize();
  requestAnimationFrame(frame);
}

export function setRings(n) { nRings = n; }

export function layoutTokens(list) {
  tokens = list.map((text, i) => ({ text, angle: -Math.PI / 2 + i * GOLDEN }));
}

export function fireEvent(evt) {
  const e = { ...evt, t0: performance.now(), angle: tokens.length ? tokens[tokens.length - 1].angle : -Math.PI / 2, stamped: false };
  for (const v of evt.energy) maxEnergy = Math.max(maxEnergy, v);
  events.push(e);
}

function resize() {
  const dpr = devicePixelRatio || 1;
  W = innerWidth; H = innerHeight;
  for (const c of [live, res]) { c.width = W * dpr; c.height = H * dpr; }
  lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const panelW = Math.min(390, W * 0.92);
  CX = W > 760 ? (W - panelW) * 0.5 : W * 0.5;
  CY = W > 760 ? H * 0.5 : H * 0.30;
  R1 = Math.min(CX, CY) * 0.88;
  R0 = R1 * 0.10;
  rctx.fillStyle = "#04070c"; rctx.fillRect(0, 0, W, H);
}

const ringR = (j) => R0 + (R1 - R0) * (j / (nRings - 1));
const rimXY = (a, r = R1) => [CX + Math.cos(a) * r, CY + Math.sin(a) * r];
const ease = (t) => 1 - Math.pow(1 - t, 3);

function trackColor(w, alpha) {
  // weight 0 → cyan, 1 → magenta (bending harder in the field)
  const r = (57 + w * (255 - 57)) | 0, g = (210 - w * 131) | 0, b = (255 - w * 92) | 0;
  return `rgba(${r},${g},${b},${alpha})`;
}

// quadratic bezier from vertex to rim, curvature alternating by target index
function trackPath(ctx, aFrom, target, prog) {
  const [x1, y1] = rimXY(aFrom, R0);
  const [x2, y2] = rimXY(target.angle, R1 * 0.985);
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const bend = (target.idx % 2 ? 1 : -1) * len * 0.22;
  const cx = mx - (dy / len) * bend, cy = my + (dx / len) * bend;
  ctx.beginPath();
  const N = 32, M = Math.max(2, (N * prog) | 0);
  for (let i = 0; i <= M; i++) {
    const t = (i / N);
    const x = (1 - t) * (1 - t) * x1 + 2 * (1 - t) * t * cx + t * t * x2;
    const y = (1 - t) * (1 - t) * y1 + 2 * (1 - t) * t * cy + t * t * y2;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
}

function drawWire(ctx) {
  ctx.save();
  ctx.lineWidth = 1;
  for (let j = 0; j < nRings; j++) {
    ctx.strokeStyle = j % 5 === 4 ? "rgba(58,110,150,0.30)" : "rgba(29,58,82,0.30)";
    ctx.beginPath(); ctx.arc(CX, CY, ringR(j), 0, Math.PI * 2); ctx.stroke();
  }
  // beam cross + outer chamber segments
  ctx.strokeStyle = "rgba(29,58,82,0.35)";
  ctx.beginPath(); ctx.moveTo(CX - R1 * 1.06, CY); ctx.lineTo(CX + R1 * 1.06, CY);
  ctx.moveTo(CX, CY - R1 * 1.06); ctx.lineTo(CX, CY + R1 * 1.06); ctx.stroke();
  ctx.lineWidth = 5;
  for (let s = 0; s < 8; s++) {
    const a0 = s * Math.PI / 4 + 0.06, a1 = (s + 1) * Math.PI / 4 - 0.06;
    ctx.strokeStyle = "rgba(58,110,150,0.22)";
    ctx.beginPath(); ctx.arc(CX, CY, R1 * 1.045, a0, a1); ctx.stroke();
  }
  // token ticks on the rim
  ctx.lineWidth = 1;
  for (const t of tokens) {
    const [x1, y1] = rimXY(t.angle, R1 * 0.995), [x2, y2] = rimXY(t.angle, R1 * 1.02);
    ctx.strokeStyle = "rgba(79,115,145,0.5)";
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
  ctx.restore();
}

function drawEvent(ctx, e, now, stampCtx) {
  const t = Math.min(1, (now - e.t0) / EVENT_MS);
  const front = ease(Math.min(1, t * 1.25));                 // wavefront 0..1
  const fade = t < 0.75 ? 1 : 1 - (t - 0.75) / 0.25;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  // vertex flash
  if (t < 0.3) {
    const a = (1 - t / 0.3);
    const g = ctx.createRadialGradient(CX, CY, 0, CX, CY, R0 * 2.4);
    g.addColorStop(0, `rgba(255,240,210,${0.9 * a})`);
    g.addColorStop(1, "rgba(255,180,70,0)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(CX, CY, R0 * 2.4, 0, Math.PI * 2); ctx.fill();
  }

  // energy wave: ring arcs light up as the front passes, brightness = layer norm
  const arcW = 0.62;                                          // radians of lit arc
  for (let j = 0; j < Math.min(nRings, e.energy.length); j++) {
    const pos = j / (nRings - 1);
    if (pos > front) break;
    const heat = Math.pow(e.energy[j] / maxEnergy, 1.6);
    const local = Math.max(0, 1 - (front - pos) * 3);         // brightest at the front
    const a = fade * heat * (0.12 + 0.88 * local);
    if (a < 0.01) continue;
    ctx.strokeStyle = `rgba(255,${(180 + 60 * local) | 0},${(90 + 130 * local) | 0},${a})`;
    ctx.lineWidth = 1.5 + 2.5 * heat;
    ctx.beginPath();
    ctx.arc(CX, CY, ringR(j), e.angle - arcW / 2, e.angle + arcW / 2);
    ctx.stroke();
  }

  // attention tracks (curving in the field)
  for (const [k, w] of e.attn) {
    if (!tokens[k]) continue;
    const prog = ease(Math.min(1, t * 1.6));
    ctx.strokeStyle = trackColor(w, fade * (0.25 + 0.75 * w));
    ctx.lineWidth = 0.8 + 2.6 * w;
    ctx.shadowColor = trackColor(w, 0.8); ctx.shadowBlur = 7 * w;
    trackPath(ctx, e.angle, { ...tokens[k], idx: k }, prog);
    ctx.stroke();
    ctx.shadowBlur = 0;
    if (prog > 0.95 && w > 0.35) {                            // label the strong reads
      const [lx, ly] = rimXY(tokens[k].angle, R1 * 1.06);
      ctx.fillStyle = trackColor(w, fade * 0.9);
      ctx.font = "10px IBM Plex Mono, monospace";
      ctx.textAlign = Math.cos(tokens[k].angle) < 0 ? "right" : "left";
      ctx.fillText(tokens[k].text.trim().slice(0, 12), lx, ly);
    }
  }

  // lens labels: the particle being identified ring by ring
  ctx.textAlign = "left";
  for (const l of e.lens) {
    const pos = l.ring / (nRings - 1);
    if (pos > front) continue;
    const [x, y] = rimXY(e.angle + 0.09, ringR(l.ring));
    ctx.fillStyle = `rgba(199,228,255,${fade * 0.75})`;
    ctx.font = "9px IBM Plex Mono, monospace";
    ctx.fillText(l.text.trim().slice(0, 10), x, y);
  }

  // the escaping particle + its label at the rim
  const pr = R0 + (R1 - R0) * front;
  const [px, py] = rimXY(e.angle, pr);
  ctx.fillStyle = `rgba(255,245,225,${fade})`;
  ctx.beginPath(); ctx.arc(px, py, 2.6, 0, Math.PI * 2); ctx.fill();
  if (front > 0.97) {
    const [tx, ty] = rimXY(e.angle, R1 * 1.09);
    ctx.fillStyle = `rgba(255,179,71,${fade})`;
    ctx.font = "700 12px IBM Plex Mono, monospace";
    ctx.textAlign = Math.cos(e.angle) < 0 ? "right" : "left";
    ctx.fillText(e.text.trim().slice(0, 14) || "·", tx, ty);
  }
  ctx.restore();

  // stamp faint residue once, near the end
  if (!e.stamped && t > 0.85) {
    e.stamped = true;
    stampCtx.save();
    stampCtx.globalCompositeOperation = "lighter";
    for (const [k, w] of e.attn) {
      if (!tokens[k] || w < 0.15) continue;
      stampCtx.strokeStyle = trackColor(w, 0.05 + 0.07 * w);
      stampCtx.lineWidth = 0.7;
      trackPath(stampCtx, e.angle, { ...tokens[k], idx: k }, 1);
      stampCtx.stroke();
    }
    stampCtx.restore();
  }
}

function frame(now) {
  // long-exposure decay of the residue
  rctx.fillStyle = "rgba(4,7,12,0.012)";
  rctx.fillRect(0, 0, W, H);

  lctx.clearRect(0, 0, W, H);
  drawWire(lctx);
  events = events.filter((e) => now - e.t0 < EVENT_MS);
  for (const e of events) drawEvent(lctx, e, now, rctx);
  requestAnimationFrame(frame);
}
