// Collision-chamber renderer, v2 — "make people eager to observe it".
// One generated token = one event:
//   beam pulse rides in along the beamline → vertex flash → energy wave climbs
//   the rings (per-layer residual norms, per-ring normalized so EVERY layer
//   visibly works) → attention tracks curve out to the tokens being read →
//   logit-lens labels appear at the rings where the model changes its mind →
//   the finished token escapes at the rim with a streak.
// Between questions: cosmic rays. Architecture is labeled: embedding at the
// core, L5..L30 along a radial axis, lm_head at the rim. The conversation
// itself orbits the chamber.

const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const SLOW = +(new URLSearchParams(location.search).get("slow") || 1);
const EVENT_MS = 2600 * SLOW, BEAM_MS = 300 * Math.min(SLOW, 2);

let live, res, lctx, rctx, W, H, CX, CY, R0, R1;
let nRings = 30, modelName = "…";
let tokens = [];                 // {text, angle}
let events = [];                 // active event animations
let cosmics = [];                // ambient cosmic rays
let ringEMA = null;              // per-ring running mean of energy
let evCount = 0, lastEventAt = 0, runStamp = "";
let lastStats = null;            // {tracks, jets, sink} of the latest event
let headHits = [];               // clickable track endpoints of the latest event
let selHead = null;              // {l, h} — open head inspector
let hotspots = [];               // clickable elements of the latest event
let selInfo = null;              // open element-explainer card
let hoverPt = null;              // element under the cursor

export function initDetector(rings = 30) {
  nRings = rings;
  live = document.getElementById("live");
  res = document.getElementById("residue");
  lctx = live.getContext("2d");
  rctx = res.getContext("2d");
  runStamp = new Date().toISOString().slice(0, 10);
  addEventListener("resize", resize);
  live.style.pointerEvents = "auto";
  live.style.cursor = "crosshair";
  live.addEventListener("click", (ev) => {
    const r = live.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    window._hideNeed?.();                         // karta "chce to model" pryc
    // one search across track tips AND element hotspots: true nearest wins
    let best = null, bd = W > 760 ? 14 : 24;     // fingers need bigger targets
    for (const p of headHits) {
      const d = Math.hypot(p.x - mx, p.y - my);
      if (d < bd) { bd = d; best = { head: p }; }
    }
    for (const s of hotspots) {
      // the escaping token overlaps the outermost calo cell — it wins ties
      const d = Math.hypot(s.x - mx, s.y - my) - (s.kind === "exit" ? 6 : 0);
      if (d < bd) { bd = d; best = { spot: s }; }
    }
    selHead = best?.head ? { l: best.head.l, h: best.head.h } : null;
    selInfo = best?.spot || null;
    // The head inspector needs the FULL attention matrix (L*H*S floats per
    // token), which the recorded greeting cannot carry -- it would be tens of
    // MB. Rather than silently doing nothing, say what the click wanted.
    if (selHead && !window._lastAttn) {
      selHead = null;
      // marker on the tapped track, so the card (DOM, index.html) has a
      // visible "this one" to point at
      selInfo = { x: best.head.x, y: best.head.y, kind: "need" };
      window._needModel?.();
    }
  });
  live.addEventListener("mousemove", (ev) => {
    const r = live.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    hoverPt = null; let bd = 13;
    for (const p of headHits) {
      const d = Math.hypot(p.x - mx, p.y - my);
      if (d < bd) { bd = d; hoverPt = { ...p, kind: "head" }; }
    }
    for (const s of hotspots) {
      const d = Math.hypot(s.x - mx, s.y - my) - (s.kind === "exit" ? 6 : 0);
      if (d < bd) { bd = d; hoverPt = s; }
    }
    live.style.cursor = hoverPt ? "pointer" : "crosshair";
  });
  window._selectHead = (l, h) => { selHead = { l, h }; };
  window._spots = () => hotspots;
  window._hits = () => headHits;
  resize();
  requestAnimationFrame(frame);
}
export function setRings(n) { nRings = n; ringEMA = null; }
export function setModelName(n) { modelName = n; }

export function layoutTokens(list) {
  tokens = list.map((text, i) => ({ text, angle: -Math.PI / 2 + i * GOLDEN }));
}

export function fireEvent(evt) {
  if (!ringEMA) ringEMA = new Float32Array(nRings).fill(1e-3);
  const E = evt.energy.slice(0, nRings);
  E.forEach((v, j) => { ringEMA[j] = ringEMA[j] * 0.9 + Math.abs(v) * 0.1; });
  // per-ring deviation vs its own habit -> every layer's work is visible
  const heat = E.map((v, j) => Math.min(1.6, Math.abs(v) / (ringEMA[j] + 1e-6)) / 1.6);
  // JETS: cluster the per-head tracks by target token — many heads converging
  // on one token = a collimated jet of consensus attention
  const jets = [];
  if (evt.headTracks?.length) {
    const by = new Map();
    for (const [, , k, w] of evt.headTracks) {
      const j = by.get(k) || { k, n: 0, w: 0 };
      j.n++; j.w += w; by.set(k, j);
    }
    for (const j of by.values()) if (j.n >= 6) jets.push(j);
    jets.sort((a, b) => b.n - a.n); jets.length = Math.min(jets.length, 3);
  }
  events.push({
    ...evt, heat, jets,
    t0: performance.now(),
    angle: tokens.length ? tokens[tokens.length - 1].angle : -Math.PI / 2,
    stamped: false,
  });
  evCount++; lastEventAt = performance.now();
  lastStats = { tracks: evt.headTracks?.length || evt.attn.length, jets: jets.length, sink: evt.sink || 0 };
  headHits = []; hotspots = [];
  // fast token streams stack events; cap the pile — old ones are faded
  // anyway, and additive blending would wash everything to white
  if (events.length > 6) events.splice(0, events.length - 6);
}

function resize() {
  const dpr = devicePixelRatio || 1;
  W = innerWidth; H = innerHeight;
  for (const c of [live, res]) { c.width = W * dpr; c.height = H * dpr; }
  lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  CX = W * 0.5;                                  // the collision owns the screen
  // Telefon: komora ma vlastni pas nahore, 0.9*W vysoky, chat zacina az pod
  // nim (#panel { top:90vw } v index.html). Driv byla komora vetsi, ale
  // panel s prechodem ji lezel pres spodni ctvrtinu: stopy tam nesly
  // klepnout a karty se kreslily pod uvodni text.
  if (W <= 760) { CY = W * 0.45; R1 = W * 0.40; }
  else { CY = H * 0.5; R1 = Math.min(W * 0.5, CY) * 0.86; }
  R0 = R1 * 0.085;
  holdFor = null;                                // geometry changed → recache
  rctx.fillStyle = "#04070c"; rctx.fillRect(0, 0, W, H);
}

const ringR = (j) => R0 + (R1 - R0) * (j / (nRings - 1));
const rimXY = (a, r = R1) => [CX + Math.cos(a) * r, CY + Math.sin(a) * r];
const ease = (t) => 1 - Math.pow(1 - t, 3);

function trackColor(w, alpha) {
  const r = (57 + w * 198) | 0, g = (210 - w * 131) | 0, b = (255 - w * 92) | 0;
  return `rgba(${r},${g},${b},${alpha})`;
}

function trackPath(ctx, aFrom, target, prog) {
  const [x1, y1] = rimXY(aFrom, R0);
  const [x2, y2] = rimXY(target.angle, R1 * 0.985);
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const bend = (target.idx % 2 ? 1 : -1) * len * 0.22;
  const cx = mx - (dy / len) * bend, cy = my + (dx / len) * bend;
  ctx.beginPath();
  const N = 36, M = Math.max(2, (N * prog) | 0);
  for (let i = 0; i <= M; i++) {
    const t = i / N;
    const x = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t * t * x2;
    const y = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t * t * y2;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
}

// ---------------------------------------------------------------- wireframe
function drawWire(ctx, now) {
  ctx.save();
  ctx.lineWidth = 1;
  for (let j = 0; j < nRings; j++) {
    ctx.strokeStyle = j % 5 === 4 ? "rgba(58,110,150,0.34)" : "rgba(29,58,82,0.26)";
    ctx.beginPath(); ctx.arc(CX, CY, ringR(j), 0, Math.PI * 2); ctx.stroke();
  }
  // beamline
  ctx.strokeStyle = "rgba(58,110,150,0.4)";
  ctx.setLineDash([2, 5]);
  ctx.beginPath(); ctx.moveTo(CX - R1 * 1.12, CY); ctx.lineTo(CX + R1 * 1.12, CY); ctx.stroke();
  ctx.setLineDash([]);
  // outer chamber segments
  ctx.lineWidth = 5;
  for (let s = 0; s < 8; s++) {
    const a0 = s * Math.PI / 4 + 0.05, a1 = (s + 1) * Math.PI / 4 - 0.05;
    ctx.strokeStyle = "rgba(58,110,150,0.22)";
    ctx.beginPath(); ctx.arc(CX, CY, R1 * 1.045, a0, a1); ctx.stroke();
  }
  // ---- ARCHITECTURE LABELS: this circle IS the model ----
  ctx.font = "9.5px IBM Plex Mono, monospace";
  ctx.fillStyle = "rgba(122,168,204,0.75)";
  const axA = -Math.PI / 4;                 // labels along the NE diagonal
  ctx.textAlign = "left";
  const [ex, ey] = rimXY(axA, R0 * 0.4);
  ctx.fillText("embedding", ex + 3, ey - 4);
  for (let j = 4; j < nRings; j += 5) {
    const [lx, ly] = rimXY(axA, ringR(j));
    ctx.fillStyle = "rgba(122,168,204,0.5)";
    ctx.fillRect(lx - 1, ly - 1, 2, 2);
    ctx.fillStyle = "rgba(122,168,204,0.66)";
    ctx.fillText("L" + (j + 1), lx + 4, ly - 3);
  }
  const [hx, hy] = rimXY(axA, R1 * 1.07);
  ctx.fillStyle = "rgba(255,179,71,0.8)";
  ctx.fillText("lm_head →", hx + 2, hy);
  // ---- the conversation orbits the rim ----
  const NSHOW = 34, start = Math.max(0, tokens.length - NSHOW);
  for (let i = start; i < tokens.length; i++) {
    const t = tokens[i], age = (tokens.length - 1 - i) / NSHOW;
    const [x, y] = rimXY(t.angle, R1 * 1.012);
    const [x2, y2] = rimXY(t.angle, R1 * 1.028);
    ctx.strokeStyle = `rgba(122,168,204,${0.55 - 0.4 * age})`;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x2, y2); ctx.stroke();
    const txt = (t.text || "").trim();
    if (!txt) continue;
    const [lx, ly] = rimXY(t.angle, R1 * 1.055);
    ctx.save();
    ctx.translate(lx, ly);
    let rot = t.angle; const flip = Math.cos(t.angle) < 0;
    ctx.rotate(rot + (flip ? Math.PI : 0));
    ctx.textAlign = flip ? "right" : "left";
    ctx.fillStyle = i === tokens.length - 1
      ? "rgba(255,179,71,0.95)"
      : `rgba(160,200,230,${0.62 - 0.5 * age})`;
    ctx.fillText(txt.slice(0, 10), 0, 3);
    ctx.restore();
  }
  // ---- event header, CERN style (desktop only — clashes with the intro
  // text on phones) ----
  if (W <= 760) { ctx.restore(); return; }
  ctx.textAlign = "left";
  ctx.font = "10px IBM Plex Mono, monospace";
  ctx.fillStyle = "rgba(122,168,204,0.85)";
  const hxx = CX + R1 * 0.62, hyy = CY - R1 * 1.02;
  ctx.fillText("KF·DETEKTOR", hxx, hyy);
  ctx.fillStyle = "rgba(122,168,204,0.55)";
  ctx.fillText(`run ${runStamp} · event ${evCount}`, hxx, hyy + 13);
  ctx.fillText(modelName, hxx, hyy + 26);
  if (lastStats)
    ctx.fillText(`tracks ${lastStats.tracks} · jets ${lastStats.jets} · sink ${(lastStats.sink * 100) | 0}%`, hxx, hyy + 39);
  ctx.restore();
}

// ---------------------------------------------------------------- one event
function drawEvent(ctx, e, now, stampCtx, hold) {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  // phase 0: the beam pulse rides in along the beamline
  const bt = (now - e.t0) / BEAM_MS;
  if (bt < 1) {
    const bx = CX - R1 * 1.12 + R1 * 1.12 * ease(bt);
    const g = ctx.createRadialGradient(bx, CY, 0, bx, CY, 26);
    g.addColorStop(0, "rgba(200,230,255,0.95)");
    g.addColorStop(1, "rgba(57,210,255,0)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(bx, CY, 26, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    return;                                       // collision hasn't happened yet
  }
  const t = Math.min(1, (now - e.t0 - BEAM_MS) / EVENT_MS);
  const front = ease(Math.min(1, t * 1.3));
  // the newest event never fades to zero — it freezes as a readable event
  // display (like a printed bubble-chamber photograph) until the next token
  const fade = t < 0.72 ? 1 : Math.max(hold ? 0.55 : 0, 1 - (t - 0.72) / 0.28);

  // vertex flash + spark burst (the fireworks moment — brief, then physics)
  if (t < 0.32) {
    const a = 1 - t / 0.32;
    const g = ctx.createRadialGradient(CX, CY, 0, CX, CY, R0 * 3);
    g.addColorStop(0, `rgba(255,244,220,${0.95 * a})`);
    g.addColorStop(1, "rgba(255,180,70,0)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(CX, CY, R0 * 3, 0, Math.PI * 2); ctx.fill();
  }
  if (t < 0.5) {
    if (!e.sparks) {
      e.sparks = Array.from({ length: 13 }, (_, i) => ({
        a: e.angle + (Math.random() - 0.5) * 2.4,
        v: 0.55 + Math.random() * 0.9, w: Math.random(),
      }));
    }
    const st = t / 0.5;
    for (const s of e.sparks) {
      const r1 = R0 * 0.4 + (R1 * 0.30) * ease(st) * s.v;
      const r2 = r1 - R1 * 0.035 * (1 - st);
      const [x1, y1] = rimXY(s.a, Math.max(1, r2)), [x2, y2] = rimXY(s.a, r1);
      ctx.strokeStyle = s.w > 0.5
        ? `rgba(255,214,150,${(1 - st) * 0.8})`
        : `rgba(140,220,255,${(1 - st) * 0.7})`;
      ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
  }

  // CALORIMETER: one annular cell per layer at the event angle. Angular
  // width and brightness ∝ this layer's deposit (deviation vs its own
  // habit) — read the column outward: where it bulges, that layer worked.
  const dr = (R1 - R0) / Math.max(1, nRings - 1);
  for (let j = 0; j < Math.min(nRings, e.heat.length); j++) {
    const pos = j / (nRings - 1);
    if (pos > front) break;
    const hj = e.heat[j];
    const local = Math.max(0, 1 - (front - pos) * 2.4);
    const a = fade * (0.22 + 0.78 * hj) * (0.35 + 0.65 * local);
    if (a < 0.02) continue;
    const half = 0.018 + 0.105 * hj;                // half-width ∝ energy
    const rIn = ringR(j) - dr * 0.40, rOut = ringR(j) + dr * 0.40;
    ctx.fillStyle = `rgba(255,${(150 + 90 * hj) | 0},${(55 + 120 * local) | 0},${a * (0.10 + 0.38 * hj)})`;
    ctx.beginPath();
    ctx.arc(CX, CY, rOut, e.angle - half, e.angle + half);
    ctx.arc(CX, CY, rIn, e.angle + half, e.angle - half, true);
    ctx.closePath(); ctx.fill();
    // cell edges — it should read as instrument segments, not as glow
    ctx.lineWidth = 1;
    ctx.strokeStyle = `rgba(255,205,140,${a * 0.30})`;
    ctx.stroke();
    // faint full-ring ping keeps the outward wave visible
    ctx.strokeStyle = `rgba(255,190,110,${a * hj * 0.10})`;
    ctx.beginPath(); ctx.arc(CX, CY, ringR(j), 0, Math.PI * 2); ctx.stroke();
  }

  // JET CONES first (under the tracks): wedges of consensus attention
  for (const j of e.jets || []) {
    if (!tokens[j.k]) continue;
    const a0 = tokens[j.k].angle, spread = 0.10 + 0.012 * j.n;
    const grad = ctx.createRadialGradient(CX, CY, R0, CX, CY, R1 * 0.95);
    grad.addColorStop(0, `rgba(255,190,100,${fade * 0.16})`);
    grad.addColorStop(1, "rgba(255,190,100,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(CX, CY);
    ctx.arc(CX, CY, R1 * 0.95 * ease(Math.min(1, t * 1.4)), a0 - spread, a0 + spread);
    ctx.closePath(); ctx.fill();
    const [jx, jy] = rimXY(a0, R1 * 0.66);
    ctx.fillStyle = `rgba(255,190,100,${fade * 0.9})`;
    ctx.font = "10px IBM Plex Mono, monospace";
    ctx.textAlign = Math.cos(a0) < 0 ? "right" : "left";
    ctx.fillText(`jet · ${j.n} heads → “${(tokens[j.k].text || "").trim().slice(0, 10)}”`, jx, jy);
  }

  // PER-HEAD PARTICLE TRACKS: one per (layer, head) — each ends at its own
  // layer's ring (deep heads penetrate further), aimed at the token it reads
  if (e.headTracks?.length) {
    const prog = ease(Math.min(1, t * 1.5));
    for (const [l, h, k, w] of e.headTracks) {
      if (!tokens[k]) continue;
      const target = { angle: tokens[k].angle, idx: h };
      const rEnd = ringR(Math.min(l, nRings - 1));
      // bezier from vertex out to (target angle, layer radius)
      const [x1, y1] = rimXY(e.angle, R0);
      const [x2, y2] = rimXY(target.angle, rEnd);
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
      // curvature = 1/momentum: attention weight is the track's momentum.
      // strong heads fly straight through the field, weak ones curl hard
      const bend = (h % 2 ? 1 : -1) * len * (0.05 + 0.5 * (1 - w));
      const cx2 = mx - (dy / len) * bend, cy2 = my + (dx / len) * bend;
      ctx.strokeStyle = trackColor(w, fade * (0.10 + 0.6 * w));
      ctx.lineWidth = 0.6 + 1.8 * w;
      if (w > 0.72) { ctx.shadowColor = trackColor(w, 0.8); ctx.shadowBlur = 5; }
      ctx.beginPath();
      const N = 22, M = Math.max(2, (N * prog) | 0);
      for (let i = 0; i <= M; i++) {
        const s = i / N;
        const x = (1 - s) ** 2 * x1 + 2 * (1 - s) * s * cx2 + s * s * x2;
        const y = (1 - s) ** 2 * y1 + 2 * (1 - s) * s * cy2 + s * s * y2;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
      // hit point where the track ends on its layer ring — clickable
      if (prog > 0.95 && w > 0.3) {
        ctx.fillStyle = trackColor(w, fade * 0.9);
        ctx.beginPath(); ctx.arc(x2, y2, 2.2, 0, Math.PI * 2); ctx.fill();
        if (!headHits.some((p) => p.l === l && p.h === h))
          headHits.push({ x: x2, y: y2, l, h, k, w });
      }
    }
  } else {
    for (const [k, w] of e.attn) {                            // demo fallback
      if (!tokens[k]) continue;
      const prog = ease(Math.min(1, t * 1.5));
      ctx.strokeStyle = trackColor(w, fade * (0.3 + 0.7 * w));
      ctx.lineWidth = 0.9 + 2.8 * w;
      trackPath(ctx, e.angle, { ...tokens[k], idx: k }, prog);
      ctx.stroke();
    }
  }
  // attention sink = MISSING ENERGY: the share of attention dumped on the
  // BOS token, drawn like a MET arrow — dashed, down the beamline, length
  // and label ∝ the measured fraction
  if (e.sink > 0.02) {
    const sx = CX - R1 * (0.18 + 0.85 * e.sink) * front;
    ctx.strokeStyle = `rgba(255,79,163,${fade * 0.7})`;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath(); ctx.moveTo(CX, CY); ctx.lineTo(sx, CY); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();                                  // arrowhead
    ctx.moveTo(sx, CY); ctx.lineTo(sx + 7, CY - 4); ctx.lineTo(sx + 7, CY + 4);
    ctx.closePath();
    ctx.fillStyle = `rgba(255,79,163,${fade * 0.7})`;
    ctx.fill();
    ctx.font = "9.5px IBM Plex Mono, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`sink ${(e.sink * 100) | 0}% → BOS`, sx - 6, CY - 6);
  }

  // logit-lens: DECAY VERTICES — an × on the exact ring where the running
  // prediction flipped, tied to the word it flipped to
  ctx.font = "9.5px IBM Plex Mono, monospace";
  for (const l of e.lens) {
    const pos = l.ring / (nRings - 1);
    if (pos > front) continue;
    const [vx, vy] = rimXY(e.angle, ringR(l.ring));
    ctx.strokeStyle = `rgba(199,228,255,${fade * 0.9})`;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(vx - 3.5, vy - 3.5); ctx.lineTo(vx + 3.5, vy + 3.5);
    ctx.moveTo(vx + 3.5, vy - 3.5); ctx.lineTo(vx - 3.5, vy + 3.5);
    ctx.stroke();
    const [x, y] = rimXY(e.angle + 0.13, ringR(l.ring));
    ctx.strokeStyle = `rgba(199,228,255,${fade * 0.35})`;
    ctx.beginPath(); ctx.moveTo(vx + 5, vy); ctx.lineTo(x - 3, y - 3); ctx.stroke();
    ctx.fillStyle = `rgba(199,228,255,${fade * 0.85})`;
    ctx.textAlign = "left";
    ctx.fillText((l.text || "").trim().slice(0, 10), x, y);
  }

  // escaping particle with a streak
  const pr = R0 + (R1 - R0) * front;
  const [px, py] = rimXY(e.angle, pr);
  const [qx, qy] = rimXY(e.angle, Math.max(R0, pr - R1 * 0.09));
  const grad = ctx.createLinearGradient(qx, qy, px, py);
  grad.addColorStop(0, "rgba(255,245,225,0)");
  grad.addColorStop(1, `rgba(255,245,225,${fade})`);
  ctx.strokeStyle = grad; ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(px, py); ctx.stroke();
  ctx.fillStyle = `rgba(255,248,232,${fade})`;
  ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2); ctx.fill();

  // once the newest event settles, everything on screen becomes clickable —
  // each element registers a hotspot that opens its own explainer card
  if (hold && !e.spotted && front >= 0.99) {
    e.spotted = true;
    hotspots = [{ x: px, y: py, kind: "exit", data: { text: e.text } }];
    for (let j = 0; j < Math.min(nRings, e.heat.length); j++) {
      if (e.heat[j] < 0.12) continue;
      const [cx3, cy3] = rimXY(e.angle, ringR(j));
      hotspots.push({ x: cx3, y: cy3, kind: "calo", data: { j, heat: e.heat[j] } });
    }
    for (const l of e.lens) {
      const [vx2, vy2] = rimXY(e.angle, ringR(l.ring));
      hotspots.push({ x: vx2, y: vy2, kind: "lens", data: l });
    }
    if (e.sink > 0.02)
      hotspots.push({ x: CX - R1 * (0.18 + 0.85 * e.sink), y: CY, kind: "sink", data: { sink: e.sink } });
    for (const j of e.jets || []) {
      if (!tokens[j.k]) continue;
      const [jx2, jy2] = rimXY(tokens[j.k].angle, R1 * 0.66);
      hotspots.push({ x: jx2, y: jy2, kind: "jet", data: { n: j.n, word: tokens[j.k].text } });
    }
  }

  ctx.restore();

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

// ------------------------------------------------------------- cosmic rays
function maybeCosmic(now) {
  if (now - lastEventAt < 4000 || cosmics.length > 1 || Math.random() > 0.012) return;
  const a1 = Math.random() * Math.PI * 2;
  const a2 = a1 + Math.PI * (0.7 + Math.random() * 0.6);
  cosmics.push({ a1, a2, t0: now, dur: 900 + Math.random() * 600 });
}
function drawCosmics(ctx, now) {
  cosmics = cosmics.filter((c) => now - c.t0 < c.dur);
  for (const c of cosmics) {
    const t = (now - c.t0) / c.dur, a = Math.sin(Math.PI * t) * 0.5;
    const [x1, y1] = rimXY(c.a1, R1 * 1.1), [x2, y2] = rimXY(c.a2, R1 * 1.1);
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.strokeStyle = `rgba(150,220,255,${a * 0.35})`;
    ctx.lineWidth = 1;
    const M = 26;
    ctx.beginPath();
    for (let i = 0; i <= M * Math.min(1, t * 1.4); i++) {
      const s = i / M, x = x1 + (x2 - x1) * s, y = y1 + (y2 - y1) * s;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }
}

// ------------------------- HEAD INSPECTOR (click a track tip) -------------
// Shows ONE attention head as what it is: a component of the model. Where it
// lives (its layer ring), what it reads right now (spokes to tokens, width =
// weight), and a plain-language diagnosis of its behaviour.
function headRole(row, n, kmax) {
  const last = n - 1;
  if (kmax === 0) return "parked on the start token, a resting head";
  if (kmax >= last - 1) return "a previous-word head, it tracks what was just said";
  let ent = 0, sum = 1e-9;
  for (let s = 0; s < n; s++) sum += row[s];
  for (let s = 0; s < n; s++) { const p = row[s] / sum; if (p > 1e-6) ent -= p * Math.log(p); }
  ent /= Math.log(n);
  if (ent > 0.75) return "a broad-context head, it skims the whole conversation";
  return "a lookup head, it fetches one specific earlier token";
}

function drawHeadInspector(ctx) {
  const A = window._lastAttn;
  if (!selHead || !A) return;
  const { l, h } = selHead;
  const row = A.a.subarray((l * A.H + h) * A.S, (l * A.H + h) * A.S + A.n);
  // veil
  ctx.save();
  ctx.fillStyle = "rgba(4,7,12,0.72)";
  ctx.fillRect(0, 0, W, H);
  // the head's home ring, highlighted — THIS is where it lives in the model
  const rr = ringR(Math.min(l, nRings - 1));
  ctx.strokeStyle = "rgba(255,179,71,0.9)"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.arc(CX, CY, rr, 0, Math.PI * 2); ctx.stroke();
  ctx.font = "10px IBM Plex Mono, monospace";
  ctx.fillStyle = "rgba(255,179,71,0.95)"; ctx.textAlign = "left";
  const [rx, ry] = rimXY(-Math.PI / 4, rr);
  ctx.fillText(`layer ${l + 1} · this head's home`, rx + 6, ry - 6);
  // spokes: where this head looks RIGHT NOW (query = the newest token)
  let mx = 1e-9, kmax = 0;
  for (let s = 0; s < A.n; s++) if (row[s] > mx) { mx = row[s]; kmax = s; }
  for (let s = 0; s < A.n; s++) {
    const w = row[s] / mx;
    if (w < 0.04 || !tokens[s]) continue;
    const [x2, y2] = rimXY(tokens[s].angle, R1 * 0.985);
    ctx.strokeStyle = trackColor(w, 0.12 + 0.85 * w);
    ctx.lineWidth = 0.6 + 3 * w;
    ctx.beginPath();
    const [x1, y1] = rimXY(tokens[s].angle, rr);
    ctx.moveTo(CX, CY); ctx.lineTo(x1, y1); ctx.lineTo(x2, y2);
    ctx.stroke();
    if (w > 0.3) {
      const [lx, ly] = rimXY(tokens[s].angle, R1 * 1.055);
      ctx.fillStyle = trackColor(w, 0.95);
      ctx.textAlign = Math.cos(tokens[s].angle) < 0 ? "right" : "left";
      ctx.fillText(`${(tokens[s].text || "").trim().slice(0, 12)} · ${(w * 100) | 0}%`, lx, ly);
    }
  }
  // explainer card — on phones it sits above the chat panel, on a backdrop
  const top = [...row.keys()].sort((a, b) => row[b] - row[a]).slice(0, 3)
    .map((s) => `“${(tokens[s]?.text || "").trim().slice(0, 10)}” ${(row[s] / mx * 100) | 0}%`).join("  ");
  ctx.textAlign = "left";
  const mobile = W <= 760;
  const bx = mobile ? 12 : 26, by = mobile ? cardTop(146) + 22 : H - 178;
  if (mobile) {
    ctx.fillStyle = "rgba(4,7,12,0.85)";
    ctx.fillRect(bx - 8, by - 22, Math.min(W - 8, 480), 146);
  }
  ctx.fillStyle = "rgba(255,179,71,0.95)";
  ctx.font = "700 13px IBM Plex Mono, monospace";
  ctx.fillText(`ATTENTION HEAD · layer ${l + 1}, head ${h + 1}`, bx, by);
  ctx.fillStyle = "rgba(199,228,255,0.92)";
  ctx.font = "11px IBM Plex Mono, monospace";
  ctx.fillText(`one of ${nRings}×${A.H} = ${nRings * A.H} heads in this model; each layer has ${A.H},`, bx, by + 20);
  ctx.fillText(`and each is a small pattern-matcher that decides, for every new`, bx, by + 34);
  ctx.fillText(`word, which earlier words to read. right now this one reads:`, bx, by + 48);
  ctx.fillStyle = "rgba(140,220,255,0.95)";
  ctx.fillText(top, bx, by + 68);
  ctx.fillStyle = "rgba(255,179,71,0.9)";
  ctx.fillText(`behaviour: ${headRole(row, A.n, kmax)}`, bx, by + 88);
  ctx.fillStyle = "rgba(122,168,204,0.6)";
  ctx.fillText("click anywhere to close", bx, by + 106);
  ctx.restore();
}

let holdBmp = null, holdFor = null;  // cached final frame of the frozen event

// Telefon: karta lezi ve spodku pasu komory (0.9*W, viz resize). Kdyz by
// zakryla vybrany bod, jde nahoru. Vraci horni hranu obdelniku karty.
function cardTop(h, py) {
  const band = W * 0.9;
  let top = band - 8 - h;
  if (py != null && py > top - 14) top = 8;
  return top;
}

// ---------------- ELEMENT EXPLAINERS (click anything glowing) --------------
const HINT = { exit: "the new token · click", calo: "calo cell · click", lens: "prediction flip · click",
               sink: "attention sink · click", jet: "jet · click", head: "attention head · click" };
const INFO = {
  exit: (d) => [`THE NEW TOKEN · “${(d.text || "").trim().slice(0, 12)}”`,
    "the white point is the word the model just picked.",
    "born in the collision, it climbed every layer and",
    "escaped through lm_head, straight into the chat."],
  calo: (d) => [`CALORIMETER CELL · layer ${d.j + 1}`,
    "each ring is one transformer layer. cell width shows how",
    "hard this layer reworked the new token's meaning",
    `(residual-stream energy). this cell: ${(d.heat * 100) | 0}% of max.`],
  lens: (d) => [`DECAY VERTEX · layer ${d.ring + 1}`,
    "logit lens: ask the model for its best guess after every",
    `layer. at this ring the guess flips to “${(d.text || "").trim().slice(0, 12)}”.`,
    "you are watching it change its mind mid-flight."],
  sink: (d) => [`MISSING ENERGY · ${(d.sink * 100) | 0}% to BOS`,
    "attention must sum to 100%, so heads park whatever they",
    "don't need on the very first token. it leaves the detector",
    "unseen. the neutrino of language models."],
  jet: (d) => [`JET · ${d.n} heads → “${(d.word || "").trim().slice(0, 12)}”`,
    `${d.n} attention heads slammed into the same earlier token`,
    "at once. collimated consensus: the whole model agrees",
    "that word matters for what it says next."],
};
function drawInfoCard(ctx) {
  if (!selInfo) return;
  ctx.save();
  // unmissable selection marker: pulsing double ring + a leader line down
  // to the explainer card, event-display style
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 260);
  ctx.strokeStyle = "rgba(255,179,71,0.95)"; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(selInfo.x, selInfo.y, 10 + 2 * pulse, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = `rgba(255,179,71,${0.25 + 0.3 * pulse})`; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(selInfo.x, selInfo.y, 19 + 4 * pulse, 0, Math.PI * 2); ctx.stroke();
  // kind "need": just the marker, the card is a DOM element (index.html)
  const lines = INFO[selInfo.kind]?.(selInfo.data);
  if (!lines) { ctx.restore(); return; }
  const mobile = W <= 760;
  const bx = mobile ? 12 : 26, by = mobile ? cardTop(108, selInfo.y) + 20 : H - 170;
  ctx.strokeStyle = "rgba(255,179,71,0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(selInfo.x, selInfo.y + 22);
  ctx.lineTo(bx + 150, by - 24);
  ctx.stroke();
  if (mobile) {
    ctx.fillStyle = "rgba(4,7,12,0.85)";
    ctx.fillRect(bx - 8, by - 20, Math.min(W - 8, 480), 108);
  }
  ctx.textAlign = "left";
  ctx.fillStyle = "rgba(255,179,71,0.95)";
  ctx.font = "700 13px IBM Plex Mono, monospace";
  ctx.fillText(lines[0], bx, by);
  ctx.fillStyle = "rgba(199,228,255,0.92)";
  ctx.font = "11px IBM Plex Mono, monospace";
  lines.slice(1).forEach((s, i) => ctx.fillText(s, bx, by + 20 + 14 * i));
  ctx.fillStyle = "rgba(122,168,204,0.6)";
  ctx.fillText("click anywhere else to close", bx, by + 26 + 14 * (lines.length - 1));
  ctx.restore();
}

function frame(now) {
  rctx.fillStyle = "rgba(4,7,12,0.012)";
  rctx.fillRect(0, 0, W, H);
  lctx.clearRect(0, 0, W, H);
  drawWire(lctx, now);
  maybeCosmic(now);
  drawCosmics(lctx, now);
  // the newest event survives its animation: it freezes into a static event
  // display, rendered ONCE into a cache and blitted — no per-frame retrace
  const newest = events[events.length - 1];
  events = events.filter((e) => now - e.t0 < EVENT_MS + BEAM_MS || e === newest);
  for (const e of events) {
    if (now - e.t0 < EVENT_MS + BEAM_MS) { drawEvent(lctx, e, now, rctx, e === newest); continue; }
    if (holdFor !== e) {
      holdFor = e;
      const dpr = devicePixelRatio || 1;
      if (!holdBmp) holdBmp = document.createElement("canvas");
      holdBmp.width = W * dpr; holdBmp.height = H * dpr;
      const hctx = holdBmp.getContext("2d");
      hctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawEvent(hctx, e, e.t0 + BEAM_MS + EVENT_MS, rctx, true);
    }
    lctx.drawImage(holdBmp, 0, 0, W, H);
  }
  // persistent, gently pulsing hit-points — the clickable heads stay visible
  // between collisions (they're the door into the model)
  if (!selHead && !selInfo) {
    const pulse = 0.6 + 0.4 * Math.sin(now / 380);
    for (const p of headHits) {
      lctx.fillStyle = trackColor(p.w, 0.35 + 0.45 * pulse);
      lctx.beginPath(); lctx.arc(p.x, p.y, 2.4 + 0.8 * pulse, 0, Math.PI * 2); lctx.fill();
    }
    const ex = hotspots.find((s) => s.kind === "exit");   // the new token breathes
    if (ex) {
      lctx.fillStyle = `rgba(255,248,232,${0.45 + 0.4 * pulse})`;
      lctx.beginPath(); lctx.arc(ex.x, ex.y, 2.8 + 1.2 * pulse, 0, Math.PI * 2); lctx.fill();
    }
    if (hoverPt) {                                        // name what's under the cursor
      lctx.strokeStyle = "rgba(255,255,255,0.55)"; lctx.lineWidth = 1;
      lctx.beginPath(); lctx.arc(hoverPt.x, hoverPt.y, 8, 0, Math.PI * 2); lctx.stroke();
      lctx.fillStyle = "rgba(199,228,255,0.92)";
      lctx.font = "10px IBM Plex Mono, monospace";
      lctx.textAlign = hoverPt.x > W * 0.55 ? "right" : "left";
      lctx.fillText(HINT[hoverPt.kind] || "click", hoverPt.x + (hoverPt.x > W * 0.55 ? -12 : 12), hoverPt.y - 10);
    }
  }
  drawHeadInspector(lctx);
  drawInfoCard(lctx);
  // the DOM readout sits where cards render on phones — fade it while open
  const dim = !!(selHead || selInfo);
  if (dim !== frame._dim) {
    frame._dim = dim;
    const r = document.getElementById("readout");
    if (r) { r.style.transition = "opacity .25s"; r.style.opacity = dim ? "0" : "1"; }
  }
  requestAnimationFrame(frame);
}
