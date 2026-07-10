// Browser-side model driver. Real mode: onnxruntime-web + the detector ONNX
// (logits + hidden norms + attention + logit lens for the LAST position, no KV
// cache — the model is tiny, we re-run the prefix each token). Demo mode: if
// ./model/ is absent, synthesizes plausible events so the chamber still fires.

const MAX_NEW = 80;
const TEMP = 0.8, TOPK = 40;

let sess = null, tok = null, meta = null, persona = "";

export async function initLLM({ onProgress } = {}) {
  persona = await fetch("./persona.md").then((r) => (r.ok ? r.text() : "")).catch(() => "");
  meta = await fetch("./model/meta.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!meta) return { demo: true, nLayers: 30, name: "demo" };

  onProgress?.(0.05, "loading runtime…");
  const ort = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.1/dist/ort.min.mjs");
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.1/dist/";
  // run inference in a worker — otherwise wasm blocks the main thread and
  // the chamber can't animate while the model thinks
  ort.env.wasm.proxy = true;

  onProgress?.(0.1, "downloading model…");
  const buf = await fetchProgress("./model/model_q8.onnx", (p) =>
    onProgress?.(0.1 + p * 0.7, `downloading model… ${(p * 100) | 0}%`));
  onProgress?.(0.82, "compiling…");
  sess = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });

  onProgress?.(0.9, "loading tokenizer…");
  const { AutoTokenizer, env } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.1");
  env.allowRemoteModels = false; env.allowLocalModels = true; env.localModelPath = "./model/";
  tok = await AutoTokenizer.from_pretrained("tokenizer");
  onProgress?.(1, "beam ready");
  window._ort = ort; window._sess = sess;
  return { demo: false, nLayers: meta.n_layers, name: meta.model.split("/").pop() };
}

async function fetchProgress(url, cb) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("model fetch failed");
  const total = +r.headers.get("Content-Length") || 0;
  const reader = r.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) cb(got / total);
  }
  const out = new Uint8Array(got);
  let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

function sample(logits, recent) {
  // repetition penalty — tiny models loop hard without it
  const seen = new Map();
  for (const t of recent) seen.set(t, (seen.get(t) || 0) + 1);
  for (const [t, c] of seen) {
    const p = Math.pow(1.35, Math.min(c, 4));
    logits[t] = logits[t] > 0 ? logits[t] / p : logits[t] * p;
  }
  // top-k / temperature
  const idx = [...logits.keys()].sort((a, b) => logits[b] - logits[a]).slice(0, TOPK);
  const mx = logits[idx[0]];
  const ws = idx.map((i) => Math.exp((logits[i] - mx) / TEMP));
  const sum = ws.reduce((a, b) => a + b, 0);
  let r = Math.random() * sum;
  for (let i = 0; i < idx.length; i++) { r -= ws[i]; if (r <= 0) return idx[i]; }
  return idx[0];
}

export async function chat(history, onToken) {
  if (!sess) return demoChat(history, onToken);
  try { return await realChat(history, onToken); }
  catch (e) { console.error("chat failed:", e, e?.stack); throw e; }
}

async function realChat(history, onToken) {
  // 512-token context: persona + chat + reply must all fit — carry only the
  // last exchange plus the new question
  const msgs = [{ role: "system", content: persona }, ...history.slice(-3)];
  let ids = (await tok.apply_chat_template(msgs, { add_generation_prompt: true, return_tensor: false }));
  if (Array.isArray(ids[0])) ids = ids[0];                  // some versions nest
  console.log("prompt ids:", ids.length);
  const eos = new Set([tok.eos_token_id ?? 2, ...(tok.special_tokens_map?.additional ?? [])]);
  const ort = window._ort;

  const S = meta.seq || 384;                                 // static graph length
  const promptLen = ids.length;
  let prevDecoded = "";                                      // UTF-8-safe streaming
  for (let step = 0; step < MAX_NEW; step++) {
    const n = ids.length;
    if (n >= S - 1) break;                                   // context full
    const padded = new BigInt64Array(S), maskA = new BigInt64Array(S);
    for (let i = 0; i < n; i++) { padded[i] = BigInt(ids[i]); maskA[i] = 1n; }
    const feed = {
      input_ids: new ort.Tensor("int64", padded, [1, S]),
      attention_mask: new ort.Tensor("int64", maskA, [1, S]),
    };
    const out = await sess.run(feed);
    const logits = out.logits.data;
    const next = sample(logits, ids.slice(promptLen));       // penalize only generated tokens
    if (eos.has(next)) break;
    ids = [...ids, next];
    // decode the WHOLE generated span and emit the diff — multi-byte chars
    // (ř, emoji) split across tokens stay intact
    let full = tok.decode(ids.slice(promptLen), { skip_special_tokens: true });
    // an incomplete UTF-8 tail decodes to U+FFFD; hold it back until the
    // next token completes the character
    while (full.endsWith("�")) full = full.slice(0, -1);
    const text = full.slice(prevDecoded.length);
    prevDecoded = full;
    if (!text) continue;

    // detector signals — only the first n positions are real
    const energy = Array.from(out.hidden_norms.data);
    const [L, Hh] = out.attn_last.dims;
    const a = out.attn_last.data;
    const mean = new Float32Array(n);                        // mean over layers+heads
    for (let l = 0; l < L; l++) for (let h = 0; h < Hh; h++)
      for (let s = 0; s < n; s++) mean[s] += a[(l * Hh + h) * S + s];
    let total = 0; for (let s = 0; s < n; s++) total += mean[s];
    const sink = total ? mean[0] / total : 0;                // BOS attention sink
    const order = [...mean.keys()].filter((k) => k > 0)      // tracks skip the sink
      .sort((x, y) => mean[y] - mean[x]).slice(0, 7);
    const wmax = mean[order[0]] || 1;
    const attn = order.map((k) => [k, mean[k] / wmax]);

    // PER-HEAD tracks: every (layer, head) is one particle — its target is the
    // token that head reads hardest (sink excluded), its weight that attention.
    // Heads converging on one token form a JET. All real measurements.
    const headTracks = [];
    for (let l = 0; l < L; l++) for (let h = 0; h < Hh; h++) {
      const base = (l * Hh + h) * S;
      let best = -1, bw = 0, sum = 1e-9;
      for (let s = 1; s < n; s++) {
        const v = a[base + s]; sum += v;
        if (v > bw) { bw = v; best = s; }
      }
      const w = bw / (sum + a[base]);                        // fraction incl. sink
      if (best > 0 && w > 0.08) headTracks.push([l, h, best, Math.min(1, w)]);
    }
    headTracks.sort((x, y) => y[3] - x[3]);
    if (headTracks.length > 150) headTracks.length = 150;
    // stash the full per-head attention rows for the click-a-head inspector
    window._lastAttn = { a: Float32Array.from(a), L, H: Hh, S, n };

    const lensIds = Array.from(out.lens_ids.data, Number);
    const lens = [];
    for (let l = 1; l < lensIds.length; l++)
      if (lensIds[l] !== lensIds[l - 1] && lens.length < 5)
        lens.push({ ring: l, text: tok.decode([lensIds[l]], { skip_special_tokens: true }) });

    const tokens = ids.map((i) => tok.decode([i], { skip_special_tokens: true }));
    onToken({ text, energy, attn, lens, tokens, sink, headTracks });
    // the persona asks for one short sentence; a 135M model won't obey a
    // prompt, so enforce it: stop at the first sentence end
    if (step >= 6 && /[.!?…]["”)]?\s*$/.test(full)) break;
    await new Promise((r) => setTimeout(r, 120));           // let the chamber breathe
  }
}

// ------------------------------ demo mode ------------------------------
const DEMO_REPLIES = [
  "She builds tools for looking inside language models. The site you are on is one of them, and every word I emit here is a real forward pass drawn as a collision.",
  "Kateřina works on interpretability: steering vectors, logit lens, attention maps. She likes systems you can see into, hence the detector.",
  "Ask her about brainscope: a live cross-section of a running model, layer by layer. This page is its little sibling wearing a particle-physics costume.",
];
let demoN = 0;
async function demoChat(history, onToken) {
  const reply = DEMO_REPLIES[demoN++ % DEMO_REPLIES.length];
  const words = reply.split(/(?<= )/);
  const allTokens = [];
  let e = 12;
  for (const w of words) {
    allTokens.push(w);
    e = Math.max(6, e + (Math.random() - 0.45) * 6);
    const energy = Array.from({ length: 30 }, (_, j) => e * (0.6 + 0.4 * Math.sin(j / 4 + demoN)) * (0.8 + Math.random() * 0.4));
    const attn = [];
    const n = allTokens.length;
    attn.push([0, 0.9]);                                    // the attention sink
    for (let i = 0; i < 5 && n > 2; i++) {
      const k = Math.max(0, n - 1 - ((Math.random() * Math.min(n, 12)) | 0));
      attn.push([k, 0.15 + Math.random() * 0.7]);
    }
    const lens = Math.random() < 0.4
      ? [{ ring: 8 + ((Math.random() * 18) | 0), text: w.trim() }] : [];
    // synthetic per-head tracks with 1-2 jets, so demo mode fires the full topology
    const headTracks = [];
    const jetTargets = [Math.max(1, n - 2 - ((Math.random() * 8) | 0)),
                        Math.max(1, ((Math.random() * n) | 0))];
    for (let l = 0; l < 30; l++) for (let h = 0; h < 9; h++) {
      const r = Math.random();
      if (r < 0.35) headTracks.push([l, h, jetTargets[0], 0.3 + Math.random() * 0.6]);
      else if (r < 0.5 && n > 3) headTracks.push([l, h, jetTargets[1], 0.2 + Math.random() * 0.5]);
      else if (r < 0.62 && n > 2) headTracks.push([l, h, 1 + ((Math.random() * (n - 1)) | 0), 0.1 + Math.random() * 0.3]);
    }
    onToken({ text: w, energy, attn, lens, tokens: [...allTokens], sink: 0.3 + Math.random() * 0.3, headTracks });
    await new Promise((r) => setTimeout(r, 95));
  }
}
