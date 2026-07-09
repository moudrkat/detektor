# detektor — personal site as a collision chamber

A personal website that is a chat with a tiny open-source LLM (SmolLM2-135M)
running **entirely in the visitor's browser** — no API key, no server, static
hosting. The model's real internals render as a particle-detector event display:

- **one generated token = one collision event**
- **rings = the model's layers**; brightness of the arc = residual-stream norm ("energy deposit")
- **curved tracks = attention** from the new token back to earlier tokens (bend = the "magnetic field")
- **small ring labels = logit lens** — the token being "identified" layer by layer
- the finished token **escapes at the rim** with its label; old events leave a long-exposure residue

## How it runs with no key

The model is a custom ONNX export (`scratchpad/export_detector_onnx.py`) that
outputs, for the last position only: `logits`, per-layer `hidden_norms`,
last-token `attn`, and logit-lens top-1 per layer. No KV cache — the 135M model
just re-runs the prefix each token (fast enough in WASM). Weights are int8,
~140 MB, downloaded once from HuggingFace/static hosting and cached.

## Files

- `index.html` — page, chat panel, status readout
- `detector.js` — canvas renderer (wireframe, events, residue)
- `llm.js` — onnxruntime-web driver + tokenizer; **demo mode** with synthetic
  events when `./model/` is absent (status shows DEMO)
- `persona.md` — the system prompt about Kateřina (**edit the facts!**)
- `model/` — `model_q8.onnx`, `tokenizer/`, `meta.json` (not committed; produced
  by the export script, later hosted on HF)

## Dev

    python3 -m http.server 8080     # then http://localhost:8080

## Deploy

GitHub Pages (static). Put `model/` on a public HF repo and point `llm.js` at it
if the ONNX is too big for Pages (>100 MB file limit → HF hosting is the way).
