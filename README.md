# detektor — personal site as a collision chamber

**Live: https://unt1l1f1nd-detektor.static.hf.space**

![One question fired into the chamber: the model answers while its layers, attention heads and logit-lens flips render as a real collision — then the tracks get clicked and explain themselves.](media/detektor.gif)

A personal website that is a chat with a tiny open-source LLM (SmolLM2-135M)
running **entirely in the visitor's browser** — no API key, no server, static
hosting. The model's real internals render as a particle-detector event display:

- **one generated token = one collision event**
- **rings = the model's layers**; calorimeter cells at the event angle = per-layer residual-stream energy
- **curved tracks = attention heads**, one per (layer, head), ending on its layer's ring; straighter = stronger
- **× marks = logit lens** — the exact layer where the running prediction flips
- **dashed arrow = the attention sink**, drawn as missing energy escaping down the beamline
- the finished token **escapes at the rim**; the last event freezes for inspection
- everything is **clickable** — track tips open a per-head inspector, cells/arrows/dots explain themselves

## How it runs with no key

The model is a custom ONNX export (`tools/export_detector_onnx.py`) that
outputs, for the last position only: `logits`, per-layer `hidden_norms`,
last-token `attn`, and logit-lens top-1 per layer. No KV cache — the 135M model
just re-runs the prefix each token (fast enough in WASM). Weights are int8,
~265 MB, downloaded once from the Hugging Face Space and cached by the browser.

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

Hosted as a static Hugging Face Space: `Unt1l1f1nd/detektor`. Upload with
`huggingface_hub` (handles the 265 MB ONNX without git-lfs); GitHub carries the
code only — `model/` and `media/` are gitignored, except the demo GIF above.
