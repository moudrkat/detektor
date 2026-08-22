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
~265 MB, downloaded from the Hugging Face Space and cached by the browser.

## Nothing downloads until you ask for it

265 MB is not something to spend of a visitor's data plan before they have
asked a single question. So the page opens with **no model at all**:

- it replays `greeting.json` — **one real run, recorded once**, event by event
  through exactly the same rendering path the live model uses (same per-layer
  energies, same per-head tracks, same logit-lens flips). Nothing is
  synthesised; the readout says `RECORDED` and the question is shown next to
  the answer, so the page never passes a 135M model's guess off as its own
  description of itself.
- the weights arrive on the `download model` button — or on the first
  question, so nobody has to click twice.

**Re-recording the greeting:** open `index.html?record=1` (the model loads
immediately), then in the console:

    await window._many("who is Kateřina?", 10)   // 10 clean takes, fresh history each
    window._takes.map(t => t.text)               // read them, pick one
    // save window._takes[i].json as greeting.json  (window._dumpRec() downloads the last run)

A 135M model needs several takes before one comes out making sense. That is
the point of the page, not a defect of it.

## Files

- `index.html` — page, chat panel, status readout
- `detector.js` — canvas renderer (wireframe, events, residue)
- `llm.js` — onnxruntime-web driver + tokenizer; **demo mode** with synthetic
  events when `./model/` is absent (status shows DEMO)
- `greeting.json` — the recorded opening run (question + every collision event)
- `persona.md` — the system prompt about Kateřina (**edit the facts!**)
- `model/` — `model_q8.onnx`, `tokenizer/`, `meta.json` (not committed; produced
  by the export script, later hosted on HF)

## Dev

    python3 -m http.server 8080     # then http://localhost:8080

## Deploy

Hosted as a static Hugging Face Space: `Unt1l1f1nd/detektor`. Upload with
`huggingface_hub` (handles the 265 MB ONNX without git-lfs); GitHub carries the
code only — `model/` and `media/` are gitignored, except the demo GIF above.

⚠️ **Do not `git push` to the Space.** Its history and this repo's have
diverged (the Space carries `model/` under LFS, this repo does not), so a push
would delete the weights from the live site. Upload the changed files instead:

    python3 -c "
    from huggingface_hub import HfApi
    api = HfApi()
    for f in ['index.html', 'llm.js', 'detector.js', 'persona.md', 'greeting.json']:
        api.upload_file(path_or_fileobj=f, path_in_repo=f,
                        repo_id='Unt1l1f1nd/detektor', repo_type='space')
    "
