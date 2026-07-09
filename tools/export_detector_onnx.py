"""Export SmolLM2-135M-Instruct to ONNX with DETECTOR outputs.

No KV cache — one graph, full prefix each step (135M is small enough). For the
LAST position only, the graph emits everything the particle-detector viz needs:

  logits       [1, vocab]           - next-token distribution (the escaping particle)
  hidden_norms [n_layers+1]         - residual-stream L2 norm per layer (energy per ring)
  attn_last    [n_layers, heads, seq] - attention of the last token (tracks to earlier tokens)
  lens_ids     [n_layers]           - logit-lens top-1 token id per layer (particle ID per ring)
  lens_probs   [n_layers]           - its probability

Run:  python export_detector_onnx.py [--out DIR]
Then: quantize int8 with onnxruntime (done here too) -> ~<150 MB, browser-ready.
"""
import argparse, json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


SEQ = 384   # STATIC sequence length — inputs are always right-padded to this


class DetectorWrapper(torch.nn.Module):
    """Static-shape wrapper: inputs are always [1, SEQ] with an attention_mask
    marking the real tokens. Every shape is constant, so the legacy tracer has
    nothing to mis-bake — and wasm gets one fixed-size graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.lm_head = model.get_output_embeddings()
        self.norm = model.model.norm            # final RMSNorm, reused for the lens

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=True,
                         output_attentions=True,
                         use_cache=False)
        last = attention_mask.sum(dim=-1).long() - 1                   # index of last real token
        logits = out.logits[0, last, :]                                # [1, vocab]
        hs = torch.stack([h[0, last[0]] for h in out.hidden_states])   # [L+1, hidden]
        hidden_norms = hs.norm(dim=-1)                                 # [L+1]
        attn_last = torch.stack([a[0, :, last[0], :] for a in out.attentions])  # [L, heads, SEQ]
        lens_logits = self.lm_head(self.norm(hs[1:]))                  # [L, vocab]
        lens_probs, lens_ids = torch.softmax(lens_logits.float(), -1).max(-1)
        return logits, hidden_norms, attn_last, lens_ids, lens_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="detector_onnx")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    # untie lm_head from the embedding — the aliased weight confuses the ONNX
    # exporter's shape annotations (this was the root of the earlier failures)
    lm = model.get_output_embeddings()
    lm.weight = torch.nn.Parameter(lm.weight.detach().clone())
    model.config.tie_word_embeddings = False
    wrapper = DetectorWrapper(model).eval()

    raw = tok("Hello there, particle", return_tensors="pt").input_ids
    n = raw.shape[1]
    ids = torch.zeros(1, SEQ, dtype=torch.long); ids[0, :n] = raw[0]
    mask = torch.zeros(1, SEQ, dtype=torch.long); mask[0, :n] = 1
    with torch.no_grad():
        ref = wrapper(ids, mask)
    print("reference shapes:", [tuple(t.shape) for t in ref])

    onnx_fp32 = out / "model_fp32.onnx"
    torch.onnx.export(
        wrapper, (ids, mask), str(onnx_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits", "hidden_norms", "attn_last", "lens_ids", "lens_probs"],
        opset_version=17,                        # fully static shapes — no dynamic axes
    )
    print("exported ->", onnx_fp32, f"({onnx_fp32.stat().st_size/1e6:.0f} MB)")

    # strip recorded value_info shapes — tied embed/lm_head weights leave a
    # conflicting annotation that breaks the quantizer's shape inference
    import onnx as _onnx
    m = _onnx.load(str(onnx_fp32))
    del m.graph.value_info[:]
    _onnx.save(m, str(onnx_fp32))

    # int8 dynamic quantization for the browser
    from onnxruntime.quantization import quantize_dynamic, QuantType
    onnx_q8 = out / "model_q8.onnx"
    quantize_dynamic(str(onnx_fp32), str(onnx_q8), weight_type=QuantType.QInt8)
    print("quantized ->", onnx_q8, f"({onnx_q8.stat().st_size/1e6:.0f} MB)")

    # verify with onnxruntime
    import onnxruntime as ort
    import numpy as np
    sess = ort.InferenceSession(str(onnx_q8), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
    ref_next = int(ref[0].argmax()); got_next = int(np.argmax(got[0]))
    print("q8 next-token id:", got_next, "| fp32 ref:", ref_next,
          "| match:", got_next == ref_next)
    print("q8 hidden_norms head:", np.round(got[1][:5], 2).tolist())
    print("q8 lens ids tail:", got[3][-5:].tolist(),
          "->", [tok.decode([i]) for i in got[3][-5:].tolist()])

    # tokenizer files for the site
    tok.save_pretrained(out / "tokenizer")
    (out / "meta.json").write_text(json.dumps({
        "model": args.model,
        "n_layers": model.config.num_hidden_layers,
        "n_heads": model.config.num_attention_heads,
        "hidden": model.config.hidden_size,
        "vocab": model.config.vocab_size,
        "seq": SEQ,
        "chat_template": True,
    }, indent=1))
    print("tokenizer + meta saved. DONE")


if __name__ == "__main__":
    main()
