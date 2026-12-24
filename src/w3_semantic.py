"""Week 3, step 3 (multi-encoder). Semantic channel with a SWAPPABLE encoder + CPU cost.

Encoders (all CPU):
  minilm      sentence-transformers/all-MiniLM-L6-v2   (22M, 384-d, mean-pooled)  [default]
  distilbert  distilbert-base-uncased                  (66M, 768-d, [CLS])  <- LogFusion-style
  bert        bert-base-uncased                        (110M, 768-d, [CLS]) <- LogFusion-style
  mpnet       sentence-transformers/all-mpnet-base-v2  (110M, 768-d, mean-pooled)

The [CLS] encoders match LogFusion's BERT [CLS] approach. Cache is per-encoder, so you can run
the model matrix / robustness with each and compare accuracy AND cost.

Prints a cost line (params, size, throughput, peak RAM) for the C3 cost-accuracy table.

Run:  python src/w3_semantic.py --model bert       (or minilm/distilbert/mpnet)
Then: MAILFUSION_ENCODER=bert python src/w3_bridge.py
      MAILFUSION_ENCODER=bert python src/w3_models.py
Output: w3_emb_<tag>.npy, w3_emb_keys.npy, reports[/..]/encoder_cost.csv (appended)
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from progress import Progress  # noqa: E402

PRESETS = {
    # tag: (HuggingFace name, backend)  — 'st' = sentence-transformers mean-pooled, 'cls' = raw [CLS]
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "st"),   # 22M, 384
    "berttiny": ("prajjwal1/bert-tiny", "cls"),                   # 4M, 128
    "albert": ("albert-base-v2", "cls"),                         # 12M, 768
    "distilbert": ("distilbert-base-uncased", "cls"),            # 66M, 768  (LogFusion-style)
    "bert": ("bert-base-uncased", "cls"),                        # 110M, 768 (LogFusion-style)
    "roberta": ("roberta-base", "cls"),                          # 125M, 768
    "modernbert": ("answerdotai/ModernBERT-base", "cls"),        # 150M, 768 (needs recent transformers)
    "bertlarge": ("bert-large-uncased", "cls"),                 # 340M, 1024 (cost ceiling)
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "st"),  # 110M, 768
}
# Some repos ship a broken/old tokenizer config; load the tokenizer from a known-good twin.
TOKENIZER_OVERRIDE = {
    "berttiny": "bert-base-uncased",   # bert-tiny uses the standard BERT vocab
}
def emb_path(tag: str, modeling_only: bool = False) -> Path:
    # modeling-only caches live in their OWN namespace (_mo) so they never collide with the
    # full-corpus caches used by the fusion analysis.
    if modeling_only:
        return config.PROC / f"w3_emb_{tag}_mo.npy"
    if tag == "minilm" and (config.PROC / "w3_emb.npy").exists() and \
            not (config.PROC / "w3_emb_minilm.npy").exists():
        return config.PROC / "w3_emb.npy"      # original full MiniLM run
    return config.PROC / f"w3_emb_{tag}.npy"


def keys_path(tag: str, modeling_only: bool = False) -> Path:
    if modeling_only:
        return config.PROC / f"w3_emb_keys_{tag}_mo.npy"
    if tag == "minilm" and (config.PROC / "w3_emb_keys.npy").exists() and \
            not (config.PROC / "w3_emb_keys_minilm.npy").exists():
        return config.PROC / "w3_emb_keys.npy"
    return config.PROC / f"w3_emb_keys_{tag}.npy"


def corpus_to_embed(eval_only: bool, modeling_only: bool = False, neg_sample: int = 0):
    if modeling_only:
        # Only the modelling-set emails. Optionally subsample negatives (keep ALL attacks) so the
        # encoder sweep runs in hours, not days — the comparison is consistent across encoders.
        d = pd.read_parquet(config.PROC / "w3_dataset.parquet", columns=["email_key", "body", "label"])
        n_neg = int((d["label"] == 0).sum())
        if neg_sample and n_neg > neg_sample:
            rng = np.random.default_rng(config.SEED)
            neg = d.index[d["label"] == 0].to_numpy()
            keep = np.concatenate([d.index[d["label"] == 1].to_numpy(),
                                   rng.choice(neg, neg_sample, replace=False)])
            d = d.loc[np.sort(keep)]
            print(f"  modeling-only sample: {int((d['label']==1).sum())} attacks + {neg_sample:,} negatives")
        return list(d["email_key"].astype(str)), list(d["body"].fillna(""))
    real = pd.read_parquet(config.MESSAGES_CLEAN,
                           columns=["email_key", "body_new", "is_bulk", "valid_date", "split"])
    real = real[real["valid_date"] & ~real["is_bulk"]]
    if eval_only:
        real = real[real["split"].isin(["history", "train", "val", "test", "test_shift"])]
    keys = list(real["email_key"].astype(str))
    texts = list(real["body_new"].fillna(""))
    apath = ca.ATTACKS.with_name("attacks_filled.parquet")
    if apath.exists():
        a = pd.read_parquet(apath)
        keys += [f"atk_{i}" for i in range(len(a))]
        texts += list(a["body_new"].fillna(""))
    return keys, texts


def build_st(name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    n_params = sum(p.numel() for p in model.parameters())

    def enc(chunk):
        return model.encode(chunk, show_progress_bar=False, normalize_embeddings=True)
    return enc, dim, n_params


def build_cls(name, max_len=128, tok_name=None):   # emails are short; 128 tokens ~halves CPU cost
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2)))
    tsrc = tok_name or name
    tok = None
    for kwargs in ({}, {"use_fast": False}):
        try:
            tok = AutoTokenizer.from_pretrained(tsrc, **kwargs)
            break
        except Exception:  # noqa: BLE001
            continue
    if tok is None and tok_name is None:
        # last resort: standard BERT tokenizer (works for most WordPiece models)
        try:
            tok = AutoTokenizer.from_pretrained("bert-base-uncased")
            print(f"  note: {name}'s tokenizer failed; using bert-base-uncased tokenizer.")
        except Exception:  # noqa: BLE001
            pass
    if tok is None:
        raise SystemExit(
            f"\n[skip {name}] its tokenizer could not be loaded.\n"
            f"  Try:  pip install sentencepiece tiktoken\n"
            f"  Continuing to the next encoder.\n")
    model = AutoModel.from_pretrained(name).eval()
    dim = model.config.hidden_size
    n_params = sum(p.numel() for p in model.parameters())

    def enc(chunk):
        with torch.no_grad():
            e = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            cls = torch.nn.functional.normalize(model(**e).last_hidden_state[:, 0, :], dim=1)
        return cls.cpu().numpy()
    return enc, dim, n_params


def embed_checkpointed(enc, dim, texts, tag, batch, save_every=5000):
    """Embed with periodic checkpoints so a crash resumes instead of restarting.
    Returns (embeddings, rows_done_this_run, seconds_this_run)."""
    import json
    import time
    n = len(texts)
    part = config.PROC / f"w3_emb_{tag}.partial.npy"
    meta = config.PROC / f"w3_emb_{tag}.partial.json"
    start, out = 0, None
    if part.exists() and meta.exists():
        md = json.loads(meta.read_text())
        if md.get("n") == n and md.get("dim") == dim and md.get("tag") == tag:
            out = np.load(part)
            start = int(md.get("done", 0))
            print(f"  resuming {tag} from row {start:,}/{n:,}")
    if out is None:
        out = np.zeros((n, dim), dtype=np.float32)
        start = 0
    bar = Progress(n, f"Embedding {tag}", every=batch)
    bar.n = start                      # show the bar from the resume point
    bar._render()                       # paint a line immediately (don't wait for first batch)
    t0, rows0, last = time.time(), start, start
    for i in range(start, n, batch):
        c = texts[i:i + batch]
        out[i:i + len(c)] = enc(c)
        done = i + len(c)
        bar.update(len(c))
        if done - last >= save_every:
            np.save(part, out)
            meta.write_text(json.dumps({"n": n, "dim": dim, "tag": tag, "done": done}))
            last = done
    bar.close()
    secs = time.time() - t0
    # clean up checkpoint on success
    for f in (part, meta):
        if f.exists():
            f.unlink()
    return out, (n - rows0), secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(PRESETS), default="minilm")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--modeling-only", action="store_true",
                    help="embed only the modelling-set emails (fast; content channel only, no bridge)")
    ap.add_argument("--save-every", type=int, default=5000, help="checkpoint every N rows")
    ap.add_argument("--neg-sample", type=int, default=20000,
                    help="modeling-only: embed all attacks + N sampled negatives (0 = all)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    name, kind = PRESETS[a.model]
    out_path = emb_path(a.model, a.modeling_only)
    if out_path.exists() and not a.force:
        print(f"{out_path} exists; use --force.")
        return
    keys, texts = corpus_to_embed(a.eval_only, a.modeling_only, a.neg_sample)
    ckpt_tag = f"{a.model}_mo" if a.modeling_only else a.model
    print(f"Embedding {len(keys):,} emails with {name} ({kind}) on CPU "
          f"(checkpoint every {a.save_every:,} rows; safe to Ctrl+C and rerun)...")

    if kind == "st":
        enc, dim, n_params = build_st(name)
    else:
        enc, dim, n_params = build_cls(name, tok_name=TOKENIZER_OVERRIDE.get(a.model))
    emb, rows_run, secs = embed_checkpointed(enc, dim, texts, ckpt_tag, batch=128 if kind == "cls" else 256,
                                             save_every=a.save_every)
    np.save(out_path, emb)
    np.save(keys_path(a.model, a.modeling_only), np.array(keys, dtype=object))

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB->MB on Linux
    thr = rows_run / secs if secs else 0
    cost = {
        "encoder": a.model, "hf_name": name, "params_M": round(n_params / 1e6, 1),
        "dim": emb.shape[1], "n_emails": len(texts), "encode_sec": round(secs, 1),
        "emails_per_sec": round(thr, 1), "ms_per_email": round(1000 / thr, 2) if thr else None,
        "peak_ram_MB": round(peak_mb, 0),
    }
    print("\nCOST:", cost)
    cc = config.REPORTS / "encoder_cost.csv"
    pd.DataFrame([cost]).to_csv(cc, mode="a", header=not cc.exists(), index=False)
    print(f"Saved {emb.shape} -> {out_path}; cost appended to {cc}")


if __name__ == "__main__":
    main()
