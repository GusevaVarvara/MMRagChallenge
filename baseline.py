"""Индексация OCR и поиск внутри документа с помощью BGE."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from challenge import read_jsonl, write_jsonl

MODEL = "BAAI/bge-large-en-v1.5"
REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    def __init__(self, model_dir=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir or MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(model_dir or MODEL, revision=REVISION)
        self.model.eval().to(self.device)

    def encode(self, texts):
        import torch

        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            cls = self.model(**batch).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()

    def peak_mib(self):
        import torch

        if self.device == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
        return None


def build_index(encoder, pages, index, batch_size=4):
    if batch_size <= 0 or Path(index).suffix != ".npz":
        raise ValueError("Нужны положительный batch_size и имя индекса с расширением .npz")
    start = time.perf_counter()
    rows = list(read_jsonl(pages))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ocr_text"]))
    batches = []
    for pos in range(0, len(rows), batch_size):
        ids = order[pos : pos + batch_size]
        batches.append(encoder.encode([rows[i]["ocr_text"] for i in ids]))
        if pos % (batch_size * 10) == 0:
            print(
                f"{pos + len(ids)}/{len(rows)} pages, {time.perf_counter() - start:.1f} s",
                flush=True,
            )
    index = Path(index)
    index.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        index,
        vectors=np.vstack(batches)[np.argsort(order)],
        docs=[r["doc_id"] for r in rows],
        pages=[r["page_id"] for r in rows],
    )
    return {
        "device": encoder.device,
        "pages": len(rows),
        "index_bytes": index.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": encoder.peak_mib(),
    }


def predict(encoder, index, questions, output):
    with np.load(index) as f:
        docs, pages, vectors = f["docs"], f["pages"], f["vectors"]
    predictions, latencies = [], []
    for q in read_jsonl(questions):
        start = time.perf_counter()
        query = encoder.encode([PREFIX + q["question"]])[0]
        ids = np.flatnonzero(docs == q["doc_id"])
        if not len(ids):
            raise ValueError(f"Документ отсутствует в индексе: {q['doc_id']}")
        scores = vectors[ids] @ query
        best = ids[np.lexsort((pages[ids], -scores))[:5]]
        predictions.append({"question_id": q["question_id"], "page_ids": pages[best].tolist()})
        latencies.append(1000 * (time.perf_counter() - start))
    write_jsonl(output, predictions)
    return {
        "device": encoder.device,
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--index", type=Path, default=Path("runs/index.npz"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoder = Encoder(args.model_dir)
    if args.action == "index":
        stats = build_index(encoder, "data/pages.jsonl", args.index, args.batch_size)
    else:
        stats = predict(
            encoder,
            args.index,
            f"data/{args.split}.jsonl",
            args.output or f"runs/{args.split}.jsonl",
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
