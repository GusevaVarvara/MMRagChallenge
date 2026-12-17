import argparse
import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from challenge import read_jsonl, write_jsonl


@dataclass
class Config:
    chunk_words: int = 200
    chunk_overlap: int = 40
    chunk_source: str = "ocr"
    dense_model: str = "BAAI/bge-large-en-v1.5"
    dense_revision: str = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
    dense_prefix: str = "Represent this sentence for searching relevant passages: "
    dense_batch_size: int = 8
    dense_max_length: int = 512
    dense_agg: str = "max"
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_agg: str = "top2"
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_revision: str = "2cfc18c9415c912f9d8155881c133215df768a70"
    rerank_top_n: int = 30
    rerank_max_chunks: int = 6
    rerank_chunk_select: str = "hybrid"
    rerank_fuse_weight: float = 0.5
    rerank_batch_size: int = 16
    rerank_fp16: bool = False
    top_k: int = 5


def blocks_text(page):
    parts = []
    for block in page.get("blocks", []):
        text = (block.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def page_chunks(page, cfg):
    if cfg.chunk_source == "blocks":
        text = blocks_text(page)
    elif cfg.chunk_source == "ocr":
        text = page.get("ocr_text", "")
    elif cfg.chunk_source == "both":
        blocks = blocks_text(page)
        ocr = page.get("ocr_text", "").strip()
        text = blocks + ("\n" + ocr if ocr else "")
    else:
        raise ValueError(f"Неизвестный chunk_source: {cfg.chunk_source}")
    words = text.split()
    if not words:
        return [""]
    chunks = []
    step = max(1, cfg.chunk_words - cfg.chunk_overlap)
    start = 0
    while True:
        chunks.append(" ".join(words[start : start + cfg.chunk_words]))
        if start + cfg.chunk_words >= len(words):
            break
        start += step
    return chunks


def build_chunks(pages, cfg):
    rows = []
    for page in pages:
        for i, chunk in enumerate(page_chunks(page, cfg)):
            rows.append(
                {
                    "doc_id": page["doc_id"],
                    "page_id": page["page_id"],
                    "chunk_idx": i,
                    "text": chunk,
                }
            )
    return rows


TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does doing for from
    had has have having he her here hers herself him himself his how i if in into is
    it its itself just me more most my myself no nor not of off on once only or other
    our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until
    up very was we were what when where which while who whom why will with would you
    your yours yourself yourselves
    after again against all am any because before below between both down during each
    few further also about above now many much first second third one two three""".split()
)


def tokenize(text):
    tokens = []
    for token in TOKEN_RE.findall(text.lower()):
        if token in STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        tokens.append(token)
    return tokens


class BM25:
    def __init__(self, chunks, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = defaultdict(list)
        self.doc_stats = {}
        by_doc = defaultdict(list)
        for row in chunks:
            by_doc[row["doc_id"]].append(row)
        for doc_id, rows in by_doc.items():
            entries = []
            df = defaultdict(int)
            total_len = 0
            for row in rows:
                toks = tokenize(row["text"])
                tf = defaultdict(int)
                for t in toks:
                    tf[t] += 1
                entries.append((row["page_id"], row["chunk_idx"], dict(tf), len(toks)))
                total_len += len(toks)
                for t in tf:
                    df[t] += 1
            n = len(entries)
            avgdl = total_len / n if n else 1.0
            idf = {
                t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()
            }
            self.docs[doc_id] = entries
            self.doc_stats[doc_id] = (avgdl, idf)

    def chunk_scores(self, doc_id, question):
        if doc_id not in self.docs:
            return []
        avgdl, idf = self.doc_stats[doc_id]
        q_tokens = tokenize(question)
        k1, b = self.k1, self.b
        out = []
        for page_id, chunk_idx, tf, dl in self.docs[doc_id]:
            score = 0.0
            norm = k1 * (1 - b + b * dl / avgdl)
            for t in q_tokens:
                f = tf.get(t)
                if f:
                    score += idf.get(t, 0.0) * f * (k1 + 1) / (f + norm)
            out.append((page_id, chunk_idx, score))
        return out

    def query(self, doc_id, question, agg="max"):
        per_page = defaultdict(list)
        for page_id, _chunk_idx, score in self.chunk_scores(doc_id, question):
            per_page[page_id].append(score)
        result = {}
        for page_id, scores in per_page.items():
            if agg == "max":
                result[page_id] = max(scores)
            elif agg == "top2":
                result[page_id] = sum(sorted(scores, reverse=True)[:2])
            elif agg == "sum":
                result[page_id] = sum(scores)
            else:
                raise ValueError(f"Неизвестная агрегация BM25: {agg}")
        return result


class DenseEncoder:
    def __init__(self, model_name, revision=None, max_length=512, batch_size=8):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = AutoModel.from_pretrained(model_name, **kwargs)
        self.model.eval().to(self.device)
        self.max_length = max_length
        self.batch_size = batch_size

    def encode(self, texts, progress=False):
        import torch

        vectors = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                cls = self.model(**encoded).last_hidden_state[:, 0]
                vec = torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
            vectors.append(vec)
            if progress and (start // self.batch_size) % 10 == 0:
                print(f"  encoded {min(start + len(batch), total)}/{total}", flush=True)
        return np.vstack(vectors).astype(np.float32)

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


class CrossEncoderReranker:
    def __init__(self, model_name, revision=None, batch_size=16, fp16=False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
        self.model.eval().to(self.device)
        if fp16 and self.device == "cuda":
            self.model.half()
        self.batch_size = batch_size

    def score(self, question, passages):
        import torch

        scores = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            encoded = self.tokenizer(
                [question] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits.squeeze(-1)
                if logits.ndim > 1:
                    logits = logits[:, 1] if logits.shape[-1] == 2 else logits[:, 0]
                scores.extend(logits.float().cpu().tolist())
        return scores

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def rrf_fuse(rankings, weights, k=60):
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, page_id in enumerate(ranking, 1):
            scores[page_id] += weight / (k + rank)
    return scores


def rank_pages(score_map, top_k):
    items = sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))
    return [page_id for page_id, _ in items[:top_k]]


def dense_page_scores(chunk_vectors, chunk_pages, query_vector, agg="max"):
    similarities = chunk_vectors @ query_vector
    per_page = defaultdict(list)
    for page_id, sim in zip(chunk_pages, similarities):
        per_page[int(page_id)].append(float(sim))
    result = {}
    for page_id, sims in per_page.items():
        if agg == "max":
            result[page_id] = max(sims)
        elif agg == "top2":
            result[page_id] = sum(sorted(sims, reverse=True)[:2]) / 2
        elif agg == "sum":
            result[page_id] = sum(sims)
        else:
            raise ValueError(f"Неизвестная агрегация dense: {agg}")
    return result


def rerank_pages(reranker, question, doc_id, candidate_pages, page_to_chunks, max_chunks=4):
    passages = []
    owners = []
    for page_id in candidate_pages:
        for chunk in page_to_chunks.get((doc_id, page_id), [])[:max_chunks]:
            passages.append(chunk if chunk else "")
            owners.append(page_id)
    if not passages:
        return {}
    scores = reranker.score(question, passages)
    best = {}
    for page_id, score in zip(owners, scores):
        if page_id not in best or score > best[page_id]:
            best[page_id] = score
    return best


def select_chunks_for_rerank(retriever, doc_id, question, query_vector, max_chunks, mode="hybrid"):
    mask = retriever.chunk_doc_ids == doc_id
    page_ids = retriever.chunk_page_ids[mask]
    sims = retriever.chunk_vectors[mask] @ query_vector
    rows = [row for row, keep in zip(retriever.chunks, mask) if keep]
    bm25 = {(p, i): s for p, i, s in retriever.bm25.chunk_scores(doc_id, question)}
    per_page = defaultdict(list)
    for pid, row, sim in zip(page_ids, rows, sims):
        idx = row["chunk_idx"]
        per_page[int(pid)].append(
            {
                "idx": idx,
                "text": row["text"],
                "dense": float(sim),
                "bm25": bm25.get((int(pid), idx), 0.0),
            }
        )
    out = {}
    for pid, entries in per_page.items():
        if mode == "first":
            entries = sorted(entries, key=lambda e: e["idx"])
        elif mode == "dense":
            entries = sorted(entries, key=lambda e: -e["dense"])
        elif mode == "bm25":
            entries = sorted(entries, key=lambda e: -e["bm25"])
        elif mode == "hybrid":
            dense_rank = rank_pages({e["idx"]: e["dense"] for e in entries}, len(entries))
            bm25_rank = rank_pages({e["idx"]: e["bm25"] for e in entries}, len(entries))
            fused = rrf_fuse([dense_rank, bm25_rank], [1.0, 1.0], k=60)
            entries = sorted(entries, key=lambda e: -fused.get(e["idx"], 0.0))
        else:
            raise ValueError(f"Неизвестный способ отбора чанков: {mode}")
        out[(doc_id, pid)] = [e["text"] for e in entries[:max_chunks]]
    return out


class Retriever:

    def __init__(self, cfg, pages=None, cache_dir=None):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.pages = pages or []
        self.chunks = build_chunks(self.pages, cfg)
        self.bm25 = BM25(self.chunks, k1=cfg.bm25_k1, b=cfg.bm25_b)
        self.page_to_chunks = defaultdict(list)
        for row in self.chunks:
            self.page_to_chunks[(row["doc_id"], row["page_id"])].append(row["text"])
        self.dense = None
        self.chunk_vectors = None
        self.chunk_doc_ids = None
        self.chunk_page_ids = None


    def build_dense(self, encoder):
        start = time.perf_counter()
        texts = [row["text"] for row in self.chunks]
        self.chunk_vectors = encoder.encode(texts, progress=True)
        self.chunk_doc_ids = np.array([row["doc_id"] for row in self.chunks])
        self.chunk_page_ids = np.array([row["page_id"] for row in self.chunks])
        self.dense = encoder
        return time.perf_counter() - start

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            chunk_vectors=self.chunk_vectors,
            chunk_doc_ids=self.chunk_doc_ids,
            chunk_page_ids=self.chunk_page_ids,
            chunks=json.dumps(self.chunks, ensure_ascii=False),
            cfg=json.dumps(self.cfg.__dict__, ensure_ascii=False),
        )

    @classmethod
    def load(cls, path, cfg=None):
        with np.load(path, allow_pickle=False) as data:
            if cfg is None:
                stored = json.loads(str(data["cfg"]))
                known = set(Config.__dataclass_fields__)
                cfg = Config(**{k: v for k, v in stored.items() if k in known})
            chunks = json.loads(str(data["chunks"]))
            obj = cls.__new__(cls)
            obj.cfg = cfg
            obj.cache_dir = None
            obj.pages = []
            obj.chunks = chunks
            obj.bm25 = BM25(chunks, k1=cfg.bm25_k1, b=cfg.bm25_b)
            obj.page_to_chunks = defaultdict(list)
            for row in chunks:
                obj.page_to_chunks[(row["doc_id"], row["page_id"])].append(row["text"])
            obj.chunk_vectors = data["chunk_vectors"]
            obj.chunk_doc_ids = data["chunk_doc_ids"]
            obj.chunk_page_ids = data["chunk_page_ids"]
            obj.dense = None
        return obj


    def doc_chunks(self, doc_id):
        mask = self.chunk_doc_ids == doc_id
        return self.chunk_vectors[mask], self.chunk_page_ids[mask]

    def search_one(self, question, doc_id, encoder, reranker=None):
        cfg = self.cfg
        query_text = cfg.dense_prefix + question
        query_vector = encoder.encode([query_text])[0]
        vectors, page_ids = self.doc_chunks(doc_id)
        dense_scores = dense_page_scores(vectors, page_ids, query_vector, agg=cfg.dense_agg)
        bm25_scores = self.bm25.query(doc_id, question, agg=cfg.bm25_agg)
        all_pages = sorted(set(dense_scores) | set(bm25_scores))
        dense_rank = rank_pages(dense_scores, len(all_pages))
        bm25_rank = rank_pages({p: bm25_scores.get(p, 0.0) for p in all_pages}, len(all_pages))
        fused = rrf_fuse(
            [dense_rank, bm25_rank],
            [cfg.dense_weight, cfg.bm25_weight],
            k=cfg.rrf_k,
        )
        fused_rank = rank_pages(fused, len(all_pages))
        if reranker is not None and cfg.rerank_model:
            top_n = cfg.rerank_top_n if cfg.rerank_top_n > 0 else len(fused_rank)
            candidates = fused_rank[:top_n]
            if cfg.rerank_chunk_select == "first":
                page_to_chunks = self.page_to_chunks
            else:
                page_to_chunks = select_chunks_for_rerank(
                    self, doc_id, question, query_vector, cfg.rerank_max_chunks, cfg.rerank_chunk_select
                )
            rerank_scores = rerank_pages(
                reranker, question, doc_id, candidates, page_to_chunks, cfg.rerank_max_chunks
            )
            final = rank_pages(rerank_scores, len(rerank_scores))
            final += [p for p in fused_rank if p not in rerank_scores]
            if cfg.rerank_fuse_weight > 0 and len(final) > 1:
                chosen = final[: cfg.top_k]
                rr_fused = rrf_fuse(
                    [fused_rank, final], [1.0, cfg.rerank_fuse_weight], k=cfg.rrf_k
                )
                return rank_pages({p: rr_fused.get(p, 0.0) for p in chosen}, len(chosen))
        else:
            final = fused_rank
        return final[: cfg.top_k]


def load_pages(path="data/pages.jsonl", doc_ids=None):
    pages = list(read_jsonl(path))
    if doc_ids is not None:
        doc_ids = set(doc_ids)
        pages = [p for p in pages if p["doc_id"] in doc_ids]
    return pages


def cmd_index(args, cfg):
    started = time.perf_counter()
    pages = load_pages(args.pages, doc_ids=args.docs)
    retriever = Retriever(cfg, pages)
    encoder = DenseEncoder(
        cfg.dense_model,
        revision=cfg.dense_revision or None,
        max_length=cfg.dense_max_length,
        batch_size=cfg.dense_batch_size,
    )
    dense_seconds = retriever.build_dense(encoder)
    retriever.save(args.index)
    stats = {
        "device": encoder.device,
        "pages": len(pages),
        "chunks": len(retriever.chunks),
        "index_bytes": Path(args.index).stat().st_size,
        "seconds": time.perf_counter() - started,
        "dense_seconds": dense_seconds,
        "peak_vram_mib": encoder.peak_mib(),
    }
    print(json.dumps(stats, indent=2))


def cmd_search(args, cfg):
    retriever = Retriever.load(args.index, cfg)
    encoder = DenseEncoder(
        cfg.dense_model,
        revision=cfg.dense_revision or None,
        max_length=cfg.dense_max_length,
        batch_size=cfg.dense_batch_size,
    )
    reranker = None
    if cfg.rerank_model:
        reranker = CrossEncoderReranker(
            cfg.rerank_model,
            revision=cfg.rerank_revision or None,
            batch_size=cfg.rerank_batch_size,
            fp16=cfg.rerank_fp16,
        )
    questions = list(read_jsonl(f"data/{args.split}.jsonl"))
    predictions, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        page_ids = retriever.search_one(q["question"], q["doc_id"], encoder, reranker)
        predictions.append({"question_id": q["question_id"], "page_ids": page_ids})
        latencies.append(1000 * (time.perf_counter() - start))
    output = args.output or f"runs/{args.split}.jsonl"
    write_jsonl(output, predictions)
    lat = sorted(latencies)
    peak_vram = encoder.peak_mib()
    if reranker is not None:
        rp = reranker.peak_mib()
        if rp is not None and (peak_vram is None or rp > peak_vram):
            peak_vram = rp
    stats = {
        "device": encoder.device,
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": lat[math.ceil(0.95 * len(lat)) - 1],
        "peak_vram_mib": peak_vram,
    }
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--index", type=Path, default=Path("runs/index_hybrid.npz"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pages", default="data/pages.jsonl")
    parser.add_argument("--docs", nargs="*", help="ограничить документами (для отладки)")
    parser.add_argument("--chunk-words", type=int, default=Config.chunk_words)
    parser.add_argument("--chunk-overlap", type=int, default=Config.chunk_overlap)
    parser.add_argument("--chunk-source", choices=["blocks", "ocr", "both"], default=Config.chunk_source)
    parser.add_argument("--dense-model", default=Config.dense_model)
    parser.add_argument("--dense-batch-size", type=int, default=Config.dense_batch_size)
    parser.add_argument("--dense-agg", choices=["max", "top2", "sum"], default=Config.dense_agg)
    parser.add_argument("--bm25-agg", choices=["max", "top2", "sum"], default=Config.bm25_agg)
    parser.add_argument("--rerank-model", default=Config.rerank_model)
    parser.add_argument("--rerank-top-n", type=int, default=Config.rerank_top_n)
    parser.add_argument("--rerank-max-chunks", type=int, default=Config.rerank_max_chunks)
    parser.add_argument(
        "--rerank-chunk-select", choices=["first", "dense", "bm25", "hybrid"], default=Config.rerank_chunk_select
    )
    parser.add_argument("--rerank-fuse-weight", type=float, default=Config.rerank_fuse_weight)
    parser.add_argument("--rerank-fp16", action="store_true")
    parser.add_argument("--rerank-revision", default=None)
    parser.add_argument("--rrf-k", type=int, default=Config.rrf_k)
    parser.add_argument("--dense-weight", type=float, default=Config.dense_weight)
    parser.add_argument("--bm25-weight", type=float, default=Config.bm25_weight)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    cfg = Config(
        chunk_words=args.chunk_words,
        chunk_overlap=args.chunk_overlap,
        chunk_source=args.chunk_source,
        dense_model=args.dense_model,
        dense_batch_size=args.dense_batch_size,
        dense_agg=args.dense_agg,
        bm25_agg=args.bm25_agg,
        rerank_model="" if args.no_rerank else args.rerank_model,
        rerank_revision=(
            args.rerank_revision
            if args.rerank_revision is not None
            else (Config.rerank_revision if args.rerank_model == Config.rerank_model else "")
        ),
        rerank_top_n=args.rerank_top_n,
        rerank_max_chunks=args.rerank_max_chunks,
        rerank_chunk_select=args.rerank_chunk_select,
        rerank_fuse_weight=args.rerank_fuse_weight,
        rerank_fp16=args.rerank_fp16,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
    )
    if args.action == "index":
        cmd_index(args, cfg)
    else:
        cmd_search(args, cfg)


if __name__ == "__main__":
    main()
