"""Метрики dev, локальная проверка формата test и закрытая оценка."""

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction

from challenge import page_catalog, read_jsonl, validate


def metrics(relevant, ranked):
    gold = set(relevant)
    ranks = [r for r, page in enumerate(ranked[:5], 1) if page in gold]
    dcg = math.fsum(1 / math.log2(r + 1) for r in ranks)
    ideal = math.fsum(1 / math.log2(r + 1) for r in range(1, min(5, len(gold)) + 1))
    return {
        "recall@5": Fraction(len(ranks), len(gold)),
        "ndcg@5": dcg / ideal,
        "mrr@5": 1 / ranks[0] if ranks else 0,
        "all_evidence@5": int(len(ranks) == len(gold)),
    }


def average(rows):
    return {
        "count": len(rows),
        **{
            key: (
                float(sum(row[key] for row in rows) / len(rows))
                if key == "recall@5"
                else math.fsum(row[key] for row in rows) / len(rows)
            )
            for key in rows[0]
        },
    }


def evaluate(questions, predictions, catalog):
    answers = validate(questions, predictions, catalog)
    if "relevant" not in questions[0]:
        return {"valid": True, "count": len(answers)}
    by_category = defaultdict(list)
    scores = []
    for q in questions:
        if not q["relevant"] or not set(q["relevant"]) <= catalog[q["doc_id"]]:
            raise ValueError(f"Некорректная разметка {q['question_id']}")
        score = metrics(q["relevant"], answers[q["question_id"]])
        by_category[q["category"]].append(score)
        scores.append(score)
    return {
        "overall": average(scores),
        "categories": {k: average(v) for k, v in sorted(by_category.items())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    parser.add_argument("--questions", default="data/dev.jsonl")
    parser.add_argument("--pages", default="data/pages.jsonl")
    args = parser.parse_args()
    try:
        result = evaluate(
            list(read_jsonl(args.questions)), read_jsonl(args.predictions), page_catalog(args.pages)
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
