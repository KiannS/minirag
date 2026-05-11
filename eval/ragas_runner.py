"""
RAGAS evaluation runner.

Measures two metrics:
  - Faithfulness: Does the answer only contain claims supported by the retrieved context?
  - Answer Relevancy: Is the answer relevant to the question asked?

Both are scored 0.0–1.0 (higher is better).

Usage:
    python -m eval.ragas_runner --strategy recursive
    python -m eval.ragas_runner --all
"""

import json
import statistics
import time
from pathlib import Path
from typing import Any

import requests
from loguru import logger


GOLDEN_PATH = Path("eval/golden_dataset.json")
RESULTS_PATH = Path("results/chunking_results.json")
API_BASE = "http://localhost:8000"


def query_api(question: str, strategy: str) -> dict:
    """Hit the /query endpoint and return the response."""
    resp = requests.post(
        f"{API_BASE}/query",
        json={"question": question, "chunk_strategy": strategy},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def run_ragas_for_strategy(strategy: str, golden: list[dict]) -> dict:
    """
    Run RAGAS evaluation for one chunking strategy.

    Args:
        strategy: "fixed_size", "recursive", or "semantic"
        golden: List of {question, ground_truth} dicts

    Returns:
        Dict with strategy name and RAGAS metric scores
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy

    questions = []
    answers = []
    contexts = []
    ground_truths = []
    latencies = []

    logger.info(f"Running queries for strategy: {strategy}")
    for item in golden:
        question = item["question"]
        ground_truth = item["ground_truth"]

        try:
            t0 = time.perf_counter()
            result = query_api(question, strategy)
            latency_ms = (time.perf_counter() - t0) * 1000

            answer = result.get("answer", "")
            citations = result.get("citations", [])
            context_texts = [c["text"] for c in citations]

            questions.append(question)
            answers.append(answer)
            contexts.append(context_texts)
            ground_truths.append(ground_truth)
            latencies.append(latency_ms)

        except Exception as e:
            logger.warning(f"Query failed for '{question[:50]}...': {e}")
            questions.append(question)
            answers.append("")
            contexts.append([""])
            ground_truths.append(ground_truth)
            latencies.append(0)

    # Build RAGAS dataset
    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    logger.info(f"Running RAGAS metrics for {strategy}...")
    try:
        scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
        faithfulness_score = float(scores["faithfulness"])
        relevancy_score = float(scores["answer_relevancy"])
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        faithfulness_score = None
        relevancy_score = None

    p50 = statistics.median(latencies) if latencies else None

    return {
        "strategy": strategy,
        "faithfulness": faithfulness_score,
        "answer_relevancy": relevancy_score,
        "p50_latency_ms": round(p50, 1) if p50 else None,
        "num_questions": len(golden),
        "error": None,
    }


def run_all(strategies: list[str] | None = None, golden_path: Path = GOLDEN_PATH):
    """Run evaluation for all strategies and save results."""
    if strategies is None:
        strategies = ["fixed_size", "recursive", "semantic"]

    if not golden_path.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {golden_path}\n"
            "Create eval/golden_dataset.json with 20-30 Q&A pairs."
        )

    golden = json.loads(golden_path.read_text())
    logger.info(f"Loaded {len(golden)} golden Q&A pairs")

    results = []
    for strategy in strategies:
        result = run_ragas_for_strategy(strategy, golden)
        results.append(result)
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy}")
        print(f"  Faithfulness:     {result['faithfulness']:.3f}")
        print(f"  Answer Relevancy: {result['answer_relevancy']:.3f}")
        print(f"  P50 Latency:      {result['p50_latency_ms']:.0f}ms")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {RESULTS_PATH}")

    # Print comparison table
    print("\n" + "="*65)
    print(f"{'Strategy':<15} {'Faithfulness':>14} {'Relevancy':>12} {'P50 Latency':>12}")
    print("-"*65)
    for r in results:
        f = f"{r['faithfulness']:.3f}" if r['faithfulness'] is not None else "—"
        rel = f"{r['answer_relevancy']:.3f}" if r['answer_relevancy'] is not None else "—"
        lat = f"{r['p50_latency_ms']:.0f}ms" if r['p50_latency_ms'] is not None else "—"
        print(f"{r['strategy']:<15} {f:>14} {rel:>12} {lat:>12}")
    print("="*65)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument(
        "--strategy",
        choices=["fixed_size", "recursive", "semantic"],
        help="Run for a single strategy",
    )
    parser.add_argument("--all", action="store_true", help="Run all three strategies")
    args = parser.parse_args()

    if args.strategy:
        golden = json.loads(GOLDEN_PATH.read_text())
        result = run_ragas_for_strategy(args.strategy, golden)
        print(json.dumps(result, indent=2))
    else:
        run_all()
