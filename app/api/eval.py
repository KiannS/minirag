import json
from pathlib import Path

from typing import List, Optional
from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger
from pydantic import BaseModel

router = APIRouter()

RESULTS_FILE = Path("results/chunking_results.json")
RESULTS_FILE.parent.mkdir(exist_ok=True)

_eval_running = False


class EvalRequest(BaseModel):
    strategies: list[str] = ["fixed_size", "recursive", "semantic"]
    golden_dataset_path: str = "eval/golden_dataset.json"


class EvalResult(BaseModel):
    strategy: str
    faithfulness: Optional[float]
    answer_relevancy: Optional[float]
    p50_latency_ms: Optional[float]
    num_questions: int
    error: Optional[str] = None


class EvalResponse(BaseModel):
    status: str
    results: Optional[List[EvalResult]] = None


@router.post("/run", response_model=EvalResponse)
def run_eval(req: EvalRequest, background_tasks: BackgroundTasks):
    """
    Run RAGAS evaluation across chunking strategies.
    Results saved to results/chunking_results.json.
    This runs in the background — poll /eval/latest for results.
    """
    global _eval_running
    if _eval_running:
        raise HTTPException(status_code=409, detail="Evaluation already running.")

    _eval_running = True
    background_tasks.add_task(_run_eval_task, req)
    return EvalResponse(status="started")


@router.get("/latest", response_model=EvalResponse)
def get_latest_results():
    """Return the most recent evaluation results."""
    global _eval_running
    if _eval_running:
        return EvalResponse(status="running")

    if not RESULTS_FILE.exists():
        return EvalResponse(status="no_results")

    data = json.loads(RESULTS_FILE.read_text())
    results = [EvalResult(**r) for r in data]
    return EvalResponse(status="done", results=results)


def _run_eval_task(req: EvalRequest):
    """Background task: runs ragas_runner for each strategy."""
    global _eval_running
    try:
        from eval.ragas_runner import run_ragas_for_strategy

        golden_path = Path(req.golden_dataset_path)
        if not golden_path.exists():
            raise FileNotFoundError(
                f"Golden dataset not found at {golden_path}. "
                "Please create eval/golden_dataset.json first."
            )

        golden = json.loads(golden_path.read_text())
        all_results = []

        for strategy in req.strategies:
            logger.info(f"Evaluating strategy: {strategy}")
            result = run_ragas_for_strategy(strategy, golden)
            all_results.append(result)
            logger.info(f"  {strategy}: faithfulness={result.get('faithfulness'):.3f}")

        RESULTS_FILE.write_text(json.dumps(all_results, indent=2))
        logger.info(f"Eval complete. Results saved to {RESULTS_FILE}")

    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        error_result = [{"strategy": s, "error": str(e)} for s in req.strategies]
        RESULTS_FILE.write_text(json.dumps(error_result, indent=2))
    finally:
        _eval_running = False
