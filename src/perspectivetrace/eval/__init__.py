"""Stage 6 evaluation suite: bootstrap CIs, counterfactual faithfulness, LLM judge, and paper figures."""

from perspectivetrace.eval.counterfactual import run_counterfactual_suite, select_eligible_case
from perspectivetrace.eval.figures import generate_all_figures
from perspectivetrace.eval.judge import correlate_judge_with_humans, run_llm_judge
from perspectivetrace.eval.metrics import (
    analyze_human_eval,
    bootstrap_ci,
    compare_generators,
    compute_front_and_proposal_metrics,
    compute_krippendorff_alpha,
    evaluate_run_log,
    export_hilt_error_table,
    paired_bootstrap_delta,
)

__all__ = [
    "analyze_human_eval",
    "bootstrap_ci",
    "compare_generators",
    "compute_front_and_proposal_metrics",
    "compute_krippendorff_alpha",
    "correlate_judge_with_humans",
    "evaluate_run_log",
    "export_hilt_error_table",
    "generate_all_figures",
    "paired_bootstrap_delta",
    "run_counterfactual_suite",
    "run_llm_judge",
    "select_eligible_case",
]
