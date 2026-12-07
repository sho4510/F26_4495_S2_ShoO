"""Bounded optimize -> targeted specification repair -> optimize feedback."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime

from Implementation.src.candidates.job_control import JobCancelled, JobDeadlineExceeded
from Implementation.src.optimizer.nsga2_optimizer import PoolOptimizationRunner


ACTIVE_WORKFLOW_STATES = {"QUEUED", "OPTIMIZING", "REFINING"}


def _now():
    return datetime.now(UTC).isoformat()


def _digest(pool):
    def stable_evidence(value):
        # Fetch timestamps alone do not establish new information, but evidence
        # provenance, identity and prediction changes can alter verification.
        if isinstance(value, dict):
            return {key: stable_evidence(item) for key, item in value.items()
                    if key not in {"retrieved_at", "updated_at", "observed_at"}}
        if isinstance(value, list):
            return [stable_evidence(item) for item in value]
        return value
    return hashlib.sha256(json.dumps([
        {"id": row.get("id"), "features": row.get("features"), "identifiers": row.get("identifiers"),
         "compatibility_evidence": stable_evidence(row.get("compatibility_evidence")),
         "sanitization_issues": stable_evidence(row.get("sanitization_issues")),
         "predictions": stable_evidence(row.get("predictions")),
         "specification_status": row.get("specification_status"),
         "offers": [{key: offer.get(key) for key in ("url", "merchant", "price", "currency", "currency_source",
                    "price_source", "price_confirmation", "identity_verified", "availability", "condition")}
                    for offer in row.get("offers", [])]}
        for row in pool.get("candidates", [])
    ], sort_keys=True, default=str).encode()).hexdigest()


def refinement_focus(result):
    """Map promising build issues and blocked faster parts to exact candidate IDs."""
    focus = {}
    # Repair performance-blocking inputs before secondary fit measurements so
    # a small shared request budget can expand the useful CPU/GPU search pool.
    for target in sorted(result.get("blocked_component_targets", []),
                         key=lambda row: len(row.get("fields") or [])):
        identity = target.get("candidate_id")
        if identity:
            focus.setdefault(identity, set()).update(target.get("fields") or ["priced_offer"])
    for target in result.get("enrichment_targets", []):
        for component in target.get("components", []):
            identity = component.get("candidate_id")
            if identity:
                focus.setdefault(identity, set()).update(component.get("fields", []))
    return {identity: sorted(fields) for identity, fields in focus.items() if fields}


class RecommendationWorkflow:
    def __init__(self, store, registry, plan_factory, builder_factory, *, supplement_limit=16):
        self.store, self.registry = store, registry
        self.plan_factory, self.builder_factory = plan_factory, builder_factory
        self.supplement_limit = min(16, max(0, supplement_limit))

    def _write(self, origin, value):
        value["updated_at"] = _now()
        self.store._write(self.store.directory(origin) / "workflow_status.json", value)

    def run(self, pool_id, settings, *, job_control):
        original_status = self.store.read_optimization_status(pool_id)
        workflow = {**original_status, "status": "OPTIMIZING", "phase": "optimizing",
            "refinement": {"round": 0, "max_rounds": min(2, settings.get("max_refinement_rounds", 2)),
                "targets_count": 0, "provider_calls": 0, "remaining_calls": self.supplement_limit,
                "status": "pending", "reason": ""}}
        self._write(pool_id, workflow)
        current = pool_id
        latest_result = None
        used = 0
        try:
            plan = json.loads((self.store.directory(pool_id) / "plan.json").read_text())
            self.supplement_limit = min(self.supplement_limit,
                max(0, int(plan.get("enrichment_budget_limit", self.supplement_limit))))
            source_status = self.store.read_status(pool_id)
            if "enrichment_budget_limit" in plan:
                used = int(plan.get("enrichment_spent_before", 0)) + int(
                    source_status.get("enrichment_usage", {}).get("new_provider_calls",
                    source_status.get("commercial_fallback", {}).get("new_calls", 0)))
            used = min(self.supplement_limit, max(0, used))
            no_progress = False
            paid_blocked = False
            for round_number in range(workflow["refinement"]["max_rounds"] + 1):
                job_control.checkpoint("optimizing")
                workflow.update(status="OPTIMIZING", phase="optimizing", effective_pool_id=current)
                workflow["refinement"].update(round=round_number, provider_calls=used,
                    remaining_calls=0 if paid_blocked else max(0, self.supplement_limit-used))
                self._write(pool_id, workflow)
                if current != pool_id:
                    self.store.create_optimization(current, settings)
                    self.registry.register(current, "optimization")
                    child_job = self.store.read_optimization_status(current)
                    child_job.update(control_pool_id=pool_id, control_stage="optimization")
                    self.store.write_optimization_status(current, child_job)
                PoolOptimizationRunner(self.store).run(current, settings, job_control=job_control)
                run_status = self.store.read_optimization_status(current)
                if run_status["status"] in {"FAILED", "INTERRUPTED", "CANCELLED"}:
                    self._finish(pool_id, current, workflow, run_status, latest_result)
                    return
                latest_result = self.store.read_optimization(current)
                focus = refinement_focus(latest_result)
                reason = (
                    "Automatic specification refinement is disabled." if not settings.get("refine_missing", True) else
                    "No unresolved automatically retrievable targets remain." if not focus else
                    "The last check added no new product facts; manual review or another source is needed." if no_progress else
                    "The refinement-round limit was reached." if round_number >= workflow["refinement"]["max_rounds"] else "")
                if reason:
                    workflow["refinement"].update(status="finished", reason=reason)
                    break
                remaining = 0 if paid_blocked else max(0, self.supplement_limit-used)
                source_pool = self.store.read_pool(current)
                repair_plan = self.plan_factory(source_pool, latest_result, focus, remaining, used, round_number+1)
                repair_plan["workflow_parent"] = pool_id
                child = self.store.create(repair_plan)["pool_id"]
                self.registry.register(child, "collection")
                child_job = self.store.read_status(child)
                child_job.update(control_pool_id=pool_id, control_stage="optimization")
                self.store.write_status(child, child_job)
                workflow.update(status="REFINING", phase="targeted_specification_repair", effective_pool_id=child)
                workflow["refinement"].update(round=round_number+1, targets_count=len(focus),
                    provider_calls=used, remaining_calls=remaining, status="checking",
                    reason="Checking missing facts for stronger candidate builds; known incompatible combinations are replaced by the optimizer.")
                self._write(pool_id, workflow)
                before = _digest(source_pool)
                builder = self.builder_factory(repair_plan, job_control)
                builder.build(child, repair_plan)
                child_status = self.store.read_status(child)
                spent = int(child_status.get("enrichment_usage", {}).get("new_provider_calls",
                    child_status.get("api_calls", {}).get("provider_request_attempts", 0)))
                used = min(self.supplement_limit, used+max(0, spent))
                paid_blocked = paid_blocked or bool(child_status.get("enrichment_usage", {}).get("provider_blocked")) or any(
                    row.get("code") in {"SEARCH_AUTHENTICATION_FAILED", "SEARCH_QUOTA_EXCEEDED"}
                    for row in child_status.get("errors", []) if isinstance(row, dict))
                workflow["refinement"].update(provider_calls=used,
                    remaining_calls=0 if paid_blocked else max(0, self.supplement_limit-used),
                    provider_blocked=paid_blocked)
                job_control.checkpoint("checking_repair_result")
                if child_status["status"] in {"FAILED", "CANCELLED", "INTERRUPTED"}:
                    workflow["refinement"].update(status="finished", reason=child_status.get("message", "Specification check stopped; previous candidates are retained."))
                    break
                no_progress = before == _digest(self.store.read_pool(child))
                current = child
            self._finish(pool_id, current, workflow,
                self.store.read_optimization_status(current), latest_result)
        except (JobCancelled, JobDeadlineExceeded) as exc:
            terminal = "CANCELLED" if isinstance(exc, JobCancelled) else "INTERRUPTED"
            workflow["refinement"].update(status="stopped", reason=str(exc))
            self._finish(pool_id, current, workflow,
                {"status": terminal, "message": str(exc), "retryable": True,
                 "error_code": "JOB_CANCELLED" if terminal == "CANCELLED" else "JOB_DEADLINE_EXCEEDED"}, latest_result)
        except Exception:
            logging.getLogger(__name__).exception("Recommendation refinement failed for %s", pool_id)
            workflow["refinement"].update(status="finished", reason="The additional specification check failed; the last evaluated candidates remain available.")
            self._finish(pool_id, current, workflow,
                {"status": latest_result.get("status", "FAILED") if latest_result else "FAILED",
                 "message": workflow["refinement"]["reason"], "retryable": True}, latest_result)

    def _finish(self, origin, current, workflow, status, result):
        if status["status"] in {"FAILED", "CANCELLED", "INTERRUPTED"}:
            workflow["refinement"].update(status="stopped", reason=status.get("message", "The job stopped."))
        summary = dict(status)
        summary.update(pool_id=origin, phase="completed" if status["status"] in {"COMPLETED", "NO_FEASIBLE_BUILDS", "BLOCKED_MISSING_COMPONENT_CANDIDATES"} else "stopped",
            completed_at=_now(), updated_at=_now(), refinement=workflow["refinement"],
            effective_pool_id=(result or {}).get("pool_id", current))
        if result:
            result = {**result, "refinement": dict(workflow["refinement"])}
            target = result.get("pool_id") or current
            self.store.write_optimization(target, result)
            if target != origin:
                self.store.write_optimization(origin, result)
            summary["result_available"] = True
            summary["result_is_previous"] = status["status"] in {"FAILED", "CANCELLED", "INTERRUPTED"}
        else:
            summary["result_available"] = (self.store.directory(origin) / "optimization.json").is_file()
            summary["result_is_previous"] = summary["result_available"]
        self.store.write_optimization_status(origin, summary)
        workflow.update(summary)
        self._write(origin, workflow)
