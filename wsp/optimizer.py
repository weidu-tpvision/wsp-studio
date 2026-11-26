from __future__ import annotations

import json
import math
import os
import queue
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from wsp.backends.base import StudentBackend
from wsp.sandbox import SandboxedKernel
from wsp.types import (
    Example,
    MetricFn,
    RunResult,
    TurnRecord,
)
from wsp.writers.base import WriterLLM, parse_writer_response


DEFAULT_MAX_TURNS = 100
DEFAULT_SEARCH_TIMEOUT_SEC = 900.0


def _generate_before(
    writer: WriterLLM, system_prompt: str, messages: list[dict[str, Any]], deadline: float
) -> str | None:
    result: queue.Queue[str | Exception] = queue.Queue(maxsize=1)

    def generate() -> None:
        if time.monotonic() >= deadline:
            return
        try:
            result.put(writer.generate(system_prompt, messages))
        except Exception as exc:
            result.put(exc)

    if time.monotonic() >= deadline:
        return None
    threading.Thread(target=generate, daemon=True).start()
    try:
        reply = result.get(timeout=max(0.0, deadline - time.monotonic()))
    except queue.Empty:
        return None
    if isinstance(reply, Exception):
        raise reply
    return reply


def split_dataset(
    dataset: list[Example],
    holdout_ratio: float = 0.25,
    val_ratio: float = 0.25,
    seed: int = 42,
    *,
    trainset: list[Example] | None = None,
    holdout: list[Example] | None = None,
    valset: list[Example] | None = None,
) -> tuple[list[Example], list[Example], list[Example]]:
    """Build nonempty, disjoint splits, preserving explicitly supplied examples."""
    splits = {"trainset": trainset, "holdout": holdout, "valset": valset}
    used_ids: set[str] = set()
    for name, examples in splits.items():
        if examples is None:
            continue
        if not examples:
            raise ValueError(f"{name} must contain at least one example.")
        for example in examples:
            if example.id in used_ids:
                raise ValueError(f"Example ID {example.id!r} appears more than once across evaluation splits.")
            used_ids.add(example.id)

    missing = [name for name in ("valset", "holdout", "trainset") if splits[name] is None]
    items: list[Example] = []
    if missing:
        seen = used_ids.copy()
        for example in dataset:
            if example.id in used_ids:
                continue
            if example.id in seen:
                raise ValueError(f"Dataset example ID {example.id!r} is duplicated.")
            seen.add(example.id)
            items.append(example)
        if len(items) < len(missing):
            raise ValueError("Provide enough distinct examples for nonempty trainset, holdout, and valset splits.")

    rng = random.Random(seed)
    rng.shuffle(items)
    ratios = {"valset": val_ratio, "holdout": holdout_ratio}
    offset = 0
    for index, name in enumerate(missing):
        groups_left = len(missing) - index - 1
        available = len(items) - offset - groups_left
        count = available
        if groups_left:
            ratio = ratios[name]
            if not math.isfinite(ratio) or not 0 <= ratio <= 1:
                raise ValueError(f"The {name} split ratio must be between 0 and 1.")
            count = min(max(1, round(len(items) * ratio)), available)
        splits[name] = items[offset : offset + count]
        offset += count

    trainset, holdout, valset = splits["trainset"], splits["holdout"], splits["valset"]
    assert trainset and holdout and valset
    return trainset, holdout, valset


class WSPOptimizer:
    """General-purpose Weight-Space Programming optimizer."""

    def __init__(
        self,
        backend: StudentBackend,
        writer: WriterLLM,
        metric: MetricFn,
        task_description: str,
        max_passes: int = 25,
        holdout_ratio: float = 0.25,
        val_ratio: float = 0.25,
        seed: int = 42,
        run_dir: Optional[str] = None,
        on_turn: Optional[Callable[[TurnRecord], None]] = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        search_timeout_sec: float = DEFAULT_SEARCH_TIMEOUT_SEC,
    ) -> None:
        self.backend = backend
        self.writer = writer
        self.metric = metric
        self.task_description = task_description
        if max_passes < 0 or max_turns < 1:
            raise ValueError("max_passes must be nonnegative and max_turns must be positive.")
        if not math.isfinite(search_timeout_sec) or search_timeout_sec <= 0:
            raise ValueError("search_timeout_sec must be positive and finite.")
        self.max_passes = max_passes
        self.max_turns = max_turns
        self.search_timeout_sec = search_timeout_sec
        self.holdout_ratio = holdout_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.run_dir = os.path.abspath(run_dir or os.path.join("runs", self.run_id))
        self.on_turn = on_turn

    def _build_system_prompt(self, trainset: list[Example], holdout: list[Example]) -> str:
        tensors = self.backend.list_tensors()
        tensor_lines = [
            f"  - {t.name}: shape={t.shape}, dtype={t.dtype}, min={t.min:.4f}, max={t.max:.4f}, std={t.std:.4f}"
            for t in tensors[:80]
        ]
        if len(tensors) > 80:
            tensor_lines.append(f"  ... ({len(tensors) - 80} more tensors; call list_weights() in python)")

        hookable = self.backend.list_hookable_layers()
        hook_str = ", ".join(hookable[:40]) + (" ..." if len(hookable) > 40 else "")

        train_ids = [ex.id for ex in trainset]

        return f"""You are a Weight-Space Programmer: an expert neural network engineer optimizing a student model's weights directly without gradient descent.

TASK:
{self.task_description}

STUDENT MODEL:
- Model ID: {self.backend.model_id}
- Backend: {self.backend.backend_type}
- Total parameters: {self.backend.total_params():,}
- Editable tensors:
{chr(10).join(tensor_lines)}

- Hookable layers for activation capture:
  {hook_str or "(none)"}

DATA SPLITS:
- `trainset` ({len(trainset)} examples, IDs: {train_ids}): You may inspect outputs, errors, and capture activations.
- `holdout` ({len(holdout)} examples): Blind check set. You may score `edited` vs `original` on `holdout`, but you will only receive the aggregate score (no raw examples).

PROTOCOL (STRICT):
You have a budget of {self.max_passes} `forward` passes and {self.max_turns} total writer turns.
In every turn, output a short `REASON:` explaining your hypothesis, followed by **EXACTLY ONE** fenced code block of type `forward`, `python`, or `finish`:

1. `forward` block (costs 1 pass):
```forward
{{"model": "original" | "edited" | "both", "split": "trainset" | "holdout", "examples": ["id1", ...], "capture_layers": ["layer_name"]}}
```
- `examples` is optional (omit to run the full split).
- `capture_layers` is optional; only available on `trainset` and saves `.npy` activation files you can inspect in `python`.

2. `python` block (free, does NOT cost a forward pass):
```python
# Available helpers: list_weights(), load_weight(name, edited=True), save_edit(name, arr), reset_edits(), load_act(path), save_note(text)
```
- No gradient descent / `.backward()` / optimizers allowed.

3. `finish` block (ends optimization early):
```finish
{{"summary": "Brief summary of findings and edits."}}
```
"""

    def compile(
        self,
        dataset: list[Example],
        trainset: Optional[list[Example]] = None,
        holdout: Optional[list[Example]] = None,
        valset: Optional[list[Example]] = None,
    ) -> RunResult:
        trainset, holdout, valset = split_dataset(
            dataset, self.holdout_ratio, self.val_ratio, self.seed,
            trainset=trainset, holdout=holdout, valset=valset,
        )

        train_by_id = {ex.id: ex for ex in trainset}
        kernel = SandboxedKernel(self.backend, self.run_dir)
        system_prompt = self._build_system_prompt(trainset, holdout)

        base_holdout_res = self.backend.forward(holdout, self.metric, split="holdout", use_edited=False)
        holdout_before = base_holdout_res.score
        best_holdout = holdout_before
        kernel.snapshot_best()

        passes_left = self.max_passes
        turns: list[TurnRecord] = []
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Optimization started. Budget: {passes_left} forward passes.\n"
                    f"Baseline holdout score: {holdout_before:.4f}.\n"
                    f"Begin by running a baseline `forward` on `trainset` or inspecting weights in `python`."
                ),
            }
        ]
        final_report = ""
        stop_reason = "forward_budget"
        turn_idx = 0
        deadline = time.monotonic() + self.search_timeout_sec

        while passes_left > 0:
            if turn_idx >= self.max_turns:
                stop_reason = "writer_turn_budget"
                break
            turn_idx += 1
            raw_reply = _generate_before(self.writer, system_prompt, list(messages), deadline)
            if raw_reply is None or time.monotonic() >= deadline:
                stop_reason = "search_deadline"
                break
            messages.append({"role": "assistant", "content": raw_reply})

            try:
                parsed = parse_writer_response(raw_reply)
            except ValueError as e:
                obs = f"PARSE ERROR: {e}"
                rec = TurnRecord(
                    turn=turn_idx,
                    passes_left=passes_left,
                    reason="(parse error)",
                    action_type="error",
                    action_payload=raw_reply,
                    observation=obs,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
                turns.append(rec)
                if self.on_turn:
                    self.on_turn(rec)
                messages.append({"role": "user", "content": obs})
                continue

            if parsed.action_type == "finish":
                final_report = parsed.payload
                stop_reason = "writer_finished"
                rec = TurnRecord(
                    turn=turn_idx,
                    passes_left=passes_left,
                    reason=parsed.reason,
                    action_type="finish",
                    action_payload=parsed.payload,
                    observation="Optimization finished by writer.",
                    holdout_score=best_holdout,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
                turns.append(rec)
                if self.on_turn:
                    self.on_turn(rec)
                break

            holdout_score_now: Optional[float] = None
            is_best = False

            if parsed.action_type == "python":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stop_reason = "search_deadline"
                    break
                obs = kernel.run_python(parsed.payload, timeout_sec=remaining)
            elif parsed.action_type == "forward":
                passes_left -= 1
                try:
                    cmd = json.loads(parsed.payload)
                except json.JSONDecodeError as e:
                    obs = f"JSON ERROR in forward block: {e}"
                    cmd = None

                if cmd is not None:
                    model_choice = cmd.get("model", "edited")
                    split_name = cmd.get("split", "trainset")
                    capture_layers = cmd.get("capture_layers")
                    ex_ids = cmd.get("examples")

                    if split_name == "holdout":
                        target_examples = holdout
                        capture_layers = None  # Never leak raw holdout activations
                        include_examples = False
                    else:
                        if ex_ids:
                            target_examples = [train_by_id[eid] for eid in ex_ids if eid in train_by_id]
                            if not target_examples:
                                target_examples = trainset
                        else:
                            target_examples = trainset
                        include_examples = True

                    act_dir = os.path.join(kernel.activations_dir, f"fwd_{turn_idx}") if capture_layers else None
                    results_payload: dict[str, Any] = {"passes_left": passes_left}

                    if model_choice in ("original", "both"):
                        res_orig = self.backend.forward(
                            target_examples,
                            self.metric,
                            split=split_name,
                            use_edited=False,
                            capture_layers=capture_layers if model_choice == "original" else None,
                            act_dir=act_dir,
                        )
                        results_payload["original"] = res_orig.summary_dict(include_examples=include_examples)

                    if model_choice in ("edited", "both"):
                        res_edit = self.backend.forward(
                            target_examples,
                            self.metric,
                            split=split_name,
                            use_edited=True,
                            capture_layers=capture_layers,
                            act_dir=act_dir,
                        )
                        results_payload["edited"] = res_edit.summary_dict(include_examples=include_examples)

                        # Score on blind holdout to track best checkpoint
                        ho_eval = (
                            res_edit
                            if split_name == "holdout"
                            else self.backend.forward(holdout, self.metric, split="holdout", use_edited=True)
                        )
                        holdout_score_now = ho_eval.score
                        results_payload["blind_holdout_score"] = round(holdout_score_now, 4)
                        if holdout_score_now > best_holdout:
                            best_holdout = holdout_score_now
                            kernel.snapshot_best()
                            is_best = True
                            results_payload["new_best"] = True

                    for variant in ("original", "edited"):
                        if variant in results_payload:
                            summary = results_payload[variant]
                            summary["activation_files"] = {
                                layer: os.path.relpath(path, kernel.activations_dir).replace(os.sep, "/")
                                for layer, path in summary["activation_files"].items()
                            }
                    obs = json.dumps(results_payload, indent=2)
            else:
                obs = f"Unknown action type: {parsed.action_type}"

            rec = TurnRecord(
                turn=turn_idx,
                passes_left=passes_left,
                reason=parsed.reason,
                action_type=parsed.action_type,
                action_payload=parsed.payload,
                observation=obs,
                holdout_score=holdout_score_now,
                is_best=is_best,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            turns.append(rec)
            if self.on_turn:
                self.on_turn(rec)
            messages.append({"role": "user", "content": f"OBSERVATION (passes_left={passes_left}):\n{obs}"})
            if time.monotonic() >= deadline:
                stop_reason = "search_deadline"
                break

        # Restore best edited weights and run final blind valset evaluation
        kernel.restore_best_to_backend()
        val_before_res = self.backend.forward(valset, self.metric, split="valset", use_edited=False)
        val_after_res = self.backend.forward(valset, self.metric, split="valset", use_edited=True)

        patch_dir = os.path.join(self.run_dir, "patch")
        manifest = self.backend.export_patch(
            patch_dir,
            holdout_before=holdout_before,
            holdout_after=best_holdout,
            val_before=val_before_res.score,
            val_after=val_after_res.score,
        )

        with open(os.path.join(self.run_dir, "transcript.json"), "w", encoding="utf-8") as f:
            json.dump([t.to_dict() for t in turns], f, indent=2)

        return RunResult(
            run_id=self.run_id,
            run_dir=self.run_dir,
            val_score_before=val_before_res.score,
            val_score_after=val_after_res.score,
            holdout_score_before=holdout_before,
            holdout_score_after=best_holdout,
            passes_used=self.max_passes - passes_left,
            manifest=manifest,
            turns=turns,
            final_report=final_report,
            stop_reason=stop_reason,
        )
