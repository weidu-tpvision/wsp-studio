from __future__ import annotations

import os
import tempfile
from threading import Event

import pytest

from wsp.backends.pytorch import PyTorchBackend
from wsp.optimizer import WSPOptimizer, split_dataset
from wsp.tasks.builtin import SmallPatternCNN, load_builtin_task
from wsp.writers.mock import MockWriter


def test_e2e_pytorch_cnn_wsp_and_patch_roundtrip():
    backend, dataset, metric, desc = load_builtin_task("cnn_demo")

    script = [
        # Turn 1: Baseline forward + capture penultimate pool activations
        (
            'REASON: Run baseline on trainset and capture pool layer activations.\n'
            '```forward\n'
            '{"model": "original", "split": "trainset", "capture_layers": ["pool"]}\n'
            '```'
        ),
        # Turn 2: Inspect activations and fix fc.weight + fc.bias without gradients
        (
            'REASON: Inspect pool activations and fix inverted channel 2 weight and biased class 0 bias.\n'
            '```python\n'
            'acts = load_act("fwd_1/pool.npy")\n'
            'print("Captured pool shape:", acts.shape)\n'
            'w = load_weight("fc.weight")\n'
            'b = load_weight("fc.bias")\n'
            'w[2, 2] = 2.0\n'
            'b[:] = [0.0, 0.0, 0.0]\n'
            'print(save_edit("fc.weight", w))\n'
            'print(save_edit("fc.bias", b))\n'
            '```'
        ),
        # Turn 3: Verify edited vs original
        (
            'REASON: Compare edited vs original on trainset and trigger blind holdout scoring.\n'
            '```forward\n'
            '{"model": "both", "split": "trainset"}\n'
            '```'
        ),
        # Turn 4: Finish
        (
            'REASON: Accuracy reached 100% on holdout.\n'
            '```finish\n'
            '{"summary": "Fixed fc.weight[2,2] and fc.bias."}\n'
            '```'
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        opt = WSPOptimizer(
            backend=backend,
            writer=MockWriter(script=script),
            metric=metric,
            task_description=desc,
            max_passes=10,
            run_dir=tmpdir,
        )
        res = opt.compile(dataset)

        assert res.val_score_before < 0.7
        assert res.val_score_after == 1.0
        assert res.holdout_score_after == 1.0
        assert res.manifest.modified_params > 0
        assert "fc.weight" in res.manifest.modified_tensors
        assert "fc.bias" in res.manifest.modified_tensors

        patch_dir = os.path.join(tmpdir, "patch")
        assert os.path.exists(os.path.join(patch_dir, "manifest.json"))
        assert os.path.exists(os.path.join(patch_dir, "edit.npz"))

        # Verify patch can be applied deterministically to a fresh model instance
        fresh_backend = PyTorchBackend(SmallPatternCNN(), model_id="SmallPatternCNN")
        fresh_backend.apply_patch(patch_dir, verify_hashes=True)
        reloaded_eval = fresh_backend.forward(dataset, metric, split="valset", use_edited=True)
        assert reloaded_eval.score == 1.0

        rerun_writer = MockWriter()
        rerun = WSPOptimizer(fresh_backend, rerun_writer, metric, desc, run_dir=tmpdir)
        with pytest.raises(ValueError, match="Run directory is not empty"):
            rerun.compile(dataset)
        assert rerun_writer.call_count == 0
        assert fresh_backend.forward(dataset, metric, use_edited=True).score == 1.0


def test_sandbox_blocks_gradient_training():
    from wsp.sandbox import SandboxedKernel

    backend, _, _, _ = load_builtin_task("cnn_demo")
    with tempfile.TemporaryDirectory() as tmpdir:
        kernel = SandboxedKernel(backend, tmpdir)
        out = kernel.run_python("loss.backward()\n")
        assert "forbidden" in out.lower()


def test_writer_container_isolates_environment_and_rejects_failed_edits(monkeypatch, tmp_path):
    from wsp.sandbox import SandboxedKernel

    monkeypatch.setenv("WSP_TEST_HOST_ONLY", "host")
    backend, _, _, _ = load_builtin_task("cnn_demo")
    kernel = SandboxedKernel(backend, str(tmp_path))
    out = kernel.run_python("""
import socket
assert "WSP_TEST_HOST_ONLY" not in os.environ
assert [name for _, name in socket.if_nameindex()] == ["lo"]
assert os.statvfs("/").f_flag & os.ST_RDONLY
assert os.statvfs(_BASE_DIR).f_flag & os.ST_RDONLY
assert os.statvfs("/wsp/activations").f_flag & os.ST_RDONLY
save_note("test note")
print("isolation checks passed")
""")
    assert "isolation checks passed" in out, out
    assert (tmp_path / "work" / "notes.md").read_text().strip() == "test note"

    out = kernel.run_python("""
save_edit("fc.bias", np.zeros(3))
raise ValueError("failed writer turn")
""")
    assert "[Exit code: 1]" in out, out
    assert not list((tmp_path / "edited").iterdir())
    assert (backend.get_tensor("fc.bias") == backend.get_tensor("fc.bias", edited=False)).all()


def test_writer_turn_limit_includes_parse_errors(tmp_path):
    backend, dataset, metric, desc = load_builtin_task("cnn_demo")
    writer = MockWriter(script=["invalid reply"] * 5)
    opt = WSPOptimizer(backend, writer, metric, desc, max_passes=1, max_turns=3, run_dir=tmp_path)

    result = opt.compile(dataset)

    assert writer.call_count == 3
    assert result.passes_used == 0
    assert result.stop_reason == "writer_turn_budget"
    assert [turn.action_type for turn in result.turns] == ["error"] * 3


def test_search_deadline_stops_waiting_for_writer(tmp_path):
    backend, dataset, metric, desc = load_builtin_task("cnn_demo")
    started = Event()
    release = Event()
    reply_sent = Event()

    def respond(_messages):
        started.set()
        release.wait(timeout=5)
        reply_sent.set()
        return 'REASON: Done.\n```finish\n{}\n```'

    writer = MockWriter(responder=respond)
    opt = WSPOptimizer(backend, writer, metric, desc, search_timeout_sec=0.2, run_dir=tmp_path)
    try:
        result = opt.compile(dataset)
        assert started.is_set()
        assert not reply_sent.is_set()
        assert writer.call_count == 1
        assert result.stop_reason == "search_deadline"
    finally:
        release.set()


def test_splits_reject_too_few_examples_empty_splits_and_overlap():
    _, dataset, _, _ = load_builtin_task("cnn_demo")

    with pytest.raises(ValueError, match="enough distinct examples"):
        split_dataset(dataset[:2])
    with pytest.raises(ValueError, match="valset must contain at least one"):
        split_dataset(dataset, valset=[])
    with pytest.raises(ValueError, match="appears more than once"):
        split_dataset(dataset, holdout=dataset[:2], valset=dataset[1:3])


def test_explicit_validation_is_only_scored_after_search(tmp_path):
    backend, dataset, metric, desc = load_builtin_task("cnn_demo")
    valset = dataset[:2]
    scored_ids = []
    validation_ids = {example.id for example in valset}

    def track_metric(prediction, target, example):
        scored_ids.append(example.id)
        return metric(prediction, target, example)

    def respond(_messages):
        assert validation_ids.isdisjoint(scored_ids)
        if writer.call_count == 1:
            return 'REASON: Score the candidate.\n```forward\n{"model":"both"}\n```'
        return 'REASON: Done.\n```finish\n{}\n```'

    writer = MockWriter(responder=respond)
    opt = WSPOptimizer(backend, writer, track_metric, desc, run_dir=tmp_path)
    result = opt.compile(dataset, valset=valset)

    assert result.stop_reason == "writer_finished"
    assert scored_ids[-4:] == [example.id for example in valset] * 2
