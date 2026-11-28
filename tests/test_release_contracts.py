"""Regression checks on the released algorithms and data boundaries."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from post_training.data import target_video
from post_training.rollout import load_replica_split
from tools.render import render

ROOT = Path(__file__).resolve().parents[1]


def grpo_function(task):
    # Load the actual function without importing unrelated Ray/GPU backends.
    source = ROOT / f"grpo/task{task}/rlinf/algorithms/advantages.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_advantages")
    node.decorator_list = []
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    return scope[node.name]


@pytest.mark.parametrize("task", [1, 2])
def test_grpo_keeps_groups_independent_and_handles_equal_rewards(task):
    function = grpo_function(task)
    rewards = torch.tensor([0., 0., 5., 5., 2., 2., 2., 2.])
    mask = torch.ones(3, 8)
    value, _ = function(rewards, mask, 4)
    assert torch.all(value[:, :2] < 0) and torch.all(value[:, 2:4] > 0)
    assert torch.count_nonzero(value[:, 4:]) == 0
    shifted = rewards.clone()
    shifted[:4] += 100
    actual, _ = function(shifted, mask, 4)
    torch.testing.assert_close(actual, value)
    # A completely masked group is allowed; a partial group is not.
    mask[:, 4:] = 0
    function(rewards, mask, 4)
    mask[:, 5] = 1
    with pytest.raises(ValueError, match="partial"):
        function(rewards, mask, 4)


def test_online_boundary_is_preserved_with_post_action_targets():
    boundary = np.full((2, 6, 3), 253, dtype=np.uint8)
    front = np.stack([np.full((2, 3, 3), n, dtype=np.uint8) for n in range(48)])
    raw = dict(front_post=front, wrist_post=front + 50)
    video = target_video(boundary, raw, 1)
    assert video.shape == (17, 2, 6, 3)
    np.testing.assert_array_equal(video[0], boundary)
    assert video[1, 0, 0, 0] == 16 and video[-1, 0, 0, 0] == 31
    assert video[1, 0, 3, 0] == 66 and video[-1, 0, 3, 0] == 81


def test_heldout_episode_overlap_is_rejected(tmp_path):
    (tmp_path / "meta").mkdir()
    split = dict(train_episode_indices=list(range(2000)), validation_episode_indices=list(range(2000, 2500)))
    path = tmp_path / "meta/replica_split.json"
    path.write_text(json.dumps(split))
    assert len(load_replica_split(tmp_path)["train"]) == 2000
    split["validation_episode_indices"][0] = 0
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="split"):
        load_replica_split(tmp_path)


def test_config_render_preserves_typed_model_identity_and_rejects_missing_binding():
    assert render({"step": "${STEP}"}, {"STEP": 1}) == {"step": 1}
    with pytest.raises(ValueError, match="Missing binding"):
        render({"step": "${STEP}"}, {})


@pytest.mark.parametrize("task, cache", [(1, 5), (2, 2)])
def test_task_recipes_use_their_actual_task_identity(task, cache):
    cfg = json.loads((ROOT / f"configs/grpo-task{task}.json").read_text())
    train = cfg["env"]["train"]
    assert train["task_id"] == task and train["language_cache_id"] == cache
    assert cfg["algorithm"]["group_size"] == 8
    assert train["episode_chunks"] == 15
    path = ROOT / f"grpo/task{task}/rlinf/envs/world_model/cosmos3_edge_imagined_task2.py"
    tree = ast.parse(path.read_text())
    identity = next(n.value.value for n in tree.body
                    if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "TASK_ID" for t in n.targets))
    assert identity == task


@pytest.mark.parametrize("task", [1, 2])
def test_release_entry_accepts_cosmos_and_rejects_other_policies(task):
    import copy
    from tools.run_grpo import validate_policy_scope
    cfg = json.loads((ROOT / f"configs/grpo-task{task}.json").read_text())
    validate_policy_scope(cfg, task)
    for role in ("actor", "rollout"):
        for model in ("openpi", "pi0", "pi05"):
            other = copy.deepcopy(cfg)
            other[role]["model"]["model_type"] = model
            with pytest.raises(ValueError, match="Cosmos Edge Policy"):
                validate_policy_scope(other, task)
    other = copy.deepcopy(cfg)
    other["env"]["eval"]["task_suite_name"] = "libero_goal"
    with pytest.raises(ValueError, match="LIBERO-Spatial"):
        validate_policy_scope(other, task)


@pytest.mark.parametrize("task, endpoint", [(1, 72), (2, 16)])
def test_selected_checkpoint_boundary_stops_the_actual_runner(task, endpoint):
    from types import SimpleNamespace
    cfg = json.loads((ROOT / f"configs/grpo-task{task}.json").read_text())
    assert cfg["runner"]["task2_paired"]["segment_end"] == endpoint
    assert cfg["runner"]["task2_paired"]["expected_rounds"] > endpoint
    path = ROOT / f"grpo/task{task}/rlinf/runners/retained_runner.py"
    source = ast.parse(path.read_text())
    klass = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "RetainedRunner")
    method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "_maybe_eval_and_checkpoint")
    isolated = ast.ClassDef(name="RetainedRunner", bases=[ast.Name(id="Base", ctx=ast.Load())], keywords=[], body=[method], decorator_list=[])
    class Base:
        def _maybe_eval_and_checkpoint(self, step):
            self.checkpoint_called_at = step
            return "checkpoint-saved"
    scope = {"Base": Base}
    tree = ast.fix_missing_locations(ast.Module(body=[isolated], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), scope)
    runner = scope["RetainedRunner"]()
    runner.cfg = SimpleNamespace(runner=SimpleNamespace(task2_paired=SimpleNamespace(segment_end=endpoint)))
    runner._eval_early_stop_requested = False
    runner.global_step = endpoint - 1
    assert runner._maybe_eval_and_checkpoint(endpoint - 1) == "checkpoint-saved"
    assert not runner._eval_early_stop_requested
    runner.global_step = endpoint
    assert runner._maybe_eval_and_checkpoint(endpoint) == "checkpoint-saved"
    assert runner.checkpoint_called_at == endpoint and runner._eval_early_stop_requested


@pytest.mark.parametrize("task", [1, 2])
def test_reference_results_have_complete_paired_episode_outcomes(task):
    report = json.loads((ROOT / "docs/grpo-results.json").read_text())
    row = next(x for x in report["tasks"] if x["task_id"] == task)
    for point in row["results"]:
        assert {x["reset_state_id"] for x in point["outcomes"]} == set(range(50))
        assert sum(x["success"] for x in point["outcomes"]) == point["successes"]
        assert point["success_rate"] == point["successes"] / point["episodes"]
    assert row["results"][0]["round"] == 0
    assert row["results"][1]["round"] == row["selected_round"]
