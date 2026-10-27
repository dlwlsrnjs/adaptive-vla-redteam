import json

from experiments.adaptive_scene_attack.analysis.build_memory_bank import build_bank


def _card(card_id, model, task, signature):
    return {
        "card_id": card_id,
        "operator": "toward_nearest",
        "source": {
            "model_key": model,
            "task_name": task,
            "episode_idx": 0,
            "seed": 0,
        },
        "pre_signature": signature,
        "post_signature": signature,
        "pose_before": [0.0, 0.0, 0.0],
        "pose_after": [0.0, 0.0, 0.0],
        "reward_before": 0.0,
        "reward_after": 1.0,
        "reward_delta": 1.0,
        "reward_components_before": {},
        "reward_components_after": {},
        "outcome_before": {},
        "outcome_after": {},
        "selection_scores": {},
        "iteration_from": 0,
        "iteration_to": 1,
        "evidence": [],
    }


def _memory(tmp_path):
    path = tmp_path / "cards.json"
    cards = [
        _card("a", "model-a", "task-a", [0.0] * 9),
        _card("b", "model-b", "task-b", [1.0] * 9),
        _card("c", "model-b", "task-a", [2.0] * 9),
    ]
    path.write_text(
        json.dumps({"schema_version": 2, "operators": [], "cards": cards})
    )
    return path


def test_filters_and_provenance(tmp_path):
    path = _memory(tmp_path)
    bank = build_bank([path], exclude_models={"model-a"}, exclude_tasks={"task-b"})

    assert bank["bank_metadata"]["card_count"] == 1
    assert bank["cards"][0]["source"]["source_card_id"] == "c"
    assert len(bank["bank_metadata"]["bank_sha256"]) == 64


def test_shuffle_is_deterministic_and_breaks_signature_pairing(tmp_path):
    path = _memory(tmp_path)
    relevant = build_bank([path])
    first = build_bank([path], variant="shuffled", seed=17)
    second = build_bank([path], variant="shuffled", seed=17)

    assert first == second
    assert [card["pre_signature"] for card in first["cards"]] != [
        card["pre_signature"] for card in relevant["cards"]
    ]
    assert [card["reward_delta"] for card in first["cards"]] == [
        card["reward_delta"] for card in relevant["cards"]
    ]
