from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rubrics_generator.io_utils import read_flat_yaml_scalar
from rubrics_generator.media import MIB, _transcode
from rubrics_generator.models import GROUP_ORDER, Candidate, RunConfig, TaskManifest
from rubrics_generator.openrouter import read_response_body
from rubrics_generator.pipeline import (
    analyze_candidates,
    build_rubrics,
    build_selection_pools,
    calibration_solver_videos,
    candidate_selection_safety,
    evaluation_solver_videos,
    evaluation_summary,
    estimate_calibration_scores,
    jaccard_similarity,
    judgments_response_format,
    lexical_deduplicate,
    negative_candidates_response_format,
    negative_design_allocations,
    negative_design_prompt,
    negative_training_weight_report,
    parse_judgments,
    parse_positive_candidates,
    parse_selection,
    parse_semantic_review,
    positive_candidates_response_format,
    positive_design_prompt,
    positive_rank,
    positive_weight,
    regeneration_requirements,
    run_pipeline,
    score_videos,
    selection_response_format,
    selection_training_metrics,
    semantic_review_response_format,
    training_negative_penalty,
    verify_semantic_removals,
)


PREFIXES = {
    "visual_source_content": "V",
    "edit_structure_quality": "S",
    "audio_edit_integration": "A",
}


def make_candidate(
    candidate_id: str,
    *,
    polarity: str,
    group: str,
    weight: int = 1,
    severity: int | None = None,
    discriminative: bool = True,
    fail_ids: tuple[str, ...] = ("train1", "train2"),
) -> Candidate:
    item = Candidate(
        candidate_id=candidate_id,
        polarity=polarity,
        group=group,
        predicate=f"Does distinct {group} behavior {candidate_id} hold?",
        design_reason="test",
        severity=severity,
        weight=weight,
    )
    if polarity == "positive":
        item.validation = {
            "eligible": True,
            "oracle_safe": True,
            "selection_safe": True,
            "discriminative": discriminative,
            "easy_coverage": not discriminative,
            "training_failed_solver_count": len(fail_ids),
            "training_false_rate": len(fail_ids) / 2,
            "failed_solver_ids": list(fail_ids),
            "training_votes": {
                solver_id: {
                    "true_count": 0 if solver_id in fail_ids else 3,
                    "false_count": 3 if solver_id in fail_ids else 0,
                }
                for solver_id in ("train1", "train2")
            },
        }
        if group == "visual_source_content":
            item.contract_type = "general_visual_craft"
            item.evidence_scope = "whole_edit"
            item.instruction_anchor = "Create a coherent visual edit"
            item.alternative_valid_approaches = [
                "Use a clear continuous visual sequence",
                "Use readable inserts connected by purposeful cuts",
            ]
    else:
        item.validation = {
            "eligible": True,
            "oracle_safe": True,
            "training_true_votes": 6,
            "training_total_votes": 6,
            "training_true_rate": 1.0,
            "supported_solver_ids": ["train1", "train2"],
            "training_votes": {
                "train1": {"true_count": 3, "false_count": 0},
                "train2": {"true_count": 3, "false_count": 0},
            },
        }
    return item


def selection_pools(count: int = 8) -> dict[str, list[Candidate]]:
    return {
        group: [
            make_candidate(
                f"{PREFIXES[group]}{index:02d}",
                polarity="positive",
                group=group,
                weight=5,
            )
            for index in range(1, count + 1)
        ]
        for group in GROUP_ORDER
    }


class ManifestFixture:
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        for name in ("oracle.mp4", "train1.mp4", "train2.mp4", "holdout.mp4"):
            (root / name).write_bytes(b"placeholder")
        self.manifest_path = root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "task_id": "task",
                    "instruction": "Create a coherent visual edit.",
                    "videos": [
                        {"id": "oracle", "role": "oracle", "path": "oracle.mp4"},
                        {
                            "id": "train1",
                            "role": "training_solver",
                            "path": "train1.mp4",
                        },
                        {
                            "id": "train2",
                            "role": "training_solver",
                            "path": "train2.mp4",
                        },
                        {
                            "id": "holdout",
                            "role": "holdout_solver",
                            "path": "holdout.mp4",
                        },
                    ],
                }
            )
        )
        self.manifest = TaskManifest.load(self.manifest_path)

    def tearDown(self) -> None:
        self.temporary.cleanup()


class MediaTests(unittest.TestCase):
    def test_small_design_proxy_uses_low_bandwidth_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            process = mock.Mock(returncode=0, stderr="")
            with mock.patch(
                "rubrics_generator.media.require_binary",
                return_value="ffmpeg",
            ), mock.patch(
                "rubrics_generator.media.subprocess.run",
                return_value=process,
            ) as run:
                _transcode(
                    root / "source.mp4",
                    root / "proxy.mp4",
                    target_bytes=5 * MIB,
                    duration_seconds=122.1,
                    has_audio=True,
                    max_width=1280,
                    max_height=720,
                )

        command = run.call_args.args[0]
        video_bps = int(command[command.index("-b:v") + 1])
        audio_bps = int(command[command.index("-b:a") + 1])
        self.assertLess(video_bps, 300_000)
        self.assertEqual(audio_bps, 64_000)


class ManifestTests(ManifestFixture, unittest.TestCase):
    def test_manifest_requires_exactly_one_holdout(self) -> None:
        payload = json.loads(self.manifest_path.read_text())
        payload["videos"] = payload["videos"][:-1]
        self.manifest_path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "holdout"):
            TaskManifest.load(self.manifest_path)

    def test_roles_keep_training_and_holdout_separate(self) -> None:
        self.assertEqual(
            [item.video_id for item in calibration_solver_videos(self.manifest, RunConfig())],
            ["train1", "train2"],
        )
        self.assertEqual(
            [item.video_id for item in evaluation_solver_videos(self.manifest, RunConfig())],
            ["holdout"],
        )

    def test_negative_design_uses_training_only(self) -> None:
        allocations = negative_design_allocations(self.manifest, RunConfig())
        self.assertEqual(
            [(item.video_id, count, start) for item, count, start in allocations],
            [("train1", 6, 1), ("train2", 6, 7)],
        )
        prompt = negative_design_prompt(
            self.manifest,
            count=6,
            solver_id="train1",
        )
        self.assertIn("TRAINING solver", prompt)
        self.assertIn("holdout is not visible", prompt)
        self.assertNotIn("designated holdout", prompt)

    def test_flat_yaml_secret_reader(self) -> None:
        credentials = Path(self.temporary.name) / "credentials.yaml"
        credentials.write_text('openrouter_api_key: "secret" # hidden\n')
        self.assertEqual(
            read_flat_yaml_scalar(credentials, "openrouter_api_key"),
            "secret",
        )


class ContractAndResponseTests(unittest.TestCase):
    def test_default_rg4_contract(self) -> None:
        config = RunConfig()
        self.assertEqual(config.model, "google/gemini-3.6-flash")
        self.assertEqual(config.min_final_positive_items, 15)
        self.assertEqual(config.max_final_positive_items, 18)
        self.assertEqual(config.max_negative_penalty, 5)
        self.assertFalse(hasattr(config, "final_positive_per_group"))
        self.assertFalse(hasattr(config, "visual_positive_weight"))

    def test_config_relationships_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "per-group minimum"):
            RunConfig(min_final_positive_items=8).validate()
        with self.assertRaisesRegex(ValueError, "max_negative_penalty"):
            RunConfig(max_negative_penalty=6, max_total_negative_penalty=5).validate()
        RunConfig(
            max_final_penalties=3,
            max_negative_penalty=25,
            max_total_negative_penalty=75,
        ).validate()

    def test_every_rg4_action_has_an_exact_strict_schema(self) -> None:
        visual = positive_candidates_response_format(
            "visual_source_content", 12
        )
        self.assertEqual(visual["type"], "json_schema")
        self.assertTrue(visual["json_schema"]["strict"])
        candidates = visual["json_schema"]["schema"]["properties"][
            "candidates"
        ]
        self.assertEqual((candidates["minItems"], candidates["maxItems"]), (12, 12))
        self.assertIn(
            "alternative_valid_approaches",
            candidates["items"]["required"],
        )

        negative = negative_candidates_response_format(6)
        negative_items = negative["json_schema"]["schema"]["properties"][
            "candidates"
        ]
        self.assertEqual((negative_items["minItems"], negative_items["maxItems"]), (6, 6))
        self.assertEqual(
            negative_items["items"]["properties"]["severity"]["maximum"],
            5,
        )

        ids = ["V01", "S01", "A01"]
        judgments = judgments_response_format(ids)
        results = judgments["json_schema"]["schema"]["properties"]["results"]
        self.assertEqual(results["required"], ids)
        self.assertEqual(set(results["properties"]), set(ids))

        pools = selection_pools(count=5)
        penalties = [
            make_candidate(
                "N01",
                polarity="negative",
                group="audio_edit_integration",
                weight=-25,
                severity=5,
            )
        ]
        selection = selection_response_format(
            pools, penalties, RunConfig(), set()
        )
        selected = selection["json_schema"]["schema"]["properties"][
            "selected_positive_ids"
        ]
        self.assertEqual(selected["required"], list(GROUP_ORDER))
        self.assertEqual(
            selection["json_schema"]["schema"]["properties"][
                "selected_penalty_ids"
            ]["items"]["enum"],
            ["N01"],
        )

        review = semantic_review_response_format(set(ids))
        review_schema = review["json_schema"]["schema"]
        self.assertEqual(
            set(review_schema["required"]),
            {"approved", "remove_ids", "conflicts"},
        )

    def test_prompts_preserve_visual_contract_and_seek_training_separation(self) -> None:
        manifest = TaskManifest(
            task_id="task",
            instruction="Create a coherent visual edit.",
            videos=(),
            source_path=Path("manifest.json"),
        )
        visual = positive_design_prompt(
            manifest,
            group="visual_source_content",
            count=12,
        )
        structure = positive_design_prompt(
            manifest,
            group="edit_structure_quality",
            count=12,
        )
        self.assertIn("binding grading contract", visual)
        self.assertIn("evidence_scope", visual)
        self.assertIn("training solver", visual)
        self.assertIn("temporal construction", structure)

    def test_response_body_enforces_wall_clock_deadline(self) -> None:
        class WhitespaceKeepAlive:
            def read(self, _size):
                return b" "

            def read1(self, _size):
                return b" "

        with mock.patch(
            "rubrics_generator.openrouter.time.monotonic",
            side_effect=[0.0, 0.5, 1.1],
        ):
            with self.assertRaisesRegex(TimeoutError, "wall-clock timeout"):
                read_response_body(
                    WhitespaceKeepAlive(),
                    timeout_seconds=1,
                )

    def test_visual_candidate_requires_temporal_scope_and_metadata(self) -> None:
        instruction = "Use relevant visuals to support the requested message."
        payload = {
            "candidates": [
                {
                    "predicate": "Do relevant visuals clearly support the requested message?",
                    "contract_type": "instruction_outcome",
                    "evidence_scope": "whole_edit",
                    "instruction_anchor": "visuals to support the requested message",
                    "alternative_valid_approaches": [
                        "Use relevant full-frame visuals",
                        "Use relevant readable inset visuals",
                    ],
                    "reason": "Measures the requested outcome.",
                }
            ]
        }
        parsed = parse_positive_candidates(
            payload,
            group="visual_source_content",
            count=1,
            instruction=instruction,
            min_visual_temporal_craft_items=1,
        )
        self.assertEqual(parsed[0][2], "instruction_outcome")
        self.assertEqual(parsed[0][3], "whole_edit")
        self.assertEqual(len(parsed[0][5]), 2)

    def test_one_shot_visual_presence_is_rejected_without_explicit_contract(self) -> None:
        payload = {
            "candidates": [
                {
                    "predicate": "Does one underwater shot appear?",
                    "contract_type": "instruction_outcome",
                    "evidence_scope": "single_moment_explicit_requirement",
                    "instruction_anchor": "Create an underwater visual story",
                    "alternative_valid_approaches": [
                        "Show a wide underwater shot",
                        "Show an underwater close-up",
                    ],
                    "reason": "One-shot presence.",
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "single-moment"):
            parse_positive_candidates(
                payload,
                group="visual_source_content",
                count=1,
                instruction="Create an underwater visual story with a clear progression.",
                min_visual_temporal_craft_items=0,
            )

    def test_visual_candidate_rejects_oracle_number(self) -> None:
        payload = {
            "candidates": [
                {
                    "predicate": "Does the edit show a chart for 1929?",
                    "contract_type": "instruction_explicit_detail",
                    "evidence_scope": "single_moment_explicit_requirement",
                    "instruction_anchor": "Use relevant historical charts",
                    "alternative_valid_approaches": [
                        "Show the chart full-screen",
                        "Show the chart beside the speaker",
                    ],
                    "reason": "Seen in oracle.",
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "numeric oracle detail"):
            parse_positive_candidates(
                payload,
                group="visual_source_content",
                count=1,
                instruction="Use relevant historical charts to support the argument.",
                min_visual_temporal_craft_items=0,
            )

    def test_judgments_require_boolean_evidence_and_timestamp(self) -> None:
        valid = {
            "results": [
                {
                    "id": "V01",
                    "value": True,
                    "evidence": "Clear sequence.",
                    "timestamps": ["00:00-00:05"],
                }
            ]
        }
        self.assertTrue(parse_judgments(valid, ["V01"])["V01"]["value"])
        invalid = {"results": [{"id": "V01", "value": "true", "evidence": "x", "timestamps": ["00:01"]}]}
        with self.assertRaises(ValueError):
            parse_judgments(invalid, ["V01"])

    def test_safety_rejects_mechanical_and_unrequested_quote(self) -> None:
        safe, _ = candidate_selection_safety(
            "Does the total duration stay below 90 seconds?",
            "Create a concise edit.",
        )
        self.assertFalse(safe)
        safe, reason = candidate_selection_safety(
            'Does the graphic say "Oracle label"?',
            "Create a concise edit.",
        )
        self.assertFalse(safe)
        self.assertIn("unrequested quoted detail", reason or "")

    def test_semantic_review_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            parse_semantic_review(
                {"approved": "true", "remove_ids": [], "conflicts": []},
                {"V01"},
            )
        with self.assertRaisesRegex(ValueError, "at most two"):
            parse_semantic_review(
                {
                    "approved": False,
                    "remove_ids": ["V01", "V02", "V03"],
                    "conflicts": [],
                },
                {"V01", "V02", "V03"},
            )


class CandidateAnalysisTests(ManifestFixture, unittest.TestCase):
    def positive(self, *, explicit: bool = False) -> Candidate:
        item = Candidate(
            candidate_id="V01",
            polarity="positive",
            group="visual_source_content",
            predicate="Does clear visual progression make the coherent edit understandable?",
            design_reason="test",
            contract_type=(
                "instruction_explicit_detail" if explicit else "general_visual_craft"
            ),
            evidence_scope=(
                "single_moment_explicit_requirement" if explicit else "whole_edit"
            ),
            instruction_anchor="Create a coherent visual edit",
            alternative_valid_approaches=[
                "Use a continuous scene progression",
                "Use readable inserts joined by purposeful cuts",
            ],
        )
        return item

    def test_positive_weights_reward_training_discrimination(self) -> None:
        item = self.positive()
        validation = {
            "tally": {
                "oracle": {"V01": {"true_count": 3, "false_count": 0}},
                "train1": {"V01": {"true_count": 0, "false_count": 3}},
                "train2": {"V01": {"true_count": 0, "false_count": 3}},
            }
        }
        analysis = analyze_candidates([item], validation, self.manifest, RunConfig())
        self.assertTrue(analysis["V01"]["eligible"])
        self.assertTrue(analysis["V01"]["discriminative"])
        self.assertEqual(item.weight, 5)

    def test_easy_positive_has_weight_one(self) -> None:
        item = self.positive()
        validation = {
            "tally": {
                "oracle": {"V01": {"true_count": 3, "false_count": 0}},
                "train1": {"V01": {"true_count": 3, "false_count": 0}},
                "train2": {"V01": {"true_count": 3, "false_count": 0}},
            }
        }
        analysis = analyze_candidates([item], validation, self.manifest, RunConfig())
        self.assertFalse(analysis["V01"]["discriminative"])
        self.assertEqual(item.weight, 1)

    def test_single_moment_explicit_item_stays_low_weight(self) -> None:
        item = self.positive(explicit=True)
        validation = {
            "tally": {
                "oracle": {"V01": {"true_count": 3, "false_count": 0}},
                "train1": {"V01": {"true_count": 0, "false_count": 3}},
                "train2": {"V01": {"true_count": 0, "false_count": 3}},
            }
        }
        analysis = analyze_candidates([item], validation, self.manifest, RunConfig())
        self.assertFalse(analysis["V01"]["discriminative"])
        self.assertEqual(item.weight, 1)

    def test_negative_can_target_one_training_solver_and_get_stronger_penalty(self) -> None:
        item = Candidate(
            candidate_id="N01",
            polarity="negative",
            group="audio_edit_integration",
            predicate="Does a spoken phrase end abruptly at a cut?",
            design_reason="test",
            severity=5,
        )
        validation = {
            "tally": {
                "oracle": {"N01": {"true_count": 0, "false_count": 3}},
                "train1": {"N01": {"true_count": 3, "false_count": 0}},
                "train2": {"N01": {"true_count": 0, "false_count": 3}},
            }
        }
        analysis = analyze_candidates([item], validation, self.manifest, RunConfig())
        self.assertTrue(analysis["N01"]["eligible"])
        self.assertEqual(analysis["N01"]["supported_solver_ids"], ["train1"])
        self.assertEqual(item.weight, -3)
        self.assertEqual(analysis["N01"]["weight_source"], "training_only")

    def test_oracle_triggered_negative_is_rejected(self) -> None:
        item = Candidate(
            candidate_id="N01",
            polarity="negative",
            group="edit_structure_quality",
            predicate="Does the ending stop without a closing beat?",
            design_reason="test",
            severity=5,
        )
        validation = {
            "tally": {
                "oracle": {"N01": {"true_count": 1, "false_count": 2}},
                "train1": {"N01": {"true_count": 3, "false_count": 0}},
                "train2": {"N01": {"true_count": 3, "false_count": 0}},
            }
        }
        analysis = analyze_candidates([item], validation, self.manifest, RunConfig())
        self.assertFalse(analysis["N01"]["eligible"])

    def test_weight_formulas(self) -> None:
        self.assertEqual(
            positive_weight(
                {
                    "train1": {"false_count": 0},
                    "train2": {"false_count": 0},
                },
                3,
            ),
            1,
        )
        self.assertEqual(
            positive_weight(
                {
                    "train1": {"false_count": 3},
                    "train2": {"false_count": 3},
                },
                3,
            ),
            5,
        )
        self.assertEqual(training_negative_penalty(6, 6, severity=5), -5)
        self.assertEqual(training_negative_penalty(3, 6, severity=5), -3)
        self.assertEqual(
            training_negative_penalty(
                6, 6, severity=5, max_penalty=25
            ),
            -25,
        )


class SelectionTests(unittest.TestCase):
    def test_visual_rank_prefers_discrimination_not_easy_presence(self) -> None:
        easy = make_candidate(
            "V01",
            polarity="positive",
            group="visual_source_content",
            weight=1,
            discriminative=False,
            fail_ids=(),
        )
        hard = make_candidate(
            "V02",
            polarity="positive",
            group="visual_source_content",
            weight=5,
        )
        self.assertGreater(positive_rank(hard), positive_rank(easy))

    def test_pool_never_falls_back_to_ineligible_items(self) -> None:
        items: list[Candidate] = []
        for group in GROUP_ORDER:
            for index in range(1, 5):
                item = make_candidate(
                    f"{PREFIXES[group]}{index:02d}",
                    polarity="positive",
                    group=group,
                    weight=5,
                )
                if index == 4:
                    item.validation["eligible"] = False
                items.append(item)
        pools, penalties, _ = build_selection_pools(items, RunConfig())
        self.assertEqual(penalties, [])
        self.assertTrue(all(len(pool) == 3 for pool in pools.values()))

    def test_selection_accepts_non_five_distribution_with_15_total(self) -> None:
        pools = selection_pools()
        chosen_counts = {
            "visual_source_content": 4,
            "edit_structure_quality": 6,
            "audio_edit_integration": 5,
        }
        payload = {
            "selected_positive_ids": {
                group: [item.candidate_id for item in pools[group][:count]]
                for group, count in chosen_counts.items()
            },
            "selected_penalty_ids": [],
        }
        parsed = parse_selection(
            payload,
            positive_pools=pools,
            penalty_pool=[],
            config=RunConfig(),
            blocked_ids=set(),
        )
        self.assertEqual(
            sum(len(ids) for ids in parsed["selected_positive_ids"].values()),
            15,
        )
        self.assertEqual(parsed["training_metrics"]["solver_positive_average"], 0.0)

    def test_selection_rejects_fewer_than_15(self) -> None:
        pools = selection_pools()
        payload = {
            "selected_positive_ids": {
                group: [item.candidate_id for item in pools[group][:4]]
                for group in GROUP_ORDER
            },
            "selected_penalty_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "15-18"):
            parse_selection(
                payload,
                positive_pools=pools,
                penalty_pool=[],
                config=RunConfig(),
                blocked_ids=set(),
            )

    def test_selection_rejects_too_many_easy_items(self) -> None:
        pools = selection_pools()
        for group in GROUP_ORDER:
            for item in pools[group]:
                item.validation.update(
                    {
                        "discriminative": False,
                        "easy_coverage": True,
                        "training_failed_solver_count": 0,
                        "training_false_rate": 0.0,
                        "failed_solver_ids": [],
                        "training_votes": {
                            "train1": {"true_count": 3, "false_count": 0},
                            "train2": {"true_count": 3, "false_count": 0},
                        },
                    }
                )
        payload = {
            "selected_positive_ids": {
                group: [item.candidate_id for item in pools[group][:5]]
                for group in GROUP_ORDER
            },
            "selected_penalty_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "discriminators"):
            parse_selection(
                payload,
                positive_pools=pools,
                penalty_pool=[],
                config=RunConfig(),
                blocked_ids=set(),
            )

    def test_selection_enforces_combined_negative_cap(self) -> None:
        pools = selection_pools()
        penalties = [
            make_candidate(
                f"N{index:02d}",
                polarity="negative",
                group="audio_edit_integration",
                weight=-5,
                severity=5,
            )
            for index in range(1, 4)
        ]
        payload = {
            "selected_positive_ids": {
                group: [item.candidate_id for item in pools[group][:5]]
                for group in GROUP_ORDER
            },
            "selected_penalty_ids": [item.candidate_id for item in penalties],
        }
        with self.assertRaisesRegex(ValueError, "Combined negative penalty"):
            parse_selection(
                payload,
                positive_pools=pools,
                penalty_pool=penalties,
                config=RunConfig(),
                blocked_ids=set(),
            )

    def test_training_metrics_and_regeneration_gate(self) -> None:
        pools = selection_pools(count=5)
        selected = [item for group in GROUP_ORDER for item in pools[group]]
        metrics = selection_training_metrics(selected, 3)
        self.assertEqual(metrics["solver_positive_average"], 0.0)
        self.assertEqual(metrics["easy_positive_count"], 0)
        self.assertTrue(regeneration_requirements(selected, RunConfig())["satisfied"])
        for item in selected:
            item.validation["discriminative"] = False
            item.validation["training_votes"] = {
                "train1": {"true_count": 3, "false_count": 0},
                "train2": {"true_count": 3, "false_count": 0},
            }
        requirements = regeneration_requirements(selected, RunConfig())
        self.assertFalse(requirements["satisfied"])
        self.assertIn("training_discrimination_gate", requirements["global_reasons"])
        self.assertEqual(set(requirements["requested_groups"]), set(GROUP_ORDER))

    def test_default_gate_allows_seven_low_weight_easy_items(self) -> None:
        pools = selection_pools(count=5)
        selected = [item for group in GROUP_ORDER for item in pools[group]]
        easy_ids = {
            "V01",
            "V02",
            "V03",
            "S01",
            "S02",
            "A01",
            "A02",
        }
        for item in selected:
            if item.candidate_id not in easy_ids:
                continue
            item.weight = 1
            item.validation.update(
                {
                    "discriminative": False,
                    "easy_coverage": True,
                    "training_failed_solver_count": 0,
                    "training_false_rate": 0.0,
                    "failed_solver_ids": [],
                    "training_votes": {
                        "train1": {"true_count": 3, "false_count": 0},
                        "train2": {"true_count": 3, "false_count": 0},
                    },
                }
            )

        requirements = regeneration_requirements(selected, RunConfig())
        self.assertTrue(requirements["satisfied"])
        self.assertEqual(requirements["required_discriminator_count"], 8)
        self.assertEqual(
            requirements["draft_training_metrics"]["easy_positive_count"],
            7,
        )

        eighth_easy = next(item for item in selected if item.candidate_id == "V04")
        eighth_easy.weight = 1
        eighth_easy.validation.update(
            {
                "discriminative": False,
                "easy_coverage": True,
                "training_failed_solver_count": 0,
                "training_false_rate": 0.0,
                "failed_solver_ids": [],
                "training_votes": {
                    "train1": {"true_count": 3, "false_count": 0},
                    "train2": {"true_count": 3, "false_count": 0},
                },
            }
        )
        requirements = regeneration_requirements(selected, RunConfig())
        self.assertFalse(requirements["satisfied"])
        self.assertIn(
            "total_discriminator_supply",
            requirements["global_reasons"],
        )

    def test_similarity_and_local_duplicate_verification(self) -> None:
        first = make_candidate(
            "S01",
            polarity="positive",
            group="edit_structure_quality",
        )
        first.predicate = "Does the edit avoid repeating one shot as padding?"
        second = make_candidate(
            "S02",
            polarity="positive",
            group="edit_structure_quality",
        )
        second.predicate = "Does the video avoid repeated use of one shot as padding?"
        self.assertGreater(jaccard_similarity(first.predicate, second.predicate), 0.8)
        kept, removed = lexical_deduplicate([first, second], 0.8)
        self.assertEqual([item.candidate_id for item in kept], ["S01"])
        self.assertEqual(removed[0]["removed_id"], "S02")
        verification = verify_semantic_removals([first, second], ["S02"], 0.8)
        self.assertEqual(verification["accepted_ids"], ["S02"])


class OutputAndScoringTests(unittest.TestCase):
    def selected(self) -> list[Candidate]:
        counts = {
            "visual_source_content": 4,
            "edit_structure_quality": 6,
            "audio_edit_integration": 5,
        }
        selected = [
            make_candidate(
                f"{PREFIXES[group]}{index:02d}",
                polarity="positive",
                group=group,
                weight=5,
            )
            for group, count in counts.items()
            for index in range(1, count + 1)
        ]
        selected.append(
            make_candidate(
                "N01",
                polarity="negative",
                group="audio_edit_integration",
                weight=-5,
                severity=5,
            )
        )
        return selected

    def test_flexible_vishvkrit_schema_and_training_penalty_report(self) -> None:
        selected = self.selected()
        rubrics = build_rubrics(selected, RunConfig())
        self.assertEqual([len(group["items"]) for group in rubrics], [4, 6, 5])
        report = negative_training_weight_report(selected, RunConfig())
        self.assertFalse(report["holdout_used"])
        self.assertEqual(report["combined_absolute_penalty"], 5)
        self.assertEqual(report["items"][0]["final_penalty"], -5)

    def test_majority_scoring_and_calibration_estimate(self) -> None:
        item = make_candidate(
            "V01",
            polarity="positive",
            group="visual_source_content",
            weight=3,
        )
        item.validation["training_votes"] = {
            "solver": {"true_count": 2, "false_count": 1},
            "minority": {"true_count": 1, "false_count": 2},
        }
        estimates = estimate_calibration_scores([item], 3)
        self.assertEqual(estimates, {"minority": 0.0, "solver": 1.0})
        judgment = {
            "videos": [{"video_id": "solver", "role": "training_solver"}],
            "tally": {
                "solver": {
                    "V01": {
                        "true_count": 2,
                        "false_count": 1,
                        "votes": [],
                    }
                }
            },
        }
        self.assertEqual(score_videos([item], judgment, 3)["solver"]["score"], 1.0)

    def test_final_summary_marks_holdout_untouched(self) -> None:
        selected = self.selected()
        tally: dict[str, dict[str, dict[str, object]]] = {}
        for video_id, positive_true, penalty_true in (
            ("oracle", 3, 0),
            ("holdout", 0, 3),
        ):
            tally[video_id] = {}
            for item in selected:
                true_count = positive_true if item.polarity == "positive" else penalty_true
                tally[video_id][item.candidate_id] = {
                    "true_count": true_count,
                    "false_count": 3 - true_count,
                    "votes": [],
                }
        judgment = {
            "videos": [
                {"video_id": "oracle", "role": "oracle"},
                {"video_id": "holdout", "role": "holdout_solver"},
            ],
            "tally": tally,
        }
        scores = score_videos(selected, judgment, 3)
        training_metrics = selection_training_metrics(selected, 3)
        summary = evaluation_summary(scores, RunConfig(), training_metrics)
        self.assertEqual(summary["status"], "PASS")
        self.assertTrue(summary["holdout_is_untouched"])
        self.assertEqual(summary["evaluation_mode"], "generator4_clean_holdout")

    def test_high_holdout_triggers_review_without_reweighting(self) -> None:
        training_metrics = {
            "solver_positive_average": 0.5,
            "oracle_training_positive_gap": 0.5,
            "universal_pass_weight_fraction": 0.1,
            "easy_positive_count": 1,
        }
        scores = {
            "oracle": {
                "role": "oracle",
                "score": 1.0,
                "group_scores": {group: 1.0 for group in GROUP_ORDER},
                "applied_penalty_points": 0,
            },
            "holdout": {
                "role": "holdout_solver",
                "score": 0.95,
                "group_scores": {group: 0.95 for group in GROUP_ORDER},
                "applied_penalty_points": 0,
            },
        }
        summary = evaluation_summary(scores, RunConfig(), training_metrics)
        self.assertEqual(summary["status"], "REVIEW_STRONG_SOLVERS")
        self.assertTrue(summary["holdout_is_untouched"])
        self.assertFalse(summary["overall_passed"])


class PipelineIntegrationTests(ManifestFixture, unittest.TestCase):
    def test_holdout_media_is_prepared_only_after_rubric_freeze(self) -> None:
        selected: list[Candidate] = []
        for group in GROUP_ORDER:
            for index in range(1, 6):
                selected.append(
                    make_candidate(
                        f"{PREFIXES[group]}{index:02d}",
                        polarity="positive",
                        group=group,
                        weight=1,
                    )
                )
        selected.append(
            make_candidate(
                "N01",
                polarity="negative",
                group="audio_edit_integration",
                weight=-1,
                severity=5,
            )
        )
        prepare_calls: list[list[str]] = []

        def fake_prepare(
            manifest,
            media_dir,
            *,
            target_mb,
            max_mb,
            max_width=1280,
            max_height=720,
        ):
            del target_mb, max_mb, max_width, max_height
            ids = [video.video_id for video in manifest.videos]
            prepare_calls.append(ids)
            media_dir.mkdir(parents=True, exist_ok=True)
            if any(video.role == "holdout_solver" for video in manifest.videos):
                self.assertTrue(
                    (media_dir.parent / "final_selection.json").is_file(),
                    "holdout media was prepared before rubric freeze",
                )
            return manifest, {video_id: {"mode": "fake"} for video_id in ids}

        def fake_design(
            _client,
            manifest,
            _config,
            _logger,
            *,
            checkpoint_path,
            positive_video_paths,
        ):
            del checkpoint_path
            self.assertFalse(manifest.by_role("holdout_solver"))
            self.assertEqual(len(positive_video_paths), 3)
            return selected, {"holdout_used": False}

        def fake_judge(
            _client,
            _manifest,
            _config,
            *,
            stage,
            candidates,
            videos,
            repetitions,
            checkpoint_path,
            logger,
        ):
            del checkpoint_path, logger
            tally = {}
            for video in videos:
                video_tally = {}
                for item in candidates:
                    if video.role == "oracle":
                        true_count = repetitions if item.polarity == "positive" else 0
                    else:
                        true_count = 0 if item.polarity == "positive" else repetitions
                    video_tally[item.candidate_id] = {
                        "true_count": true_count,
                        "false_count": repetitions - true_count,
                        "votes": [],
                    }
                tally[video.video_id] = video_tally
            return {
                "stage": stage,
                "videos": [video.as_dict() for video in videos],
                "records": [],
                "tally": tally,
            }

        def fake_selection(_client, _manifest, candidates, _config, *, logger):
            del logger
            return candidates, {
                "final_selection": {
                    "selected_positive_ids": {
                        group: [
                            item.candidate_id
                            for item in candidates
                            if item.polarity == "positive" and item.group == group
                        ]
                        for group in GROUP_ORDER
                    },
                    "selected_penalty_ids": ["N01"],
                }
            }

        class FakeClient:
            def __init__(self, **_kwargs):
                pass

            def usage_snapshot(self):
                return {}

        with tempfile.TemporaryDirectory() as output:
            with (
                mock.patch(
                    "rubrics_generator.pipeline.prepare_manifest_media",
                    side_effect=fake_prepare,
                ),
                mock.patch(
                    "rubrics_generator.pipeline.OpenRouterClient",
                    FakeClient,
                ),
                mock.patch(
                    "rubrics_generator.pipeline.design_candidates",
                    side_effect=fake_design,
                ),
                mock.patch(
                    "rubrics_generator.pipeline.judge_candidates",
                    side_effect=fake_judge,
                ),
                mock.patch(
                    "rubrics_generator.pipeline.final_semantic_selection",
                    side_effect=fake_selection,
                ),
            ):
                report = run_pipeline(
                    manifest=self.manifest,
                    config=RunConfig(),
                    output_dir=Path(output),
                    api_key="test",
                )

        self.assertEqual(prepare_calls[0], ["oracle", "train1", "train2"])
        self.assertEqual(prepare_calls[1], ["oracle", "train1", "train2"])
        self.assertEqual(prepare_calls[2], ["holdout"])
        self.assertTrue(report["rubric_frozen_before_holdout"])
        self.assertTrue(report["holdout_media_prepared"])
        self.assertTrue(report["summary"]["holdout_is_untouched"])
        self.assertEqual(report["summary"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
