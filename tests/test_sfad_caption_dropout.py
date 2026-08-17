import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from simpletuner.helpers.training.sfad import (
    SFAD_POLICY_VERSION,
    CaptionStatistics,
    ProtectedPhraseMatcher,
    SFADPolicy,
    SFADCaptionVariant,
    SFADRuntimeConfig,
    SFADStatisticsArtifact,
    SFADStatisticsBuilder,
    SFADStatisticsCorruptionError,
    SFADStatisticsSpec,
    build_sfad_caption_variants,
    caption_records_fingerprint,
    select_sfad_caption_variant,
    sfad_variant_cache_key,
    text_embedding_cache_fingerprint,
)


class CaptionStatisticsTests(unittest.TestCase):
    def test_unicode_punctuation_and_repeated_words_use_document_frequency(self):
        statistics = CaptionStatistics(case_sensitive=False)
        statistics.observe("Café, cafe\u0301 CAFÉ! fox fox.")
        statistics.observe("café bird")

        self.assertEqual(statistics.caption_count, 2)
        self.assertEqual(statistics.token_counts["café"], 2)
        self.assertEqual(statistics.token_counts["fox"], 1)
        self.assertEqual(statistics.token_counts["bird"], 1)
        self.assertEqual(statistics.pair_count("café", "fox"), 1)
        self.assertEqual(statistics.pair_count("fox", "café"), 1)
        self.assertEqual(statistics.pair_count("fox", "fox"), 0)

    def test_empty_and_punctuation_only_captions_are_counted_but_add_no_tokens(self):
        statistics = CaptionStatistics()
        statistics.observe("")
        statistics.observe("... !!!")

        self.assertEqual(statistics.caption_count, 2)
        self.assertEqual(dict(statistics.token_counts), {})
        self.assertEqual(dict(statistics.pair_counts), {})

    def test_versioned_serialization_is_canonical_and_rejects_wrong_version(self):
        statistics = CaptionStatistics(case_sensitive=True)
        statistics.observe("Red fox")
        statistics.observe("red bird")

        payload = statistics.to_dict()
        restored = CaptionStatistics.from_dict(payload)

        self.assertEqual(payload["version"], SFAD_POLICY_VERSION)
        self.assertEqual(restored.to_dict(), payload)
        self.assertEqual(restored.fingerprint(), statistics.fingerprint())
        invalid = dict(payload, version=SFAD_POLICY_VERSION + 1)
        with self.assertRaisesRegex(ValueError, "version"):
            CaptionStatistics.from_dict(invalid)


class SFADRuntimeConfigTests(unittest.TestCase):
    def test_global_default_is_disabled_and_dataset_values_override_global_values(self):
        defaults = SFADRuntimeConfig.from_sources(SimpleNamespace())
        configured = SFADRuntimeConfig.from_sources(
            SimpleNamespace(
                sfad_caption_dropout_enabled=True,
                sfad_protected_phrases="global trigger",
                sfad_p_max=0.4,
                sfad_statistics_scope="dataset",
            ),
            {
                "sfad_protected_phrases": "red fox style\n@person",
                "sfad_p_max": 0.6,
                "sfad_variant_count": 7,
                "sfad_statistics_scope": "caption",
            },
        )

        self.assertFalse(defaults.enabled)
        self.assertEqual(defaults.statistics_scope, "dataset")
        self.assertTrue(configured.enabled)
        self.assertEqual(configured.protected_phrases, ("red fox style", "@person"))
        self.assertEqual(configured.p_max, 0.6)
        self.assertEqual(configured.variant_count, 7)
        self.assertEqual(configured.statistics_scope, "caption")

    def test_string_false_is_not_treated_as_enabled_and_invalid_scope_is_rejected(self):
        self.assertFalse(SFADRuntimeConfig.from_sources({"sfad_caption_dropout_enabled": "false"}).enabled)
        with self.assertRaisesRegex(ValueError, "statistics_scope"):
            SFADRuntimeConfig.from_sources({"sfad_statistics_scope": "global"})


class SFADStatisticsCacheTests(unittest.TestCase):
    @staticmethod
    def records():
        return (
            ("sample-a", "red fox style portrait portrait"),
            ("sample-b", "red fox style blonde hair"),
            ("sample-c", "blue bird landscape"),
        )

    def spec(self, **overrides):
        values = {
            "dataset_fingerprint": caption_records_fingerprint(self.records()),
            "protected_phrases": ("red fox style",),
            "case_sensitive": False,
            "max_tokens": 32,
            "max_pairs": 64,
        }
        values.update(overrides)
        return SFADStatisticsSpec(**values)

    def test_cache_key_covers_dataset_policy_tokenizer_and_triggers(self):
        baseline = self.spec()

        self.assertNotEqual(baseline.fingerprint(), self.spec(dataset_fingerprint="f" * 64).fingerprint())
        self.assertNotEqual(baseline.fingerprint(), self.spec(policy_version=baseline.policy_version + 1).fingerprint())
        self.assertNotEqual(baseline.fingerprint(), self.spec(case_sensitive=True).fingerprint())
        self.assertNotEqual(baseline.fingerprint(), self.spec(protected_phrases=("another trigger",)).fingerprint())

    def test_bounded_builder_is_deterministic_and_never_exceeds_limits(self):
        records = tuple((f"sample-{index}", f"trigger token-{index} common") for index in range(100))
        spec = SFADStatisticsSpec(
            dataset_fingerprint=caption_records_fingerprint(records),
            protected_phrases=("trigger",),
            max_tokens=7,
            max_pairs=5,
        )

        first = SFADStatisticsBuilder(lambda: iter(records)).build(spec)
        second = SFADStatisticsBuilder(lambda: iter(records)).build(spec)

        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertLessEqual(len(first.statistics.token_counts), 7)
        self.assertLessEqual(len(first.statistics.pair_counts), 5)
        self.assertEqual(first.statistics.caption_count, 100)

    def test_protected_tokens_can_fill_the_entire_token_budget(self):
        records = (("sample", "trigger portrait landscape"),)
        spec = SFADStatisticsSpec(
            dataset_fingerprint=caption_records_fingerprint(records),
            protected_phrases=("trigger",),
            max_tokens=1,
            max_pairs=1,
        )

        artifact = SFADStatisticsBuilder(lambda: iter(records)).build(spec)

        self.assertEqual(dict(artifact.statistics.token_counts), {"trigger": 1})

    def test_atomic_round_trip_rejects_corruption_and_wrong_spec(self):
        artifact = SFADStatisticsBuilder(lambda: iter(self.records())).build(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "sfad-statistics.json"
            with mock.patch("simpletuner.helpers.training.sfad.os.replace", wraps=os.replace) as replace:
                artifact.write_atomic(destination)
            self.assertEqual(replace.call_count, 1)
            self.assertFalse(any(path.suffix == ".tmp" for path in destination.parent.iterdir()))
            self.assertEqual(SFADStatisticsArtifact.load(destination, expected_spec=self.spec()), artifact)

            with self.assertRaisesRegex(SFADStatisticsCorruptionError, "spec"):
                SFADStatisticsArtifact.load(destination, expected_spec=self.spec(case_sensitive=True))
            destination.write_text('{"truncated":', encoding="utf-8")
            with self.assertRaises(SFADStatisticsCorruptionError):
                SFADStatisticsArtifact.load(destination, expected_spec=self.spec())

    def test_build_or_load_invalidates_corrupt_cache(self):
        calls = 0

        def records():
            nonlocal calls
            calls += 1
            return iter(self.records())

        builder = SFADStatisticsBuilder(records)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "stats.json"
            destination.write_text("not-json", encoding="utf-8")
            artifact = builder.build_or_load(destination, self.spec())

        self.assertEqual(calls, 2)
        self.assertEqual(artifact.statistics.caption_count, 3)

    def test_distributed_build_runs_only_on_rank_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "stats.json"
            main_waits = []
            main = SimpleNamespace(is_main_process=True, wait_for_everyone=lambda: main_waits.append("wait"))
            calls = []
            builder = SFADStatisticsBuilder(lambda: calls.append("build") or iter(self.records()))
            expected = builder.build_distributed(destination, self.spec(), accelerator=main)

            worker_calls = []
            worker_waits = []
            worker = SimpleNamespace(is_main_process=False, wait_for_everyone=lambda: worker_waits.append("wait"))
            actual = SFADStatisticsBuilder(
                lambda: worker_calls.append("build") or iter(self.records())
            ).build_distributed(destination, self.spec(), accelerator=worker)

        self.assertEqual(expected, actual)
        self.assertEqual(calls, ["build", "build"])
        self.assertEqual(worker_calls, [])
        self.assertEqual(main_waits, ["wait"])
        self.assertEqual(worker_waits, ["wait"])

    def test_heartbeat_is_emitted_at_least_every_thirty_seconds_without_caption_text(self):
        ticks = iter((0.0, 31.0, 62.0, 93.0, 124.0, 155.0, 186.0, 217.0, 248.0, 279.0))
        events = []
        builder = SFADStatisticsBuilder(
            lambda: iter(self.records()),
            clock=lambda: next(ticks),
            heartbeat=events.append,
            heartbeat_interval_seconds=30.0,
        )

        builder.build(self.spec())

        self.assertGreaterEqual(len(events), 2)
        self.assertTrue(all("caption" not in event and "text" not in event for event in events))
        elapsed = [event["elapsed"] for event in events]
        self.assertTrue(all(second - first <= 31.0 for first, second in zip(elapsed, elapsed[1:])))


class ProtectedPhraseMatcherTests(unittest.TestCase):
    def test_longest_match_wins_and_unrelated_substrings_do_not_match(self):
        matcher = ProtectedPhraseMatcher(["red", "red fox", "red fox style"])
        caption = "RED FOX STYLE beside a red fox in infrared light"

        matches = matcher.find_matches(caption)

        self.assertEqual([match.text for match in matches], ["RED FOX STYLE", "red fox"])
        self.assertEqual([match.phrase for match in matches], ["red fox style", "red fox"])
        self.assertNotIn("infrared", [match.text for match in matches])

    def test_case_sensitive_matching_and_unicode_normalization_are_configurable(self):
        insensitive = ProtectedPhraseMatcher(["café", "red fox"])
        sensitive = ProtectedPhraseMatcher(["Red Fox"], case_sensitive=True)

        self.assertEqual(insensitive.find_matches("CAFE\u0301 and ＲＥＤ fox")[0].text, "CAFE\u0301")
        self.assertEqual(len(insensitive.find_matches("CAFE\u0301 and ＲＥＤ fox")), 2)
        self.assertEqual(len(sensitive.find_matches("Red Fox and red fox")), 1)
        self.assertEqual(sensitive.find_matches("Red Fox and red fox")[0].text, "Red Fox")

    def test_phrase_words_must_be_separated_by_whitespace_not_punctuation(self):
        matcher = ProtectedPhraseMatcher(["red fox"])

        self.assertEqual(matcher.find_matches("red, fox"), ())
        self.assertEqual(matcher.find_matches("red\tfox")[0].text, "red\tfox")


class SFADPolicyTests(unittest.TestCase):
    @staticmethod
    def statistics() -> CaptionStatistics:
        statistics = CaptionStatistics()
        statistics.observe("red fox style blonde portrait jewelry")
        statistics.observe("red fox style blonde closeup")
        statistics.observe("blue bird portrait")
        return statistics

    def test_probability_bounds_and_schedule_configuration_are_validated(self):
        with self.assertRaisesRegex(ValueError, "p_min"):
            SFADPolicy(protected_phrases=["trigger"], p_min=-0.1)
        with self.assertRaisesRegex(ValueError, "p_max"):
            SFADPolicy(protected_phrases=["trigger"], p_max=1.1)
        with self.assertRaisesRegex(ValueError, "p_min.*p_max"):
            SFADPolicy(protected_phrases=["trigger"], p_min=0.8, p_max=0.2)
        with self.assertRaisesRegex(ValueError, "alpha"):
            SFADPolicy(protected_phrases=["trigger"], alpha=math.inf)
        with self.assertRaisesRegex(ValueError, "full_strength_steps"):
            SFADPolicy(protected_phrases=["trigger"], warmup_steps=10, full_strength_steps=5)

    def test_full_dropout_preserves_complete_longest_trigger_and_nonempty_fallback(self):
        policy = SFADPolicy(
            protected_phrases=["red", "red fox", "red fox style"],
            p_min=1.0,
            p_max=1.0,
            full_strength_steps=1,
        )

        result = policy.apply(
            "portrait of RED FOX STYLE, blonde hair",
            self.statistics(),
            sample_id="sample-1",
            step=10,
        )

        self.assertEqual(result.caption, "RED FOX STYLE")
        self.assertEqual(result.protected_phrases, 1)
        self.assertEqual(result.dropped_tokens, 4)
        self.assertGreater(result.output_tokens, 0)

        whitespace = SFADPolicy(
            protected_phrases=["red fox"],
            p_min=1.0,
            p_max=1.0,
            full_strength_steps=1,
        ).apply("portrait RED\tFOX", self.statistics(), sample_id="sample-2", step=10)
        self.assertEqual(whitespace.caption, "RED\tFOX")

    def test_fixed_seed_step_and_sample_identity_are_deterministic(self):
        policy = SFADPolicy(
            protected_phrases=["red fox style"],
            p_min=0.45,
            p_max=0.45,
            seed=1234,
            full_strength_steps=1,
        )
        statistics = self.statistics()

        first = policy.apply("red fox style blonde portrait jewelry", statistics, sample_id="same", step=7)
        second = policy.apply("red fox style blonde portrait jewelry", statistics, sample_id="same", step=7)
        outputs = {
            policy.apply(
                "red fox style blonde portrait jewelry",
                statistics,
                sample_id=f"sample-{index}",
                step=7,
            ).caption
            for index in range(32)
        }

        self.assertEqual(first, second)
        self.assertGreater(len(outputs), 1)

    def test_warmup_no_trigger_empty_and_short_caption_paths_are_safe(self):
        policy = SFADPolicy(
            protected_phrases=["red fox style"],
            p_min=1.0,
            p_max=1.0,
            warmup_steps=20,
            full_strength_steps=40,
        )
        statistics = self.statistics()

        warmup = policy.apply("red fox style portrait", statistics, sample_id="a", step=10)
        no_trigger = policy.apply("ordinary landscape", statistics, sample_id="b", step=50)
        empty = policy.apply("", statistics, sample_id="c", step=50)
        trigger_only = policy.apply("red fox style", statistics, sample_id="d", step=50)

        self.assertEqual(warmup.caption, "red fox style portrait")
        self.assertEqual(warmup.effective_strength, 0.0)
        self.assertEqual(no_trigger.caption, "ordinary landscape")
        self.assertEqual(no_trigger.skipped_reason, "no_protected_phrase")
        self.assertEqual(empty.caption, "")
        self.assertEqual(empty.skipped_reason, "empty_caption")
        self.assertEqual(trigger_only.caption, "red fox style")

    def test_frequency_shaping_increases_probability_for_trigger_associated_words(self):
        policy = SFADPolicy(
            protected_phrases=["red fox style"],
            p_min=0.0,
            p_max=1.0,
            alpha=20.0,
            center=0.75,
            full_strength_steps=1,
        )
        statistics = self.statistics()

        blonde = policy.token_drop_probability("blonde", ("red", "fox", "style"), statistics, step=10)
        portrait = policy.token_drop_probability("portrait", ("red", "fox", "style"), statistics, step=10)

        self.assertGreater(blonde, 0.95)
        self.assertLess(portrait, 0.1)
        self.assertGreaterEqual(blonde, policy.p_min)
        self.assertLessEqual(blonde, policy.p_max)

    def test_policy_serialization_contains_all_behavioral_inputs(self):
        policy = SFADPolicy(
            protected_phrases=["Red Fox", "@person"],
            case_sensitive=True,
            p_min=0.1,
            p_max=0.6,
            alpha=8.0,
            center=0.4,
            warmup_steps=5,
            full_strength_steps=50,
            beta=3.0,
            seed=99,
        )

        restored = SFADPolicy.from_dict(policy.to_dict())

        self.assertEqual(restored.to_dict(), policy.to_dict())
        self.assertEqual(restored.fingerprint(), policy.fingerprint())


class SFADCaptionVariantTests(unittest.TestCase):
    def setUp(self):
        self.statistics = CaptionStatistics()
        self.statistics.observe("red fox style blonde portrait jewelry")
        self.statistics.observe("red fox style blonde closeup")
        self.policy = SFADPolicy(
            protected_phrases=["red", "red fox", "red fox style"],
            p_min=0.45,
            p_max=0.45,
            full_strength_steps=1,
            seed=77,
        )

    def test_variants_are_bounded_stable_nonempty_and_protect_longest_phrase(self):
        first = build_sfad_caption_variants(
            "portrait of RED FOX STYLE, blonde hair jewelry",
            sample_id="dataset:sample.png",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=5,
        )
        second = build_sfad_caption_variants(
            "portrait of RED FOX STYLE, blonde hair jewelry",
            sample_id="dataset:sample.png",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=5,
        )

        self.assertEqual(first, second)
        self.assertGreaterEqual(len(first), 1)
        self.assertLessEqual(len(first), 5)
        self.assertTrue(all(isinstance(variant, SFADCaptionVariant) for variant in first))
        self.assertTrue(all(variant.caption.strip() for variant in first))
        self.assertTrue(all("red fox style" in variant.caption.casefold() for variant in first))
        self.assertEqual(len({variant.caption for variant in first}), len(first))
        self.assertEqual(len({variant.variant_id for variant in first}), len(first))
        self.assertTrue(first[0].is_original)

    def test_duplicate_variants_collapse_and_original_is_the_nonempty_fallback(self):
        policy = SFADPolicy(
            protected_phrases=["red fox style"],
            p_min=1.0,
            p_max=1.0,
            full_strength_steps=1,
        )
        variants = build_sfad_caption_variants(
            "red fox style portrait",
            sample_id="sample",
            policy=policy,
            statistics=self.statistics,
            variant_count=20,
        )

        self.assertEqual([variant.caption for variant in variants], ["red fox style portrait", "red fox style"])

    def test_original_only_variant_reports_caption_skipped_when_no_trigger_matches(self):
        variants = build_sfad_caption_variants(
            "ordinary landscape without the configured subject",
            sample_id="sample-without-trigger",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=4,
        )

        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0].metrics["sfad/skipped_captions"], 1.0)

    def test_selection_is_resume_and_rank_stable_for_epoch_and_global_step(self):
        variants = build_sfad_caption_variants(
            "red fox style blonde portrait jewelry",
            sample_id="sample",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=6,
        )

        first = select_sfad_caption_variant(
            variants,
            seed=123,
            sample_id="sample",
            epoch=4,
            global_step=91,
            effective_strength=1.0,
        )
        resumed = select_sfad_caption_variant(
            tuple(variants),
            seed=123,
            sample_id="sample",
            epoch=4,
            global_step=91,
            effective_strength=1.0,
        )
        warmup = select_sfad_caption_variant(
            variants,
            seed=123,
            sample_id="sample",
            epoch=4,
            global_step=91,
            effective_strength=0.0,
        )

        self.assertEqual(first, resumed)
        self.assertEqual(warmup, variants[0])

    def test_variant_cache_key_is_versioned_and_does_not_replace_base_identity(self):
        key = sfad_variant_cache_key("dataset:sample.png", "abc123")

        self.assertEqual(key, "dataset:sample.png::sfad-v1::abc123")

    def test_variant_identity_includes_tokenizer_and_encoder_identity(self):
        encoder_a = SimpleNamespace(config=SimpleNamespace(_name_or_path="org/encoder-a", _commit_hash="rev-a"))
        encoder_b = SimpleNamespace(config=SimpleNamespace(_name_or_path="org/encoder-b", _commit_hash="rev-b"))
        tokenizer = SimpleNamespace(name_or_path="org/tokenizer", init_kwargs={"revision": "stable"})
        fingerprint_a = text_embedding_cache_fingerprint(None, [encoder_a], [tokenizer])
        fingerprint_b = text_embedding_cache_fingerprint(None, [encoder_b], [tokenizer])

        first = build_sfad_caption_variants(
            "red fox style portrait",
            sample_id="sample",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=3,
            encoder_fingerprint=fingerprint_a,
        )
        second = build_sfad_caption_variants(
            "red fox style portrait",
            sample_id="sample",
            policy=self.policy,
            statistics=self.statistics,
            variant_count=3,
            encoder_fingerprint=fingerprint_b,
        )

        self.assertNotEqual(fingerprint_a, fingerprint_b)
        self.assertNotEqual([variant.variant_id for variant in first], [variant.variant_id for variant in second])


if __name__ == "__main__":
    unittest.main()
