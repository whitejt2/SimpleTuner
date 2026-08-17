import math
import unittest

from simpletuner.helpers.training.sfad import (
    SFAD_POLICY_VERSION,
    CaptionStatistics,
    ProtectedPhraseMatcher,
    SFADPolicy,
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


if __name__ == "__main__":
    unittest.main()
