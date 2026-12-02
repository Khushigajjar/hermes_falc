import unittest
import spacy

from validators.meaning_validator import check_protected_elements


class TestMeaningRegressions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.nlp = spacy.load("fr_core_news_md")

    def test_personalized_support_is_not_equivalent_to_adapted_support(self):
        original = (
            "La municipalité propose un accompagnement personnalisé "
            "aux personnes âgées."
        )
        simplified = (
            "La mairie propose un accompagnement adapté "
            "aux personnes âgées."
        )

        result = check_protected_elements(
            original, simplified, self.nlp
        )

        self.assertIn(
            "personalized_support",
            result["content_anchor_check"][
                "potentially_missing_content_anchors"
            ],
        )

    def test_valid_personalized_support_paraphrase(self):
        original = (
            "La municipalité propose un accompagnement personnalisé "
            "aux personnes âgées."
        )
        simplified = (
            "La mairie propose une aide personnalisée aux seniors."
        )

        result = check_protected_elements(
            original, simplified, self.nlp
        )

        self.assertNotIn(
            "personalized_support",
            result["content_anchor_check"][
                "potentially_missing_content_anchors"
            ],
        )

    def test_decision_is_not_rewritten_as_completed_action(self):
        original = (
            "La municipalité a décidé de mettre en place un dispositif."
        )
        simplified = (
            "La municipalité a mis en place un dispositif."
        )

        result = check_protected_elements(
            original, simplified, self.nlp
        )

        self.assertTrue(
            any(
                "decision to implement" in warning
                for warning in result["warnings"]
            )
        )

    def test_decision_paraphrase_is_not_flagged(self):
        original = (
            "La municipalité a décidé de mettre en place un dispositif."
        )
        simplified = (
            "La municipalité a décidé de créer un dispositif."
        )

        result = check_protected_elements(
            original, simplified, self.nlp
        )

        self.assertFalse(
            any(
                "decision to implement" in warning
                for warning in result["warnings"]
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)