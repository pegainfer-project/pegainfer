#!/usr/bin/env python3
"""Regression tests for scripts/eval/multichoice.py answer extractors."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "multichoice.py"
SPEC = importlib.util.spec_from_file_location("multichoice", SCRIPT_PATH)
assert SPEC is not None
multichoice = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = multichoice
assert SPEC.loader is not None
SPEC.loader.exec_module(multichoice)


class FirstCapitalTests(unittest.TestCase):
    def test_returns_first_uppercase_letter(self) -> None:
        self.assertEqual(multichoice.first_capital("B. because reasons"), "B")
        self.assertEqual(multichoice.first_capital("A"), "A")
        self.assertEqual(multichoice.first_capital("J. option"), "J")

    def test_skips_leading_non_uppercase_characters(self) -> None:
        self.assertEqual(multichoice.first_capital("  the answer is D"), "D")
        self.assertEqual(multichoice.first_capital("答案: C"), "C")
        self.assertEqual(multichoice.first_capital("123 hello World"), "W")

    def test_returns_empty_string_when_no_uppercase_exists(self) -> None:
        self.assertEqual(multichoice.first_capital(""), "")
        self.assertEqual(multichoice.first_capital("lowercase 123"), "")
        self.assertEqual(multichoice.first_capital("中文答案"), "")

    def test_preserves_non_ascii_uppercase(self) -> None:
        self.assertEqual(multichoice.first_capital("Éclair"), "É")


class MmluProExtractTests(unittest.TestCase):
    def test_extracts_parenthesized_letter(self) -> None:
        self.assertEqual(multichoice.mmlupro_extract("The answer is (B)"), "B")
        self.assertEqual(multichoice.mmlupro_extract("answer is (A)"), "A")

    def test_extracts_bare_letter(self) -> None:
        self.assertEqual(multichoice.mmlupro_extract("the answer is C"), "C")
        self.assertEqual(multichoice.mmlupro_extract("the answer is D."), "D")
        self.assertEqual(multichoice.mmlupro_extract("answer is J"), "J")

    def test_returns_first_match(self) -> None:
        text = "The answer is (B)\nThe answer is C"
        self.assertEqual(multichoice.mmlupro_extract(text), "B")

    def test_returns_empty_string_without_match(self) -> None:
        self.assertEqual(multichoice.mmlupro_extract(""), "")
        self.assertEqual(multichoice.mmlupro_extract("no conclusion here"), "")
        self.assertEqual(multichoice.mmlupro_extract("The answer is K"), "")
        self.assertEqual(multichoice.mmlupro_extract("Answer is B"), "")
        self.assertEqual(multichoice.mmlupro_extract("ANSWER IS B"), "")


class SgExtractLabelsTests(unittest.TestCase):
    def test_returns_none_for_non_string_input(self) -> None:
        self.assertIsNone(multichoice.sg_extract_labels(None))
        self.assertIsNone(multichoice.sg_extract_labels(5))
        self.assertIsNone(multichoice.sg_extract_labels(["A"]))
        self.assertIsNone(multichoice.sg_extract_labels(b"Answer: A"))

    def test_extracts_marker_letter_without_reading_a_of_answer(self) -> None:
        self.assertEqual(multichoice.sg_extract_labels("Answer: B"), "B")
        self.assertEqual(multichoice.sg_extract_labels("Final Answer: C"), "C")
        self.assertEqual(multichoice.sg_extract_labels("answer: D"), "D")
        self.assertEqual(multichoice.sg_extract_labels("**Answer: B**"), "B")

    def test_extracts_the_answer_is_forms(self) -> None:
        self.assertEqual(multichoice.sg_extract_labels("The answer is B"), "B")
        self.assertEqual(
            multichoice.sg_extract_labels("The final answer is (C)"), "C"
        )
        self.assertEqual(
            multichoice.sg_extract_labels("The correct option is D"), "D"
        )

    def test_extracts_latex_wrapped_letters(self) -> None:
        self.assertEqual(
            multichoice.sg_extract_labels(r"Answer: \boxed{B}"), "B"
        )
        self.assertEqual(
            multichoice.sg_extract_labels(r"The answer is \boxed{C}"), "C"
        )

    def test_extracts_bare_label_line(self) -> None:
        self.assertEqual(multichoice.sg_extract_labels("B"), "B")
        self.assertEqual(multichoice.sg_extract_labels("B."), "B")
        self.assertEqual(multichoice.sg_extract_labels("(B)"), "B")
        self.assertEqual(multichoice.sg_extract_labels("- C"), "C")
        self.assertEqual(multichoice.sg_extract_labels("**D**"), "D")

    def test_prefers_last_line_over_full_text(self) -> None:
        self.assertEqual(
            multichoice.sg_extract_labels("Answer: A\nAnswer: B"), "B"
        )
        self.assertEqual(
            multichoice.sg_extract_labels("The answer is A\n\nB"), "B"
        )

    def test_falls_back_to_full_text_when_last_line_has_no_label(self) -> None:
        self.assertEqual(
            multichoice.sg_extract_labels(
                "The answer is A\nsome trailing explanation"
            ),
            "A",
        )
        self.assertEqual(
            multichoice.sg_extract_labels("Answer: C\nno marker here"), "C"
        )

    def test_trims_trailing_whitespace_before_split(self) -> None:
        self.assertEqual(
            multichoice.sg_extract_labels("Answer: B   \n   "), "B"
        )

    def test_returns_none_when_no_label_matches(self) -> None:
        self.assertIsNone(multichoice.sg_extract_labels(""))
        self.assertIsNone(multichoice.sg_extract_labels("   "))
        self.assertIsNone(multichoice.sg_extract_labels("no answer here"))
        self.assertIsNone(multichoice.sg_extract_labels("Answer: K"))

    def test_respects_custom_letter_range(self) -> None:
        self.assertEqual(multichoice.sg_extract_labels("Answer: B", "ABCD"), "B")
        self.assertIsNone(multichoice.sg_extract_labels("Answer: E", "ABCD"))
        self.assertEqual(multichoice.sg_extract_labels("Answer: J"), "J")

    def test_invalid_letter_pattern_fails_closed(self) -> None:
        self.assertIsNone(multichoice.sg_extract_labels("Answer: A", "["))


class SgExtractContentTests(unittest.TestCase):
    def test_returns_none_for_bad_inputs(self) -> None:
        self.assertIsNone(multichoice.sg_extract_content(None, ["Paris"]))
        self.assertIsNone(multichoice.sg_extract_content(5, ["Paris"]))
        self.assertIsNone(multichoice.sg_extract_content("Answer: Paris", None))
        self.assertIsNone(multichoice.sg_extract_content("Answer: Paris", ("Paris",)))
        self.assertIsNone(multichoice.sg_extract_content("Answer: Paris", "Paris"))

    def test_returns_none_for_empty_options_list(self) -> None:
        self.assertIsNone(multichoice.sg_extract_content("Answer: Paris", []))

    def test_extracts_content_after_markers(self) -> None:
        options = ["Paris", "Rome"]
        self.assertEqual(
            multichoice.sg_extract_content("The answer is Paris", options), "Paris"
        )
        self.assertEqual(
            multichoice.sg_extract_content("The correct option is Rome", options),
            "Rome",
        )
        self.assertEqual(
            multichoice.sg_extract_content("Answer: Paris", options), "Paris"
        )
        self.assertEqual(
            multichoice.sg_extract_content("answer: Rome", options), "Rome"
        )
        self.assertEqual(
            multichoice.sg_extract_content("**Answer: Paris**", options), "Paris"
        )
        self.assertEqual(
            multichoice.sg_extract_content(r"Answer: \boxed{Rome}", options), "Rome"
        )
        self.assertEqual(
            multichoice.sg_extract_content("The answer is Paris.", options), "Paris"
        )

    def test_extracts_bare_content_line(self) -> None:
        options = ["Paris", "Rome"]
        self.assertEqual(multichoice.sg_extract_content("Paris", options), "Paris")
        self.assertEqual(multichoice.sg_extract_content("(Rome)", options), "Rome")
        self.assertEqual(multichoice.sg_extract_content("**Paris**", options), "Paris")

    def test_prefers_last_line_over_full_text(self) -> None:
        options = ["Paris", "Rome"]
        self.assertEqual(
            multichoice.sg_extract_content("Answer: Rome\nAnswer: Paris", options),
            "Paris",
        )
        self.assertEqual(
            multichoice.sg_extract_content("The answer is Rome\n\nParis", options),
            "Paris",
        )

    def test_falls_back_to_full_text_when_last_line_has_no_match(self) -> None:
        options = ["Paris", "Rome"]
        self.assertEqual(
            multichoice.sg_extract_content(
                "The answer is Paris\nsome trailing explanation", options
            ),
            "Paris",
        )
        self.assertEqual(
            multichoice.sg_extract_content("Answer: Rome\nno marker here", options),
            "Rome",
        )

    def test_longer_prefix_option_wins_in_either_order(self) -> None:
        short_first = ["New York", "New York City"]
        long_first = ["New York City", "New York"]
        for options in (short_first, long_first):
            with self.subTest(options=options):
                self.assertEqual(
                    multichoice.sg_extract_content(
                        "Answer: New York City", options
                    ),
                    "New York City",
                )
                self.assertEqual(
                    multichoice.sg_extract_content(
                        "The answer is New York", options
                    ),
                    "New York",
                )
                self.assertEqual(
                    multichoice.sg_extract_content(
                        "Answer: New York City.", options
                    ),
                    "New York City",
                )
                self.assertEqual(
                    multichoice.sg_extract_content("New York", options), "New York"
                )
                self.assertEqual(
                    multichoice.sg_extract_content(
                        "New York City", options
                    ),
                    "New York City",
                )

    def test_escapes_regex_metacharacters_in_options(self) -> None:
        self.assertEqual(
            multichoice.sg_extract_content(
                "The answer is C++", ["C++", "C#", "Java"]
            ),
            "C++",
        )
        self.assertEqual(
            multichoice.sg_extract_content("Answer: A.B", ["A.B", "AB"]), "A.B"
        )
        self.assertEqual(
            multichoice.sg_extract_content("Answer: x(y)", ["x(y)", "x"]), "x(y)"
        )

    def test_returns_none_when_no_option_matches(self) -> None:
        options = ["Paris", "Rome"]
        self.assertIsNone(multichoice.sg_extract_content("", options))
        self.assertIsNone(multichoice.sg_extract_content("no answer here", options))
        self.assertIsNone(multichoice.sg_extract_content("Answer: London", options))
        self.assertIsNone(multichoice.sg_extract_content("Answer: Paris", []))


if __name__ == "__main__":
    unittest.main()
