#!/usr/bin/env python3
"""Unit tests for scripts/eval/gsm8k.py."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "gsm8k.py"


def _load_gsm8k():
    spec = importlib.util.spec_from_file_location("gsm8k", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gsm8k = _load_gsm8k()


class StripThinkTests(unittest.TestCase):
    def test_plain_text_is_stripped_without_modification(self) -> None:
        self.assertEqual(gsm8k.strip_think("  Final answer #### 42  "), "Final answer #### 42")

    def test_removes_closed_multiline_think_block(self) -> None:
        raw = "<think>\nQuestion: scratch work\n2 + 2 = 4\n</think>\nThe answer is #### 4"
        self.assertEqual(gsm8k.strip_think(raw), "The answer is #### 4")

    def test_removes_multiple_closed_think_blocks(self) -> None:
        raw = "Step 1 <think>hidden</think> -> <think>\nmore\n</think> #### 19"
        self.assertEqual(gsm8k.strip_think(raw), "Step 1  ->  #### 19")

    def test_removes_unclosed_think_block(self) -> None:
        raw = "<think>running out of max_tokens before closing"
        self.assertEqual(gsm8k.strip_think(raw), "")

    def test_keeps_text_before_unclosed_think_block(self) -> None:
        raw = "Partial reasoning<think>closed</think> and answer<think>truncated tail"
        self.assertEqual(gsm8k.strip_think(raw), "Partial reasoning and answer")

    def test_empty_think_block(self) -> None:
        self.assertEqual(gsm8k.strip_think("<think></think>  #### 0 "), "#### 0")


class ExtractAnswerStrictTests(unittest.TestCase):
    def test_extracts_integer_after_marker(self) -> None:
        self.assertEqual(gsm8k.extract_answer_strict("Work...\n#### 72"), "72")

    def test_strips_commas_and_allows_compact_spacing(self) -> None:
        self.assertEqual(gsm8k.extract_answer_strict("####1,234,567"), "1234567")

    def test_extracts_negative_and_decimal_values(self) -> None:
        self.assertEqual(gsm8k.extract_answer_strict("####   -12.5"), "-12.5")

    def test_returns_none_without_marker(self) -> None:
        self.assertIsNone(gsm8k.extract_answer_strict("The answer is 72."))

    def test_returns_none_when_marker_has_no_number(self) -> None:
        self.assertIsNone(gsm8k.extract_answer_strict("#### not a number"))

    def test_uses_first_marker_match(self) -> None:
        self.assertEqual(gsm8k.extract_answer_strict("#### 10\n#### 20"), "10")


class ExtractAnswerFlexibleTests(unittest.TestCase):
    def test_returns_last_number_and_strips_trailing_period(self) -> None:
        text = "She bought 3 apples for 12 dollars, leaving 42."
        self.assertEqual(gsm8k.extract_answer_flexible(text), "42")

    def test_strips_currency_symbol_and_commas(self) -> None:
        self.assertEqual(gsm8k.extract_answer_flexible("Total cost is $1,250."), "1250")

    def test_preserves_negative_decimal_with_currency(self) -> None:
        self.assertEqual(gsm8k.extract_answer_flexible("Net change: -$18.75."), "-18.75")

    def test_extracts_single_digit_and_negative_single_digit(self) -> None:
        self.assertEqual(gsm8k.extract_answer_flexible("Answer: 7"), "7")
        self.assertEqual(gsm8k.extract_answer_flexible("Offset: -3"), "-3")

    def test_returns_none_when_no_number_present(self) -> None:
        self.assertIsNone(gsm8k.extract_answer_flexible("No numeric answer found."))


class ExtractGoldTests(unittest.TestCase):
    def test_extracts_standard_gsm8k_gold(self) -> None:
        answer = "Natalia sold 48/2 = 24 clips in May.\n48+24 = 72 clips.\n#### 72"
        self.assertEqual(gsm8k.extract_gold(answer), "72")

    def test_strips_commas_and_preserves_sign_and_decimal(self) -> None:
        self.assertEqual(gsm8k.extract_gold("#### 12,345"), "12345")
        self.assertEqual(gsm8k.extract_gold("#### -0.25"), "-0.25")

    def test_raises_value_error_when_marker_missing_or_non_numeric(self) -> None:
        with self.assertRaises(ValueError):
            gsm8k.extract_gold("The answer is 72")
        with self.assertRaises(ValueError):
            gsm8k.extract_gold("#### unknown")


class NormalizeTests(unittest.TestCase):
    def test_strips_whitespace_and_leading_zeros(self) -> None:
        self.assertEqual(gsm8k.normalize("  0042  "), "42")

    def test_preserves_zero(self) -> None:
        self.assertEqual(gsm8k.normalize("0"), "0")
        self.assertEqual(gsm8k.normalize("  0000 "), "0")

    def test_strips_trailing_dots(self) -> None:
        self.assertEqual(gsm8k.normalize("42."), "42")
        self.assertEqual(gsm8k.normalize("  007... "), "7")

    def test_preserves_negative_and_decimal_numbers(self) -> None:
        self.assertEqual(gsm8k.normalize(" -15.5 "), "-15.5")
        self.assertEqual(gsm8k.normalize("-42."), "-42")


class CliImportsAndTimeoutTests(unittest.TestCase):
    def test_does_not_import_transformers(self) -> None:
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])
        self.assertNotIn("transformers", imported_modules)

    def test_parser_keeps_tokenizer_and_configures_timeout(self) -> None:
        parser = gsm8k.build_parser()
        args = parser.parse_args(
            [
                "--base-url",
                "http://localhost:8000/v1/completions",
                "--model",
                "Qwen3.5-4B",
                "--tokenizer",
                "models/Qwen3.5-4B",
            ]
        )
        self.assertEqual(args.tokenizer, "models/Qwen3.5-4B")
        self.assertEqual(args.timeout, gsm8k.DEFAULT_TIMEOUT)
        self.assertGreater(args.timeout, 0)

        custom = parser.parse_args(
            [
                "--base-url",
                "http://localhost:8000/v1/completions",
                "--model",
                "Qwen3.5-4B",
                "--timeout",
                "12.5",
            ]
        )
        self.assertEqual(custom.timeout, 12.5)

    def test_parser_rejects_non_positive_or_non_finite_timeout(self) -> None:
        parser = gsm8k.build_parser()
        for bad in ("0", "-5", "nan", "inf"):
            with (
                self.subTest(timeout=bad),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parser.parse_args(
                    [
                        "--base-url",
                        "http://localhost:8000/v1/completions",
                        "--model",
                        "Qwen3.5-4B",
                        "--timeout",
                        bad,
                    ]
                )

    def test_main_forwards_timeout_and_accepts_tokenizer(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, object]:
                return {
                    "choices": [
                        {
                            "text": "<think>2+2=4</think>\n#### 4",
                            "finish_reason": "stop",
                        }
                    ]
                }

        def fake_post(url: str, *, json: dict[str, object], timeout: float) -> FakeResponse:
            calls.append({"url": url, "json": json, "timeout": timeout})
            return FakeResponse()

        fake_requests = types.SimpleNamespace(post=fake_post)
        fake_datasets = types.SimpleNamespace(
            load_dataset=lambda name, config: {
                "train": [{"question": "1+1?", "answer": "1+1=2\n#### 2"}],
                "test": [{"question": "2+2?", "answer": "2+2=4\n#### 4"}],
            }
        )
        fake_tqdm = types.SimpleNamespace(tqdm=lambda iterable, **_: iterable)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gsm8k.json"
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "requests": fake_requests,
                        "datasets": fake_datasets,
                        "tqdm": fake_tqdm,
                    },
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = gsm8k.main(
                    [
                        "--base-url",
                        "http://127.0.0.1:8000/v1/completions",
                        "--model",
                        "test-model",
                        "--tokenizer",
                        "models/test-model",
                        "--num-fewshot",
                        "1",
                        "--limit",
                        "1",
                        "--timeout",
                        "42.5",
                        "--output",
                        str(out_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["url"], "http://127.0.0.1:8000/v1/completions")
            self.assertEqual(calls[0]["timeout"], 42.5)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["summary"]["strict_correct"], 1)
            self.assertEqual(saved["summary"]["flex_correct"], 1)

    def test_main_uses_default_timeout_when_omitted(self) -> None:
        timeouts: list[float] = []

        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, object]:
                return {"choices": [{"text": "#### 4", "finish_reason": "stop"}]}

        def fake_post(url: str, *, json: dict[str, object], timeout: float) -> FakeResponse:
            timeouts.append(timeout)
            return FakeResponse()

        fake_requests = types.SimpleNamespace(post=fake_post)
        fake_datasets = types.SimpleNamespace(
            load_dataset=lambda name, config: {
                "train": [{"question": "1+1?", "answer": "#### 2"}],
                "test": [{"question": "2+2?", "answer": "#### 4"}],
            }
        )
        fake_tqdm = types.SimpleNamespace(tqdm=lambda iterable, **_: iterable)

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "requests": fake_requests,
                    "datasets": fake_datasets,
                    "tqdm": fake_tqdm,
                },
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = gsm8k.main(
                [
                    "--base-url",
                    "http://127.0.0.1:8000/v1/completions",
                    "--model",
                    "test-model",
                    "--num-fewshot",
                    "1",
                    "--limit",
                    "1",
                ]
            )

        self.assertEqual(rc, 0)
        self.assertEqual(timeouts, [gsm8k.DEFAULT_TIMEOUT])

    @unittest.skipUnless(
        importlib.util.find_spec("requests") is not None,
        "requests not installed",
    )
    def test_request_completion_times_out_against_unresponsive_server(self) -> None:
        import requests

        release = threading.Event()

        class HangingHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length:
                    self.rfile.read(content_length)
                release.wait(timeout=5.0)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), HangingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            start = time.monotonic()
            with self.assertRaises(requests.Timeout):
                gsm8k.request_completion(
                    f"http://{host}:{port}/v1/completions",
                    {"prompt": "hi", "model": "test"},
                    timeout=0.15,
                )
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 2.0)
        finally:
            release.set()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
