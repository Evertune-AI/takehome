import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from llm import GeminiResponseError, GeminiUsageMetadataError
from llm.gemini import Gemini


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response):
        self.aio = SimpleNamespace(models=FakeModels(response))


class GeminiTests(unittest.IsolatedAsyncioTestCase):
    async def test_maps_request_and_response(self):
        response = SimpleNamespace(
            text="A concise answer",
            usage_metadata=SimpleNamespace(
                prompt_token_count=12,
                candidates_token_count=4,
                thoughts_token_count=3,
            ),
        )
        client = FakeClient(response)
        provider = Gemini(project="evertune-tests", client=client)

        result = await provider.ask_generic_question(
            "Be concise.",
            "What is Vertex AI?",
            0.25,
        )

        self.assertEqual(result.answer, "A concise answer")
        self.assertEqual(result.input_tokens, 12)
        self.assertEqual(result.output_tokens, 4)
        self.assertEqual(result.thinking_tokens, 3)
        call = client.aio.models.calls[0]
        self.assertEqual(call["model"], "gemini-2.5-flash")
        self.assertEqual(call["contents"], "What is Vertex AI?")
        self.assertIsInstance(call["config"], types.GenerateContentConfig)
        self.assertEqual(call["config"].system_instruction, "Be concise.")
        self.assertEqual(call["config"].temperature, 0.25)
        self.assertIsNone(call["config"].thinking_config)
        self.assertIsNone(call["config"].max_output_tokens)

    async def test_uses_falsey_injected_client(self):
        class FalseyClient(FakeClient):
            def __bool__(self):
                return False

        response = SimpleNamespace(
            text="injected client response",
            usage_metadata=SimpleNamespace(
                prompt_token_count=2,
                candidates_token_count=3,
                thoughts_token_count=0,
            ),
        )
        client = FalseyClient(response)

        with patch("llm.gemini.provider.genai.Client") as client_constructor:
            provider = Gemini(project="evertune-tests", client=client)
            result = await provider.ask_generic_question(
                "system",
                "question",
                0.2,
            )

        client_constructor.assert_not_called()
        self.assertEqual(result.answer, "injected client response")
        self.assertEqual(len(client.aio.models.calls), 1)

    async def test_configures_thinking_and_output_limit(self):
        response = SimpleNamespace(
            text="answer",
            usage_metadata=SimpleNamespace(
                prompt_token_count=2,
                candidates_token_count=1,
                thoughts_token_count=None,
            ),
        )
        client = FakeClient(response)
        provider = Gemini(
            project="evertune-tests",
            thinking_budget=0,
            max_output_tokens=256,
            client=client,
        )

        await provider.ask_generic_question("system", "question", 0.2)

        config = client.aio.models.calls[0]["config"]
        self.assertEqual(config.thinking_config.thinking_budget, 0)
        self.assertEqual(config.max_output_tokens, 256)

    def test_validates_thinking_and_output_limit(self):
        with self.assertRaisesRegex(ValueError, "thinking_budget"):
            Gemini(
                project="evertune-tests",
                thinking_budget=-2,
                client=FakeClient(None),
            )

        with self.assertRaisesRegex(ValueError, "max_output_tokens"):
            Gemini(
                project="evertune-tests",
                max_output_tokens=0,
                client=FakeClient(None),
            )

    def test_defaults_to_required_region_and_stable_vertex_api(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "llm.gemini.provider.genai.Client"
        ) as client_constructor:
            Gemini(project="evertune-tests")

        kwargs = client_constructor.call_args.kwargs
        self.assertTrue(kwargs["vertexai"])
        self.assertEqual(kwargs["project"], "evertune-tests")
        self.assertEqual(kwargs["location"], "us-central1")
        self.assertEqual(kwargs["http_options"].api_version, "v1")

    def test_requires_project(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "GOOGLE_CLOUD_PROJECT"):
                Gemini(client=FakeClient(None))

    def test_parallelism_is_configurable_and_must_be_positive(self):
        with patch.dict(os.environ, {}, clear=True):
            provider = Gemini(project="evertune-tests", client=FakeClient(None))
            self.assertEqual(provider.parallelism(), 5)

        with patch.dict(os.environ, {"VERTEX_PARALLELISM": "7"}, clear=True):
            provider = Gemini(project="evertune-tests", client=FakeClient(None))
            self.assertEqual(provider.parallelism(), 7)

        with patch.dict(os.environ, {"VERTEX_PARALLELISM": "0"}, clear=True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                Gemini(project="evertune-tests", client=FakeClient(None))

        with patch.dict(os.environ, {"VERTEX_PARALLELISM": "ten"}, clear=True):
            with self.assertRaisesRegex(
                ValueError,
                "VERTEX_PARALLELISM must be a positive integer",
            ):
                Gemini(project="evertune-tests", client=FakeClient(None))

    async def test_rejects_response_without_usage_metadata(self):
        response = SimpleNamespace(text="answer", usage_metadata=None)
        client = FakeClient(response)
        provider = Gemini(project="evertune-tests", client=client)

        with self.assertRaisesRegex(
            GeminiUsageMetadataError,
            "Gemini returned no usage metadata",
        ) as raised:
            await provider.ask_generic_question("system", "question", 0.0)

        self.assertIs(raised.exception.response, response)

    async def test_preserves_diagnostics_for_response_without_text(self):
        finish_reason = types.FinishReason.SAFETY
        block_reason = types.BlockedReason.SAFETY
        response = SimpleNamespace(
            text=None,
            candidates=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    finish_message="Candidate was stopped by safety filters",
                ),
                SimpleNamespace(
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    finish_message="Candidate reached the token limit",
                ),
            ],
            prompt_feedback=SimpleNamespace(
                block_reason=block_reason,
                block_reason_message="Prompt was blocked by safety filters",
            ),
            usage_metadata=None,
        )
        provider = Gemini(project="evertune-tests", client=FakeClient(response))

        with self.assertRaises(GeminiResponseError) as raised:
            await provider.ask_generic_question("system", "question", 0.0)

        error = raised.exception
        self.assertIs(error.response, response)
        self.assertEqual(
            error.candidate_finish_reasons,
            (finish_reason, types.FinishReason.MAX_TOKENS),
        )
        self.assertEqual(
            error.candidate_finish_messages,
            (
                "Candidate was stopped by safety filters",
                "Candidate reached the token limit",
            ),
        )
        self.assertEqual(error.prompt_block_reason, block_reason)
        self.assertEqual(
            error.prompt_block_message,
            "Prompt was blocked by safety filters",
        )
        self.assertIn("finish_reason=SAFETY", str(error))
        self.assertIn("block_reason=SAFETY", str(error))

    async def test_rejects_partial_text_when_candidate_reaches_token_limit(self):
        response = SimpleNamespace(
            text="This answer was cut off before",
            candidates=[
                SimpleNamespace(
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    finish_message="Output token limit reached",
                )
            ],
            prompt_feedback=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=4,
                candidates_token_count=6,
                thoughts_token_count=246,
            ),
        )
        provider = Gemini(project="evertune-tests", client=FakeClient(response))

        with self.assertRaises(GeminiResponseError) as raised:
            await provider.ask_generic_question("system", "question", 0.2)

        self.assertEqual(
            raised.exception.candidate_finish_reasons,
            (types.FinishReason.MAX_TOKENS,),
        )
        self.assertEqual(
            raised.exception.candidate_finish_messages,
            ("Output token limit reached",),
        )
        self.assertIn("finish_reason=MAX_TOKENS", str(raised.exception))

    async def test_handles_missing_diagnostics_for_response_without_text(self):
        response = SimpleNamespace(text=None, candidates=None, prompt_feedback=None)
        provider = Gemini(project="evertune-tests", client=FakeClient(response))

        with self.assertRaisesRegex(
            GeminiResponseError,
            "Gemini returned no usable response",
        ) as raised:
            await provider.ask_generic_question("system", "question", 0.0)

        self.assertEqual(raised.exception.candidate_finish_reasons, ())
        self.assertEqual(raised.exception.candidate_finish_messages, ())
        self.assertIsNone(raised.exception.prompt_block_reason)
        self.assertIsNone(raised.exception.prompt_block_message)

    async def test_rejects_empty_or_whitespace_only_text(self):
        for text in ("", " \n\t"):
            with self.subTest(text=repr(text)):
                response = SimpleNamespace(
                    text=text,
                    candidates=None,
                    prompt_feedback=None,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1,
                        candidates_token_count=0,
                        thoughts_token_count=0,
                    ),
                )
                provider = Gemini(
                    project="evertune-tests",
                    client=FakeClient(response),
                )

                with self.assertRaises(GeminiResponseError) as raised:
                    await provider.ask_generic_question(
                        "system",
                        "question",
                        0.0,
                    )

                self.assertIs(raised.exception.response, response)


if __name__ == "__main__":
    unittest.main()
