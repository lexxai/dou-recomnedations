"""Generator for constrained LLM output."""

import json
import logging
import os
import random
from itertools import cycle
from time import sleep
from typing import Dict, Any, Optional, List

from pydantic import BaseModel, Field, field_validator

from normalization import normalize_claim_value

try:
    from openai import OpenAI, OpenAIError

    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_AVAILABLE = False

try:
    from google.genai import Client as GenAI_Client
    from google.genai import errors as GenAI_errors

    GEMINI_AVAILABLE = True
except ImportError:
    GenAI_Client = None
    GEMINI_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

INSTRUCTIONS_1 = """
1. Answer each sub-question using ONLY the provided CONTEXT.
2. Each answer MUST be maximally concise.
3. Allowed formats: one word, one number, one 4-digit year, or one surname.
4. Do not use filler words, phrases, conjunctions, or explanations.
5. Return the answers as a JSON object with keys 'c1', 'c2', 'c3'.
6. The answers must be in the same language as the sub-questions.
7. Case-insensitive matching is allowed for years and surnames.

Examples of correct answers:
- c1: bank
- c2: 2023
- c3: apple
"""


INSTRUCTIONS_2 = """
You are a deterministic extraction engine.

TASK:
Answer each sub-question using ONLY the CONTEXT.

HARD RULES (NO EXCEPTIONS):
- Each answer MUST be exactly ONE WORD.
- NO spaces allowed in any answer.
- NO phrases.
- NO explanations.
- If the context contains multiple words, reduce to ONE keyword.

OUTPUT FORMAT (STRICT):
Return ONLY this JSON object:
{"c1":"...","c2":"...","c3":"..."}

VALIDATION (MANDATORY):
- If any value contains a space → REGENERATE.
- If output is not valid JSON → REGENERATE.
- If any value has more than one word → REGENERATE.

EXTRACTION STRATEGY:
- Prefer single nouns.
- Normalize to one token (e.g., 'тип any' → 'Any', 'легка комунікація...' → 'комунікація').

DO NOT BREAK RULES.
"""

INSTRUCTIONS_3 = """
1. Answer each sub-question using ONLY the provided CONTEXT.
2. Each answer MUST be EXACTLY ONE WORD (no spaces).
3. If the answer in the context is a phrase, extract ONLY the single most representative keyword.
4. Do NOT return phrases, sentences, or multiple words.
5. Do NOT explain.
6. Return ONLY a valid JSON object with keys 'c1', 'c2', 'c3'.
7. Language must match the sub-questions.

VALIDATION RULE:
- If any answer contains a space → it is INVALID → regenerate.

EXAMPLE (STRICT):
{"c1":"комунікація","c2":"maven","c3":"Any"}

Return ONLY valid JSON.
Do NOT include explanations, comments, or text before or after JSON.
Do NOT include keys outside: c1, c2, c3.
"""


class Answer(BaseModel):
    """Structured answer for sub-questions."""

    c1: str = Field(description="Answer for sub-question 1")
    c2: str = Field(description="Answer for sub-question 2")
    c3: str = Field(description="Answer for sub-question 3")

    @field_validator("c1", "c2", "c3", mode="before")
    @classmethod
    def normalize_fields(cls, v: Any) -> str:
        if not isinstance(v, str):
            v = str(v)
        return normalize_claim_value(v)


class Generator:
    """Generates constrained answers using LLM with Pydantic schema."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        # model: str = "gemini-3.1-flash-lite-preview",
        model: str = "gemma-4-31b-it",
        temperature: float = 0.0,
        provider: str = "gemini",
    ):
        """
        Initialize generator.

        Args:
            api_key: API key (if None, reads from env var: OPENAI_API_KEY or GEMINI_API_KEY)
            model: Model name (gpt-4o-mini, gpt-4o, gemini-2.0-flash-exp, etc.)
            temperature: Temperature for generation (0.0 for deterministic)
            provider: LLM provider - "openai" or "gemini"
        """
        self.model = model
        self.temperature = temperature
        self.provider = provider.lower()
        self.client = None

        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError(
                    "OpenAI library not available. Install with: pip install openai"
                )

            if api_key is None:
                api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                raise ValueError(
                    "OpenAI API key not provided. Set OPENAI_API_KEY environment variable"
                )

            base_url = os.getenv("OPENAI_BASE_URL")

            self.client = OpenAI(api_key=api_key, base_url=base_url)

        elif self.provider == "gemini":
            if not GEMINI_AVAILABLE:
                raise ImportError(
                    "Google Generative AI library not available. Install with: pip install google-genai"
                )

            if api_key is None:

                api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                raise ValueError(
                    "Gemini API key not provided. Set GEMINI_API_KEY environment variable"
                )

            self.client = GenAI_Client(api_key=api_key)

        else:
            raise ValueError(
                f"Unsupported provider: {provider}. Use 'openai' or 'gemini'"
            )

        logger.info(f"Generator initialized with {self.provider} model: {model}")

    def generate_answers(
        self,
        query: str,
        subquestions: Dict[str, str],
        context: List[str],
        system_prompt: Optional[str] = None,
    ) -> Answer:
        """
        Generate three atomic answers from retrieved context.

        Args:
            query: Original question
            subquestions: Dictionary with sub-questions
            context: List of retrieved context chunks
            system_prompt: Optional custom system prompt

        Returns:
            Answer object with c1, c2, c3
        """
        if not context:
            logger.warning("No context provided, returning empty answers")
            return Answer(c1="", c2="", c3="")

        # Combine context for prompt
        context_text = "\n\n".join(context[:10])  # Limit to first 10 chunks

        # Build subquestion strings
        subq_list = [
            f"c1: {subquestions.get('c1', '')}",
            f"c2: {subquestions.get('c2', '')}",
            f"c3: {subquestions.get('c3', '')}",
        ]
        subquestion_text = "\n".join(subq_list)

        # Default system prompt
        if system_prompt is None:
            system_prompt = (
                "You are a highly precise Technical Research Analyst. "
                "Your goal is to extract specific factual information from the provided CONTEXT to answer the sub-questions."
            )

        # User prompt
        user_prompt = f"""CONTEXT:
{context_text}

ORIGINAL QUESTION:
{query}

SUB-QUESTIONS:
{subquestion_text}

INSTRUCTIONS:
{INSTRUCTIONS_3}

"""

        context_size = len(system_prompt) + len(user_prompt)
        logger.info(
            f"Generating answers with '{self.provider.upper()}' LLM. {context_size=}"
        )
        result = {}
        try:
            if self.provider == "openai":
                retry_count = 0
                max_retries = 30
                models_list = self.model.split(",")
                models = cycle(models_list)
                model = next(models)
                response = None
                while True:
                    try:
                        messages = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ]
                        response = self.client.chat.completions.create(
                            model=model,
                            messages=messages,
                            temperature=self.temperature + 0.05,
                            # stop=["\n\n", "}"],
                            stop=["Explanation:", "\n\n", "Here are"],
                        )

                        if response:
                            # print(messages)
                            # print(response)
                            text: str = response.choices[0].message.content or ""
                            text = (
                                text.replace("```json", "").replace("```", "").strip()
                            )
                            print(text)

                            result = Answer(**json.loads(text))
                            break
                    except Exception as e:
                        retry_count += 1
                        model = next(models)
                        logger.info(f"Next model is rotated: {model}. {e}")

            elif self.provider == "gemini":
                # Gemini doesn't support structured output directly, so we use JSON mode
                # First, create a response schema
                retry_count = 0
                max_retries = 30
                models_list = self.model.split(",")
                models = cycle(models_list)
                model = next(models)
                while True:
                    try:
                        response = self.client.models.generate_content(
                            model=model,
                            contents=user_prompt,
                            config={  # Note: in new SDK, use 'config' or direct params
                                "system_instruction": system_prompt,
                                "temperature": self.temperature,
                                "response_mime_type": "application/json",
                                "response_schema": Answer,
                            },
                        )
                        break
                    except GenAI_errors.ClientError as e:
                        code_error = e.code
                        if code_error == 429:
                            # This catches the 429 error
                            retry_count += 1
                            model = next(models)
                            logger.info(f"Next model is rotated: {model}")

                            if retry_count > max_retries:
                                raise Exception("Max retries exceeded for 429 error.")

                            if retry_count > 1:
                                # Exponential backoff: 2^retry_count + random jitter
                                # e.g., 2s, 4s, 8s, 16s...
                                sleep_time = (2**retry_count) + random.uniform(0, 1)
                                # sleep_time = 4.5
                                print(
                                    f"Rate limit hit. Retrying in {sleep_time:.2f} seconds..."
                                )
                                sleep(sleep_time)
                        else:
                            # Exponential backoff: 2^retry_count + random jitter
                            # e.g., 2s, 4s, 8s, 16s...
                            sleep_time = (2**retry_count) + random.uniform(0, 1)
                            print(
                                f"An unexpected error occurred: {e} code {code_error}. Retrying in {sleep_time:.2f} seconds..."
                            )
                            sleep(sleep_time)

                    except Exception as e:
                        # Handle other unexpected errors (e.g., connection errors)
                        print(f"An unexpected error occurred: {e}")
                        raise e

                    result_text = response.text

                    result = Answer(**json.loads(result_text))

            logger.info(
                f"Generated answers: c1={result.c1}, c2={result.c2}, c3={result.c3}"
            )
            return result

        except Exception as e:
            logger.error(f"Error generating answers: {e}")
            raise

    def generate_with_validation(
        self,
        query: str,
        subquestions: Dict[str, str],
        context: List[str],
        strict: bool = True,
    ) -> Answer:
        """
        Generate answers with optional strict validation.

        Args:
            query: Original question
            subquestions: Dictionary with sub-questions
            context: List of retrieved context chunks
            strict: If True, validate answer format and retry if needed

        Returns:
            Answer object with c1, c2, c3
        """
        answer = self.generate_answers(query, subquestions, context)

        if strict:
            # Validate answer format
            answer = self._validate_answer(answer, subquestions)

        return answer

    def _validate_answer(self, answer: Answer, subquestions: Dict[str, str]) -> Answer:
        """
        Validate and clean answer format.

        Args:
            answer: Generated answer object
            subquestions: Original subquestions (for language detection)

        Returns:
            Validated answer object
        """

        def validate_single_answer(text: str, question: str) -> str:
            """Validate and clean a single answer."""
            if not text or text.strip() == "":
                return ""

            text = text.strip()

            # Check for invalid patterns
            invalid_patterns = [
                "is",
                "are",
                "the",
                "a",
                "an",
                "I think",
                "I believe",
                "It appears",
                "It seems",
                "likely",
                "probably",
                "because",
                "due to",
                "in the",
                "in a",
                "from the",
                "from a",
            ]

            for pattern in invalid_patterns:
                if pattern in text.lower():
                    logger.warning(
                        f"Removed invalid pattern '{pattern}' from answer: {text}"
                    )
                    # Remove the pattern and trim
                    text = text.lower().replace(pattern, "").strip()

            # Keep only first word, number, or year
            words = text.split()
            cleaned_words = []

            for word in words:
                word = word.strip()
                if not word:
                    continue

                # Check if it's a number (integer or decimal)
                if word.replace(".", "", 1).isdigit():
                    cleaned_words.append(word)
                    break
                # Check if it's a 4-digit year
                elif word.isdigit() and len(word) == 4:
                    cleaned_words.append(word)
                    break
                # Check if it looks like a surname (starts with uppercase)
                elif word[0].isupper() and len(word) > 1:
                    cleaned_words.append(word)
                    break
                else:
                    cleaned_words.append(word)
                    # Only take first valid match
                    break

            return " ".join(cleaned_words)

        validated_answer = Answer(
            c1=validate_single_answer(answer.c1, subquestions.get("c1", "")),
            c2=validate_single_answer(answer.c2, subquestions.get("c2", "")),
            c3=validate_single_answer(answer.c3, subquestions.get("c3", "")),
        )

        return validated_answer

    def validate_answer_format(self, answer: Answer) -> bool:
        """
        Validate answer format (one word, number, year, or surname).

        Args:
            answer: Answer object to validate

        Returns:
            True if format is valid
        """

        def is_valid_format(text: str) -> bool:
            """Check if text matches allowed format."""
            if not text:
                return True  # Empty is allowed as fallback

            text = text.strip().lower()

            # Check if it's a number
            if text.replace(".", "", 1).replace("-", "", 1).isdigit():
                return True

            # Check if it's a 4-digit year
            if text.isdigit() and len(text) == 4:
                return True

            # Check if it contains a surname pattern (starts with uppercase)
            # Allow spaces if it's a compound surname
            words = text.split()
            if not words:
                return False

            for word in words:
                if word and word[0].isupper():
                    return True

            # If no uppercase words, check if it's a single word
            if (
                len(text.split()) == 1
                and text.replace(".", "", 1).replace("-", "", 1).isdigit()
            ):
                return True

            return False

        return all(
            [
                is_valid_format(answer.c1),
                is_valid_format(answer.c2),
                is_valid_format(answer.c3),
            ]
        )
