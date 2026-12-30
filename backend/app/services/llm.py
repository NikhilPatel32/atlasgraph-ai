import json
from typing import Any

from groq import Groq, APIError

from app.schemas.rag import TokenUsage


class LLMError(RuntimeError):
    pass


class LLMClient:

    def __init__(self, api_key: str, model: str):

        self.model = model

        self.client = Groq(api_key=api_key, timeout=35.0, max_retries=2)

    def generate_json(
        self, system_prompt: str, user_prompt: str, max_tokens: int = 2048
    ) -> tuple[dict[str, Any], TokenUsage]:

        extra_options = {}

        if self.model.startswith("openai/gpt-oss"):
            extra_options["reasoning_effort"] = "low"

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"},
                **extra_options
            )

        except APIError as exc:

            raise LLMError("LLM provider request failed") from exc

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMError("LLM response was incomplete")

        content = choice.message.content

        if not content:
            raise LLMError("LLM returned an empty response")

        try:

            data = json.loads(content)

        except json.JSONDecodeError as exc:

            raise LLMError("LLM returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise LLMError("Expected a JSON object")

        usage = response.usage

        token_usage = TokenUsage(
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )

        return data, token_usage

    def close(self) -> None:

        self.client.close()
