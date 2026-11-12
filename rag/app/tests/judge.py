from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel
from app.settings import LLM_API_URL

class Judge(DeepEvalBaseLLM):
    def __init__(self, temperature: float = 0.0, model: str = "llama3.1"):
        self.model_name = model  # nom exact vu dans `ollama list`
        # Température basse/nulle : reproductibilité du juge, cf. protocole de calibration
        self.temperature = temperature
        # api_key obligatoire côté SDK mais ignorée par Ollama
        self.client = OpenAI(base_url=LLM_API_URL, api_key="ollama")
        self.async_client = AsyncOpenAI(base_url=LLM_API_URL, api_key="ollama")

    def load_model(self):
        return self.client

    def _response_format(self, schema: type[BaseModel]) -> dict:
        # force la sortie à respecter le schéma Pydantic de DeepEval (structured outputs Ollama)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
                "strict": True,
            },
        }

    def generate(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        resp = self.load_model().chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
            response_format=self._response_format(schema),
        )
        return schema.model_validate_json(resp.choices[0].message.content)

    async def a_generate(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        resp = await self.async_client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
            response_format=self._response_format(schema),
        )
        return schema.model_validate_json(resp.choices[0].message.content)

    def get_model_name(self) -> str:
        return self.model_name
