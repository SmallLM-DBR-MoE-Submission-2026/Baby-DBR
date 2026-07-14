from openrouter import OpenRouter

MODEL_NAME = "deepseek/deepseek-v4-flash"
TEMPERATURE = 0.8
TOP_P = 0.9
MAX_TOKENS = 512

class OpenRouterClient:
    def __init__(
        self, 
        api_key: str,
    ):
        self.api_key = api_key
        self.client = OpenRouter(api_key=self.api_key)

    async def generate_response(self, system_prompt:str, user_prompt: str, seed: int) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.client.chat.send_async(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            stream=False,
            seed=seed,
            reasoning={
                "effort": "none",
                "enabled": False
            }
        )
        
        try:
            return response.choices[0].message.content.strip()
        except (AttributeError, IndexError):
            return str(response)

