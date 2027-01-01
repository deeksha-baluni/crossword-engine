import json
import os

from dotenv import load_dotenv
from groq import BadRequestError, Groq

load_dotenv()

MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("LLM_API_KEY"), max_retries=5)

usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

def ask_llm(system, user, temperature=0.3):
    """Send a prompt to the model and return its answer as a dictionary."""
    messages = [
        {"role": "system", "content": system + "\nReply only with valid JSON."},
        {"role": "user", "content": user},
    ]

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                reasoning_effort="low",
                max_completion_tokens=3000,
                response_format={"type": "json_object"},
            )
            usage["calls"] += 1
            usage["input_tokens"] += response.usage.prompt_tokens
            usage["output_tokens"] += response.usage.completion_tokens

            return json.loads(response.choices[0].message.content)
        except (BadRequestError, json.JSONDecodeError) as error:
            print(f"Attempt {attempt + 1} failed: {error}")

    raise RuntimeError("The model did not return valid JSON after 3 tries")

if __name__ == "__main__":
    answer = ask_llm(
        system="You write crossword clues.",
        user='Write a clue for the word WICKET. Use this format: {"clue": "..."}',
    )
    print(answer)
    print(usage)