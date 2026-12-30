import os
import dotenv
from openai import OpenAI


SYSTEM_PROMPT = """Your name is Ezzat, and you are a software engineering
    assistant helping people learn with short answers."""

MODEL = "openai/gpt-oss-20b"
BASE_URL = "https://api.groq.com/openai/v1"
# example costs per 1 million
INPUT_TOKENS_COST = 0.05
OUTPUT_TOKENS_COST = 0.09


class ChatBot:
    def __init__(self):
        dotenv.load_dotenv()

        API_KEY = os.getenv("GROQ_API_KEY")

        if not API_KEY:
            raise ValueError("GROQ_API_KEY was not found in .env")

        self.llm = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

    def send_message(self, user_input: str) -> str:
        self.messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )
        try:
            response = self.llm.chat.completions.create(
                model=MODEL,
                messages=self.messages,
            )
        except Exception as e:
            print(f"Error: {e}")

        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens

        assistant_message = response.choices[0].message.content or ""

        self.messages.append(
            {
                "role": "assistant",
                "content": assistant_message,
            }
        )

        return assistant_message

    def chat(self):
        print("ChatBot started!")

        while True:
            user_input = input("Ask anything! (Type 'q' to quit): ").strip()

            if user_input.lower() == "q":
                print("Goodbye sir!")
                break

            if not user_input:
                continue

            try:
                response = self.send_message(user_input)
                print(response)

            except Exception as e:
                print(f"Error: {e}")

    def report(self):
        for msg in self.messages:
            print(msg)
        print(self.total_tokens)
        print(
            f"total cost : ${
                (
                    self.input_tokens * INPUT_TOKENS_COST
                    + self.output_tokens * OUTPUT_TOKENS_COST
                )
                / 1_000_000
            }"
        )


def main():
    chatbot = ChatBot()
    chatbot.chat()
    print(chatbot.report())


if __name__ == "__main__":
    main()
