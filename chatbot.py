import os
import dotenv
from openai import OpenAI
import tiktoken
# from transformers import Autotokenizer
# import time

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

    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        trim_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trim_messages]

    def bot(self, user_input: str) -> str:
        self.messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )
        try:
            response = self.llm.chat.completions.create(
                model=MODEL, messages=self.messages, stream=True
            )
        except Exception as e:
            print(f"Error: {e}")

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content

                if delta:
                    response_text += delta
                    print(delta, end="", flush=True)
                    # to test streaming
                    # time.sleep(.06)
            # on stream this information comes in the last chunk
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()
        # before using stream
        # response_text = response.choices[0].message.content or ""

        self.messages.append(
            {
                "role": "assistant",
                "content": response_text,
            }
        )
        self.trim_messages()

    def chat(self):
        print("ChatBot started!")

        while True:
            user_input = input("Ask anything! (Type 'q' to quit): ").strip()
            # encoding=Autotokenizer.from_pretrained(MODEL)
            encoding = tiktoken.get_encoding("cl100k_base")
            if user_input.lower() == "q":
                print("Goodbye sir!")
                break

            if not user_input:
                continue

            count_tokens = len(encoding.encode(user_input))

            if count_tokens > 10:
                print("You'r prompt exceeded the limit tokens. Try shorter one")
                continue
            if self.total_tokens > 20000:
                print("Sorry,You exceedes the limit tokens for this chat")
                break

            try:
                self.bot(user_input)

            except Exception as e:
                print(f"Error: {e}")

    def report(self):
        for msg in self.messages:
            print(msg)
        print(f"total tokens:  {self.total_tokens}")
        print(
            f"total cost: ${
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
    chatbot.report()


if __name__ == "__main__":
    main()
