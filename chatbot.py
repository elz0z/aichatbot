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
        self.encoding = tiktoken.get_encoding("cl100k_base")
        if not API_KEY:
            raise ValueError("GROQ_API_KEY was not found in .env")

        self.llm = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.messages = []
        self.system_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]
        self.summary_content = ""

    def msg_summary(self, max_messages=5, keep_last=2):
        if len(self.messages) < max_messages:
            return
        old_messages = self.messages[:-keep_last]

        if not old_messages:
            return

        try:
            if not self.summary_content:
                prompt = (
                    "Summarize the conversation briefly in plain text. "
                    "Keep key facts, entities, and user goals. No tools, no code, no markdown."
                )
                msgs = [{"role": "system", "content": prompt}, *old_messages]
            else:
                prompt = (
                    "Update the conversation summary in plain text. "
                    "Preserve earlier facts unless contradicted, and add new facts/goals. "
                    "No tools, no code, no markdown.\n"
                    f"Previous summary:\n{self.summary_content}"
                )
                msgs = [{"role": "system", "content": prompt}, *old_messages]

            response = self.llm.chat.completions.create(
                model=MODEL,
                messages=msgs,
                tool_choice="none",
            )

            if response.usage:
                self.total_tokens += response.usage.total_tokens
                self.input_tokens += response.usage.prompt_tokens
                self.output_tokens += response.usage.completion_tokens

            content = (response.choices[0].message.content or "").strip()
            if not content:
                return
            self.summary_content = content
            self.messages = self.messages[-keep_last:]
        except Exception as e:
            print(f"Summary error: {e}")

    def bot(self, user_input: str) -> str:
        self.messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )
        try:
            summary_msg = (
                [
                    {
                        "role": "system",
                        "content": (
                            f"Background context (do not repeat unless asked): {self.summary_content}"
                        ),
                    }
                ]
                if self.summary_content
                else []
            )
            response = self.llm.chat.completions.create(
                model=MODEL,
                messages=[
                    *self.system_messages,
                    *summary_msg,
                    *self.messages,
                ],
                stream=True,
            )

        except Exception as e:
            print(f"Error: {e}")
            self.messages.pop()
            return ""

        response_text = ""
        try:
            for chunk in response:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content

                    if delta:
                        response_text += delta
                        print(delta, end="", flush=True)
                if chunk.usage:
                    self.total_tokens += chunk.usage.total_tokens
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens
        except Exception as e:
            print(f"\nStream error: {e}")
            self.messages.pop()
            return ""

        print()

        if not response_text:
            self.messages.pop()
            return ""

        self.messages.append(
            {
                "role": "assistant",
                "content": response_text,
            }
        )
        self.msg_summary()
        return response_text

    def chat(self):
        print("ChatBot started!")

        while True:
            user_input = input("Ask anything! (Type 'q' to quit): ").strip()
            # encoding=Autotokenizer.from_pretrained(MODEL)

            if user_input.lower() == "q":
                print("Goodbye sir!")
                break

            if not user_input:
                continue

            count_tokens = len(self.encoding.encode(user_input))

            if count_tokens > 10:
                print("You'r prompt exceeded the limit tokens. Try shorter one")
                continue
            if self.total_tokens > 20000:
                print("Sorry,You exceedes the limit tokens for this chat")
                break

            self.bot(user_input)

    def report(self):
        for sys_msg in self.system_messages:
            print(sys_msg)
        for msg in self.messages:
            print(msg)
        print(f"total tokens:  {self.total_tokens}")
        print(
            f"total cost: ${
                (
                    (
                        self.input_tokens * INPUT_TOKENS_COST
                        + self.output_tokens * OUTPUT_TOKENS_COST
                    )
                    / 1_000_000
                )
            }"
        )
        print(f"Summary : {self.summary_content}")


def main():
    chatbot = ChatBot()
    chatbot.chat()
    chatbot.report()


if __name__ == "__main__":
    main()
