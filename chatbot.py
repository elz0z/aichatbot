import os
import dotenv
from openai import OpenAI


SYSTEM_PROMPT = (
    "Your name is Ezzat, and you are a software engineering "
    "assistant helping people learn with short answers."
)

MODEL = "openai/gpt-oss-20b"
BASE_URL = "https://api.groq.com/openai/v1"


class ChatBot:
    def __init__(self):
        dotenv.load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY was not found in .env")

        self.llm = OpenAI(
            api_key=api_key,
            base_url=BASE_URL,
        )
        self.total_tokens = 0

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

        response = self.llm.chat.completions.create(
            model=MODEL,
            messages=self.messages,
        )
        self.total_tokens += response.usage.total_tokens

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
            user_input = input(
                "Ask anything! (Type 'q' to quit): "
            ).strip()

            if user_input.lower() == "q":
                print("Goodbye sir!")
                break

            if not user_input:
                continue

            try:
                response = self.send_message(user_input)
                print(response)

            except Exception as error:
                print(f"Error: {error}")

    def report(self):
        for msg in self.messages:
            print(msg)
        print(self.total_tokens)


def main():
    chatbot = ChatBot()
    chatbot.chat()
    print(chatbot.report())


if __name__ == "__main__":
    main()


# import os
# import dotenv
# from openai import OpenAI

# dotenv.load_dotenv()
# key = os.getenv("GROQ_API_KEY")

# class ChatBot:
#     def __init__(self):
#         self.llm = OpenAI(
#             api_key=key,
#             base_url="https://api.groq.com/openai/v1"
#         )
#         self.messages = [
#             {
#                 'role': "system",
#                 'content': '''your name is ezzat
# and you are software engineering helping people to learn with short answers'''
#             }
#         ]

#     def bot(self):
#         while True:
#             user_input = input(
#                 "Ask anything! (Type 'q' to quit): "
#             ).strip().lower()

#             if user_input == 'q':
#                 print('goodbye sir')
#                 break

#             self.messages.append({
#                 'role': "user",
#                 'content': user_input
#             })

#             response = self.llm.chat.completions.create(
#                 model="openai/gpt-oss-20b",
#                 messages=self.messages
#             )

#             res = response.choices[0].message.content

#             self.messages.append({
#                 'role': "assistant",
#                 'content': res
#             })

#             print(res)


# def main():
#     newbot = ChatBot()
#     newbot.bot()


# if __name__ == "__main__":
#     main()
