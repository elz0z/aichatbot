# AI Chatbot with Context Management

A command-line AI chatbot built with Python and Object-Oriented Programming (OOP).

This project is part of my journey into AI Engineering. I built it to practice working with LLM APIs, managing conversation history, tracking token usage, and estimating API costs.

The project uses the OpenAI Python SDK to communicate with a model through the Groq API.

## Features

- **Conversation Management:** Stores user and assistant messages during the conversation.
- **Context Summarization:** Summarizes older conversation messages when the token count reaches a configured threshold.
- **Summary Updating:** Updates the previous summary with information from older messages.
- **Recent Message Retention:** Keeps recent messages while summarizing older ones.
- **Input Token Counting:** Counts user input tokens before sending them to the model.
- **Token Usage Tracking:** Tracks input, output, and total tokens using API usage information when available.
- **Cost Estimation:** Calculates estimated API costs using predefined input and output token prices.
- **Streaming Responses:** Displays model responses incrementally.
- **Error Handling:** Handles API request, streaming, and summarization errors.
- **Object-Oriented Design:** Organizes chatbot functionality inside a Python class.

## How It Works

1. The user enters a message.
2. The chatbot counts the input tokens using Tiktoken.
3. It checks the input token limit and total conversation token limit.
4. The message is added to the conversation history.
5. The chatbot sends the system prompt, conversation summary (if available), and message history to the LLM.
6. The response is received and displayed using streaming.
7. Token usage is collected from the API response when available.
8. After receiving the response, the chatbot checks the conversation token count.
9. If the configured threshold is reached, older messages are sent to the LLM for summarization.
10. The generated summary is saved and used as background context in future requests.

## Technologies Used

- Python
- OpenAI Python SDK
- Groq API
- Tiktoken
- Python-dotenv

## Configuration

The project uses the following settings:
Numbers in this project is just as examples.
- **Model:** `openai/gpt-oss-20b`
- **API Provider:** Groq
- **Token Encoding:** `cl100k_base`
- **Input Message Limit:** 100 tokens
- **Conversation Token Limit:** 20,000 tokens
- **Summarization Threshold:** 400 tokens
- **Recent Messages Token Target:** 100 tokens

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/elz0z/aichatbot
cd aichatbot
