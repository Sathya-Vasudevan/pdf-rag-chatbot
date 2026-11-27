
import requests


def rewrite_question(question, chat_history=None):

    if not chat_history:
        return question

    conversation = ""

    for message in chat_history[-6:]:
        conversation += (
            f"{message['role']}: {message['content']}\n"
        )

    prompt = f"""
    Rewrite the latest question as a standalone question
    using the previous conversation.

    Keep the original meaning.
    If the question is already clear, return it unchanged.
    Return only the rewritten question.

    Conversation:
    {conversation}

    Latest question:
    {question}

    Standalone question:
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()
        data = response.json()

        return data.get("response", question).strip()

    except Exception:
        return question


def check_context_support(question, context):

    prompt = f"""
    You are checking whether a document contains an answer.

    QUESTION:
    {question}

    DOCUMENT TEXT:
    {context}

    IMPORTANT:
    Read the entire document text carefully.

    If the document contains information that answers
    the question, respond YES.

    For example:
    Question: What are the limitations of solar energy?

    If the document mentions cloudy weather, no electricity
    at night, high installation costs, or battery costs,
    the correct response is YES.

    Respond NO only when the document does not contain
    information that answers the question.

    Do not use outside knowledge.

    Your response must be exactly YES or NO.

    ANSWER:
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=120
        )

        response.raise_for_status()
        data = response.json()

        result = data.get("response", "").strip().upper()

        print("Context verification response:", result)

        if result.startswith("YES"):
            return True

        return False

    except Exception as e:
        print("Context verification error:", e)
        return False


def generate_answer(question, context, chat_history=None):

    conversation = ""

    if chat_history:
        for message in chat_history[-6:]:
            conversation += (
                f"{message['role']}: {message['content']}\n"
            )

    prompt = f"""
    Answer the question using only the information provided
    in the PDF context.

    Previous Conversation:
    {conversation}

    PDF Context:
    {context}

    Current Question:
    {question}

    If the answer is not available in the PDF context,
    say "The information is not available in the document."

    Answer:
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()
        data = response.json()

        if "response" not in data:
            return "Error: Invalid response received from Ollama."

        return data["response"]

    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Please make sure Ollama is running."

    except requests.exceptions.Timeout:
        return "Error: Ollama took too long to respond. Please try again."

    except requests.exceptions.HTTPError as e:
        return f"Error: Ollama returned an HTTP error: {e}"

    except requests.exceptions.RequestException as e:
        return f"Error communicating with Ollama: {e}"

    except ValueError:
        return "Error: Ollama returned an invalid JSON response."

    except Exception as e:
        return f"Unexpected error: {e}"
