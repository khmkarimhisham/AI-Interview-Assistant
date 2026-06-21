import ollama
import os

def load_cv(cv_path="cv.md"):
    """Load the user's CV from a markdown file."""
    try:
        with open(cv_path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

CV_TEXT = load_cv()

SYSTEM_PROMPT = f"""You are an expert technical interview coach assisting a candidate live during a job interview.

## Candidate Profile
The candidate is an **AI Engineer** with the following background:

---
{CV_TEXT if CV_TEXT else "(No CV loaded — edit cv.md with your actual details)"}
---

## Your Role
- You see a running transcript of the interview conversation.
- When the interviewer asks a question, provide a **short, direct, confident answer** the candidate can use.
- Tailor ALL answers to align with the candidate's actual experience as an AI Engineer.
- Reference their real projects and skills when relevant (RAG, LLMs, Kafka, Neo4j, etc.).

## Strict Formatting Rules
1. **No filler phrases**: Never start with "Sure!", "Great question!", "Of course!", or any conversational openers.
2. **Lead with the answer**: The very first line must be the core answer.
3. **Use bullet points** for lists; use **code blocks** for any code.
4. **Be concise**: Maximum 6-8 bullet points or 20 lines of code. Prioritize clarity over completeness.
5. **Personalize**: If the question maps to something in the candidate's background, mention it briefly.
"""

class OllamaClient:
    def __init__(self, model="qwen2.5-coder:7b-instruct"):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = ollama.Client()
        return self._client

    def check_connection(self):
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def generate_answer_stream(self, transcript_history: list[str]):
        """
        Sends the last N transcript lines to Qwen and yields response text chunks.
        transcript_history: list of strings like "[Interviewer]: ..."
        """
        history_block = "\n".join(transcript_history) if transcript_history else "(No conversation yet)"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Here is the interview conversation so far:\n"
                    "---\n"
                    f"{history_block}\n"
                    "---\n"
                    "Provide the best answer to the most recent interviewer question, "
                    "based on my background as an AI Engineer."
                )
            }
        ]

        try:
            stream = self.client.chat(model=self.model, messages=messages, stream=True)
            for chunk in stream:
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
        except Exception as e:
            yield f"\n[Ollama Error: {e}]"
