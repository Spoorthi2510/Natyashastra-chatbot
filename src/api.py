"""
FastAPI wrapper around the Natyashastra chatbot.

Run:
    uvicorn src.api:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.chatbot import ask, chat_history

app = FastAPI(title="Natyashastra Q&A API")

# Allow the React dev server (localhost:3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[int]


@app.post("/ask", response_model=AnswerResponse)
def ask_endpoint(req: QuestionRequest):
    answer, docs = ask(req.question)
    pages = sorted({
        doc.metadata.get("page", -1) + 1
        for doc in docs
        if doc.metadata.get("page") is not None
    })
    return AnswerResponse(answer=answer, sources=pages)


@app.post("/reset")
def reset_chat():
    """Clear conversation history."""
    chat_history.clear()
    return {"status": "ok"}
