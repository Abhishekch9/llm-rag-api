from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.rag_chain import build_rag_chain
from app.auth import verify_api_key
import asyncio, os

app = FastAPI(title="RAG API", version="1.0.0")
rag_chain = build_rag_chain()


class ChatRequest(BaseModel):
    question: str
    conversation_id: str | None = None
    stream: bool = False


class Source(BaseModel):
    file: str
    page: int | None
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    tokens_used: int


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, _: str = Depends(verify_api_key)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if req.stream:
        return StreamingResponse(
            _stream_response(req.question),
            media_type="text/event-stream"
        )

    result = await rag_chain.ainvoke({"question": req.question})

    sources = [
        Source(
            file=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page"),
            score=doc.metadata.get("score", 0.0),
        )
        for doc in result.get("source_documents", [])
    ]

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        tokens_used=result.get("tokens_used", 0),
    )


async def _stream_response(question: str):
    async for chunk in rag_chain.astream({"question": question}):
        if "answer" in chunk:
            yield f"data: {chunk['answer']}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/health")
async def health():
    return {"status": "ok"}
