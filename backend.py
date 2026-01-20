from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

from ai_agent import get_response_from_ai_agent

# -----------------------
# Pydantic Schema
# -----------------------
class RequestState(BaseModel):
    model_name: str
    model_provider: str
    system_prompt: str
    messages: List[str]
    allow_search: bool

# -----------------------
# FastAPI App
# -----------------------
app = FastAPI(
    title="MindGraph AI Agent",
    description="Agentic GenAI Backend using LangGraph",
    version="1.0.0"
)

ALLOWED_MODEL_NAMES = [
    "llama-3.3-70b-versatile",
    "llama-3.3-8b-instant",
    "mixtral-8x7b-32768",
    "gemini-1.5-flash"
]

@app.post("/chat")
def chat_endpoint(request: RequestState):
    if request.model_name not in ALLOWED_MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail="Invalid model name"
        )

    query = request.messages[-1]  # last user message

    response = get_response_from_ai_agent(
        model_name=request.model_name,
        query=query,
        allow_search=request.allow_search,
        system_prompt=request.system_prompt,
        provider=request.model_provider
    )

    return {"response": response}

# -----------------------
# Run Server
# -----------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="127.0.0.1", port=9999, reload=True)
