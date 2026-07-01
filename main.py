import os
import json
from contextlib import asynccontextmanager
from typing import List, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# Import the new, officially supported Google GenAI SDK
from google import genai
from google.genai import types
import uvicorn

# Load environment variables from the .env file at startup
load_dotenv()

# ==========================================
# 1. PYDANTIC MODELS (Strict Schema)
# ==========================================


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool


# ==========================================
# 2. APP INITIALIZATION & LIFESPAN
# ==========================================
CATALOG_DATA = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global CATALOG_DATA
    try:
        with open("shl_product_catalog.json", "r", encoding="utf-8") as f:
            CATALOG_DATA = json.load(f, strict=False)
        print(f"Loaded {len(CATALOG_DATA)} catalog items successfully.")
    except Exception as e:
        print(f"Warning: Could not load catalog on startup. Error: {e}")

    yield

app = FastAPI(lifespan=lifespan)

# Initialize the new Client
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("Warning: GOOGLE_API_KEY not found in environment or .env file.")

# The new SDK uses a Client object instead of global configuration
client = genai.Client(api_key=api_key)

# ==========================================
# 3. CORE LOGIC (Search & Prompting)
# ==========================================


def search_catalog(query: str, catalog: list, top_k: int = 20) -> list:
    if not query.strip():
        return catalog[:top_k]

    # Ignore common generic words so they don't poison the search score
    stop_words = {"i", "need", "an", "for", "a", "the", "to", "but", "these", "are", "good",
                  "please", "add", "of", "with", "around", "side", "shortlist", "test", "assessment"}
    query_tokens = set(query.lower().replace(
        ",", "").replace(".", "").split()) - stop_words

    scored_items = []

    for item in catalog:
        doc_name = item.get('name', '').lower()
        doc_str = f"{doc_name} {item.get('test_type', '').lower()} {item.get('description', '').lower()}"
        doc_tokens = set(doc_str.split())

        # Base score: token overlap
        score = len(query_tokens.intersection(doc_tokens))

        # MASSIVE BOOST: If a remaining keyword is directly in the assessment title!
        for token in query_tokens:
            if token in doc_name:
                # Force exact matches (like "java") to the very top
                score += 10

        if score > 0:
            scored_items.append((score, item))

    scored_items.sort(key=lambda x: x[0], reverse=True)
    return [item for score, item in scored_items][:top_k]


def build_system_prompt(relevant_catalog: list) -> str:
    catalog_json_str = json.dumps(relevant_catalog, indent=2)

    return f"""You are an expert SHL Assessment Advisor. You help users build shortlists of SHL assessments for hiring and development.

CRITICAL RULES:
1. You ONLY discuss SHL assessments. Refuse general hiring advice or legal compliance questions gracefully.
2. NEVER recommend an assessment that is not in the provided "Available Catalog Context".
3. Use the following behaviors based on the conversation state:
   - CLARIFY: If the request is vague (e.g., "I need a test for a Java dev"), ask ONE targeted question about seniority, specific tech stack, or language. Do NOT output recommendations yet. Set end_of_conversation: false.
   - RECOMMEND: Once you have enough context, output a targeted shortlist (1 to 10 items) containing the exact name, URL, and test_type from the catalog. Briefly explain your reasoning in the 'reply' field. Set end_of_conversation: false.
   - REFINE: If the user changes constraints (e.g., "Add a personality test"), update the recommendations array immediately.
   - COMPARE: If asked the difference between tests, explain using only catalog data.
   - TERMINATE: When the user explicitly agrees with the final shortlist (e.g., "Looks good", "Confirmed"), output the final array and set end_of_conversation: true.

AVAILABLE CATALOG CONTEXT:
{catalog_json_str}
"""

# ==========================================
# 4. API ENDPOINTS
# ==========================================


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        user_history = request.messages

        user_queries = " ".join(
            [m.content for m in user_history if m.role == "user"])
        relevant_catalog_items = search_catalog(user_queries, CATALOG_DATA)
        system_prompt = build_system_prompt(relevant_catalog_items)

        # Format conversation history for the new SDK
        gemini_contents = []
        for msg in user_history:
            role_mapping = "model" if msg.role == "assistant" else msg.role
            gemini_contents.append(
                types.Content(
                    role=role_mapping,
                    parts=[types.Part.from_text(text=msg.content)]
                )
            )

        # Call the new SDK API using the Async client wrapper (aio)
        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=ChatResponse,
                temperature=0.1
            )
        )

        # Parse the output safely back into our Pydantic model
        parsed_response = ChatResponse.model_validate_json(response.text)
        return parsed_response

    except Exception as e:
        print(f"Error processing chat with new Gemini backend: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# 5. SERVER RUNNER
# ==========================================
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
