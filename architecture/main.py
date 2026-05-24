from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from agent import ensure_hubspot_connected, push_candidate, run_pipeline

app = FastAPI(title="LinkedIn Talent Scout")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/search", response_class=HTMLResponse)
async def search(request: Request, query: str = Form(...), user_id: str = Form(...)):
    try:
        auth_url = ensure_hubspot_connected(user_id)
        if auth_url:
            return templates.TemplateResponse(
                request,
                "index.html",
                {
                    "query": query,
                    "user_id": user_id,
                    "auth_url": auth_url,
                },
            )

        candidates = await run_pipeline(query)
        for rank, candidate in enumerate(candidates, start=1):
            push_candidate(user_id, candidate, rank)

        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "candidates": candidates,
                "query": query,
                "user_id": user_id,
            },
        )
    except Exception as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "query": query,
                "user_id": user_id,
                "error": str(exc),
            },
            status_code=500,
        )
