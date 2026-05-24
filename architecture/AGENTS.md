# LinkedIn Talent Scout Agent — Build Spec
# Scalekit × Apify × Entire.io Hackathon

---

## What this builds

A recruiter types a plain-English query ("PhD candidate computer vision"). The agent:
1. Appends "+ linkedin" to the query and calls the Apify Google Search Results Scraper via MCP to get LinkedIn profile URLs
2. Passes those URLs to the Apify LinkedIn Profile Scraper via MCP to get full profile data
3. Embeds each full profile as one vector per person using `sentence-transformers` (free, runs locally, no API key)
4. Runs semantic search and returns the top 15 candidates
5. Uses Scalekit AgentKit to push all 15 candidates into the recruiter's HubSpot CRM — as Contacts with Notes — authenticated as the recruiter

The recruiter types one query. Everything else is automatic.

---

## Important: API keys

Do not hardcode any credentials. At the end of the build, generate a `.env.example` file listing every required environment variable with a blank value and a one-line comment explaining what it is. The developer will fill it in manually.

---

## Stack

- **Python 3.12+**
- **FastAPI** — web server for the UI
- **Apify MCP** — already configured at `https://mcp.apify.com/`. Use MCP tool calls to run actors. Do NOT use the `apify-client` library directly.
- **sentence-transformers** — free local embeddings, no API key needed. Use model `all-MiniLM-L6-v2`.
- **ChromaDB** — in-memory vector database, no persistence needed
- **Scalekit Python SDK** (`scalekit-sdk-python`) — AgentKit for HubSpot OAuth and tool execution
- **python-dotenv** — env var loading
- **uv** — package manager

Install everything with:
```bash
uv add fastapi uvicorn jinja2 python-dotenv sentence-transformers chromadb scalekit-sdk-python
```

---

## Apify — MCP Tool Calls

The Apify MCP server is already connected at `https://mcp.apify.com/`. Call actors through MCP — do not import `apify-client`.

### Actor 1 — Google Search Results Scraper
- Actor ID: `nFJndFXA5zjCTuudP`
- Input:
```json
{
  "queries": "<user_query> + linkedin",
  "resultsPerPage": 10,
  "maxPagesPerQuery": 1
}
```
- From the output, extract the `url` field from each result. Keep only URLs containing `linkedin.com/in/`.

### Actor 2 — LinkedIn Profile Scraper
- Actor ID: `LpVuK3Zozwuipa5bp`
- Input:
```json
{
  "profileUrls": ["<url1>", "<url2>", "..."]
}
```
- Output is an array of profile objects. Each contains: `fullName`, `headline`, `summary`, `education` (array), `skills` (array), `experience` (array of jobs with `title`, `company`, `description`).

---

## Embeddings — sentence-transformers (free, local)

Use `sentence-transformers` with `all-MiniLM-L6-v2`. No API key, no cost, runs on CPU fine.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str) -> list[float]:
    return model.encode(text).tolist()
```

### Building one vector per person

Concatenate every profile field into one string before embedding. One vector per person — do not split by job.

```python
def build_profile_text(profile: dict) -> str:
    parts = []
    if profile.get("fullName"):
        parts.append(f"Name: {profile['fullName']}")
    if profile.get("headline"):
        parts.append(f"Headline: {profile['headline']}")
    if profile.get("summary"):
        parts.append(f"Summary: {profile['summary']}")
    if profile.get("education"):
        edu = "; ".join(
            f"{e.get('schoolName','')} {e.get('fieldOfStudy','')} {e.get('degree','')}"
            for e in profile["education"]
        )
        parts.append(f"Education: {edu}")
    if profile.get("skills"):
        parts.append(f"Skills: {', '.join(profile['skills'])}")
    if profile.get("experience"):
        exp = "; ".join(
            f"{e.get('title','')} at {e.get('company','')}: {e.get('description','')}"
            for e in profile["experience"]
        )
        parts.append(f"Experience: {exp}")
    return "\n".join(parts)
```

---

## Vector Database — ChromaDB

In-memory, no persistence. One collection per search session.

```python
import chromadb, json

chroma = chromadb.Client()
collection = chroma.create_collection("candidates")

# Index
for i, profile in enumerate(profiles):
    text = build_profile_text(profile)
    collection.add(
        ids=[str(i)],
        embeddings=[embed(text)],
        documents=[text],
        metadatas=[{
            "name": profile.get("fullName", ""),
            "linkedin_url": profile.get("linkedinUrl", ""),
            "headline": profile.get("headline", ""),
            "profile_json": json.dumps(profile)
        }]
    )

# Query — top 15, no dedup needed (one vector per person)
results = collection.query(
    query_embeddings=[embed(user_query)],
    n_results=15
)
# results["metadatas"][0] → list of top 15
# results["distances"][0] → similarity scores
```

---

## Scalekit AgentKit — HubSpot Integration

Scalekit manages the recruiter's HubSpot OAuth token. The agent calls `execute_tool()` and Scalekit injects the right credentials automatically.

### Dashboard setup (one-time, do before running)

1. Go to `app.scalekit.com` → **AgentKit** → **Connections** → **Create Connection** → select **HubSpot**
2. Copy the redirect URI from the connection
3. In HubSpot developer account, create a **Public App**, paste the redirect URI under Auth settings
4. Add these OAuth scopes to the HubSpot app:
   - `crm.objects.contacts.write`
   - `crm.objects.contacts.read`
   - `crm.objects.deals.read`
   - `crm.objects.companies.read`
5. Copy HubSpot app **Client ID** and **Client Secret** into the Scalekit connection
6. Note the exact **Connection name** from the Scalekit dashboard — use it in code as `CONNECTION_NAME`

### Initialize Scalekit

```python
from scalekit.client import ScalekitClient
import os

scalekit_client = ScalekitClient(
    env_url=os.getenv("SCALEKIT_ENV_URL"),
    client_id=os.getenv("SCALEKIT_CLIENT_ID"),
    client_secret=os.getenv("SCALEKIT_CLIENT_SECRET"),
)
actions = scalekit_client.actions
CONNECTION_NAME = os.getenv("SCALEKIT_CONNECTION_NAME")  # must match dashboard exactly
```

### Ensure recruiter is connected (first run only)

```python
def ensure_hubspot_connected(user_id: str):
    response = actions.get_or_create_connected_account(
        connection_name=CONNECTION_NAME,
        identifier=user_id
    )
    account = response.connected_account
    if account.status != "ACTIVE":
        link = actions.get_authorization_link(
            connection_name=CONNECTION_NAME,
            identifier=user_id
        )
        # Redirect user to link.link to complete OAuth
        return link.link
    return None
```

### Push each candidate to HubSpot

For each of the 15 candidates, make two Scalekit tool calls: create contact, log note.

```python
from datetime import datetime, timezone

def push_candidate(user_id: str, candidate: dict, rank: int):
    profile = json.loads(candidate["profile_json"])
    name_parts = profile.get("fullName", "Unknown").split(" ", 1)
    firstname = name_parts[0]
    lastname = name_parts[1] if len(name_parts) > 1 else ""

    # 1. Create contact in HubSpot as the recruiter
    contact = actions.execute_tool(
        connection_name=CONNECTION_NAME,
        identifier=user_id,
        tool_name="hubspot_contact_create",
        tool_input={
            "email": profile.get("email", f"{firstname.lower()}.{lastname.lower()}@sourced.linkedin"),
            "firstname": firstname,
            "lastname": lastname,
            "jobtitle": profile.get("headline", ""),
            "website": profile.get("linkedinUrl", ""),
            "lifecyclestage": "lead",
            "hs_lead_status": "NEW"
        }
    )

    # 2. Log a note with match context
    actions.execute_tool(
        connection_name=CONNECTION_NAME,
        identifier=user_id,
        tool_name="hubspot_note_log",
        tool_input={
            "hs_note_body": (
                f"Sourced by AI Talent Scout — Rank #{rank}\n\n"
                f"LinkedIn: {profile.get('linkedinUrl', 'N/A')}\n\n"
                f"Education: {'; '.join(e.get('schoolName','') for e in profile.get('education',[]))}\n\n"
                f"Skills: {', '.join(profile.get('skills', [])[:10])}\n\n"
                f"Top role: {profile.get('experience', [{}])[0].get('title','N/A')} "
                f"at {profile.get('experience', [{}])[0].get('company','N/A')}"
            ),
            "hs_timestamp": datetime.now(timezone.utc).isoformat()
        }
    )
```

### Key Scalekit HubSpot tool names

| Action | Tool name |
|---|---|
| Create contact | `hubspot_contact_create` |
| Log note | `hubspot_note_log` |
| Create association | `hubspot_association_create` |
| List owners | `hubspot_owners_list` |
| Search contacts | `hubspot_contacts_search` |

---

## Web UI — FastAPI

Single page. Recruiter enters query, hits submit, sees ranked candidates, and they are simultaneously pushed to HubSpot.

### File structure

```
/
├── AGENTS.md
├── main.py
├── agent.py
├── templates/
│   └── index.html
├── .env           ← filled in by developer, not committed
├── .env.example   ← generated at end of build
└── pyproject.toml
```

### main.py

```python
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/search", response_class=HTMLResponse)
async def search(request: Request, query: str = Form(...), user_id: str = Form(...)):
    auth_url = ensure_hubspot_connected(user_id)
    if auth_url:
        # User needs to authorize HubSpot first — redirect them
        return HTMLResponse(f'<a href="{auth_url}">Connect your HubSpot to continue</a>')

    candidates = run_pipeline(query)  # scrape → embed → search → top 15

    for rank, candidate in enumerate(candidates, start=1):
        push_candidate(user_id, candidate, rank)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "candidates": candidates,
        "query": query
    })
```

### index.html (template)

Simple form at the top. Below the form, if `candidates` is in context, render a table with rank, name, headline, LinkedIn URL, and a "View in HubSpot" note.

---

## Full pipeline summary

```
Recruiter types query
        ↓
MCP → Apify Google Search Scraper (actor nFJndFXA5zjCTuudP)
  query = "{user_query} + linkedin"
        ↓
Filter results to linkedin.com/in/ URLs
        ↓
MCP → Apify LinkedIn Profile Scraper (actor LpVuK3Zozwuipa5bp)
  profileUrls = [all LinkedIn URLs]
        ↓
For each profile:
  build_profile_text() → concatenate all fields
  embed() via sentence-transformers all-MiniLM-L6-v2
  store in ChromaDB (1 vector per person)
        ↓
ChromaDB semantic search with original query → top 15
        ↓
Scalekit: ensure recruiter HubSpot OAuth is active
        ↓
For each of 15 candidates:
  hubspot_contact_create (as the recruiter)
  hubspot_note_log (rank, LinkedIn, education, skills)
        ↓
Return results page — candidates also now live in HubSpot
```

---

## .env.example — generate this file at the end of the build

```
# Scalekit AgentKit credentials — get from app.scalekit.com > Developers > API Credentials
SCALEKIT_ENV_URL=
SCALEKIT_CLIENT_ID=
SCALEKIT_CLIENT_SECRET=

# The exact Connection name you created in Scalekit dashboard under AgentKit > Connections
SCALEKIT_CONNECTION_NAME=

# Apify API token — get from console.apify.com > Account > Integrations
APIFY_TOKEN=
```

No other API keys are needed. sentence-transformers runs locally for free.
