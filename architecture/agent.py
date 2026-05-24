from __future__ import annotations

import json
import os
import re
from uuid import uuid4
from typing import Any
from urllib.parse import unquote

import chromadb
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from sentence_transformers import SentenceTransformer

load_dotenv()

APIFY_MCP_URL = os.getenv("APIFY_MCP_URL", "https://mcp.apify.com/")
GOOGLE_SEARCH_ACTOR = "apify/google-search-scraper"  # Actor ID: nFJndFXA5zjCTuudP
LINKEDIN_PROFILE_ACTOR = "harvestapi/linkedin-profile-scraper"  # Actor ID: LpVuK3Zozwuipa5bp
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CONNECTION_NAME = os.getenv("SCALEKIT_CONNECTION_NAME")

_embedding_model: SentenceTransformer | None = None
_scalekit_actions: Any | None = None
_APIFY_TERMINAL_STATUSES = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}
_APIFY_IN_PROGRESS_STATUSES = {"READY", "RUNNING", "TIMING-OUT"}
_APIFY_MAX_POLLS = int(os.getenv("APIFY_MAX_POLLS", "1"))
_PROFILE_CONTAINER_KEYS = (
    "profile",
    "data",
    "person",
    "profileData",
    "profile_data",
    "basicInfo",
    "basic_info",
)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def embed(text: str, *, is_query: bool = False) -> list[float]:
    if "e5" in EMBEDDING_MODEL.lower():
        prefix = "query" if is_query else "passage"
        text = f"{prefix}: {text}"
    return _get_embedding_model().encode(text).tolist()


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values() if v)
    if isinstance(value, list):
        return ", ".join(_as_text(item) for item in value if item)
    return str(value)


def _profile_sources(profile: dict[str, Any]) -> list[dict[str, Any]]:
    sources = [profile]
    for key in _PROFILE_CONTAINER_KEYS:
        nested = profile.get(key)
        if isinstance(nested, dict):
            sources.append(nested)
    return sources


def _first_profile_value(profile: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for source in _profile_sources(profile):
        for key in keys:
            value = source.get(key)
            if value not in (None, "", [], {}):
                return value
    return None


def _name_from_url(url: str) -> str:
    if not url:
        return ""
    slug = unquote(url.rstrip("/").split("/")[-1])
    slug = re.sub(r"[^A-Za-z0-9_-]+", " ", slug)
    words = [
        word
        for word in re.split(r"[-_\s]+", slug)
        if word and not word.isdigit() and len(word) > 1
    ]
    return " ".join(word.capitalize() for word in words[:3])


def _profile_name(profile: dict[str, Any]) -> str:
    full_name = _first_profile_value(
        profile,
        (
            "fullName",
            "full_name",
            "name",
            "displayName",
            "display_name",
            "profileName",
            "profile_name",
        ),
    )
    if isinstance(full_name, str) and full_name.strip():
        return full_name.strip()

    first_name = _first_profile_value(
        profile, ("firstName", "first_name", "firstname", "givenName", "given_name")
    )
    last_name = _first_profile_value(
        profile, ("lastName", "last_name", "lastname", "familyName", "family_name")
    )
    joined_name = " ".join(
        part.strip() for part in (_as_text(first_name), _as_text(last_name)) if part.strip()
    )
    if joined_name:
        return joined_name

    return _name_from_url(_profile_url(profile)) or "LinkedIn Candidate"


def _profile_headline(profile: dict[str, Any]) -> str:
    return _as_text(
        _first_profile_value(
            profile,
            (
                "headline",
                "occupation",
                "jobTitle",
                "job_title",
                "currentPosition",
                "current_position",
            ),
        )
    )


def _profile_email(profile: dict[str, Any]) -> str | None:
    value = _first_profile_value(
        profile, ("email", "emailAddress", "email_address", "workEmail", "work_email")
    )
    return _valid_email(value)


def _profile_list(profile: dict[str, Any], keys: tuple[str, ...]) -> list[Any]:
    value = _first_profile_value(profile, keys)
    return value if isinstance(value, list) else []


def _profile_company(profile: dict[str, Any], top_role: dict[str, Any]) -> str:
    return _as_text(
        top_role.get("company")
        or top_role.get("companyName")
        or _first_profile_value(
            profile,
            (
                "company",
                "companyName",
                "currentCompany",
                "current_company",
                "organization",
            ),
        )
    )


def build_profile_text(profile: dict[str, Any]) -> str:
    parts: list[str] = []

    name = _profile_name(profile)
    if name:
        parts.append(f"Name: {name}")
    headline = _profile_headline(profile)
    if headline:
        parts.append(f"Headline: {headline}")
    summary = _first_profile_value(profile, ("summary", "about", "description", "bio"))
    if summary:
        parts.append(f"Summary: {_as_text(summary)}")

    education = _profile_list(profile, ("education", "educations"))
    if education:
        edu = "; ".join(
            " ".join(
                filter(
                    None,
                    [
                        _as_text(item.get("schoolName") or item.get("school")),
                        _as_text(item.get("fieldOfStudy")),
                        _as_text(item.get("degree")),
                    ],
                )
            )
            for item in education
            if isinstance(item, dict)
        )
        if edu:
            parts.append(f"Education: {edu}")

    skills = _profile_list(profile, ("skills", "skill"))
    if skills:
        parts.append(f"Skills: {_as_text(skills)}")

    experience = _profile_list(profile, ("experience", "experiences", "positions"))
    if experience:
        exp = "; ".join(
            f"{_as_text(item.get('title'))} at "
            f"{_as_text(item.get('company') or item.get('companyName'))}: "
            f"{_as_text(item.get('description'))}"
            for item in experience
            if isinstance(item, dict)
        )
        if exp:
            parts.append(f"Experience: {exp}")

    return "\n".join(parts)


def _tool_result_to_data(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None) or getattr(
        result, "structured_content", None
    )
    if isinstance(structured, dict):
        return structured

    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise RuntimeError("Apify MCP returned a response without structured JSON data.")


async def _call_apify_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    token = _require_env("APIFY_TOKEN")
    headers = {"Authorization": f"Bearer {token}"}

    async with streamablehttp_client(APIFY_MCP_URL, headers=headers) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return _tool_result_to_data(result)


def _dataset_id_from_run(run: dict[str, Any]) -> str | None:
    dataset_id = (
        run.get("storages", {})
        .get("datasets", {})
        .get("default", {})
        .get("id")
    )
    return dataset_id if isinstance(dataset_id, str) and dataset_id else None


async def _run_actor(actor: str, actor_input: dict[str, Any]) -> list[dict[str, Any]]:
    run = await _call_apify_tool(
        "call-actor",
        {"actor": actor, "input": actor_input, "waitSecs": 45},
    )
    status = run.get("status")

    for _ in range(_APIFY_MAX_POLLS):
        if status in _APIFY_TERMINAL_STATUSES:
            break
        run_id = run.get("runId")
        if not run_id:
            break
        run = await _call_apify_tool(
            "get-actor-run",
            {"runId": run_id, "waitSecs": 45},
        )
        status = run.get("status")

    if status != "SUCCEEDED" and status not in _APIFY_IN_PROGRESS_STATUSES:
        raise RuntimeError(run.get("summary") or f"Actor {actor} failed: {status}")

    dataset_id = _dataset_id_from_run(run)
    if not dataset_id:
        if status in _APIFY_IN_PROGRESS_STATUSES:
            raise RuntimeError(
                run.get("summary")
                or f"Actor {actor} is still running and has not produced a dataset yet."
            )
        return []

    output = await _call_apify_tool(
        "get-dataset-items",
        {"datasetId": dataset_id, "clean": True, "limit": 100},
    )
    return output.get("items", [])


def _collect_urls(value: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            if key in {"url", "link"} and isinstance(nested, str):
                urls.append(nested)
            else:
                urls.extend(_collect_urls(nested))
    elif isinstance(value, list):
        for item in value:
            urls.extend(_collect_urls(item))
    return urls


async def search_linkedin_urls(query: str) -> list[str]:
    queries = "\n".join(
        [
            f'{query} site:linkedin.com/in',
        ]
    )
    search_results = await _run_actor(
        GOOGLE_SEARCH_ACTOR,
        {
            "queries": queries,
            "resultsPerPage": 10,
            "maxPagesPerQuery": 1,
        },
    )

    seen: set[str] = set()
    linkedin_urls: list[str] = []
    for url in _collect_urls(search_results):
        clean_url = url.split("?", 1)[0].rstrip("/")
        if "linkedin.com/in/" in clean_url and clean_url not in seen:
            seen.add(clean_url)
            linkedin_urls.append(clean_url)
    return linkedin_urls


async def scrape_linkedin_profiles(profile_urls: list[str]) -> list[dict[str, Any]]:
    if not profile_urls:
        return []

    return await _run_actor(
        LINKEDIN_PROFILE_ACTOR,
        {
            "profileScraperMode": "Profile details no email ($4 per 1k)",
            "urls": profile_urls,
        },
    )


def _profile_url(profile: dict[str, Any]) -> str:
    return _as_text(
        _first_profile_value(
            profile,
            (
                "linkedinUrl",
                "linkedInUrl",
                "linkedin_url",
                "linkedinProfileUrl",
                "linkedin_profile_url",
                "profileUrl",
                "profile_url",
                "publicProfileUrl",
                "public_profile_url",
                "inputUrl",
                "input_url",
                "url",
                "query",
            ),
        )
    )


def _valid_email(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    email = value.strip()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return None

    local_part, domain = email.rsplit("@", 1)
    if local_part.startswith(".") or local_part.endswith(".") or ".." in local_part:
        return None

    labels = domain.split(".")
    if len(labels) < 2 or not labels[-1].isalpha() or len(labels[-1]) < 2:
        return None
    if any(not label or label.startswith("-") or label.endswith("-") for label in labels):
        return None

    return email


def semantic_search_profiles(
    user_query: str, profiles: list[dict[str, Any]], limit: int = 15
) -> list[dict[str, Any]]:
    if not profiles:
        return []

    chroma = chromadb.Client()
    collection = chroma.create_collection(f"candidates-{uuid4().hex}")

    for index, profile in enumerate(profiles):
        text = build_profile_text(profile)
        collection.add(
            ids=[str(index)],
            embeddings=[embed(text)],
            documents=[text],
            metadatas=[
                {
                    "name": _profile_name(profile),
                    "linkedin_url": _profile_url(profile),
                    "headline": _profile_headline(profile),
                    "profile_json": json.dumps(profile),
                }
            ],
        )

    results = collection.query(
        query_embeddings=[embed(user_query, is_query=True)],
        n_results=min(limit, len(profiles)),
    )

    candidates: list[dict[str, Any]] = []
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    for metadata, distance in zip(metadatas, distances, strict=False):
        candidate = dict(metadata)
        candidate["distance"] = distance
        candidates.append(candidate)
    return candidates


async def run_pipeline(query: str) -> list[dict[str, Any]]:
    linkedin_urls = await search_linkedin_urls(query)
    profiles = await scrape_linkedin_profiles(linkedin_urls)
    return semantic_search_profiles(query, profiles)


def _get_scalekit_actions() -> Any:
    global _scalekit_actions
    if _scalekit_actions is None:
        from scalekit.client import ScalekitClient

        client = ScalekitClient(
            env_url=_require_env("SCALEKIT_ENV_URL"),
            client_id=_require_env("SCALEKIT_CLIENT_ID"),
            client_secret=_require_env("SCALEKIT_CLIENT_SECRET"),
        )
        _scalekit_actions = client.actions
    return _scalekit_actions


def ensure_hubspot_connected(user_id: str) -> str | None:
    if not CONNECTION_NAME:
        raise RuntimeError("Missing required environment variable: SCALEKIT_CONNECTION_NAME")

    actions = _get_scalekit_actions()
    response = actions.get_or_create_connected_account(
        connection_name=CONNECTION_NAME,
        identifier=user_id,
    )
    account = response.connected_account
    if account.status != "ACTIVE":
        link = actions.get_authorization_link(
            connection_name=CONNECTION_NAME,
            identifier=user_id,
        )
        return link.link
    return None


def push_candidate(user_id: str, candidate: dict[str, Any], rank: int) -> None:
    if not CONNECTION_NAME:
        raise RuntimeError("Missing required environment variable: SCALEKIT_CONNECTION_NAME")

    actions = _get_scalekit_actions()
    profile = json.loads(candidate["profile_json"])
    name_parts = _profile_name(profile).split(" ", 1)
    firstname = name_parts[0]
    lastname = name_parts[1] if len(name_parts) > 1 else ""
    experience = _profile_list(profile, ("experience", "experiences", "positions")) or [{}]
    top_role = experience[0] if experience and isinstance(experience[0], dict) else {}
    company = _profile_company(profile, top_role)
    properties = {
        "firstname": firstname,
        "lifecyclestage": "lead",
        "hs_lead_status": "NEW",
    }
    if lastname:
        properties["lastname"] = lastname
    if _profile_headline(profile):
        properties["jobtitle"] = _profile_headline(profile)
    if _profile_url(profile):
        properties["website"] = _profile_url(profile)
    if _profile_email(profile):
        properties["email"] = _profile_email(profile)
    if company:
        properties["company"] = company

    actions.execute_tool(
        connection_name=CONNECTION_NAME,
        identifier=user_id,
        tool_name="hubspot_contacts_batch_create",
        tool_input={"inputs": json.dumps([{"properties": properties}])},
    )
