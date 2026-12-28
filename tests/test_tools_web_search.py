from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

import pico_core.tools.web_search as web_search_module
from pico_core.errors import ToolError
from pico_core.tools import build_default_registry
from pico_core.tools.web_search import (
    DEFAULT_MAX_RESULTS,
    MAX_QUERY_CHARS,
    MAX_RESULTS,
    SEARCH_TIMEOUT,
    DuckDuckGoProvider,
    SearchResult,
    make_web_search_tool,
    validate_public_http_url,
)
from tests.helpers import make_ctx


class FakeSearchProvider:
    def __init__(
        self,
        results: list[Any] | None = None,
        *,
        error: BaseException | None = None,
        name: str = "fake",
    ) -> None:
        self.name = name
        self.results = list(results or [])
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        self.calls.append((query, max_results))
        if self.error is not None:
            raise self.error
        return list(self.results)


class FakeDDGS:
    """Stand-in for ddgs.DDGS used through monkeypatch."""

    response: Any = []
    error: BaseException | None = None
    instances: list[FakeDDGS] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.text_calls: list[tuple[str, dict[str, Any]]] = []
        FakeDDGS.instances.append(self)

    def __enter__(self) -> FakeDDGS:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.text_calls.append((query, kwargs))
        if FakeDDGS.error is not None:
            raise FakeDDGS.error
        return FakeDDGS.response


@pytest.fixture
def fake_ddgs(monkeypatch: pytest.MonkeyPatch) -> type[FakeDDGS]:
    monkeypatch.setattr(web_search_module, "DDGS", FakeDDGS)
    monkeypatch.setattr(FakeDDGS, "instances", [])
    monkeypatch.setattr(FakeDDGS, "error", None)
    monkeypatch.setattr(FakeDDGS, "response", [])
    return FakeDDGS


def _payload(result: Any) -> dict[str, Any]:
    return json.loads(result.content)


def test_web_search_metadata_registration_and_injected_provider(tmp_path: Path) -> None:
    provider = FakeSearchProvider([SearchResult(title="Example", url="https://example.com/", snippet="Example snippet")])
    tool = make_web_search_tool(provider)
    assert tool.name == "web_search"
    assert tool.mutating is False
    assert tool.plan_allowed is True
    schema = tool.parameters
    assert schema["required"] == ["query"]
    assert schema["properties"]["max_results"]["default"] == DEFAULT_MAX_RESULTS == 5
    assert schema["properties"]["max_results"]["minimum"] == 1
    assert schema["properties"]["max_results"]["maximum"] == MAX_RESULTS == 10
    assert schema["properties"]["query"]["maxLength"] == MAX_QUERY_CHARS
    assert "untrusted" in tool.description.lower()
    assert "does not fetch result pages" in tool.description

    registry = build_default_registry(search_provider=provider)
    registered = registry.get("web_search")
    assert registered is not None
    assert "web_search" in registry.names()
    assert "web_search" in registry.names(plan_mode=True)
    assert len(registry.specs()) == 10
    assert len(registry.specs(plan_mode=True)) == 7
    result = registered.handler({"query": "example", "max_results": 1}, make_ctx(tmp_path))
    assert result.ok is True
    payload = _payload(result)
    assert payload["provider"] == "fake"
    assert payload["results"][0]["url"] == "https://example.com/"


def test_web_search_returns_structured_untrusted_results(tmp_path: Path) -> None:
    provider = FakeSearchProvider(
        [
            SearchResult(
                title="Python docs",
                url="https://docs.python.org/3/",
                snippet="Official Python documentation",
                source="docs.python.org",
            ),
            SearchResult(
                title="Example",
                url="https://www.example.com/page",
                snippet="Example snippet",
                source="",
            ),
        ]
    )
    tool = make_web_search_tool(provider)
    result = tool.handler({"query": "  python   asyncio  docs ", "max_results": 2}, make_ctx(tmp_path))

    assert result.ok is True
    assert result.summary == "2 results"
    payload = _payload(result)
    assert payload["query"] == "python asyncio docs"
    assert payload["provider"] == "fake"
    assert payload["untrusted"] is True
    assert "untrusted external content" in payload["notice"]
    assert payload["results"] == [
        {
            "title": "Python docs",
            "url": "https://docs.python.org/3/",
            "snippet": "Official Python documentation",
            "source": "docs.python.org",
        },
        {
            "title": "Example",
            "url": "https://www.example.com/page",
            "snippet": "Example snippet",
            "source": "example.com",
        },
    ]
    assert provider.calls == [("python asyncio docs", 2)]


def test_web_search_defaults_and_max_results_limits(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    cases: list[tuple[dict[str, Any], int]] = [
        ({"query": "q"}, 5),
        ({"query": "q", "max_results": None}, 5),
        ({"query": "q", "max_results": 1}, 1),
        ({"query": "q", "max_results": 10}, 10),
    ]
    for args, expected in cases:
        provider = FakeSearchProvider()
        result = make_web_search_tool(provider).handler(args, ctx)
        assert result.ok is True
        assert provider.calls == [("q", expected)]

    provider = FakeSearchProvider(
        [
            SearchResult(title=f"Result {i}", url=f"https://example.com/{i}", snippet="s")
            for i in range(4)
        ]
    )
    result = make_web_search_tool(provider).handler({"query": "q", "max_results": 2}, ctx)
    payload = _payload(result)
    assert len(payload["results"]) == 2
    assert result.summary == "2 results"


def test_web_search_empty_results_are_graceful(tmp_path: Path) -> None:
    provider = FakeSearchProvider([])
    result = make_web_search_tool(provider).handler({"query": "nothing here"}, make_ctx(tmp_path))
    assert result.ok is True
    assert result.summary == "0 results"
    payload = _payload(result)
    assert payload["results"] == []
    assert payload["message"] == "No results found."
    assert payload["untrusted"] is True


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/path?q=1#frag",
        "http://example.com",
        "https://sub.domain.co.uk/a",
        "https://www.python.org/doc/",
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://8.8.8.8/dns",
        "https://example.com./trailing-dot",
    ],
)
def test_validate_public_http_url_allows_public_urls(url: str) -> None:
    assert validate_public_http_url(url) == url.strip()


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "localhost",
        "example.com",
        "http://localhost/",
        "http://localhost:8080/admin",
        "http://sub.localhost/",
        "http://127.0.0.1/",
        "http://127.1.2.3:8000/",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.10/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/",
        "http://100.64.0.1/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://[fd00::1]/",
        "http://intranet/",
        "http://metadata.google.internal/",
        "http://printer.local/",
        "http://foo.lan/",
        "http://foo.home.arpa/",
        "javascript:alert(1)",
        "data:text/html,hi",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "//example.com/path",
        "https://",
        "https://user:pass@example.com/",
        "https://user@example.com/",
        "https://example.com:bad/",
        "https://example.com:99999/",
        "https://example.com/a b",
    ],
)
def test_validate_public_http_url_rejects_unsafe_urls(url: str) -> None:
    assert validate_public_http_url(url) is None


def test_web_search_filters_unsafe_urls_duplicates_and_junk(tmp_path: Path) -> None:
    unsafe_urls = [
        "http://localhost/",
        "http://127.0.0.1/admin",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://intranet/",
        "https://db.internal/",
        "http://printer.local/",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com/",
        "https://example.com:bad/",
    ]
    raw_results: list[Any] = [
        SearchResult(title="Valid", url="https://www.python.org/doc", snippet="Docs", source=""),
        SearchResult(title="Duplicate", url="https://www.python.org/doc", snippet="Duplicate", source=""),
        *[SearchResult(title=f"Unsafe {i}", url=url, snippet="nope") for i, url in enumerate(unsafe_urls)],
        SearchResult(title="", url="https://docs.python.org/3/", snippet="  lots \n of space  ", source="python docs"),
        "junk",
    ]
    provider = FakeSearchProvider(raw_results)
    result = make_web_search_tool(provider).handler({"query": "python", "max_results": 5}, make_ctx(tmp_path))
    payload = _payload(result)
    assert result.ok is True
    assert result.summary == "2 results"
    assert [item["url"] for item in payload["results"]] == [
        "https://www.python.org/doc",
        "https://docs.python.org/3/",
    ]
    assert payload["results"][0]["source"] == "python.org"
    assert payload["results"][1]["title"] == "https://docs.python.org/3/"
    assert payload["results"][1]["snippet"] == "lots of space"
    assert payload["results"][1]["source"] == "python docs"

    only_unsafe = FakeSearchProvider([SearchResult(title="bad", url=url) for url in unsafe_urls])
    empty_result = make_web_search_tool(only_unsafe).handler({"query": "q"}, make_ctx(tmp_path))
    empty_payload = _payload(empty_result)
    assert empty_result.ok is True
    assert empty_result.summary == "0 results"
    assert empty_payload["results"] == []
    assert empty_payload["message"] == "No results found."


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ({}, "required"),
        ([], "JSON object"),
        ({"query": 123}, "must be a string"),
        ({"query": "   "}, "cannot be empty"),
        ({"query": "x" * (MAX_QUERY_CHARS + 1)}, "too long"),
        ({"query": "ok", "max_results": 0}, ">= 1"),
        ({"query": "ok", "max_results": 11}, "<= 10"),
        ({"query": "ok", "max_results": True}, "must be an integer"),
        ({"query": "ok", "max_results": "5"}, "must be an integer"),
        ({"query": "ok", "max_results": 2.5}, "must be an integer"),
        ({"query": "ok", "unknown": 1}, "Unknown argument"),
    ],
)
def test_web_search_rejects_malformed_arguments(
    args: Any, fragment: str, tmp_path: Path
) -> None:
    provider = FakeSearchProvider([SearchResult(title="T", url="https://example.com")])
    tool = make_web_search_tool(provider)
    with pytest.raises(ToolError, match=fragment):
        tool.handler(args, make_ctx(tmp_path))
    assert provider.calls == []


@pytest.mark.parametrize(
    ("error", "fragment"),
    [
        (TimeoutError("slow"), "timed out after 10s"),
        (httpx.ReadTimeout("slow"), "timed out after 10s"),
        (httpx.ConnectError("no route"), "network error.*no route"),
        (ConnectionError("refused"), "network error"),
        (OSError("socket down"), "network error"),
        (RuntimeError("boom"), "Web search failed: RuntimeError: boom"),
    ],
)
def test_web_search_provider_errors_become_tool_errors(
    error: BaseException, fragment: str, tmp_path: Path
) -> None:
    provider = FakeSearchProvider(error=error)
    with pytest.raises(ToolError, match=fragment):
        make_web_search_tool(provider).handler({"query": "q"}, make_ctx(tmp_path))


def test_web_search_preserves_tool_error_from_provider(tmp_path: Path) -> None:
    provider = FakeSearchProvider(error=ToolError("Web search rate limit reached."))
    with pytest.raises(ToolError, match="rate limit reached"):
        make_web_search_tool(provider).handler({"query": "q"}, make_ctx(tmp_path))


def test_duckduckgo_provider_maps_ddgs_results(fake_ddgs: type[FakeDDGS]) -> None:
    fake_ddgs.response = [
        {"title": "  Python  ", "href": "https://python.org", "body": "Python language"},
        {
            "title": "",
            "href": "https://example.com/no-title",
            "body": "  spaced\n text  ",
            "source": "Example",
        },
        {"title": "Fallback url", "url": "https://fallback.example/x", "snippet": "From url key"},
        {"title": "No URL", "href": "", "body": "skip"},
        {"title": "No href, no url"},
        "not a mapping",
    ]
    provider = DuckDuckGoProvider(timeout=7)
    assert provider.name == "duckduckgo"
    results = provider.search("python", max_results=4)

    instance = fake_ddgs.instances[-1]
    assert instance.kwargs == {"timeout": 7}
    assert instance.text_calls == [("python", {"max_results": 7})]
    assert results == [
        SearchResult(title="Python", url="https://python.org", snippet="Python language", source=""),
        SearchResult(
            title="",
            url="https://example.com/no-title",
            snippet="spaced text",
            source="Example",
        ),
        SearchResult(
            title="Fallback url",
            url="https://fallback.example/x",
            snippet="From url key",
            source="",
        ),
    ]


def test_duckduckgo_provider_handles_empty_and_unexpected_ddgs_payloads(
    fake_ddgs: type[FakeDDGS],
) -> None:
    provider = DuckDuckGoProvider()
    for response in ([], None, ()):
        fake_ddgs.response = response
        assert provider.search("python", max_results=3) == []

    fake_ddgs.response = {"unexpected": True}
    with pytest.raises(ToolError, match="unexpected response"):
        provider.search("python", max_results=3)


@pytest.mark.parametrize(
    ("error", "expected_kind"),
    [
        (TimeoutException("timed out"), "timeout"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (RatelimitException("429 too many requests"), "rate"),
        (DDGSException("No results found."), "empty"),
        (DDGSException(""), "empty"),
        (DDGSException("search timed out"), "timeout"),
        (DDGSException("HTTP 429 too many requests"), "rate"),
        (DDGSException("engine blocked"), "failed"),
        (httpx.ConnectError("no route"), "network"),
        (ConnectionError("refused"), "network"),
        (RuntimeError("boom"), "failed"),
    ],
)
def test_duckduckgo_provider_maps_errors(
    fake_ddgs: type[FakeDDGS], error: BaseException, expected_kind: str
) -> None:
    fake_ddgs.error = error
    provider = DuckDuckGoProvider(timeout=6)

    if expected_kind == "empty":
        assert provider.search("q", max_results=1) == []
        return

    with pytest.raises(ToolError) as exc_info:
        provider.search("q", max_results=1)
    message = str(exc_info.value)
    if expected_kind == "timeout":
        assert "timed out after 6s" in message
    elif expected_kind == "rate":
        assert "rate limit" in message
    elif expected_kind == "network":
        assert "network error" in message
    else:
        assert "Web search failed" in message
        assert "engine blocked" in message or "boom" in message


def test_default_provider_tool_returns_filtered_duckduckgo_payload(
    fake_ddgs: type[FakeDDGS], tmp_path: Path
) -> None:
    fake_ddgs.response = [
        {"title": "Python", "href": "https://www.python.org/", "body": "Python home"},
        {"title": "Local", "href": "http://localhost/secret", "body": "skip"},
        {"title": "Duplicate", "href": "https://www.python.org/", "body": "dup"},
        {"title": "Docs", "href": "https://docs.python.org/3/", "body": "Python docs"},
    ]
    tool = make_web_search_tool()
    result = tool.handler({"query": "python", "max_results": 3}, make_ctx(tmp_path))

    assert result.ok is True
    payload = _payload(result)
    assert payload["provider"] == "duckduckgo"
    assert [item["url"] for item in payload["results"]] == [
        "https://www.python.org/",
        "https://docs.python.org/3/",
    ]
    assert [item["source"] for item in payload["results"]] == ["python.org", "docs.python.org"]
    assert result.summary == "2 results"
    instance = fake_ddgs.instances[-1]
    assert instance.kwargs == {"timeout": SEARCH_TIMEOUT}
    assert instance.text_calls == [("python", {"max_results": 6})]
