"""In-memory MCP round trips for prompts/get and resources/read.

The driver is mocked: no browser, network or account.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session

from chatgpt_web2api import mcp_server

PROJECT = {"id": "g-p-1", "name": "Proj", "memory_scope": "project_v2"}


@pytest.fixture(autouse=True)
def driver(monkeypatch):
    driver = MagicMock()
    driver._user_name = "Mock User"
    driver.is_connected = True
    driver.get_models = AsyncMock(return_value=[{"slug": "m1", "title": "Mock"}])
    driver.get_projects = AsyncMock(return_value=[PROJECT])
    monkeypatch.setattr(mcp_server, "_driver", driver)
    monkeypatch.setattr(mcp_server, "_driver_pool", None)
    return driver


def connect():
    # raise_exceptions=True matches the stdio and SSE runners: any handler error
    # that is not an McpError ends the server instead of answering the request.
    return create_connected_server_and_client_session(
        mcp_server.create_server(), raise_exceptions=True
    )


async def get_prompt(name, arguments=None):
    async with connect() as client:
        result = await client.get_prompt(name, arguments)
    assert [m.role for m in result.messages] == ["user"]
    return result.messages[0].content.text


@pytest.mark.asyncio
async def test_every_listed_prompt_can_be_fetched():
    async with connect() as client:
        prompts = (await client.list_prompts()).prompts
        assert {p.name for p in prompts} == {"ask-chatgpt", "continue-chat"}
        for prompt in prompts:
            args = {a.name: "value" for a in prompt.arguments if a.required}
            result = await client.get_prompt(prompt.name, args)
            assert result.messages


@pytest.mark.asyncio
async def test_ask_chatgpt_prompt_resolves_project():
    text = await get_prompt("ask-chatgpt", {"question": "why?", "project": "proj"})
    assert '"message": "why?"' in text
    assert '"project_id": "g-p-1"' in text


@pytest.mark.asyncio
async def test_continue_chat_prompt_carries_message():
    assert "Message: more" in await get_prompt("continue-chat", {"message": "more"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("nope", {}, "Unknown prompt: nope"),
        ("ask-chatgpt", None, "question argument is required"),
        ("continue-chat", {}, "message argument is required"),
    ],
)
async def test_prompt_errors(name, arguments, error):
    async with connect() as client:
        with pytest.raises(McpError, match=error):
            await client.get_prompt(name, arguments)


async def read(uri):
    async with connect() as client:
        result = await client.read_resource(uri)
    return json.loads(result.contents[0].text)


@pytest.mark.asyncio
async def test_every_listed_resource_can_be_read():
    async with connect() as client:
        uris = [r.uri for r in (await client.list_resources()).resources]
        assert [str(u) for u in uris] == [
            "chatgpt://models",
            "chatgpt://account",
            "chatgpt://projects/g-p-1",
        ]
        for uri in uris:
            assert (await client.read_resource(uri)).contents


@pytest.mark.asyncio
async def test_resource_contents():
    assert await read("chatgpt://models") == [{"id": "m1", "title": "Mock"}]
    assert await read("chatgpt://account") == {"user": "Mock User", "connected": True}
    assert await read("chatgpt://projects/g-p-1") == PROJECT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("uri", "error"),
    [
        ("chatgpt://nope", "Unknown resource URI: chatgpt://nope"),
        ("chatgpt://projects/missing", "Project not found: missing"),
    ],
)
async def test_resource_errors(uri, error):
    async with connect() as client:
        with pytest.raises(McpError, match=error):
            await client.read_resource(uri)


@pytest.mark.asyncio
async def test_driver_failure_is_answered_and_server_survives(driver):
    driver.get_models.side_effect = RuntimeError("driver down")
    async with connect() as client:
        with pytest.raises(McpError, match="driver down"):
            await client.read_resource("chatgpt://models")
        assert (await client.read_resource("chatgpt://account")).contents
