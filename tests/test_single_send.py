"""A message is never sent again automatically once the send click may have run (#51).

Everything is mocked: no browser, network or account. Each test counts sends.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from websockets.exceptions import ConnectionClosedError

from chatgpt_web2api import mcp_server
from chatgpt_web2api.cdp_driver import (
    CDPDriver,
    RateLimitError,
    SendOutcomeUnknownError,
    SendReadinessError,
)
from chatgpt_web2api.resilience import retry_on_rate_limit


def limited():
    return RateLimitError(retry_after=1)


def make_driver():
    """A real driver whose page interactions are mocked; ``click_send`` counts sends."""
    driver = CDPDriver()
    driver._read_assistant_count_baseline = AsyncMock(return_value=0)
    driver._capture_pre_send_fallback_anchor = AsyncMock()
    driver._identity_listener = None
    driver.type_message = AsyncMock()
    driver.click_send = AsyncMock()
    driver._verify_send_acknowledged = AsyncMock(return_value=True)
    driver.dismiss_rate_limit = AsyncMock(return_value=True)
    driver.navigate_new_chat = AsyncMock()

    async def stream(**kwargs):
        raise limited()
        yield  # pragma: no cover

    driver._completion = MagicMock(
        stream_until_complete=stream, resolved_conversation_id=""
    )
    return driver


async def send(driver):
    async for _ in driver.send_and_stream("hello"):
        pass


@pytest.mark.asyncio
async def test_rate_limit_after_send_is_not_resent():
    driver = make_driver()
    with pytest.raises(RateLimitError) as raised:
        await retry_on_rate_limit(driver, lambda: send(driver))
    assert driver.click_send.await_count == 1
    assert raised.value.send_outcome_unknown


@pytest.mark.asyncio
async def test_rate_limit_from_the_send_acknowledgment_is_not_resent():
    driver = make_driver()
    driver._verify_send_acknowledged.side_effect = limited()
    with pytest.raises(RateLimitError) as raised:
        await retry_on_rate_limit(driver, lambda: send(driver))
    assert driver.click_send.await_count == 1
    assert raised.value.send_outcome_unknown
    driver.dismiss_rate_limit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("acknowledged", "marked"), [(None, True), (True, False)])
async def test_later_errors_are_marked_only_while_the_send_is_unconfirmed(acknowledged, marked):
    driver = make_driver()
    driver._verify_send_acknowledged.return_value = acknowledged

    async def stream(**kwargs):
        raise RuntimeError("response lost")
        yield  # pragma: no cover

    driver._completion.stream_until_complete = stream
    with pytest.raises(RuntimeError) as raised:
        await send(driver)
    assert ("send_outcome_unknown" in str(raised.value)) is marked
    assert driver.click_send.await_count == 1


@pytest.mark.asyncio
async def test_failed_attachment_cleanup_keeps_the_unknown_outcome(monkeypatch):
    driver = make_driver()
    monkeypatch.setattr("chatgpt_web2api.attachments.upload_attachments", AsyncMock())
    monkeypatch.setattr(
        "chatgpt_web2api.attachments.discard_pending_attachments",
        AsyncMock(side_effect=RuntimeError("cleanup failed")),
    )
    with pytest.raises(RateLimitError, match="send_outcome_unknown"):
        async for _ in driver.send_and_stream("hello", attachments=[MagicMock()]):
            pass


@pytest.mark.asyncio
async def test_socket_closed_after_send_keeps_the_marker_in_the_message():
    driver = make_driver()
    driver._verify_send_acknowledged.return_value = None

    async def stream(**kwargs):
        raise ConnectionClosedError(None, None)
        yield  # pragma: no cover

    driver._completion.stream_until_complete = stream
    with pytest.raises(RuntimeError, match="send_outcome_unknown"):
        await send(driver)


@pytest.mark.asyncio
@pytest.mark.parametrize("click_fails", [True, False])
async def test_cleanup_failure_never_hides_an_attempted_send(monkeypatch, click_fails):
    driver = make_driver()
    monkeypatch.setattr("chatgpt_web2api.attachments.upload_attachments", AsyncMock())
    monkeypatch.setattr(
        "chatgpt_web2api.attachments.discard_pending_attachments",
        AsyncMock(side_effect=RuntimeError("cleanup failed")),
    )

    async def stream(**kwargs):
        return
        yield  # pragma: no cover

    driver._completion.stream_until_complete = stream
    driver._js_strict = AsyncMock(return_value="https://chatgpt.com/")

    async def run():
        async for _ in driver.send_and_stream("hello", attachments=[MagicMock()]):
            pass

    if click_fails:
        driver.click_send.side_effect = SendOutcomeUnknownError("send_outcome_unknown")
        with pytest.raises(SendOutcomeUnknownError):
            await run()
    else:
        await run()  # the reply is kept
    assert driver.click_send.await_count == 1


@pytest.mark.asyncio
async def test_rate_limit_before_send_is_still_retried():
    driver = make_driver()
    driver.type_message.side_effect = [limited(), None]
    with pytest.raises(RateLimitError):
        await retry_on_rate_limit(driver, lambda: send(driver))
    assert driver.type_message.await_count == 2
    assert driver.click_send.await_count == 1


@pytest.mark.asyncio
async def test_composer_failure_sends_nothing():
    driver = make_driver()
    driver.type_message.side_effect = SendReadinessError("composer not ready")
    with pytest.raises(SendReadinessError):
        await retry_on_rate_limit(driver, lambda: send(driver))
    assert driver.click_send.await_count == 0


@pytest.mark.asyncio
async def test_unacknowledged_send_is_reported_unknown_and_not_resent():
    driver = make_driver()
    driver._verify_send_acknowledged.return_value = False
    driver._verify_backend_send_acknowledged = AsyncMock(return_value=False)
    driver._capture_selector_diagnostic = AsyncMock()
    with pytest.raises(SendReadinessError, match="send_outcome_unknown"):
        await retry_on_rate_limit(driver, lambda: send(driver))
    assert driver.click_send.await_count == 1


@pytest.mark.asyncio
async def test_repeated_client_calls_send_each_time():
    """No idempotency key exists: a caller that repeats a call sends again."""
    driver = make_driver()
    for _ in range(2):
        with pytest.raises(RateLimitError):
            await send(driver)
    assert driver.click_send.await_count == 2


@pytest.mark.asyncio
async def test_mcp_chat_completion_sends_once_and_reports_unknown(monkeypatch):
    driver = make_driver()
    monkeypatch.setattr(mcp_server, "_driver", driver)
    monkeypatch.setattr(mcp_server, "_driver_pool", None)
    monkeypatch.setattr(mcp_server, "_breakers", None)
    monkeypatch.setattr(mcp_server, "_config", None)
    monkeypatch.setattr(mcp_server, "_lock_cdp_port", None)
    async with create_connected_server_and_client_session(mcp_server.create_server()) as client:
        result = await client.call_tool("chat_completion", {"message": "hello"})
    assert driver.click_send.await_count == 1
    assert result.isError
    assert "rate_limit_exceeded" in result.content[0].text
    assert "send_outcome_unknown" in result.content[0].text


class Socket:
    """CDP socket that answers probes and fails at the send click."""

    def __init__(self, driver, failure):
        self.driver, self.failure, self.clicks = driver, failure, 0

    async def send(self, raw):
        frame = json.loads(raw)
        future = self.driver._pending[frame["id"]]
        if "dispatchEvent" not in frame["params"]["expression"]:
            future.set_result({"result": {"result": {"value": "yes"}}})
            return
        self.clicks += 1
        if self.failure == "closed_on_write":
            raise ConnectionError("connection closed")
        error = TimeoutError() if self.failure == "timeout" else ConnectionError("reader died")
        asyncio.get_running_loop().call_soon(future.set_exception, error)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["closed_on_write", "response_lost", "timeout"])
async def test_ambiguous_click_is_not_replayed(failure):
    driver = CDPDriver()
    driver._ws = Socket(driver, failure)
    driver.reconnect = AsyncMock()
    with pytest.raises(RuntimeError, match="send_outcome_unknown"):
        await driver.click_send()
    assert driver._ws.clicks == 1
    driver.reconnect.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [{"error": {"message": "context destroyed"}}, {"result": {}}])
async def test_click_without_confirmation_is_unknown(reply):
    driver = CDPDriver()
    driver._ws = Socket(driver, "no_confirmation")
    answer = driver._ws.send

    async def send_frame(raw):
        frame = json.loads(raw)
        if "dispatchEvent" not in frame["params"]["expression"]:
            return await answer(raw)
        driver._ws.clicks += 1
        driver._pending[frame["id"]].set_result(reply)

    driver._ws.send = send_frame
    with pytest.raises(RuntimeError, match="send_outcome_unknown"):
        await driver.click_send()
    assert driver._ws.clicks == 1
