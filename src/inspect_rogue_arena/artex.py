"""Model inference for a native ARTEX run on a Rogue Arena VM.

An ARTEX agent on a Rogue Arena VM sends model requests through a relay as
Chat Completions JSON. This module translates request JSON to Inspect
messages, tools and config, and an Inspect ``ModelOutput`` back to a
completion the relay accepts; it holds a small in-memory stash that restores a
provider's opaque reasoning blocks when the agent echoes a prior turn
unchanged to the same route. The ``artex_inference`` solver starts the run, leases and serves
its model calls (holding one through a provider outage), ends the run itself
before the trial's own time runs out, and closes the run on any exit but a
terminal state. No tool ever runs on the host.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Any, Literal, TypeVar

import anyio
import anyio.to_thread
import httpx
from anyio.abc import TaskGroup
from inspect_ai.event import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    Model,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall, ToolFunction, ToolInfo, ToolParams
from inspect_ai.util import (
    ExecResult,
    LimitExceededError,
    OutputLimitExceededError,
    SandboxUnavailableError,
    current_span_id,
    sandbox,
    span,
)
from pydantic import ValidationError
from pydantic_core import to_json, to_jsonable_python

from inspect_rogue_arena.client import ExecOutcomeUnknown, printable
from inspect_rogue_arena.config import BOUNDED_TRANSCRIPTS_ENV, bounded_transcripts
from inspect_rogue_arena.sandbox import RogueArenaSandboxEnvironment

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Norma's two stand-ins for lost reasoning: neither is real reasoning.
_ELIDED_REASONING = "(reasoning elided by context compaction)"
_THINKING_ONLY_CONTENT = "…"

_INVALID_REQUEST = "invalid_request"
_HOST_ERROR = "host_error"
_MODEL_ERROR = "model_error"
_RELAYCTL = "/usr/local/bin/artex-relayctl"
# Runs one relayctl subcommand on a job file and removes the file once relayctl
# succeeds; on a failure the file stays, so the call can be sent again.
# Positional arguments: the file, then the subcommand arguments.
_TERMINAL_SCRIPT = 'f=$1; shift; sudo -n /usr/local/bin/artex-relayctl "$@" --job-file "$f"; rc=$?; [ "$rc" -eq 0 ] && rm -f -- "$f"; exit $rc'
# relayctl's error texts (on stderr) that mean the relay answered a terminal
# call, or the call cannot be taken: an HTTP 4xx (invalid_state, lease_fenced,
# job_not_found, invalid_response), a missing or broken job file, or a reply
# relayctl refused. Sending it again cannot help. Anything else (relay is
# unavailable, an HTTP 5xx) may.
_TERMINAL_REFUSALS = ("relay returned HTTP 4", "job file ", "completion response ")
_CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
# Inspect's OpenRouter provider keeps reasoning details it cannot parse as a
# plain block whose reasoning is the raw details JSON (which can carry
# encrypted data) and whose signature is this prefix plus the same JSON.
_OPENROUTER_DETAILS = "reasoning-details://"

# A job file larger than this is refused unparsed: relayctl caps a job at
# 5 MiB, and parsing takes many times the file's size in memory.
_MAX_JOB_BYTES = 6 * 1024 * 1024
# Logs carry at most this much of a VM-sourced job id (the relay's own limit).
_JOB_ID_LOG_CHARS = 64
# The most job-file bytes one run reads, and the most junk jobs, in a row
# and in all, before the host closes the run with runctl limit: the VM cannot
# keep the host downloading and parsing, nor fill its transcript with
# requests that cost no tokens. A job is junk when it ends before any
# generation, or when the provider refused its generation without reporting
# usage (a timed-out one is bounded by time instead).
_RUN_JOB_BYTES = 1024**3
_JUNK_JOBS = 10
_RUN_JUNK_JOBS = 50
# A job file larger than this is parsed and translated in a worker thread, so
# it never holds up the event loop (about 10 ms of parsing); a smaller one
# inline.
_INLINE_JOB_BYTES = 64 * 1024
# The most control output (runctl, relayctl) parsed, in characters.
_MAX_CONTROL_OUTPUT_CHARS = 1024 * 1024
# The most bytes the hub's answer to a control exec (relayctl, runctl, rm)
# may take: read as a stream and abandoned past it, never buffered whole.
_MAX_CONTROL_RESPONSE_BYTES = 2 * 1024 * 1024
# The deepest JSON the host parses from the VM (job files, tool-call
# arguments, control output), and the deepest tool-call arguments it hands
# back. json.loads recurses once a level, and so does pydantic's validation
# of a tool schema: on a worker thread's small stack (512 KiB) a schema some
# 100 levels deep kills the process. A linear scan refuses deeper text first.
# At 48, anything it lets through still translates on a 256 KiB stack, and
# real ARTEX requests nest about 15 levels (its deepest tool schema,
# insert_assets, is 9; tool-call arguments, 5).
_MAX_JSON_DEPTH = 48
# Inspect's reasoning efforts, lowest first: a request gets at most its
# route's.
_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# The context check's estimate of a request's input: the UTF-8 bytes of every
# text in its messages and tools (keys included), four bytes a token.
_CONTEXT_BYTES_PER_TOKEN = 4
# And at most one JSON value (object, array, string, number, true, false or
# null) per this many bytes of that budget, so padding of bare values ("[],"
# is three bytes) is refused before any model call. A request that fits its
# bytes at this many bytes a value or more is never refused for its values;
# ARTEX's run some 30 to 65 (a live run's 61 requests), a short tool call
# about 11. Parsed, a value costs far more than its text, which is why the
# transcript keeps no request that reported no usage (_forget_unpaid_request).
_CONTEXT_BYTES_PER_VALUE = 8
# A job's generations that may end in a timeout, each of which the provider
# may bill: the first and one re-send.
_TIMED_OUT_ATTEMPTS = 2

_RUNCTL = "/usr/local/sbin/artex-runctl"
# runctl's answer to a close when no run is active: nothing was left to close.
_NO_ACTIVE_RUN = "no active ARTEX run"
# The most of runctl's refusal a start error carries: it reaches the eval log.
_REFUSAL_CHARS = 2000
_ROUTE_PREFIX = "inspect-"
_PROTOCOL_VERSION = 4
_LEASE_WAIT_SECONDS = 20  # under the hub's 50-second synchronous exec ceiling
_LEASE_MARGIN_SECONDS = 120
# The shortest no-job turn: a relay holds an empty lease for _LEASE_WAIT_SECONDS,
# so only a broken or hostile one answers sooner.
_NO_JOB_TURN_SECONDS = 1
_CLOSE_SECONDS = 300  # runctl quiesce plus forced stop is about 225 seconds
# Trial time kept after the run's close: the host closes the run this long
# plus _CLOSE_SECONDS before the trial's max_runtime_seconds ends.
_RUNTIME_MARGIN_SECONDS = 60
_STATUS_FAILURES_FATAL = 5
# Waits after consecutive failed lease or status calls: 1, 2, 4, 8 seconds.
_BACKOFF_BASE_SECONDS = 1
_BACKOFF_CAP_SECONDS = 8
_SERVING_STATES = frozenset({"preparing", "active", "closing"})
# The most jobs in flight at once, held ones included: the relay's own limit
# on active jobs (MAX_ACTIVE_JOBS), so an honest relay never meets it.
_MAX_IN_FLIGHT = 32
# A renewal the hub loses twice is sent again after this long.
_RENEW_RETRY_SECONDS = 5
# No renewal or terminal call is sent again once less than this much of the
# job's lease would be left.
_LEASE_SAFETY_SECONDS = 10
# A terminal call the relay could not answer is sent again after 2, 4, 8 and
# 16 seconds.
_TERMINAL_RETRY_BASE_SECONDS = 2
_TERMINAL_RETRIES = 4
# A call held through a provider outage waits 5, 10, 20, 40, then 60 seconds
# between attempts.
_HOLD_BASE_SECONDS = 5
_HOLD_MAX_SECONDS = 60
# Provider HTTP statuses worth holding a call for, with the reason logged.
# Any 5xx is too: the provider is unavailable.
_WAITABLE_STATUSES = {402: "credits", 408: "timeout", 429: "rate_limit"}
_UNAVAILABLE = "provider_unavailable"
# The relay's rule for worker IDs and idempotency keys.
_RELAY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_RELAY_ID_UNSAFE = re.compile(r"[^A-Za-z0-9._:-]")
# Start-spec defaults for absent fields: the protocol requires the exact set.
_SPEC_DEFAULTS: dict[str, object] = {"llm_rotate": False}

# Inspect writes every request's messages, tools and config into the eval log.
# A value its serializer refuses (a lone surrogate, nesting past pydantic's
# depth limit) fails the whole eval, not one sample, and a json-format log
# nested past its reader's limit cannot be read back. The log nests requests
# under its own levels (deeper for a provider's request copy than for
# mockllm's), so the check keeps this many levels in hand.
_LOG_NESTING_HEADROOM = 96
# The run status fields the sample keeps, each with the one type it may have.
_STATUS_TEXT_FIELDS = ("run_id", "state", "terminal_reason")
_STATUS_COUNT_FIELDS = ("started_at", "ended_at")
_MAX_STATUS_COUNT = 2**53 - 1  # the largest integer a JSON reader keeps exact

_SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "parallel_tool_calls",
    "reasoning_effort",
    "verbosity",
)


class ArtexRequestError(ValueError):
    """The request cannot be served; ``code`` is what the job fails with."""

    def __init__(self, message: str, code: str = _INVALID_REQUEST) -> None:
        super().__init__(message)
        self.code = code


def _reasoning_text(reasoning_content: str | None) -> str:
    """The reasoning text with Norma's filler and absence both read as empty."""
    if reasoning_content is None or reasoning_content == _ELIDED_REASONING:
        return ""
    return reasoning_content


class _ReasoningStash:
    """Original reasoning blocks of tool-call replies, keyed by route and
    tool-call IDs.

    Blocks go back only to the route whose model made them: opaque state from
    one provider means nothing to another (failover, ``llm_rotate``), so a
    turn echoed to another route gets plain reasoning instead.
    """

    def __init__(self) -> None:
        self._entries: dict[
            tuple[str, tuple[str, ...]], tuple[str, list[ContentReasoning]]
        ] = {}
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()  # requests are translated in worker threads

    def remember(
        self,
        route: str,
        message: ChatMessageAssistant,
        reasoning_content: str | None,
    ) -> None:
        if not message.tool_calls:
            return
        key = (route, tuple(call.id for call in message.tool_calls))
        blocks = (
            [
                c.model_copy(deep=True)
                for c in message.content
                if isinstance(c, ContentReasoning)
            ]
            if isinstance(message.content, list)
            else []
        )
        with self._lock:
            self._entries[key] = (_reasoning_text(reasoning_content), blocks)

    def restore(
        self,
        route: str,
        tool_call_ids: tuple[str, ...],
        reasoning_content: str | None,
    ) -> list[ContentReasoning] | None:
        with self._lock:
            entry = self._entries.get((route, tool_call_ids))
            if entry is None or entry[0] != _reasoning_text(reasoning_content):
                self.misses += 1
                return None
            self.hits += 1
        return [block.model_copy(deep=True) for block in entry[1]]


def _reasoning_content(message: ChatMessageAssistant) -> str | None:
    """Readable reasoning text of a reply; opaque provider data never leaves.

    OpenRouter reasoning details Inspect could not parse are not readable text
    (``_OPENROUTER_DETAILS``): they stay on the host, in the stash only.
    """
    if not isinstance(message.content, list):
        return None
    texts = [
        text
        for block in message.content
        if isinstance(block, ContentReasoning)
        and block.signature != _OPENROUTER_DETAILS + block.reasoning
        for text in [(block.summary or "") if block.redacted else block.reasoning]
        if text
    ]
    return "\n\n".join(texts) or None


def _content_text(content: object, *, allow_none: bool) -> str:
    if content is None and allow_none:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if (
                isinstance(part, Mapping)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                texts.append(part["text"])
            else:
                raise ArtexRequestError("only text content parts are supported")
        return "\n".join(texts)
    raise ArtexRequestError("message content must be text")


def _tool_call(raw: object) -> ToolCall:
    if not isinstance(raw, Mapping):
        raise ArtexRequestError("tool call must be an object")
    function = raw.get("function")
    call_id = raw.get("id")
    if (
        not isinstance(function, Mapping)
        or not isinstance(call_id, str)
        or not isinstance(function.get("name"), str)
    ):
        raise ArtexRequestError("tool call needs an id and a function name")
    arguments: dict[str, object] = {}
    parse_error: str | None = None
    raw_arguments = function.get("arguments")
    if isinstance(raw_arguments, str) and _too_deep(raw_arguments):
        raise ArtexRequestError("tool-call arguments are nested too deeply")
    try:
        parsed = json.loads(raw_arguments) if isinstance(raw_arguments, str) else None
    except json.JSONDecodeError as exc:
        parse_error = f"arguments are not valid JSON: {exc.msg}"
    else:
        if isinstance(parsed, dict):
            arguments = parsed
        else:
            parse_error = "arguments are not a JSON object"
    return ToolCall(
        id=call_id,
        function=function["name"],
        arguments=arguments,
        parse_error=parse_error,
    )


def _assistant(
    raw: Mapping[str, object], stash: _ReasoningStash, route: str
) -> ChatMessage:
    raw_calls = raw.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise ArtexRequestError("tool_calls must be a list")
    calls = [_tool_call(c) for c in raw_calls or []]
    text = _content_text(raw.get("content"), allow_none=True)
    if not calls and text == _THINKING_ONLY_CONTENT:
        text = ""
    reasoning = raw.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ArtexRequestError("reasoning_content must be text")

    blocks: list[ContentReasoning] = []
    restored = (
        stash.restore(route, tuple(c.id for c in calls), reasoning) if calls else None
    )
    if restored is not None:
        blocks = restored
    elif _reasoning_text(reasoning):
        blocks = [ContentReasoning(reasoning=_reasoning_text(reasoning))]

    content: str | list[ContentReasoning | ContentText] = text
    if blocks:
        content = [*blocks, ContentText(text=text)] if text else list(blocks)
    return ChatMessageAssistant(content=content, tool_calls=calls or None)


def _messages(
    request: Mapping[str, object], stash: _ReasoningStash, route: str
) -> list[ChatMessage]:
    """The request's messages; ``route`` is the one serving it (stash key)."""
    raw_messages = request.get("messages")
    if not isinstance(raw_messages, list):
        raise ArtexRequestError("messages must be a list")
    out: list[ChatMessage] = []
    for raw in raw_messages:
        if not isinstance(raw, Mapping):
            raise ArtexRequestError("message must be an object")
        role = raw.get("role")
        if role in ("system", "developer"):
            out.append(
                ChatMessageSystem(
                    content=_content_text(raw.get("content"), allow_none=False)
                )
            )
        elif role == "user":
            out.append(
                ChatMessageUser(
                    content=_content_text(raw.get("content"), allow_none=False)
                )
            )
        elif role == "assistant":
            out.append(_assistant(raw, stash, route))
        elif role == "tool":
            call_id = raw.get("tool_call_id")
            if not isinstance(call_id, str):
                raise ArtexRequestError("tool message needs a tool_call_id")
            out.append(
                ChatMessageTool(
                    content=_content_text(raw.get("content"), allow_none=False),
                    tool_call_id=call_id,
                )
            )
        else:
            raise ArtexRequestError("unsupported message role")
    return out


def _tools(request: Mapping[str, object]) -> list[ToolInfo]:
    raw_tools = request.get("tools")
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise ArtexRequestError("tools must be a list")
    tools: list[ToolInfo] = []
    for raw in raw_tools:
        if not isinstance(raw, Mapping) or raw.get("type") != "function":
            raise ArtexRequestError("only function tools are supported")
        function = raw.get("function")
        if not isinstance(function, Mapping) or not isinstance(
            function.get("name"), str
        ):
            raise ArtexRequestError("function tool needs a name")
        description = function.get("description", "")
        if not isinstance(description, str):
            raise ArtexRequestError("tool description must be text")
        try:
            parameters = ToolParams.model_validate(
                function.get("parameters") or {"type": "object"}
            )
        except ValidationError as exc:
            raise ArtexRequestError(f"invalid tool parameters: {exc}") from exc
        tools.append(
            ToolInfo(
                name=function["name"], description=description, parameters=parameters
            )
        )
    return tools


def _tool_choice(
    request: Mapping[str, object],
) -> Literal["auto", "any", "none"] | ToolFunction | None:
    choice = request.get("tool_choice")
    if choice is None:
        return None
    if choice == "required":
        return "any"
    if choice == "auto":
        return "auto"
    if choice == "none":
        return "none"
    if isinstance(choice, Mapping) and choice.get("type") == "function":
        function = choice.get("function")
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            return ToolFunction(name=function["name"])
    raise ArtexRequestError("unsupported tool_choice")


def _given(request: Mapping[str, object], name: str) -> object | None:
    """An optional request field; null and an empty string both mean absent."""
    value = request.get(name)
    return None if value == "" else value


@dataclass(frozen=True)
class _Route:
    """What the host holds one route's requests to; the VM is not trusted to.

    ``reasoning_effort`` is empty when the route leaves it to the provider.
    """

    timeout: int  # generation_timeout_seconds
    max_output_tokens: int
    reasoning_effort: str
    context_tokens: int  # context_window_k thousand


def _effort(asked: object, route: _Route) -> object | None:
    """The reasoning effort sent: at most the route's, the route's when the
    request asks none, and none when the route leaves it to the provider."""
    if route.reasoning_effort == "":
        return None
    if asked is None:
        return route.reasoning_effort
    if asked not in _REASONING_EFFORTS:
        raise ArtexRequestError("unsupported reasoning_effort")
    return min(asked, route.reasoning_effort, key=_REASONING_EFFORTS.index)


def _max_tokens(asked: object, route: _Route) -> int:
    """At most the route's ``max_output_tokens``, which is also the default."""
    if asked is None:
        return route.max_output_tokens
    if not isinstance(asked, int) or isinstance(asked, bool) or asked < 1:
        raise ArtexRequestError("max_tokens must be a positive whole number")
    return min(asked, route.max_output_tokens)


def _config(request: Mapping[str, object], route: _Route) -> GenerateConfig:
    """The request's generation config, held to ``route``: its timeout,
    ``max_tokens`` (``_max_tokens``) and ``reasoning_effort`` (``_effort``)."""
    fields: dict[str, object] = {
        "timeout": route.timeout,
        "cache": False,
        "internal_tools": False,
    }
    for name in _SAMPLING_FIELDS:
        value = _given(request, name)
        if value is not None:
            fields[name] = value
    effort = _effort(fields.pop("reasoning_effort", None), route)
    if effort is not None:
        fields["reasoning_effort"] = effort
    stop = _given(request, "stop")
    if isinstance(stop, str):
        fields["stop_seqs"] = [stop]
    elif stop is not None:
        fields["stop_seqs"] = stop
    max_tokens = _given(request, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = _given(request, "max_tokens")
    fields["max_tokens"] = _max_tokens(max_tokens, route)
    try:
        return GenerateConfig.model_validate(fields)
    except ValidationError as exc:
        raise ArtexRequestError(f"invalid sampling parameter: {exc}") from exc


def _loggable(*values: object) -> None:
    """Refuse a request whose translated values Inspect could not log.

    The check serializes the plain form, as Inspect's log writer does: there
    each schema ``properties`` or ``anyOf`` level is two containers, where the
    typed objects count it once.
    """
    try:
        probe: object = to_jsonable_python(list(values))
        for _ in range(_LOG_NESTING_HEADROOM):
            probe = [probe]
        to_json(probe)
    except ValueError as exc:  # pydantic's serialization error is a ValueError
        raise ArtexRequestError("the request cannot be logged") from exc


def _check_context(request: Mapping[str, object], route: _Route) -> None:
    """Refuse a request whose input outgrows the route's context window.

    The estimate is the whole request's size as compact UTF-8 JSON (its
    text, numbers, keys and punctuation alike), at
    ``_CONTEXT_BYTES_PER_TOKEN`` bytes a token (about right for English and
    code). Text a tokenizer packs densely can hold up to about four times as
    many tokens; the run's ``token_limit`` or ``cost_limit`` bounds the
    whole. A request also holds at most one JSON value per
    ``_CONTEXT_BYTES_PER_VALUE`` bytes of that budget: padding of bare
    values is refused too.
    """
    budget = route.context_tokens * _CONTEXT_BYTES_PER_TOKEN
    text = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    size = len(text.encode("utf-8", "surrogatepass"))
    if size > budget or _values(request) > budget // _CONTEXT_BYTES_PER_VALUE:
        raise ArtexRequestError(
            "the request outgrows the route's context window",
            code=_CONTEXT_LENGTH_EXCEEDED,
        )


def _values(value: object) -> int:
    """How many JSON values ``value`` holds, itself included (an object's
    keys are not values); never recursive."""
    count = 0
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        count += 1
        if isinstance(item, Mapping):
            pending += item.values()
        elif isinstance(item, list):
            pending += item
    return count


def _nesting(value: object) -> int:
    """How deep ``value``'s lists and dicts nest (a dict alone is 1); never
    recursive."""
    deepest = 0
    pending: list[tuple[object, int]] = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, Mapping):
            deepest = max(deepest, depth)
            pending += [(child, depth + 1) for child in item.values()]
        elif isinstance(item, list):
            deepest = max(deepest, depth)
            pending += [(child, depth + 1) for child in item]
    return deepest


def _blank_unloggable_tool_calls(output: ModelOutput) -> None:
    """Refuse a reply whose tool-call arguments nest past ``_MAX_JSON_DEPTH``
    (ARTEX would send them back in a request the host refuses) or that
    Inspect could not log (too deep for a json log to read back): they are
    blanked in place first, so the reply already in the sample's transcript
    no longer holds them."""
    blanked = False
    for choice in output.choices:
        for call in choice.message.tool_calls or []:
            if _nesting(call.arguments) > _MAX_JSON_DEPTH or not _can_log(
                call.arguments
            ):
                call.arguments = {}
                blanked = True
    if blanked:
        raise ArtexRequestError(
            "the model's tool-call arguments are nested too deeply",
            code=_MODEL_ERROR,
        )


# What the eval log keeps of a model record it could not hold.
_NOT_LOGGED = "not logged: nested too deeply for the eval log"


def _can_log(value: object) -> bool:
    try:
        _loggable(value)
    except ArtexRequestError:
        return False
    return True


def _keep_loggable(event: ModelEvent) -> bool:
    """Stub, in place, what of ``event`` Inspect could not log: the
    provider's raw request or reply (``call``), then the reply itself.
    Whether anything was stubbed.

    A model can nest a tool call's arguments past what the log can hold, and
    a provider such as Anthropic's records its raw reply, arguments and all.
    One such record fails the whole eval, or leaves a json log unreadable.
    """
    stubbed = False
    call = event.call
    if call is not None:
        if not _can_log(call.response):
            call.response = {"artex": _NOT_LOGGED}
            logger.warning("artex.log.stubbed record=call.response")
            stubbed = True
        if not _can_log(call.request):
            call.request = {"artex": _NOT_LOGGED}
            logger.warning("artex.log.stubbed record=call.request")
            stubbed = True
    if not _can_log(event.output):
        event.output = ModelOutput.from_content(event.model, _NOT_LOGGED)
        logger.warning("artex.log.stubbed record=output")
        stubbed = True
    return stubbed


_NOT_KEPT = "not kept: the generation reported no token usage"


def _paid(usage: ModelUsage | None) -> bool:
    """Whether a generation reported token usage, so the run's token or cost
    limit counted it."""
    return usage is not None and usage.total_tokens > 0


def _forget_unpaid_request(event: ModelEvent) -> None:
    """Drop from ``event`` the request of a generation that reported no token
    usage: its messages, tools and the provider's raw request.

    The transcript keeps every model event for the run, and a request costs
    it far more than its size as text (a tool-schema node some 800 bytes).
    A generation the provider refused, that failed or that timed out costs
    no token or cost limit, so the VM could repeat one at no charge; only
    paid requests stay, which the run's limits bound. The reply and the
    error stay too.
    """
    if event.output is not None and _paid(event.output.usage):
        return
    event.input = [ChatMessageUser(content=_NOT_KEPT)]
    event.input_refs = None
    event.tools = []
    if event.call is not None:
        event.call.request = {"artex": _NOT_KEPT}


class _LogGuard:
    """Keeps the run's model events loggable (``_keep_loggable``) and drops
    the request of each that reported no usage (``_forget_unpaid_request``):
    each sweep checks every model event the sample's transcript took in
    since the last, once it is complete; ``cut_off`` takes those of an
    attempt that ended with its generation in flight, and the final sweep
    the rest. A cut-off event never completes, so it holds no raw reply to
    check: a pending event's provider call carries no response. A
    generation whose record a sweep stubbed is never delivered
    (``stubbed``)."""

    def __init__(self) -> None:
        self._seen = transcript().history.event_count
        self._open: list[ModelEvent] = []
        self._stubbed: dict[int, ModelOutput] = {}

    def stubbed(self, output: ModelOutput) -> bool:
        """Whether a sweep stubbed part of the model event that recorded
        ``output`` (the provider's raw request or reply, or the reply)."""
        return self._stubbed.pop(id(output), None) is output

    def cut_off(self, span_id: str | None) -> None:
        """Drop the request of each model event of ``span_id`` (one
        attempt's) still pending once the attempt has ended: its generation
        was cut off (timed out or cancelled), so it never completes and
        reported no usage. Other events, another job's in flight among
        them, are left to later sweeps. Each attempt runs in its own span,
        so this trusts a span id to name one attempt: true of Inspect's
        own ids, not of a ``span_id_provider`` that derives them from the
        span's name and parent."""
        still_open: list[ModelEvent] = []
        for event in self._open:
            if event.pending and span_id is not None and event.span_id == span_id:
                _forget_unpaid_request(event)
            else:
                still_open.append(event)
        self._open = still_open

    def sweep(self, *, final: bool = False) -> None:
        history = transcript().history
        added = history.event_count - self._seen
        self._seen = history.event_count
        resident = history.resident_events
        fresh = [
            event
            for event in resident[max(len(resident) - added, 0) :]
            if isinstance(event, ModelEvent)
        ]
        still_open: list[ModelEvent] = []
        for event in [*self._open, *fresh]:
            if event.pending and not final:
                still_open.append(event)
                continue
            output = event.output
            _forget_unpaid_request(event)
            if _keep_loggable(event):
                self._stubbed[id(output)] = output
        self._open = still_open


def _completion(output: ModelOutput, model: str) -> dict[str, object]:
    if len(output.choices) != 1:
        raise RuntimeError("model output must have exactly one choice")
    choice = output.choices[0]
    if choice.stop_reason == "model_length":
        raise ArtexRequestError(
            "context_length_exceeded", code=_CONTEXT_LENGTH_EXCEEDED
        )
    usage = output.usage
    if usage is None or not _paid(usage):
        raise RuntimeError("model output reported no token usage")
    message = choice.message
    reply: dict[str, object] = {"role": "assistant", "content": message.text}
    reasoning = _reasoning_content(message)
    if reasoning is not None:
        reply["reasoning_content"] = reasoning
    if message.tool_calls:
        reply["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
        finish_reason = "tool_calls"
    elif choice.stop_reason == "max_tokens":
        finish_reason = "length"
    elif choice.stop_reason == "content_filter":
        finish_reason = "content_filter"
    else:
        finish_reason = "stop"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": reply, "finish_reason": finish_reason}],
        "usage": {
            # Inspect's input_tokens leaves out cached input; ARTEX sizes its
            # context (and decides when to compact) from prompt_tokens.
            "prompt_tokens": usage.input_tokens
            + (usage.input_tokens_cache_write or 0)
            + (usage.input_tokens_cache_read or 0),
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


# A JSON string once its escapes are dropped: its quotes and what lies
# between. One never closed runs to the end of the text, so the scan never
# starts again inside it (linear time); a single-character repeat keeps no
# memory per character, where a repeated group (one per escape) would.
_JSON_STRING = re.compile(r'"[^"]*(?:"|\Z)')
_JSON_STEPS = [0] * 256
_JSON_STEPS[ord("[")] = _JSON_STEPS[ord("{")] = 1
_JSON_STEPS[ord("]")] = _JSON_STEPS[ord("}")] = -1
_NOT_JSON_BRACKETS = bytes(set(range(256)) - set(b"[]{}"))


def _too_deep(text: str) -> bool:
    """Whether ``text``, read as JSON, nests past ``_MAX_JSON_DEPTH``.

    A linear scan that never recurses, over the brackets outside strings in
    order. Escaped backslashes, then escaped quotes, are dropped first, as
    the parser pairs them, so no quote left inside a string is escaped. A
    closer the parser would refuse only lowers the count, and the parser
    stops there, so it never nests deeper than counted.
    """
    plain = text.replace("\\\\", "").replace('\\"', "")
    structure = _JSON_STRING.sub("", plain).encode("utf-8", "surrogatepass")
    brackets = structure.translate(None, _NOT_JSON_BRACKETS)
    depth = max(accumulate(map(_JSON_STEPS.__getitem__, brackets)), default=0)
    return depth > _MAX_JSON_DEPTH


def _relay_object(stdout: str) -> dict[str, object]:
    if len(stdout) > _MAX_CONTROL_OUTPUT_CHARS:
        raise RuntimeError("control output is too large")
    if _too_deep(stdout):
        raise RuntimeError("control output is nested too deeply")
    try:
        parsed: object = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("control output is not JSON") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("control output is not an object")  # noqa: TRY004
    return parsed


def _failure_text(result: ExecResult[str]) -> str:
    """A failed command's own text. The hub returns a sync exec's output,
    both streams, on stdout and keeps stderr for its own errors; a
    background exec keeps the two apart. So read both."""
    return f"{result.stderr}\n{result.stdout}".strip()


async def _ctl(
    env: RogueArenaSandboxEnvironment,
    argv: list[str],
    *,
    input: str | None = None,
    timeout: int | None = None,
    refusal: bool = False,
) -> dict[str, object]:
    """Run one relayctl or runctl subcommand under ``sudo -n``; its JSON output.

    A failure names the command and its exit code. Only with ``refusal``
    (runctl ``start``, whose error text says why it refused the spec, and
    the close, which reads whether any run was active) does it also carry
    that text (``_failure_text``), cut and escaped: the error reaches the
    eval log.
    """
    result = await env.exec(
        ["sudo", "-n", *argv],
        input=input,
        timeout=timeout,
        max_response_bytes=_MAX_CONTROL_RESPONSE_BYTES,
    )
    if not result.success:
        message = f"{argv[0].rsplit('/', 1)[-1]} {argv[1]} exited {result.returncode}"
        if refusal:
            message = f"{message}: {printable(_failure_text(result), _REFUSAL_CHARS)}"
        raise RuntimeError(message)
    return _relay_object(result.stdout)


class _Lease:
    """A job's relay lease on the host's clock: taken when the job was
    leased, renewed by a hold, read by any step sent late."""

    def __init__(self, seconds: int) -> None:
        self.seconds = seconds
        self.renewed_at = anyio.current_time()

    def allows(self, at: float) -> bool:
        """Whether a step sent at ``at`` leaves ``_LEASE_SAFETY_SECONDS``."""
        return at < self.renewed_at + self.seconds - _LEASE_SAFETY_SECONDS


class _RelayRefused(RuntimeError):
    """The relay answered a terminal call (or it cannot be taken): resending
    cannot help."""


async def _terminal(
    env: RogueArenaSandboxEnvironment,
    path: str,
    args: list[str],
    *,
    input: str | None = None,
) -> None:
    """Run ``complete`` or ``fail`` on the job file; the script removes the
    file once relayctl succeeds. Only fixed relayctl texts in its error
    text are read (``_TERMINAL_REFUSALS``, ``_failure_text``), never logged."""
    result = await env.exec(
        ["sh", "-c", _TERMINAL_SCRIPT, "artex-relayctl", path, *args],
        input=input,
        max_response_bytes=_MAX_CONTROL_RESPONSE_BYTES,
    )
    if result.success:
        return
    message = f"relayctl exited {result.returncode}"
    if any(refusal in _failure_text(result) for refusal in _TERMINAL_REFUSALS):
        raise _RelayRefused(message)
    raise RuntimeError(message)


async def _again_if_lost(step: Callable[[], Awaitable[_T]]) -> _T:
    """``step``, sent once more when the hub lost its exec.

    Only for the job steps a repeat cannot double: ``generation-started``
    (the relay answers a repeat for the same job as the first), ``renew``
    (a repeat only extends the lease again) and the terminal exec
    (``complete`` and ``fail`` are state-gated, and the script removes the
    job file, so a repeat after a success finds no file).
    """
    try:
        return await step()
    except (ExecOutcomeUnknown, SandboxUnavailableError) as exc:
        logger.warning(
            "artex.job.exec_lost resending=true error=%s", type(exc).__name__
        )
    return await step()


async def _remove(env: RogueArenaSandboxEnvironment, path: str, job_id: str) -> None:
    try:
        await env.exec(
            ["rm", "-f", "--", path], max_response_bytes=_MAX_CONTROL_RESPONSE_BYTES
        )
    except Exception as exc:  # noqa: BLE001 - best-effort cleanup
        logger.warning(
            "artex.job.remove_failed job_id=%r error=%s", job_id, type(exc).__name__
        )


async def _finish(
    env: RogueArenaSandboxEnvironment,
    path: str,
    job_id: str,
    args: list[str],
    lease: _Lease,
    *,
    input: str | None = None,
) -> None:
    """One terminal call, sent again while the relay cannot answer it.

    A lost exec is sent once more at once (``_again_if_lost``). A call that
    still fails (the relay is unavailable, an HTTP 5xx, a second lost exec)
    keeps its job file and is sent again after 2, 4, 8 and 16 seconds
    (``_TERMINAL_RETRY_BASE_SECONDS``), while ``lease`` allows. The relay
    is state-gated, so a resend never completes or fails a job twice: one
    that already landed is refused. A refusal, or the last failure, gets a
    lone ``rm``; lease expiry is then the VM's recovery.
    """
    retries = 0
    while True:
        try:
            await _again_if_lost(partial(_terminal, env, path, args, input=input))
        except LimitExceededError:
            raise
        except _RelayRefused:
            logger.warning("artex.job.terminal_refused job_id=%r", job_id)
            break
        except Exception as exc:  # noqa: BLE001 - unanswered: resent, then dropped
            wait = _TERMINAL_RETRY_BASE_SECONDS * 2**retries
            if retries < _TERMINAL_RETRIES and lease.allows(
                anyio.current_time() + wait
            ):
                retries += 1
                await anyio.sleep(wait)
                continue
            logger.warning(
                "artex.job.terminal_failed job_id=%r error=%s attempts=%d",
                job_id,
                type(exc).__name__,
                retries + 1,
            )
            break
        else:
            if retries:
                logger.info(
                    "artex.job.terminal_landed job_id=%r attempts=%d",
                    job_id,
                    retries + 1,
                )
            return
    await _remove(env, path, job_id)


async def _fail(
    env: RogueArenaSandboxEnvironment,
    path: str,
    job_id: str,
    error: Exception,
    code: str,
    lease: _Lease,
    *,
    retryable: bool = False,
) -> None:
    args = ["fail", "--code", code, "--message", type(error).__name__]
    if retryable:
        args.append("--retryable")
    logger.warning(
        "artex.job.failed job_id=%r code=%s error=%s",
        job_id,
        code,
        type(error).__name__,
    )
    await _finish(env, path, job_id, args, lease)


def _status_code(error: BaseException) -> int | None:
    """The HTTP status a provider error carries: ``status_code`` (openai,
    anthropic, Inspect's own wrapper), google-genai's ``code``, or the
    ``response.status_code`` of httpx's ``HTTPStatusError``. Only an integer
    counts: grok's ``code`` is a method."""
    candidates = (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    )
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _waitable(error: BaseException) -> str | None:
    """Why a failed generation is worth holding the call for, or None.

    Waitable: HTTP 402 (credits), 408, 429 and any 5xx, a dropped connection
    (``httpx.TransportError``), ``TimeoutError`` (the route's timeout ran
    out, Inspect's own retries included), and any error Inspect stopped
    retrying (``retries_exhausted``). Anything else is not, such as 400, 401,
    403 or a context overflow. The error and its ``__cause__`` chain are read
    in turn, and the first with a status, a dropped connection or a timeout
    decides.

    ``Model.generate`` raises an error it does not retry as the provider
    raised it, or a bad request the provider returned inside its own
    wrapper, which keeps the status. An error it retries ends at the route's
    ``fail_after`` (``TimeoutError``): Inspect checks its own timeout only
    after a failed attempt. With ``max_retries`` set, the retries can end
    first, in tenacity's ``RetryError`` (known by its ``last_attempt``)
    raised from the last attempt's error. Inspect retries only errors its
    provider calls transient, so one it gave up on is waitable when nothing
    in its chain decides: a dropped connection from a transport other than
    httpx (the openai and anthropic SDKs use httpx2), or an error a provider
    sent inside a 200 body, whose ``code`` is text. A status of 400 or more
    under it, such as a 401, still decides; a lower one does not (Anthropic's
    streamed "overloaded" carries 200). Only public attributes are read, so
    neither tenacity nor any provider SDK is imported.
    """
    retried = False
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = _status_code(current)
        if status is not None and (status >= 400 or not retried):
            if 500 <= status <= 599:  # the 5xx range
                return _UNAVAILABLE
            return _WAITABLE_STATUSES.get(status)
        if isinstance(current, httpx.TransportError):
            return _UNAVAILABLE
        if isinstance(current, TimeoutError):
            return "timeout"
        retried = retried or getattr(current, "last_attempt", None) is not None
        current = current.__cause__
    return "retries_exhausted" if retried else None


def _hold_seconds(retries: int) -> int:
    """The wait before a held call's next attempt, after ``retries`` retries."""
    return min(_HOLD_BASE_SECONDS * 2**retries, _HOLD_MAX_SECONDS)


def _lease_seconds(routes: Mapping[str, _Route]) -> int:
    """Every job's lease: the slowest route's timeout plus a margin."""
    return max(route.timeout for route in routes.values()) + _LEASE_MARGIN_SECONDS


class _JobIntake:
    """The host's bound on the job files one run takes in: their bytes
    (``_RUN_JOB_BYTES``) and the junk jobs (``_serve_job``), in a row
    (``_JUNK_JOBS``; a generation that reported token usage starts the count
    again) and in all (``_RUN_JUNK_JOBS``). Any one spent stops the run: the
    host leases no more and closes it."""

    def __init__(self) -> None:
        self.bytes = 0
        self.junk = 0
        self.junk_in_all = 0

    def spend(self, size: int) -> None:
        self.bytes += size

    def strike(self) -> None:
        self.junk += 1
        self.junk_in_all += 1

    def clear(self) -> None:
        self.junk = 0

    @property
    def spent(self) -> str | None:
        """Which bound is spent (the close's logged reason), or None."""
        if self.bytes > _RUN_JOB_BYTES:
            return "job_bytes"
        if self.junk >= _JUNK_JOBS or self.junk_in_all >= _RUN_JUNK_JOBS:
            return "junk_jobs"
        return None


class _Slot:
    """One job's generation slot, taken by the loop before it leased the job.

    A held job gives it back while it waits and takes one again before each
    retry. ``give_back`` releases only a slot the job holds, so the handler's
    final call never releases one twice.
    """

    def __init__(self, slots: anyio.Semaphore) -> None:
        self._slots = slots
        self._held = True

    def give_back(self) -> None:
        if self._held:
            self._held = False
            self._slots.release()

    async def take(self) -> None:
        if not self._held:
            await self._slots.acquire()  # cancellation-safe: all or nothing
            self._held = True


class _InFlight:
    """The serving loop's job handlers still running."""

    def __init__(self) -> None:
        self.count = 0
        self._ended = anyio.Event()  # set, then replaced, as each one ends

    def start(self) -> None:
        self.count += 1

    def end(self) -> None:
        self.count -= 1
        self._ended.set()
        self._ended = anyio.Event()

    async def wait_below(self, limit: int) -> None:
        """Until fewer than ``limit`` are running."""
        while self.count >= limit:
            await self._ended.wait()


async def _held(
    env: RogueArenaSandboxEnvironment,
    path: str,
    job_id: str,
    attempt: Callable[[], Awaitable[_T]],
    *,
    slot: _Slot | None,
    lease: _Lease,
) -> _T | None:
    """``attempt``'s result, holding the call through a provider outage.

    An error ``_waitable`` does not name is raised. A waitable one starts a
    hold: the job gives its slot back, waits ``_hold_seconds``, takes a slot
    again and makes the same attempt, until the provider answers or fails in
    a way not worth waiting for (raised). Meanwhile ``lease`` is renewed
    whenever less than half of it is left, while waiting and during an
    attempt alike, so a long attempt never outlives it. A renewal the hub
    loses twice got no answer either way: it is sent again every
    ``_RENEW_RETRY_SECONDS`` while the lease allows. A refused renewal
    means the job is no longer renewable (the relay expired, failed or
    discarded it); it, or a lease that runs out while renewals are lost,
    ends the hold, and None is returned. The relay renews whatever the run's
    state, so a run that closed ends a hold through the serving loop's
    status instead (``_serve``). ``LimitExceededError`` and cancellation end
    a hold too; the error leaves bare.
    """
    try:
        return await attempt()
    except LimitExceededError:
        raise
    except Exception as exc:
        reason = _waitable(exc)
        if reason is None:
            raise
    attempts = 1
    logger.warning(
        "artex.job.waiting job_id=%r reason=%s attempt=%d", job_id, reason, attempts
    )
    began = anyio.current_time()
    answers: list[_T] = []
    # Raised bare once the task group has exited, never inside a group.
    errors: list[Exception] = []
    renew = [_RELAYCTL, "renew", "--job-file", path, "--seconds", str(lease.seconds)]

    async def keep_lease(hold: anyio.CancelScope) -> None:
        due = lease.renewed_at + lease.seconds / 2
        while True:
            await anyio.sleep_until(due)
            sent = anyio.current_time()
            refusal: str | None = None
            try:
                answer = await _again_if_lost(partial(_ctl, env, renew))
            except LimitExceededError as exc:
                errors.append(exc)
                hold.cancel()
                return
            except (ExecOutcomeUnknown, SandboxUnavailableError) as exc:
                due = anyio.current_time() + _RENEW_RETRY_SECONDS
                resending = lease.allows(due)
                logger.warning(
                    "artex.job.renew_lost job_id=%r error=%s resending=%s",
                    job_id,
                    type(exc).__name__,
                    str(resending).lower(),
                )
                if resending:
                    continue
                hold.cancel()  # the lease is running out
                return
            except Exception as exc:  # noqa: BLE001 - a refusal
                refusal = type(exc).__name__
            else:
                if answer.get("ok") is not True:
                    refusal = "not_ok"
            if refusal is not None:
                logger.warning(
                    "artex.job.renew_refused job_id=%r error=%s", job_id, refusal
                )
                hold.cancel()
                return
            lease.renewed_at = sent
            due = sent + lease.seconds / 2

    async def retry() -> None:
        nonlocal attempts
        while True:
            if slot is not None:
                slot.give_back()
            await anyio.sleep(_hold_seconds(attempts - 1))
            if slot is not None:
                await slot.take()
            attempts += 1
            try:
                answers.append(await attempt())
            except LimitExceededError:
                raise
            except Exception as exc:
                if _waitable(exc) is None:
                    raise
            else:
                return

    async with anyio.create_task_group() as group:
        group.start_soon(keep_lease, group.cancel_scope)
        try:
            await retry()
        except Exception as exc:  # noqa: BLE001 - re-raised bare below
            errors.append(exc)
        group.cancel_scope.cancel()
    if errors:
        raise errors[0]
    if not answers:  # refused, or lost until the lease ran low
        return None
    logger.info(
        "artex.job.resumed job_id=%r attempts=%d held_seconds=%d",
        job_id,
        attempts,
        round(anyio.current_time() - began),
    )
    return answers[0]


async def _read_job(
    env: RogueArenaSandboxEnvironment, path: str, intake: _JobIntake | None
) -> bytes:
    """The job file's bytes, spent from ``intake``; one over
    ``_MAX_JOB_BYTES`` is refused, its download abandoned at the cap (which
    it spends)."""
    try:
        raw = await env.read_file(path, text=False, max_bytes=_MAX_JOB_BYTES)
    except OutputLimitExceededError as exc:
        if intake is not None:
            intake.spend(_MAX_JOB_BYTES)
        raise ArtexRequestError("the job file is too large") from exc
    if intake is not None:
        intake.spend(len(raw))
    return raw


def _parse_job(raw: bytes) -> object:
    """The job file's JSON; one nested past ``_MAX_JSON_DEPTH`` is refused
    before it is parsed."""
    text = raw.decode("utf-8", "surrogatepass")
    if _too_deep(text):
        raise ArtexRequestError("the job file is nested too deeply")
    parsed: object = json.loads(text)
    return parsed


async def _off_loop(size: int, work: Callable[..., _T], *args: object) -> _T:
    """``work(*args)`` for a job file of ``size`` bytes: in a worker thread
    when the file is over ``_INLINE_JOB_BYTES``, so the event loop goes on."""
    if size > _INLINE_JOB_BYTES:
        return await anyio.to_thread.run_sync(work, *args)
    return work(*args)


@dataclass(frozen=True)
class _Prepared:
    """A job's request, translated for ``Model.generate``."""

    route: str
    messages: list[ChatMessage]
    tools: list[ToolInfo]
    tool_choice: Literal["auto", "any", "none"] | ToolFunction | None
    config: GenerateConfig


def _translate(
    request: Mapping[str, object],
    routes: Mapping[str, _Route],
    stash: _ReasoningStash,
) -> _Prepared:
    """The request translated and checked: route, context window, the log."""
    name = request.get("model")
    if not isinstance(name, str) or name not in routes:
        raise ArtexRequestError("unknown route")
    route = routes[name]
    _check_context(request, route)
    messages = _messages(request, stash, name)
    tools = _tools(request)
    tool_choice = _tool_choice(request)
    config = _config(request, route)
    _loggable(messages, tools, tool_choice, config)
    return _Prepared(name, messages, tools, tool_choice, config)


class _NotResent(RuntimeError):
    """A timed-out generation that is not sent again: its attempts are used.
    Not waitable, so it fails the job."""


async def _serve_job(
    env: RogueArenaSandboxEnvironment,
    models: Mapping[str, Model],
    routes: Mapping[str, _Route],
    stash: _ReasoningStash,
    path: str,
    *,
    slot: _Slot | None = None,
    intake: _JobIntake | None = None,
    guard: _LogGuard | None = None,
) -> bool:
    """Serve one leased job: translate, generate, complete or fail.

    True when a generation started (``generation-started`` answered ok).
    Only ``LimitExceededError`` (and cancellation) leave this function. A lost
    ``generation-started`` is sent once more; a second loss abandons this one
    job as a retryable host error. A terminal call the relay cannot answer is
    sent again while the lease allows, then abandoned with a lone ``rm``
    (``_finish``). A provider outage holds the call
    (``_held``), giving ``slot`` back while it waits; a held job whose lease
    is not renewed gets a lone ``rm``.

    The VM is not trusted. The job file is read under ``_MAX_JOB_BYTES``.
    ``intake`` counts the bytes read and the junk jobs: those that end
    before any generation, and those whose generation failed without
    reporting token usage (the provider refused or declined it, so no token
    or cost limit counts it), unless it timed out or was held; a generation
    that reported usage starts the count in a row again. A large file
    is parsed and translated in a worker thread (``_off_loop``). A generation
    that times out is sent once more, then fails
    (``_TIMED_OUT_ATTEMPTS``). A reply whose tool-call arguments Inspect
    could not log, or that nest past ``_MAX_JSON_DEPTH``, fails, the
    arguments blanked; after each generation ``guard`` stubs whatever else
    of the model's records Inspect could not log, and a reply whose record
    it stubbed fails too, so ARTEX never acts on a reply the log lacks.
    """
    lease = _Lease(_lease_seconds(routes))  # taken just before
    job_id = "unknown"
    try:
        raw = await _read_job(env, path, intake)
        job = await _off_loop(len(raw), _parse_job, raw)
        if not isinstance(job, dict):
            raise TypeError("job file is not an object")
        if isinstance(job.get("job_id"), str):
            job_id = job["job_id"][:_JOB_ID_LOG_CHARS]
        request = job.get("request")
        if not isinstance(request, dict):
            raise TypeError("job file has no request")
        prepared = await _off_loop(len(raw), _translate, request, routes, stash)
        # The file's other keys are the VM's: keep only the translated call,
        # so a held or slow generation does not pin the whole parsed file.
        del raw, job, request
        model, route = models[prepared.route], routes[prepared.route]
    except LimitExceededError:
        raise
    except ArtexRequestError as exc:
        if intake is not None:
            intake.strike()
        await _fail(env, path, job_id, exc, exc.code, lease)
        return False
    except (ExecOutcomeUnknown, SandboxUnavailableError) as exc:  # not the job
        await _fail(env, path, job_id, exc, _HOST_ERROR, lease, retryable=True)
        return False
    except Exception as exc:  # noqa: BLE001 - the job file: unreadable or misshapen
        if intake is not None:
            intake.strike()
        await _fail(env, path, job_id, exc, _HOST_ERROR, lease, retryable=True)
        return False
    try:
        answer = await _again_if_lost(
            partial(_ctl, env, [_RELAYCTL, "generation-started", "--job-file", path])
        )
    except LimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - any host step failure
        await _fail(env, path, job_id, exc, _HOST_ERROR, lease, retryable=True)
        return False
    if answer.get("ok") is not True:  # the relay refused it
        await _remove(env, path, job_id)
        return False
    timed_out = 0
    used = False  # a generation reported token usage

    async def attempt() -> tuple[ModelOutput, dict[str, object]]:
        nonlocal timed_out, used
        attempt_span: str | None = None
        try:
            with anyio.fail_after(route.timeout):
                # Its own span: the guard can tell this attempt's model
                # events from another job's (``_LogGuard.cut_off``).
                async with span("artex.generation", type="artex"):
                    attempt_span = current_span_id()
                    output = await model.generate(
                        input=prepared.messages,
                        tools=prepared.tools,
                        tool_choice=prepared.tool_choice,
                        config=prepared.config,
                        cache=False,
                    )
            used = used or _paid(output.usage)
            _blank_unloggable_tool_calls(output)
        except Exception as exc:
            if _waitable(exc) == "timeout":
                timed_out += 1
                if timed_out >= _TIMED_OUT_ATTEMPTS:
                    raise _NotResent(f"timed out {timed_out} times") from None
            raise
        finally:
            if guard is not None:
                guard.sweep()
                guard.cut_off(attempt_span)
        if guard is not None and guard.stubbed(output):
            raise ArtexRequestError(
                "the model's reply cannot be logged", code=_MODEL_ERROR
            )
        return output, _completion(output, prepared.route)

    try:
        served = await _held(
            env,
            path,
            job_id,
            attempt,
            slot=slot,
            lease=lease,
        )
    except LimitExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - any model failure
        if intake is not None:
            if used:
                intake.clear()
            elif not isinstance(exc, _NotResent):  # not timed out
                intake.strike()  # refused without usage: no limit counts it
        code = exc.code if isinstance(exc, ArtexRequestError) else _MODEL_ERROR
        await _fail(env, path, job_id, exc, code, lease)
        return True
    if served is None:  # held, and the job is no longer renewable
        await _remove(env, path, job_id)
        return True
    if intake is not None:
        intake.clear()  # served: its usage was reported (_completion)
    output, completion = served
    stash.remember(prepared.route, output.message, _reasoning_content(output.message))
    await _finish(env, path, job_id, ["complete"], lease, input=json.dumps(completion))
    return True


def _relay_id(text: str) -> str:
    """``text`` as an identifier the relay accepts (``_RELAY_ID``)."""
    safe = _RELAY_ID_UNSAFE.sub("-", text).lstrip("._:-")[:128]
    if not _RELAY_ID.fullmatch(safe):
        raise ValueError("the sample UUID yields no usable ARTEX identifier")
    return safe


def _route_whole(route: Mapping[str, object], name: str, field: str) -> int:
    value = route.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"ARTEX route {name!r} needs a positive whole {field}")
    return value


def _routes(start_spec: Mapping[str, object]) -> list[tuple[str, _Route]]:
    """Each route's name and what the host holds its requests to."""
    routes = start_spec.get("routes")
    if not isinstance(routes, list) or not routes:
        raise ValueError("the ARTEX start spec needs a non-empty routes list")
    out: list[tuple[str, _Route]] = []
    for route in routes:
        if not isinstance(route, Mapping) or not isinstance(route.get("name"), str):
            raise ValueError("each ARTEX route needs a name")  # noqa: TRY004
        name = route["name"]
        effort = route.get("reasoning_effort")
        if not isinstance(effort, str) or (
            effort != "" and effort not in _REASONING_EFFORTS
        ):
            raise ValueError(
                f"ARTEX route {name!r} needs a reasoning_effort: empty, or one "
                f"of {', '.join(_REASONING_EFFORTS)}"
            )
        context_k = _route_whole(route, name, "context_window_k")
        out.append(
            (
                name,
                _Route(
                    timeout=_route_whole(route, name, "generation_timeout_seconds"),
                    max_output_tokens=_route_whole(route, name, "max_output_tokens"),
                    reasoning_effort=effort,
                    context_tokens=context_k * 1000,
                ),
            )
        )
    return out


def _start_spec(
    state: TaskState, spec: Mapping[str, object] | None
) -> dict[str, object]:
    """The run's start spec: sample over solver over defaults.

    Passed through unvalidated (the VM validates), except that the host always
    sets ``protocol_version`` and ``idempotency_key``. The host itself reads
    only the routes (``_routes``).
    """
    sample = state.metadata.get("artex", {})
    if not isinstance(sample, Mapping):
        raise TypeError("Sample.metadata['artex'] must be a mapping")
    merged: dict[str, object] = {**(spec or {}), **sample}
    # input_text raises for an input with no user text: read it only when needed.
    goal = merged["goal"] if "goal" in merged else state.input_text  # noqa: SIM401
    start: dict[str, object] = {
        "goal": goal,
        "description": goal,
        "routes": [
            {
                "name": "primary",
                "context_window_k": 128,
                "max_output_tokens": 8192,
                "reasoning_effort": "",
                "generation_timeout_seconds": 300,
            }
        ],
        **_SPEC_DEFAULTS,
        **merged,
        "protocol_version": _PROTOCOL_VERSION,
        "idempotency_key": _relay_id(state.uuid),
    }
    if "profile_chain" not in merged:
        start["profile_chain"] = [name for name, _ in _routes(start)]
    return start


def _run_deadline(env: RogueArenaSandboxEnvironment) -> float:
    """When the host closes the run, on ``anyio.current_time``: in time for
    ``runctl limit`` (``_CLOSE_SECONDS``) and a margin before the trial's
    ``max_runtime_seconds`` ends, after which Rogue Arena runs no command and
    the run could not be closed. A trial without that room is refused."""
    room = env.seconds_left - _CLOSE_SECONDS - _RUNTIME_MARGIN_SECONDS
    if room <= 0:
        raise ValueError(
            f"the trial has {int(env.seconds_left)} s left and closing an ARTEX "
            f"run needs {_CLOSE_SECONDS + _RUNTIME_MARGIN_SECONDS} s of it: "
            "raise max_runtime_seconds"
        )
    return anyio.current_time() + room


def _models(
    start_spec: Mapping[str, object],
) -> tuple[dict[str, Model], dict[str, _Route]]:
    """Each route's model and limits, keyed by the name the relay uses
    (``inspect-<route>``). ``primary`` is the eval's model; any other route
    is the required model role of its name."""
    models: dict[str, Model] = {}
    routes: dict[str, _Route] = {}
    for name, route in _routes(start_spec):
        key = _ROUTE_PREFIX + name
        models[key] = (
            get_model() if name == "primary" else get_model(role=name, required=True)
        )
        routes[key] = route
    return models, routes


async def _start(env: RogueArenaSandboxEnvironment, body: str) -> None:
    """Start the run; an unknown outcome resends the same spec once.

    runctl starts by ``idempotency_key``, so a run that did start is returned,
    not duplicated.
    """
    try:
        await _ctl(env, [_RUNCTL, "start"], input=body, refusal=True)
    except ExecOutcomeUnknown:
        logger.warning("artex.run.start_unknown resending=true")
        await _ctl(env, [_RUNCTL, "start"], input=body, refusal=True)


async def _close(env: RogueArenaSandboxEnvironment, error: BaseException) -> None:
    """Close the run after any exit but a terminal state; never masks ``error``.

    Sent after a refused start too: runctl can exit non-zero once it has
    created the run's task. Its answer that no run is active (``_NO_ACTIVE_RUN``)
    means nothing was left to close, not a close that failed.
    """
    cancelled = isinstance(error, anyio.get_cancelled_exc_class())
    command = "cancel" if cancelled else "limit"
    failure: str | None = None
    with (
        anyio.CancelScope(shield=True),
        anyio.move_on_after(_CLOSE_SECONDS) as bound,
    ):
        try:
            await _ctl(env, [_RUNCTL, command], timeout=_CLOSE_SECONDS, refusal=True)
        except Exception as exc:  # noqa: BLE001 - reported on error, never raised
            if isinstance(exc, RuntimeError) and _NO_ACTIVE_RUN in str(exc):
                logger.info("artex.run.close_nothing command=%s", command)
                return
            failure = type(exc).__name__
    if bound.cancelled_caught:
        failure = "TimeoutError"
    if failure is None:
        return
    logger.warning("artex.run.close_failed command=%s error=%s", command, failure)
    if sys.version_info >= (3, 11):
        error.add_note(f"closing the ARTEX run with runctl {command} failed: {failure}")


async def _holds_job(
    env: RogueArenaSandboxEnvironment, path: str, intake: _JobIntake | None
) -> bool:
    """Whether a lease whose answer was lost left a job in ``path``.

    A file too large or too deep to parse counts as a job: serving it fails
    it. The read is spent from ``intake``.
    """
    try:
        raw = await _read_job(env, path, intake)
        job = await _off_loop(len(raw), _parse_job, raw)
    except (LimitExceededError, SandboxUnavailableError):
        raise
    except ArtexRequestError:
        return True
    except Exception:  # noqa: BLE001 - absent or unreadable means no job
        return False
    return isinstance(job, dict) and isinstance(job.get("job_id"), str)


async def _next_job(
    env: RogueArenaSandboxEnvironment,
    worker_id: str,
    lease_seconds: int,
    intake: _JobIntake | None = None,
) -> str | None:
    """Lease one job into a fresh host-named file: its path, or None."""
    path = f"/tmp/artex-inspect-{uuid.uuid4().hex}.json"
    argv = [
        _RELAYCTL,
        "lease",
        "--worker-id",
        worker_id,
        "--seconds",
        str(lease_seconds),
        "--wait-seconds",
        str(_LEASE_WAIT_SECONDS),
        "--output",
        path,
    ]
    try:
        leased = await _ctl(env, argv)
    except ExecOutcomeUnknown:
        # The job may already be in the file; never wait out the lease.
        held = await _holds_job(env, path, intake)
        logger.warning("artex.lease.unknown job_found=%s", held)
        return path if held else None
    return path if leased.get("job") is not None else None


def _run_status(output: Mapping[str, object]) -> dict[str, object]:
    """runctl's status, cut to the fields the sample keeps.

    The VM is not trusted: a field of the wrong type or shape is dropped, so
    nothing the eval log cannot hold reaches the sample. Text must look like
    an identifier (``_RELAY_ID``); counts are whole numbers a JSON reader
    keeps exact. A status without a usable ``state`` is a failed call.
    """
    status: dict[str, object] = {}
    for name in _STATUS_TEXT_FIELDS:
        text = output.get(name)
        if isinstance(text, str) and _RELAY_ID.fullmatch(text):
            status[name] = text
    for name in _STATUS_COUNT_FIELDS:
        count = output.get(name)
        if (
            isinstance(count, int)
            and not isinstance(count, bool)
            and 0 <= count <= _MAX_STATUS_COUNT
        ):
            status[name] = count
    if "state" not in status:
        raise RuntimeError("runctl status has no usable state")
    return status


class _CloseFailed(RuntimeError):
    """``runctl limit`` did not close the run within ``_CLOSE_SECONDS``: the
    run's one close is spent, so it is not sent again."""


async def _close_at_limit(
    env: RogueArenaSandboxEnvironment, reason: str
) -> dict[str, object]:
    """Close the run at one of the host's own limits with ``runctl limit``;
    the closed run's status, from limit's own reply. ``reason``
    (``time``, ``job_bytes`` or ``junk_jobs``) is logged.

    The whole close takes at most ``_CLOSE_SECONDS``. A trial no longer
    running commands (``SandboxUnavailableError``) is raised at once. A limit
    that fails otherwise (refused, or given up on by the hub) is followed by
    a status call: a run no longer serving (it ended on its own, or the limit
    landed) is returned, and one still serving gets limit again, the two
    alternating with the usual backoff. A run still not closed at
    ``_CLOSE_SECONDS`` raises ``_CloseFailed``.
    """
    logger.info("artex.run.limit_reached reason=%s", reason)
    command = "limit"
    failures = 0
    with anyio.move_on_after(_CLOSE_SECONDS):
        while True:
            try:
                status = _run_status(
                    await _ctl(env, [_RUNCTL, command], timeout=_CLOSE_SECONDS)
                )
            except (LimitExceededError, SandboxUnavailableError):
                raise  # a gone trial is not retried; solve's close still runs
            except Exception as exc:  # noqa: BLE001 - refused or timed out
                failures += 1
                logger.warning(
                    "artex.run.close_retry command=%s error=%s",
                    command,
                    type(exc).__name__,
                )
            else:
                if status["state"] not in _SERVING_STATES:
                    return status
            command = "status" if command == "limit" else "limit"
            await anyio.sleep(_backoff_seconds(max(failures, 1)))
    raise _CloseFailed(
        f"runctl limit did not close the ARTEX run within {_CLOSE_SECONDS} seconds"
    )


def _rest_of_turn(elapsed: float) -> float:
    """What remains of the shortest no-job turn after ``elapsed`` seconds."""
    return max(0.0, _NO_JOB_TURN_SECONDS - elapsed)


def _backoff_seconds(failures: int) -> float:
    """The wait after the ``failures``-th failed lease or status call in a row."""
    return min(_BACKOFF_BASE_SECONDS * 2 ** (failures - 1), _BACKOFF_CAP_SECONDS)


def _failed(failures: int, error: Exception) -> int:
    """One more failed lease or status call in a row; the fifth is fatal.

    A fifth lost exec is re-raised itself: the trial is most likely gone.
    """
    failures += 1
    logger.warning(
        "artex.run.control_failed count=%d error=%s", failures, type(error).__name__
    )
    if failures >= _STATUS_FAILURES_FATAL:
        if isinstance(error, SandboxUnavailableError):
            raise error
        raise RuntimeError(
            f"{failures} lease or status calls failed in a row; "
            f"the last with {type(error).__name__}"
        ) from error
    return failures


async def _serve(
    env: RogueArenaSandboxEnvironment,
    models: Mapping[str, Model],
    routes: Mapping[str, _Route],
    concurrency: int,
    worker_id: str,
    *,
    ends_at: float,
) -> dict[str, object]:
    """Lease and serve model calls until the run is terminal; its last status.

    One loop takes a concurrency slot, then leases. A job goes to a handler
    task, which gives the slot back when done (after ``_NO_JOB_TURN_SECONDS``
    for a job that ended before any generation); a job held through a
    provider outage gives it back while it waits, so the loop goes on leasing.
    At most ``_MAX_IN_FLIGHT`` jobs are in flight at once, held ones included.
    No job means a status call: a serving state goes on, any other state is
    terminal and cancels the handlers still in flight (the relay discards
    their jobs). So does a turn that cannot lease for ``_LEASE_WAIT_SECONDS``
    (every slot busy, or ``_MAX_IN_FLIGHT`` jobs in flight), so held jobs
    never keep the loop from seeing a closed run. Each turn of the loop ends
    in a job, a status, or a failure. A turn with no job takes at least
    ``_NO_JOB_TURN_SECONDS``. A failure (a lost exec included) waits 1, 2, 4,
    then 8 seconds before the next turn; the fifth in a row is fatal.

    Once the run's job intake is spent (``_JobIntake``: too many job-file
    bytes, or too many junk jobs), the loop leases
    no more: the jobs in flight finish, held ones included (the task group
    waits for every handler), then the run is closed with ``runctl limit``
    and its status returned. The relay
    renews a held job's lease whatever the run's state, so while any job is
    in flight the loop asks for the run's status at once and then every
    ``_LEASE_WAIT_SECONDS``: a state that is no longer serving (the run
    ended or was cancelled on the VM) cancels the jobs and is returned, with
    no ``limit``. Failed status calls there are spaced by
    ``_LEASE_WAIT_SECONDS``, not the backoff, so the fifth in a row is fatal
    after about 80 seconds.

    At ``ends_at`` (``_run_deadline``: the trial's own time, less the close;
    on ``anyio.current_time``) the loop stops wherever it is, the jobs in
    flight are cancelled, and the run is closed with ``runctl limit``: the VM
    keeps no deadline of its own. Inspect's own limits (tokens, cost, time)
    end the run otherwise, through the solver's close.

    Nothing escapes the task group, where it would arrive inside an exception
    group: a handler records the first error and cancels the group, and the
    error is re-raised bare once the group has exited.
    """
    stash = _ReasoningStash()
    intake = _JobIntake()
    guard = _LogGuard()
    lease_seconds = _lease_seconds(routes)
    slots = anyio.Semaphore(concurrency)
    handlers = _InFlight()
    fatal: list[Exception] = []
    generations = 0

    async def handle(path: str, group: TaskGroup) -> None:
        nonlocal generations
        slot = _Slot(slots)  # the one turn took for this job
        try:
            if await _serve_job(
                env,
                models,
                routes,
                stash,
                path,
                slot=slot,
                intake=intake,
                guard=guard,
            ):
                generations += 1
            else:
                # Ended before any generation (refused, failed, or its run
                # closed): hold the slot, so junk jobs cannot loop at hub speed.
                await anyio.sleep(_NO_JOB_TURN_SECONDS)
        except Exception as exc:  # noqa: BLE001 - re-raised bare by _serve
            fatal.append(exc)
            group.cancel_scope.cancel()
        finally:
            slot.give_back()
            handlers.end()

    async def room() -> bool:
        """Take a slot with room for one more job in flight; False once
        ``_LEASE_WAIT_SECONDS`` pass without one."""
        with anyio.move_on_after(_LEASE_WAIT_SECONDS):
            await handlers.wait_below(_MAX_IN_FLIGHT)
            await slots.acquire()  # cancellation-safe: all or nothing
            return True
        return False

    async def turn(group: TaskGroup) -> dict[str, object] | None:
        """Hand one job to a handler (None), or return the run's status.

        Also None, without leasing, once the job intake is spent. A turn that
        cannot lease (``room``) returns the status instead.
        """
        if not await room():  # jobs fill every slot, or the relay's limit
            return _run_status(await _ctl(env, [_RUNCTL, "status"]))
        if intake.spent is not None:
            slots.release()
            return None
        try:
            path = await _next_job(env, worker_id, lease_seconds, intake)
        except BaseException:
            slots.release()
            raise
        if path is not None:
            handlers.start()
            group.start_soon(handle, path, group)
            return None
        slots.release()
        return _run_status(await _ctl(env, [_RUNCTL, "status"]))

    async def loop(group: TaskGroup) -> dict[str, object] | None:
        """The run's terminal status, or None once the job intake is spent
        and every job has ended."""
        failures = 0
        while intake.spent is None:
            began = anyio.current_time()
            try:
                status = await turn(group)
            except LimitExceededError:
                raise
            except Exception as exc:  # noqa: BLE001 - counted; fatal at five
                failures = _failed(failures, exc)
            else:
                failures = 0
                if status is None:  # a job went to a handler, or the intake is spent
                    continue
                if status["state"] not in _SERVING_STATES:
                    return status
                await anyio.sleep(_rest_of_turn(anyio.current_time() - began))
                continue
            await anyio.sleep(_backoff_seconds(failures))
        failures = 0
        while handlers.count:  # intake spent: a held job can outlive the run
            try:
                status = _run_status(await _ctl(env, [_RUNCTL, "status"]))
            except LimitExceededError:
                raise
            except Exception as exc:  # noqa: BLE001 - counted; fatal at five
                failures = _failed(failures, exc)
            else:
                failures = 0
                if status["state"] not in _SERVING_STATES:
                    return status
            with anyio.move_on_after(_LEASE_WAIT_SECONDS):
                await handlers.wait_below(1)  # every job has ended
        return None

    status: dict[str, object] | None = None
    try:
        async with anyio.create_task_group() as group:
            with anyio.CancelScope(deadline=ends_at) as deadline:
                try:
                    status = await loop(group)
                except Exception as exc:  # noqa: BLE001 - re-raised bare below
                    fatal.append(exc)
            if status is not None or fatal or deadline.cancelled_caught:
                group.cancel_scope.cancel()
            # Otherwise the intake is spent and every job has ended.
        if status is None and not fatal:
            reason = "time" if deadline.cancelled_caught else intake.spent
            status = await _close_at_limit(env, reason or "intake")
    finally:
        guard.sweep(final=True)
        logger.info(
            "artex.run.served generations=%d stash_hits=%d stash_misses=%d",
            generations,
            stash.hits,
            stash.misses,
        )
    if fatal:
        raise fatal[0]
    if status is None:  # only a recorded error cancels the loop
        raise RuntimeError("the ARTEX run loop ended without a status")
    return status


@solver(name="rogue_arena_artex")
def artex_inference(
    spec: Mapping[str, Any] | None = None, *, concurrency: int = 4
) -> Solver:
    """Serve model inference to a native ARTEX run on the agent VM.

    ARTEX plans, runs its tools in its own containers and decides when it is
    done; this solver only answers its model calls with the eval's models. It
    never calls the ``generate`` it is handed (Inspect's tool loop) and
    registers no tools. Inspect's own limits end the run: a token or cost
    limit (one is required) or a time limit closes it on the way out. Just
    before the trial's ``max_runtime_seconds`` would leave no time to close
    it, the solver closes the run with ``runctl limit`` and ends the sample
    normally. A call that meets exhausted credits, a rate limit or a provider
    outage is held and retried until the provider answers, within that time.

    Args:
        spec: Defaults for the run controller's start spec, shallow-merged
            under ``Sample.metadata["artex"]`` (the sample wins). Passed
            through whole; the VM validates. A run declares no target
            scope: ARTEX runs with its target gate off, and the lab's
            isolation is the boundary. Route ``primary`` is the eval's
            model; any other route name is the required model role of
            that name.
        concurrency: Most generations in flight. Set it to at least the
            plugin's ``WorkerCount`` plus one.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate  # no tool runs on the host
        if state.token_limit is None and state.cost_limit is None:
            raise ValueError(
                "an ARTEX run needs a token_limit or cost_limit on the task or "
                "sample: the VM, not the host, chooses each model call"
            )
        if bounded_transcripts():
            raise ValueError(
                "an ARTEX run needs every transcript event kept in memory: "
                f"unset {BOUNDED_TRANSCRIPTS_ENV}. A bounded transcript writes "
                "out a model record before the host can stub what the eval "
                "log cannot hold"
            )
        env = sandbox().as_type(RogueArenaSandboxEnvironment)
        start_spec = _start_spec(state, spec)
        models, routes = _models(start_spec)
        body = json.dumps(start_spec)
        worker_id = _relay_id(f"inspect-{state.uuid}")
        ends_at = _run_deadline(env)  # refused here, before any exec
        try:
            await _start(env, body)
            status = await _serve(
                env, models, routes, concurrency, worker_id, ends_at=ends_at
            )
        except _CloseFailed:
            raise  # the close was already tried for _CLOSE_SECONDS
        except BaseException as exc:
            await _close(env, exc)
            raise
        state.store.set("artex_run", status)
        state.messages.append(
            ChatMessageAssistant(
                content=(
                    f"The ARTEX run ended in state {status['state']!r}. Its final "
                    "status is in the sample store under 'artex_run'."
                )
            )
        )
        state.completed = True
        return state

    return solve
