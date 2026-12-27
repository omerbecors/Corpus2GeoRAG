"""The model, the OpenRouter client, and the errors the agent raises.

The question-answering flow itself is in pipeline.py (steps 1-6); georag_agent.py is what the UI
calls. This module is kept small on purpose: MODEL lives here so changing it is one reviewed line.
"""
import os
from typing import Optional


# --- Errors: the UI catches AgentError and shows str(e) -------------------------------------

class AgentError(RuntimeError):
    """Base class for every error the agent raises on purpose. The message is meant for people."""


class InvalidRequestError(AgentError):
    """The question or location passed in doesn't match the contract."""


class LLMNotConfiguredError(AgentError):
    """No OpenRouter key was given, or OpenRouter rejected it."""


class LLMRateLimitError(AgentError):
    """OpenRouter's rate limit was hit (common on free models) - retry shortly."""


class LLMError(AgentError):
    """OpenRouter failed, or the LLM answered in a shape the agent can't use - retry."""


# --- LLM setup -------------------------------------------------------------------------------

# The model for every LLM call. Hardcoded on purpose: never read it from .env or the caller.
# Claude Haiku 5.5 (DECISIONS_LOG P2-81): OpenRouter dropped Gemini 2.5 Flash (P2-68) in December 2026.
# On the 37 test questions Haiku kept follow-ups and dates; about 0.12 cents a question, 4-5 s an answer.
# If a call fails (a key with no credit, the model dropped, an outage), the same call goes to the free
# router. Changing it is a deliberate code change reviewed through a PR, not a local setting.
MODEL = "anthropic/claude-haiku-5.5"
FALLBACK_MODELS = ["openrouter/free"]
# "Dig deeper" (DECISIONS_LOG P2-82) writes its one answer with a stronger model: only when the user asks for it.
DEEP_MODEL = "anthropic/claude-sonnet-5.5"
# The public web link (PUBLISH_WEB_LINK.md in the repo root). The server that hosts it keeps its key under
# FREE_KEY_NAME, and a key under that name is only ever sent to FREE_MODELS: no code path reaches a paid
# model with it, so visitors can't spend the team's money. When it is set, it is the server's key even if
# OPENROUTER_API_KEY is set too (a paying key left on the server by mistake stays unused). A visitor who
# pastes their own key (api_key=...) gets MODEL on their own account.
FREE_KEY_NAME = "OPENROUTER_FREE_API_KEY"
FREE_MODELS = ["openrouter/free"]
# A busy free model queues the request, and OpenRouter keeps the waiting connection alive, so REQUEST_TIMEOUT_S
# never ends it: of 8 answers timed on 2026-12-27, 6 took 2-10 s and 2 took 93 s and 140 s. On the free key a
# call is given up after FREE_CALL_DEADLINE_S and asked again (the free router then usually picks another model).
# With 40 s and 2 tries, 9 of 10 answers came back, in 5-57 s; the tenth failed after 80 s.
FREE_CALL_DEADLINE_S = 30
FREE_ATTEMPTS = 3
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Without a timeout a dropped connection waits forever; an answer takes 2-11 s, so a call that hasn't
# answered in 60 s is given up and tried once more.
REQUEST_TIMEOUT_S = 60
MAX_RETRIES = 1


def _client(api_key: str, model: str):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0,
                      timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES,
                      extra_body={"usage": {"include": True}})   # OpenRouter reports the cost of each call


class _FreeClient:
    """The client on the server's free-only key: FREE_ATTEMPTS tries, each under FREE_CALL_DEADLINE_S. It has
    the one method the agent uses (llm_calls.structured_call): with_structured_output(...).invoke(messages)."""

    def __init__(self, clients: list):
        self.clients = clients

    def with_structured_output(self, schema, **kwargs):
        return _FreeCall([c.with_structured_output(schema, **kwargs) for c in self.clients])


class _FreeCall:
    def __init__(self, calls: list):
        self.calls = calls

    def invoke(self, messages):
        import httpx
        import openai
        from concurrent.futures import ThreadPoolExecutor
        from concurrent.futures import TimeoutError as Late
        error: Optional[Exception] = None
        for call in self.calls:
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                return pool.submit(call.invoke, messages).result(timeout=FREE_CALL_DEADLINE_S)
            except Late:
                error = openai.APITimeoutError(request=httpx.Request("POST", OPENROUTER_BASE_URL))
            except (openai.AuthenticationError, openai.RateLimitError):
                raise             # a rejected key or a used-up limit fails on every try alike
            except openai.APIError as e:
                error = e
            finally:
                pool.shutdown(wait=False)   # a call that was given up ends by itself; its answer is dropped
        raise error


def free_key() -> Optional[str]:
    """The server's free-only key (FREE_KEY_NAME), or None when this isn't the public web link."""
    return (os.environ.get(FREE_KEY_NAME) or "").strip() or None


def is_free(api_key: Optional[str] = None) -> bool:
    """True when a call with this api_key runs on the server's free-only key: the caller gave no key of
    their own and FREE_KEY_NAME is set."""
    return not (api_key or "").strip() and free_key() is not None


def get_llm(api_key: Optional[str] = None, model: Optional[str] = None, deep: bool = False):
    """An OpenRouter chat client on the caller's key.

    Everyone who runs the agent (including the UI team) uses their OWN OpenRouter key: passed
    as api_key, or else OPENROUTER_API_KEY from AgentRag/.env (copy .env.example). The key is
    never hardcoded, never logged, and never sent anywhere except OpenRouter.

    model: only the evaluation harness passes this, to compare models. The app always uses MODEL,
    with FALLBACK_MODELS behind it; a model chosen for comparison gets no fallback.
    deep: the client for a "dig deeper" answer: DEEP_MODEL, then MODEL and FALLBACK_MODELS behind it.

    The fallback is done here, call by call, and not with OpenRouter's "models" list: every call the agent
    makes forces a tool (the structured answer), and with a "models" list OpenRouter then skips the Claude
    models and answers from the next one, the free router (P2-81).

    On the public web link (is_free(api_key)) the client is on the server's free-only key and FREE_MODELS,
    whatever model and deep say.
    """
    if is_free(api_key):
        return _FreeClient([_client(free_key(), m) for _ in range(FREE_ATTEMPTS) for m in FREE_MODELS])
    api_key = (api_key or "").strip() or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise LLMNotConfiguredError(
            "No OpenRouter API key. Pass api_key=... to query(), or copy AgentRag/.env.example "
            "to AgentRag/.env and put your own key in it (https://openrouter.ai/keys).")
    default = DEEP_MODEL if deep else MODEL
    if model is not None and model != default:
        return _client(api_key, model)
    import openai
    chain = [DEEP_MODEL, MODEL, *FALLBACK_MODELS] if deep else [MODEL, *FALLBACK_MODELS]
    first, *rest = [_client(api_key, m) for m in chain]
    # any API error (no credit, model gone, outage, timeout) tries the next model; a rejected key fails on
    # every model alike and is reported by llm_calls.structured_call
    return first.with_fallbacks(rest, exceptions_to_handle=(openai.APIError,))
