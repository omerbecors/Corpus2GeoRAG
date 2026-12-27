"""The public web link (PUBLISH_WEB_LINK.md): the server's key, kept under OPENROUTER_FREE_API_KEY, only ever
reaches free models; a visitor's own key gets the app's usual models. No call leaves the machine: the
OpenRouter client is replaced by a recorder."""
import time

import httpx
import openai
import pytest

import agent
import georag_agent
import pipeline

FREE_KEY, PAYING_KEY, VISITOR_KEY = "sk-or-v1-server-free", "sk-or-v1-server-paying", "sk-or-v1-visitor"


class FakeClient:
    def __init__(self, api_key, model):
        self.api_key, self.model, self.fallbacks = api_key, model, []

    def with_fallbacks(self, rest, exceptions_to_handle=()):
        self.fallbacks = list(rest)
        return self

    def chain(self):
        return [(c.api_key, c.model) for c in [self, *self.fallbacks]]


def free_chain(llm):
    return [(c.api_key, c.model) for c in llm.clients]


@pytest.fixture(autouse=True)
def recorded_clients(monkeypatch):
    monkeypatch.setattr(agent, "_client", FakeClient)


def test_not_the_public_link_without_the_free_key(monkeypatch):
    assert agent.free_key() is None and not agent.is_free(None)
    monkeypatch.setenv(agent.FREE_KEY_NAME, "   ")           # an empty secret is no key
    assert agent.free_key() is None and not agent.is_free(None)
    with pytest.raises(agent.LLMNotConfiguredError):
        agent.get_llm()


def test_is_free_only_without_a_key_from_the_caller(monkeypatch):
    monkeypatch.setenv(agent.FREE_KEY_NAME, FREE_KEY)
    assert agent.is_free(None) and agent.is_free("") and agent.is_free("  ")
    assert not agent.is_free(VISITOR_KEY)


@pytest.mark.parametrize("kwargs", [{}, {"deep": True}, {"model": agent.MODEL}, {"model": agent.DEEP_MODEL, "deep": True}])
def test_the_servers_key_reaches_free_models_only(monkeypatch, kwargs):
    monkeypatch.setenv(agent.FREE_KEY_NAME, FREE_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", PAYING_KEY)    # left on the server by mistake: must stay unused
    chain = free_chain(agent.get_llm(**kwargs))
    assert chain == [(FREE_KEY, m) for m in agent.FREE_MODELS] * agent.FREE_ATTEMPTS and agent.FREE_ATTEMPTS == 3
    assert all(m == "openrouter/free" or m.endswith(":free") for _, m in chain)
    assert PAYING_KEY not in [k for k, _ in chain]


def test_a_visitors_key_gets_the_usual_models_on_their_own_account(monkeypatch):
    monkeypatch.setenv(agent.FREE_KEY_NAME, FREE_KEY)
    assert agent.get_llm(VISITOR_KEY).chain() == [(VISITOR_KEY, m) for m in [agent.MODEL, *agent.FALLBACK_MODELS]]
    assert agent.get_llm(VISITOR_KEY, deep=True).chain() == \
        [(VISITOR_KEY, m) for m in [agent.DEEP_MODEL, agent.MODEL, *agent.FALLBACK_MODELS]]


def test_without_the_free_key_nothing_changes(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", PAYING_KEY)
    assert agent.get_llm().chain() == [(PAYING_KEY, m) for m in [agent.MODEL, *agent.FALLBACK_MODELS]]


class _Result:
    def model_dump(self, **kwargs):
        return {"answer": "ok"}


@pytest.mark.parametrize("api_key, deep_dive, llm_topic_check", [(None, "off", False), (VISITOR_KEY, "auto", True)])
def test_query_on_the_free_key_saves_requests(monkeypatch, api_key, deep_dive, llm_topic_check):
    """Free models are slow and have a daily limit: no digging deeper by itself, no LLM in the place check."""
    monkeypatch.setenv(agent.FREE_KEY_NAME, FREE_KEY)
    monkeypatch.setattr(georag_agent, "get_graph", lambda: object())
    seen = {}

    def fake_run(question, gi, llm, **kwargs):
        seen.update(kwargs, llm=llm)
        return {"result": _Result()}
    monkeypatch.setattr(pipeline, "run", fake_run)
    assert georag_agent.query("Where is Kyiv?", api_key=api_key) == {"answer": "ok"}
    assert (seen["deep_dive"], seen["llm_topic_check"]) == (deep_dive, llm_topic_check)
    keys = [{k for k, _ in (free_chain(c) if api_key is None else c.chain())} for c in (seen["llm"], seen["deep_llm"])]
    assert keys == [{api_key or FREE_KEY}] * 2


@pytest.mark.parametrize("llm_topic_check", [True, False])
def test_pipeline_gives_the_place_check_no_llm_when_asked(monkeypatch, vr6_index, llm_topic_check):
    llm, seen = object(), []

    def fake_check(plan, ret, gi, check_llm):
        seen.append(check_llm)
        return ret
    monkeypatch.setattr(pipeline.topic_check, "check", fake_check)
    pipeline.run("Where is Kyiv?", vr6_index, llm, until="retrieve", llm_topic_check=llm_topic_check)
    assert seen == [llm if llm_topic_check else None]


# --- the graph loads once, however many ask for it at the same moment (twice the memory stops a free host) ----

def test_the_graph_loads_once_when_several_ask_at_the_same_moment(monkeypatch):
    import threading
    loads, graphs = [], []

    def slow_load(path=None):
        loads.append(1)
        time.sleep(0.2)
        return object()
    monkeypatch.setattr(georag_agent.GraphIndex, "load", staticmethod(slow_load))
    threads = [threading.Thread(target=lambda: graphs.append(georag_agent.get_graph())) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1 and len(graphs) == 5 and len({id(g) for g in graphs}) == 1


# --- a free call is given up after FREE_CALL_DEADLINE_S and asked again ----------------------------------

class _Attempt:
    """One try at a structured call: answers after `wait` seconds, or raises `error`."""

    def __init__(self, answer=None, wait=0.0, error=None):
        self.answer, self.wait, self.error, self.asked = answer, wait, error, 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.asked += 1
        time.sleep(self.wait)
        if self.error:
            raise self.error
        return self.answer


def _api_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", agent.OPENROUTER_BASE_URL))
    return cls("refused", response=response, body=None)


def _ask(*attempts):
    return agent._FreeClient(list(attempts)).with_structured_output(dict, include_raw=True).invoke([("human", "hi")])


def test_a_queued_free_call_is_given_up_and_asked_again(monkeypatch):
    monkeypatch.setattr(agent, "FREE_CALL_DEADLINE_S", 0.05)
    slow, quick = _Attempt("late", wait=0.4), _Attempt("in time")
    start = time.time()
    assert _ask(slow, quick) == "in time" and time.time() - start < 0.3
    assert (slow.asked, quick.asked) == (1, 1)


def test_all_tries_late_is_an_api_error_the_steps_already_handle(monkeypatch):
    monkeypatch.setattr(agent, "FREE_CALL_DEADLINE_S", 0.05)
    with pytest.raises(openai.APIError):          # planner and writer then use their fallbacks
        _ask(_Attempt("late", wait=0.3), _Attempt("late", wait=0.3))


def test_a_failed_free_call_is_asked_again_and_the_last_error_is_raised():
    failed = _Attempt(error=_api_error(openai.InternalServerError, 502))
    assert _ask(failed, _Attempt("second try")) == "second try"
    with pytest.raises(openai.InternalServerError):
        _ask(failed, _Attempt(error=_api_error(openai.InternalServerError, 502)))


@pytest.mark.parametrize("cls, status", [(openai.RateLimitError, 429), (openai.AuthenticationError, 401)])
def test_a_used_up_limit_or_a_rejected_key_is_not_asked_again(cls, status):
    second = _Attempt("never")
    with pytest.raises(cls):
        _ask(_Attempt(error=_api_error(cls, status)), second)
    assert second.asked == 0

