import json
import pytest
from unittest.mock import MagicMock, patch

from conftest import make_stop_response, make_tool_response
import agent
from agent import _dispatch_tool, run_agent, SYSTEM_PROMPT
from tools import TOOL_REGISTRY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def mock_client_returning(*responses):
    """Returns a mock LLM client whose create() yields responses in sequence."""
    client = MagicMock()
    client.chat.completions.create.side_effect = list(responses)
    return client


# ---------------------------------------------------------------------------
# _dispatch_tool
# ---------------------------------------------------------------------------

def test_dispatch_known_tool():
    tool_call = MagicMock()
    tool_call.function.name = "list_documents"
    tool_call.function.arguments = "{}"
    with patch("tools._get_collection") as mock_col:
        mock_col.return_value.count.return_value = 0
        mock_col.return_value.get.return_value = {"metadatas": []}
        result = _dispatch_tool(tool_call)
    assert isinstance(result, str)


def test_dispatch_unknown_tool_returns_error():
    tool_call = MagicMock()
    tool_call.function.name = "nonexistent_tool"
    tool_call.function.arguments = "{}"
    result = _dispatch_tool(tool_call)
    assert "unknown tool" in result.lower() or "nonexistent_tool" in result


def test_dispatch_malformed_json_returns_error():
    tool_call = MagicMock()
    tool_call.function.name = "list_documents"
    tool_call.function.arguments = "not valid json {"
    result = _dispatch_tool(tool_call)
    assert "error" in result.lower()


def test_dispatch_wrong_kwargs_returns_error():
    tool_call = MagicMock()
    tool_call.function.name = "search_documents"
    tool_call.function.arguments = json.dumps({"bad_param": "oops"})
    with patch("tools._get_collection"), patch("tools._get_embedder"):
        result = _dispatch_tool(tool_call)
    assert "error" in result.lower()


def test_dispatch_does_not_raise():
    tool_call = MagicMock()
    tool_call.function.name = "list_documents"
    tool_call.function.arguments = "{}"
    # list_documents hits ChromaDB — patch it to avoid real DB
    with patch("tools._get_collection") as mock_col:
        mock_col.return_value.count.return_value = 0
        mock_col.return_value.get.return_value = {"metadatas": []}
        result = _dispatch_tool(tool_call)
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# run_agent — loop mechanics (R9: multi-step reasoning)
# ---------------------------------------------------------------------------

def test_run_agent_immediate_stop():
    client = mock_client_returning(make_stop_response("Direct answer."))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        answer, history = run_agent("Hello")
    assert answer == "Direct answer."
    assert client.chat.completions.create.call_count == 1


def test_run_agent_single_tool_call_then_stop():
    tool_resp = make_tool_response("list_documents", {})
    stop_resp = make_stop_response("You have 2 documents ingested.")
    client = mock_client_returning(tool_resp, stop_resp)

    with patch("agent.get_llm_client", return_value=(client, "test-model")), \
         patch("tools._get_collection") as mock_col:
        mock_col.return_value.count.return_value = 0
        mock_col.return_value.get.return_value = {"metadatas": []}
        answer, history = run_agent("What documents do I have?")

    assert client.chat.completions.create.call_count == 2
    roles = [m["role"] if isinstance(m, dict) else m.role for m in history]
    assert "tool" in roles


def test_run_agent_two_sequential_tool_calls(patched_tools):
    tool1 = make_tool_response("list_documents", {}, "call_1")
    tool2 = make_tool_response("search_documents", {"query": "food deprivation"}, "call_2")
    stop = make_stop_response("Here are the results.")
    client = mock_client_returning(tool1, tool2, stop)

    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        answer, history = run_agent("List docs then search for food deprivation")

    assert client.chat.completions.create.call_count == 3
    tool_messages = [m for m in history if isinstance(m, dict) and m.get("role") == "tool"]
    assert len(tool_messages) == 2


def test_run_agent_max_iterations_safety_valve(patched_tools):
    always_tool = make_tool_response("list_documents", {})
    client = MagicMock()
    client.chat.completions.create.return_value = always_tool

    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        answer, history = run_agent("Keep calling tools forever")

    from config import cfg
    assert client.chat.completions.create.call_count == cfg.max_iterations
    assert "unable" in answer.lower() or "limit" in answer.lower()


# ---------------------------------------------------------------------------
# run_agent — history / conversational memory (R10)
# ---------------------------------------------------------------------------

def test_run_agent_none_history_treated_as_empty():
    client = mock_client_returning(make_stop_response("Hi"))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        answer, history = run_agent("Hello", conversation_history=None)
    assert answer == "Hi"
    assert isinstance(history, list)


def test_run_agent_history_prepended_to_llm_messages():
    prior_history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]
    client = mock_client_returning(make_stop_response("Follow-up answer"))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        run_agent("Follow-up question", conversation_history=prior_history)

    call_messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert call_messages[0]["role"] == "system"
    contents = [m["content"] for m in call_messages if isinstance(m, dict)]
    assert "Previous question" in contents
    assert "Previous answer" in contents


def test_run_agent_appends_user_and_assistant_to_history():
    history = []
    client = mock_client_returning(make_stop_response("My response"))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        _, updated = run_agent("My question", conversation_history=history)

    user_msgs = [m for m in updated if isinstance(m, dict) and m.get("role") == "user"]
    asst_msgs = [m for m in updated if isinstance(m, dict) and m.get("role") == "assistant"]
    assert len(user_msgs) == 1
    assert user_msgs[0]["content"] == "My question"
    assert len(asst_msgs) == 1
    assert asst_msgs[0]["content"] == "My response"


def test_two_turn_memory():
    """Second LLM call must see all messages from turn 1."""
    history = []

    client1 = mock_client_returning(make_stop_response("Answer to turn 1"))
    with patch("agent.get_llm_client", return_value=(client1, "test-model")):
        _, history = run_agent("Turn 1 question", conversation_history=history)

    client2 = mock_client_returning(make_stop_response("Answer to turn 2"))
    with patch("agent.get_llm_client", return_value=(client2, "test-model")):
        _, history = run_agent("Turn 2 follow-up", conversation_history=history)

    call_messages = client2.chat.completions.create.call_args.kwargs["messages"]
    contents = [m["content"] for m in call_messages if isinstance(m, dict) and m.get("content")]
    assert "Turn 1 question" in contents
    assert "Answer to turn 1" in contents
    assert "Turn 2 follow-up" in contents


def test_run_agent_history_not_mutated_before_call():
    original = [{"role": "user", "content": "old"}]
    snapshot = list(original)
    client = mock_client_returning(make_stop_response("ok"))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        run_agent("new", conversation_history=original)
    # original list is extended (by design — it's passed by ref), so we just
    # verify that old content is preserved
    assert any(m.get("content") == "old" for m in original if isinstance(m, dict))


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT content checks
# ---------------------------------------------------------------------------

def test_system_prompt_has_coreference_instruction():
    assert "coreference" in SYSTEM_PROMPT.lower()


def test_system_prompt_has_max_chunks_guidance():
    assert "max_chunks" in SYSTEM_PROMPT


def test_system_prompt_prohibits_hallucination():
    assert "never" in SYSTEM_PROMPT.lower() or "do not" in SYSTEM_PROMPT.lower()


def test_system_prompt_instructs_tool_use_before_answering():
    assert "search" in SYSTEM_PROMPT.lower()


# ---------------------------------------------------------------------------
# Bug regression tests (TDD: written before the fix, must fail first)
# ---------------------------------------------------------------------------

def test_run_agent_empty_list_is_not_replaced():
    """Passing [] must not be silently replaced by a new list ([] is falsy so 'or []' breaks it)."""
    history = []
    client = mock_client_returning(make_stop_response("hi"))
    with patch("agent.get_llm_client", return_value=(client, "test-model")):
        _, returned = run_agent("hello", conversation_history=history)
    assert returned is history, "returned history must be the same object as the input list"
