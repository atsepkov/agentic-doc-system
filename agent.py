"""
agent.py:   hand-rolled agentic loop.

The loop
--------
1. Send messages + tool definitions to the LLM
2. If stop_reason == "tool_calls": execute each tool, append results, go to 1
3. If stop_reason == "stop" (or equivalent): we have the final answer, return it
4. Safety valve: bail after max_iterations to prevent runaway loops

Conversation memory is maintained by the caller passing in the messages list
and receiving an updated copy back. No hidden state. Passing None is equivalent
to starting a fresh conversation; passing [] reuses the same list object.
"""
import json
import sys

from config import cfg
from llm_client import get_llm_client
from tools import TOOL_DEFINITIONS, TOOL_REGISTRY


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are a document analysis assistant with access to a vector
knowledge base. Your job is to answer questions accurately using the provided tools.

Guidelines:
- Always search before answering factual questions — don't rely on general knowledge.
- For multi-part questions, call search_documents multiple times with targeted queries.
- When comparing across documents, search for each separately then synthesize.
- Use list_documents() when unsure what files are available.
- Use summarize_document() when you need the full context of a specific file.
- Always cite your sources: include [filename | page N] inline in your answer.
- If the retrieved chunks don't contain enough information, say so clearly.
- For structured queries on CSV data (counts, groupings, unique values), use query_csv() — search_documents() only sees a few chunks and cannot count accurately.
- Coreference resolution: when the user says "this document", "that file", "it",
  or refers to something found earlier, look back in the conversation history for
  the filename — then call summarize_document(filename) directly. Do NOT re-search
  with a pronoun as the query.
- For follow-up questions about a previously retrieved result, prefer summarize_document
  or cite directly from the prior tool result rather than issuing a new search.
- NEVER infer or guess document contents from filenames, extensions, or chunk counts.
  You have no knowledge of what the documents contain until you call a tool to read them.
- When asked to summarize multiple documents, you MUST call summarize_document() for
  each document individually before writing any summary. Do not skip any document.
- When summarizing multiple documents in one response, pass max_chunks={cfg.max_chunks_multi_doc} to
  summarize_document() for each file to avoid context overflow.
"""


# ---------------------------------------------------------------------------
# Tool dispatcher — executes a tool_call from the LLM response
# ---------------------------------------------------------------------------

def _dispatch_tool(tool_call) -> str:
    """
    Execute a single tool call and return the result as a string.
    All tool results are strings; JSON-serialisable tools return JSON strings.
    """
    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        return f"Error: could not parse tool arguments: {e}"

    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'"

    try:
        return fn(**args)
    except TypeError as e:
        return f"Error: wrong arguments for tool '{name}': {e}"
    except Exception as e:
        return f"Error: tool '{name}' raised an exception: {e}"


# ---------------------------------------------------------------------------
# Core agent function
# ---------------------------------------------------------------------------

def run_agent(
    user_message: str,
    conversation_history: list[dict] | None = None,
    verbose: bool = False,
) -> tuple[str, list[dict]]:
    """
    Run one turn of the agentic loop.

    Parameters
    ----------
    user_message          : the new user query
    conversation_history  : previous turns (mutated in place, also returned)
    verbose               : if True, print tool calls to stdout

    Returns
    -------
    (final_answer: str, updated_conversation_history: list[dict])
    """
    client, model = get_llm_client()
    history = conversation_history if conversation_history is not None else []

    # Append the new user message
    history.append({"role": "user", "content": user_message})

    iteration = 0
    while iteration < cfg.max_iterations:
        iteration += 1

        # ── Step 1: call the LLM ──────────────────────────────────────────
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
        )

        message = response.choices[0].message
        stop_reason = response.choices[0].finish_reason

        # ── Step 2: no tool calls → final answer ─────────────────────────
        if stop_reason == "stop" or not message.tool_calls:
            final_answer = message.content or ""
            history.append({"role": "assistant", "content": final_answer})
            return final_answer, history

        # ── Step 3: execute tool calls ────────────────────────────────────
        # Append the assistant's message as a plain dict so history stays
        # fully serializable (raw SDK objects can't be JSON-dumped or persisted).
        history.append({
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in (message.tool_calls or [])
            ],
        })

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = tool_call.function.arguments   # raw JSON string

            if verbose:
                print(f"\n[tool] {name}({args})", file=sys.stderr)

            result = _dispatch_tool(tool_call)

            if verbose:
                preview = result[:200] + "…" if len(result) > 200 else result
                print(f"[result] {preview}", file=sys.stderr)

            # Append tool result — required format for OpenAI-compatible APIs
            history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        # Loop continues: the LLM will see the tool results and either
        # call more tools or produce its final answer.

    # ── Safety valve ─────────────────────────────────────────────────────
    fallback = (
        "I was unable to complete the research within the iteration limit. "
        "Please try rephrasing your question or breaking it into smaller parts."
    )
    history.append({"role": "assistant", "content": fallback})
    return fallback, history


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Query the document agent")
    parser.add_argument("--query", "-q", help="One-shot query (skips interactive mode)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show tool calls")
    args = parser.parse_args()

    history: list[dict] = []

    if args.query:
        answer, history = run_agent(args.query, history, verbose=args.verbose)
        print("\n" + answer)
        return

    # Interactive REPL
    print("Document agent ready. Type 'quit' to exit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in {"quit", "exit"}:
            break
        answer, history = run_agent(query, history, verbose=args.verbose)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
