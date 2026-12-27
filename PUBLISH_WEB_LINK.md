# Publishing the app as a web link

How to put the map app online so that anyone with the link can use it, without anyone being able to
spend the team's money.

## How it works

The server keeps one OpenRouter key under the name `OPENROUTER_FREE_API_KEY`. When that name is set, the
app is in **public mode**:

| | Public mode |
|---|---|
| Default | Every question is answered by free models (`openrouter/free`), on the server's key. Cost: $0. |
| The server's key | Only ever sent to free models, and never sent to a visitor's browser. The key box starts empty. |
| A visitor's own key | Optional. A visitor who pastes their own OpenRouter key gets the usual models (Claude Haiku 5.5, and Sonnet 5.5 for "dig deeper") on their own account. The key stays in that visitor's session: it is not saved and other visitors don't get it. |
| On a private computer | Nothing changes. Without `OPENROUTER_FREE_API_KEY` the app works as before (`RUN_GEORAG.bat`, `AgentRag/.env`). |

To save free requests, on the free key the agent does not dig deeper by itself and the place check for
"<topic> in this box" uses its word rule instead of about 40 LLM calls.

## What visitors get on the free models

Measured on 27 December 2026, on the real graph:

- **Speed:** most answers take 5 to 60 seconds. One free model was queuing requests for 90 to 140 seconds, so
  a free call is now given up after 30 seconds and asked again, up to three times.
- **Quality:** it varies. The free router picks a different model for each call, some of them very small.
  "Tell me about Elon Musk in Crimea" came back well, with 13 citations. "Show me the locations connected
  to the Yelabuga drone factory" found nothing, although Haiku finds 35 places.
- **Limit:** 50 free requests a day for an OpenRouter account that never bought credits, and 1,000 a day for
  one that bought at least $10 once. The limit is shared by all visitors. A question takes one or two requests.
  When the limit is used up, the app still answers from the graph, with simpler wording.

## Steps

### 1. A free-only OpenRouter key

Pick one:

- **A new OpenRouter account with no credits** (recommended to start). Nothing can be spent, because the
  account holds no money. 50 requests a day.
- **An account that bought $10 once**, for 1,000 requests a day. Create a separate key for the public link,
  set its credit limit as low as the form allows, and in OpenRouter's Guardrails assign it a guardrail
  whose model allowlist holds free models only. The app never sends this key to a paid model, and the
  guardrail is a second lock on OpenRouter's side.

If answers fail with "no endpoints found", open the account's privacy settings and allow free endpoints.
Free providers may log or train on what visitors type.

### 2. Deploy on Streamlit Community Cloud (free)

The host needs admin rights on the GitHub repository it deploys from, so either the owner of
`EtzionR/Corpus2GeoRAG` does this, or a team member does it from their own fork. Any branch that holds this
code works; it doesn't have to be `main`.

1. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Choose the repository and the branch, and set the main file path to `ui/app.py`.
3. Open **Advanced settings**. Python version: 3.12. In **Secrets** paste one line:

   ```toml
   OPENROUTER_FREE_API_KEY = "sk-or-v1-..."
   ```

   **Never put `OPENROUTER_API_KEY` in the Secrets.** That name is for a paying key on a private computer.
4. Deploy. The first start installs the packages and takes several minutes.

### 3. Check before sharing the link

- The sidebar shows **LIVE GEORAG AGENT · FREE MODEL** and an empty box "Your own OpenRouter key (optional)".
- Ask "Where is Kyiv?". The first question also loads the graph (about 15 seconds).
- On https://openrouter.ai/activity the requests show free models and $0.

## Good to know

- **Memory:** the loaded graph takes about 1.5 GB; Community Cloud allows about 2.7 GB. Loading it used to peak at
  3.0 GB, and the host stopped the app while it started. The graph file is now read in pieces
  (`AgentRag/big_json.py`, peak 1.5 GB), and only one load runs at a time.
- **Sleep:** an app with no visits for 12 hours goes to sleep. The next visitor clicks a button to wake it
  and waits a few minutes.
- **Updates:** the hosted app follows the branch it was deployed from.
- **Not tried yet:** the deployment itself on Community Cloud, and several visitors asking at the same moment.
  Everything else here was tested on a PC in public mode, started from the repository root as the host does.

## Where the code is

- `AgentRag/agent.py`: `FREE_KEY_NAME`, `FREE_MODELS`, `is_free()`, the free client with its 30-second cut-off.
- `AgentRag/georag_agent.py`, `AgentRag/pipeline.py`: no automatic digging and no LLM place check on the free key.
- `AgentRag/big_json.py`, used by `AgentRag/graph_index.py`: reads the graph file in pieces.
- `ui/geo_agent.py`: `is_public_mode()`; only a visitor's own key is passed to the agent.
- `ui/app.py`: `initial_openrouter_key()` and the sidebar key box.
- Tests: `AgentRag/tests/test_public_link.py`, `AgentRag/tests/test_big_json.py`, and `TestPublicWebLinkMode` in `ui/test_app.py`.
