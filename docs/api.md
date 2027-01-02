# HTTP API

`larch serve` runs a local server that speaks the OpenAI and Anthropic APIs, so existing clients and
SDKs can use a model on your GPU. This page lists the endpoints, the request fields Larch supports
and how authentication works.

## Start the server

```sh
larch serve -m model.gguf
```

It listens on `127.0.0.1:8080`. `--host` and `--port` change that; see
[Remote access](#remote-access) before you listen on anything other than localhost. Opening
`http://127.0.0.1:8080` in a browser shows which model it serves. OpenAI clients may use the base
URL with or without `/v1`.

Unless you set one with `--set max_context=N`, `larch serve` sizes the context to your machine: it
takes the model's own context (up to 1,048,576 tokens) when the memory left after the weights holds
it, and otherwise the largest context, in 1,024-token steps, that fits without slowing decoding.
Agent clients such as Claude Code send 10,000 to 20,000 tokens of system prompt and tools before the
conversation starts, so it keeps at least 32,768 where it can: a mixture-of-experts model short of
memory moves expert layers to host memory for that much, which can slow decoding on a small GPU, and
a model that still does not fit halves down to 8,192. On NVIDIA and AMD cards it grows to 32,768 at
most for now, since their decode attention is not yet tuned for wider windows; `--set max_context=N`
still goes past it. The ready line prints the context it got. `--set max_context=8192` keeps the old
plan. Explicit windows above 32,768 default to one seat (override with `--seats` or
`--set max_batch_seqs`). If a chosen window cannot fit, the strict server reports how to recover;
add `--fit-context` to retry smaller windows down to 32,768 instead. The terminal prints each
memory refusal with the required and available memory, the next attempted window, and a warning
with the requested and actual context before `larch: ready`. Retries stop early if reducing the
window does not reduce the required memory. If loading still fails, the server
prints the error and exits nonzero (78); it does not report Ready or leave a listener running.
For example:

```sh
larch serve -m model.gguf --seats 1 --set max_context=262144 --fit-context
larch launch claude --port 8080 # in another terminal, once the server is ready
```

The launcher reads the actual `context_length` from `/v1/models`, including after a fallback or a
model training-context clamp; never configure a client from the requested context alone.

## Endpoints

| Method | Path | API | Notes |
|---|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI | Streaming, tools, JSON output, images |
| `POST` | `/v1/responses` | OpenAI | The Responses API, for Codex CLI. Streaming, tools, JSON output, images |
| `POST` | `/v1/completions` | OpenAI | Plain text completion |
| `GET` | `/v1/models` | OpenAI | Lists the one loaded model, with its context as `context_length` (and `max_model_len`) |
| `GET` | `/v1/models/{name}` | OpenAI | The loaded model, whatever the name |
| `POST` | `/v1/messages` | Anthropic | Streaming, tools, JSON output |
| `POST` | `/v1/messages/count_tokens` | Anthropic | Counts the prompt's tokens |
| `GET` | `/health` | Larch | Needs no key |
| `GET` | `/api/status` | Larch | Engine status and telemetry |

## Examples

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Name three larch species."}],
)
print(reply.choices[0].message.content)
```

The `model` field is required by the SDK but Larch ignores it and uses the loaded model.

### Anthropic Python SDK

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8080", api_key="unused")
reply = client.messages.create(
    model="local",
    max_tokens=256,
    messages=[{"role": "user", "content": "Name three larch species."}],
)
print(reply.content[0].text)
```

### curl, streaming

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream": true, "messages": [{"role": "user", "content": "Count to five."}]}'
```

If a client hangs with no reply, it may be sending local requests through an HTTP proxy. Set
`NO_PROXY=127.0.0.1,localhost` in its environment.

## Supported request fields

Larch ignores fields it doesn't know. That includes `top_k`, `min_p`, `repeat_penalty` and `logit_bias` on the OpenAI
endpoints: set the `top_k_default` and `repeat_penalty_default` [knobs](configuration.md#knobs) when you start the server
instead. The fields listed as refused below return a `400` error that says why.

A sampling field you leave out takes the knob's value (temperature 0.7, `top_p` 0.95 and `top_k` 40 unless you change
them), not OpenAI's or Anthropic's default.

### `/v1/chat/completions`

| Field | Support |
|---|---|
| `messages` | Yes. Text, and `image_url` parts in user messages and tool results when a projector is loaded (see [Images](#images)). |
| `stream`, `stream_options.include_usage` | Yes |
| `max_tokens`, `max_completion_tokens` | Yes. A value larger than the context allows is treated as no limit |
| `temperature`, `top_p`, `seed`, `stop` | Yes |
| `tools`, `tool_choice` | Yes, when the model has a tool-call format. `tool_choice` may be `auto`, `none`, `required` or a named function |
| `parallel_tool_calls` | `false` allows one tool call for each answer |
| `response_format` | `text`, `json_object` and `json_schema` |
| `n` | Only `1` |
| `logprobs` | Refused: not supported yet |
| `frequency_penalty`, `presence_penalty` | Refused unless `0`. Use the `repeat_penalty_default` knob instead |
| `reasoning_effort`, `chat_template_kwargs.enable_thinking`, `think` | Turn thinking on or off for a model that thinks. `reasoning_effort: "none"` is off; any other effort is on. Unset, the model thinks as its chat template does by default. On a model whose template reads only an effort (Inkling 2), off renders effort "none" (level 0), also for `enable_thinking: false`, which llama-server passes to that template unread, so it thinks there at its default 0.9 |
| `ignore_eos` | Yes, as in llama-server: the answer runs to `max_tokens`. For load tests. Refused with a forced tool call or a JSON answer; under `--tool-grammar`, tool calls under `auto` then run without the call grammar |

A thinking model's reasoning streams as `reasoning_content` deltas, and a non-streamed answer
carries it in `message.reasoning_content`. It is never part of `content`.

### `/v1/responses`

The same model, tools and thinking as `/v1/chat/completions`, in the Responses API's shape.

| Field | Support |
|---|---|
| `input` | A string, or a list of items: `message` (text, and `input_image` in user messages), `function_call`, `function_call_output` (text, and `input_image` parts a function returns; see [Images](#images)). On a model that thinks, a `reasoning` item's text (its `reasoning_text` content, else its summary) goes back as the next assistant message's reasoning, which the chat template shows for the turns since the last user message; elsewhere it is left out |
| `instructions` | Yes, as the system prompt |
| `tools` | `function` tools (`name`, `description`, `parameters`), also inside a `namespace` tool, which is how Codex sends the tools of an MCP server. A call to one names its `namespace`. Other tool types (`web_search`, `local_shell`, `custom`) are left out, with a line in serve's log, so the model never sees them |
| `tool_choice` | `auto`, `none`, `required` or `{"type": "function", "name": ...}` |
| `max_output_tokens`, `temperature`, `top_p`, `stream` | Yes |
| `reasoning.effort` | `"none"` turns thinking off; any other effort turns it on |
| `text.format` | `text`, `json_object` and `json_schema` |
| `ignore_eos` | As for chat |
| `store` | Accepted, but nothing is stored: every response says `"store": false` |
| `previous_response_id` | Refused: send the whole conversation as `input` |

The output holds a `reasoning` item (its text in `content` as `reasoning_text`) when the model
thought, a `message` with `output_text`, and a `function_call` item per call. A streamed response
sends `response.created`, `response.in_progress`, then for each item `response.output_item.added`,
its text as `response.output_text.delta` (or `response.reasoning_text.delta`) or a call's
`response.function_call_arguments.delta` and `.done`, then `response.output_item.done`, and ends
with `response.completed`, `response.incomplete` (the cap ended it) or `response.failed`.
`usage.input_tokens_details.cached_tokens` counts the prompt tokens reused from the cache.

Codex CLI reaches it through a provider in `~/.codex/config.toml`:

```toml
model = "local"
model_provider = "larch"

[model_providers.larch]
name = "Larch"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

### `/v1/completions`

`prompt` (a string, one string in an array, or token ids), `stream`, `max_tokens`, `temperature`,
`top_p`, `seed`, `stop` and `ignore_eos`. `logprobs`, `echo` and `suffix` are refused.

### `/v1/messages`

`messages` (text, and `image` blocks with a `base64` source in user messages), `system`,
`max_tokens` (required), `stream`, `temperature`, `top_p`, `top_k`, `stop_sequences`, `tools`,
`tool_choice` (with `disable_parallel_tool_use`), `output_config.format` (or the older
`output_format`) for JSON output, and `ignore_eos`.

A `tool_result` may hold text, `image` blocks (see [Images](#images)) and `tool_reference` blocks. A
tool with `"defer_loading": true` stays out of the prompt until a `tool_reference` names it, so a
client's tool search works and the prompt before it stays cached.

`thinking` works as in Anthropic's API: with no `thinking` field the model does not think, and
`{"type": "enabled"}` or `{"type": "adaptive"}` turns it on. The reasoning comes back as a
`thinking` block before the answer, with an empty `signature`, unless the request sets
`"display": "omitted"`. `budget_tokens` is accepted and ignored. A `thinking` block sent back in an
assistant message is left out of the prompt.

`larch serve --thinking on` or `--thinking off` sets the default for requests to either API that
do not choose.

## Errors

| Status | Meaning |
|---|---|
| `400` | A field Larch refuses, or a prompt longer than the context |
| `401` | The key is missing or wrong |
| `403` | The server has no key, and the request's `Host` or `Origin` is not this machine |
| `404` | No such endpoint |
| `411` | The body was sent in chunks, without `Content-Length` |
| `413` | The request body is over 32 MiB, images included |
| `429` | The queue is full (the `max_waiting` knob) |
| `431` | The request head is too large or incomplete |
| `500` | Any other engine error |
| `503` | The engine is loading or restarting |

## Images

Start the server with the model's vision projector to send images:

```sh
larch serve -m model.gguf --mmproj mmproj.gguf
```

Images go in user messages and tool results, inline as base64: a `data:` URL in OpenAI's `image_url` part or the
Responses API's `input_image`, or a `base64` source in an Anthropic `image` block. Larch fetches no
URLs, so a link to an image is refused, and without a projector an image in a user message is
refused with a `400` that says so. In a tool result, an image or a document that the model can't be
shown becomes a short note in its place, so an agent that takes a screenshot or opens a PDF keeps
its session. A request may be up to 32 MiB. On a Mac, `--mmproj` is refused for now, as the app keeps vision off there until it
is checked against llama.cpp. A request with images runs outside the conversations Larch keeps between requests,
so on a hybrid model (one with recurrent state) it reads its whole prompt again.

## Status

`GET /api/status` reports the deployment, health, traffic and knobs. In `model`,
`full_context_chats` is how many chats of the full context fit in memory at once. `max_seqs` is the
same number under its older name: it is not how many chats are answered at once, which is the
`max_batch_seqs` knob. In `traffic`, `agg_tok_s` counts every token generated, those of cancelled
answers too. The `load` object is there from the start, with `kv_util` null until the first
request, and counts running and waiting requests. It also counts
the parked KV blocks the engine has taken back for other requests since start
(`parked_reclaimed`, a lower bound: it sums the samples the status reader saw), the requests that started a new conversation (`new_conversations`), the
running requests that gave way to others (`preemptions`) and the tokens computed again because of
them (`recomputed_tokens`), and the prefix cache's `prefix_cache_lookups`, `prefix_cache_hits` and
`prefix_cache_reused_tokens`.

`POST /api/memory-plan` with `{"plan": "behind"}` sizes the model to the memory the other apps leave
now, `"front"` lets it take all it can, and `"off"` leaves adaptive mode. It answers once the model
serves again. No request is refused meanwhile, except one longer than the new context: replies under way pause, for about 2 seconds on a 35B
mixture-of-experts model on a 24 GB Mac, and go on from the same word, new ones wait, and `GET /health`
stays 200 with the status `switching`. A newer call replaces one still waiting, which gets a 409. The reply names the
`plan` that runs and the one `asked` for, which differ where the model did not fit it. The first plan
holds an automatic context to 32,768 tokens; chats under way that are longer keep what they need.
On a Mac with 16 GB of memory or less `"front"` runs as `"behind"`, and both fields say so: a large model
could leave the other apps too little memory under it. Adaptive mode works on a Mac only for now: on Windows and
Linux `"front"` and `"behind"` get a 400.

`larch serve --adaptive` (and `larch launch <agent> --adaptive`) does this by itself, as the app does: it starts under
`behind`, gives memory back when the other apps want more, and takes some again when they leave it, but not on
battery. `off` asked for here ends that, and so does `front` on a Mac with more than 16 GB; `behind` begins it again.

The `memory_plan` object of `GET /api/status` reports adaptive mode (`larch serve --adaptive`, `POST /api/memory-plan`):

| Field | Meaning |
|---|---|
| `plan` | The plan the engine runs: `"front"`, `"behind"`, or null for none |
| `asked` | The plan the start or the last switch asked for. It differs from `plan` when the model did not fit it |
| `budget_bytes` | The bytes the plan lets the engine hold; null without a plan |
| `store_share` | The share (0 to 1) of an MoE's experts the SSD store keeps in memory; null without the store |
| `switching` | True while a switch reloads the engine. The three `prefix_cache_` counts keep their last values meanwhile |
| `switched_at_ms` | When the last switch ended, in Unix ms; null before one |
| `switch_ms` | How long it took, the requests it waited for included; null before one |

## Authentication

By default the server needs no key and accepts requests only from this machine. It refuses a request
whose `Host` isn't a loopback name or whose `Origin` is another website, so a web page you visit
can't use it. It sends no CORS headers, so a page served from your own machine can't read its answers either: call it from a
program or your page's own server, not from a browser script.

Set `LARCH_API_KEY` to require a key:

```sh
LARCH_API_KEY=choose-a-long-random-string larch serve -m model.gguf
```

Clients send it as `Authorization: Bearer <key>` or `x-api-key: <key>`. When a client sends both,
one of them has to hold the key. `/health` stays open.

## Remote access

`larch serve` refuses to listen on a non-loopback address unless `LARCH_API_KEY` is set. Even with a
key, the server speaks plain HTTP, has no connection limit and has one shared key for everyone. To
use it from another machine, put it behind a reverse proxy that adds TLS and limits connections. See
[SECURITY.md](../SECURITY.md#larch-serve-boundaries).
