# The agent

The agent lets the model use tools: read and write files in folders you allow, search the web,
remember things between chats and call MCP servers. It runs in the desktop app
and as the `larch-agent` command. It is a preview, so its settings may change.

## Start a chat with tools

In the app, every chat has the agent. From a terminal:

```sh
larch-agent chat -m Qwen_Qwen3.5-9B-Q4_K_M.gguf --allow ~/Projects/notes
```

`-m` takes a path, or the name of a file in the `models` folder of your data directory.

`--allow` names a folder the tools may read and write. Repeat it for more folders. Without it, the
file tools see only the folders listed in [the agent's settings](configuration.md#agent-settings).

## The agent asks before it changes anything

Each kind of tool has its own rule:

| Kind | Examples | Asks first |
|---|---|---|
| Reads | Reading files, searching the web, recalling memory | No, except for a web address you haven't seen, once the chat has read outside content |
| Changes on this computer | Writing a file | Every time |
| Saving to memory | `remember` | No, while the chat has read nothing but your messages and memory. After that, every time |
| Deleting from memory | `forget` | Every time |
| Changes outside this computer | An MCP tool that sends a message or edits a remote document | Every time, in a chat or a task. A task can also use only the servers you trusted when you saved it |

An MCP server says itself which of its tools only read. Larch believes it, and runs a tool without asking when the server marks
it read-only and not open to the outside world. Any other tool asks.

Outside content is anything from beyond your control, such as a web page, an MCP result or a line of your mail or
documents that memory recall found among the Dashboard's entries. Once a chat has read some, every change asks for the
rest of that chat, including saving to memory. That stops a web page or a message from telling the model to change things on
your behalf.

In the app, requests show under **Needs you** and in the chat, with **Allow** (**Save** for a file) and **No**. In the
terminal you answer `y` or `n`. Every request and its outcome are written to the audit log, `agent/log/<date>.jsonl` in your
data directory.

## Tools

| Tool | What it does | Goes online |
|---|---|---|
| `list_dir`, `read_file`, `find_files`, `search_files` | Read files in allowed folders | No |
| `write_file` | Write a file in an allowed folder, after you approve | No |
| `remember`, `recall`, `forget` | Keep short notes about you between chats | No |
| `ask_docs` | Answer from documents; see [Documents](documents.md) | No |
| `read_papers` | Summarise papers from files or links | Yes, when you give it a link |
| `web_answer`, `research` | Search the web, read pages and answer with citations | Yes |
| `changed_files`, `diff_file`, `show_file`, `log` | Read a git repository. Off unless `git_tools = true` | No |
| MCP tools | Whatever the MCP servers you added provide | Depends on the server |

## Web search

With no keys set, `web_answer` and `research` search DuckDuckGo and Mojeek, two at a time for most queries, and use the first
good list. If you add a key for Brave, Serper, Tavily or Exa in the settings, that provider is asked first; if it fails or
finds nothing, Larch goes on to DuckDuckGo and Mojeek.

Your search query goes to those providers, and each page the agent reads is fetched from its site, from your computer. The
model decides when to search: it can do so in any chat, without asking you, when a question needs current facts or it doesn't
know the answer. **Research** always searches. To keep one message off the web in the app, press **Write** before you send
it (shown while **Settings > General > Advanced** is off). Tasks use the web by default; to stop them, turn off **Let tasks use the web** in the new-task form. It is one switch for
all tasks.

## Changing code from the terminal

The desktop app does not run code or tests in this release. From a terminal, `larch-agent code` can change a project. It is
experimental:

```sh
larch-agent code -m model.gguf --repo ~/Projects/app "Fix the failing test"
```

It works in the folder itself, after saving a checkpoint commit on a branch of its own. It asks before each edit and command
unless you have allowed it for that folder, and at the end shows the diff and offers to undo it. With `--isolated` it works in
a separate copy and asks before it merges.

The commands it runs are confined:

- no network,
- writes only inside that folder and a private temporary folder,
- limits on CPU time and number of processes, and on memory except on a Mac,
- the whole process group is killed on timeout.

On Linux and macOS they can still read any file your account can. On Windows they can read only that folder, the temporary folder
and your toolchains, and you must first run `larch-agent sandbox-setup` once from an administrator prompt. Linux uses `unshare`, Landlock, seccomp and `prlimit`. macOS uses
`sandbox-exec`. Windows uses an AppContainer and a Job Object. If the sandbox can't start, the command doesn't run, and the
agent reports why instead. Ubuntu 23.10 and later block it until you allow unprivileged user namespaces.

## MCP servers

Add servers in the app under **Tools > MCP tools**: search the MCP registry, or use **Add your own server** with a command or a
URL. Larch supports servers over stdio and HTTP, including servers that sign in with OAuth. Their tools work in the app's chats
and tasks, not in `larch-agent chat`. **Connect an app** at the
top of that page installs an app's own server from the MCP registry in one click and opens its
sign-in; it starts untrusted, so tasks that run without you can't use it until you trust it.

An MCP tool's arguments go to that server. A remote server sees what the model sends it, so only
add servers you trust.

Larch can also be an MCP server for other apps, such as a coding assistant: `larch-agent mcp` serves
the agent's tools on your GPU. Its clients can read the folders you name with `--allow`, write only inside the one folder you name
with `--write`, and use the web only with `--web`.

## Memory

Larch remembers short facts about you, like your name or the project you're on, and uses them in
later chats. Facts get saved two ways:

- The model calls `remember` during a chat. You see the call in the chat.
- After each turn, the loaded model reads your message in the background and saves any lasting
  facts in it. This is on by default; set `memory_capture = false` in the agent's `config.toml` to
  turn it off.

`recall` also searches what the [Dashboard](dashboard.md) kept: each payment, bill or income with
its date and the line it came from, so "how much does my employer pay me?" finds the pay once a
fact says who your employer is ("Tallowbrook Analytics is my employer"). Those entries are ranked
apart from your facts, notes and past chats, so they never change how those come up, and a search
of past chats alone never reads them.

Memory is a set of plain files in `agent/memory` in your data directory. You can read, edit or delete them with any text
editor, or under **Settings > Memory** when **Settings > General > Advanced** is on, and `forget` works from any chat.
**Settings > Privacy > Memory** turns memory off. The model can use a remembered fact in a web search or in what it sends an MCP
server.

## Limits

- How well the agent picks tools depends on the model. From a source checkout, `larch-agent bench` measures how often a
  model picks the right tool, on your machine.
- The agent is a preview. Review what it wants to write or run before you allow it.
