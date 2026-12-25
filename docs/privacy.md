# Privacy and network

The model runs on your computer, and your chats, documents and memory stay on its disk. This page
lists every case where Larch connects to the internet, what it sends and how to avoid it.

Larch sends no usage data, crash reports or analytics. The engine's performance telemetry stays in
memory on your machine, where `larch chat`'s `/status` and the app read it.

## When Larch goes online

| When | Connects to | Sends | To avoid it |
|---|---|---|---|
| You run the installer, or `larch-setup update` | `github.com`, `raw.githubusercontent.com` | Standard HTTPS requests for release files | Install from source |
| The installed app checks for updates, 30 seconds after launch and once a day | `raw.githubusercontent.com`, `github.com` | Requests for the signed release list, through Larch Setup | Turn off **Settings > General > Check for updates** |
| You open **Models > Discover**, search there, or download a model in the app | `huggingface.co`, or the Hub set by `LARCH_HF_ENDPOINT` or in **Settings > Advanced** | Your search words and the names of the models shown or downloaded. `HF_TOKEN`, or the token saved in **Settings > Advanced** for that Hub, if you set one, unless the Hub is on plain http and isn't this computer | Download GGUF files yourself and pass them with `-m` |
| You download a model with `larch-setup model get` | `huggingface.co` | The model's name; no token | Download GGUF files yourself and pass them with `-m` |
| The agent searches the web. In any chat the model can decide to, without asking; **Research** always does. Tasks can too | DuckDuckGo and Mojeek, often both for one search. With a key for Brave, Serper, Tavily or Exa: that provider first, then DuckDuckGo and Mojeek if it fails or finds nothing | The search query, which the model writes and can include words from your chat. A provider's key goes to that provider only | In the app, press **Write** (shown while **Settings > General > Advanced** is off) for a message that must not search. For tasks, turn off **Let tasks use the web** in the new-task form |
| The agent reads a web page or a link you gave it, such as an arXiv paper | The page's site | A normal page request | As above, and attach the file yourself |
| You open **Tools**, search for MCP servers there, or click **Connect** on an app | `registry.modelcontextprotocol.io`, the official MCP registry | Your search words, or the registry name of the app you connect | Don't open **Tools > MCP tools** |
| A remote MCP server you added is on | That server, and its sign-in service | A connection when the app starts, your sign-in, and the arguments of each tool it runs, which the model writes and can include text from your chat | Turn the server off, or only add servers you trust |
| A local MCP server you added is on | Whatever that program contacts. One started with `npx` or `uvx` may be downloaded from npm or PyPI | Decided by that program | Turn the server off |
| An MCP tool needs a GitHub project as owner/name and the model has only a name | `api.github.com` | That name | Turn that server off |
| The dashboard refreshes a connected app you added to it | That app's MCP server | The arguments of its list and read tools: which list to give (your private pages) and the address of each page whose title names a money document. The pages' text comes back and is read on your computer | Don't add connected apps to the dashboard |

GitHub and Hugging Face send large downloads on to their own file servers, so those addresses are contacted too.

Every request goes from your computer directly to that host. None of them pass through a server run
by Arkaya Labs.

Requests carry a short `User-Agent` that names Larch or the HTTP library it uses, such as `larch/0.1.5`,
`larch-iris/0.0.0` with this repository's address (web search) or `ureq/2` (MCP servers). None of them holds your name, an
account or an ID for your machine. As with any request, the site sees your IP address.

## Working fully offline

Larch works with no network once it's installed and has a model:

1. Download the GGUF files you want while you're online.
2. Don't use **Research** or remote MCP servers. A chat can still try to search the web; with no network the search fails and
   the chat says so.

Chat, documents, memory, the Dashboard's folders and mail exports, tasks with the web turned off,
and `larch serve` all work offline.

## What's stored on disk

Your data directory ([where it is](configuration.md#where-data-is-kept)) holds chat transcripts,
agent memory, the document cache, copies of the web pages the agent read, a log of your web searches, the agent's audit log,
your tasks' goals and results, and the MCP servers you added with their sign-ins. They aren't encrypted by Larch; they're protected by your user account like your other
files. `larch-setup uninstall --purge` deletes them, with your models and settings, and so does
**Also delete my models, chats and memory** in Larch Setup's Uninstall.

The Dashboard keeps what it read from your statements, bills and mail in the `dashboard` folder
there: each amount with the line of your document it came from. `--purge` names each of its files in
the plan and deletes them only if you answer yes; with `--yes`, and in Larch Setup's Uninstall, it
keeps them, but always deletes the text of the PDFs it read. Delete the folder yourself to clear it at once.

## The local server

`larch serve` listens only on `127.0.0.1` by default and refuses requests from web pages. See
[HTTP API](api.md#authentication) and [SECURITY.md](../SECURITY.md) before exposing it on a network.
