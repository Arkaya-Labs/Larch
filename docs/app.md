# The desktop app

The app puts chat, documents, tasks and your models in one window. It runs the same engine as the
`larch` command, in the same process, so nothing runs in the background when the app is closed. It
is a preview.

![The Home screen, with the app's sample data](assets/app-home-light.png#gh-light-mode-only)
![The Home screen, with the app's sample data](assets/app-home-dark.png#gh-dark-mode-only)

## The sidebar

| Item | What's there |
|---|---|
| **Home** | Start a chat, see what needs your approval, pick up the last chat, and check GPU memory |
| **Dashboard** | A month of your money from the statements, bills, receipts and mail you add, each figure with the lines it came from. See [Dashboard](dashboard.md) |
| **Chats** | Every saved chat. Rename, pin or archive them |
| **Tasks** | Jobs with a goal and steps that Larch works through, once or on chosen days and times while the app is open |
| **Models** | The models you have, new ones to download, and what fits on this computer |
| **Tools** | **MCP tools**: add MCP servers. **Connect apps**: commands that let other programs use the model |
| **Settings** | Appearance, memory, the assistant's behaviour and engine options |

The status card at the bottom of the sidebar shows the loaded model and its speed. The small tree in
a chat is the assistant: it turns gold from the bottom while it works and its top tier turns
ember when it needs you. Every state is also written in words beside it.

## Chats

Type in the box at the bottom. The buttons under it add context to the next message:

| Button | Effect |
|---|---|
| **+ Attach** | Add files or a folder. See [Documents](documents.md) |
| **Research** | Search the web, read several sources and write a report with citations |
| **Write** | Answer without the web tools for this message. When **Settings > General > Advanced** is on, **Code** takes its place |
| **Code** | Pick a folder to work in. The message is an ordinary chat turn in that folder: the agent reads the files and asks before each write. The app does not run code or tests in this release |

Without **Write**, the model can search the web by itself when a question needs it. See
[Web search](agent.md#web-search).

When the agent wants to write a file or change something through an MCP server, the chat pauses and the request appears in
**Needs you** on Home and in the chat.

### Files beside the chat

A file Larch wrote shows as a card under the steps that wrote it. Click the card, or the name of a
file you attached, to open it in a panel beside the chat; in a narrow window the panel lies over the
chat.

| File | How it shows |
|---|---|
| Code and other text | Numbered lines. Drag to select, `Ctrl C` to copy; **Copy** takes all that is shown |
| Markdown under 64 KB | Laid out as a reply is |
| PNG, JPEG, WebP, GIF, BMP, TIFF, SVG | The picture, fitted to the panel. A GIF shows its first frame |
| A PDF or another document you attached | The text Larch read from it |

Nothing is read until you open a file, and the model reads nothing because you opened one. A text
file shows its first 2 MB. **Copy** takes the text as shown, not the file's bytes: lines are joined
with a line feed, without a final one, and bytes that are not UTF-8 are copied as the mark shown
for them. Only an ordinary file is opened, never a pipe or a device. There are no syntax colours yet. An open file is read again when Larch
writes to it and when the window comes back to the front. A drawing's own words use your system's
fonts, and pictures inside an SVG do not show.

**Edit** turns a text file of up to 64 KB into a plain editor, with lines wrapped and no line
numbers. **Save** (`Ctrl S`) replaces the file through a temporary copy, so a save that fails leaves
the old file whole, and keeps its line endings. Larch never saves a file in a `.git` folder or its
own data folder. A file that is not exact UTF-8 text, or that mixes line endings, stays read only.

A save first compares the file with the text you began from, and Larch's own tools cannot write
between that check and the save. If the file holds anything else, or is gone, nothing is written
until you pick **Reload** or **Save mine**. Reload replaces what you typed only once the file has
loaded; if it cannot be loaded, your text stays. Save mine writes your text over whatever is there,
and writes the file again if it is gone. Another program that writes the file in the instant between
the check and the save is not noticed, and its change is replaced.

Changes that are not saved are never dropped without asking, and an edit stays with its chat:
closing the panel, opening another file or chat, going to Home or another page, starting a new chat
and deleting the chat all stop until you save or discard, and quitting and closing the window ask
first. An edit that a shutdown cuts off is kept in the `unsaved` folder of the app's data folder. The Tab key
does not type a tab.

To ask about part of a file, select lines in the panel and click **Add to next message**. The
lines show above the message box as a chip naming the file and the line numbers; its **×** takes
it off again. They are sent ahead of what you type, with the file's path, so the model sees exactly
those lines: you can add up to 8 parts to a message, each up to 16,000 bytes. The part is the text
as the panel shows it, blank lines and spaces included: for a text file that is the file's own
characters, and for a laid-out Markdown page or a document it is the words as laid out, not the
source. If a message is refused, its parts come back to the chat it was written in, ahead of any you
picked meanwhile.

In the chat, a sent part shows as a chip on your message. Click it to read or copy the text as it
was sent, which the file may no longer hold; **Open current file** there opens the file as it is
now. Only a part added this way becomes a chip: text you type or paste is always shown as your
text, whatever it looks like.

On a picture or a drawing, drag a box and click **Add region to next message**: that part joins the
message as an image of its own, with the same **×** and the same limits as any image you add (8 a
message), and it needs a model that can see images. The box clears once its part is with the
message, and stays if it was refused. A click on the picture clears it too.

When GPU memory is short, an idle chat's working memory (its KV cache) moves to unnamed files in the
`spill` folder of the app's data folder, so its next message does not read the whole chat again.
The files are not encrypted, and they are deleted when the chat comes back or the app closes. Set
`LARCH_KV_SPILL_BYTES=0` to turn this off (see [Configuration](configuration.md#environment-variables)).

## Models

**Library** lists the models on disk. **Discover** searches Hugging Face; each result shows whether it
fits your GPU before you download it. **This computer** (shown when **Settings > General > Advanced** is on) shows the GPU, its memory, and how the loaded
model uses it: weights, chats and free space.

On a computer with no model yet, Home offers up to three that suit its GPU, each with a **Download**
button, and **Add a folder** for GGUF files you already have. The first model you download loads by
itself.

When the app starts it loads the model you used last. If you have used none, it loads the one model Larch
downloaded that fits; with several, you pick. A message you send while a model loads waits for it and goes out
when the model is ready. If the load fails, the message is back in the box with the reason.

Switching models unloads the current one first. Chats keep their history but start a fresh context.

A chat's context is as long as the GPU memory holds beside the model, up to the model's own length. In
[adaptive mode](#memory-beside-your-other-apps), which is on by default on a Mac, it is usually 32,768
tokens at most, as on NVIDIA and AMD cards for now, and it can shrink or grow when Larch changes size.
With adaptive mode off, Qwen 4 35B on a 24 GB Mac gets about 47,000 tokens, and Larch reads the free
memory once, as the model loads: if other programs take memory later, the context stays as it is. When a
chat nears its context, the assistant sums up the older messages and goes on; the chat itself keeps them
all, but for their pictures. Helpers that read pages or document sections still run several at once,
sized by what each one asks for and what the chats running hold. When they need more memory than is
free, a waiting chat's memory moves to disk and comes back for its next turn, while the disk has the
room (a quarter of the disk's free space past 10 GiB, at most 32 GiB, in the app's data folder); if
it does not, or a write fails, that chat's history is read again on its next turn.

To keep a fixed context, pick one under **Settings › Advanced › Context window** (8K, 16K, 32K or
a number of tokens you type) and restart the app; **Auto** goes back to sizing it by free memory.
It is saved as `"max_context"` in `settings.json` in the app's data folder. The model caps it at
its training window and retries smaller contexts on memory refusal. Advanced shows the actual
loaded window; choose Auto and restart if the model still cannot load. The Connect apps Start
command uses the saved request only above 32,768 tokens, with serve's long-window seat default and
memory fallback. Smaller in-app presets and Auto leave the separate API server to size its context
and seats automatically. The Claude Code command uses `larch launch` to read the actual server window before starting the agent.

### Memory beside your other apps

On a Mac, **adaptive mode** is on by default: Larch uses only the memory your other apps do not need,
so that they stay fast while a model works. When they want more, Larch gives some back, and when they
leave some, it takes it again, also during a task of several hours. A change of size pauses a reply for a
few seconds, and the reply goes on where it was.

A model has a smallest size, about 8 GB for Qwen 4 35B, and Larch cannot give back more than what it holds
above that while the model works. On a Mac with 16 GB that model may start at its smallest size: if your
other apps slow down, close some of them or stop the reply. Its context there is 32,768 tokens at most,
also when **Settings › Advanced** asks for more. Keep adaptive mode on for it: without it, the model can take more
memory than such a Mac has.

It costs speed only where memory is short. A model that fits answers as fast as without it. A
Qwen mixture-of-experts model that does not fit, such as Qwen 4 35B on a 24 GB Mac, reads parts of itself
from the disk and answers slower, the more your other apps hold. Any other model that does not fit takes
the memory it needs, and your other apps can slow down. There is less room for text too: a long chat is
summed up sooner, and a [long document](documents.md#long-documents) is read by section more often.

**Settings › General › Adaptive mode** turns it off and on (`Cmd Alt A` too) and says what it is doing.
Off, Larch keeps all the memory it can use: a large model answers faster, and your other apps can slow
down badly. Name the apps you use for calls there, as the Finder shows them (`zoom.us`, `Microsoft Teams`),
and Larch does not grow by itself while one of them is open. It does not on battery either.

While a reply or a task runs on mains power, adaptive mode keeps the Mac from going to sleep by itself. The
screen still turns off, and closing the lid still puts the Mac to sleep.

`larch serve` and `larch launch` do the same with `--adaptive` (see [API](api.md)). Adaptive mode works on a
Mac only for now: on Windows and Linux Larch does not read yet what the other apps hold.

### Faster on this computer

Some models are larger than the GPU. For those Larch knows how to speed up, the model's card offers
**Faster on this computer** on an NVIDIA GPU that cannot hold the whole file. **Make it faster** writes
a second copy of the model in which the experts it rarely uses are stored in less detail, so all of
it fits on the GPU. Quality is slightly lower; the copy takes a few minutes and about 17 GB of disk
for the 35B, in Larch's data folder (on Windows usually the system drive), not the model's folder. Chats keep running on the original meanwhile, and the app switches to the copy when it is
ready. **Use the original** switches back. The original file is never changed.

![The faster version on a model card: offered, being made, and in use](assets/app-faster-light.png#gh-light-mode-only)
![The faster version on a model card: offered, being made, and in use](assets/app-faster-dark.png#gh-dark-mode-only)

After switching, the app checks that the copy loaded entirely on the GPU. If another program holds
too much GPU memory for that, the copy would run slower than the original, so the app loads the
original again and keeps the copy for later. Deleting a model deletes its faster copy too.

## Tasks

A task has a goal and, if you like, your own steps. Each step asks Larch to do something with what the earlier steps found. With
no steps, Larch plans them from the goal. Steps can search the web and read from MCP servers you trust; they can't read your
folders yet. A step that changes something on such a server waits for your approval first.

Press **Save task**, then **Start** to run it once. To repeat it, add your own steps, pick days and a time, and press **Save
schedule**. A new schedule is saved off, so press **Turn on** on its page, which also has **Run now**.
Tasks run only while the app is open and a model is loaded. A task that needs you stops and waits in **Needs you**.

## Keyboard

On macOS use `Cmd` where this table says `Ctrl`.

| Keys | Action |
|---|---|
| `Ctrl N` | New chat |
| `Ctrl L` | Go to the message box |
| `Enter` / `Shift Enter` | Send / new line |
| `Ctrl .` | Stop the reply |
| `Ctrl 1` … `Ctrl 5` | Home, Chats, Tasks, Models, Tools |
| `Ctrl 6` | Dashboard |
| `Ctrl ,` | Settings |
| `Ctrl Alt A` | On a Mac: [adaptive mode](#memory-beside-your-other-apps) on or off |
| `Ctrl S` | Save the file you are editing beside a chat |
| `Ctrl Z` / `Ctrl Shift Z` | Undo / redo in a text field |
| `Esc` | Close a popover or dialog |
| `Ctrl Q` | Quit. It asks first while a reply, a task or a download is running |

**Settings** lists the same shortcuts.

## Where the app keeps things

Chats, settings, memory and downloaded models are in your data directory, listed in
[Configuration](configuration.md#where-data-is-kept). Uninstalling keeps them unless you pass
`--purge`.
