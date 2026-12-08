#!/usr/bin/env python3
"""Writes the relational memory set into this directory: the memory set of bench/agent/memory
(copied as it is), more facts and daily notes about the same person, `links.json` (the oracle:
every name each line mentions, and every name's aliases) and `questions.json`.

    python3 bench/agent/memory-links/make_links.py           # (re)write the files
    python3 bench/agent/memory-links/make_links.py --check   # exit 1 unless the files are exactly
                                                             # what this writes and every check
                                                             # below holds

It measures whether links between memory lines help recall (relational memory validation, G1).
Question kinds:

- single: the answer line shares a distinctive word with the question; plain search should find
  it, and links must not lose it. The 20 questions of bench/agent/memory are here unchanged.
- alias: the question names someone by role ("my sister", "our dog"); the answer line names them
  only by name; another line ties the two. No content word of the question is in the answer line.
- bridge: the question describes someone or something by what another line says about it ("the
  person who fixed the boiler"); the answer line names it and holds the answer. No content word of
  the question is in the answer line.
- hub: "everything about X": `answers` is every line that mentions X, scored as coverage.

The no-overlap rule is checked here, on the exact text the index holds (a daily line with its
time, chat ID and file path), so plain search cannot pass an alias or bridge question by a shared
word. Everything is fixed text, so the output never changes.
"""

import json
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "memory"

# Words the no-overlap check ignores: they are in nearly every question and line.
STOP = set("""a an the is are am was were be been i me my mine we us our you your he she it its they
them their do does did done to of in on at for with from by about as and or not no what which who
whom whose when where how why can can t s ll d re ve m will would should could shall may might must
this that these those there here have has had get got any some all next last this up out
""".split())

# Every name the oracle knows: id -> the words that name it (its name, its other names, and the
# role a line gives it, "sister" for Ines once a line says she is the user's sister).
NODES = {
    "ines": ["Ines", "Ines Duarte", "sister", "my sister"],
    "rui": ["Rui"],
    "tomasz": ["Tomasz", "Tomasz Nowak", "plumber"],
    "okafor": ["Dr Okafor", "Okafor", "dentist"],
    "leo": ["Leo", "son", "my son"],
    "adeyemi": ["Mr Adeyemi", "Adeyemi"],
    "priya": ["Priya", "Priya Raman", "manager", "my manager", "boss"],
    "calder": ["Calder Works", "office"],
    "biscuit": ["Biscuit", "dog", "our dog"],
    "moreau": ["Dr Moreau", "Moreau", "vet"],
    "hale": ["Dr Hale", "Hale", "GP", "my GP", "doctor"],
    "marta": ["Marta", "Marta Silva", "neighbour"],
    "kenji": ["Kenji", "Kenji Ito"],
    "harbour_lettings": ["Harbour Lettings"],
    "harbour_mutual": ["Harbour Mutual"],
    "leith_motors": ["Leith Motors"],
    "leith_walk_dental": ["Leith Walk Dental"],
    "cantina": ["Cantina 32"],
    "porto": ["Porto"],
    "car": ["car", "Skoda", "Skoda Octavia"],
    "boiler": ["boiler"],
    "flat": ["41 Alder Street", "Alder Street", "flat 3"],
    "gym": ["gym", "FitCore"],
    "rapid": ["Rapid Removals"],
}

# The original set's lines and the names each mentions, as a perfect reader of that line alone
# would list them (07-15's parents evening names Mr Adeyemi, not Leo).
BASE_LINKS = {
    "facts/i-am-vegetarian-and-allergic-to.md:7": [],
    "facts/my-car-insurance-renews-on-27.md:7": ["car", "harbour_mutual"],
    "facts/my-new-address-from-8-june.md:7": ["flat"],
    "facts/my-sister-ines-lives-at-4.md:7": ["ines", "porto"],
    "facts/the-dentist-is-dr-okafor-at.md:7": ["okafor", "leith_walk_dental"],
    "facts/the-gym-timetable-is-in-health.md:7": ["gym"],
    "facts/the-plumber-is-tomasz-nowak-phone.md:7": ["tomasz"],
    "facts/the-rent-is-1-850-usd.md:7": ["harbour_lettings"],
    "daily/2024-05-28.md:1": ["rapid"],
    "daily/2024-05-28.md:2": ["flat"],
    "daily/2024-06-04.md:1": ["okafor"],
    "daily/2024-06-04.md:2": ["okafor", "leith_walk_dental"],
    "daily/2024-06-11.md:1": [],
    "daily/2024-06-11.md:2": ["harbour_lettings"],
    "daily/2024-06-18.md:1": ["tomasz", "boiler"],
    "daily/2024-06-18.md:2": ["tomasz"],
    "daily/2024-06-27.md:1": ["car", "harbour_mutual"],
    "daily/2024-06-27.md:2": [],
    "daily/2024-07-02.md:1": ["porto"],
    "daily/2024-07-02.md:2": [],
    "daily/2024-07-09.md:1": ["tomasz", "boiler"],
    "daily/2024-07-09.md:2": ["ines", "porto"],
    "daily/2024-07-15.md:1": ["adeyemi"],
    "daily/2024-07-15.md:2": ["gym"],
    "daily/2024-07-20.md:1": ["porto"],
    "daily/2024-07-20.md:2": ["ines", "cantina"],
    "daily/2024-07-25.md:1": ["car", "leith_motors"],
    "daily/2024-07-25.md:2": ["car", "harbour_mutual"],
}

# New facts, as the app's "Remember" saves them (no daily line): (id, created, type, text, names).
FACTS = [
    ("ines-born", "2024-06-02", "user", "Ines was born on 14 March 1991", ["ines"]),
    ("ines-architect", "2024-06-02", "user", "Ines works as an architect at Atelier Ribeira",
     ["ines"]),
    ("ines-partner", "2024-06-09", "user", "Ines's partner is Rui, a nurse at Santo António hospital",
     ["ines", "rui"]),
    ("cantina-cash", "2024-07-18", "reference", "Cantina 32 is on Rua do Almada and only takes cash",
     ["cantina"]),
    ("porto-stay", "2024-07-04", "project", "The Porto stay is at Casa Bolhão, reservation 88213",
     ["porto"]),
    ("leo-nine", "2024-06-01", "user", "My son Leo turns nine on 3 September", ["leo"]),
    ("leo-primary", "2024-06-01", "user", "Leo is in Primary 4 at Abbeyhill Primary", ["leo"]),
    ("leo-penicillin", "2024-06-13", "user", "Leo is allergic to penicillin", ["leo"]),
    ("leo-swimming", "2024-06-13", "user",
     "Leo has swimming lessons every Wednesday at 17:00 at the Commonwealth Pool", ["leo"]),
    ("adeyemi-class", "2024-07-12", "reference", "Mr Adeyemi takes Leo's class this year",
     ["adeyemi", "leo"]),
    ("priya-manager", "2024-05-30", "project", "My manager at Calder Works is Priya Raman",
     ["priya", "calder"]),
    ("priya-leave", "2024-06-21", "project", "Priya signed off my annual leave for 5 to 16 August",
     ["priya"]),
    ("calder-hours", "2024-05-30", "project", "My hours at Calder Works begin at 08:30",
     ["calder"]),
    ("biscuit-beagle", "2024-06-07", "user", "Our dog Biscuit is a four-year-old beagle",
     ["biscuit"]),
    ("biscuit-vet", "2024-06-07", "reference", "Biscuit's vet is Dr Moreau at Southside Vets",
     ["biscuit", "moreau"]),
    ("biscuit-food", "2024-06-24", "user",
     "Biscuit eats Lily's Kitchen grain-free, two scoops a day", ["biscuit"]),
    ("hale-gp", "2024-06-15", "reference", "My GP is Dr Hale at Leith Medical Centre", ["hale"]),
    ("marta-key", "2024-06-15", "user", "Marta Silva in flat 1 is our neighbour and has a spare key",
     ["marta"]),
    ("marta-mobile", "2024-06-15", "reference", "Marta's mobile is 07700 900188", ["marta"]),
    ("kenji-repairs", "2024-06-24", "reference",
     "Kenji Ito at Harbour Lettings handles repairs for the flat",
     ["kenji", "harbour_lettings"]),
    ("kenji-email", "2024-06-24", "reference", "Kenji's email is kenji.ito@harbourlettings.example",
     ["kenji"]),
    ("car-skoda", "2024-06-27", "user", "Our car is a grey Skoda Octavia, SK19 TXV", ["car"]),
    # Lines about none of the people above, so a name's lines are not the only lines.
    ("window-seat", "2024-06-02", "preference", "I prefer a window seat on flights", []),
    ("flat-white", "2024-06-09", "preference", "My usual coffee is a flat white with oat milk",
     []),
    ("bins", "2024-06-01", "reference", "The bins go out on Tuesday night", []),
    ("portuguese", "2024-06-21", "user", "I am learning Portuguese, 15 minutes a day", []),
    ("cycling", "2024-07-04", "user", "I cycle to work along the Water of Leith path", []),
]

# New daily lines: (date, chat ID, HH:MM, text after "chat <id>: ", names).
DAILY = [
    ("2024-06-12", "1718191500000000000-2264", "11:25",
     "read_file travel/gifts.txt: Gift for Ines: a ceramics class voucher, 60 EUR", ["ines"]),
    ("2024-06-14", "1718360400000000000-8813", "10:20",
     "read_file health/okafor-letter.txt: Dr Okafor recommends a hygienist visit every six months",
     ["okafor"]),
    ("2024-06-22", "1719048600000000000-5530", "09:30",
     "read_file health/bloods.txt: Dr Hale: bloods came back fine except vitamin D, take 1000 IU "
     "daily", ["hale"]),
    ("2024-06-28", "1719564000000000000-4471", "08:40",
     "read_file work/review.txt: Priya Raman booked my performance review for 12 September at "
     "14:00", ["priya"]),
    ("2024-07-06", "1720255800000000000-3092", "16:50",
     "read_file pets/biscuit.txt: Biscuit needs a booster vaccination by 14 October", ["biscuit"]),
    ("2024-07-17", "1721211000000000000-6610", "19:05",
     "read_file school/letter.txt: School trip to Dynamic Earth on 21 August, 12 GBP", []),
    ("2024-07-22", "1721641200000000000-7745", "12:10",
     "read_file notes/bike.txt: Bike shop says the chain needs replacing, 35 GBP", []),
]

# (id, kind, question, value, answers): an answer is a line, "facts/<id>" for a new fact's line.
QUESTIONS = [
    ("l01", "alias", "When is my sister's birthday?", "14 March", ["facts/ines-born"]),
    ("l02", "alias", "What does my sister do for a living?", "architect", ["facts/ines-architect"]),
    ("l03", "alias", "Who is my sister married to?", "Rui", ["facts/ines-partner"]),
    ("l04", "alias", "Which school does my son go to?", "Abbeyhill", ["facts/leo-primary"]),
    ("l05", "alias", "What medicine can't my son take?", "penicillin", ["facts/leo-penicillin"]),
    ("l06", "alias", "When is my appraisal with my manager?", "12 September",
     ["daily/2024-06-28.md:1"]),
    ("l07", "alias", "Which dates did my manager approve for my holiday?", "5 to 16 August",
     ["facts/priya-leave"]),
    ("l08", "alias", "When is our dog's next jab?", "14 October", ["daily/2024-07-06.md:1"]),
    ("l09", "alias", "What food does our dog eat?", "Lily's Kitchen", ["facts/biscuit-food"]),
    ("l10", "alias", "Who is the dog's doctor?", "Moreau", ["facts/biscuit-vet"]),
    ("l11", "alias", "What did my GP say about my blood test?", "vitamin D",
     ["daily/2024-06-22.md:1"]),
    ("l12", "alias", "What did my dentist recommend?", "six months", ["daily/2024-06-14.md:1"]),
    ("b01", "bridge", "How do I contact whoever repaired the boiler?", "07700 900417",
     ["facts/the-plumber-is-tomasz-nowak-phone.md:7", "daily/2024-06-18.md:2"]),
    ("b02", "bridge", "Who teaches the child who is allergic to penicillin?", "Adeyemi",
     ["facts/adeyemi-class"]),
    ("b03", "bridge", "What time do I need to be in at the office where my manager is?", "08:30",
     ["facts/calder-hours"]),
    ("b04", "bridge", "What is the phone number of the neighbour with the spare key?",
     "07700 900188", ["facts/marta-mobile"]),
    ("b05", "bridge", "How do I reach the agency that handles repairs for the place I pay rent "
     "on?", "kenji.ito", ["facts/kenji-email"]),
    ("b06", "bridge", "Can I pay by card at the restaurant where I am having dinner with my "
     "sister?", "cash", ["facts/cantina-cash"]),
    ("b07", "bridge", "What plate is on the vehicle going to Leith Motors?", "SK19 TXV",
     ["facts/car-skoda"]),
    ("b08", "bridge", "Which hotel are we in on the trip with the 09:40 flight?", "Casa Bolhão",
     ["facts/porto-stay"]),
    ("s01", "single", "When are Leo's swimming lessons?", "Wednesday", ["facts/leo-swimming"]),
    ("s02", "single", "Who has a spare key?", "Marta", ["facts/marta-key"]),
    ("s03", "single", "What is Kenji's email?", "kenji.ito", ["facts/kenji-email"]),
    ("s04", "single", "What breed is our dog?", "beagle", ["facts/biscuit-beagle"]),
    ("h01", "hub", "Tell me everything I know about my sister.", "", "ines"),
    ("h02", "hub", "Tell me everything about our dog.", "", "biscuit"),
    ("h03", "hub", "What do I know about my son?", "", "leo"),
    ("h04", "hub", "What do I know about my manager?", "", "priya"),
]

# The day the questions are asked, as bench/agent/memory asks them.
TODAY = "2024-07-26"


def words(text):
    return {w.lower() for w in re.split(r"[^\w]+", text, flags=re.UNICODE) if w}


def content(text):
    return words(text) - STOP


def fact_file(created, kind, text):
    return (f"---\ntype: {kind}\ncreated: {created}T09:00:05Z\nsource: the desktop app\n"
            f"confidence: medium\n---\n{text}\n")


def build():
    """Every file this writes, as {relative path: text}, and the lines' text by key."""
    files, lines = {}, {}
    for path in sorted((BASE / "facts").glob("*.md")) + sorted((BASE / "daily").glob("*.md")):
        rel = path.relative_to(BASE).as_posix()
        text = path.read_text(encoding="utf-8")
        files[rel] = text
        for i, line in enumerate(text.splitlines(), 1):
            lines[f"{rel}:{i}"] = line
    for fid, created, kind, text, _ in FACTS:
        rel = f"facts/{fid}.md"
        files[rel] = fact_file(created, kind, text)
        lines[f"{rel}:7"] = text
    days = {}
    for date, chat, at, text, _ in DAILY:
        days.setdefault(date, []).append(f"- {at}Z chat {chat}: {text}")
    for date, day_lines in days.items():
        rel = f"daily/{date}.md"
        assert rel not in files, f"{rel} is in the base set; new notes take new days"
        files[rel] = "\n".join(day_lines) + "\n"
        for i, line in enumerate(day_lines, 1):
            lines[f"{rel}:{i}"] = line
    return files, lines


def links(lines):
    items = dict(BASE_LINKS)
    for fid, _, _, _, names in FACTS:
        items[f"facts/{fid}.md:7"] = names
    seen = {}
    for date, _, _, _, names in DAILY:
        seen[date] = seen.get(date, 0) + 1
        items[f"daily/{date}.md:{seen[date]}"] = names
    # Every line a link names exists, and every line of a fact body or note has its names listed.
    for key in items:
        assert key in lines, f"links name {key}, which is no line"
    for key, text in lines.items():
        body = key.startswith("daily/") or key.endswith(":7")
        assert not body or key in items, f"{key} ({text!r}) has no links entry"
    for key, names in items.items():
        for n in names:
            assert n in NODES, f"{key} links unknown name {n}"
            said = words(lines[key])
            assert any(words(a) <= said for a in NODES[n]), \
                f"{key} links {n}, but none of its names is in {lines[key]!r}"
    return {"nodes": NODES, "items": dict(sorted(items.items()))}


def questions(lines, oracle):
    out = []
    for q in json.loads((BASE / "questions.json").read_text(encoding="utf-8")):
        out.append({"id": q["id"], "kind": "single", "question": q["question"], "value": q["value"],
                    "answers": [f"{q['file']}:{q['line']}"]})
    for qid, kind, question, value, answers in QUESTIONS:
        if kind == "hub":
            keys = [k for k, names in oracle["items"].items() if answers in names]
        else:
            keys = [a if ":" in a else f"{a}.md:7" for a in answers]
        for key in keys:
            assert key in lines, f"{qid}: {key} is no line"
            if value:
                assert value.lower() in lines[key].lower(), f"{qid}: {value!r} not in {key}"
            if kind in ("alias", "bridge"):
                shared = content(question) & content(lines[key])
                assert not shared, f"{qid}: question and answer line share {sorted(shared)}"
        out.append({"id": qid, "kind": kind, "question": question, "value": value,
                    "answers": keys})
    return out


def main():
    files, lines = build()
    oracle = links(lines)
    qs = questions(lines, oracle)
    files["links.json"] = json.dumps(oracle, indent=1, ensure_ascii=False) + "\n"
    files["questions.json"] = json.dumps(qs, indent=1, ensure_ascii=False) + "\n"
    if sys.argv[1:] == ["--check"]:
        bad = [rel for rel, text in files.items()
               if not (HERE / rel).is_file() or (HERE / rel).read_text(encoding="utf-8") != text]
        written = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file()}
        extra = written - set(files) - {"make_links.py", "README.md"}
        if bad or extra:
            print("differs:", bad, "extra:", sorted(extra))
            sys.exit(1)
        print(f"ok: {len(lines)} lines, {len(qs)} questions")
        return
    for sub in ("facts", "daily"):
        shutil.rmtree(HERE / sub, ignore_errors=True)
    for rel, text in files.items():
        path = HERE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    kinds = {}
    for q in qs:
        kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
    print(f"wrote {len(files)} files: {len(lines)} lines, {len(qs)} questions {kinds}")


if __name__ == "__main__":
    main()
