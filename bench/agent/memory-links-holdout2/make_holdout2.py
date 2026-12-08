#!/usr/bin/env python3
"""Writes the second held-out relational memory set, written before the rules were changed after
the first held-out set: a third person, facts worded as capture saves them (a self-contained
sentence about the user, then `Said:` and the user's words on the next line), and roles outside
the rules' lexicon (cousin, grandmother, flatmate, accountant, partner, tortoise, mechanic).
Same checks and question kinds as make_links.py, whose functions it reuses; the no-overlap check
covers the `Said:` line too.

    python3 bench/agent/memory-links-holdout2/make_holdout2.py [--check]
"""

import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
# Importing make_links must leave no __pycache__ in its folder: its --check counts every file.
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "memory-links"))
import make_links as m  # noqa: E402


def said(sentence, words):
    """A captured fact's text: its sentence, then the user's words on the next line."""
    return f'{sentence}\nSaid: "{words}"'


m.HERE = HERE
m.BASE_LINKS = {}
m.NODES = {
    "dev": ["Dev", "Dev Malhotra", "cousin", "my cousin"],
    "arup": ["Arup"],
    "leeds": ["Leeds"],
    "edith": ["Edith", "grandmother", "my grandmother"],
    "whitby": ["Whitby"],
    "sol": ["Sol", "Sol Rivera", "flatmate", "my flatmate"],
    "fiona": ["Fiona Walsh", "Fiona", "accountant", "my accountant"],
    "walsh_co": ["Walsh & Co", "Walsh"],
    "ivy": ["Ivy", "daughter", "my daughter"],
    "bedes": ["St Bede's"],
    "jo": ["Jo", "partner", "my partner"],
    "infirmary": ["Royal Infirmary"],
    "corsa": ["Corsa"],
    "tariq": ["Tariq", "mechanic"],
    "brook": ["Brook Garage"],
    "shelby": ["Shelby", "tortoise", "our tortoise"],
    "monzo": ["Monzo"],
}
m.FACTS = [
    ("dev-leeds", "2024-05-02", "user",
     said("The user's cousin Dev Malhotra lives in Leeds.", "my cousin Dev lives up in Leeds"),
     ["dev", "leeds"]),
    ("dev-arup", "2024-05-02", "user",
     said("Dev is a structural engineer at Arup.", "Dev's a structural engineer at Arup now"),
     ["dev", "arup"]),
    ("dev-born", "2024-05-09", "user",
     said("Dev was born on 9 April 1990.", "Dev was born on 9 April 1990"), ["dev"]),
    ("edith-whitby", "2024-05-03", "user",
     said("The user's grandmother Edith is 91 and lives in a care home in Whitby.",
          "my grandmother Edith is 91, she's in a care home in Whitby"),
     ["edith", "whitby"]),
    ("edith-lemon", "2024-05-03", "preference",
     said("Edith likes lemon drizzle cake.", "Edith loves lemon drizzle"), ["edith"]),
    ("edith-hours", "2024-05-10", "reference",
     said("Edith's care home has visiting hours from 2pm to 5pm.",
          "visiting hours at Edith's place are 2pm to 5pm"), ["edith"]),
    ("sol-flatmate", "2024-05-04", "user",
     said("The user's flatmate Sol Rivera pays the internet bill.",
          "my flatmate Sol Rivera pays the internet bill"), ["sol"]),
    ("sol-vegan", "2024-05-04", "user", said("Sol is vegan.", "Sol is vegan"), ["sol"]),
    ("fiona-accountant", "2024-05-05", "reference",
     said("The user's accountant is Fiona Walsh at Walsh & Co.",
          "my accountant is Fiona Walsh at Walsh & Co"), ["fiona", "walsh_co"]),
    ("fiona-deadline", "2024-05-12", "project",
     said("Fiona Walsh needs the receipts by 31 January.",
          "Fiona Walsh needs the receipts by 31 January"), ["fiona"]),
    ("ivy-school", "2024-05-06", "user",
     said("The user's daughter Ivy is in Year 3 at St Bede's.",
          "my daughter Ivy is in Year 3 at St Bede's"), ["ivy", "bedes"]),
    ("ivy-peanuts", "2024-05-06", "user",
     said("Ivy is allergic to peanuts.", "Ivy is allergic to peanuts"), ["ivy"]),
    ("ivy-ballet", "2024-05-13", "user",
     said("Ivy's ballet class is on Saturdays at 10:00.", "Ivy's ballet is Saturdays at 10"),
     ["ivy"]),
    ("jo-infirmary", "2024-05-07", "user",
     said("The user's partner Jo works night shifts at the Royal Infirmary.",
          "my partner Jo works nights at the Royal Infirmary"), ["jo", "infirmary"]),
    ("jo-corsa", "2024-05-07", "user",
     said("Jo's car is a blue Corsa.", "Jo's car is a blue Corsa"), ["jo", "corsa"]),
    ("tariq-garage", "2024-05-14", "reference",
     "Tariq at Brook Garage services the Corsa.", ["tariq", "brook", "corsa"]),
    ("brook-hours", "2024-05-14", "reference",
     "Brook Garage closes at 17:30 on weekdays.", ["brook"]),
    ("shelby-tortoise", "2024-05-08", "user",
     said("The user's tortoise Shelby is 40 years old.", "our tortoise Shelby is 40"),
     ["shelby"]),
    ("shelby-sleeps", "2024-05-08", "user",
     said("Shelby hibernates from November to March.", "Shelby hibernates November to March"),
     ["shelby"]),
    ("monzo", "2024-05-01", "user", said("The user's bank is Monzo.", "I bank with Monzo"),
     ["monzo"]),
    ("tea", "2024-05-01", "preference", said("The user prefers tea to coffee.", "tea not coffee"),
     []),
    ("running", "2024-05-01", "user",
     said("The user runs on Tuesday evenings.", "I run Tuesday evenings"), []),
]
m.DAILY = [
    ("2024-07-02", "1719907200000000000-7101", "17:05",
     "read_file notes/ivy.txt: Ivy has a dentist check-up on 4 September", ["ivy"]),
    ("2024-07-04", "1720080000000000000-7202", "20:30",
     "read_file notes/dev.txt: Dev is visiting on 15 August with his kids", ["dev"]),
    ("2024-07-06", "1720252800000000000-7303", "11:15",
     "read_file bills/internet.txt: Sol paid the June internet bill of 32 GBP", ["sol"]),
    ("2024-07-09", "1720512000000000000-7404", "16:45",
     "read_file notes/garage.txt: Brook Garage quoted 240 GBP for the Corsa's brakes",
     ["brook", "corsa"]),
    ("2024-07-12", "1720771200000000000-7505", "09:20",
     "read_file notes/edith.txt: Edith's 92nd birthday party is on 21 September", ["edith"]),
]
m.QUESTIONS = [
    ("ia01", "alias", "Where does my cousin work?", "Arup", ["facts/dev-arup"]),
    ("ia02", "alias", "When is my cousin's birthday?", "9 April", ["facts/dev-born"]),
    ("ia03", "alias", "What should I bake for my grandmother?", "lemon", ["facts/edith-lemon"]),
    ("ia04", "alias", "When can I see my grandmother?", "2pm", ["facts/edith-hours"]),
    ("ia05", "alias", "What can't my daughter eat?", "peanuts", ["facts/ivy-peanuts"]),
    ("ia06", "alias", "When is my daughter's dance lesson?", "Saturdays", ["facts/ivy-ballet"]),
    ("ia07", "alias", "What does my partner drive?", "Corsa", ["facts/jo-corsa"]),
    ("ia08", "alias", "What does my flatmate not eat?", "vegan", ["facts/sol-vegan"]),
    ("ia09", "alias", "What is my accountant's deadline?", "31 January",
     ["facts/fiona-deadline"]),
    ("ia10", "alias", "When does our tortoise wake up?", "March", ["facts/shelby-sleeps"]),
    ("ia11", "alias", "When is my daughter's next teeth appointment?", "4 September",
     ["daily/2024-07-02.md:1"]),
    ("ia12", "alias", "When is my cousin coming to stay?", "15 August",
     ["daily/2024-07-04.md:1"]),
    ("ib01", "bridge", "Which mechanic looks after my partner's vehicle?", "Tariq",
     ["facts/tariq-garage"]),
    ("ib02", "bridge", "What time does the place fixing the Corsa's brakes shut?", "17:30",
     ["facts/brook-hours"]),
    ("ib03", "bridge", "What diet does whoever pays the internet bill follow?", "vegan",
     ["facts/sol-vegan"]),
    ("ib04", "bridge", "Where does the structural engineer in the family live?", "Leeds",
     ["facts/dev-leeds"]),
    ("ib05", "bridge", "What is the firm of whoever wants my receipts?", "Walsh",
     ["facts/fiona-accountant"]),
    ("is01", "single", "Where does my cousin Dev live?", "Leeds", ["facts/dev-leeds"]),
    ("is02", "single", "What school is Ivy at?", "Bede", ["facts/ivy-school"]),
    ("is03", "single", "Which bank do I use?", "Monzo", ["facts/monzo"]),
    ("is04", "single", "How much did Brook Garage quote?", "240", ["daily/2024-07-09.md:1"]),
    ("is05", "single", "Where does Jo work?", "Royal Infirmary", ["facts/jo-infirmary"]),
    ("ih01", "hub", "Tell me everything about my daughter.", "", "ivy"),
    ("ih02", "hub", "What do I know about my grandmother?", "", "edith"),
]

if __name__ == "__main__":
    # No base set: an empty one, so make_links adds nothing of bench/agent/memory.
    with tempfile.TemporaryDirectory() as base:
        for sub in ("facts", "daily"):
            (pathlib.Path(base) / sub).mkdir()
        (pathlib.Path(base) / "questions.json").write_text("[]")
        m.BASE = pathlib.Path(base)
        if sys.argv[1:] == ["--check"]:
            files, lines = m.build()
            oracle = m.links(lines)
            m.questions(lines, oracle)
            print(f"ok: {len(lines)} lines")
        else:
            m.main.__globals__["sys"].argv = ["make_holdout2.py"]
            m.main()
