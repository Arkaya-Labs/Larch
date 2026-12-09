#!/usr/bin/env python3
"""Writes the held-out relational memory set: another person, other phrasings, written after the
extractors were fixed on bench/agent/memory-links, so they are scored here unchanged. Same files,
checks and question kinds as make_links.py, whose functions it reuses.

    python3 bench/agent/memory-links-holdout/make_holdout.py [--check]
"""

import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
# Importing make_links must leave no __pycache__ in its folder: its --check counts every file.
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "memory-links"))
import make_links as m  # noqa: E402

m.HERE = HERE
m.BASE_LINKS = {}
m.NODES = {
    "theo": ["Theo", "brother", "my brother"],
    "saoirse": ["Saoirse"],
    "hana": ["Hana", "wife", "my wife"],
    "crestwood": ["Crestwood High"],
    "pepper": ["Pepper", "cat", "our cat"],
    "lindqvist": ["Dr Lindqvist", "Lindqvist"],
    "anna": ["Anna Kowal", "Anna", "physio", "my physio"],
    "grant": ["Mr Grant", "Grant", "landlord", "my landlord"],
    "boiler": ["boiler", "Vaillant"],
    "heatright": ["HeatRight"],
    "fallons": ["Fallon's", "Fallon"],
    "galway": ["Galway"],
}
m.FACTS = [
    ("theo-pilot", "2024-06-03", "user", "Theo, my brother, works as a pilot", ["theo"]),
    ("theo-galway", "2024-06-03", "user", "Theo lives in Galway", ["theo", "galway"]),
    ("theo-saoirse", "2024-06-10", "user", "Theo got engaged to Saoirse in May",
     ["theo", "saoirse"]),
    ("theo-mobile", "2024-06-10", "reference", "Theo's mobile is 087 555 0142", ["theo"]),
    ("hana-wife", "2024-06-05", "user", "My wife Hana teaches maths at Crestwood High",
     ["hana", "crestwood"]),
    ("hana-born", "2024-06-05", "user", "Hana was born on 2 November 1988", ["hana"]),
    ("hana-coeliac", "2024-06-05", "user", "Hana is coeliac and avoids gluten", ["hana"]),
    ("pepper-age", "2024-06-08", "user", "Our cat Pepper is twelve years old", ["pepper"]),
    ("pepper-tablets", "2024-06-08", "user", "Pepper takes thyroid tablets twice a day",
     ["pepper"]),
    ("pepper-vet", "2024-06-08", "reference",
     "Pepper is registered with Dr Lindqvist at Paws Surgery", ["pepper", "lindqvist"]),
    ("anna-physio", "2024-06-17", "reference", "Anna Kowal is my physio", ["anna"]),
    ("anna-clinic", "2024-06-17", "reference",
     "Anna Kowal's clinic is on Harcourt Road, appointments on Fridays at 08:00", ["anna"]),
    ("grant-landlord", "2024-06-01", "reference", "My landlord is Mr Grant", ["grant"]),
    ("grant-texts", "2024-06-01", "preference", "Mr Grant prefers texts to calls", ["grant"]),
    ("grant-rent", "2024-06-01", "project", "The rent goes to Mr Grant on the 3rd of each month",
     ["grant"]),
    ("boiler-vaillant", "2024-06-20", "reference",
     "Our boiler is a Vaillant ecoTEC, serviced by HeatRight", ["boiler", "heatright"]),
    ("heatright-phone", "2024-06-20", "reference", "HeatRight's out-of-hours phone is 01 555 0199",
     ["heatright"]),
    ("train", "2024-06-02", "user", "I take the 07:45 train to work", []),
    ("books", "2024-06-02", "user", "I am trying to read 20 books this year", []),
    ("recycling", "2024-06-02", "reference", "The recycling goes out on Thursdays", []),
]
m.DAILY = [
    ("2024-07-01", "1719820800000000000-1101", "18:10",
     "read_file notes/dinner.txt: Dinner at Fallon's with Theo and Saoirse, Friday 12 July at 19:30",
     ["fallons", "theo", "saoirse"]),
    ("2024-07-03", "1719993600000000000-2202", "09:00",
     "read_file school/hana.txt: Hana has the exam board meeting on 18 September", ["hana"]),
    ("2024-07-05", "1720166400000000000-3303", "12:40",
     "read_file pets/pepper.txt: Pepper has bloods booked for 2 August", ["pepper"]),
    ("2024-07-08", "1720425600000000000-4404", "08:30",
     "read_file health/physio.txt: Anna Kowal set three stretches daily, review in six weeks",
     ["anna"]),
    ("2024-07-10", "1720598400000000000-5505", "21:15",
     "read_file home/boiler.txt: Boiler pressure dropped again; HeatRight visit booked for 30 July",
     ["boiler", "heatright"]),
    ("2024-07-11", "1720684800000000000-6606", "17:20",
     "read_file notes/fallons.txt: Fallon's closes at 22:00 and does not take bookings under six",
     ["fallons"]),
]
m.QUESTIONS = [
    ("ha1", "alias", "Where does my brother live?", "Galway", ["facts/theo-galway"]),
    ("ha2", "alias", "Who is my brother marrying?", "Saoirse", ["facts/theo-saoirse"]),
    ("ha3", "alias", "When is my wife's birthday?", "2 November", ["facts/hana-born"]),
    ("ha4", "alias", "What can't my wife eat?", "gluten", ["facts/hana-coeliac"]),
    ("ha5", "alias", "What medication does our cat take?", "thyroid", ["facts/pepper-tablets"]),
    ("ha6", "alias", "How should I contact my landlord?", "texts", ["facts/grant-texts"]),
    ("ha7", "alias", "When do I see my physio?", "Fridays", ["facts/anna-clinic"]),
    ("ha8", "alias", "When is the cat's blood test?", "2 August", ["daily/2024-07-05.md:1"]),
    ("hb1", "bridge", "What is the phone number of the person I had dinner with at Fallon's?",
     "087 555 0142", ["facts/theo-mobile"]),
    ("hb2", "bridge", "Which vet looks after the pet on thyroid tablets?", "Lindqvist",
     ["facts/pepper-vet"]),
    ("hb3", "bridge", "What is the urgent contact for whoever services our boiler?",
     "01 555 0199", ["facts/heatright-phone"]),
    ("hb4", "bridge", "Where is the practice of whoever set my stretches?", "Harcourt",
     ["facts/anna-clinic"]),
    ("hb5", "bridge", "When does the restaurant where I ate with my brother close?", "22:00",
     ["daily/2024-07-11.md:1"]),
    ("hs1", "single", "Where does Hana teach?", "Crestwood", ["facts/hana-wife"]),
    ("hs2", "single", "What time is my train to work?", "07:45", ["facts/train"]),
    ("hs3", "single", "When is the HeatRight visit?", "30 July", ["daily/2024-07-10.md:1"]),
    ("hs4", "single", "How old is Pepper?", "twelve", ["facts/pepper-age"]),
]

if __name__ == "__main__":
    # No base set: an empty one, so make_links adds nothing of bench/agent/memory.
    with tempfile.TemporaryDirectory() as base:
        for sub in ("facts", "daily"):
            (pathlib.Path(base) / sub).mkdir()
        (pathlib.Path(base) / "questions.json").write_text("[]")
        m.BASE = pathlib.Path(base)
        script = "make_holdout.py"
        if sys.argv[1:] == ["--check"]:
            files, lines = m.build()
            oracle = m.links(lines)
            m.questions(lines, oracle)
            print(f"ok: {len(lines)} lines")
        else:
            orig = m.main.__globals__
            orig["sys"].argv = [script]
            m.main()
