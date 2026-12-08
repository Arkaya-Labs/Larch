#!/usr/bin/env python3
"""Writes the third held-out relational memory set, written without reading the link extractor: a
fourth person, facts worded as capture saves them (some with a `Said:` line, some from the
remember tool without one), roles reached by appositive, possessive and verb ("Mr Haddad tutors
Elsie"), two people who share a first name (Ollie the godson, Ollie Brennan the colleague), a
nickname only the user's words use (Clem), and a role word in a line about no one ("coach").
Same checks and question kinds as make_links.py, whose functions it reuses; the no-overlap check
covers the `Said:` line too.

    python3 bench/agent/memory-links-holdout3/make_holdout3.py [--check]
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
    "gareth": ["Gareth", "Gareth Pryce", "stepdad", "my stepdad"],
    "penarth": ["Penarth"],
    "bronwen": ["Bronwen", "carer"],
    "noor": ["Noor", "Noor Qureshi", "sister-in-law", "my sister-in-law"],
    "crumb": ["Crumb & Co", "Crumb"],
    "elsie": ["Elsie", "niece", "my niece"],
    "haddad": ["Mr Haddad", "Haddad", "tutor"],
    "ollie_g": ["Ollie", "godson", "my godson"],
    "ollie_b": ["Ollie Brennan", "Ollie", "Brennan", "colleague", "my colleague"],
    "femi": ["Femi", "Femi Adebayo", "best friend", "my best friend", "best mate"],
    "bath": ["Bath"],
    "vance": ["Dr Imogen Vance", "Dr Vance", "Imogen Vance", "Vance", "therapist",
              "my therapist"],
    "marcus": ["Marcus", "ex", "my ex"],
    "glasgow": ["Glasgow"],
    "rhys": ["Rhys", "gardener"],
    "pemberton": ["Mrs Pemberton", "Pemberton", "landlady", "my landlady"],
    "clementine": ["Clementine", "Clem", "rabbit", "our rabbit"],
    "ngozi": ["Ngozi", "climbing coach", "coach"],
    "bloc_yard": ["Bloc Yard"],
    "london": ["London"],
}
m.FACTS = [
    ("gareth-stepdad", "2025-02-03", "user",
     said("Gareth Pryce, the user's stepdad, lives in Penarth.",
          "my stepdad Gareth lives down in Penarth"), ["gareth", "penarth"]),
    ("gareth-knee", "2025-02-04", "user",
     said("Gareth had a knee replacement on 3 February.", "Gareth had his knee done on 3 February"),
     ["gareth"]),
    ("gareth-tea", "2025-02-04", "preference",
     said("Gareth takes his tea with two sugars.", "Gareth has two sugars in his tea"), ["gareth"]),
    ("bronwen-carer", "2025-02-05", "reference",
     said("Bronwen, Gareth's carer, comes in every morning at 8.",
          "Bronwen comes to Gareth's at 8 every morning, she's his carer"),
     ["bronwen", "gareth"]),
    ("bronwen-phone", "2025-02-05", "reference", "Bronwen's number is 07700 900562.", ["bronwen"]),
    ("noor-sil", "2025-02-06", "user",
     said("The user's sister-in-law Noor Qureshi owns Crumb & Co.",
          "my sister-in-law Noor owns Crumb & Co"), ["noor", "crumb"]),
    ("crumb-closed", "2025-02-06", "reference", "Crumb & Co is closed on Mondays.", ["crumb"]),
    ("noor-coriander", "2025-02-07", "preference",
     said("Noor can't stand coriander.", "Noor hates coriander"), ["noor"]),
    ("elsie-niece", "2025-02-08", "user",
     said("Elsie is the user's niece and sits her GCSEs this summer.",
          "my niece Elsie has her GCSEs this summer"), ["elsie"]),
    ("haddad-elsie", "2025-02-08", "project",
     said("Mr Haddad tutors Elsie in maths on Thursdays.", "Mr Haddad does Elsie's maths on Thursdays"),
     ["haddad", "elsie"]),
    ("haddad-fee", "2025-02-09", "reference", "Mr Haddad charges 30 GBP an hour.", ["haddad"]),
    ("ollie-godson", "2025-02-10", "user",
     said("Ollie, the user's godson, is Femi's son.", "Ollie's my godson, he's Femi's boy"),
     ["ollie_g", "femi"]),
    ("ollie-born", "2025-02-10", "user",
     said("Ollie was born on 19 May 2019.", "Ollie's a May baby, the 19th"), ["ollie_g"]),
    ("ollie-dinosaurs", "2025-02-11", "user",
     said("Ollie is obsessed with dinosaurs.", "Ollie is mad about dinosaurs"), ["ollie_g"]),
    ("brennan-colleague", "2025-02-12", "project",
     said("Ollie Brennan is the user's colleague on the payments team.",
          "Ollie Brennan sits next to me on payments"), ["ollie_b"]),
    ("brennan-last-day", "2025-02-17", "project",
     said("Ollie's last day at work is 28 March.", "Ollie's leaving on 28 March, need to sort a card"),
     ["ollie_b"]),
    ("vance-therapist", "2025-02-13", "reference",
     said("The user's therapist is Dr Imogen Vance.", "I see Dr Imogen Vance for therapy"),
     ["vance"]),
    ("vance-sessions", "2025-02-13", "reference",
     said("Dr Vance's sessions are on alternate Tuesdays at 18:15, online.",
          "Dr Vance is every other Tuesday at 6:15, online"), ["vance"]),
    ("vance-cancel", "2025-02-14", "reference",
     "Dr Vance needs 48 hours' notice to cancel, or the 70 GBP fee is charged.", ["vance"]),
    ("femi-best-friend", "2025-02-15", "user",
     said("Femi Adebayo is the user's best friend from university.", "Femi's my best mate from uni"),
     ["femi"]),
    ("femi-wedding", "2025-02-15", "project",
     said("Femi is getting married on 6 September in Bath.",
          "Femi's getting married 6 September, in Bath"), ["femi", "bath"]),
    ("marcus-ex", "2025-02-16", "user",
     said("The user's ex, Marcus, still has the user's bike.", "my ex Marcus still has my bike"),
     ["marcus"]),
    ("marcus-glasgow", "2025-02-16", "user",
     said("Marcus moved to Glasgow in January.", "Marcus moved to Glasgow in January"),
     ["marcus", "glasgow"]),
    ("rhys-gardener", "2025-02-18", "reference",
     said("Rhys is the user's gardener and comes every other Friday.",
          "Rhys the gardener comes every other Friday"), ["rhys"]),
    ("rhys-fee", "2025-02-18", "reference", "Rhys charges 25 GBP a visit, paid in cash.", ["rhys"]),
    ("pemberton-landlady", "2025-02-19", "reference",
     said("The user's landlady is Mrs Pemberton, who lives downstairs.",
          "Mrs Pemberton, my landlady, lives downstairs"), ["pemberton"]),
    ("pemberton-rent", "2025-02-19", "reference",
     said("Mrs Pemberton wants the rent by standing order on the 1st.",
          "Mrs Pemberton likes a standing order on the 1st"), ["pemberton"]),
    ("clementine-rabbit", "2025-02-20", "user",
     said("Clementine is the user's rabbit, a grey lop.", "our rabbit Clementine is a grey lop"),
     ["clementine"]),
    ("clementine-hay", "2025-02-20", "user",
     said("Clementine gets meadow hay and a handful of greens every day.",
          "Clem gets meadow hay and greens every day"), ["clementine"]),
    ("ngozi-coach", "2025-02-21", "user",
     said("Ngozi is the user's climbing coach at Bloc Yard.", "Ngozi coaches me at Bloc Yard"),
     ["ngozi", "bloc_yard"]),
    ("bloc-yard-hours", "2025-02-21", "reference", "Bloc Yard opens at 06:30 on weekdays.",
     ["bloc_yard"]),
    # A role word ("coach") in a line about no one, and lines that name nobody.
    ("coach-london", "2025-02-22", "user",
     said("The user takes the 07:15 coach to London on Fridays.",
          "I get the 7:15 coach to London on Fridays"), ["london"]),
    ("lactose", "2025-02-02", "user",
     said("The user is lactose intolerant.", "I'm lactose intolerant"), []),
    ("cello", "2025-02-23", "user", "The user is learning the cello.", []),
]
m.DAILY = [
    ("2025-03-03", "1740993000000000000-8121", "09:10",
     "read_file notes/gareth.txt: Gareth's physio after the knee op is on 11 March at 10:00",
     ["gareth"]),
    ("2025-03-05", "1741196400000000000-8232", "17:40",
     "read_file school/elsie.txt: Elsie's mock results: maths 7, English 8", ["elsie"]),
    ("2025-03-08", "1741467900000000000-8343", "21:05",
     "read_file notes/wedding.txt: Femi wants me to do a reading at the ceremony", ["femi"]),
    ("2025-03-11", "1741696200000000000-8454", "12:30",
     "read_file home/garden.txt: Rhys says the apple tree needs pruning before April", ["rhys"]),
    ("2025-03-14", "1741940100000000000-8565", "08:15",
     "read_file pets/clementine.txt: Clementine's nails need clipping, vet appointment 2 April at "
     "16:20", ["clementine"]),
    ("2025-03-18", "1742327400000000000-8676", "19:50",
     "read_file notes/meter.txt: Water meter reading 0412, due by 31 March", []),
    ("2025-03-20", "1742477100000000000-8787", "13:25",
     "read_file work/leaving.txt: Collection for Ollie Brennan's leaving gift is at 85 GBP",
     ["ollie_b"]),
]
m.QUESTIONS = [
    ("ja01", "alias", "What operation did my stepdad have?", "knee", ["facts/gareth-knee"]),
    ("ja02", "alias", "How does my stepdad like a cuppa?", "two sugars", ["facts/gareth-tea"]),
    ("ja03", "alias", "When's my stepdad's rehab appointment?", "11 March",
     ["daily/2025-03-03.md:1"]),
    ("ja04", "alias", "What herb does my sister-in-law hate?", "coriander",
     ["facts/noor-coriander"]),
    ("ja05", "alias", "How did my niece do in her mocks?", "maths 7", ["daily/2025-03-05.md:1"]),
    ("ja06", "alias", "When is my godson's birthday?", "19 May", ["facts/ollie-born"]),
    ("ja07", "alias", "What is my godson into at the moment?", "dinosaurs",
     ["facts/ollie-dinosaurs"]),
    ("ja08", "alias", "When does my colleague finish up?", "28 March", ["facts/brennan-last-day"]),
    ("ja09", "alias", "What's the penalty for bailing on my therapist last minute?", "70 GBP",
     ["facts/vance-cancel"]),
    ("ja10", "alias", "Where's my best mate tying the knot?", "Bath", ["facts/femi-wedding"]),
    ("ja11", "alias", "Where did my ex move to?", "Glasgow", ["facts/marcus-glasgow"]),
    ("ja12", "alias", "When are our rabbit's claws being trimmed?", "2 April",
     ["daily/2025-03-14.md:1"]),
    ("ja13", "alias", "How much do I owe the gardener each time?", "25 GBP", ["facts/rhys-fee"]),
    ("jb01", "bridge", "What day is my sister-in-law's bakery shut?", "Mondays",
     ["facts/crumb-closed"]),
    ("jb02", "bridge", "What does the person teaching my niece cost?", "30 GBP",
     ["facts/haddad-fee"]),
    ("jb03", "bridge", "How do I get hold of my stepdad's carer?", "07700 900562",
     ["facts/bronwen-phone"]),
    ("jb04", "bridge", "When is my godson's dad's wedding?", "6 September", ["facts/femi-wedding"]),
    ("jb05", "bridge", "How early can I get into the wall where my climbing coach works?", "06:30",
     ["facts/bloc-yard-hours"]),
    ("jb06", "bridge", "When should I pay the woman who lives downstairs?", "1st",
     ["facts/pemberton-rent"]),
    ("jb07", "bridge", "What time does help arrive for whoever just had a knee replacement?", "8",
     ["facts/bronwen-carer"]),
    ("js01", "single", "What team is Ollie Brennan on?", "payments", ["facts/brennan-colleague"]),
    ("js02", "single", "Who has my bike?", "Marcus", ["facts/marcus-ex"]),
    ("js03", "single", "When does the coach to London leave?", "07:15", ["facts/coach-london"]),
    ("js04", "single", "What is Bronwen's phone number?", "07700 900562", ["facts/bronwen-phone"]),
    ("js05", "single", "What did the water meter read?", "0412", ["daily/2025-03-18.md:1"]),
    ("js06", "single", "What did Rhys say about the apple tree?", "pruning",
     ["daily/2025-03-11.md:1"]),
    ("js07", "single", "Which instrument am I learning?", "cello", ["facts/cello"]),
    ("jh01", "hub", "Tell me everything about my stepdad.", "", "gareth"),
    ("jh02", "hub", "What do I know about my godson?", "", "ollie_g"),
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
            m.main.__globals__["sys"].argv = ["make_holdout3.py"]
            m.main()
