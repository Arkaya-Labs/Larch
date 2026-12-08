#!/usr/bin/env python3
"""Writes the fourth held-out relational memory set, written without reading the extractor under
test or the third held-out set: a fifth person whose captured facts carry the user's words as
typed (lowercase names, nicknames, abbreviations, no punctuation), a few plain facts from the
remember tool, daily lines from other tools, multi-word roles (father-in-law, physical therapist,
line manager), a person called "Dr Brandt" in one line and "Lucia" in others, two people sharing
a surname, and sentences that open with a capitalised common noun. Same checks and question kinds
as make_links.py, whose functions it reuses; the no-overlap check covers the `Said:` line too.

    python3 bench/agent/memory-links-holdout4/make_holdout4.py [--check]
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
    "callum": ["Callum", "Callum Pryce", "Cal", "husband", "my husband"],
    "redland": ["Redland Green", "Redland Green School"],
    "graham": ["Graham", "Graham Pryce", "father-in-law", "my father-in-law"],
    "cardiff": ["Cardiff"],
    "bernadette": ["Bernadette", "Bern", "aunt", "my aunt", "auntie"],
    "swansea": ["Swansea"],
    "lucia": ["Lucia", "Lucia Brandt", "Dr Brandt", "Brandt", "physical therapist",
              "my physical therapist"],
    "kingsdown": ["Kingsdown Physio", "Kingsdown"],
    "owen": ["Owen", "Owen Thackeray", "line manager", "my line manager"],
    "halyard": ["Halyard Systems", "Halyard"],
    "juniper": ["Juniper", "Juno", "greyhound", "our greyhound"],
    "severn_vets": ["Severn Vets"],
    "dorota": ["Dorota", "cleaner", "our cleaner"],
    "marigold": ["Marigold", "campervan", "our campervan", "camper", "Volkswagen T4"],
    "avon_autos": ["Avon Autos"],
    "clifton_lets": ["Clifton Lets"],
    "bristol": ["Bristol"],
    "valencia": ["Valencia"],
}
m.FACTS = [
    ("bristol-home", "2025-01-06", "user",
     said("The user lives in Bristol with Callum and Juniper.",
          "we're in bristol, me cal and juno"),
     ["bristol", "callum", "juniper"]),
    ("callum-husband", "2025-01-06", "user",
     said("The user's husband Callum Pryce teaches chemistry at Redland Green School.",
          "my husband callum teaches chem at redland green"), ["callum", "redland"]),
    ("callum-coeliac", "2025-01-08", "user",
     said("Callum is coeliac and cannot eat gluten.", "cal is coeliac so no gluten"), ["callum"]),
    ("graham-cardiff", "2025-01-11", "user",
     said("The user's father-in-law Graham Pryce lives in Cardiff.",
          "callum's dad graham lives in cardiff"), ["graham", "cardiff", "callum"]),
    ("graham-hip", "2025-02-02", "user",
     said("Graham is having a hip replacement on 12 March.", "grahams hip op is 12 march"),
     ["graham"]),
    ("graham-birthday", "2025-02-02", "user",
     said("Graham turns 70 on 2 June.", "graham is 70 on june 2nd"), ["graham"]),
    ("bern-swansea", "2025-01-13", "user",
     said("The user's aunt Bernadette lives in Swansea.", "auntie bern lives in swansea"),
     ["bernadette", "swansea"]),
    ("bern-landline", "2025-01-13", "reference", "Bernadette's landline is 01792 448113.",
     ["bernadette"]),
    ("bern-diabetic", "2025-01-20", "user",
     said("Bernadette is diabetic and takes metformin.", "bern's diabetic, on metformin"),
     ["bernadette"]),
    ("lucia-pt", "2025-01-15", "reference",
     said("The user's physical therapist is Lucia Brandt at Kingsdown Physio.",
          "my PT is lucia brandt at kingsdown physio"), ["lucia", "kingsdown"]),
    ("lucia-exercises", "2025-01-22", "user",
     said("Lucia set the user three knee exercises: wall sits, step-downs and clamshells.",
          "lucia gave me wall sits step downs and clamshells for the knee"), ["lucia"]),
    ("lucia-cancel", "2025-01-22", "reference",
     said("Lucia Brandt needs 24 hours' notice to cancel a session.",
          "lucia needs 24h notice to cancel"), ["lucia"]),
    ("physio-tuesdays", "2025-01-15", "user",
     said("Physio is on Tuesdays at 18:15.", "physio tues 6.15pm"), []),
    ("owen-manager", "2025-01-07", "project",
     said("The user's line manager at Halyard Systems is Owen Thackeray.",
          "my line manager is owen thackeray"), ["owen", "halyard"]),
    ("owen-leave", "2025-02-10", "project",
     said("Owen approved the user's leave from 14 to 25 July.", "owen ok'd my leave 14-25 july"),
     ["owen"]),
    ("halyard-office", "2025-01-07", "reference",
     "Halyard Systems is at 3 Temple Quay; badges are collected from reception.", ["halyard"]),
    ("juniper-greyhound", "2025-01-09", "user",
     said("The user's greyhound Juniper is a retired racer, eight years old.",
          "our greyhound juniper (juno) is 8, ex racer"), ["juniper"]),
    ("juniper-vet", "2025-01-09", "reference",
     said("Juniper is registered at Severn Vets.", "juno's at severn vets"),
     ["juniper", "severn_vets"]),
    ("juniper-hoover", "2025-01-27", "user",
     said("Juniper is frightened of the vacuum cleaner.", "juno is terrified of the hoover"),
     ["juniper"]),
    ("juniper-food", "2025-01-27", "user",
     said("Juniper cannot eat chicken because it upsets her stomach.",
          "no chicken for juno, upsets her tummy"), ["juniper"]),
    ("dorota-fridays", "2025-02-14", "user",
     said("Dorota cleans the house every other Friday morning.",
          "dorota comes fortnightly fridays"),
     ["dorota"]),
    ("the-users-cleaner-is-dorota-60", "2025-03-20", "reference",
     "The user's cleaner is Dorota, 60 GBP cash per visit", ["dorota"]),
    ("marigold-van", "2025-01-18", "user",
     said("The user's campervan Marigold is a 1998 Volkswagen T4.",
          "our camper marigold, 98 VW T4"),
     ["marigold"]),
    ("avon-autos", "2025-01-18", "reference", "Avon Autos services the campervan.",
     ["avon_autos", "marigold"]),
    ("rent", "2025-01-06", "reference",
     "Rent is 1,240 GBP a month to Clifton Lets, due on the 3rd.", ["clifton_lets"]),
    ("gym", "2025-01-25", "user", said("Gym closes at 20:00 on Sundays.", "gym shuts 8pm sundays"),
     []),
    ("council-tax", "2025-02-05", "reference",
     said("Council tax is paid by direct debit on the 15th.", "council tax dd on the 15th"), []),
    ("coffee", "2025-01-06", "preference",
     said("The user takes coffee black with no sugar.", "black coffee no sugar"), []),
    ("valencia", "2025-02-12", "project",
     said("The user and Callum fly to Valencia on 19 July for a week.",
          "cal and i fly to valencia 19th july"), ["callum", "valencia"]),
]
m.DAILY = [
    ("2025-02-20", "1740039000000000000-4318", "08:14",
     "read_file work/review.txt: Owen moved the quarterly review to Thursday 6 March at 15:00",
     ["owen"]),
    ("2025-02-24", "1740422400000000000-5027", "18:42",
     "read_file notes/marigold.txt: Marigold needs a new clutch, 610 GBP", ["marigold"]),
    ("2025-03-04", "1741089900000000000-6631", "12:09",
     "read_file health/knee.txt: Dr Brandt says the knee can take light jogging from April",
     ["lucia"]),
    ("2025-03-08", "1741464900000000000-7145", "20:17",
     "read_file notes/family.txt: Bern's 75th birthday lunch is Saturday 10 May", ["bernadette"]),
    ("2025-03-11", "1741685400000000000-2290", "09:33",
     "read_file pets/vaccines.txt: Juniper is due her annual booster on 2 April", ["juniper"]),
    ("2025-03-14", "1741949400000000000-8812", "10:52",
     "web_search tip opening hours: Household recycling centres open 08:00 to 17:00, booking "
     "required", []),
    ("2025-03-17", "1742239500000000000-3904", "19:28",
     "read_file notes/graham.txt: Graham is home from hospital and walking with one crutch",
     ["graham"]),
    ("2025-03-20", "1742504700000000000-1276", "21:07",
     "remember The user's cleaner is Dorota, 60 GBP cash per visit: the-users-cleaner-is-dorota-60",
     ["dorota"]),
    ("2025-03-25", "1742924700000000000-6058", "17:46",
     "read_file notes/shopping.txt: oat milk, bin bags, juno's chews, batteries", ["juniper"]),
    ("2025-03-28", "1743148500000000000-9417", "07:58",
     "read_file work/oncall.txt: On-call rota: weeks 14 and 18, swap requests go to owen",
     ["owen"]),
    ("2025-04-02", "1743600000000000000-5583", "13:24",
     "read_file notes/garden.txt: Plant the seed potatoes after the last frost, mid April", []),
]
m.QUESTIONS = [
    ("qa01", "alias", "What routine did my physical therapist prescribe?", "clamshells",
     ["facts/lucia-exercises"]),
    ("qa02", "alias", "What holiday dates did my line manager sign off?", "14 to 25 July",
     ["facts/owen-leave"]),
    ("qa03", "alias", "When is my father-in-law's operation?", "12 March", ["facts/graham-hip"]),
    ("qa04", "alias", "What is my aunt's phone number?", "01792 448113", ["facts/bern-landline"]),
    ("qa05", "alias", "What should our greyhound avoid eating?", "chicken",
     ["facts/juniper-food"]),
    ("qa06", "alias", "Which day does our cleaner come?", "Friday", ["facts/dorota-fridays"]),
    ("qa07", "alias", "How much will fixing our campervan cost?", "610",
     ["daily/2025-02-24.md:1"]),
    ("qa08", "alias", "What food is off limits for my husband?", "gluten",
     ["facts/callum-coeliac"]),
    ("qa09", "alias", "When is my appraisal with my line manager?", "6 March",
     ["daily/2025-02-20.md:1"]),
    ("qa10", "alias", "When can I start running again according to my physical therapist?",
     "April", ["daily/2025-03-04.md:1"]),
    ("qa11", "alias", "When is my aunt's party?", "10 May", ["daily/2025-03-08.md:1"]),
    ("qa12", "alias", "When does our greyhound need vaccinating?", "2 April",
     ["daily/2025-03-11.md:1"]),
    ("qb01", "bridge", "Which garage looks after the vehicle needing a clutch?", "Avon Autos",
     ["facts/avon-autos"]),
    ("qb02", "bridge", "What is the address of the firm where my line manager works?",
     "Temple Quay", ["facts/halyard-office"]),
    ("qb03", "bridge", "What medication does the relative living in Swansea take?", "metformin",
     ["facts/bern-diabetic"]),
    ("qb04", "bridge", "When is the birthday of the man getting his hip replaced?", "2 June",
     ["facts/graham-birthday"]),
    ("qb05", "bridge", "Which vet looks after the dog who is scared of the hoover?", "Severn Vets",
     ["facts/juniper-vet"]),
    ("qs01", "single", "Where does Graham live?", "Cardiff", ["facts/graham-cardiff"]),
    ("qs02", "single", "What is Bernadette's diabetes medication?", "metformin",
     ["facts/bern-diabetic"]),
    ("qs03", "single", "When does the gym close on Sundays?", "20:00", ["facts/gym"]),
    ("qs04", "single", "When is council tax paid?", "15th", ["facts/council-tax"]),
    ("qs05", "single", "What time is physio?", "18:15", ["facts/physio-tuesdays"]),
    ("qs06", "single", "Who is my PT?", "Lucia Brandt", ["facts/lucia-pt"]),
    ("qh01", "hub", "Tell me everything about my aunt.", "", "bernadette"),
    ("qh02", "hub", "What do I know about Graham?", "", "graham"),
    ("qh03", "hub", "What's my history with my physical therapist?", "", "lucia"),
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
            m.main.__globals__["sys"].argv = ["make_holdout4.py"]
            m.main()
