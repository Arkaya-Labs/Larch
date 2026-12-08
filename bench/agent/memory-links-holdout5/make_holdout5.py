#!/usr/bin/env python3
"""Writes the fifth held-out relational memory set, written without reading the system under test
(the link extractor, the index, the example runner, or the main set's README). It exists because real memory has people with dozens of lines, while the earlier sets had
at most about eight per person:

- a heavy person: the user's husband Matteo, named in 36 lines (three captured facts and daily
  chatter over seven months), and a second heavy person, the user's sister Freya, in 20 lines;
- answers that never say the name ("Flight ZX417 ... booked for him", "Her new mobile number
  ..."): single questions whose words overlap the answer line, each with a line that does name
  the person and shares the question's word but not the answer (a feature that favours lines
  naming the husband would push the real answer out);
- alias questions about the heavy people, among the many other lines that name them;
- hub questions whose answers are only the person's fact lines (line 7 of the facts that link
  them), not the daily chatter: a good listing surfaces the facts, not the oldest notes;
- traps: friend Bill and the electricity bill, friend Will and "my passport will expire", Tom's
  router line beside the router password, some questions in lowercase as a model might type them.

Same checks and question kinds as make_links.py, whose functions it reuses; the no-overlap check
covers the `Said:` line too. `--check` exits 1 unless the files on disk are exactly what this
writes.

    python3 bench/agent/memory-links-holdout5/make_holdout5.py [--check]
"""

import datetime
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
    "matteo": ["Matteo", "Matteo Lind", "Teo", "husband", "my husband"],
    "fenwick": ["Fenwick & Strand", "Fenwick"],
    "ingrid": ["Ingrid", "Ingrid Lind", "mother-in-law", "my mother-in-law"],
    "freya": ["Freya", "Freya Marsh", "sister", "my sister"],
    "isla": ["Isla", "niece", "my niece"],
    "dev": ["Dev"],
    "ada": ["Ada", "daughter", "my daughter"],
    "felix": ["Felix", "son", "my son"],
    "kaur": ["Mrs Kaur", "Kaur"],
    "bill": ["Bill", "Bill Hartley"],
    "will": ["Will", "Will Danvers"],
    "tom": ["Tom", "Tom Pickering"],
    "sanjay": ["Sanjay", "Sanjay Mehta"],
    "sato": ["Dr Sato", "Sato", "dentist", "my dentist"],
}
m.FACTS = [
    ("matteo-husband", "2025-09-01", "user",
     said("The user's husband Matteo Lind is a structural engineer at Fenwick & Strand.",
          "my husband teo is a structural engineer at fenwick and strand"),
     ["matteo", "fenwick"]),
    ("matteo-shellfish", "2025-09-01", "user",
     said("Matteo is allergic to shellfish.", "teo is allergic to shellfish"), ["matteo"]),
    ("matteo-birthday", "2025-10-30", "user",
     said("Matteo's birthday is 9 November.", "teo's birthday is 9 nov"), ["matteo"]),
    ("commute", "2025-09-08", "user",
     said("He takes the 07:52 train to Wakefield on weekdays.", "he gets the 7.52 to wakefield"),
     []),
    ("anniversary", "2026-02-20", "project",
     "The anniversary dinner is at Lark & Vine on 22 March at 19:30.", []),
    ("freya-sister", "2025-09-01", "user",
     said("The user's sister Freya Marsh lives in Glasgow.", "my sister freya lives in glasgow"),
     ["freya"]),
    ("freya-midwife", "2025-09-10", "user",
     said("Freya works nights as a midwife at the Royal Infirmary.",
          "freya's a midwife, nights at the RI"), ["freya"]),
    ("isla-six", "2025-10-05", "user",
     said("Freya's daughter Isla turns six on 18 May.", "isla is 6 on 18 may"), ["freya", "isla"]),
    ("ingrid-harrogate", "2025-10-20", "user",
     "Ingrid Lind, the user's mother-in-law, lives in Harrogate.", ["ingrid"]),
    ("ada-school", "2025-09-01", "user", "Ada is in Year 5 at Moorfield Primary.", ["ada"]),
    ("ada-piano", "2025-09-15", "user",
     said("Ada has piano lessons on Mondays at 16:30 with Mrs Kaur.", "ada piano mondays 4.30"),
     ["ada", "kaur"]),
    ("felix-swim", "2025-09-15", "user",
     "Felix swims for the Kirkstall Otters swim club on Saturday mornings.", ["felix"]),
    ("felix-cats", "2025-10-09", "user",
     said("Felix is allergic to cats.", "felix cant be near cats"), ["felix"]),
    ("bill-friend", "2025-09-20", "user",
     said("Bill Hartley is the user's friend from the climbing club.", "bill from climbing"),
     ["bill"]),
    ("bill-mobile", "2025-09-20", "reference", "Bill Hartley's mobile is 07700 900245.", ["bill"]),
    ("electricity-bill", "2025-10-02", "reference",
     said("The electricity bill is due on the 28th.", "electric bill due the 28th"), []),
    ("will-friend", "2025-11-02", "user",
     said("Will Danvers is the user's friend from university.", "will from uni"), ["will"]),
    ("passport", "2026-01-10", "user",
     said("The user's passport will expire in June.", "my passport will expire in june"), []),
    ("tom-neighbour", "2025-10-11", "user",
     said("Tom Pickering next door works in IT.", "tom next door does IT"), ["tom"]),
    ("router-password", "2025-12-12", "reference",
     said("The router password is on the sticker under it.", "wifi password is on the sticker"),
     []),
    ("green-bin", "2025-09-03", "reference", "The green bin goes out on Wednesday night.", []),
    ("dentist", "2025-09-24", "reference",
     said("The user's dentist is Dr Sato at Headingley Dental.", "my dentist is dr sato"),
     ["sato"]),
    ("work", "2025-09-01", "user",
     said("The user works as a housing officer at Aire Valley Council.",
          "i'm a housing officer at the council"), []),
]

# (date, HH:MM, text after "chat <id>: ", names); the chat ID is the minute's Unix time.
NOTES = [
    ("2025-09-01", "08:05", "read_file school/term.txt: Autumn term starts Wednesday 3 September",
     []),
    ("2025-09-03", "15:40", "read_file notes/family.txt: Matteo picked up Ada and Felix from "
     "school", ["matteo", "ada", "felix"]),
    ("2025-09-05", "18:20", "web_search leeds weather weekend: Rain on Saturday, dry Sunday", []),
    ("2025-09-07", "11:10", "read_file notes/week.txt: Dinner with Matteo at Lark & Vine on "
     "Saturday", ["matteo"]),
    ("2025-09-08", "19:25", "read_file notes/home.txt: Window cleaner comes every fourth Tuesday",
     []),
    ("2025-09-10", "20:15", "read_file notes/family.txt: Freya rang, she is moving flats in "
     "October", ["freya"]),
    ("2025-09-12", "09:30", "read_file notes/week.txt: Matteo plays five-a-side at Kirkstall "
     "Leisure Centre on Tuesdays at 20:00", ["matteo"]),
    ("2025-09-15", "17:55", "read_file notes/shopping.txt: oat milk, bin bags, batteries, "
     "birthday card", []),
    ("2025-09-18", "07:45", "read_file notes/family.txt: Matteo is away in Newcastle for a site "
     "visit until Thursday", ["matteo"]),
    ("2025-09-22", "19:05", "read_file notes/climbing.txt: Climbing with Bill on Thursday at "
     "19:00", ["bill"]),
    ("2025-09-25", "18:30", "read_file notes/home.txt: Matteo fixed the shed door", ["matteo"]),
    ("2025-09-26", "12:35", "web_search yoga headingley: Thursday yoga at St Chad's hall starts "
     "at 18:00", []),
    ("2025-09-29", "08:50", "read_file school/ada.txt: Ada's class assembly is 10 October at "
     "09:00", ["ada"]),
    ("2025-10-01", "09:15", "read_file work/team.txt: Sanjay is covering my cases while I am on "
     "leave", ["sanjay"]),
    ("2025-10-02", "21:00", "read_file travel/lisbon.txt: Matteo booked the flight to Lisbon for "
     "2 August", ["matteo"]),
    ("2025-10-05", "16:20", "read_file notes/family.txt: Video call with Freya and Isla",
     ["freya", "isla"]),
    ("2025-10-07", "16:55", "read_file school/ada.txt: Ada wants to try the climbing club",
     ["ada"]),
    ("2025-10-09", "12:40", "read_file notes/family.txt: Matteo took Felix to his swimming gala",
     ["matteo", "felix"]),
    ("2025-10-12", "10:00", "read_file notes/garden.txt: Plant the tulip bulbs before November",
     []),
    ("2025-10-14", "13:25", "read_file notes/family.txt: Matteo says the dentist on Kirkgate is "
     "cheaper than ours", ["matteo"]),
    ("2025-10-16", "10:40", "read_file work/cases.txt: Housing panel meets on the first Monday of "
     "each month", []),
    ("2025-10-18", "17:35", "read_file notes/home.txt: Freya lent us her gazebo; return it by "
     "Sunday 26 October", ["freya"]),
    ("2025-10-20", "14:10", "read_file notes/family.txt: Lunch with Matteo and Ingrid at the "
     "garden centre", ["matteo", "ingrid"]),
    ("2025-10-23", "08:30", "web_search half term leeds: Half term is 27 to 31 October", []),
    ("2025-10-25", "21:05", "read_file notes/home.txt: Clocks go back tonight", []),
    ("2025-10-27", "19:45", "read_file notes/recipes.txt: Matteo cooked the risotto from the "
     "green book", ["matteo"]),
    ("2025-10-28", "19:35", "read_file notes/family.txt: Phoned Freya about Isla's party plans",
     ["freya", "isla"]),
    ("2025-10-30", "07:55", "read_file school/felix.txt: Felix needs a costume for the Halloween "
     "disco", ["felix"]),
    ("2025-11-01", "11:20", "read_file notes/family.txt: Freya is getting married on 12 "
     "September in Oban", ["freya"]),
    ("2025-11-03", "22:10", "read_file notes/week.txt: Matteo is working late every night this "
     "week on the bridge bid", ["matteo"]),
    ("2025-11-06", "09:05", "read_file work/team.txt: Team meeting moved to Thursdays at 10:00, "
     "Sanjay chairing", ["sanjay"]),
    ("2025-11-09", "23:15", "read_file notes/week.txt: Matteo's birthday drinks at the Reliance "
     "with his team", ["matteo"]),
    ("2025-11-10", "08:15", "read_file notes/money.txt: Council tax direct debit moved to the "
     "15th", []),
    ("2025-11-12", "20:40", "read_file notes/family.txt: Sent Freya the photos from half term",
     ["freya"]),
    ("2025-11-15", "18:00", "read_file notes/week.txt: Matteo and Felix went to the rugby at "
     "Headingley", ["matteo", "felix"]),
    ("2025-11-18", "12:00", "read_file notes/home.txt: Paid the water bill, 41 GBP", []),
    ("2025-11-20", "15:20", "read_file school/felix.txt: Felix's flu spray is at school on 4 "
     "December", ["felix"]),
    ("2025-11-21", "21:35", "read_file notes/week.txt: Matteo missed the train home, back at "
     "21:30", ["matteo"]),
    ("2025-11-24", "08:10", "read_file notes/home.txt: The fence panel by the shed blew down",
     []),
    ("2025-11-25", "19:20", "read_file notes/family.txt: Freya's partner Dev is cooking Christmas "
     "dinner this year", ["freya", "dev"]),
    ("2025-11-28", "17:15", "read_file notes/home.txt: Matteo put the Christmas tree up with the "
     "kids", ["matteo"]),
    ("2025-12-01", "13:50", "web_search christmas markets leeds: The Christmas market runs to 21 "
     "December", []),
    ("2025-12-03", "20:25", "read_file notes/gifts.txt: Lego set for Felix, art box for Ada",
     ["felix", "ada"]),
    ("2025-12-04", "08:25", "read_file notes/week.txt: Matteo's work Christmas party is 12 "
     "December at the Corn Exchange", ["matteo"]),
    ("2025-12-08", "16:05", "read_file school/ada.txt: Ada's nativity is 16 December at 14:00, "
     "she is a shepherd", ["ada"]),
    ("2025-12-10", "18:45", "read_file notes/errands.txt: Matteo needs new glasses for driving at "
     "night", ["matteo"]),
    ("2025-12-12", "21:45", "read_file notes/home.txt: Wi-Fi keeps dropping in the evenings", []),
    ("2025-12-15", "11:30", "read_file notes/errands.txt: Matteo picked up the turkey from "
     "Haigh's butchers", ["matteo"]),
    ("2025-12-17", "20:05", "read_file notes/gifts.txt: Ordered a scooter for my niece Isla, 49 "
     "GBP", ["isla"]),
    ("2025-12-20", "09:40", "read_file notes/family.txt: Freya and Isla arrive on the 22nd, "
     "staying in the spare room", ["freya", "isla"]),
    ("2025-12-23", "15:00", "read_file notes/family.txt: Matteo and the kids are at Ingrid's until "
     "the 27th", ["matteo", "ingrid"]),
    ("2025-12-29", "10:35", "read_file notes/money.txt: Northfield Energy fixed tariff ends in "
     "May", []),
    ("2025-12-30", "17:00", "web_search fireworks roundhay: Roundhay Park fireworks are cancelled "
     "this year", []),
    ("2026-01-04", "12:15", "read_file notes/week.txt: Matteo started a dry January bet with Will",
     ["matteo", "will"]),
    ("2026-01-06", "09:20", "read_file work/team.txt: Sanjay Mehta is acting team lead until "
     "March", ["sanjay"]),
    ("2026-01-08", "13:05", "read_file notes/money.txt: Home insurance renews on 14 February, "
     "quote 312 GBP", []),
    ("2026-01-09", "22:30", "read_file notes/week.txt: Dinner with Matteo and Freya at the Thai "
     "place on Call Lane", ["matteo", "freya"]),
    ("2026-01-12", "17:25", "read_file school/felix.txt: Felix lost his school jumper again",
     ["felix"]),
    ("2026-01-15", "19:10", "read_file notes/family.txt: Matteo got the promotion to associate "
     "director at Fenwick & Strand, starts 1 April", ["matteo", "fenwick"]),
    ("2026-01-17", "10:25", "read_file notes/family.txt: Freya's flat move is done, she is on "
     "Byres Road now", ["freya"]),
    ("2026-01-19", "20:50", "read_file notes/family.txt: Freya asked for the lasagne recipe",
     ["freya"]),
    ("2026-01-21", "08:40", "read_file notes/car.txt: Matteo dropped the car at the garage for a "
     "new clutch", ["matteo"]),
    ("2026-01-22", "07:50", "read_file notes/home.txt: Boiler pressure was low again, topped it "
     "up", []),
    ("2026-01-25", "07:30", "web_search gritting routes leeds: Our road is on the secondary "
     "gritting route", []),
    ("2026-01-28", "15:35", "read_file notes/family.txt: Matteo picked up the kids", ["matteo"]),
    ("2026-01-30", "11:55", "read_file work/cases.txt: Annual leave request for the Easter "
     "holidays went in", []),
    ("2026-02-01", "18:05", "read_file notes/family.txt: Freya's hen do is in Edinburgh on 25 "
     "July", ["freya"]),
    ("2026-02-03", "21:20", "read_file notes/family.txt: Matteo's mum Ingrid arrives 4 April for "
     "a week", ["matteo", "ingrid"]),
    ("2026-02-05", "09:00", "read_file notes/car.txt: The car's MOT is due on 30 April", []),
    ("2026-02-08", "19:30", "read_file notes/week.txt: Matteo has a cold, skipping five-a-side",
     ["matteo"]),
    ("2026-02-10", "12:25", "read_file school/felix.txt: Felix's parents evening is 24 February "
     "at 17:40", ["felix"]),
    ("2026-02-11", "16:45", "read_file notes/errands.txt: His reading glasses are ready to collect "
     "from Wardle Opticians, 85 GBP", []),
    ("2026-02-12", "09:35", "web_search pancake day 2026: Shrove Tuesday is 17 February", []),
    ("2026-02-14", "20:00", "read_file notes/week.txt: Valentine's dinner with Matteo, table at "
     "20:00", ["matteo"]),
    ("2026-02-16", "10:15", "read_file notes/family.txt: Freya sent the wedding invitations, RSVP "
     "by 1 May", ["freya"]),
    ("2026-02-18", "18:10", "read_file notes/home.txt: Smoke alarm in the hall needs a battery",
     []),
    ("2026-02-19", "11:45", "read_file travel/passports.txt: Matteo's passport is valid until 2031",
     ["matteo"]),
    ("2026-02-19", "11:50", "read_file travel/passports.txt: Felix's passport renewal sent off, "
     "should take three weeks", ["felix"]),
    ("2026-02-22", "14:30", "read_file notes/garden.txt: Order seed potatoes before the end of "
     "March", []),
    ("2026-02-24", "19:40", "read_file notes/climbing.txt: Bill says the climbing wall is due to "
     "reopen on 2 March", ["bill"]),
    ("2026-02-25", "17:05", "read_file school/ada.txt: Matteo took Ada to her piano exam",
     ["matteo", "ada"]),
    ("2026-02-26", "21:15", "read_file notes/home.txt: Tom thinks the problem is my router",
     ["tom"]),
    ("2026-02-26", "21:25", "web_search wifi drops evenings: Restarting the router weekly can "
     "help with dropouts", []),
    ("2026-02-27", "08:35", "read_file notes/appointments.txt: His dentist appointment moved to "
     "3 April at 10:15", []),
    ("2026-02-28", "08:20", "read_file school/ada.txt: Ada's school photos are on 12 March",
     ["ada"]),
    ("2026-03-01", "12:05", "read_file notes/family.txt: Freya's night shifts change to days from "
     "April", ["freya"]),
    ("2026-03-02", "07:20", "read_file notes/week.txt: Matteo is in London Tuesday to Wednesday "
     "for the bid", ["matteo"]),
    ("2026-03-03", "16:30", "read_file notes/home.txt: Library books are due back on 21 March", []),
    ("2026-03-03", "17:10", "read_file notes/car.txt: Car tax renews at the end of May", []),
    ("2026-03-04", "10:50", "read_file travel/boston.txt: Flight ZX417 to Boston leaves Friday 13 "
     "March at 18:40, booked for him", []),
    ("2026-03-04", "11:05", "read_file notes/contacts.txt: Her new mobile number is 07700 900731",
     []),
    ("2026-03-05", "18:15", "read_file notes/home.txt: Tom fixed the printer, it needed new "
     "drivers", ["tom"]),
    ("2026-03-06", "09:45", "read_file notes/home.txt: Matteo booked the boiler service for 17 "
     "March", ["matteo"]),
    ("2026-03-06", "20:30", "read_file notes/music.txt: Will's band plays the Brudenell on 6 "
     "March", ["will"]),
    ("2026-03-07", "13:15", "read_file notes/family.txt: Her coach from Glasgow gets in at 11:05 "
     "on Saturday 14 March", []),
    ("2026-03-08", "11:40", "read_file notes/home.txt: Recycling centre needs a booking at "
     "weekends", []),
    ("2026-03-08", "19:55", "read_file notes/family.txt: Freya is coming down for Mother's Day "
     "weekend", ["freya"]),
    ("2026-03-09", "09:10", "read_file work/team.txt: Sanjay is leaving at the end of April",
     ["sanjay"]),
    ("2026-03-09", "18:25", "read_file notes/trailer.txt: Bill is lending us his trailer on 14 "
     "March", ["bill"]),
    ("2026-03-10", "08:00", "read_file travel/lisbon.txt: Will is driving us to the airport early "
     "on 2 August", ["will"]),
    ("2026-03-10", "12:30", "read_file notes/week.txt: Matteo and Ada made pancakes for the school "
     "bake sale", ["matteo", "ada"]),
    ("2026-03-10", "19:15", "read_file notes/family.txt: Freya wants Ada as a flower girl",
     ["freya", "ada"]),
    ("2026-03-11", "07:40", "read_file notes/week.txt: Matteo is taking Felix to football training "
     "on Sunday", ["matteo", "felix"]),
    ("2026-03-11", "17:50", "read_file notes/family.txt: Freya is doing the Glasgow 10K on 19 "
     "April", ["freya"]),
]


def chat(date, at, n):
    """A chat ID as the app writes it: the minute in Unix nanoseconds, then a fixed suffix."""
    t = datetime.datetime.strptime(f"{date} {at}", "%Y-%m-%d %H:%M")
    secs = int(t.replace(tzinfo=datetime.timezone.utc).timestamp())
    return f"{secs}000000000-{1000 + n * 7919 % 9000}"


m.DAILY = [(d, chat(d, at, i), at, text, names) for i, (d, at, text, names) in enumerate(NOTES)]


def note(part):
    """The key of the one daily line whose text holds `part`."""
    seen, hits = {}, []
    for date, _, _, text, _ in m.DAILY:
        seen[date] = seen.get(date, 0) + 1
        if part in text:
            hits.append(f"daily/{date}.md:{seen[date]}")
    assert len(hits) == 1, (part, hits)
    return hits[0]


m.QUESTIONS = [
    # The answer line names no one; a line that names the person shares the question's word.
    ("ps01", "single", "What time is my husband's flight?", "18:40", [note("ZX417")]),
    ("ps02", "single", "When is my husband's dentist appointment?", "3 April",
     [note("His dentist")]),
    ("ps03", "single", "Where do I collect my husband's reading glasses?", "Wardle Opticians",
     [note("Wardle")]),
    ("ps04", "single", "which train does my husband take in the morning", "07:52",
     ["facts/commute"]),
    ("ps05", "single", "When is our anniversary dinner?", "22 March", ["facts/anniversary"]),
    ("ps06", "single", "What is my sister's new mobile number?", "07700 900731",
     [note("Her new mobile")]),
    ("ps07", "single", "when does my sister's coach get in", "11:05", [note("Her coach")]),
    # Traps: a name that is also a common word, and two lines that share the asked word.
    ("pt01", "single", "when is the electricity bill due", "28th", ["facts/electricity-bill"]),
    ("pt02", "single", "when will my passport expire", "June", ["facts/passport"]),
    ("pt03", "single", "What is the router password?", "sticker", ["facts/router-password"]),
    ("pt04", "single", "what's bill's mobile number", "07700 900245", ["facts/bill-mobile"]),
    ("pt05", "single", "what did tom say about my router", "problem", [note("Tom thinks")]),
    ("pt06", "single", "Who is my dentist?", "Sato", ["facts/dentist"]),
    # Ordinary questions about other things.
    ("po01", "single", "which night does the green bin go out", "Wednesday", ["facts/green-bin"]),
    ("po02", "single", "When is the car's MOT due?", "30 April", [note("MOT")]),
    ("po03", "single", "When are Ada's piano lessons?", "Mondays", ["facts/ada-piano"]),
    ("po04", "single", "Which swim club is Felix in?", "Kirkstall Otters", ["facts/felix-swim"]),
    ("po05", "single", "When is the boiler service?", "17 March", [note("boiler")]),
    ("po06", "single", "When are the library books due back?", "21 March", [note("Library")]),
    ("pa01", "alias", "What can't my husband eat?", "shellfish", ["facts/matteo-shellfish"]),
    ("pa02", "alias", "When was my husband born?", "9 November", ["facts/matteo-birthday"]),
    ("pa03", "alias", "What new role did my husband land?", "associate director",
     [note("promotion")]),
    ("pa04", "alias", "When is my husband's football?", "Tuesdays", [note("plays five-a-side")]),
    ("pa05", "alias", "When is my husband's mother coming to stay?", "4 April",
     [note("mum Ingrid")]),
    ("pa06", "alias", "What is my sister's profession?", "midwife", ["facts/freya-midwife"]),
    ("pa07", "alias", "When is my sister's wedding?", "12 September", [note("getting married")]),
    ("pa08", "alias", "What did my sister loan us?", "gazebo", [note("gazebo")]),
    ("pa09", "alias", "When is my niece's birthday?", "18 May", ["facts/isla-six"]),
    ("pa10", "alias", "Where is my sister's bachelorette party?", "Edinburgh", [note("hen do")]),
    ("pb01", "bridge", "What is the phone number of the man lending us his trailer?",
     "07700 900245", ["facts/bill-mobile"]),
    ("pb02", "bridge", "Which city is the relative who lent us a gazebo in?", "Glasgow",
     ["facts/freya-sister"]),
    ("pb03", "bridge", "Where is the gig of the friend driving us to the airport?", "Brudenell",
     [note("band plays")]),
    # Hub answers are the person's fact lines only (filtered below).
    ("ph01", "hub", "Tell me everything about my husband.", "", "matteo"),
    ("ph02", "hub", "what do you know about teo", "", "matteo"),
    ("ph03", "hub", "What do you know about Freya?", "", "freya"),
    ("ph04", "hub", "Tell me everything about my sister.", "", "freya"),
]

every_line_questions = m.questions


def questions(lines, oracle):
    """make_links's questions, with each hub's answers cut to the person's fact lines."""
    qs = every_line_questions(lines, oracle)
    for q in qs:
        if q["kind"] == "hub":
            q["answers"] = [k for k in q["answers"] if k.startswith("facts/")]
    return qs


# make_links.main looks `questions` up in its module, so it writes the filtered hubs.
m.questions = questions

if __name__ == "__main__":
    # No base set: an empty one, so make_links adds nothing of bench/agent/memory.
    with tempfile.TemporaryDirectory() as base:
        for sub in ("facts", "daily"):
            (pathlib.Path(base) / sub).mkdir()
        (pathlib.Path(base) / "questions.json").write_text("[]")
        m.BASE = pathlib.Path(base)
        if sys.argv[1:] != ["--check"]:
            m.main.__globals__["sys"].argv = ["make_holdout5.py"]
            m.main()
            sys.exit()
        files, lines = m.build()
        oracle = m.links(lines)
        qs = m.questions(lines, oracle)
        files["links.json"] = m.json.dumps(oracle, indent=1, ensure_ascii=False) + "\n"
        files["questions.json"] = m.json.dumps(qs, indent=1, ensure_ascii=False) + "\n"
        bad = [rel for rel, text in files.items()
               if not (HERE / rel).is_file() or (HERE / rel).read_text(encoding="utf-8") != text]
        written = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file()}
        extra = written - set(files) - {"make_holdout5.py"}
        if bad or extra:
            print("differs:", bad, "extra:", sorted(extra))
            sys.exit(1)
        print(f"ok: {len(lines)} lines, {len(qs)} questions")
