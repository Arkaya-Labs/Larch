//! Adaptive mode, made so that nobody waits for it: the desktop app's, and `larch serve --adaptive`'s, which
//! has no window and so is never in front ([`Follower`]). While a person is at the machine Larch
//! runs the engine's behind plan ([`MemoryPlan`]), whether or not its window is in front: all
//! the memory the other apps do not use, and a smaller or larger share as they take or leave some.
//! What they hold but do not use it finds by trying, and what they miss it gives back.
//! Coming to Larch, or a look at it, switches nothing. With nobody there (the display sleeps) and work to
//! do it goes on trying, short of where macOS writes the other apps' memory to disk, and gives that back
//! as the work ends or the display wakes. The front plan, all it can take, made who came back wait 11.6 s
//! for a 4 GB app (m18, 22 Dec 2026). A switch reloads the engine and pauses the answers under way, which
//! go on from the same word. On by default on a Mac's GPU (`adaptive_by_default`); the user can turn it off.
//!
//! [`Switcher`] decides; `watch` looks twice a second, five times while the engine works, and applies its switches on a thread of its own.
//! The numbers were measured on a 24 GB M5 in December 2026.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::{Larch, MemoryPlan};

/// How often the machine is looked at, and while the engine's memory is wired, until it has rested for [`RESTS`]: an app takes 6 GB
/// within two seconds, and what macOS writes to swap until Larch lets go comes back at 0.25 GB a second.
const POLL: Duration = Duration::from_millis(500);
const POLL_WORKING: Duration = Duration::from_millis(200);

/// How often an idle engine's memory is brought back while the window has focus: macOS takes it within
/// seconds, and the next message would wait for it.
const WARM_EVERY: Duration = Duration::from_secs(10);

/// How long the display sleeps before nobody is there: not a pause to think.
const AWAY_AFTER: Duration = Duration::from_secs(5 * 60);

/// How long after the last work a job still counts as running: an agent waits for its tools.
const WORK_ENDS: Duration = Duration::from_secs(60);

/// Larch gives memory back when the other apps want this much of what it was given (two of the
/// store's steps on the 35B MoE; the count itself moves by up to 0.6 GB while Larch runs), for
/// [`SHORT_FOR`]; at once at [`SHORT_NOW`], where all of it came since the last look, or where they took
/// [`GROWS`] in each of the last two looks and will want [`SHORT`] by the next, at the last one's pace. At the
/// slower one's, a look later, an app's 3 GB came back in 0.4 to 5.1 s and not 0.2 to 2.7 (m13, 25 Dec 2026).
const SHORT: u64 = 1300 << 20;
const SHORT_FOR: Duration = Duration::from_secs(2);
const SHORT_NOW: u64 = 2 << 30;
const GROWS: u64 = 64 << 20;

/// Larch takes more when the other apps left this much for [`SPARE_FOR`], at most every [`GROW_GAP`]
/// and unseen: its window behind, or nobody touching the machine for [`UNSEEN`]. A switch pauses the
/// answers for about 1.6 s on the 35B MoE.
const SPARE: u64 = 3 << 29;
const SPARE_FOR: Duration = Duration::from_secs(30);
const GROW_GAP: Duration = Duration::from_secs(40);
const UNSEEN: Duration = Duration::from_secs(60);

/// Memory the other apps take back from the compressor or swap while it takes other memory of theirs is
/// memory they miss, which the count of what they hold cannot show ([`crate::behind_learned`]): what
/// comes back into free memory pushes nobody out. They always take some back, so what counts is a
/// bucket each for what came back and what went, which drain [`TAKES`] a second (a quiet 24 GB M5 took
/// back 0 to 24 pages a second at the median, 419 at p90). At [`MISSED`] in both Larch gives [`GIVES`]
/// back; up to [`CALM`] back, nobody misses anything.
const TAKES: u64 = 800 << 14;
const CALM: u64 = 8_000 << 14;
const MISSED: u64 = SHORT;
const GIVES: u64 = 1600 << 20;

/// What comes back within this of a load or a switch is what the load itself pushed out: the first
/// read of an app in use took back 1.3 to 2.7 GB after three loads, and the next ones nothing.
const LOAD_SETTLES: Duration = Duration::from_secs(15);

/// macOS unwires an engine at rest for this long, and may compress its memory, which then comes back
/// within [`WIRES`] of its next work.
const RESTS: Duration = Duration::from_secs(2);
const WIRES: Duration = Duration::from_secs(3);

/// What stays squeezed out for this much work, with a person in the other apps and nobody missing
/// anything, is memory Larch may use. Then it also tries for more than the count leaves it, up to a
/// share of [`ENOUGH`]: macOS squeezes an idle app's memory only once something asks for it, and only
/// that shows it is idle. m13 stayed at 0.3 of its experts beside an app that held 5 GB and used none of
/// it (22 Dec 2026); at 0.8 it is 13 % slower than whole. Either way it grows by [`TRIES`] at most. With
/// nobody there ([`AWAY_AFTER`]) it only tries.
const PROVES: Duration = Duration::from_secs(30);
const TRIES: u64 = 2 << 30;
const ENOUGH: f64 = 0.8;

/// After the other apps missed memory Larch stays at what they left it, until they hold [`SHORT`] less
/// or this long.
const HURT_FOR: Duration = Duration::from_secs(60 * 60);

/// How long after a switch the engine refused the next one waits, unless the app says something
/// changed.
const FAILED_GAP: Duration = Duration::from_secs(10);

/// The store shares past which a switch changes nothing: the largest the engine takes, and the least.
const MOST: f64 = 0.95;
const LEAST: f64 = 0.2;

/// Why Larch takes no more memory, whoever is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// An app the user listed for calls is open.
    Call,
    /// The machine runs on its battery.
    Battery,
    /// The model's experts lie on a disk too slow to read them from as it answers ([`Switcher::slow`]).
    Disk,
}

impl Limit {
    /// The limit now: the machine is on `battery` or not, `open` are the open apps, and `calls`
    /// the user's list, matched whatever the case. A call comes first: it ends sooner.
    // shortcut: an open app counts as a call; read the camera or microphone once people list apps
    // they keep open all day.
    pub fn of(battery: bool, calls: &[String], open: &[String]) -> Option<Limit> {
        let is = |a: &String| calls.iter().any(|c| c.to_lowercase() == a.to_lowercase());
        match open.iter().any(is) {
            true => Some(Limit::Call),
            false => battery.then_some(Limit::Battery),
        }
    }

    /// `call`, `battery` or `disk`, as the app's state names it.
    pub fn name(self) -> &'static str {
        match self {
            Limit::Call => "call",
            Limit::Battery => "battery",
            Limit::Disk => "disk",
        }
    }
}

/// The user's list of apps for calls from what they typed: names between commas, each once,
/// without `.app`.
pub fn call_apps(typed: &str) -> Vec<String> {
    let mut apps: Vec<String> = Vec::new();
    for a in typed.split(',') {
        let a = a.trim();
        let a = a.strip_suffix(".app").unwrap_or(a);
        if !a.is_empty() && !apps.iter().any(|b| b == a) {
            apps.push(a.into());
        }
    }
    apps
}

/// What the machine and the loaded engine look like now ([`Host::look`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    /// How long since the last input, None where that cannot be read.
    pub idle: Option<Duration>,
    /// The display sleeps.
    pub asleep: bool,
    /// A reply, an agent's turn or the engine is at work.
    pub busy: bool,
    /// The plan last asked of the engine.
    pub asked: Option<MemoryPlan>,
    /// The bytes that plan let the engine hold, None where it runs without a budget.
    pub given: Option<u64>,
    /// The bytes it held after its load ([`Self::needs`]).
    pub held: u64,
    /// The share of the experts in memory; None for a model without the store, whose KV alone (or,
    /// for an MoE loaded whole, a store) makes it smaller.
    pub share: Option<f64>,
    /// The context is shorter than the plan makes it where there is room.
    pub cut: bool,
    /// The engine holds more than the plan's budget, for its model's smallest load needs it.
    pub least: bool,
    /// The bytes the behind plan would let it hold now.
    pub room: Option<u64>,
    /// The engine computes, so its memory is wired.
    pub working: bool,
    /// How much more it can take before the other apps have too little to work in ([`crate::BehindRoom`]).
    pub reach: u64,
    /// The same with nobody there.
    pub reach_away: u64,
    /// What the other apps hold.
    pub theirs: u64,
    /// What programs took back from the compressor and swap since the machine started.
    pub returned: u64,
    /// What the compressor took from them since then.
    pub pushed_out: u64,
}

impl Look {
    /// The machine now and `larch`, which is `busy` or not, with a person who last touched the machine so
    /// long ago and whose display sleeps or not (`there`, [`person`]).
    pub fn of(larch: &Larch, busy: bool, there: (Option<Duration>, bool)) -> Look {
        let plan = larch.memory_plan();
        let room = (plan.asked).and_then(|_| crate::behind_room(plan.running.held));
        let (budget, room) = (room.map(|r| r.budget), room.unwrap_or_default());
        Look {
            idle: there.0,
            asleep: there.1,
            busy,
            asked: plan.asked,
            given: plan.running.budget,
            held: plan.running.held,
            share: plan.running.store_share,
            cut: plan.running.cut,
            least: plan.running.least,
            room: budget,
            working: larch.working(),
            reach: room.reach,
            reach_away: room.reach_away,
            theirs: room.theirs,
            returned: room.returned,
            pushed_out: room.pushed_out,
        }
    }

    /// The room under which a smaller budget than `given` frees memory. A model without the store may hold far
    /// less than its budget, for its KV pool is capped: with room for that and a load's margin it would only
    /// load again at the same size.
    fn needs(&self, given: u64) -> u64 {
        match self.share {
            Some(_) => given,
            None => given.min(self.held + SHORT),
        }
    }
}

/// How long since the last input, None where that cannot be read, and whether the display sleeps.
pub fn person() -> (Option<Duration>, bool) {
    (crate::input_idle(), crate::display_asleep())
}

/// Adaptive mode's state.
#[derive(Debug)]
pub struct Switcher {
    /// Adaptive mode is on.
    pub on: bool,
    /// The loaded model leaves experts in its file, and that lies on a slow disk ([`crate::slow_disk`]):
    /// it runs without a plan, whole where it fits, as with the mode off.
    pub slow: bool,
    /// The user's list of apps for calls ([`call_apps`]).
    pub calls: Vec<String>,
    /// What keeps Larch from taking more memory now, as last read.
    pub limit: Option<Limit>,
    /// The window has focus.
    focused: bool,
    /// Since when the display sleeps.
    asleep: Option<Instant>,
    /// It has for [`AWAY_AFTER`]: nobody is there.
    away: bool,
    /// When there was last work.
    worked: Option<Instant>,
    /// Since when the other apps want memory back, or leave some.
    short: Option<Instant>,
    spare: Option<Instant>,
    /// How much they wanted back at the last look, no more than now at the first after a load, and how much
    /// that had grown.
    lacked: u64,
    grew: u64,
    /// When the last switch ended.
    last: Option<Instant>,
    /// The room a switch could not shrink the engine to, and when.
    refused: Option<(u64, Instant)>,
    /// The most the engine was given since [`Self::forget_tries`].
    most: u64,
    /// The largest budget this model had, and the bytes it held under it.
    full: (u64, u64),
    /// When the engine's memory was last brought back, None since a switch or a new focus.
    warmed: Option<Instant>,
    /// What the other apps miss ([`Self::listen`]).
    ear: Ear,
}

/// What the switcher heard of the other apps' need since the last load or switch.
#[derive(Debug, Default)]
struct Ear {
    /// When the load or switch ended, and the budget it left the engine.
    from: Option<Instant>,
    given: Option<u64>,
    /// What programs had taken back and lost at the last look, and when that was.
    seen: Option<(u64, u64, Instant)>,
    /// Since when the engine is at rest, and since when it works.
    rests: Option<Instant>,
    works: Option<Instant>,
    /// The buckets of what came back and what went ([`MISSED`]), the work done with nobody missing
    /// anything ([`PROVES`]).
    came: u64,
    went: u64,
    calm: Duration,
    /// The room there was as the engine's size was proven, until [`Switcher::reach`] uses it.
    proven: Option<u64>,
    /// What the engine has past the count, how much of that nobody has proven yet, and how much it took
    /// with nobody there.
    past: u64,
    tried: u64,
    unseen: u64,
    /// What the engine was left when the other apps last missed some, what they held then, and when.
    hurt: Option<(u64, u64, Instant)>,
}

impl Ear {
    /// The engine's room past the count, and the most it may have, as they are now.
    fn learned(&self) -> (u64, u64) {
        (self.past, self.hurt.map_or(u64::MAX, |(left, _, _)| left))
    }
}

/// What to do now ([`Switcher::step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Switch the engine to this plan (None: adaptive mode off), as large as it may be now.
    Switch(Option<MemoryPlan>),
    /// Bring the model's memory back, for the message the user may be about to send.
    Warm,
    /// What the other apps have squeezed out now, they do not miss: this much of it more than before
    /// Larch may use.
    Settle(u64),
    /// Let the engine hold so many bytes past the count, and so many at most.
    Learned(u64, u64),
    /// Nothing until this time, or until a signal when None.
    Wait(Option<Instant>),
}

/// Whether `is` has held for `least` by `now`, `since` being when it began.
fn lasted(since: &mut Option<Instant>, is: bool, least: Duration, now: Instant) -> bool {
    match is {
        true => now.duration_since(*since.get_or_insert(now)) >= least,
        false => {
            *since = None;
            false
        }
    }
}

impl Switcher {
    /// A switcher whose window has focus.
    pub fn new(on: bool) -> Switcher {
        Switcher {
            on,
            slow: false,
            calls: Vec::new(),
            limit: None,
            focused: true,
            asleep: None,
            away: false,
            worked: None,
            short: None,
            spare: None,
            lacked: u64::MAX,
            grew: 0,
            last: None,
            refused: None,
            most: 0,
            full: (0, 0),
            warmed: None,
            ear: Ear::default(),
        }
    }

    /// The window gained (`true`) or lost focus.
    pub fn focus(&mut self, focused: bool) {
        if focused && !self.focused {
            self.warmed = None;
        }
        self.focused = focused;
    }

    /// The plan a model loads under: the behind one, since a person asks for a load. None with the mode
    /// off, or on a slow disk.
    pub fn load_plan(&self) -> Option<MemoryPlan> {
        (self.on && !self.slow).then_some(MemoryPlan::Behind)
    }

    /// Forgets what the engine had past the count: another model, or this one after a time without a
    /// plan, starts from the count. What it may have past it and at most, then.
    pub fn forget_tries(&mut self) -> (u64, u64) {
        (self.ear.past, self.ear.tried, self.ear.unseen) = (0, 0, 0);
        (self.refused, self.most, self.full) = (None, 0, (0, 0));
        self.ear.learned()
    }

    /// What the engine has past the count, for a test of its host.
    #[cfg(test)]
    pub(crate) fn past(&mut self) -> &mut u64 {
        &mut self.ear.past
    }

    /// Whether there was work in the last [`WORK_ENDS`], as of the last [`Self::step`].
    pub fn at_work(&self, now: Instant) -> bool {
        (self.worked).is_some_and(|t| now.duration_since(t) < WORK_ENDS)
    }

    /// What to do at `now`, the machine and the engine looking like `look`.
    pub fn step(&mut self, look: &Look, now: Instant) -> Step {
        if look.busy {
            self.worked = Some(now);
        }
        self.away = lasted(&mut self.asleep, look.asleep, AWAY_AFTER, now);
        let reach = match self.away {
            true => look.reach_away,
            false => look.reach,
        };
        let look = &Look { reach, ..*look };
        let wanted = self.load_plan();
        if wanted != look.asked {
            return Step::Switch(wanted);
        }
        if wanted.is_none() {
            return Step::Wait(None);
        }
        if let Some(step) = (self.listen(look, now)).or_else(|| self.reach(look, now)) {
            return step;
        }
        if self.resize(look, now) {
            return Step::Switch(wanted);
        }
        if self.focused && (self.warmed).is_none_or(|t| now.duration_since(t) >= WARM_EVERY) {
            return Step::Warm;
        }
        let wired = look.working || self.ear.works.is_some();
        let poll = if wired { POLL_WORKING } else { POLL };
        Step::Wait(Some(now + poll))
    }

    /// What the memory the other apps took back since the last look says of the engine's size.
    fn listen(&mut self, look: &Look, now: Instant) -> Option<Step> {
        let (room, given) = (look.room?, look.given?);
        if self.ear.given != Some(given) {
            // A load the switcher did not ask for: a document's, or one without its drafter.
            self.loaded(now);
            self.ear.given = Some(given);
        }
        // From here on, what the engine makes use of: what it gives back is to come from that.
        let given = look.needs(given);
        // Quiet proves nothing while a person uses no other app. With nobody there nothing needs a proof.
        let there = !look.asleep && look.idle.is_none_or(|t| t < UNSEEN);
        let used = self.away || (!self.focused && there);
        let over = !self.away || !self.at_work(now);
        let ear = &mut self.ear;
        if over && ear.unseen > 0 {
            // Somebody is back, or the work has ended: what nobody could miss goes back at once.
            (ear.past, ear.tried) = (ear.past.saturating_sub(ear.unseen), 0);
            ear.unseen = 0;
            self.short = now.checked_sub(SHORT_FOR);
            let (past, most) = ear.learned();
            return Some(Step::Learned(past, most));
        }
        let seen = (look.returned, look.pushed_out, now);
        let (came, went, then) = ear.seen.replace(seen).unwrap_or(seen);
        let passed = now.duration_since(then);
        if look.working {
            ear.works.get_or_insert(now);
        }
        if lasted(&mut ear.rests, !look.working, RESTS, now) {
            ear.works = None;
        }
        let since = |t: Instant, least| now.duration_since(t) >= least;
        if ear.from.is_some_and(|t| !since(t, LOAD_SETTLES)) {
            return None;
        }
        let wired = ear.works.is_some_and(|t| since(t, WIRES));
        let drained = (TAKES as f64 * passed.as_secs_f64()) as u64;
        // Twice what counts at most: one may fill a few looks before the other.
        let fill = |level: u64, was: u64, is: u64| {
            let more = if wired { is.saturating_sub(was) } else { 0 };
            (level + more).saturating_sub(drained).min(2 * MISSED)
        };
        ear.came = fill(ear.came, came, look.returned);
        ear.went = fill(ear.went, went, look.pushed_out);
        if !wired {
            return None;
        }
        // Before the look at the room, which this cap may itself hold under the model's smallest load.
        let over = ear
            .hurt
            .is_some_and(|(_, theirs, at)| look.theirs + SHORT <= theirs || since(at, HURT_FOR));
        if over {
            ear.hurt = None;
            return Some(Step::Learned(ear.past, u64::MAX));
        }
        if room + SHORT <= given {
            return None;
        }
        if ear.came.min(ear.went) >= MISSED && look.share.is_none_or(|s| s > LEAST) {
            // The last try goes back whole, if that is what they miss.
            let tried = std::mem::take(&mut ear.tried);
            ear.past = ear.past.saturating_sub(tried);
            ear.unseen = ear.unseen.saturating_sub(tried);
            ear.hurt = Some((given.saturating_sub(GIVES.max(tried)), look.theirs, now));
            (ear.came, ear.went, ear.calm) = (0, 0, Duration::ZERO);
            let (past, most) = ear.learned();
            return Some(Step::Learned(past, most));
        }
        if ear.hurt.is_some() {
            return None;
        }
        // Nor is a growing app's need idle memory, before it has grown enough for `resize`.
        if ear.came > CALM || room + SHORT / 2 <= given {
            ear.calm = Duration::ZERO;
        } else if used {
            ear.calm += passed;
        }
        if ear.calm < PROVES {
            return None;
        }
        // Never more than it may grow by: where it may not, a growing app's need would look met.
        let more = match TRIES.min(look.reach) {
            more if more >= SPARE => more.saturating_sub(room.saturating_sub(given)),
            _ => 0,
        };
        (ear.calm, ear.proven, ear.tried) = (Duration::ZERO, Some(room), 0);
        // With nobody there it only tries: nothing shows what they will miss.
        (!self.away).then_some(Step::Settle(ear.past + more))
    }

    /// Once the engine's size is proven: takes [`TRIES`] past the count where the count, which now knows
    /// what was squeezed out, leaves no more by itself.
    fn reach(&mut self, look: &Look, now: Instant) -> Option<Step> {
        let (room, given) = (look.room?, look.given?);
        let before = self.ear.proven.take()?;
        // What the count learned pays for what the engine had past it.
        let paid = room.saturating_sub(before).min(self.ear.past);
        self.ear.past -= paid;
        let room = room - paid;
        // As good as spare memory that lasted: that much work went by with it.
        self.spare = now.checked_sub(SPARE_FOR);
        // Where the count leaves less than it has, that stays so, to add up.
        let to = room.min(given) + TRIES.min(look.reach);
        let slow = look.share.is_some_and(|s| s < ENOUGH);
        let tries = slow && room < given + SPARE && to >= given + SPARE && self.may_grow(look, now);
        if tries {
            self.ear.tried = to - given;
            self.ear.past += to - room;
            self.ear.unseen += if self.away { to - room } else { 0 };
        }
        let (past, most) = self.ear.learned();
        (tries || paid > 0).then_some(Step::Learned(past, most))
    }

    /// Whether the engine may load larger now: unseen, with no limit, and not soon after the last switch.
    fn may_grow(&self, look: &Look, now: Instant) -> bool {
        let unseen = !self.focused || look.idle.is_some_and(|t| t >= UNSEEN);
        unseen
            && self.limit.is_none()
            && (self.last).is_none_or(|t| now.duration_since(t) >= GROW_GAP)
    }

    /// A model loaded or a switch ended at `now`: what comes back next is what that pushed out.
    pub fn loaded(&mut self, now: Instant) {
        self.lacked = u64::MAX;
        self.ear = Ear {
            from: Some(now),
            past: self.ear.past,
            tried: self.ear.tried,
            hurt: self.ear.hurt,
            unseen: self.ear.unseen,
            ..Ear::default()
        };
    }

    /// Whether the behind plan loads again, smaller or larger, for the room there is now.
    fn resize(&mut self, look: &Look, now: Instant) -> bool {
        let Some(room) = look.room else {
            return false;
        };
        let Some(given) = look.given else {
            // It serves without the plan's budget, which no load of it fitted: again once there is
            // more room, or where another reload lost the budget it had.
            let lost = self.most > 0 && self.refused.is_none();
            let (at, _) = *self.refused.get_or_insert((room, now));
            return lost || room >= at + SHORT;
        };
        self.most = self.most.max(given);
        if given >= self.full.0 {
            self.full = (given, look.held);
        }
        if look.least {
            // The load tried already: a switch to the same size would only hold up the answers.
            self.refused.get_or_insert((room, now));
        }
        let short = given.saturating_sub(room);
        // Tried in vain: not again until the others take more or, with a store, for a while.
        let refused = self.refused.is_some_and(|(at, when)| {
            room + SHORT > at && (look.share.is_none() || now.duration_since(when) < GROW_GAP)
        });
        let step = short.saturating_sub(self.lacked);
        let pace = step.min(self.grew);
        let goes_on = pace >= GROWS && short + step >= SHORT;
        (self.lacked, self.grew) = (short, step);
        let grows = step >= SHORT || goes_on;
        let lack =
            lasted(&mut self.short, short >= SHORT, SHORT_FOR, now) || short >= SHORT_NOW || grows;
        let frees = room < look.needs(given);
        if lack && frees && look.share.is_none_or(|s| s > LEAST) && !refused {
            self.ear.tried = 0;
            return true;
        }
        // It held no more under a larger budget: its KV pool is capped. Two loads of one size differ by some MB.
        let whole = given < self.full.0 && look.held + (128 << 20) >= self.full.1;
        // Without a store, more memory is more KV: only what it had before, or for a context cut short.
        let more = given < self.most && !whole;
        let smaller = (look.share).map_or(more || look.cut, |s| s < MOST);
        let spare = room.saturating_sub(given) >= SPARE && smaller;
        lasted(&mut self.spare, spare, SPARE_FOR, now) && self.may_grow(look, now)
    }

    /// A switch asked for with `room` ended at `now`, the engine then holding to `given`.
    pub fn switched(&mut self, room: Option<u64>, given: Option<u64>, now: Instant) {
        self.refused = room
            .filter(|&room| given.is_none_or(|g| g >= room + SHORT))
            .map(|room| (room, now));
        (self.last, self.warmed) = (Some(now), None);
        (self.short, self.spare) = (None, None);
        self.loaded(now);
    }

    /// The memory was brought back at `now`: the next time is [`WARM_EVERY`] later.
    pub fn warmed(&mut self, now: Instant) {
        self.warmed = Some(now);
    }
}

/// What the app tells the switch thread.
#[derive(Clone, Copy, Debug)]
pub enum Signal {
    /// The window gained or lost focus.
    Focus(bool),
    /// The user turned adaptive mode on or off.
    Changed,
    /// A model loaded: its plan is the one to switch from.
    Loaded,
}

/// The switch thread's view of the app.
pub trait Host: Send + Sync {
    /// The switcher, which the app also reads at a load and when the user turns the mode on.
    fn switcher(&self) -> std::sync::MutexGuard<'_, Switcher>;
    /// The machine and the loaded engine now, None with no model loaded.
    fn look(&self) -> Option<Look>;
    /// Switches the loaded engine to `plan`, and tells the UI before and after.
    fn switch(&self, plan: Option<MemoryPlan>);
    /// What keeps Larch from taking more memory now; None while adaptive mode is off.
    fn limit(&self) -> Option<Limit>;
    /// Tells the UI the state changed without a switch.
    fn changed(&self);
    /// Brings the loaded model's memory back if its engine is idle, without waiting for it.
    fn warm(&self);
    /// Counts what the other apps have squeezed out now as memory they do not miss, `most` bytes more
    /// than before at most.
    fn settle(&self, most: u64) {
        crate::behind_settle(most);
    }
    /// Lets the engine hold `past` bytes more than the count says, and `most` at most.
    fn learned(&self, past: u64, most: u64) {
        crate::behind_learned(past, most);
    }
    /// Keeps the machine from sleeping, and macOS from slowing the app while its window is hidden, or lets
    /// them again.
    fn keep_awake(&self, awake: bool);
}

/// Applies the switcher's switches until `host` goes or the app drops its sender.
pub fn watch<H: Host + 'static>(host: Weak<H>, signals: Receiver<Signal>) {
    let mut wake: Option<Instant> = None;
    // Read less often than the memory: a user's list of apps means a look at every process.
    let mut limit = (None, None::<Instant>);
    loop {
        let mut got = match wake {
            Some(t) => signals.recv_timeout(t.saturating_duration_since(Instant::now())),
            None => signals.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        let Some(host) = host.upgrade() else {
            break;
        };
        // Every signal that waited, a switch's length maybe, before anything is decided.
        loop {
            match got {
                Ok(Signal::Focus(focused)) => host.switcher().focus(focused),
                Ok(Signal::Loaded) => host.switcher().loaded(Instant::now()),
                Ok(Signal::Changed) => {}
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => return,
            }
            got = signals.recv_timeout(Duration::ZERO);
        }
        wake = loop {
            let Some(look) = host.look() else {
                host.keep_awake(false);
                break None;
            };
            if limit.1.is_none_or(|t| t.elapsed() >= POLL) {
                limit = (host.limit(), Some(Instant::now()));
            }
            let limit = limit.0;
            let was = std::mem::replace(&mut host.switcher().limit, limit);
            if was != limit {
                host.changed();
            }
            let (step, awake) = {
                let mut s = host.switcher();
                let now = Instant::now();
                let step = s.step(&look, now);
                (step, s.load_plan().is_some() && s.at_work(now))
            };
            host.keep_awake(awake);
            match step {
                Step::Wait(t) => break t,
                Step::Switch(plan) => {
                    if plan != Some(MemoryPlan::Behind) {
                        let (past, most) = host.switcher().forget_tries();
                        host.learned(past, most);
                    }
                    host.switch(plan);
                    let after = host.look();
                    let room = look.room.filter(|_| plan == Some(MemoryPlan::Behind));
                    let given = after.and_then(|l| l.given);
                    host.switcher().switched(room, given, Instant::now());
                    // The engine did not take it (the model's file is gone, say): not at once again.
                    if after.is_some_and(|l| l.asked != plan) {
                        break Some(Instant::now() + FAILED_GAP);
                    }
                }
                Step::Warm => {
                    host.warm();
                    host.switcher().warmed(Instant::now());
                    // A look right after this one would see nothing grow.
                    break Some(Instant::now() + POLL_WORKING);
                }
                Step::Settle(most) => host.settle(most),
                Step::Learned(past, most) => {
                    let most_mb = (most != u64::MAX).then_some(most >> 20);
                    eprintln!(
                        "larch: adaptive mode: {} MB past what the other apps leave, {most_mb:?} MB at most",
                        past >> 20
                    );
                    host.learned(past, most);
                }
            }
        };
    }
}

/// Adaptive mode for a program without a window, whose one model it follows: `larch serve --adaptive`.
pub struct Follower {
    larch: Larch,
    switcher: Mutex<Switcher>,
    signals: Sender<Signal>,
}

impl Follower {
    /// Follows the other apps for `larch`, loaded under the behind plan, until it is dropped. A plan asked for
    /// from outside ends that, until the behind plan is asked for again and [`Self::asked`] says so.
    pub fn start(larch: Larch) -> std::io::Result<Arc<Follower>> {
        let (signals, heard) = channel();
        let mut switcher = Switcher::new(true);
        switcher.focus(false);
        let follower = Arc::new(Follower {
            larch,
            switcher: Mutex::new(switcher),
            signals,
        });
        let weak = Arc::downgrade(&follower);
        std::thread::Builder::new()
            .name("larch-adaptive".into())
            .spawn(move || watch(weak, heard))?;
        follower.asked();
        Ok(follower)
    }

    /// A plan was asked for from outside: the engine is another size now.
    pub fn asked(&self) {
        // The thread does not look under another plan, so the tries are forgotten here, as the app's are when
        // the mode goes off: the next behind plan starts from the count.
        if self.larch.memory_plan().asked != Some(MemoryPlan::Behind) {
            let (past, most) = self.switcher().forget_tries();
            self.learned(past, most);
        }
        // The thread is there as long as this is.
        let _ = self.signals.send(Signal::Loaded);
    }
}

impl Host for Follower {
    fn switcher(&self) -> MutexGuard<'_, Switcher> {
        self.switcher.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn look(&self) -> Option<Look> {
        // Under a plan somebody asked for, or while one is being switched to, it is theirs.
        let follows = self.larch.memory_plan().asked == Some(MemoryPlan::Behind);
        (follows && !self.larch.switching())
            .then(|| Look::of(&self.larch, self.larch.working(), person()))
    }

    fn switch(&self, plan: Option<MemoryPlan>) {
        // Somebody may have asked for another plan since the look.
        if let Err(e) = self.larch.switch_plan(plan, true) {
            eprintln!("larch: adaptive mode did not switch to {plan:?}: {e}");
        }
    }

    fn limit(&self) -> Option<Limit> {
        Limit::of(crate::on_battery() == Some(true), &[], &[])
    }

    fn changed(&self) {}

    fn warm(&self) {
        self.larch.warm();
    }

    fn keep_awake(&self, _: bool) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryPlan::Behind;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, mpsc};

    const G: u64 = 1 << 30;
    const SEC: Duration = Duration::from_secs(1);

    /// The 35B MoE at 60 % of its experts, with the room it was given.
    fn shared() -> Look {
        Look {
            idle: Some(Duration::ZERO),
            asked: Some(Behind),
            given: Some(12 * G),
            held: 12 * G,
            share: Some(0.6),
            room: Some(12 * G),
            ..Look::default()
        }
    }

    /// On, the behind plan whoever has focus: coming to Larch only warms it, at once and then every
    /// ten seconds, and a look at it or leaving it switches nothing. Off, no plan.
    #[test]
    fn focus_switches_nothing_and_warms_the_model() {
        let t = Instant::now();
        let mut s = Switcher::new(false);
        let none = Look {
            asked: None,
            ..shared()
        };
        assert_eq!((s.step(&none, t), s.load_plan()), (Step::Wait(None), None));
        s.on = true;
        assert_eq!(s.load_plan(), Some(Behind));
        assert_eq!(s.step(&none, t), Step::Switch(Some(Behind)));
        s.switched(None, Some(12 * G), t);
        let poll = |t: Instant| Step::Wait(Some(t + POLL));
        for focused in [true, false, true] {
            s.focus(focused);
            if focused {
                assert_eq!(s.step(&shared(), t), Step::Warm);
                s.warmed(t);
            }
            assert_eq!(s.step(&shared(), t), poll(t), "{focused}");
        }
        assert_eq!(s.step(&shared(), t + WARM_EVERY), Step::Warm);
        s.on = false;
        assert_eq!(s.step(&shared(), t), Step::Switch(None));
        // On, but the model's experts lie on a slow disk.
        (s.on, s.slow) = (true, true);
        assert_eq!((s.step(&none, t), s.load_plan()), (Step::Wait(None), None));
    }

    /// With nobody there, once the display has slept for a while, Larch goes on trying for more, under the
    /// same plan and within what keeps the other apps out of swap. It goes back before anybody misses it, as
    /// a person comes back or the work ends.
    #[test]
    fn work_with_nobody_there_goes_on_trying() {
        let again = Step::Switch(Some(Behind));
        for back in [true, false] {
            let mut mac = Mac::at(11 * G, 0);
            // Put to sleep by hand, right after the last input.
            (mac.look.idle, mac.look.asleep) = (Some(Duration::ZERO), true);
            (mac.look.reach, mac.look.reach_away) = (G, 9 * G);
            let secs = AWAY_AFTER.as_secs() as u32;
            assert_eq!(mac.work(secs, |_| 5), [], "a pause to think");
            mac.look.idle = Some(AWAY_AFTER);
            let asked = mac.work(35, |_| 5);
            assert_eq!(asked, [Step::Learned(TRIES, NONE), again].map(|s| (29, s)));
            assert_eq!(mac.look.given, Some(13 * G));
            mac.look.reach_away = 0;
            assert_eq!(mac.work(600, |_| 5), [], "no nearer to swap");
            let at = match back {
                true => {
                    (mac.look.idle, mac.look.asleep) = (Some(Duration::ZERO), false);
                    0
                }
                false => {
                    (mac.look.busy, mac.look.working) = (false, false);
                    WORK_ENDS.as_secs() as u32 - 1
                }
            };
            let asked = mac.work(at + 10, |_| 5);
            assert_eq!(asked, [Step::Learned(0, NONE), again].map(|s| (at, s)));
            assert_eq!(mac.look.given, Some(11 * G));
        }
    }

    /// Larch shrinks after two seconds of a real need, at once for a large or a growing one, and not for the
    /// count's own noise, at its least share, or again where a switch could not.
    #[test]
    fn the_other_apps_get_their_memory_back() {
        let t = Instant::now();
        let at = |room| Look {
            room: Some(room),
            ..shared()
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        let again = Step::Switch(Some(Behind));
        for i in 0..60 {
            assert_ne!(s.step(&at(11 * G), t + i * SEC), again, "noise");
        }
        let (mut room, mut now) = (11 * G, t + 60 * SEC);
        while room + SHORT > 12 * G {
            room -= GROWS / 2;
            assert_ne!(s.step(&at(room), now), again, "slowly");
            now += POLL;
        }
        assert_eq!(s.step(&at(room), now + SHORT_FOR), again);
        s.switched(Some(10 * G), Some(10 * G), t);
        let works = Look {
            working: true,
            ..at(12 * G)
        };
        let soon = Step::Wait(Some(t + POLL_WORKING));
        assert_eq!(s.step(&works, t), soon, "its memory is wired");
        let large = at(8 * G);
        assert_eq!(s.step(&large, t), again);
        let mut quick = Switcher::new(true);
        quick.step(&at(12 * G), t);
        let taken = quick.step(&at(12 * G - SHORT), t);
        assert_eq!(taken, again, "all of it since the last look");
        // The app's 3 GB of 25 Dec 2026; then noise, and an app that takes its time.
        let looks = [
            &[(12, false), (574, false), (978, true)][..],
            &[(900, false), (1350, false), (1400, false), (1500, false)],
            &[(900, false), (1100, false), (1190, false), (1290, true)],
            // A burst alone: it may go on, and a look later 0.5 GB of it is in swap.
            &[(0, false), (100, false), (710, true)],
        ];
        for looks in looks {
            quick.switched(Some(12 * G), Some(12 * G), t);
            for &(short, now) in looks {
                let step = quick.step(&at(12 * G - (short << 20)), t);
                assert_eq!(step == again, now, "{short} MB");
            }
        }
        s.switched(Some(8 * G), Some(12 * G), t);
        assert_ne!(s.step(&large, t + 10 * SEC), again, "it could not");
        assert_eq!(s.step(&at(6 * G), t + 10 * SEC), again, "they want more");
        let least = Look {
            share: Some(LEAST),
            ..large
        };
        let mut s = Switcher::new(true);
        assert_ne!(s.step(&least, t), again);
    }

    /// A model without a store gives its KV back too, tries once where that is not enough, and takes
    /// back only what it had. One no budget holds tries again only with more room.
    #[test]
    fn a_model_without_a_store_gives_back_what_it_can() {
        let t = Instant::now();
        let again = Step::Switch(Some(Behind));
        let dense = |given, room| Look {
            share: None,
            given: Some(given * G),
            held: given * G,
            room: Some(room * G),
            ..shared()
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        assert_eq!(s.step(&dense(13, 8), t), again);
        let late = t + GROW_GAP * 9;
        s.switched(Some(6 * G), Some(10 * G), t);
        assert_ne!(s.step(&dense(10, 6), late), again, "no smaller");
        s.switched(None, Some(10 * G), t);
        s.step(&dense(10, 13), late);
        assert_eq!(s.step(&dense(10, 13), late + SPARE_FOR), again, "as before");
        s.switched(None, Some(13 * G), t);
        s.step(&dense(13, 20), late);
        assert_ne!(
            s.step(&dense(13, 20), late + SPARE_FOR),
            again,
            "no more KV"
        );
        let cut = Look {
            cut: true,
            ..dense(13, 20)
        };
        s.step(&cut, late);
        let grown = s.step(&cut, late + SPARE_FOR);
        assert_eq!(grown, again, "for a longer context");
        let least = |room| Look {
            least: true,
            ..dense(10, room)
        };
        let mut s = Switcher::new(true);
        assert_ne!(s.step(&least(7), t), again, "as small as it gets");
        assert_eq!(s.step(&least(5), t + SEC), again, "they want more");
        let bare = |room| Look {
            given: None,
            ..dense(0, room)
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        assert_ne!(s.step(&bare(6), t), again, "as the load left it");
        assert_ne!(s.step(&bare(7), late), again);
        assert_eq!(s.step(&bare(8), late), again);
    }

    /// A model without the store that holds far less than its budget is not loaded again at the same size for an
    /// app that has the room already. It gives back once that app wants what it holds, and where the other apps
    /// miss memory the count does not show.
    #[test]
    fn a_model_with_room_to_spare_is_not_loaded_again_for_nothing() {
        let t = Instant::now();
        let again = Step::Switch(Some(Behind));
        let at = |room| Look {
            share: None,
            given: Some(15 * G),
            held: 8 * G,
            room: Some(room),
            ..shared()
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        for i in 0..60 {
            assert_ne!(s.step(&at(11 * G), t + i * SEC), again, "it holds 8 GB");
        }
        assert_eq!(s.step(&at(8 * G), t + 60 * SEC), again);

        let mut mac = Mac::at(11 * G, 0);
        (mac.look.share, mac.look.given, mac.look.held) = (None, Some(15 * G), 8 * G);
        let asked = mac.work(40, |s| [5, 200_000][usize::from(s == 7 || s == 17)]);
        let left = 8 * G + SHORT - GIVES;
        assert_eq!(asked, [(17, Step::Learned(0, left)), (17, again)]);
        assert_eq!(mac.look.given, Some(left));
    }

    /// Nor for more room, once it holds what it held under its largest budget.
    #[test]
    fn a_model_at_its_full_size_is_not_loaded_again_for_more_room() {
        let t = Instant::now();
        let again = Step::Switch(Some(Behind));
        let at = |given: u64, held: u64, room: u64| Look {
            share: None,
            given: Some(given * G),
            held: held * G,
            room: Some(room * G),
            ..shared()
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        assert_eq!(
            s.step(&at(15, 8, 8), t),
            again,
            "an app wants what it holds"
        );
        s.switched(Some(8 * G), Some(8 * G), t);
        let late = t + GROW_GAP * 2;
        s.step(&at(8, 7, 10), late);
        let grown = s.step(&at(8, 7, 10), late + SPARE_FOR);
        assert_eq!(grown, again, "back to its full size");
        s.switched(Some(10 * G), Some(10 * G), late + SPARE_FOR);
        let later = late + GROW_GAP * 4;
        s.step(&at(10, 8, 12), later);
        let whole = s.step(&at(10, 8, 12), later + SPARE_FOR);
        assert_ne!(whole, again, "it holds all it can use");
    }

    /// What the engine refused for one model says nothing of the next: a dense one gives memory back though the
    /// one before it could not.
    #[test]
    fn another_model_may_give_back_what_the_last_could_not() {
        let t = Instant::now();
        let mut s = Switcher::new(true);
        let short = Look {
            room: Some(6 * G),
            share: None,
            ..shared()
        };
        s.refused = Some((6 * G, t));
        let later = t + Duration::from_secs(600);
        let smaller = |s: &mut Switcher| {
            (0..40).any(|i| s.step(&short, later + SEC * i) == Step::Switch(Some(Behind)))
        };
        assert!(
            !smaller(&mut s),
            "refused at this room, for as long as it stays"
        );
        s.forget_tries();
        assert!(smaller(&mut s));
    }

    /// What the last model was given says nothing of the next: it is not loaded again for that.
    #[test]
    fn another_model_is_not_loaded_again_for_what_the_last_one_had() {
        let t = Instant::now();
        let again = Step::Switch(Some(Behind));
        let dense = |given: Option<u64>, room: u64| Look {
            share: None,
            given,
            held: 6 * G,
            room: Some(room),
            ..shared()
        };
        let mut s = Switcher::new(true);
        s.focus(false);
        let large = Look {
            given: Some(15 * G),
            room: Some(15 * G),
            ..shared()
        };
        s.step(&large, t);
        s.forget_tries();
        let step = s.step(&dense(None, 6 * G), t);
        assert_ne!(step, again, "as the load left it");
        s.forget_tries();
        let roomy = dense(Some(9 * G), 14 * G);
        s.step(&roomy, t + SEC);
        let step = s.step(&roomy, t + SEC + SPARE_FOR);
        assert_ne!(step, again, "no more KV");
    }

    /// Larch grows into memory left for a minute, unseen, and not soon after another switch.
    #[test]
    fn larch_grows_unseen() {
        let mut t = Instant::now();
        let mut s = Switcher::new(true);
        let (again, spare) = (
            Step::Switch(Some(Behind)),
            Look {
                room: Some(15 * G),
                busy: true,
                ..shared()
            },
        );
        s.warmed(t);
        s.step(&spare, t);
        t += SPARE_FOR;
        assert_ne!(s.step(&spare, t), again, "in front of a person");
        let reading = Look {
            idle: Some(UNSEEN),
            ..spare
        };
        assert_eq!(s.step(&reading, t), again);
        s.focus(false);
        assert_eq!(s.step(&spare, t), again, "at work, behind");
        s.switched(Some(15 * G), Some(12 * G), t);
        s.step(&spare, t);
        assert_ne!(s.step(&spare, t + SPARE_FOR), again, "too soon");
        assert_eq!(s.step(&spare, t + GROW_GAP), again);
        let whole = Look {
            share: Some(MOST),
            ..spare
        };
        assert_ne!(s.step(&whole, t + GROW_GAP), again);
    }

    /// A Mac whose engine works behind other apps at the memory the count leaves it.
    struct Mac {
        s: Switcher,
        look: Look,
        t: Instant,
        /// What the count leaves, and what it leaves more once that is settled.
        count: u64,
        idle: u64,
        /// What comes back finds free memory.
        free: bool,
        /// The model's smallest load.
        floor: u64,
    }

    impl Mac {
        fn at(count: u64, idle: u64) -> Mac {
            let (mut s, t) = (Switcher::new(true), Instant::now());
            s.focus(false);
            s.loaded(t);
            let look = Look {
                working: true,
                busy: true,
                given: Some(count),
                room: Some(count),
                theirs: 9 * G,
                ..shared()
            };
            Mac {
                s,
                look,
                t,
                count,
                idle,
                free: false,
                floor: 0,
            }
        }

        fn room(&self) -> u64 {
            let (past, most) = self.s.ear.learned();
            (self.count + past).min(most)
        }

        /// Looks twice a second for `secs`, the programs taking `back(second)` pages back in each:
        /// what the switcher asked for but waits, with the second it did.
        fn work(&mut self, secs: u32, back: impl Fn(u32) -> u64) -> Vec<(u32, Step)> {
            let mut asked = Vec::new();
            for i in 0..2 * secs {
                let back = (back(i / 2) / 2) << 14;
                self.look.returned += back;
                self.look.pushed_out += if self.free { 0 } else { back };
                self.look.room = Some(self.room());
                loop {
                    let step = self.s.step(&self.look, self.t);
                    match step {
                        Step::Wait(_) => break,
                        Step::Warm => self.s.warmed(self.t),
                        Step::Switch(_) => {
                            self.look.given = self.look.room.map(|r| r.max(self.floor));
                            self.look.least = self.look.given > self.look.room;
                            if self.look.least {
                                self.look.share = Some(LEAST);
                            }
                            self.s.switched(self.look.room, self.look.given, self.t);
                        }
                        Step::Learned(..) => {}
                        Step::Settle(most) => {
                            let more = self.idle.min(most);
                            (self.count, self.idle) = (self.count + more, self.idle - more);
                        }
                    }
                    self.look.room = Some(self.room());
                    asked.push((i / 2, step));
                }
                self.t += POLL;
            }
            asked
        }
    }

    const NONE: u64 = u64::MAX;

    fn settled(asked: &[(u32, Step)]) -> bool {
        asked.iter().all(|a| matches!(a.1, Step::Settle(_)))
    }

    /// The run of 22 Dec 2026 that no count showed: an app in use took 200,000 pages back every ten
    /// seconds for five minutes. Larch gives 1.6 GB back, stays there while the apps hold what they
    /// did, however much the count says, and takes it again once they hold less.
    #[test]
    fn memory_the_apps_miss_makes_larch_smaller() {
        let mut mac = Mac::at(14 * G, 0);
        let again = Step::Switch(Some(Behind));
        let asked = mac.work(40, |s| [5, 200_000][usize::from(s == 7 || s == 17)]);
        let left = 14 * G - GIVES;
        assert_eq!(asked, [(17, Step::Learned(0, left)), (17, again)]);
        mac.count = 13 * G;
        assert_eq!(mac.work(600, |_| 5), [], "it stays");
        (mac.count, mac.look.theirs) = (15 * G, 7 * G);
        let asked = mac.work(35, |_| 5);
        let steps = [
            (0, Step::Learned(0, NONE)),
            (30, Step::Settle(0)),
            (30, again),
        ];
        assert_eq!(asked, steps);
        assert_eq!(mac.look.given, Some(15 * G));
    }

    /// What the apps missed caps a model at its smallest load only until they hold less, though the cap is
    /// under that load.
    #[test]
    fn a_model_at_its_smallest_load_grows_again_after_the_apps_missed_memory() {
        let mut mac = Mac::at(10 * G, 0);
        mac.floor = 10 * G;
        mac.work(40, |s| [5, 200_000][usize::from(s == 17)]);
        let got = (mac.look.given, mac.room());
        assert_eq!(got, (Some(10 * G), 10 * G - GIVES));
        (mac.count, mac.look.theirs) = (14 * G, 7 * G);
        mac.work(60, |_| 5);
        assert_eq!(mac.look.given, Some(14 * G));
    }

    /// The first read after a load takes back what the load pushed out, and an engine that rested gets
    /// its own memory back: neither is an app that misses memory. A quiet Mac's own pace is not either.
    /// One that misses some all the time is heard through an agent's pauses.
    #[test]
    fn a_load_or_a_rest_is_not_an_app_short_of_memory() {
        let mut mac = Mac::at(14 * G, 0);
        let asked = mac.work(60, |s| if s == 9 { 177_000 } else { 400 });
        assert!(settled(&asked) && asked.len() == 1, "{asked:?}");
        mac.look.working = false;
        mac.work(27, |_| 0);
        mac.look.working = true;
        let asked = mac.work(25, |s| if s < 2 { 180_000 } else { 5 });
        assert!(settled(&asked), "{asked:?}");
        let mut asked = Vec::new();
        for _ in 0..60 {
            mac.look.working = true;
            asked.extend(mac.work(5, |_| 8_000));
            mac.look.working = false;
            asked.extend(mac.work(3, |_| 8_000));
        }
        let first = asked.first().map(|a| a.1);
        assert_eq!(first, Some(Step::Learned(0, 14 * G - GIVES)), "{asked:?}");
    }

    /// After half a minute's work with nobody missing anything, what is squeezed out counts as idle
    /// and Larch grows into it, by a try's worth at a time however much it is, and only while a person uses
    /// the other apps: quiet proves nothing else.
    #[test]
    fn larch_grows_into_what_nobody_missed() {
        let again = Step::Switch(Some(Behind));
        let mut mac = Mac::at(11 * G, 3 * G);
        (mac.look.reach, mac.look.share) = (9 * G, Some(ENOUGH));
        let asked = mac.work(50, |_| 5);
        assert_eq!(asked, [Step::Settle(TRIES), again].map(|s| (44, s)));
        assert_eq!(mac.look.given, Some(13 * G));
        let asked = mac.work(100, |_| 5);
        assert!(settled(&asked), "1 GB is no growth: {asked:?}");

        for away in [true, false] {
            let mut mac = Mac::at(11 * G, 6 * G);
            mac.look.reach = 9 * G;
            match away {
                true => mac.look.idle = Some(UNSEEN),
                false => mac.s.focus(true),
            }
            let asked = mac.work(300, |_| 5);
            assert!(asked.iter().all(|a| a.1 == Step::Warm), "{away}: {asked:?}");
        }
    }

    /// Then it tries 2 GB more than the count leaves it, again and again while nobody misses anything
    /// and the other apps keep enough to work in; what the count learns of it later pays it back. If they
    /// do miss it, Larch goes back to its size before, once: no second try while they hold as much.
    #[test]
    fn larch_tries_for_idle_memory_and_goes_back_if_it_was_not() {
        let again = Step::Switch(Some(Behind));
        let mut mac = Mac::at(11 * G, 0);
        mac.look.reach = 9 * G;
        let asked = mac.work(50, |_| 5);
        let steps = [Step::Settle(TRIES), Step::Learned(TRIES, NONE), again];
        assert_eq!(asked, steps.map(|s| (44, s)));
        assert_eq!(mac.look.given, Some(13 * G));
        let asked = mac.work(60, |s| [5, 200_000][usize::from(s % 10 == 3 && s < 20)]);
        assert_eq!(asked, [(13, Step::Learned(0, 11 * G)), (13, again)]);
        assert_eq!(mac.look.given, Some(11 * G));
        assert_eq!(mac.work(900, |_| 5), []);

        // With too little left for the others, or fast enough, it does not try.
        for (reach, share, given) in [(1, 0.6, 11), (9, ENOUGH, 11), (9, 0.6, 17)] {
            let mut mac = Mac::at(11 * G, 0);
            (mac.look.reach, mac.look.share) = (reach * G, Some(share));
            mac.work(150, |_| 5);
            assert_eq!(mac.look.given, Some(given * G), "{reach} {share}");
        }

        // The try squeezed 1 GB out for good: the count has it from then on, and Larch no more for it.
        let mut mac = Mac::at(11 * G, 0);
        mac.look.reach = 9 * G;
        mac.work(50, |_| 5);
        (mac.idle, mac.look.reach) = (G, 0);
        mac.work(50, |_| 5);
        assert_eq!((mac.count, mac.s.ear.past), (12 * G, G));
        assert_eq!(mac.look.given, Some(13 * G));
        // Another model starts from the count.
        assert_eq!(mac.s.forget_tries(), (0, NONE));
    }

    /// Memory that comes back where another app freed it pushes nobody out: no need of Larch's. One that
    /// grows slowly gets each 1.3 GB it takes, though nobody misses what that pushes out.
    #[test]
    fn an_app_that_quits_or_grows_slowly_is_counted() {
        let mut mac = Mac::at(8 * G, 0);
        mac.work(20, |_| 5);
        (mac.free, mac.count) = (true, 13 * G);
        let asked = mac.work(40, |s| if s < 4 { 60_000 } else { 5 });
        assert_eq!(asked, [(30, Step::Switch(Some(Behind)))]);
        assert_eq!(mac.look.given, Some(13 * G));

        let mut mac = Mac::at(13 * G, 0);
        let mut switches = 0;
        for _ in 0..450 {
            mac.count -= 20 << 20;
            mac.idle += 20 << 20;
            let asked = mac.work(2, |_| 5);
            switches += (asked.iter())
                .filter(|a| matches!(a.1, Step::Switch(_)))
                .count();
        }
        let short = mac.look.given.unwrap() - mac.count;
        assert!(
            short <= SHORT && (5..=7).contains(&switches),
            "{short} {switches}"
        );
    }

    /// One answer of eight hours on a 16 GB Mac beside an app that takes 16 MB a minute: the app gets each 1.3 GB
    /// it took, until the model is at its smallest load (m18's 7.7 GiB), which costs no reload more, and Larch
    /// grows again once the app quits.
    #[test]
    fn a_16_gb_mac_gives_back_for_hours_down_to_the_smallest_load() {
        const SMALLEST: u64 = 7884 << 20;
        let mut mac = Mac::at(10 * G, 0);
        mac.floor = SMALLEST;
        let switches = |asked: Vec<(u32, Step)>| {
            (asked.iter())
                .filter(|a| matches!(a.1, Step::Switch(_)))
                .count()
        };
        let mut n = 0;
        for minute in 0..480 {
            mac.count -= 16 << 20;
            n += switches(mac.work(60, |_| 5));
            let given = mac.look.given.unwrap();
            assert!(given == SMALLEST || given < mac.count + SHORT, "{minute}");
        }
        assert_eq!((n, mac.look.given), (2, Some(SMALLEST)));
        mac.count = 11 * G;
        assert_eq!(switches(mac.work(60, |_| 5)), 1);
        assert_eq!(mac.look.given, Some(11 * G));
    }

    /// An app that takes 5 GB and later quits costs one switch down and one up, however long it
    /// stays: the room does not depend on what Larch itself holds.
    #[test]
    fn an_app_that_comes_and_goes_costs_two_switches() {
        let mut s = Switcher::new(true);
        s.focus(false);
        let (t, mut look, mut switches) = (Instant::now(), shared(), Vec::new());
        for i in 0..3600u32 {
            let taken = if (600..1800).contains(&i) { 5 * G } else { 0 };
            // The count's own noise.
            let room = 12 * G - taken - u64::from(i % 7) * (90 << 20);
            look.room = Some(room);
            let now = t + i * SEC;
            if let Step::Switch(plan) = s.step(&look, now) {
                assert_eq!(plan, Some(Behind));
                (look.given, switches) = (Some(room), [switches, vec![i]].concat());
                s.switched(Some(room), Some(room), now);
            }
        }
        assert_eq!(switches.len(), 2, "{switches:?}");
        assert!(switches[0] <= 603 && (1830..1840).contains(&switches[1]));
    }

    /// The rules: a listed app that is open is a call, whatever its case, before the battery.
    #[test]
    fn a_call_or_the_battery_is_a_limit() {
        let calls = call_apps(" FaceTime, zoom.us.app,, FaceTime ");
        assert_eq!(calls, ["FaceTime", "zoom.us"]);
        let open = |a: &str| vec!["Notes".to_owned(), a.to_owned()];
        for (battery, app, limit) in [
            (false, "Finder", None),
            (true, "Finder", Some(Limit::Battery)),
            (false, "facetime", Some(Limit::Call)),
            (true, "zoom.us", Some(Limit::Call)),
            (false, "zoom.us Helper", None),
        ] {
            let got = Limit::of(battery, &calls, &open(app));
            assert_eq!(got, limit, "{battery} {app}");
        }
        assert_eq!(Limit::of(false, &[], &open("FaceTime")), None);
    }

    struct Fake {
        switcher: Mutex<Switcher>,
        look: Mutex<Option<Look>>,
        switches: mpsc::Sender<Option<MemoryPlan>>,
        warms: AtomicU32,
        awake: AtomicBool,
        fails: AtomicBool,
    }

    impl Host for Fake {
        fn switcher(&self) -> MutexGuard<'_, Switcher> {
            self.switcher.lock().unwrap()
        }
        fn look(&self) -> Option<Look> {
            *self.look.lock().unwrap()
        }
        fn switch(&self, plan: Option<MemoryPlan>) {
            if !self.fails.load(Ordering::Relaxed) {
                self.look.lock().unwrap().as_mut().unwrap().asked = plan;
            }
            self.switches.send(plan).unwrap();
        }
        fn limit(&self) -> Option<Limit> {
            None
        }
        fn changed(&self) {}
        fn warm(&self) {
            self.warms.fetch_add(1, Ordering::Relaxed);
        }
        fn settle(&self, _: u64) {}
        fn learned(&self, _: u64, _: u64) {}
        fn keep_awake(&self, awake: bool) {
            self.awake.store(awake, Ordering::Relaxed);
        }
    }

    /// The thread switches when the mode goes on and off, never with no model loaded, warms in
    /// front, and keeps the machine awake while there is work.
    #[test]
    fn the_thread_applies_the_switches() {
        let (tx, switches) = mpsc::channel();
        let host = Arc::new(Fake {
            switcher: Mutex::new(Switcher::new(false)),
            look: Mutex::new(None),
            switches: tx,
            warms: AtomicU32::new(0),
            awake: AtomicBool::new(false),
            fails: AtomicBool::new(false),
        });
        let (signals, rx) = mpsc::channel();
        let weak = Arc::downgrade(&host);
        let thread = std::thread::spawn(move || watch(weak, rx));
        host.switcher().on = true;
        signals.send(Signal::Changed).unwrap();
        let none = switches.recv_timeout(Duration::from_millis(200));
        assert!(none.is_err(), "no model, no switch");
        *host.look.lock().unwrap() = Some(Look {
            busy: true,
            asked: None,
            ..shared()
        });
        // A model on a slow disk runs as with the mode off.
        host.switcher().slow = true;
        signals.send(Signal::Loaded).unwrap();
        let none = switches.recv_timeout(Duration::from_millis(200));
        assert!(none.is_err() && !host.awake.load(Ordering::Relaxed));
        host.switcher().slow = false;
        signals.send(Signal::Loaded).unwrap();
        assert_eq!(switches.recv().unwrap(), Some(Behind));
        while host.warms.load(Ordering::Relaxed) == 0 {
            std::thread::yield_now();
        }
        assert!(host.awake.load(Ordering::Relaxed));
        // The thread is done with that look, and waits: it would see the change before its signal.
        std::thread::sleep(POLL / 5);
        // One the engine refuses waits before the next, unless the user changes something.
        host.fails.store(true, Ordering::Relaxed);
        host.switcher().on = false;
        for _ in 0..2 {
            signals.send(Signal::Changed).unwrap();
            assert_eq!(switches.recv().unwrap(), None);
            assert!(switches.recv_timeout(Duration::from_millis(200)).is_err());
        }
        drop(signals);
        thread.join().unwrap();
        assert!(!host.awake.load(Ordering::Relaxed));
    }
}
