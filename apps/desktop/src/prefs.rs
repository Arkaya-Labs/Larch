//! The window's own settings, kept in `<data>/desktop.json`. The engine's live in larch-app.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::theme::{Dark, Light};

/// Light, dark, or as the OS is.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, Debug)]
pub enum Mode {
    #[default]
    System,
    Light,
    Dark,
}

/// How much things move.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, Debug)]
pub enum Motion {
    #[default]
    System,
    Full,
    Reduced,
    Off,
}

/// Every window setting.
#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct Prefs {
    pub light: Light,
    pub dark: Dark,
    pub mode: Mode,
    /// Engine, Memory and the numbers: off is the plain app.
    pub advanced: bool,
    /// With Advanced on, a chat shows its side panel (the reply's numbers, sources and memory).
    pub side_panel: bool,
    pub compact: bool,
    pub text_size: u8,
    pub motion: Motion,
    /// The assistant tree shows at all.
    pub sun: bool,
    /// The chat's tree stays a one-line banner at the top instead of the full tree above the chat.
    pub sun_small: bool,
    /// The tree moves; off holds each state's pose.
    pub animate: bool,
    pub bubbles: bool,
    pub notify: bool,
    pub sound: bool,
    /// The name the greeting uses.
    pub name: String,
    /// The library downloads go to.
    pub download_to: Option<String>,
    /// The last tok/s each model reached here, by path, for the Library's cards.
    pub tok_s: HashMap<String, f64>,
    /// The model last loaded, which the next launch loads again.
    pub last_model: Option<String>,
    /// How long each model's last load took, in ms, for the launch screen's bar.
    pub load_ms: HashMap<String, u64>,
    /// Finished task runs the user filed as done; None until the first task list seeds it.
    pub reviewed: Option<std::collections::BTreeSet<String>>,
    /// Chats kept at the top of Recent and Chats, in the order they were pinned.
    pub pinned: Vec<String>,
    /// Chats kept but out of Recent, listed apart under Chats.
    pub archived: Vec<String>,
    /// The tour version this user finished or skipped (`tour::TOUR`); 0 until the first launch's
    /// welcome is answered. Settings saved before the tour existed read as seen, so an update does
    /// not greet a returning user as new.
    #[serde(default = "tour_seen")]
    pub welcomed: u32,
    /// Ask Larch Setup at launch and once a day whether a newer release is out. It only asks;
    /// installing waits for a click.
    pub updates: bool,
    /// What a newer version saved that this one does not know, saved again as it was: a return to
    /// an older version loses none of it.
    #[serde(flatten)]
    rest: Map<String, Value>,
    /// The file could be neither read nor set aside, so it is not saved over while Larch is open.
    #[serde(skip)]
    hold: bool,
}

fn tour_seen() -> u32 {
    crate::tour::TOUR
}

impl Default for Prefs {
    fn default() -> Self {
        let name = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .map(|n| {
                let mut c = n.chars();
                c.next()
                    .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        Prefs {
            light: Light::Paper,
            dark: Dark::Night,
            mode: Mode::System,
            advanced: false,
            side_panel: true,
            compact: false,
            text_size: 14,
            motion: Motion::System,
            sun: true,
            sun_small: false,
            animate: true,
            bubbles: true,
            notify: true,
            sound: false,
            name,
            download_to: None,
            tok_s: HashMap::new(),
            last_model: None,
            load_ms: HashMap::new(),
            reviewed: None,
            pinned: Vec::new(),
            archived: Vec::new(),
            welcomed: 0,
            updates: true,
            rest: Map::new(),
            hold: false,
        }
    }
}

/// Where the settings live.
pub fn path(data: &Path) -> PathBuf {
    data.join("desktop.json")
}

/// A name for a copy of the settings file `p` that no earlier copy has: `desktop.json.bad`, then
/// `desktop.json.bad2` and so on.
fn free(p: &Path) -> PathBuf {
    let mut aside = p.with_extension("json.bad");
    let mut n = 1;
    while aside.exists() {
        n += 1;
        aside = p.with_extension(format!("json.bad{n}"));
    }
    aside
}

impl Prefs {
    /// Settings › Advanced › Reset window settings: the look and the assistant's manners go back
    /// to their defaults; what the person made or chose to keep (their name, pinned and archived
    /// chats, reviewed runs, where downloads go, the update check, the tour) and what the app
    /// measured (load times, tok/s, the last model) stay. Advanced stays on, so the page that
    /// asked is still there.
    pub fn reset_look(&mut self) {
        let d = Prefs::default();
        self.light = d.light;
        self.dark = d.dark;
        self.mode = d.mode;
        self.side_panel = d.side_panel;
        self.compact = d.compact;
        self.text_size = d.text_size;
        self.motion = d.motion;
        self.sun = d.sun;
        self.sun_small = d.sun_small;
        self.animate = d.animate;
        self.bubbles = d.bubbles;
        self.notify = d.notify;
        self.sound = d.sound;
    }

    /// The saved settings; defaults for a missing file, and for each value that does not read. A
    /// file this drops anything of is reported and kept aside first, never overwritten in silence;
    /// its user is not new, so the welcome stays away.
    pub fn load(data: &Path) -> (Prefs, Option<String>) {
        let p = path(data);
        let bytes = match std::fs::read(&p) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Prefs::default(), None),
            // A backup or an antivirus may have it open for a moment.
            Err(_) => {
                std::thread::sleep(std::time::Duration::from_millis(250));
                std::fs::read(&p)
            }
            read => read,
        };
        let aside = free(&p);
        let (mut prefs, why, kept) = match bytes
            .map_err(|e| format!("Your window settings could not be read ({e}), so they"))
            .and_then(|b| {
                serde_json::from_slice(&b)
                    .map_err(|e| format!("Your window settings did not parse ({e}), so they"))
            }) {
            Err(why) => {
                let prefs = Prefs::returning();
                // Saved at once, or the next start would find no file and greet a new user.
                let kept = (std::fs::rename(&p, &aside).map_err(|e| e.to_string()))
                    .and_then(|()| prefs.save(data));
                (prefs, why, kept)
            }
            Ok(saved) => {
                let (prefs, unread) = Prefs::of(saved);
                if unread.is_empty() {
                    return (prefs, None);
                }
                let why = format!(
                    "Some window settings did not read ({}), so those",
                    unread.join(", ")
                );
                // Copied, as the other settings are still in it, and saved without those at once:
                // the next start has nothing to report or to keep.
                let kept = (std::fs::copy(&p, &aside).map_err(|e| e.to_string()))
                    .and_then(|_| prefs.save(data))
                    // Nothing was lost then, and each start would leave one more copy.
                    .inspect_err(|_| drop(std::fs::remove_file(&aside)));
                (prefs, why, kept)
            }
        };
        prefs.hold = kept.is_err();
        let end = match kept {
            Ok(()) => format!("are back to defaults; the old file is {}.", aside.display()),
            Err(_) => "are at their defaults for now. The file stays as it is, and nothing is \
                       saved over it until you open Larch again."
                .into(),
        };
        (prefs, Some(format!("{why} {end}")))
    }

    /// The settings in `saved`, and the names of those whose value this version does not know,
    /// which are at their defaults.
    fn of(mut saved: Map<String, Value>) -> (Prefs, Vec<String>) {
        let read = |m: Map<String, Value>| serde_json::from_value::<Prefs>(Value::Object(m));
        let unread: Vec<String> = (saved.iter())
            .filter(|(k, v)| read(Map::from_iter([((*k).clone(), (*v).clone())])).is_err())
            .map(|(k, _)| k.clone())
            .collect();
        for k in &unread {
            saved.remove(k);
        }
        (read(saved).unwrap_or_else(|_| Prefs::returning()), unread)
    }

    /// Defaults for someone whose settings file exists but could not be used.
    fn returning() -> Prefs {
        Prefs {
            welcomed: tour_seen(),
            ..Prefs::default()
        }
    }

    /// Saves the settings, through a temporary file so a crash never leaves half a file.
    pub fn save(&self, data: &Path) -> Result<(), String> {
        let p = path(data);
        if self.hold {
            return Err(format!(
                "Window settings are not saved until you open Larch again: {} could not be read.",
                p.display()
            ));
        }
        let tmp = p.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        // Synced before the rename: a power loss must not leave an empty file under the real name.
        std::fs::File::create(&tmp)
            .and_then(|mut f| {
                std::io::Write::write_all(&mut f, &bytes)?;
                f.sync_all()
            })
            .and_then(|()| std::fs::rename(&tmp, &p))
            .map_err(|e| {
                format!(
                    "Could not save your window settings to {}: {e}",
                    p.display()
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A save reads back the same, and a broken file is set aside with a message, not lost.
    #[test]
    fn saves_round_trip_and_a_bad_file_is_kept() {
        let d = std::env::temp_dir().join(format!("ecl-prefs-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let mut p = Prefs {
            text_size: 16,
            ..Default::default()
        };
        p.tok_s.insert("/m/a.gguf".into(), 47.);
        p.save(&d).unwrap();
        let (back, err) = Prefs::load(&d);
        assert_eq!(
            (back.text_size, back.tok_s.get("/m/a.gguf").copied(), err),
            (16, Some(47.), None)
        );
        std::fs::write(path(&d), "{").unwrap();
        let (fresh, err) = Prefs::load(&d);
        assert_eq!(fresh.text_size, 14);
        assert!(err.unwrap().contains("did not parse"));
        assert!(d.join("desktop.json.bad").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A value this version does not know (a theme of a newer one, after a return to this one)
    /// falls back alone, with the file as it was kept aside; a setting it does not know is saved
    /// again as it was.
    #[test]
    fn a_newer_versions_settings_lose_only_the_value_that_does_not_read() {
        let d = std::env::temp_dir().join(format!("ecl-prefs-newer-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let newer = r#"{"dark":"Aurora","light":"Porcelain","name":"Sam","pinned":["c1"],"tray":{"on":true}}"#;
        std::fs::write(path(&d), newer).unwrap();
        // The copy of an earlier fault stays as it is.
        std::fs::write(d.join("desktop.json.bad"), "first").unwrap();
        let (p, err) = Prefs::load(&d);
        assert_eq!((p.dark, p.light), (Dark::Night, Light::Porcelain));
        assert_eq!((p.name.as_str(), p.pinned.len()), ("Sam", 1));
        let err = err.unwrap();
        assert!(err.contains("(dark)"), "{err}");
        assert!(err.contains("desktop.json.bad2"), "{err}");
        let read = |name: &str| std::fs::read_to_string(d.join(name)).unwrap();
        assert_eq!(read("desktop.json.bad"), "first");
        assert_eq!(read("desktop.json.bad2"), newer);
        let saved: Value = serde_json::from_str(&read("desktop.json")).unwrap();
        assert_eq!(saved["tray"]["on"], true);
        assert_eq!(saved["name"], "Sam");
        // It reads whole from then on.
        assert_eq!(Prefs::load(&d).1, None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Settings that exist but cannot be read are kept: set aside before anything is saved, and
    /// where that fails too, not saved over.
    #[test]
    fn settings_that_cannot_be_read_are_never_saved_over() {
        let d = std::env::temp_dir().join(format!("ecl-prefs-unread-{}", std::process::id()));
        // A folder in the file's place: there, and not readable as a file.
        std::fs::create_dir_all(path(&d)).unwrap();
        std::fs::write(path(&d).join("mark"), "").unwrap();
        let (p, err) = Prefs::load(&d);
        let err = err.unwrap();
        assert!(err.contains("could not be read"), "{err}");
        assert!(d.join("desktop.json.bad").join("mark").exists());
        // The next start knows the user.
        let (next, err) = Prefs::load(&d);
        assert_eq!((next.welcomed, err), (p.welcomed, None));
        assert!(path(&d).is_file());
        std::fs::write(path(&d), r#"{"name":"Sam"}"#).unwrap();
        // Neither read nor moved: a path through a file.
        #[cfg(unix)]
        {
            let (held, err) = Prefs::load(&path(&d));
            assert!(err.unwrap().contains("nothing is saved over it"));
            assert!(held.save(&d).is_err());
            assert_eq!(Prefs::load(&d).0.name, "Sam");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A reset puts the look back and keeps what the person made and what was measured.
    #[test]
    fn a_reset_keeps_the_persons_things() {
        let mut p = Prefs {
            advanced: true,
            dark: Dark::Forest,
            mode: Mode::Dark,
            compact: true,
            text_size: 16,
            sound: true,
            notify: false,
            name: "Ada".into(),
            pinned: vec!["c1".into()],
            archived: vec!["c2".into()],
            last_model: Some("m.gguf".into()),
            welcomed: 7,
            updates: false,
            ..Prefs::default()
        };
        p.tok_s.insert("m.gguf".into(), 41.0);
        p.reset_look();
        let d = Prefs::default();
        assert_eq!(
            (p.dark, p.mode, p.compact, p.text_size),
            (d.dark, d.mode, d.compact, d.text_size)
        );
        assert_eq!((p.sound, p.notify), (d.sound, d.notify));
        assert!(p.advanced, "the page that asked stays");
        assert_eq!(p.name, "Ada");
        assert_eq!((p.pinned.len(), p.archived.len(), p.tok_s.len()), (1, 1, 1));
        assert_eq!(
            (p.last_model.as_deref(), p.welcomed, p.updates),
            (Some("m.gguf"), 7, false)
        );
    }

    /// Settings saved before the side panel could be hidden keep showing it; a hidden one stays
    /// hidden across a save.
    #[test]
    fn the_side_panel_shows_unless_hidden() {
        let old: Prefs = serde_json::from_str(r#"{"advanced":true}"#).unwrap();
        assert!(old.advanced && old.side_panel);
        let hidden = Prefs {
            side_panel: false,
            ..Default::default()
        };
        let back: Prefs = serde_json::from_str(&serde_json::to_string(&hidden).unwrap()).unwrap();
        assert!(!back.side_panel);
    }

    /// Only a new install has the welcome to see: settings saved before the tour existed, and a
    /// file that could not be used, read as seen; a saved answer stays saved.
    #[test]
    fn only_a_new_install_is_welcomed() {
        let d = std::env::temp_dir().join(format!("ecl-prefs-tour-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(Prefs::load(&d).0.welcomed, 0);
        let old: Prefs = serde_json::from_str(r#"{"name":"Sam"}"#).unwrap();
        assert_eq!(old.welcomed, crate::tour::TOUR);
        let seen = Prefs {
            welcomed: crate::tour::TOUR,
            ..Default::default()
        };
        seen.save(&d).unwrap();
        assert_eq!(Prefs::load(&d).0.welcomed, crate::tour::TOUR);
        std::fs::write(path(&d), "{").unwrap();
        let (broken, err) = Prefs::load(&d);
        assert!(err.is_some());
        assert_eq!(broken.welcomed, crate::tour::TOUR);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
