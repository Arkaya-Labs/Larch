//! The GGUFs on this machine: Larch's own and those other apps downloaded (LM Studio, Ollama, the
//! Hugging Face cache, llama.cpp, Jan, GPT4All), found where each keeps them and read in place,
//! never copied or changed; and the one a command line's `-m` names.

use std::{
    env,
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};

/// Where other apps keep the GGUFs they download, from their documented defaults and overrides:
/// (app, folder, how many folder levels below it the files sit).
pub fn other_model_dirs() -> Vec<(String, PathBuf, usize)> {
    let var = |k: &str| env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    // A HOME set on Windows (MSYS2, Emacs) is not where these apps keep their models.
    let home = var(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    let at = |p: &str| home.as_ref().map(|h| h.join(p));
    let cache = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        at("Library/Caches")
    } else {
        var("XDG_CACHE_HOME").or_else(|| at(".cache"))
    };
    let app_data = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        at("Library/Application Support")
    } else {
        var("XDG_DATA_HOME").or_else(|| at(".local/share"))
    };
    [
        ("LM Studio", at(".lmstudio/models"), 2),
        ("LM Studio", at(".cache/lm-studio/models"), 2),
        (
            "Ollama",
            var("OLLAMA_MODELS").or_else(|| at(".ollama/models")),
            0,
        ),
        // Where huggingface_hub keeps it, and Larch downloads to: `models--<owner>--<name>/
        // snapshots/<commit>/`, and one folder more for a split model's parts.
        ("Hugging Face", crate::hf_cache(), 4),
        (
            "llama.cpp",
            var("LLAMA_CACHE").or_else(|| cache.map(|c| c.join("llama.cpp"))),
            0,
        ),
        ("Jan", at("jan/models"), 2),
        (
            "Jan",
            var("APPDATA")
                .or_else(|| app_data.clone())
                .map(|d| d.join("Jan/data/models")),
            2,
        ),
        ("GPT4All", app_data.map(|d| d.join("nomic.ai/GPT4All")), 0),
    ]
    .into_iter()
    .filter_map(|(app, dir, depth)| Some((app.to_owned(), dir?, depth)))
    .collect()
}

/// The model GGUFs in `dir` and up to `depth` folder levels below it, sorted. Vision projectors
/// and the second and later parts of a split model are not models on their own.
pub fn model_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.filter_map(|e| Some(e.ok()?.path())).collect();
    paths.sort();
    for p in paths {
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if p.is_dir() {
            if depth > 0 {
                model_files(&p, depth - 1, out);
            }
        } else if name.ends_with(".gguf") && !name.contains("mmproj") && whole_split(&p) {
            out.push(p);
        }
    }
}

/// Whether `p` is a model on its own: not a split model's later part, and its first part only
/// with every part beside it. A download that failed (or still runs) on part 2 listed part 1,
/// which loaded only to fail, after unloading the model that was running.
fn whole_split(p: &Path) -> bool {
    let name = p.file_name().unwrap_or_default().to_string_lossy();
    match split_part(&name) {
        None => true,
        Some((stem, part, n)) => {
            part == 1
                && (2..=n).all(|i| {
                    p.with_file_name(format!("{stem}-{i:05}-of-{n:05}.gguf"))
                        .is_file()
                })
        }
    }
}

/// `name-00001-of-00003.gguf` → (`name`, 1, 3); None for any other name.
pub fn split_part(path: &str) -> Option<(&str, u32, u32)> {
    let cut = path.len().checked_sub(".gguf".len())?;
    let rest = path
        .get(..cut)
        .filter(|_| path[cut..].eq_ignore_ascii_case(".gguf"))?;
    let (rest, n) = rest.rsplit_once("-of-")?;
    let (stem, i) = rest.rsplit_once('-')?;
    let num = |s: &str| {
        Some(s)
            .filter(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()))?
            .parse()
            .ok()
    };
    Some((stem, num(i)?, num(n)?))
}

/// Ollama's models: each manifest names its weights blob (a GGUF without the extension).
pub fn ollama_models(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut manifests = Vec::new();
    let mut stack = vec![(dir.join("manifests"), 0)];
    while let Some((d, level)) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            // host/namespace/model/tag
            if p.is_dir() && level < 3 {
                stack.push((p, level + 1));
            } else if p.is_file() {
                manifests.push(p);
            }
        }
    }
    manifests.sort();
    for m in manifests {
        out.extend(ollama_weights(dir, &m));
    }
}

/// The weights blob Ollama's manifest `manifest` names, in Ollama's folder `dir`.
fn ollama_weights(dir: &Path, manifest: &Path) -> Option<PathBuf> {
    let json = std::fs::read(manifest)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())?;
    let layers = json["layers"].as_array().into_iter().flatten();
    let model = layers
        .filter(|l| l["mediaType"] == "application/vnd.ollama.image.model")
        .find_map(|l| l["digest"].as_str())?;
    Some(dir.join("blobs").join(model.replace(':', "-")))
}

/// The weights of the Ollama model `tag` in Ollama's folder `dir`, named as `ollama run` takes it:
/// `qwen3.5:9b`, `user/model:tag` or `host/user/model:tag`, `latest` when it has no tag.
fn ollama_tag(dir: &Path, tag: &str) -> Option<PathBuf> {
    let (name, version) = tag.rsplit_once(':').unwrap_or((tag, "latest"));
    let parts: Vec<_> = name.split('/').collect();
    let path = match parts.as_slice() {
        [model] => ["registry.ollama.ai", "library", model],
        [user, model] => ["registry.ollama.ai", user, model],
        [host, user, model] => [*host, user, model],
        _ => return None,
    };
    // Ollama lowercases names when it pulls them, so `Qwen3.5:9B` is the same model.
    let manifest = path
        .iter()
        .chain([&version])
        .fold(dir.join("manifests"), |p, s| p.join(s.to_lowercase()));
    let blob = ollama_weights(dir, &manifest)?;
    blob.is_file().then_some(blob)
}

/// The GGUF a command line's `-m` names, read in place: a path; a file in Larch's `models`
/// folder, with or without `.gguf`; an Ollama model as `ollama run` names it (`qwen3.5:9b`); or a
/// file name, with or without `.gguf` and in any case, that another app downloaded or the Hugging
/// Face cache holds. A name that matches more than one file lists them for the user to pick by
/// path, never one picked for them.
pub fn find_model(name: &Path, models: Option<&Path>) -> Result<PathBuf> {
    let mut looked = vec![name.to_path_buf()];
    if let Some(models) = models {
        let file = format!("{}.gguf", name.display());
        looked.extend([models.join(name), models.join(file)]);
    }
    if let Some(found) = looked.iter().find(|p| p.is_file()) {
        return Ok(found.clone());
    }
    let others = other_model_dirs();
    let text = name.to_string_lossy();
    let tagged = (others.iter())
        .filter(|(app, ..)| app == "Ollama")
        .find_map(|(_, dir, _)| ollama_tag(dir, &text));
    if let Some(blob) = tagged {
        return Ok(blob);
    }
    let wanted = text.to_lowercase();
    let named = |p: &Path| {
        let file = p.file_name().unwrap_or_default().to_string_lossy();
        let file = file.to_lowercase();
        file == wanted || file.strip_suffix(".gguf") == Some(wanted.as_str())
    };
    let mut found: Vec<PathBuf> = Vec::new();
    for (app, dir, depth) in &others {
        let mut files = Vec::new();
        match app.as_str() {
            // A name, not a file: found above by its tag.
            "Ollama" => continue,
            // The snapshot `refs/main` names, one file per repo.
            "Hugging Face" => files.extend(crate::hf_cache_files(named)),
            _ => model_files(dir, *depth, &mut files),
        }
        for f in files.into_iter().filter(|f| named(f)) {
            // The same file reached twice (a link, or two entries for one folder) is one match.
            let real = std::fs::canonicalize(&f).unwrap_or_else(|_| f.clone());
            if !found
                .iter()
                .any(|g| std::fs::canonicalize(g).is_ok_and(|g| g == real))
            {
                found.push(f);
            }
        }
    }
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => {
            let looked: Vec<_> = looked.iter().map(|p| p.display().to_string()).collect();
            bail!(
                "model not found; looked in: {}, Ollama's models and the GGUFs of LM Studio, the \
                 Hugging Face cache, llama.cpp, Jan and GPT4All",
                looked.join(", ")
            )
        }
        many => bail!(
            "{text} matches more than one model; pass the path of one:\n  {}",
            (many.iter().map(|p| p.display().to_string()))
                .collect::<Vec<_>>()
                .join("\n  ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Ollama's folder with one model, `library/qwen3.5:9b`, and its licence beside it.
    fn ollama(dir: &Path) -> PathBuf {
        let manifest = dir.join("manifests/registry.ollama.ai/library/qwen3.5");
        fs::create_dir_all(&manifest).unwrap();
        fs::create_dir_all(dir.join("blobs")).unwrap();
        fs::write(dir.join("blobs/sha256-ab12"), "GGUF").unwrap();
        fs::write(
            manifest.join("9b"),
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:cd34"},
                {"mediaType":"application/vnd.ollama.image.model","digest":"sha256:ab12"}]}"#,
        )
        .unwrap();
        dir.join("blobs/sha256-ab12")
    }

    #[test]
    fn ollama_tags_name_their_weights() {
        let dir = env::temp_dir().join(format!("larch-ollama-tag-{}", std::process::id()));
        let blob = ollama(&dir);
        assert_eq!(ollama_tag(&dir, "qwen3.5:9b"), Some(blob.clone()));
        assert_eq!(ollama_tag(&dir, "Qwen3.5:9B"), Some(blob.clone()));
        assert_eq!(ollama_tag(&dir, "library/qwen3.5:9b"), Some(blob));
        assert_eq!(ollama_tag(&dir, "qwen3.5"), None, "no latest tag");
        assert_eq!(ollama_tag(&dir, "a/b/c/d:1"), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn split_parts_parse() {
        assert_eq!(split_part("m-00001-of-00003.gguf"), Some(("m", 1, 3)));
        assert_eq!(split_part("m.gguf"), None);
        assert_eq!(split_part("m-1-of-3.gguf"), None);
        assert_eq!(
            split_part("M-00002-OF-00003.GGUF"),
            None,
            "-of- is lowercase"
        );
        assert_eq!(split_part("m-00002-of-00003.GGUF"), Some(("m", 2, 3)));
        assert_eq!(split_part("gguf"), None);
        assert_eq!(split_part("m-00001-of-00002.bin"), None);
    }
}
