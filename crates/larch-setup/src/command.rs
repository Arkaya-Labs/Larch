//! Bounded platform-tool execution without a shell or unsafe process manipulation.
use crate::manifest::{Error, Result};
use std::{
    io::{self, Read},
    process::{Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};
/// CREATE_NO_WINDOW: a console program started with it gets a hidden console, which the programs it
/// starts share. Never combine it with DETACHED_PROCESS: Windows then ignores it, the program has no
/// console, and each console program it starts opens a window of its own.
#[cfg(windows)]
pub const NO_WINDOW: u32 = 0x0800_0000;
/// A missing tool and an unfinished tool are distinct from a reported failure.
#[derive(Debug)]
pub enum Output {
    /// The executable is not installed.
    Missing,
    /// The whole invocation exceeded its deadline, including output collection.
    TimedOut,
    /// The tool exited and its bounded output was collected.
    Finished {
        /// Whether the process exited successfully.
        success: bool,
        /// UTF-8 standard output.
        stdout: String,
        /// UTF-8 standard error.
        stderr: String,
    },
}
fn reader(pipe: impl Read + Send + 'static) -> mpsc::Receiver<io::Result<String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = pipe
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .and_then(|_| {
                if bytes.len() > 8 * 1024 * 1024 {
                    return Err(io::Error::other("tool output exceeds 8 MiB"));
                }
                String::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
            });
        let _ = tx.send(result);
    });
    rx
}
/// Runs one program with a deadline; only that child is terminated on timeout.
pub fn run(command: &mut Command, timeout: Duration) -> Result<Output> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Under the installer window this process has no console, so a console tool (PowerShell,
        // the self-tested larch) would otherwise flash one of its own.
        command.creation_flags(NO_WINDOW);
    }
    let mut child = match command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Output::Missing),
        Err(e) => return Err(e.into()),
    };
    let stdout = reader(child.stdout.take().unwrap());
    let stderr = reader(child.stderr.take().unwrap());
    let deadline = Instant::now() + timeout;
    let mut status = None;
    let mut out = None;
    let mut err = None;
    loop {
        if status.is_none() {
            status = child.try_wait()?;
        }
        if out.is_none() {
            match stdout.try_recv() {
                Ok(v) => out = Some(v),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(e) => return Err(Error::Refused(format!("tool stdout reader failed: {e}"))),
            }
        }
        if err.is_none() {
            match stderr.try_recv() {
                Ok(v) => err = Some(v),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(e) => return Err(Error::Refused(format!("tool stderr reader failed: {e}"))),
            }
        }
        if let (Some(status), Some(out), Some(err)) = (status, out.as_ref(), err.as_ref()) {
            return Ok(Output::Finished {
                success: status.success(),
                stdout: out
                    .as_ref()
                    .map_err(|e| io::Error::new(e.kind(), e.to_string()))?
                    .clone(),
                stderr: err
                    .as_ref()
                    .map_err(|e| io::Error::new(e.kind(), e.to_string()))?
                    .clone(),
            });
        }
        if Instant::now() >= deadline {
            if status.is_none() {
                if let Err(error) = child.kill()
                    && child.try_wait()?.is_none()
                {
                    return Err(error.into());
                }
                child.wait()?;
            }
            return Ok(Output::TimedOut);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}
/// Stops a program with everything it started. On Windows larch-setup hands a change over to a copy
/// of itself and waits for it: ending only the program that waits leaves the copy at work. Elsewhere
/// it becomes the copy, so there is one program to end.
pub fn stop(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let ended = Command::new("taskkill.exe")
            .args(["/t", "/f", "/pid", &child.id().to_string()])
            .creation_flags(NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if ended.is_ok_and(|s| s.success()) {
            return;
        }
    }
    // Best effort: a program that has already exited has nothing to stop.
    let _ = child.kill();
}
/// Returns successful output, treating unavailable or timed-out optional tools as absent.
pub fn text(program: &str, args: &[&str]) -> Result<Option<String>> {
    match run(Command::new(program).args(args), Duration::from_secs(10))? {
        Output::Finished {
            success: true,
            stdout,
            ..
        } => Ok(Some(stdout)),
        _ => Ok(None),
    }
}
/// Runs the `cmd.exe` commands `script` about two seconds from now, once this process has exited,
/// for files Windows will not remove while their program runs. Values reach `script` only through
/// the environment variables in `vars`, never by interpolation.
#[cfg(windows)]
pub fn after_exit(script: &str, vars: &[(&str, &std::ffi::OsStr)]) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    Command::new("cmd.exe")
        .args(["/d", "/v:off", "/c"])
        // Verbatim: std's argument quoting escapes `"` as `\"`, which cmd does not undo, so a
        // quoted path would reach del and rmdir with stray backslashes.
        .raw_arg(format!("ping -n 3 127.0.0.1 >nul & {script}"))
        .envs(vars.iter().copied())
        .creation_flags(NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(drop)
}
#[cfg(all(test, windows))]
mod tests {
    /// The program a stopped one started is gone too: it holds the output pipe open while it runs.
    #[test]
    fn stop_ends_what_the_program_started() {
        use std::{io::Read, process::*, time::*};
        let mut child = Command::new("cmd.exe")
            .args(["/d", "/c", "echo ready & ping -n 60 127.0.0.1"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = child.stdout.take().unwrap();
        // Past "ready" and into ping's own first line, so ping is running.
        let mut seen = Vec::new();
        while seen.iter().filter(|b| **b == b'\n').count() < 2 {
            let mut byte = [0];
            out.read_exact(&mut byte).unwrap();
            seen.push(byte[0]);
        }
        super::stop(&mut child);
        let start = Instant::now();
        out.read_to_end(&mut seen).unwrap();
        assert!(start.elapsed() < Duration::from_secs(30), "ping went on");
        child.wait().unwrap();
    }
    /// The scheduled script runs and reaches a quoted path with a space in it.
    #[test]
    fn after_exit_removes_a_quoted_path() {
        let dir = std::env::temp_dir().join(format!("larch after exit {}", std::process::id()));
        let file = dir.join("run copy.exe");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&file, b"x").unwrap();
        super::after_exit(
            "del /q \"%LARCH_TEST_FILE%\"",
            &[("LARCH_TEST_FILE", file.as_os_str())],
        )
        .unwrap();
        let start = std::time::Instant::now();
        while file.exists() && start.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let removed = !file.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(removed, "the script did not remove {}", file.display());
    }
}
