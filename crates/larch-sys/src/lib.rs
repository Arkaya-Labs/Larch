#[cfg(feature = "kernels")]
#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code
)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

#[cfg(feature = "kernels")]
#[allow(unused_imports)]
pub use ffi::*;

#[cfg(windows)]
pub mod appcontainer;
#[cfg(target_os = "macos")]
pub mod apple_gpu;
pub mod nvml;
#[cfg(windows)]
pub mod pipe;

/// `"cuda"`, `"hip"`, `"metal"` or `"cpu"`: the GPU backend the kernels were built with. The CPU
/// reference is always built as well.
#[cfg(feature = "kernels")]
pub const BACKEND: &str = env!("LARCH_BUILT_BACKEND");

/// Ignores the terminal's Ctrl-C in this process from now on, as a shell does while the job it
/// started holds the terminal. A child started earlier keeps its own handling, but one started
/// later inherits the ignoring (Unix `SIG_IGN`, the Windows console's flag), so call this after
/// the spawn.
pub fn ignore_interrupts() -> std::io::Result<()> {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn signal(signum: std::ffi::c_int, handler: usize) -> usize;
        }
        // SIGINT is 2 and SIG_IGN 1 on Linux and macOS alike; SIG_ERR is -1.
        // SAFETY: SIG_IGN installs no handler, so no code of ours ever runs in a signal context.
        if unsafe { signal(2, 1) } == usize::MAX {
            return Err(std::io::Error::last_os_error());
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler: *const std::ffi::c_void, add: i32) -> i32;
        }
        // SAFETY: a null handler with TRUE only sets this process's ignore-Ctrl-C flag; nothing
        // is called back.
        if unsafe { SetConsoleCtrlHandler(std::ptr::null(), 1) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// The machine's physical memory in bytes, or `None` where the OS does not say.
pub fn total_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
        let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    }
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                old_len: *mut usize,
                new: *mut c_void,
                new_len: usize,
            ) -> c_int;
        }
        let (mut bytes, mut len) = (0u64, size_of::<u64>());
        let old = (&raw mut bytes).cast();
        // SAFETY: the name is NUL-terminated, `old` is a u64 and `len` its size, which bounds what
        // the call writes; a null `new` of no bytes sets nothing.
        let status = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                old,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (status == 0 && len == size_of::<u64>() && bytes > 0).then_some(bytes)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: `status` is a live MEMORYSTATUSEX whose dwLength is set, as the call asks.
        (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    None
}

/// Ends the process now with `code`, skipping the user-mode teardown `std::process::exit` runs and a
/// sticky device fault or a TDR can hang (architecture 9.11, #73): the C exit handlers on Unix, every
/// module's process-detach callback (DLL detach: cuBLAS, the driver's user-mode part) on Windows.
/// The kernel driver still cleans up as the process's handles close, and that counts toward the
/// exit gap. Nothing is flushed, so callers write what must survive (the ring, the fault line) first.
pub fn exit_now(code: i32) -> ! {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn _exit(status: std::ffi::c_int) -> !;
        }
        // SAFETY: _exit takes any status, never returns and runs no user code.
        unsafe { _exit(code) }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
        }
        // SAFETY: GetCurrentProcess returns a pseudo-handle that is always valid for this process,
        // and TerminateProcess only reads it; neither touches Rust state.
        if unsafe { TerminateProcess(GetCurrentProcess(), code as u32) } != 0 {
            // Termination is asynchronous: this thread waits for it rather than return.
            loop {
                std::thread::park();
            }
        }
        std::process::abort()
    }
}

/// Reads of `file` from now on skip the page cache (macOS's `F_NOCACHE`), for data read once in a
/// while into memory of the caller's own, such as an MoE expert the SSD store reads: cached, its
/// pages would take back the memory the store gave up. Every descriptor of the same open file
/// shares the setting, so open the file for this reader alone.
#[cfg(target_os = "macos")]
pub fn no_page_cache(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    // <sys/fcntl.h>: F_NOCACHE is 48 on macOS; a nonzero argument turns it on.
    const F_NOCACHE: std::ffi::c_int = 48;
    let on: std::ffi::c_int = 1;
    // SAFETY: the descriptor is open for as long as `file` is borrowed, and F_NOCACHE takes one int
    // argument and only sets a flag on that open file.
    if unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, on) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_machines_memory_is_read() {
        let bytes = super::total_memory().expect("the OS says");
        assert!((1 << 28..1 << 50).contains(&bytes), "{bytes}");
    }
}
