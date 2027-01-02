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

/// The machine's memory as the OS counts it, in bytes: what adaptive mode leaves other apps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemMemory {
    /// Physical memory.
    pub total: u64,
    /// Wired pages: the kernel's, the GPU's (Metal's resident buffers) and other locked memory,
    /// which nothing pages out.
    pub wired: u64,
    /// Anonymous pages, the apps' own memory (file-backed pages are not counted: macOS drops
    /// clean ones for free).
    pub anonymous: u64,
    /// What the memory compressor holds in memory.
    pub compressed: u64,
    /// The compressed pages at their full size, those since moved to swap too (`vm_stat`'s "stored in
    /// compressor"): with wired and anonymous pages it stays the same while macOS squeezes the apps
    /// (17.6 GB before, during and after m13 took 9 GB from them, 21 Dec 2026).
    pub squeezed: u64,
    /// This process's own part of the counts above, but for file-backed pages the GPU has wired
    /// (a mapped model's weights): macOS's footprint, which counts the GPU's memory too.
    pub own: u64,
    /// This process's memory outside the GPU's (0.4 GB with m13 loaded).
    pub resident: u64,
    /// What all programs took back from the compressor and swap since the machine started, in bytes:
    /// memory they had lost and needed again.
    pub returned: u64,
    /// What the compressor took from them since then, in bytes at its full size.
    pub pushed_out: u64,
}

/// [`SystemMemory`] now; None where it cannot be read.
// shortcut: macOS only; add Windows (GlobalMemoryStatusEx, the GPU's DXGI budget) and Linux
// (/proc/meminfo) when adaptive mode is measured there.
pub fn system_memory() -> Option<SystemMemory> {
    #[cfg(target_os = "macos")]
    {
        macos_memory()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// How long since the last keyboard, pointer or other input to this machine; None where it cannot
/// be read. It needs no permission and says nothing of what the input was.
// shortcut: macOS only; add Windows (GetLastInputInfo) with adaptive mode there.
pub fn input_idle() -> Option<std::time::Duration> {
    #[cfg(target_os = "macos")]
    {
        // <CoreGraphics/CGEventSource.h>: kCGEventSourceStateHIDSystemState, the hardware's own
        // events and no program's, and kCGAnyInputEventType.
        const HID_SYSTEM_STATE: i32 = 1;
        const ANY_INPUT: u32 = !0;
        #[link(name = "CoreGraphics", kind = "framework")]
        unsafe extern "C" {
            fn CGEventSourceSecondsSinceLastEventType(state: i32, event: u32) -> f64;
        }
        // SAFETY: a pure query that takes two enum values and returns a double.
        let s = unsafe { CGEventSourceSecondsSinceLastEventType(HID_SYSTEM_STATE, ANY_INPUT) };
        std::time::Duration::try_from_secs_f64(s).ok()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Tells macOS until it drops that this process works for a person though its windows may be hidden:
/// macOS slows such an app's threads, timers and disk reads otherwise (App Nap). The machine may still
/// sleep. Elsewhere it does nothing.
// shortcut: macOS only; Windows slows hidden apps too (SetProcessInformation, power throttling).
pub struct Activity {
    #[cfg(target_os = "macos")]
    token: *mut std::ffi::c_void,
}

// SAFETY: NSProcessInfo may be used from any thread (its documentation), and the token is only given
// back to it, once, by the one owner that drops it.
#[cfg(target_os = "macos")]
unsafe impl Send for Activity {}

impl Activity {
    /// Begins it; `why` names the work in macOS's own listings.
    pub fn begin(why: &std::ffi::CStr) -> Activity {
        #[cfg(target_os = "macos")]
        {
            use objc::*;
            // <Foundation/NSProcessInfo.h>: NSActivityUserInitiatedAllowingIdleSystemSleep.
            const USER_INITIATED: u64 = 0x00ef_ffff;
            // SAFETY: Foundation's NSString and NSProcessInfo exist in every macOS process that links
            // it, and each cast is the method's own signature: `+stringWithUTF8String:` takes a C
            // string, which `why` is, `+processInfo` nothing, and `-beginActivityWithOptions:reason:` a
            // uint64_t and an NSString. The pool frees what they autorelease; the retained token stays.
            let token = unsafe {
                let pool = objc_autoreleasePoolPush();
                let class = |name: &std::ffi::CStr| objc_getClass(name.as_ptr());
                let method = |name: &std::ffi::CStr| sel_registerName(name.as_ptr());
                let of_text: unsafe extern "C" fn(Id, Id, *const std::ffi::c_char) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let get: unsafe extern "C" fn(Id, Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let begin: unsafe extern "C" fn(Id, Id, u64, Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let why = of_text(
                    class(c"NSString"),
                    method(c"stringWithUTF8String:"),
                    why.as_ptr(),
                );
                let info = get(class(c"NSProcessInfo"), method(c"processInfo"));
                let on = method(c"beginActivityWithOptions:reason:");
                let token = objc_retain(begin(info, on, USER_INITIATED, why));
                objc_autoreleasePoolPop(pool);
                token
            };
            Activity { token }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = why;
            Activity {}
        }
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            use objc::*;
            // SAFETY: as in `begin`; `-endActivity:` takes the token that begin returned, which this
            // owns and releases once, here.
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let get: unsafe extern "C" fn(Id, Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let end: unsafe extern "C" fn(Id, Id, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                let info = get(
                    objc_getClass(c"NSProcessInfo".as_ptr()),
                    sel_registerName(c"processInfo".as_ptr()),
                );
                end(info, sel_registerName(c"endActivity:".as_ptr()), self.token);
                objc_release(self.token);
                objc_autoreleasePoolPop(pool);
            }
        }
    }
}

/// The Objective-C runtime's few calls [`Activity`] needs (<objc/runtime.h>, <objc/message.h> and the
/// compiler's ARC calls).
#[cfg(target_os = "macos")]
mod objc {
    use std::ffi::{c_char, c_void};

    pub type Id = *mut c_void;

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "objc")]
    unsafe extern "C" {
        pub fn objc_getClass(name: *const c_char) -> Id;
        pub fn sel_registerName(name: *const c_char) -> Id;
        pub fn objc_msgSend();
        pub fn objc_retain(object: Id) -> Id;
        pub fn objc_release(object: Id);
        pub fn objc_autoreleasePoolPush() -> *mut c_void;
        pub fn objc_autoreleasePoolPop(pool: *mut c_void);
    }
}

/// Whether the main display sleeps: nobody looks at it, and macOS keeps it awake for a film, a
/// presentation or a call.
// shortcut: macOS only; elsewhere never, so Larch there takes no more memory while a person is away.
pub fn display_asleep() -> bool {
    #[cfg(target_os = "macos")]
    {
        // <CoreGraphics/CGDirectDisplay.h>: CGDirectDisplayID is a uint32_t, boolean_t an int.
        #[link(name = "CoreGraphics", kind = "framework")]
        unsafe extern "C" {
            fn CGMainDisplayID() -> u32;
            fn CGDisplayIsAsleep(display: u32) -> i32;
        }
        // SAFETY: two pure queries; the display is the one the first names.
        unsafe { CGDisplayIsAsleep(CGMainDisplayID()) != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Whether this machine runs on its battery (or a UPS); None where that cannot be read.
// shortcut: macOS only; add Windows (GetSystemPowerStatus) with adaptive mode there.
pub fn on_battery() -> Option<bool> {
    #[cfg(target_os = "macos")]
    {
        // <IOKit/ps/IOPowerSources.h>: kIOPSTimeRemainingUnlimited, on power without a time limit.
        // On a battery it is the seconds left, or -1 while they are not known yet.
        const UNLIMITED: f64 = -2.0;
        #[link(name = "IOKit", kind = "framework")]
        unsafe extern "C" {
            fn IOPSGetTimeRemainingEstimate() -> f64;
        }
        // SAFETY: a pure query that takes nothing and returns a double.
        Some(unsafe { IOPSGetTimeRemainingEstimate() } != UNLIMITED)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// The names of the apps this user has open, as Finder shows them without `.app`, in no order and
/// maybe more than once; empty where they cannot be read. A helper inside an app counts under its
/// own bundle's name.
// shortcut: macOS only; add Windows (EnumProcesses) with adaptive mode there.
pub fn open_apps() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_int, c_void};
        // <libproc.h>, in libSystem; PROC_PIDPATHINFO_MAXSIZE is 4 * MAXPATHLEN.
        const PATH_MAX: usize = 4 * 1024;
        unsafe extern "C" {
            fn proc_listallpids(buffer: *mut c_void, buffersize: c_int) -> c_int;
            fn proc_pidpath(pid: c_int, buffer: *mut c_void, buffersize: u32) -> c_int;
        }
        // Room for more processes than macOS lets run by default on any Mac.
        let mut pids = vec![0 as c_int; 32 * 1024];
        let bytes = std::mem::size_of_val(&pids[..]) as c_int;
        // SAFETY: `pids` is `bytes` writable bytes, which the call writes at most.
        let n = unsafe { proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
        pids.truncate(usize::try_from(n).unwrap_or(0));
        let mut path = vec![0u8; PATH_MAX];
        pids.into_iter()
            .filter_map(|pid| {
                // SAFETY: `path` is PATH_MAX writable bytes, which the call writes at most; a pid
                // that ended or is not ours to read gives 0 or less.
                let n = unsafe { proc_pidpath(pid, path.as_mut_ptr().cast(), PATH_MAX as u32) };
                let n = usize::try_from(n).ok()?;
                app_of(std::str::from_utf8(path.get(..n)?).ok()?).map(str::to_owned)
            })
            .collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

/// The app whose main program is at `path`: `/Applications/Notes.app/Contents/MacOS/Notes` is
/// `Notes`. None for any other program.
#[cfg(target_os = "macos")]
fn app_of(path: &str) -> Option<&str> {
    let (bundle, _) = path.rsplit_once("/Contents/MacOS/")?;
    bundle.rsplit('/').next()?.strip_suffix(".app")
}

#[cfg(target_os = "macos")]
fn macos_memory() -> Option<SystemMemory> {
    use std::ffi::{c_char, c_int, c_uint, c_void};
    // <mach/vm_statistics.h> `struct vm_statistics64` through rev1 (up to
    // `total_uncompressed_pages_in_compressor`), which HOST_VM_INFO64_REV1_COUNT asks for.
    #[repr(C, align(8))]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: c_uint,
        active_count: c_uint,
        inactive_count: c_uint,
        wire_count: c_uint,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: c_uint,
        speculative_count: c_uint,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: c_uint,
        throttled_count: c_uint,
        external_page_count: c_uint,
        internal_page_count: c_uint,
        total_uncompressed_pages_in_compressor: u64,
    }
    unsafe extern "C" {
        fn mach_host_self() -> c_uint;
        fn host_statistics64(
            host: c_uint,
            flavor: c_int,
            info: *mut c_int,
            count: *mut c_uint,
        ) -> c_int;
        fn host_page_size(host: c_uint, size: *mut usize) -> c_int;
        fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut RusageV0) -> c_int;
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    // <sys/resource.h> `struct rusage_info_v0`, RUSAGE_INFO_V0.
    #[repr(C)]
    #[derive(Default)]
    struct RusageV0 {
        uuid: [u8; 16],
        // User and system time, idle and interrupt wakeups, pageins and wired size.
        before: [u64; 6],
        resident_size: u64,
        phys_footprint: u64,
        // Start and exit time.
        after: [u64; 2],
    }
    let mut own = RusageV0::default();
    // SAFETY: `own` is RUSAGE_INFO_V0's (0) struct, which the call fills for this process.
    let owned = unsafe { proc_pid_rusage(std::process::id() as c_int, 0, &mut own) };
    const HOST_VM_INFO64: c_int = 4;
    let mut v = VmStatistics64::default();
    let mut count =
        (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<c_int>()) as c_uint;
    let (mut page, mut total, mut len) = (0usize, 0u64, std::mem::size_of::<u64>());
    // Asked for once: each call gives this process one more reference to the port.
    static HOST: std::sync::OnceLock<c_uint> = std::sync::OnceLock::new();
    // SAFETY: mach_host_self takes nothing and returns this task's host port, which stays valid.
    let host = *HOST.get_or_init(|| unsafe { mach_host_self() });
    // SAFETY: `host` is the host port; `v` is `count` integers long and host_statistics64 writes at most that
    // many; host_page_size writes one usize.
    let stats = unsafe { host_statistics64(host, HOST_VM_INFO64, (&raw mut v).cast(), &mut count) };
    // SAFETY: as above.
    let paged = unsafe { host_page_size(host, &mut page) };
    // SAFETY: hw.memsize is a u64 and `len` says so; nothing is written to the sysctl.
    let sized = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if stats != 0 || paged != 0 || sized != 0 || owned != 0 || page == 0 {
        return None;
    }
    // Past about ten readings a second by all programs macOS repeats an old one, for up to a second, while an
    // app takes 6 GB in one (25 Dec 2026). The kernel's own counts of the same pages are always new.
    let count = |name: &std::ffi::CStr| {
        let (mut n, mut len) = (0u64, std::mem::size_of::<u64>());
        // SAFETY: both counters are 4 or 8 bytes, `n` has room for 8, zeroed, and `len` says so; nothing is
        // written to the sysctl. Little endian, so the shorter one reads right.
        let read = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut n).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (read == 0).then_some(n)
    };
    let bytes = |pages: c_uint| u64::from(pages) * page as u64;
    let (mut anonymous, squeezed) = (
        bytes(v.internal_page_count),
        v.total_uncompressed_pages_in_compressor * page as u64,
    );
    if let (Some(a), Some(s)) = (
        count(c"vm.page_pageable_internal_count"),
        count(c"vm.compressor.pages_compressed"),
    ) {
        // The new sum of both, as anonymous pages: what is squeezed belongs with the compressor's size, which is
        // the old answer's. But where this process's GPU memory was wired or unwired since that answer, which
        // `wired` does not show yet, all of it is the old one's.
        let new = ((a + s) * page as u64).saturating_sub(squeezed);
        let gpu = own.phys_footprint.saturating_sub(own.resident_size);
        if gpu < 1 << 30 || new.abs_diff(anonymous) < gpu / 4 * 3 {
            anonymous = new;
        }
    }
    Some(SystemMemory {
        total,
        wired: bytes(v.wire_count),
        anonymous,
        compressed: bytes(v.compressor_page_count),
        squeezed,
        own: own.phys_footprint,
        resident: own.resident_size,
        returned: v.decompressions * page as u64,
        pushed_out: v.compressions * page as u64,
    })
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    /// Seconds, not another unit: less than the time since this Mac started.
    #[test]
    fn input_idle_reads_this_mac() {
        let idle = super::input_idle().expect("CGEventSource");
        assert!(
            idle < std::time::Duration::from_secs(400 * 86_400),
            "{idle:?}"
        );
    }

    /// macOS gives a token, takes it back on any thread, and gives another.
    #[test]
    fn an_activity_begins_and_ends() {
        for _ in 0..3 {
            let a = super::Activity::begin(c"a test");
            assert!(!a.token.is_null());
            std::thread::spawn(move || drop(a)).join().unwrap();
        }
    }

    /// It agrees with `pmset`, which reads the same power sources.
    #[test]
    fn on_battery_reads_this_mac() {
        let out = std::process::Command::new("pmset")
            .args(["-g", "ps"])
            .output()
            .expect("pmset");
        let ps = String::from_utf8_lossy(&out.stdout);
        let drawn = !ps.contains("AC Power");
        assert_eq!(super::on_battery(), Some(drawn), "{ps}");
    }

    #[test]
    fn an_app_is_its_bundles_name() {
        let app = super::app_of;
        assert_eq!(
            app("/Applications/My Calls.app/Contents/MacOS/calls"),
            Some("My Calls")
        );
        let helper = "/Applications/A.app/Contents/Frameworks/A Helper.app/Contents/MacOS/h";
        assert_eq!(app(helper), Some("A Helper"));
        assert_eq!(app("/usr/sbin/cfprefsd"), None);
        assert_eq!(app("/opt/x/Contents/MacOS/x"), None);
    }

    /// Any Mac with a login session has the Dock or Finder; a bare CI runner may have neither, so
    /// only the call itself is checked: it returns, with no empty name.
    #[test]
    fn open_apps_reads_this_mac() {
        assert!(super::open_apps().iter().all(|a| !a.is_empty()));
    }

    /// The counts are this Mac's: nonzero, within physical memory, as `vm_stat` shows them.
    #[test]
    fn system_memory_reads_this_mac() {
        let m = super::system_memory().expect("host_statistics64");
        assert!(m.total >= 4 << 30, "{m:?}");
        for part in [m.wired, m.anonymous] {
            assert!(part > 0 && part < m.total, "{m:?}");
        }
        assert!(m.wired + m.anonymous + m.compressed <= m.total, "{m:?}");
        assert!(
            m.squeezed >= m.compressed / 2 && m.squeezed < 1 << 50,
            "{m:?}"
        );
        // An app's new memory shows at once, however often it is read.
        for _ in 0..30 {
            super::system_memory();
        }
        let before = super::system_memory().unwrap();
        let new = std::hint::black_box(vec![1u8; 512 << 20]);
        let after = super::system_memory().unwrap();
        let more =
            (after.anonymous + after.squeezed) as i64 - (before.anonymous + before.squeezed) as i64;
        assert!(more > 256 << 20, "{more}: {before:?} {after:?}");
        drop(new);
        // A test's own memory: some, and far from the machine's.
        assert!(m.own > 1 << 20 && m.own < m.total / 2, "{m:?}");
    }
}

#[cfg(test)]
mod memory_tests {
    #[test]
    fn the_machines_memory_is_read() {
        let bytes = super::total_memory().expect("the OS says");
        assert!((1 << 28..1 << 50).contains(&bytes), "{bytes}");
    }
}
