//! The Apple GPU driver's own count of GPU memory in use by every process, from the IORegistry: the
//! budget a Metal command buffer's memory must fit in is shared by the whole machine, while Metal
//! tells a process only about its own allocations (`MTLDevice.currentAllocatedSize`).

use std::ffi::{CStr, c_char, c_void};

type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFTypeID = usize;
type IoObject = u32;

const KCF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const KCF_NUMBER_SINT64_TYPE: isize = 4;
/// `kIOMainPortDefault`: the default main port.
const KIO_MAIN_PORT_DEFAULT: u32 = 0;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(a: CFAllocatorRef, s: *const c_char, enc: u32) -> CFStringRef;
    fn CFDictionaryGetValue(d: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(n: CFTypeRef, kind: isize, out: *mut c_void) -> u8;
    fn CFGetTypeID(v: CFTypeRef) -> CFTypeID;
    fn CFDictionaryGetTypeID() -> CFTypeID;
    fn CFNumberGetTypeID() -> CFTypeID;
    fn CFRelease(v: CFTypeRef);
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> CFDictionaryRef;
    fn IOServiceGetMatchingService(port: u32, matching: CFDictionaryRef) -> IoObject;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CFStringRef,
        a: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(o: IoObject) -> i32;
}

/// A CoreFoundation string, released on drop; `None` when it cannot be made.
struct CfString(CFStringRef);

impl CfString {
    fn new(s: &CStr) -> Option<Self> {
        // SAFETY: `s` is NUL-terminated and outlives the call, which copies it; a null allocator is
        // kCFAllocatorDefault.
        let r = unsafe {
            CFStringCreateWithCString(std::ptr::null(), s.as_ptr(), KCF_STRING_ENCODING_UTF8)
        };
        (!r.is_null()).then_some(Self(r))
    }
}

impl Drop for CfString {
    fn drop(&mut self) {
        // SAFETY: the string came from a Create call, so this owns one reference to it.
        unsafe { CFRelease(self.0) }
    }
}

/// Bytes of GPU memory in use by all processes (the driver's "In use system memory", the figure
/// `ioreg -c AGXAccelerator` shows under PerformanceStatistics), or `None` where the machine has no
/// Apple GPU or its driver does not report it.
// ponytail: the key is the driver's, not a documented API. A driver that renames it, or a virtual
// GPU without the AGX driver (hosted CI's Mac VMs), reads `None`, and the plan then keeps its own
// headroom only, as before this reading existed. Revisit if Metal gains a system-wide figure.
pub fn gpu_memory_in_use() -> Option<u64> {
    let stats_key = CfString::new(c"PerformanceStatistics")?;
    let in_use_key = CfString::new(c"In use system memory")?;
    // SAFETY: IOServiceMatching takes a NUL-terminated class name and returns a dictionary that
    // IOServiceGetMatchingService consumes (releases), so it is not released here.
    let entry = unsafe {
        IOServiceGetMatchingService(
            KIO_MAIN_PORT_DEFAULT,
            IOServiceMatching(c"AGXAccelerator".as_ptr()),
        )
    };
    if entry == 0 {
        return None;
    }
    // SAFETY: `entry` is a live registry entry until the release below, and the key is a valid
    // CFString; the property returned, when not null, is owned here (Create rule).
    let stats = unsafe { IORegistryEntryCreateCFProperty(entry, stats_key.0, std::ptr::null(), 0) };
    // SAFETY: `entry` came from IOServiceGetMatchingService, which returns one reference.
    unsafe { IOObjectRelease(entry) };
    if stats.is_null() {
        return None;
    }
    let mut bytes: i64 = 0;
    // SAFETY: `stats` is checked to be a dictionary before it is read; the value it holds is
    // borrowed (Get rule) and checked to be a number before CFNumberGetValue writes one i64 into
    // `bytes`. `stats` is released once, after its last use.
    let read = unsafe {
        let ok = CFGetTypeID(stats) == CFDictionaryGetTypeID() && {
            let n = CFDictionaryGetValue(stats, in_use_key.0);
            !n.is_null()
                && CFGetTypeID(n) == CFNumberGetTypeID()
                && CFNumberGetValue(n, KCF_NUMBER_SINT64_TYPE, (&raw mut bytes).cast()) != 0
        };
        CFRelease(stats);
        ok
    };
    (read && bytes >= 0).then_some(bytes as u64)
}

#[cfg(test)]
mod tests {
    /// An Apple GPU's driver reports a plausible figure; a Mac VM's virtual GPU reports none. On an Apple
    /// silicon Mac that is no VM the figure must be there, so a driver that renames a key fails here
    /// and the plan does not silently lose its room for other apps.
    #[test]
    fn an_apple_gpu_reports_memory_in_use() {
        let vm = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.hv_vmm_present"])
            .output()
            .is_ok_and(|o| o.stdout.trim_ascii() == b"1");
        match super::gpu_memory_in_use() {
            Some(bytes) => assert!(bytes < 1 << 50 && (vm || bytes > 0), "{bytes}"),
            None => assert!(
                vm || cfg!(not(target_arch = "aarch64")),
                "this Mac's GPU driver no longer reports its memory in use"
            ),
        }
    }
}
