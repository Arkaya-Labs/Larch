//! Link memory's end, in a process of its own: what the device holds is counted for all of one.

use larch_kernels::{Backend, Buffer, Device, Stream};

/// Link memory goes when its last user drops it, also on a thread without an autorelease pool: a load of the expert
/// store takes and gives back 80 to 100 MB, and adaptive mode loads again at each change of size.
#[test]
fn dropped_link_memory_is_given_back() {
    let dev = match Device::open(0) {
        Ok(d) if d.props().unwrap().backend == Backend::Metal => d,
        _ => return println!("no Metal device: not run"),
    };
    let s = Stream::new(&dev).unwrap();
    let to = Buffer::alloc(&dev, 16).unwrap();
    s.sync().unwrap();
    let before = dev.held().unwrap();
    for _ in 0..3 {
        let bytes = 64 << 20;
        let (link, host) = Buffer::alloc_link(&dev, bytes).unwrap();
        assert!(dev.held().unwrap() >= before + bytes);
        s.copy(&link, 0, &to, 0, 16).unwrap();
        s.sync().unwrap();
        drop((link, host));
        // Less than one of them: the stream's own first buffers.
        assert!(dev.held().unwrap() < before + bytes);
    }
}
