//! Images in a message: the rules a pasted, dropped or picked image meets before the core takes it
//! (`App::image_add`, which checks every image again), and the conversions the platforms'
//! clipboards need. The web UI's image-core.js, ported.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use gpui::{Image, ImageFormat};
use image::ImageDecoder;
use image::metadata::Orientation;

/// `larch::session::MAX_MESSAGE_IMAGES`.
pub const MAX_IMAGES: usize = 8;
/// `larch_model::vision::MAX_BYTES`.
pub const MAX_BYTES: usize = 32 << 20;
/// A clipboard or file this large is not read at all: a BMP of an 8K screen is about 130 MB.
const MAX_RAW_BYTES: usize = 256 << 20;
/// `larch_agent::NO_VISION`, word for word (a test reads the Rust source).
pub const NO_VISION: &str = "This model can't see images. Load a vision model (a GGUF with an mmproj file beside it) to ask about pictures.";
/// What larch decodes, said when an image is none of it.
pub const TYPES: &str = "Images can be PNG, JPEG, WebP or GIF.";

/// The format of `bytes` among those larch decodes: PNG, JPEG, WebP and GIF (its first frame).
pub fn sniff(b: &[u8]) -> Option<ImageFormat> {
    let at = |i: usize, s: &[u8]| b.len() >= i + s.len() && &b[i..i + s.len()] == s;
    if at(0, &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        Some(ImageFormat::Png)
    } else if at(0, &[0xff, 0xd8, 0xff]) {
        Some(ImageFormat::Jpeg)
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        Some(ImageFormat::Webp)
    } else if at(0, b"GIF87a") || at(0, b"GIF89a") {
        Some(ImageFormat::Gif)
    } else {
        None
    }
}

/// Why an image of `size` bytes cannot join a message that has `count` already, or None when it
/// can. `vision` is whether the loaded model reads images, and `why` is its refusal message.
pub fn refusal(count: usize, size: usize, vision: bool, why: Option<&str>) -> Option<String> {
    if !vision {
        return Some(why.unwrap_or(NO_VISION).into());
    }
    if count >= MAX_IMAGES {
        return Some(format!("A message can carry at most {MAX_IMAGES} images."));
    }
    if size > MAX_BYTES {
        return Some("That image is larger than 32 MB.".into());
    }
    None
}

/// The bytes to send for an image a clipboard or a file gave: PNG, JPEG, WebP and GIF as they are;
/// a BMP (how WSLg hands Linux a Windows screenshot) or a TIFF (a macOS screenshot's clipboard
/// copy) as a PNG. Anything else is refused with [`TYPES`].
pub fn readable(bytes: Vec<u8>) -> Result<(Vec<u8>, ImageFormat), String> {
    if let Some(f) = sniff(&bytes) {
        return Ok((bytes, f));
    }
    if bytes.len() > MAX_RAW_BYTES {
        return Err("That image is larger than 32 MB.".into());
    }
    let format = match image::guess_format(&bytes) {
        Ok(f @ (image::ImageFormat::Bmp | image::ImageFormat::Tiff)) => f,
        _ => return Err(TYPES.into()),
    };
    let decoded = image::load_from_memory_with_format(&bytes, format)
        .map_err(|e| format!("That image could not be read: {e}"))?;
    let mut png = Vec::new();
    decoded
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| format!("That image could not be converted: {e}"))?;
    Ok((png, ImageFormat::Png))
}

/// The longer side of what a chip or a message shows, in pixels: a message draws a picture at
/// most 220 wide, so this is sharp on any screen.
const PREVIEW_SIDE: u32 = 640;

/// What a chip or a saved message shows for an image of `format`: a PNG of `PREVIEW_SIDE` at
/// most, the way up its camera noted, which gpui does not look at. gpui decodes a picture whole
/// and keeps it until the app quits, in memory and again on the GPU: 46 MB each time for a
/// phone's photo. A picture that is small already is shown as it is, and so is one that does not
/// decode here; a GIF is its first frame or an error, as in [`whole`]. Not for the UI thread: it
/// decodes the whole picture.
pub fn preview(format: ImageFormat, bytes: Vec<u8>) -> Result<Arc<Image>, String> {
    let gif = matches!(format, ImageFormat::Gif);
    match small(&bytes, gif) {
        Ok(Some(png)) => Ok(Arc::new(Image::from_bytes(ImageFormat::Png, png))),
        Err(e) if gif => Err(format!("That image could not be read: {e}")),
        _ => Ok(Arc::new(Image::from_bytes(format, bytes))),
    }
}

/// `bytes`, an image, as a PNG for [`preview`]; None when it is small and upright as it is and
/// `always` does not ask for one.
fn small(bytes: &[u8], always: bool) -> image::ImageResult<Option<Vec<u8>>> {
    let mut decoder = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()?
        .into_decoder()?;
    let turn = (decoder.orientation()).unwrap_or(Orientation::NoTransforms);
    let (w, h) = decoder.dimensions();
    let large = w.max(h) > PREVIEW_SIDE;
    if !always && !large && turn == Orientation::NoTransforms {
        return Ok(None);
    }
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    if large {
        image = image.thumbnail(PREVIEW_SIDE, PREVIEW_SIDE);
    }
    image.apply_orientation(turn);
    let mut png = Vec::new();
    image.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)?;
    Ok(Some(png))
}

/// What the file panel shows for an image of `format`, at its full size: its bytes as they are,
/// except a GIF, which shows its first frame (all the model reads) as a PNG. gpui decodes every
/// frame of a GIF at the full canvas and keeps them all, so a few KB of one-pixel frames on a
/// 4096 x 4096 canvas would hold gigabytes.
pub fn whole(format: ImageFormat, bytes: Vec<u8>) -> Result<Arc<Image>, String> {
    if !matches!(format, ImageFormat::Gif) {
        return Ok(Arc::new(Image::from_bytes(format, bytes)));
    }
    let first = image::load_from_memory_with_format(&bytes, image::ImageFormat::Gif)
        .map_err(|e| format!("That image could not be read: {e}"))?;
    let mut png = Vec::new();
    first
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| format!("That image could not be converted: {e}"))?;
    Ok(Arc::new(Image::from_bytes(ImageFormat::Png, png)))
}

/// Whether a dropped or picked file is an image by its name: one [`readable`] may take, or a
/// phone's photo (HEIC, AVIF), which it refuses with [`TYPES`] rather than let it be attached as
/// a document no one can read.
pub fn image_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "png"
                | "jpg"
                | "jpeg"
                | "webp"
                | "gif"
                | "bmp"
                | "tif"
                | "tiff"
                | "heic"
                | "heif"
                | "avif"
        )
    })
}

/// A file's bytes for [`readable`], refused unread past what any image could be.
pub fn read_file(p: &Path) -> Result<Vec<u8>, String> {
    let name = p
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let len = std::fs::metadata(p)
        .map_err(|e| format!("Cannot read {name}: {e}"))?
        .len();
    if len as usize > MAX_RAW_BYTES {
        return Err(format!("{name} is larger than 32 MB."));
    }
    std::fs::read(p).map_err(|e| format!("Cannot read {name}: {e}"))
}

/// What a paste in the composer holds: text pastes as text whatever else is beside it (a web page
/// copies a picture with its words), so only a clipboard with no text attaches its image. An
/// empty string is no text: WSLg offers one for every Windows clipboard change, an image's too.
/// `entries` are a clipboard item's (`ClipboardItem::entries`).
pub fn pasted_image(entries: &[gpui::ClipboardEntry]) -> Option<Arc<Image>> {
    if (entries.iter())
        .any(|e| matches!(e, gpui::ClipboardEntry::String(t) if !t.text().is_empty()))
    {
        return None;
    }
    entries.iter().find_map(|e| match e {
        gpui::ClipboardEntry::Image(i) => Some(Arc::new(i.clone())),
        _ => None,
    })
}

/// The OS clipboard's image when the window's own read found none, as a PNG. Windows keeps a Print
/// Screen and many apps' copies as a bitmap only, which gpui does not read. Under WSL the window
/// is an X11 client of WSLg, whose clipboard bridge to X11 carries text only, so the Windows
/// clipboard is read through PowerShell. Elsewhere gpui reads every image format a screenshot is
/// copied in, and there is nothing more to try.
#[cfg(target_os = "windows")]
pub fn os_clipboard_png() -> Option<Vec<u8>> {
    let data = arboard::Clipboard::new().ok()?.get_image().ok()?;
    let rgba = image::RgbaImage::from_raw(
        u32::try_from(data.width).ok()?,
        u32::try_from(data.height).ok()?,
        data.bytes.into_owned(),
    )?;
    let mut png = Vec::new();
    image::DynamicImage::ImageRgba8(rgba)
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .ok()?;
    Some(png)
}

#[cfg(target_os = "linux")]
pub fn os_clipboard_png() -> Option<Vec<u8>> {
    if std::env::var_os("WSL_DISTRO_NAME").is_none()
        && !Path::new("/proc/sys/fs/binfmt_misc/WSLInterop").exists()
    {
        return None;
    }
    // Windows PowerShell is in every Windows; its absolute path works when WSL leaves the
    // Windows PATH out.
    let full = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    let exe = if Path::new(full).exists() {
        full
    } else {
        "powershell.exe"
    };
    let script = "Add-Type -AssemblyName System.Windows.Forms, System.Drawing; \
        $i = [System.Windows.Forms.Clipboard]::GetImage(); \
        if ($i) { $m = New-Object System.IO.MemoryStream; \
        $i.Save($m, [System.Drawing.Imaging.ImageFormat]::Png); \
        $o = [Console]::OpenStandardOutput(); $o.Write($m.ToArray(), 0, $m.Length); $o.Flush() }";
    let out = std::process::Command::new(exe)
        .args(["-NoProfile", "-NonInteractive", "-STA", "-Command", script])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    (out.status.success() && sniff(&out.stdout) == Some(ImageFormat::Png)).then_some(out.stdout)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn os_clipboard_png() -> Option<Vec<u8>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::Ecl;

    #[test]
    fn sniff_names_the_four_types_larch_decodes() {
        let png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0];
        assert_eq!(sniff(&png), Some(ImageFormat::Png));
        assert_eq!(sniff(&[0xff, 0xd8, 0xff, 0xe0]), Some(ImageFormat::Jpeg));
        let webp = [0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50];
        assert_eq!(sniff(&webp), Some(ImageFormat::Webp));
        assert_eq!(sniff(b"GIF89a"), Some(ImageFormat::Gif));
        assert_eq!(sniff(b"<svg"), None);
        assert_eq!(sniff(&[0x89, 0x50]), None);
    }

    #[test]
    fn refusal_no_vision_too_many_too_large() {
        assert!(
            refusal(0, 10, false, None)
                .unwrap()
                .contains("can't see images")
        );
        assert!(
            refusal(MAX_IMAGES, 10, true, None)
                .unwrap()
                .contains("at most 8")
        );
        assert!(
            refusal(0, MAX_BYTES + 1, true, None)
                .unwrap()
                .contains("32 MB")
        );
        assert_eq!(refusal(7, MAX_BYTES, true, None), None);
    }

    #[test]
    fn the_loaded_models_refusal_is_shown_verbatim() {
        let why = "Tiny Qwen 4 doesn't support image uploads yet";
        assert_eq!(refusal(0, 10, false, Some(why)).as_deref(), Some(why));
        assert_eq!(refusal(0, 10, false, None).as_deref(), Some(NO_VISION));
    }

    #[test]
    fn the_limits_and_the_no_vision_text_are_the_cores_word_for_word() {
        let run = include_str!("../../../crates/larch-agent/src/run.rs");
        let at = run
            .find("pub const NO_VISION: &str = \"")
            .expect("NO_VISION in run.rs");
        let rest = &run[at + "pub const NO_VISION: &str = \"".len()..];
        let lit = &rest[..rest.find("\";").expect("its end")];
        // A Rust string continued with `\` at a line's end drops the break and the indent.
        let joined: String = lit
            .split("\\\n")
            .enumerate()
            .map(|(i, part)| if i == 0 { part } else { part.trim_start() })
            .collect();
        assert_eq!(joined, NO_VISION);
        let session = include_str!("../../../crates/larch/src/session.rs");
        assert!(session.contains(&format!(
            "pub const MAX_MESSAGE_IMAGES: usize = {MAX_IMAGES};"
        )));
        let vision = include_str!("../../../crates/larch-model/src/vision.rs");
        assert!(vision.contains("pub const MAX_BYTES: usize = 32 << 20;"));
    }

    #[test]
    fn a_paste_with_text_pastes_the_text_and_a_screenshot_attaches() {
        let png = Image::from_bytes(ImageFormat::Png, vec![0x89, b'P', b'N', b'G']);
        let image = gpui::ClipboardItem::new_image(&png);
        assert!(pasted_image(image.entries()).is_some());
        let both = [
            gpui::ClipboardEntry::String(gpui::ClipboardString::new("words".into())),
            gpui::ClipboardEntry::Image(png),
        ];
        assert!(pasted_image(&both).is_none());
        assert!(pasted_image(gpui::ClipboardItem::new_string("x".into()).entries()).is_none());
        assert!(pasted_image(&[]).is_none());
        // WSLg's empty string beside an image is no text.
        let wslg = [
            gpui::ClipboardEntry::String(gpui::ClipboardString::new(String::new())),
            gpui::ClipboardEntry::Image(Image::from_bytes(ImageFormat::Png, vec![1])),
        ];
        assert!(pasted_image(&wslg).is_some());
    }

    #[test]
    fn a_gif_previews_as_its_first_frame_in_png() {
        let mut gif = Vec::new();
        {
            let mut enc = image::codecs::gif::GifEncoder::new(&mut gif);
            for c in [[255, 0, 0, 255], [0, 0, 255, 255]] {
                let f = image::RgbaImage::from_pixel(8, 4, image::Rgba(c));
                enc.encode_frame(image::Frame::new(f)).unwrap();
            }
        }
        let shown = preview(ImageFormat::Gif, gif).unwrap();
        assert!(matches!(shown.format, ImageFormat::Png));
        let back = image::load_from_memory(&shown.bytes).unwrap().to_rgb8();
        assert_eq!((back.width(), back.height()), (8, 4));
        assert_eq!(back.get_pixel(0, 0).0, [255, 0, 0]);
        let png = preview(ImageFormat::Png, vec![1, 2]).unwrap();
        assert_eq!(png.bytes, vec![1, 2]);
        assert!(preview(ImageFormat::Gif, b"GIF89a".to_vec()).is_err());
    }

    /// A photo is shown from a small copy, which keeps its shape and what is clear in it; a
    /// picture that is small is never made larger.
    #[test]
    fn a_large_picture_previews_small() {
        let encode = |img: &image::DynamicImage, f| {
            let mut b = Vec::new();
            img.write_to(&mut Cursor::new(&mut b), f).unwrap();
            b
        };
        let shown = |format, bytes| {
            let shown = preview(format, bytes).unwrap();
            (shown.format, image::load_from_memory(&shown.bytes).unwrap())
        };
        // Clear on the left, red on the right.
        let photo = image::RgbaImage::from_fn(1600, 1200, |x, _| match x {
            0..800 => image::Rgba([0, 0, 0, 0]),
            _ => image::Rgba([255, 0, 0, 255]),
        });
        let (format, small) = shown(
            ImageFormat::Png,
            encode(&photo.into(), image::ImageFormat::Png),
        );
        assert_eq!(format, ImageFormat::Png);
        assert_eq!((small.width(), small.height()), (640, 480));
        let small = small.to_rgba8();
        assert_eq!(small.get_pixel(10, 10).0[3], 0);
        assert_eq!(small.get_pixel(630, 470).0, [255, 0, 0, 255]);

        let grey = |w, h| image::DynamicImage::from(image::GrayImage::new(w, h));
        for (own, f) in [
            (ImageFormat::Jpeg, image::ImageFormat::Jpeg),
            (ImageFormat::Gif, image::ImageFormat::Gif),
        ] {
            let large = image::DynamicImage::from(grey(1000, 2000).to_rgb8());
            let (_, small) = shown(own, encode(&large, f));
            assert_eq!((small.width(), small.height()), (320, 640));
        }
        let icon = encode(&grey(640, 9), image::ImageFormat::Png);
        assert_eq!(preview(ImageFormat::Png, icon.clone()).unwrap().bytes, icon);
        // The panel keeps a picture's own size, to look at and to cut a part from.
        let wide = encode(&grey(700, 9), image::ImageFormat::Png);
        assert_eq!(whole(ImageFormat::Png, wide.clone()).unwrap().bytes, wide);
    }

    /// A phone stores a photo as its sensor sees it and notes how to turn it: it shows upright,
    /// a small one too.
    #[test]
    fn a_photo_previews_the_way_up_it_was_taken() {
        use image::ImageEncoder;
        // A little-endian EXIF block with one entry: orientation 6, a quarter turn clockwise.
        let exif = [
            &b"II*\0\x08\0\0\0\x01\0"[..],
            &[0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0],
            &[0; 4],
        ]
        .concat();
        for (w, h, up) in [(1600, 800, (320, 640)), (80, 40, (40, 80))] {
            let mut jpeg = Vec::new();
            let mut encoder = image::codecs::jpeg::JpegEncoder::new(&mut jpeg);
            encoder.set_exif_metadata(exif.clone()).unwrap();
            // Dark on the left, which is the top once turned.
            let photo =
                image::GrayImage::from_fn(w, h, |x, _| image::Luma([(x > w / 2) as u8 * 255]));
            encoder.encode_image(&photo).unwrap();
            let shown = preview(ImageFormat::Jpeg, jpeg).unwrap();
            let shown = image::load_from_memory(&shown.bytes).unwrap().to_luma8();
            assert_eq!(shown.dimensions(), up);
            assert!(shown.get_pixel(up.0 / 2, 5).0[0] < 60);
            assert!(shown.get_pixel(up.0 / 2, up.1 - 5).0[0] > 200);
        }
    }

    #[test]
    fn a_bmp_or_tiff_screenshot_becomes_a_png_and_svg_is_refused() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            3,
            2,
            image::Rgb([200, 10, 10]),
        ));
        for f in [image::ImageFormat::Bmp, image::ImageFormat::Tiff] {
            let mut b = Vec::new();
            img.write_to(&mut Cursor::new(&mut b), f).unwrap();
            let (png, format) = readable(b).unwrap();
            assert_eq!(
                (sniff(&png), format),
                (Some(ImageFormat::Png), ImageFormat::Png)
            );
            let back = image::load_from_memory(&png).unwrap().to_rgb8();
            assert_eq!(
                (back.width(), back.height(), back.get_pixel(1, 1).0),
                (3, 2, [200, 10, 10])
            );
        }
        let png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2];
        assert_eq!(readable(png.clone()).unwrap(), (png, ImageFormat::Png));
        assert_eq!(readable(b"<svg xmlns=\"x\"/>".to_vec()).unwrap_err(), TYPES);
    }

    #[test]
    fn image_files_go_by_their_names() {
        assert!(image_path(Path::new("/a/Shot.PNG")));
        assert!(image_path(Path::new("c.jpeg")));
        assert!(image_path(Path::new("scan.tiff")));
        assert!(!image_path(Path::new("paper.pdf")));
        // A phone's photo is an image larch cannot read: refused in words, not attached.
        for photo in ["IMG_1.HEIC", "b.heif", "c.avif"] {
            assert!(image_path(Path::new(photo)), "{photo}");
        }
        for brand in [b"heic", b"mif1", b"avif"] {
            let head = [&[0, 0, 0, 24][..], b"ftyp", brand, &[0; 12]].concat();
            assert_eq!(readable(head).unwrap_err(), TYPES);
        }
        assert!(!image_path(Path::new("folder")));
    }

    /// The window over a real core with no model, as if it read images, and a folder of its own.
    fn window<'a>(
        cx: &'a mut gpui::TestAppContext,
        name: &str,
    ) -> (
        gpui::Entity<Ecl>,
        std::path::PathBuf,
        &'a mut gpui::VisualTestContext,
    ) {
        let dir = std::env::temp_dir().join(format!("larch-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let device = larch_app::default_device().unwrap();
        let core = larch_app::App::new(dir.join("data"), device, |_| {}).unwrap();
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            (s.core, s.data) = (Some(Arc::new(core)), dir.join("data"));
            s.st.vision = true;
        });
        (app, dir, cx)
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut png = Vec::new();
        image::DynamicImage::from(image::GrayImage::new(w, h))
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    /// A message waits for a picture still being read for it; a read that fails, or a picture
    /// taken off, lets it go.
    #[gpui::test]
    fn a_message_waits_for_its_picture(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = window(cx, "wait");
        let photo = png(700, 9);
        let bytes = photo.clone();
        let typed = |s: &Ecl, cx: &gpui::App| s.composer.read(cx).text.clone();
        app.update_in(cx, |s, w, cx| {
            s.composer
                .update(cx, |i, cx| i.set_text("what is this?", cx));
            s.add_image(move || Ok(bytes), cx);
            assert_eq!(s.reading.len(), 1);
            s.toast = None;
            s.send(w, cx);
            // Held: nothing left the composer, and the user is told.
            assert_eq!(typed(s, cx), "what is this?");
            assert!((s.toast.as_ref()).is_some_and(|t| t.text.starts_with("Still reading")));
        });
        cx.run_until_parked();
        app.update_in(cx, |s, w, cx| {
            assert!(s.reading.is_empty() && s.chips.len() == 1);
            // The core has the file's own bytes; the chip shows a small copy of them.
            assert_eq!(s.chips[0].reference, larch_fetch::sha256_bytes(&photo));
            assert_ne!(s.chips[0].image.bytes, photo);
            s.send(w, cx);
            assert!(s.chips[0].sending);
            assert_eq!(typed(s, cx), "");
        });
        cx.run_until_parked();

        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            s.composer.update(cx, |i, cx| i.set_text("and this?", cx));
            s.add_image(|| Err("Cannot read it".into()), cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, w, cx| {
            assert!(s.reading.is_empty() && s.chips.is_empty());
            assert_eq!(s.toast.as_ref().map(|t| &*t.text), Some("Cannot read it"));
            s.send(w, cx);
            assert_eq!(typed(s, cx), "");
        });
        cx.run_until_parked();

        // Left behind with its chat, a picture joins no other message.
        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            s.chips.clear();
            s.add_image(|| Ok(png(8, 8)), cx);
            s.new_chat(w, cx);
            assert!(s.reading.is_empty());
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| assert!(s.chips.is_empty()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Pictures dropped together join in the order they were dropped, whichever is read first,
    /// and files that are no pictures are said to be left out.
    #[gpui::test(iterations = 10)]
    fn dropped_pictures_keep_their_order(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = window(cx, "drop");
        let paths: Vec<_> = (1..=5).map(|n| dir.join(format!("{n}.png"))).collect();
        for (n, p) in paths.iter().enumerate() {
            std::fs::write(p, png(n as u32 + 1, 1)).unwrap();
        }
        let dropped = [paths.clone(), vec![dir.join("notes.txt")]].concat();
        app.update_in(cx, |s, _, cx| {
            s.drop_files(&dropped, cx);
            let toast = s.toast.as_ref().map(|t| t.text.clone()).unwrap_or_default();
            assert!(toast.starts_with("Only the images were added."), "{toast}");
        });
        cx.run_until_parked();
        let want: Vec<String> = (1..=5)
            .map(|n| larch_fetch::sha256_bytes(&png(n, 1)))
            .collect();
        app.update_in(cx, |s, _, _| {
            let got: Vec<String> = s.chips.iter().map(|c| c.reference.clone()).collect();
            assert_eq!(got, want);
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// One file that cannot be attached does not hide those that were: the chat's agent may read
    /// them, so each has its chip.
    #[gpui::test]
    fn files_attached_beside_one_that_fails_are_shown(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = window(cx, "attach");
        for name in ["a.txt", "c.txt"] {
            std::fs::write(dir.join(name), "words").unwrap();
        }
        let at = |name: &str| dir.join(name).display().to_string();
        let chat = app.update_in(cx, |s, _, cx| {
            let chat = s.core.as_ref().unwrap().new_chat(None).unwrap();
            s.open_chat(chat.clone(), cx);
            chat
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, cx| {
            s.attach_files(
                chat.clone(),
                vec![at("a.txt"), at("gone.txt"), at("c.txt")],
                cx,
            )
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            let shown = &s.threads[&chat].files;
            assert_eq!(*shown, s.core.as_ref().unwrap().attachments(&chat).unwrap());
            assert_eq!(shown.len(), 2);
            assert!(
                s.toast
                    .as_ref()
                    .is_some_and(|t| t.text.contains("gone.txt"))
            );
        });
        std::fs::remove_dir_all(dir).unwrap();
    }
}
