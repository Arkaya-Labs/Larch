//! Prints the page text /meta-analysis reads for each PDF (`run::Paper::read`, tables off), one
//! file per PDF, pages split by form feeds; no model. For comparing PDF readers on practice papers.
//!
//! usage: page_text <data_dir> <out_dir> <pdf>...
use std::{path::Path, sync::atomic::AtomicBool};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (data, out) = (Path::new(&a[0]), Path::new(&a[1]));
    std::fs::create_dir_all(out).unwrap();
    let stop = AtomicBool::new(false);
    for pdf in &a[2..] {
        let p = Path::new(pdf);
        let name = p.file_stem().unwrap().to_string_lossy();
        match larch_agent::meta_analysis::run::Paper::read(data, p, 0, "", false, &stop) {
            Ok(paper) => std::fs::write(out.join(format!("{name}.txt")), &paper.doc.text).unwrap(),
            Err(e) => eprintln!("{name}: {e}"),
        }
    }
}
