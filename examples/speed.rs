//! Speed and bit-identity check of the engine over a set of models, in Rust alone:
//!
//!     cargo run --release --example speed -- out.tsv tests/models/biomodels     # before a change
//!     cargo run --release --example speed -- new.tsv tests/models/biomodels     # after it
//!     cargo run --release --example speed -- --compare out.tsv new.tsv
//!     cargo run --release --example speed -- --only load out.tsv model.xml      # one operation (for a profiler)
//!
//! Every SBML (.xml) or Antimony (.ant) file named, or found under a folder named, is loaded, simulated (0 to 100,
//! 101 points, default settings), and its Jacobian, steady state and control coefficients are computed. One line per
//! model and operation: the shortest of a few runs in microseconds, and a hash of the result's exact bits (or of the
//! error message). The comparison lists every operation whose bits changed and the time ratio per operation: a
//! change that only makes the engine faster shows no changed line.
use roadrunner_nitro::rr::RoadRunner;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn hash(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn bits(r: Result<Vec<f64>, String>) -> String {
    match r {
        // every NaN is one NaN: its payload is not part of the result
        Ok(v) => format!("{:016x}", hash(v.iter().flat_map(|x| if x.is_nan() { f64::NAN } else { *x }.to_bits().to_le_bytes()))),
        Err(e) => format!("err:{:016x}", hash(e.bytes())),
    }
}

/// Shortest time of `f` in microseconds, over at least 3 runs and up to 30 while they total under 60 ms (a run
/// over 1 s is not repeated).
fn best(mut f: impl FnMut() -> Result<Vec<f64>, String>) -> (f64, String) {
    let (mut min, mut total, mut out) = (f64::INFINITY, 0.0, String::new());
    for k in 0..30 {
        let t = Instant::now();
        let r = f();
        let dt = t.elapsed().as_secs_f64() * 1e6;
        let h = bits(r);
        assert!(k == 0 || h == out, "a repeated run gave other bits");
        out = h;
        min = min.min(dt);
        total += dt;
        if (k >= 2 && total > 6e4) || total > 1e6 { break; }
    }
    (min, out)
}

fn model(path: &Path, only: Option<&str>) -> Vec<(&'static str, f64, String)> {
    let mut text = std::fs::read_to_string(path).unwrap();
    if path.extension().is_some_and(|e| e == "ant") { text = antimony::sbml::write_sbml(&antimony::parse(&text).document); }
    let load = || { let mut r = RoadRunner::new(); r.load_sbml(&text, path.parent()).map(|_| r) };
    let mut res = vec![];
    let mut op = |name, f: &mut dyn FnMut() -> Result<Vec<f64>, String>| if only.is_none_or(|o| o == name) {
        let (t, h) = best(f);
        res.push((name, t, h));
    };
    op("load", &mut || load().map(|_| vec![]));
    let Ok(mut r) = load() else { return res };
    // a seed of its own, set before each run: the default seed is the clock's
    let start = |r: &mut RoadRunner| { r.reset_all()?; r.set_seed(1) };
    (r.start, r.end, r.points) = (0.0, 100.0, 101);
    op("simulate", &mut || { start(&mut r)?; r.simulate().map(|m| m.data.clone()) });
    op("jacobian", &mut || { start(&mut r)?; r.full_jacobian().map(|m| m.data) });
    op("steady", &mut || { start(&mut r)?; r.steady_state()?; r.floating_concentrations() });
    op("cc", &mut || { start(&mut r)?; r.cc_matrix(true).map(|m| m.data) });
    res
}

fn files(p: &Path, out: &mut Vec<PathBuf>) {
    if p.is_dir() {
        let mut v: Vec<_> = std::fs::read_dir(p).unwrap().flatten().map(|e| e.path()).collect();
        v.sort();
        for q in v { files(&q, out); }
    } else if p.extension().is_some_and(|e| e == "xml" || e == "ant") { out.push(p.to_path_buf()); }
}

type Table = BTreeMap<(String, String), (f64, String)>;

fn read(p: &str) -> Table {
    std::fs::read_to_string(p).unwrap().lines().map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        ((f[1].to_string(), f[0].to_string()), (f[2].parse().unwrap(), f[3].to_string()))
    }).collect()
}

fn compare(a: &Table, b: &Table) {
    let mut ops: BTreeMap<&str, (usize, usize, f64, f64, f64)> = BTreeMap::new(); // n, changed, total a, total b, sum ln(a / b)
    for (k, (ta, ha)) in a {
        let Some((tb, hb)) = b.get(k) else { println!("missing  {} {}", k.0, k.1); continue };
        let o = ops.entry(&k.0).or_default();
        o.0 += 1;
        if ha != hb { o.1 += 1; println!("changed  {} {}  {ha} -> {hb}", k.0, k.1); }
        o.2 += ta;
        o.3 += tb;
        o.4 += (ta / tb).ln();
    }
    println!("{:<10} {:>6} {:>8} {:>12} {:>12} {:>8} {:>9}", "operation", "models", "changed", "before ms", "after ms", "total x", "geomean x");
    for (k, (n, c, ta, tb, l)) in ops {
        println!("{k:<10} {n:>6} {c:>8} {:>12.1} {:>12.1} {:>8.2} {:>9.2}", ta / 1e3, tb / 1e3, ta / tb, (l / n as f64).exp());
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "--compare" { return compare(&read(&args[1]), &read(&args[2])); }
    let only = (args.first().is_some_and(|a| a == "--only") && args.len() > 1).then(|| args.drain(..2).nth(1).unwrap());
    assert!(args.len() >= 2, "usage: speed [--only operation] out.tsv <models or folders>  |  speed --compare before.tsv after.tsv");
    let mut fs = vec![];
    for a in &args[1..] { files(Path::new(a), &mut fs); }
    let mut out = String::new();
    for f in &fs {
        let id = f.with_extension("");
        for (op, t, h) in model(f, only.as_deref()) { out += &format!("{}\t{op}\t{t:.2}\t{h}\n", id.display()); }
    }
    std::fs::write(&args[0], out).unwrap();
}
