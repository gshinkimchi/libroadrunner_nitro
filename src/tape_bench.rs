//! The same tape interpreted and compiled (Cranelift), on real models: the answers must agree to the last bit. Also a
//! benchmark of the two; each is timed for RRN_BENCH_MS (default 5, enough for the check), so to measure:
//!
//!     RRN_BENCH_MS=300 cargo test --release --lib tape_bench -- --nocapture --test-threads=1
//!
//! For each model, the solvers' main tape (all reaction rates and every nonzero Jacobian entry) is evaluated
//! by the interpreter and by the compiled code from identical registers, and the compile time is measured.
//! Models: tests/models/sosbench (committed) and, when downloaded, a spread of sizes from tests/models/biomodels.

use crate::jit::compile;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

/// Evaluations per second of `f`, timed over at least `min` after a warm-up.
fn rate(mut f: impl FnMut(), min: Duration) -> f64 {
    for _ in 0..1000 { f(); }
    let (mut n, t0) = (0u64, Instant::now());
    loop {
        for _ in 0..1000 { f(); }
        n += 1000;
        let dt = t0.elapsed();
        if dt >= min { return n as f64 / dt.as_secs_f64(); }
    }
}

fn models() -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("models");
    let mut out = vec![];
    if let Ok(dirs) = std::fs::read_dir(root.join("sosbench")) {
        let mut dirs: Vec<_> = dirs.flatten().map(|d| d.path()).collect();
        dirs.sort();
        for d in dirs {
            if let Some(f) = std::fs::read_dir(&d).ok().and_then(|it| it.flatten().map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "xml")).max()) {
                out.push((format!("sosbench/{}", d.file_name().unwrap().to_string_lossy()), std::fs::read_to_string(f).unwrap()));
            }
        }
    }
    // a spread of sizes from the curated BioModels, when they have been downloaded
    if let Ok(files) = std::fs::read_dir(root.join("biomodels")) {
        let mut files: Vec<_> = files.flatten().map(|e| (e.metadata().map(|m| m.len()).unwrap_or(0), e.path())).collect();
        files.sort();
        let n = files.len();
        for k in 0..12 {
            if n == 0 { break; }
            let (_, p) = &files[(n - 1) * k / 11];
            out.push((p.file_stem().unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(p).unwrap()));
        }
    }
    out
}

#[test]
fn tape_bench() {
    let min = Duration::from_millis(std::env::var("RRN_BENCH_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(5));
    println!("\n{:<28} {:>7} {:>11} {:>11} {:>8} {:>11} {:>11}", "model", "instr", "interp ns", "native ns",
             "speedup", "compile ms", "break-even");
    let mut speedups = vec![];
    for (name, sbml) in models() {
        let Ok((m, _)) = crate::sbml::from_sbml(&sbml) else { continue };
        let t = m.full_tape();
        if t.ins.is_empty() { continue; }
        // registers: the tape's constants plus a state and parameters of order one, then the parameter-only part
        let mut regs = t.regs();
        for r in regs.iter_mut().take(t.ns + t.np) { *r = 0.75; }
        t.prep(&mut regs);
        let mut a = regs.clone();
        let interp = rate(|| t.interpret(black_box(&mut a)), min);
        let c0 = Instant::now();
        let Some(j) = compile(&t.ins, &t.outs, t.nregs) else { println!("{name:<28} (did not compile)"); continue };
        let compile_s = c0.elapsed().as_secs_f64();
        let mut b = regs.clone();
        let native = rate(|| unsafe { (j.f)(black_box(b.as_mut_ptr())) }, min);
        // the same answers from both (as the engine requires)
        let (mut x, mut y) = (regs.clone(), regs.clone());
        t.interpret(&mut x);
        unsafe { (j.f)(y.as_mut_ptr()) };
        let same = t.outs.iter().all(|&o| x[o as usize].to_bits() == y[o as usize].to_bits()
            || (x[o as usize].is_nan() && y[o as usize].is_nan()));
        let (ti, tn) = (1e9 / interp, 1e9 / native);
        // evaluations after which compiling has paid for itself
        let even = if ti > tn { format!("{:.0}", compile_s * 1e9 / (ti - tn)) } else { "never".into() };
        speedups.push(ti / tn);
        println!("{:<28} {:>7} {:>11.0} {:>11.0} {:>7.1}x {:>11.2} {:>11}", name, t.ins.len(), ti, tn, ti / tn,
                 compile_s * 1e3, even);
        assert!(same, "{name}: compiled and interpreted results differ");
    }
    assert!(!speedups.is_empty(), "no model ran");
    speedups.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !speedups.is_empty() {
        println!("\ncompiled vs interpreted: median {:.1}x, range {:.1}x - {:.1}x over {} tapes", speedups[speedups.len() / 2],
                 speedups[0], speedups[speedups.len() - 1], speedups.len());
    }
}

/// Item 5 of the parameter-estimation spec, stage 2: are any tapes longer than the native-code limit
/// (jit::MAX_JIT_INS), so that they run interpreted? None of the models here may be. The sizes, printed:
///
///     RRN_TAPE_DIRS="tests/models/biomodels;tests/models/bigmodel" cargo test --release --lib tape_sizes -- --nocapture
///
/// For every .xml / .ant model under the folders (';'-separated, searched recursively): the instructions of the
/// rates tape, the full tape (rates and Jacobian), the aux tape (rules, outputs), and for fitting with every
/// parameter estimated, the sensitivity derivative tape and the switch tape.
#[test]
fn tape_sizes() {
    use crate::jit::MAX_JIT_INS;
    fn files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { files(&p, out); }
            else if matches!(p.extension().and_then(|x| x.to_str()), Some("xml" | "ant")) { out.push(p); }
        }
    }
    let dirs = std::env::var("RRN_TAPE_DIRS").unwrap_or_else(|_| "tests/models/biomodels;tests/models/bigmodel".into());
    let mut paths = vec![];
    for d in dirs.split(';').filter(|d| !d.is_empty()) { files(Path::new(d), &mut paths); }
    paths.sort();
    let names = ["rates", "full", "aux", "sens", "switch"];
    let (mut loaded, mut failed) = (0, 0);
    let mut over = vec![0usize; 5];
    let mut biggest: Vec<(usize, String)> = vec![(0, String::new()); 5];
    let mut rows = vec![];
    for p in &paths {
        let Ok(text) = std::fs::read_to_string(p) else { continue };
        let sbml = if p.extension().and_then(|x| x.to_str()) == Some("ant") {
            antimony::sbml::write_sbml(&antimony::parse(&text).document)
        } else if text.contains("<sbml") { text } else { continue };
        let m = match crate::sbml::from_sbml(&sbml) { Ok((m, _)) => m, Err(_) => { failed += 1; continue } };
        loaded += 1;
        let ks: Vec<usize> = (0..m.pnames.len()).collect();
        let st = crate::sens::sens_setup(&m, &ks);
        let n = [m.rates_tape().ins.len(), m.full_tape().ins.len(), m.aux_tape().ins.len(), st.tape.ins.len(), st.sw.ins.len()];
        let name = p.display().to_string();
        for k in 0..5 {
            if n[k] > MAX_JIT_INS { over[k] += 1; }
            if n[k] > biggest[k].0 { biggest[k] = (n[k], name.clone()); }
        }
        rows.push((n[1], name, m.nx, m.nv, m.pnames.len(), n));
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    println!("{loaded} models loaded, {failed} not loaded; limit {MAX_JIT_INS} instructions");
    println!("largest by full tape (states, rates, parameters; instructions rates / full / aux / sens / switch):");
    for (_, name, nx, nv, np, n) in rows.iter().take(15) {
        println!("  {name}: {nx} x {nv}, {np} p; {} / {} / {} / {} / {}", n[0], n[1], n[2], n[3], n[4]);
    }
    for k in 0..5 {
        println!("{:7}: {} over the limit; largest {} ({})", names[k], over[k], biggest[k].0, biggest[k].1);
    }
    assert!(loaded > 0, "no model loaded");
    assert_eq!(over, [0; 5], "tapes over the limit");
}
