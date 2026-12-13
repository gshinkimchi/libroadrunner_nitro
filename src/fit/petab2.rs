//! PEtab v2 import (spec: stage 4, item 3) into the same `ProblemDef` as v1: the YAML file, the parameter,
//! experiment, condition, observable, measurement and mapping tables, and the SBML model.
//!
//! Mapped onto the v1 machinery:
//! - an experiment becomes a simulation condition, with a pre-equilibration condition for a `-inf` period. Periods
//!   continue each other, so the parameters a pre-equilibration period sets stay set in the main period (unlike
//!   v1, where the simulation condition starts from the model's values); its species carry over in the state.
//!   A period after the first becomes a model event at its start time, gated to its experiment
//!   (`add_period_events`). An experiment's first period may start at any time (ProblemDef.start_times); an
//!   experiment of only a pre-equilibration period continues from it at time 0, changing nothing;
//! - long-format conditions, whose values may be formulas over parameter-table ids;
//! - noiseDistribution log-normal and log-laplace: normal and Laplace noise on the natural log;
//! - declared placeholders, renamed to v1's `observableParameter{n}_{id}` / `noiseParameter{n}_{id}`; a noise formula
//!   using its own observable id gets the observable's formula;
//! - the mapping table: aliases resolved in every id and formula;
//! - priors (priorDistribution), truncated to the bounds; once any prior is given, estimated parameters without one
//!   get a uniform prior on their bounds; parameters are estimated on their linear values (v2 has no
//!   parameterScale).
//! Refused: more than one model, a model that is not SBML, extensions marked required.
use super::petab::{num, placeholder_values, Table};
use super::problem::{Measurement, Noise, ObservableDef, ParamDef, Prior, PriorKind, ProblemDef, Scale, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Replace every identifier of `src` found in `map` (numbers and their exponents are left alone).
pub(crate) fn rename_ids(src: &str, map: &HashMap<String, String>) -> String {
    if map.is_empty() { return src.to_string(); }
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            // a number: digits, point, exponent
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') { i += 1; }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') { j += 1; }
                if j < b.len() && b[j].is_ascii_digit() { i = j; while i < b.len() && b[i].is_ascii_digit() { i += 1; } }
            }
            out.push_str(&src[s..i]);
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let id = &src[s..i];
            out.push_str(map.get(id).map_or(id, |x| x.as_str()));
        } else {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// The model parameter numbering experiments with periods after the first (set by each one's condition; 0 in
/// pre-equilibration and elsewhere, where no period event fires).
pub const EXPERIMENT_PAR: &str = "__petab_experiment";

/// Periods after the first as SBML events: for (experiment j, start time t, changes), an event triggered by
/// time >= t and __petab_experiment == j assigns every target its value, all evaluated before any is assigned
/// (as PEtab v2 applies a period's conditions), before any model event due at the same time. The SBML import
/// gives these events PEtab's semantics for compartment changes (crate::sbml::PETAB_PERIOD). The engine's events then carry the sensitivities. Targets
/// become non-constant; parameter-table ids a value uses that the model lacks are added as model parameters (the
/// parameter table then sets them, as it sets any model parameter).
pub fn add_period_events(sbml: &str, later: &[(usize, f64, Vec<(String, Value)>)], params: &[ParamDef]) -> Result<String, String> {
    use sbml_io::{Math, Number, Op, Symbol};
    let mut doc = sbml_io::read(sbml).map_err(|e| format!("SBML: {}", e.first().map_or(String::new(), |d| format!("{d:?}"))))?.document;
    let m = doc.model.as_mut().ok_or("SBML: no model")?;
    let num = |x: f64| Math::Number { value: Number::Real(x), units: None };
    let math_of = |v: &Value| -> Result<Math, String> {
        Ok(match v {
            Value::Num(x) => num(*x),
            Value::Par(id) => Math::Ident(id.clone()),
            Value::Expr(s) => {
                let (e, d) = antimony::expr::parse_expression(s);
                match e { Some(e) if !d.has_errors() => antimony::sbml::to_math(&e), _ => return Err(format!("condition value '{s}': not a formula")) }
            }
        })
    };
    // ids the model knows; parameter-table ids used by a value and unknown to the model become parameters
    let mut known: HashSet<String> = m.parameters.iter().map(|p| p.id.clone())
        .chain(m.species.iter().map(|s| s.id.clone())).chain(m.compartments.iter().map(|c| c.id.clone()))
        .chain(m.reactions.iter().map(|r| r.id.clone())).chain(m.function_definitions.iter().map(|f| f.id.clone())).collect();
    let add_par = |m: &mut sbml_io::Model, known: &mut HashSet<String>, id: &str, value: f64| {
        if known.insert(id.to_string()) {
            m.parameters.push(sbml_io::Parameter { id: id.to_string(), value: Some(value), constant: Some(true), ..Default::default() });
        }
    };
    add_par(m, &mut known, EXPERIMENT_PAR, 0.0);
    for (_, _, ch) in later {
        for (_, v) in ch {
            let ids: Vec<String> = match v {
                Value::Num(_) => vec![],
                Value::Par(id) => vec![id.clone()],
                Value::Expr(s) => { let mut ids = vec![]; collect_ids(s, &mut ids); ids }
            };
            for id in ids {
                if let Some(p) = params.iter().find(|p| p.id == id) { add_par(m, &mut known, &id, if p.nominal.is_nan() { 0.0 } else { p.nominal }); }
            }
        }
    }
    for (k, (j, t, ch)) in later.iter().enumerate() {
        // targets change: no longer constant
        for (tg, _) in ch {
            if !known.contains(tg) { return Err(format!("period at time {t}: target '{tg}' is not in the model")); }
            if let Some(p) = m.parameters.iter_mut().find(|p| &p.id == tg) { p.constant = Some(false); }
            if let Some(s) = m.species.iter_mut().find(|s| &s.id == tg) { s.constant = Some(false); }
            if let Some(c) = m.compartments.iter_mut().find(|c| &c.id == tg) { c.constant = Some(false); }
        }
        let time = Math::Symbol(Symbol { url: Symbol::TIME.into(), name: "time".into() });
        let trig = Math::Apply(Op::And, vec![
            Math::Apply(Op::Geq, vec![time, num(*t)]),
            Math::Apply(Op::Eq, vec![Math::Ident(EXPERIMENT_PAR.into()), num(*j as f64)]),
        ]);
        let assignments = ch.iter().map(|(tg, v)| Ok(sbml_io::EventAssignment { variable: tg.clone(), math: Some(math_of(v)?), ..Default::default() }))
            .collect::<Result<Vec<_>, String>>()?;
        // a period applies before any model event due at the same time (PEtab v2): first in document order and
        // with the highest priority; model events it triggers follow it
        m.events.insert(k, sbml_io::Event {
            id: Some(format!("{}{k}", crate::sbml::PETAB_PERIOD)), use_values_from_trigger_time: Some(true),
            trigger: Some(sbml_io::Trigger { initial_value: Some(false), persistent: Some(true), math: Some(trig), ..Default::default() }),
            priority: Some(sbml_io::Priority { math: Some(Math::Constant(sbml_io::Constant::Infinity)), ..Default::default() }),
            assignments, ..Default::default()
        });
    }
    Ok(sbml_io::write(&doc))
}

/// The identifiers of a formula (not numbers), in order of appearance.
fn collect_ids(src: &str, out: &mut Vec<String>) {
    let mut seen: HashSet<String> = HashSet::new();
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || ((b[i] == b'+' || b[i] == b'-') && i > 0 && (b[i - 1] == b'e' || b[i - 1] == b'E'))) { i += 1; }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            if seen.insert(src[s..i].to_string()) { out.push(src[s..i].to_string()); }
        } else {
            i += src[i..].chars().next().unwrap().len_utf8();
        }
    }
}

fn is_id(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(x) if x.is_ascii_alphabetic() || x == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
}

/// Load a PEtab v2 problem: `y` the YAML keys (yaml_values), `dir` the YAML file's folder.
pub(crate) fn load_v2(y: &HashMap<String, Vec<String>>, dir: &Path) -> Result<ProblemDef, String> {
    let list = |k: &str| -> Vec<PathBuf> { y.get(k).map_or(vec![], |v| v.iter().map(|f| dir.join(f)).collect()) };
    let need = |k: &str| -> Result<Vec<PathBuf>, String> {
        let v = list(k);
        if v.is_empty() { Err(format!("PEtab YAML: missing '{k}'")) } else { Ok(v) }
    };
    if y.get("required").is_some_and(|v| v.iter().any(|x| x.eq_ignore_ascii_case("true"))) {
        return Err("PEtab YAML: an extension marked required is not supported".into());
    }
    let loc = y.get("location").cloned().unwrap_or_default();
    if loc.is_empty() { return Err("PEtab YAML: model_files: no model location".into()); }
    if loc.len() > 1 { return Err("PEtab YAML: model_files: more than one model is not supported".into()); }
    if let Some(lang) = y.get("language").and_then(|v| v.first()) {
        if !lang.eq_ignore_ascii_case("sbml") { return Err(format!("PEtab YAML: model language '{lang}': only SBML is supported")); }
    }
    let sbml_path = dir.join(&loc[0]);
    let mut sbml = std::fs::read_to_string(&sbml_path).map_err(|e| format!("SBML {}: {e}", sbml_path.display()))?;
    if crate::sbml::comp::is_comp_document(&sbml) {
        sbml = crate::sbml::comp::flatten(&sbml, sbml_path.parent()).map_err(|e| format!("SBML {}: comp flattening: {e}", sbml_path.display()))?;
    }
    let (model, _) = crate::sbml::from_sbml(&sbml).map_err(|e| format!("model: {e}"))?;
    let is_species = |id: &str| model.state_ids.iter().any(|s| s == id);

    // mapping: petab id -> model id
    let mut alias: HashMap<String, String> = HashMap::new();
    for f in list("mapping_files") {
        let t = Table::read(&f, "mapping")?;
        let (pe, me) = (t.need("petabEntityId")?, t.need("modelEntityId")?);
        for row in &t.rows {
            if !row[me].is_empty() && row[me] != row[pe] { alias.insert(row[pe].clone(), row[me].clone()); }
        }
    }
    let al = |s: &str| alias.get(s).cloned().unwrap_or_else(|| s.to_string());

    // parameters
    let mut params = vec![];
    for f in need("parameter_files")? { params.extend(parameters(&Table::read(&f, "parameter")?, &al)?); }
    if params.iter().any(|p| p.estimate && p.prior.is_some()) {
        for p in params.iter_mut().filter(|p| p.estimate && p.prior.is_none()) {
            if !(p.lb.is_finite() && p.ub.is_finite()) {
                return Err(format!("parameter table: '{}' has an infinite bound and no prior while other parameters have priors (PEtab v2 then needs a proper prior)", p.id));
            }
            p.prior = Some(Prior::new(PriorKind::Uniform, p.lb, p.ub)?);
        }
    }

    // conditions: id -> [(target, value)]
    let mut conds: HashMap<String, Vec<(String, Value)>> = HashMap::new();
    for f in list("condition_files") {
        let t = Table::read(&f, "condition")?;
        let (ci, ti, vi) = (t.need("conditionId")?, t.need("targetId")?, t.need("targetValue")?);
        for (r, row) in t.rows.iter().enumerate() {
            let v = row[vi].trim();
            let val = match v.parse::<f64>() {
                Ok(x) => Value::Num(x),
                Err(_) if v.is_empty() => return Err(format!("{}: empty", t.at(r, "targetValue"))),
                Err(_) if is_id(v) => Value::Par(al(v)),
                Err(_) => Value::Expr(rename_ids(v, &alias)),
            };
            conds.entry(row[ci].clone()).or_default().push((al(&row[ti]), val));
        }
    }

    // experiments -> (simulation condition id, pre-equilibration condition id)
    let mut defs: Vec<(String, Vec<(String, Value)>)> = vec![];
    let mut exps: HashMap<String, (String, String)> = HashMap::new();
    let mut periods: HashMap<String, Vec<(f64, String, usize)>> = HashMap::new();
    for f in list("experiment_files") {
        let t = Table::read(&f, "experiment")?;
        let (ei, tmi, ci) = (t.need("experimentId")?, t.need("time")?, t.need("conditionId")?);
        for (r, row) in t.rows.iter().enumerate() {
            let tm = num(&row[tmi], || t.at(r, "time"))?;
            if tm.is_nan() { return Err(format!("{}: empty", t.at(r, "time"))); }
            periods.entry(row[ei].clone()).or_default().push((tm, row[ci].clone(), r));
        }
    }
    let merge = |rows: &[&(f64, String, usize)], what: &str| -> Result<Vec<(String, Value)>, String> {
        let mut e: Vec<(String, Value)> = vec![];
        for (_, c, _) in rows {
            if c.is_empty() { continue; }
            let entries = conds.get(c).ok_or(format!("{what}: condition '{c}' is not in the condition table"))?;
            for (tg, v) in entries {
                if e.iter().any(|(x, _)| x == tg) { return Err(format!("{what}: two conditions set '{tg}' at the same time")); }
                e.push((tg.clone(), v.clone()));
            }
        }
        Ok(e)
    };
    let mut names: Vec<&String> = periods.keys().collect();
    names.sort();
    // periods after the first: (experiment number, start time, changes), made model events below
    let mut later: Vec<(usize, f64, Vec<(String, Value)>)> = vec![];
    // experiments whose first period starts at a time other than 0
    let mut start_times: Vec<(String, f64)> = vec![];
    for (j, name) in names.into_iter().enumerate() {
        let rows = &periods[name];
        let what = format!("experiment '{name}'");
        let mut times: Vec<f64> = rows.iter().map(|r| r.0).collect();
        times.sort_by(|a, b| a.total_cmp(b));
        times.dedup();
        let at = |tm: f64| -> Vec<&(f64, String, usize)> { rows.iter().filter(|r| r.0 == tm).collect() };
        let (pre, main_t, rest) = match times[..] {
            // only a pre-equilibration: the simulation continues from it at time 0, changing nothing
            [f64::NEG_INFINITY] => (Some(merge(&at(f64::NEG_INFINITY), &what)?), 0.0, &[][..]),
            [f64::NEG_INFINITY, t0, ref rest @ ..] => (Some(merge(&at(f64::NEG_INFINITY), &what)?), t0, rest),
            [t0, ref rest @ ..] => (None, t0, rest),
            [] => continue,
        };
        if main_t != 0.0 { start_times.push((name.clone(), main_t)); }
        let mut main = if at(main_t).is_empty() { vec![] } else { merge(&at(main_t), &what)? };
        if !rest.is_empty() {
            // its later periods fire only in this experiment: events gated by __petab_experiment = j + 1
            for &tk in rest {
                let ch = merge(&at(tk), &what)?;
                if !ch.is_empty() { later.push((j + 1, tk, ch)); }
            }
            main.push((EXPERIMENT_PAR.into(), Value::Num((j + 1) as f64)));
        }
        let mut pre_id = String::new();
        if let Some(pe) = pre {
            // what the pre-equilibration period set stays set, except species (carried in the state)
            for (tg, v) in &pe {
                if !is_species(tg) && !main.iter().any(|(x, _)| x == tg) { main.push((tg.clone(), v.clone())); }
            }
            pre_id = format!("{name}__preequilibration");
            defs.push((pre_id.clone(), pe));
        }
        defs.push((name.clone(), main));
        exps.insert(name.clone(), (name.clone(), pre_id));
    }

    if !later.is_empty() { sbml = add_period_events(&sbml, &later, &params)?; }

    // observables
    let mut observables = vec![];
    for f in need("observable_files")? { observables.extend(observables_of(&Table::read(&f, "observable")?, &alias)?); }

    // measurements
    let mut measurements = vec![];
    let mut default_used = false;
    for f in need("measurement_files")? {
        let t = Table::read(&f, "measurement")?;
        let (o, e, tm, v) = (t.need("observableId")?, t.need("experimentId")?, t.need("time")?, t.need("measurement")?);
        let (op, np, mi) = (t.col("observableParameters"), t.col("noiseParameters"), t.col("modelId"));
        for (r, row) in t.rows.iter().enumerate() {
            if let Some(k) = mi { if !row[k].is_empty() && loc.len() == 1 && !y.contains_key(&row[k]) {
                return Err(format!("{}: model '{}' is not in model_files", t.at(r, "modelId"), row[k]));
            } }
            let time = num(&row[tm], || t.at(r, "time"))?;
            if time.is_nan() || time == f64::NEG_INFINITY { return Err(format!("{}: time {time} (a number, or inf)", t.at(r, "time"))); }
            let (cond, pre) = if row[e].is_empty() {
                default_used = true;
                ("__petab_default".to_string(), String::new())
            } else {
                exps.get(&row[e]).cloned().ok_or(format!("{}: experiment '{}' is not in the experiment table", t.at(r, "experimentId"), row[e]))?
            };
            let ph = |k: Option<usize>| -> Vec<Value> {
                k.map_or(vec![], |k| placeholder_values(&row[k]).into_iter().map(|v| match v { Value::Par(p) => Value::Par(al(&p)), x => x }).collect())
            };
            measurements.push(Measurement {
                observable: row[o].clone(), condition: cond, preeq_condition: pre, time,
                value: num(&row[v], || t.at(r, "measurement"))?,
                observable_parameters: ph(op), noise_parameters: ph(np),
            });
        }
    }
    if default_used { defs.push(("__petab_default".into(), vec![])); }
    let used: HashSet<&str> = measurements.iter().flat_map(|m| [m.condition.as_str(), m.preeq_condition.as_str()]).collect();
    let conditions = defs.into_iter().filter(|(id, _)| used.contains(id.as_str())).collect();
    Ok(ProblemDef { sbml, params, conditions, observables, measurements, start_times })
}

fn parameters(t: &Table, al: &dyn Fn(&str) -> String) -> Result<Vec<ParamDef>, String> {
    let (id, est) = (t.need("parameterId")?, t.need("estimate")?);
    let (lb, ub, nom, pd, pp) = (t.col("lowerBound"), t.col("upperBound"), t.col("nominalValue"), t.col("priorDistribution"), t.col("priorParameters"));
    let mut out = vec![];
    for (r, row) in t.rows.iter().enumerate() {
        let get = |k: Option<usize>| k.map_or("", |k| row[k].as_str());
        let estimate = match row[est].as_str() { "true" => true, "false" => false, v => return Err(format!("{}: '{v}' (true or false)", t.at(r, "estimate"))) };
        let (l, u) = (num(get(lb), || t.at(r, "lowerBound"))?, num(get(ub), || t.at(r, "upperBound"))?);
        let nominal = num(get(nom), || t.at(r, "nominalValue"))?;
        if row[id].is_empty() { return Err(format!("{}: empty", t.at(r, "parameterId"))); }
        if estimate && (l.is_nan() || u.is_nan()) { return Err(format!("{}: an estimated parameter needs both bounds", t.at(r, "lowerBound"))); }
        if !estimate && nominal.is_nan() { return Err(format!("{}: a fixed parameter needs a nominal value", t.at(r, "nominalValue"))); }
        // priors on fixed parameters are ignored (v2 errata E2)
        let prior = if estimate { Prior::parse_v2(get(pd), get(pp), l, u).map_err(|e| format!("{}: {e}", t.at(r, "priorDistribution")))? } else { None };
        out.push(ParamDef { id: al(&row[id]), scale: Scale::Lin, lb: l, ub: u, nominal, estimate, prior });
    }
    Ok(out)
}

fn observables_of(t: &Table, alias: &HashMap<String, String>) -> Result<Vec<ObservableDef>, String> {
    let (id, f, nf) = (t.need("observableId")?, t.need("observableFormula")?, t.need("noiseFormula")?);
    let (nd, op, npc) = (t.col("noiseDistribution"), t.col("observablePlaceholders"), t.col("noisePlaceholders"));
    let mut out = vec![];
    for (r, row) in t.rows.iter().enumerate() {
        let get = |k: Option<usize>| k.map_or("", |k| row[k].trim());
        let oid = row[id].clone();
        if row[nf].is_empty() { return Err(format!("{}: empty", t.at(r, "noiseFormula"))); }
        // placeholders -> v1 names, then aliases
        let mut map = alias.clone();
        for (kind, cell) in [("observableParameter", get(op)), ("noiseParameter", get(npc))] {
            for (n, ph) in cell.split(';').map(str::trim).filter(|s| !s.is_empty()).enumerate() {
                map.insert(ph.to_string(), format!("{kind}{}_{oid}", n + 1));
            }
        }
        let formula = rename_ids(&row[f], &map);
        // the noise formula may use its own observable: its formula
        map.insert(oid.clone(), format!("({formula})"));
        let noise_formula = rename_ids(&row[nf], &map);
        let (noise, transform) = match get(nd) {
            "" | "normal" => (Noise::Normal, Scale::Lin),
            "laplace" => (Noise::Laplace, Scale::Lin),
            "log-normal" => (Noise::Normal, Scale::Log),
            "log-laplace" => (Noise::Laplace, Scale::Log),
            d => return Err(format!("{}: '{d}' (normal, laplace, log-normal, log-laplace)", t.at(r, "noiseDistribution"))),
        };
        out.push(ObservableDef { id: oid, formula, noise_formula, noise, transform });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, files: &[(&str, &str)]) {
        let ant = "model decay
            compartment C = 1
            species S1 in C, S2 in C
            J1: S1 -> S2; k1*S1
            J2: S2 -> ; k2*S2
            S1 = 10; S2 = 0
            k1 = 0.5; k2 = 0.2
        end";
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.xml"), antimony::sbml::write_sbml(&antimony::parse(ant).document)).unwrap();
        for (f, s) in files { std::fs::write(dir.join(f), s).unwrap(); }
    }

    const YAML: &str = "format_version: 2.0.0\nparameter_files: [parameters.tsv]\nmodel_files:\n  m:\n    location: model.xml\n    language: sbml\n\
        condition_files: [conditions.tsv]\nexperiment_files: [experiments.tsv]\nmapping_files: [mapping.tsv]\nobservable_files: [observables.tsv]\n\
        measurement_files: [measurements.tsv]\n";

    #[test]
    fn v2_tables_map_onto_the_problem() {
        use crate::fit::Problem;
        let dir = std::env::temp_dir().join(format!("rrn_petab2_{}", std::process::id()));
        let tables = [
            ("problem.yaml", YAML),
            ("mapping.tsv", "petabEntityId\tmodelEntityId\nrate1\tk1\nannotation_only\t\n"),
            ("parameters.tsv", "parameterId\tlowerBound\tupperBound\tnominalValue\testimate\tpriorDistribution\tpriorParameters\n\
                rate1\t0.01\t5\t0.5\ttrue\tnormal\t0.5;0.1\nS1_init\t1\t50\t12\ttrue\t\t\nsc\t0.1\t10\t2\ttrue\t\t\nsdA\t\t\t0.3\tfalse\tnormal\t1;1\n"),
            ("conditions.tsv", "conditionId\ttargetId\ttargetValue\npre\tk2\t0.4\npre\tS2\t1\nmain\tS1\t2 * S1_init\n"),
            ("experiments.tsv", "experimentId\ttime\tconditionId\ne1\t-inf\tpre\ne1\t0\tmain\ne2\t0\tmain\n"),
            ("observables.tsv", "observableId\tobservableFormula\tnoiseFormula\tnoiseDistribution\tobservablePlaceholders\tnoisePlaceholders\n\
                obsA\tS1\tsd\tnormal\t\tsd\nobsB\tscale * S2\t0.1\tlog-normal\tscale\t\nobsC\tS1 + S2\t0.1 * obsC\t\t\t\n"),
            ("measurements.tsv", "observableId\texperimentId\ttime\tmeasurement\tobservableParameters\tnoiseParameters\n\
                obsA\te1\t1\t15\t\tsdA\nobsB\te2\t2\t3\tsc\t\nobsC\t\t3\t9\t\t\nobsA\te2\tinf\t0.1\t\t0.2\n"),
        ];
        write(&dir, &tables);
        let def = crate::fit::petab::load(&dir.join("problem.yaml")).unwrap();
        // the alias is resolved; parameters estimated as given; priors truncated; implicit uniform priors
        let ids: Vec<&str> = def.params.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["k1", "S1_init", "sc", "sdA"]);
        assert!(def.params.iter().all(|p| p.scale == Scale::Lin));
        let pk = def.params[0].prior.unwrap();
        assert!(pk.kind == PriorKind::Normal && pk.ln_z < 0.0 && pk.ln_z > -1e-6, "{pk:?}"); // [0.01, 5] holds nearly all of N(0.5, 0.1)
        assert_eq!(def.params[1].prior.unwrap().kind, PriorKind::Uniform);
        assert!(def.params[3].prior.is_none()); // fixed: its prior is ignored
        // experiments: e1 pre-equilibrated in `pre`, its main condition keeps k2 from `pre` (not S2, a species);
        // e2 alone; measurements without an experiment in a default condition
        let cond = |id: &str| def.conditions.iter().find(|c| c.0 == id).map(|c| c.1.clone());
        let e1 = cond("e1").unwrap();
        assert!(matches!(&e1[0], (t, Value::Expr(f)) if t == "S1" && f == "2 * S1_init"));
        assert!(e1.iter().any(|(t, v)| t == "k2" && matches!(v, Value::Num(x) if *x == 0.4)));
        assert!(!e1.iter().any(|(t, _)| t == "S2"));
        assert_eq!(cond("e1__preequilibration").unwrap().len(), 2);
        assert!(cond("__petab_default").unwrap().is_empty());
        assert_eq!((def.measurements[0].condition.as_str(), def.measurements[0].preeq_condition.as_str()), ("e1", "e1__preequilibration"));
        // observables: placeholders renamed, log-normal on ln, the own id in a noise formula replaced by the formula
        let o = |id: &str| def.observables.iter().find(|x| x.id == id).unwrap().clone();
        assert_eq!(o("obsA").noise_formula, "noiseParameter1_obsA");
        assert_eq!(o("obsB").formula, "observableParameter1_obsB * S2");
        assert!(o("obsB").transform == Scale::Log && matches!(o("obsB").noise, Noise::Normal));
        assert_eq!(o("obsC").noise_formula, "0.1 * (S1 + S2)");
        // it compiles and evaluates; the formula condition and the persisted parameter act
        let p = Problem::new(def).unwrap();
        let y = p.simulate_measurements(&[0.5, 12.0, 2.0]).unwrap();
        assert!(y[0] > 0.0 && y[0] < 24.0, "S1(1) from S1(0) = 24: {}", y[0]);
        let e = p.evaluate(&[0.5, 12.0, 2.0], true, false).unwrap();
        assert!(e.nllh.is_finite() && e.prior > 0.0);
        // a period after the first: an event at its start, in its experiment only. Its values may use a
        // parameter-table id the model lacks (sc: added to the model) and the state just before (S2)
        let mut per = tables.to_vec();
        per[3] = ("conditions.tsv", "conditionId\ttargetId\ttargetValue\nmain\tS1\t2 * S1_init\nchg\tk2\t0.1 * sc\nchg\tS2\tS2 + 1\n");
        per[4] = ("experiments.tsv", "experimentId\ttime\tconditionId\ne1\t0\tmain\ne1\t1.5\tchg\ne2\t0\tmain\n");
        write(&dir, &per);
        let def = crate::fit::petab::load(&dir.join("problem.yaml")).unwrap();
        assert!(def.sbml.contains("__petab_period_0") && def.sbml.contains("id=\"sc\""), "events and the added parameter");
        let cond = |id: &str| def.conditions.iter().find(|c| c.0 == id).map(|c| c.1.clone()).unwrap();
        assert!(cond("e1").iter().any(|(t, v)| t == EXPERIMENT_PAR && matches!(v, Value::Num(x) if *x == 1.0)));
        assert!(!cond("e2").iter().any(|(t, _)| t == EXPERIMENT_PAR));
        let p = Problem::new(def).unwrap();
        let th = [0.5, 12.0, 2.0];
        let e = p.evaluate(&th, true, false).unwrap();
        for f in 0..3 {
            let h = 1e-6 * th[f];
            let (mut a, mut b) = (th, th);
            a[f] += h;
            b[f] -= h;
            let fd = (p.evaluate(&a, false, false).unwrap().nllh - p.evaluate(&b, false, false).unwrap().nllh) / (2.0 * h);
            assert!((e.grad[f] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "period gradient {f}: {} vs {fd}", e.grad[f]);
        }
        // a start time other than 0: kept with the problem; e1's measurement at time 1 is then before it
        let mut bad = tables.to_vec();
        bad[4] = ("experiments.tsv", "experimentId\ttime\tconditionId\ne1\t3\tmain\ne2\t0\tmain\n");
        write(&dir, &bad);
        let def = crate::fit::petab::load(&dir.join("problem.yaml")).unwrap();
        assert_eq!(def.start_times, vec![("e1".to_string(), 3.0)]);
        assert!(Problem::new(def).err().unwrap().contains("before its condition's start time 3"));
        // refused: a required extension, two models
        let ext = format!("{YAML}extensions:\n  sciml:\n    version: 1.0.0\n    required: true\n");
        write(&dir, &[("problem.yaml", &ext)]);
        assert!(crate::fit::petab::load(&dir.join("problem.yaml")).err().unwrap().contains("extension"));
        let two = YAML.replace("    language: sbml\n", "    language: sbml\n  m2:\n    location: model.xml\n    language: sbml\n");
        write(&dir, &[("problem.yaml", &two)]);
        assert!(crate::fit::petab::load(&dir.join("problem.yaml")).err().unwrap().contains("more than one model"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_ids_keeps_numbers() {
        let m: HashMap<String, String> = [("a".into(), "x".into()), ("e5".into(), "bad".into()), ("k".into(), "k_1".into())].into_iter().collect();
        assert_eq!(rename_ids("2*a + 1e5*k - a_b + .5e-3/a", &m), "2*x + 1e5*k_1 - a_b + .5e-3/x");
    }
}
