//! What the C face (capi) and the Python face (py.rs, roadrunner_nitro) both take from rr::RoadRunner.
use super::RoadRunner;

#[test]
fn roadrunner_is_send_and_sync() {
    // the faces share one RoadRunner across threads (Python's PyRR, a C handle)
    fn both<T: Send + Sync>() {}
    both::<RoadRunner>();
}

fn load(src: &str, edit: impl Fn(String) -> String) -> RoadRunner {
    let sbml = edit(antimony::sbml::write_sbml(&antimony::parse(src).document));
    let mut r = RoadRunner::new();
    r.load_sbml(&sbml, None).unwrap();
    r
}

#[test]
fn set_value_sets_a_named_stoichiometry() {
    // a speciesReference id, as libroadrunner's setValue (both faces had their own copy)
    let mut r = load("J1: 2 S1 -> S2; S1; S1 = 1; S2 = 0", |s| s.replacen("<speciesReference species=\"S1\"", "<speciesReference id=\"sr1\" species=\"S1\"", 1));
    r.set_value("sr1", 3.0).unwrap();
    assert_eq!(r.get_value("sr1").unwrap(), 3.0);
    assert_eq!(r.stoichiometry(0).unwrap(), 3.0);
}

#[test]
fn set_value_prefers_the_stoichiometry_when_a_parameter_has_the_same_id() {
    // a speciesReference id that is also a parameter id: the stoichiometry wins, as before the id cache
    let mut r = load("J1: 2 S1 -> S2; S1; S1 = 1; S2 = 0; sr1 = 5", |s| s.replacen("<speciesReference species=\"S1\"", "<speciesReference id=\"sr1\" species=\"S1\"", 1));
    r.set_value("sr1", 3.0).unwrap();
    assert_eq!(r.stoichiometry(0).unwrap(), 3.0);
}

#[test]
fn set_value_sees_a_speciesreference_id_added_by_an_edit() {
    // the speciesReference ids set_value looks up are cached with the model; an edit of the SBML text invalidates them
    let mut r = load("J1: 2 S1 -> S2; S1; S1 = 1; S2 = 0; k = 1", |s| s);
    r.set_value("k", 2.0).unwrap(); // fills the cache: no speciesReference ids
    r.edit(|s| { *s = s.replacen("<speciesReference species=\"S1\"", "<speciesReference id=\"sr1\" species=\"S1\"", 1); Ok(()) }, true).unwrap();
    r.set_value("sr1", 3.0).unwrap();
    assert_eq!(r.stoichiometry(0).unwrap(), 3.0);
    let mut d = load("J1: 2 S1 -> S2; S1; S1 = 1; S2 = 0; k = 1", |s| s);
    d.set_value("k", 2.0).unwrap();
    d.edit(|s| { *s = s.replacen("<speciesReference species=\"S1\"", "<speciesReference id=\"sr1\" species=\"S1\"", 1); Ok(()) }, false).unwrap();
    d.set_value("sr1", 3.0).unwrap(); // deferred edit, no recompile: the edited text still names sr1
    assert_eq!(d.stoichiometry(0).unwrap(), 3.0);
}

#[test]
fn available_symbols_are_the_c_api_groups() {
    use super::Symbols;
    let r = load("J1: S1 -> S2; k*S1; S1 = 1; S2 = 0; k = 1", |s| s);
    let labels = |v: &[(&'static str, Symbols)]| v.iter().map(|g| g.0).collect::<Vec<_>>();
    let tc = r.available_time_course_symbols();
    assert_eq!(labels(&tc), ["Time", "Floating Species", "Boundary Species", "Floating Species (amount)", "Boundary Species (amount)",
        "Global Parameters", "Fluxes", "Rates of Change", "Volumes", "Elasticity Coefficients", "Unscaled Elasticity Coefficients", "Eigenvalues"]);
    assert_eq!(labels(&r.available_steady_state_symbols()), ["Floating Species", "Boundary Species", "Floating Species (amount)",
        "Boundary Species (amount)", "Global Parameters", "Volumes", "Fluxes", "Flux Control Coefficients", "Concentration Control Coefficients",
        "Unscaled Concentration Control Coefficients", "Elasticity Coefficients", "Unscaled Elasticity Coefficients", "Eigenvalues"]);
    assert_eq!(tc[1].1, Symbols::Ids(vec!["[S1]".into(), "[S2]".into()]));
    assert_eq!(tc[9].1, Symbols::Groups(r.ec_ids(true)));
}

#[test]
fn gillespie_mean_sd_needs_two_runs() {
    let mut r = load("J1: S1 -> S2; k*S1; S1 = 100; S2 = 0; k = 1", |s| s);
    assert!(r.gillespie_mean_sd(1, 0.0, 1.0, 3).is_err());
    let (m, sd) = r.gillespie_mean_sd(3, 0.0, 1.0, 3).unwrap();
    assert_eq!((m.nr, m.nc, sd.data.len()), (3, 3, 9));
}

#[test]
fn selection_id_lists() {
    let r = load("compartment C = 1; S1 in C; $B in C; J1: S1 -> B; k*S1; S1 = 1; B = 0; k = 1", |s| s);
    assert_eq!(r.floating_concentration_ids(), ["[S1]"]);
    assert_eq!(r.boundary_concentration_ids(), ["[B]"]);
    assert_eq!(r.floating_init_ids(), ["init([S1])"]);
    assert_eq!(r.floating_rate_ids(), ["S1'"]);
}

#[test]
fn a_seed_still_holds_after_a_stoichiometry_change() {
    // a stoichiometry change rebuilds the model, which must take the seed along: every model instance starts from
    // the same fixed stream, so setSeed had no effect on the draws made after the change
    // (two events tied on priority fire in random order: S2 ends as 5 or 7)
    let run = |seeds: std::ops::Range<u64>| -> Vec<f64> {
        seeds.map(|seed| {
            let mut r = load("J1: S1 -> S2; k*S1; S1 = 1; S2 = 0; k = 0; E1: at time > 1, priority = 1: S2 = 5; \
                              E2: at time > 1, priority = 1: S2 = 7", |s| s);
            r.set_seed(seed).unwrap();
            r.set_stoichiometry_cell(0, 0, -2.0).unwrap();
            r.simulate().unwrap();
            r.get_value("S2").unwrap()
        }).collect()
    };
    let a = run(1..21);
    assert_eq!(a, run(1..21));
    assert!(a.contains(&5.0) && a.contains(&7.0), "{a:?}");
}
