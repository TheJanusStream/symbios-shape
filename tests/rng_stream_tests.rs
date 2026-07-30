//! Per-shape RNG stream properties (0.3 *seedian* model).
//!
//! Every shape's stochastic behaviour — variant choice and `rand(..)` draws —
//! comes from a stream seeded by its ancestry path, not from one global
//! derivation-order stream. These tests pin the properties that model buys:
//! editing one subtree's rules re-rolls only that subtree, and repeated tiles
//! draw independently while staying seed-stable.

use symbios_shape::grammar::parse_rule;
use symbios_shape::{Interpreter, Quat, Scope, Vec3};

fn interp_from(lines: &[&str], seed: u64) -> Interpreter {
    let mut interp = Interpreter::new();
    for line in lines {
        let rule = parse_rule(line).unwrap_or_else(|e| panic!("parse {line:?}: {e}"));
        interp.add_grammar_rule(rule).unwrap();
    }
    interp.seed = seed;
    interp
}

fn footprint(x: f64, z: f64) -> Scope {
    Scope::new(Vec3::ZERO, Quat::IDENTITY, Vec3::new(x, 0.0, z))
}

/// Heights of every terminal whose mesh id matches, sorted by position so the
/// comparison is order-independent.
fn heights_of(model: &symbios_shape::ShapeModel, id: &str) -> Vec<f64> {
    let mut v: Vec<(f64, f64)> = model
        .terminals
        .iter()
        .filter(|t| t.mesh_id == id)
        .map(|t| (t.scope.position.x, t.scope.size.y))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v.into_iter().map(|(_, h)| h).collect()
}

#[test]
fn editing_one_subtree_leaves_the_sibling_untouched() {
    let base = [
        "Lot --> Split(X) { ~1: AWing | ~1: BWing }",
        "AWing --> Extrude(rand(5, 9)) I(\"A\")",
        "BWing --> Extrude(rand(20, 30)) I(\"B\")",
    ];
    // Same grammar except BWing's behaviour changes completely.
    let edited = [
        "Lot --> Split(X) { ~1: AWing | ~1: BWing }",
        "AWing --> Extrude(rand(5, 9)) I(\"A\")",
        "BWing --> 50% Extrude(1) I(\"B\") | 50% Extrude(2) I(\"B\")",
    ];
    let m1 = interp_from(&base, 42)
        .derive(footprint(10.0, 6.0), "Lot")
        .unwrap();
    let m2 = interp_from(&edited, 42)
        .derive(footprint(10.0, 6.0), "Lot")
        .unwrap();

    // The A wing must be bit-identical: its stream depends only on its own
    // ancestry, not on what B's rules consumed. (This was false under the
    // pre-0.3 global derivation-order stream.)
    assert_eq!(heights_of(&m1, "A"), heights_of(&m2, "A"));
    // Sanity: B actually changed.
    assert_ne!(heights_of(&m1, "B"), heights_of(&m2, "B"));
}

#[test]
fn repeat_tiles_draw_independently_and_reproducibly() {
    let lines = [
        "Lot --> Extrude(2) Row",
        "Row --> Repeat(X, 2) { Bay }",
        "Bay --> Scale(1, rand(1, 3), 1) I(\"Bay\")",
    ];
    let m1 = interp_from(&lines, 7)
        .derive(footprint(10.0, 4.0), "Lot")
        .unwrap();
    let m2 = interp_from(&lines, 7)
        .derive(footprint(10.0, 4.0), "Lot")
        .unwrap();
    let m3 = interp_from(&lines, 8)
        .derive(footprint(10.0, 4.0), "Lot")
        .unwrap();

    let h1 = heights_of(&m1, "Bay");
    assert_eq!(h1.len(), 5);
    // Same seed → identical row; different seed → different row.
    assert_eq!(h1, heights_of(&m2, "Bay"));
    assert_ne!(h1, heights_of(&m3, "Bay"));
    // Tiles draw from distinct streams: five equal heights would mean the
    // fork is broken (probability of a legitimate 5-way tie is ~0).
    let all_equal = h1.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-12);
    assert!(!all_equal, "every tile drew the same height: {h1:?}");
}

#[test]
fn variant_choice_is_per_shape_not_per_pop_order() {
    // A deep chain after the stochastic rule must not affect the sibling's
    // choice: C's long derivation consumes no draws from D's stream.
    let base = [
        "Lot --> Split(X) { ~1: C | ~1: D }",
        "C --> Chain1",
        "Chain1 --> Chain2",
        "Chain2 --> 50% Extrude(3) I(\"C\") | 50% Extrude(7) I(\"C\")",
        "D --> 50% Extrude(11) I(\"D\") | 50% Extrude(19) I(\"D\")",
    ];
    // Remove the chain — C now resolves in one hop.
    let flat = [
        "Lot --> Split(X) { ~1: C | ~1: D }",
        "C --> 50% Extrude(3) I(\"C\") | 50% Extrude(7) I(\"C\")",
        "D --> 50% Extrude(11) I(\"D\") | 50% Extrude(19) I(\"D\")",
    ];
    for seed in [1_u64, 2, 3, 4, 5, 6, 7, 8] {
        let m1 = interp_from(&base, seed)
            .derive(footprint(8.0, 8.0), "Lot")
            .unwrap();
        let m2 = interp_from(&flat, seed)
            .derive(footprint(8.0, 8.0), "Lot")
            .unwrap();
        assert_eq!(
            heights_of(&m1, "D"),
            heights_of(&m2, "D"),
            "seed {seed}: D re-rolled because C's structure changed"
        );
    }
}
