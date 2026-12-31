//! The checks a constraint's creation made against a dynamic body's mass properties, made again
//! for a shape change of that body ([`BodyMut::set_shape`](crate::BodyMut::set_shape)).

use oxijolt_sys::*;

use super::lever::{EffectiveMassBound, HeldPoints, LEVER_ARM_RULE, SPRING_BOUND_RULE};
use super::world::{sealed::Part, ConstraintEntry};
use super::{MotorSettings, MotorState, SixDofConstraintAxis, SpringSettings};
use crate::limits;
use crate::{AllowedDofs, BodyId, ConstraintType, PhysicsWorld, Vec3};

/// The mass properties a dynamic body gets from a new shape, as the lever-arm and spring checks
/// of its constraints read them: what Jolt's `MotionProperties::SetMassProperties` will store,
/// computed in `f64` before anything changes.
pub(crate) struct ReshapedMotion {
    /// The inverse mass, 0 when every translation is locked, as Jolt stores it.
    inverse_mass: f32,
    /// The inverse inertia in the body's frame, zero when every rotation is locked.
    inverse_inertia: [[f64; 3]; 3],
    /// The smallest eigenvalue of `inverse_inertia`.
    smallest_inverse_inertia: f64,
    /// An upper bound of the largest principal moment Jolt will store, kg·m².
    largest_moment: f64,
    /// What the exact lever-arm ratios are multiplied by to bound the ratios from Jolt's
    /// principal moments ([`RATIO_MARGIN`]); 1 where Jolt's moments are exact.
    ratio_margin: f64,
    dofs: AllowedDofs,
}

/// How far Jolt's `f32` principal moments may exceed the `f64` eigenvalues of the same tensor,
/// relative to the largest moment: Jolt's Jacobi iteration converges to `f32` rounding, about
/// 1e-7; this leaves a wide margin.
const MOMENT_MARGIN: f64 = 1.0e-4;

/// How far a lever-arm ratio from Jolt's `f32` decomposition of a tensor that is not diagonal
/// may exceed the exact ratio, relative to it. Jolt's principal frame and moments reproduce the
/// tensor up to a residual `E` with `|E| <= 8 u |I|_F`, and `limits::is_rigid_body_inertia`
/// accepts only tensors whose smallest moment is at least `1001 · 8 u |I|_F`, so Jolt's tensor
/// is at least `(1 - 1/1001)` times the exact one in the positive semidefinite order and its
/// inverse at most `1001/1000` times the exact inverse. Every ratio is a sum of non-negative
/// multiples of the inverse inertia's entries along fixed directions (and the two largest or
/// all three of its eigenvalues), monotone in that order, so it grows by at most 1e-3; this
/// doubles that.
const RATIO_MARGIN: f64 = 2.0e-3;

/// Jolt's `Vec3::IsNearZero` on a body's principal moments: at or below this squared length
/// `MotionProperties::SetMassProperties` falls back to the inertia of a unit sphere.
const NEAR_ZERO_MOMENTS_SQ: f64 = 1.0e-12;

impl ReshapedMotion {
    /// The motion of a body with `dofs` given `properties`, which passed `check_shape_for`.
    pub(crate) fn new(properties: &JPH_MassProperties, dofs: AllowedDofs) -> Self {
        let inverse_mass = if dofs.has_translation() {
            1.0 / properties.mass
        } else {
            0.0
        };
        let [x, y, z, _] = properties.inertia.column;
        let tensor =
            [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]].map(|row| row.map(f64::from));
        let zero = Self {
            inverse_mass,
            inverse_inertia: [[0.0; 3]; 3],
            smallest_inverse_inertia: 0.0,
            largest_moment: f64::INFINITY,
            ratio_margin: 1.0,
            dofs,
        };
        if !dofs.has_rotation() {
            return zero;
        }
        let moments = symmetric_eigenvalues(tensor);
        if moments.iter().map(|m| m * m).sum::<f64>() <= NEAR_ZERO_MOMENTS_SQ {
            // Jolt's fallback: the inertia of a sphere of radius 1, `2.5 / mass` inverted.
            let inverse = f64::from(2.5 * inverse_mass);
            return Self {
                inverse_inertia: [
                    [inverse, 0.0, 0.0],
                    [0.0, inverse, 0.0],
                    [0.0, 0.0, inverse],
                ],
                smallest_inverse_inertia: inverse,
                largest_moment: 1.0 / f64::from(2.5 * inverse_mass),
                ..zero
            };
        }
        let diagonal = [x.y, x.z, y.x, y.z, z.x, z.y]
            .iter()
            .all(|&value| value == 0.0);
        if diagonal {
            // Jolt keeps a diagonal tensor's moments as they are and stores their `f32`
            // reciprocals, exactly reproduced here.
            let inverses = [x.x, y.y, z.z].map(|moment| f64::from(1.0 / moment));
            let smallest = inverses[0].min(inverses[1]).min(inverses[2]);
            return Self {
                inverse_inertia: [
                    [inverses[0], 0.0, 0.0],
                    [0.0, inverses[1], 0.0],
                    [0.0, 0.0, inverses[2]],
                ],
                smallest_inverse_inertia: smallest,
                largest_moment: 1.0 / smallest,
                ..zero
            };
        }
        let largest = moments[0].max(moments[1]).max(moments[2]);
        Self {
            inverse_inertia: inverse(tensor),
            smallest_inverse_inertia: 1.0 / largest,
            largest_moment: largest * (1.0 + MOMENT_MARGIN),
            ratio_margin: 1.0 + RATIO_MARGIN,
            ..zero
        }
    }

    /// An upper bound of the lever-arm ratio of `held` as [`PhysicsWorld::create_constraint`]
    /// computes it from Jolt's principal moments: at one point, or the largest within the
    /// radius, and for a body with a locked rotation the bound over every rotation of the body.
    fn ratio(&self, held: HeldPoints) -> f64 {
        self.exact_ratio(held) * self.ratio_margin
    }

    /// [`ratio`](Self::ratio) from the exact inverse inertia, without the margin for Jolt's
    /// decomposition.
    fn exact_ratio(&self, held: HeldPoints) -> f64 {
        let a = &self.inverse_inertia;
        let trace = a[0][0] + a[1][1] + a[2][2];
        let r = [held.lever.x, held.lever.y, held.lever.z].map(f64::from);
        let distance = limits::f64_length(held.lever) + held.radius;
        let inverse_mass = f64::from(self.inverse_mass);
        if !self.dofs.contains(AllowedDofs::ROTATIONS) {
            return trace * distance * distance / inverse_mass;
        }
        if held.radius == 0.0 {
            let squared = r.iter().map(|c| c * c).sum::<f64>();
            let along: f64 = (0..3)
                .map(|i| r[i] * (0..3).map(|j| a[i][j] * r[j]).sum::<f64>())
                .sum();
            (squared * trace - along) / inverse_mass
        } else {
            (trace - self.smallest_inverse_inertia) * distance * distance / inverse_mass
        }
    }

    /// Upper bounds of what Jolt will store for the body's effective mass bounds
    /// ([`EffectiveMassBound::from_inverses`]).
    fn bound(&self) -> EffectiveMassBound {
        // `from_inverses` inverts the smallest inverse inertia; handing it the inverse of the
        // margined largest moment, rounded down to `f32`, keeps the bound at or above Jolt's.
        let smallest = (1.0 / self.largest_moment) as f32;
        let smallest = if f64::from(smallest) > 1.0 / self.largest_moment {
            smallest.next_down()
        } else {
            smallest
        };
        EffectiveMassBound::from_inverses(self.inverse_mass, smallest, self.dofs)
    }
}

/// The eigenvalues of the symmetric matrix `m`, in no particular order (the trigonometric
/// solution of the characteristic cubic).
fn symmetric_eigenvalues(m: [[f64; 3]; 3]) -> [f64; 3] {
    let off = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
    if off == 0.0 {
        return [m[0][0], m[1][1], m[2][2]];
    }
    let q = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    let p2 = (m[0][0] - q).powi(2) + (m[1][1] - q).powi(2) + (m[2][2] - q).powi(2) + 2.0 * off;
    let p = (p2 / 6.0).sqrt();
    let b = |i: usize, j: usize| (m[i][j] - if i == j { q } else { 0.0 }) / p;
    let det = b(0, 0) * (b(1, 1) * b(2, 2) - b(1, 2) * b(2, 1))
        - b(0, 1) * (b(1, 0) * b(2, 2) - b(1, 2) * b(2, 0))
        + b(0, 2) * (b(1, 0) * b(2, 1) - b(1, 1) * b(2, 0));
    let phi = (det / 2.0).clamp(-1.0, 1.0).acos() / 3.0;
    let largest = q + 2.0 * p * phi.cos();
    let smallest = q + 2.0 * p * (phi + 2.0 * std::f64::consts::FRAC_PI_3).cos();
    [largest, 3.0 * q - largest - smallest, smallest]
}

/// The inverse of the invertible matrix `m`, by its adjugate.
fn inverse(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let cofactor = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * cofactor(0, 0) + m[0][1] * cofactor(0, 1) + m[0][2] * cofactor(0, 2);
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = cofactor(j, i) / det;
        }
    }
    out
}

/// A spring as a joltc getter writes it into the default it is handed.
fn read_spring(read: impl FnOnce(&mut JPH_SpringSettings)) -> SpringSettings {
    let mut out = SpringSettings::default().to_jph();
    read(&mut out);
    SpringSettings::from_jph(out)
}

/// A motor's spring as a joltc getter writes the motor into the default it is handed.
fn read_motor_spring(read: impl FnOnce(&mut JPH_MotorSettings)) -> SpringSettings {
    let mut out = MotorSettings::default().to_jph();
    read(&mut out);
    MotorSettings::from_jph(out).spring
}

/// Whether a motor in the Jolt `state` uses its spring.
fn is_position(state: JPH_MotorState) -> bool {
    MotorState::from_jph(state).is_position()
}

/// Every spring of `entry` whose frequency-mode coefficients depend on the bodies' effective
/// mass and that Jolt can use now, with the kind of part it drives: the springs the settings'
/// `springs` list at creation, as the setters since have replaced them, and the springs of
/// rotation motors that drive to a position. A rotation motor out of position mode is checked
/// when it is switched to one; a shape change makes earlier states unrestorable, so none can
/// bring it back in position mode with a spring that no longer fits.
fn current_springs(entry: &ConstraintEntry) -> Vec<(Part, SpringSettings)> {
    let c = entry.constraint.as_ptr();
    // Every getter below is called on the live constraint the world owns, of the kind matched,
    // so the cast names its own type; the getters only read it and write the live local they
    // are handed.
    match entry.kind {
        ConstraintType::Distance => vec![(
            Part::Translation,
            read_spring(|out| {
                // SAFETY: see `current_springs`.
                unsafe { JPH_DistanceConstraint_GetLimitsSpringSettings(c.cast(), out) }
            }),
        )],
        ConstraintType::Hinge => {
            let mut springs = vec![(
                Part::Rotation,
                read_spring(|out| {
                    // SAFETY: see `current_springs`.
                    unsafe { JPH_HingeConstraint_GetLimitsSpringSettings(c.cast(), out) }
                }),
            )];
            // SAFETY: see `current_springs`.
            if is_position(unsafe { JPH_HingeConstraint_GetMotorState(c.cast()) }) {
                springs.push((
                    Part::Rotation,
                    read_motor_spring(|out| {
                        // SAFETY: see `current_springs`.
                        unsafe { JPH_HingeConstraint_GetMotorSettings(c.cast(), out) }
                    }),
                ));
            }
            springs
        }
        ConstraintType::Slider => vec![
            (
                Part::Translation,
                read_spring(|out| {
                    // SAFETY: see `current_springs`.
                    unsafe { JPH_SliderConstraint_GetLimitsSpringSettings(c.cast(), out) }
                }),
            ),
            (
                Part::Translation,
                read_motor_spring(|out| {
                    // SAFETY: see `current_springs`.
                    unsafe { JPH_SliderConstraint_GetMotorSettings(c.cast(), out) }
                }),
            ),
        ],
        ConstraintType::SwingTwist => {
            let mut springs = Vec::new();
            // SAFETY: see `current_springs`.
            if is_position(unsafe { JPH_SwingTwistConstraint_GetSwingMotorState(c.cast()) }) {
                springs.push((
                    Part::Rotation,
                    read_motor_spring(|out| {
                        // SAFETY: see `current_springs`.
                        unsafe { JPH_SwingTwistConstraint_GetSwingMotorSettings(c.cast(), out) }
                    }),
                ));
            }
            // SAFETY: see `current_springs`.
            if is_position(unsafe { JPH_SwingTwistConstraint_GetTwistMotorState(c.cast()) }) {
                springs.push((
                    Part::Rotation,
                    read_motor_spring(|out| {
                        // SAFETY: see `current_springs`.
                        unsafe { JPH_SwingTwistConstraint_GetTwistMotorSettings(c.cast(), out) }
                    }),
                ));
            }
            springs
        }
        ConstraintType::SixDof => {
            let mut springs = Vec::new();
            for axis in SixDofConstraintAxis::ALL {
                let part = axis.part();
                if part == Part::Translation {
                    springs.push((
                        part,
                        read_spring(|out| {
                            // SAFETY: see `current_springs`.
                            unsafe {
                                JPH_SixDOFConstraint_GetLimitsSpringSettings(
                                    c.cast(),
                                    out,
                                    axis.to_jph(),
                                )
                            }
                        }),
                    ));
                }
                // SAFETY: see `current_springs`.
                let state = unsafe { JPH_SixDOFConstraint_GetMotorState(c.cast(), axis.to_jph()) };
                if part == Part::Rotation && !is_position(state) {
                    continue;
                }
                springs.push((
                    part,
                    read_motor_spring(|out| {
                        // SAFETY: see `current_springs`.
                        unsafe {
                            JPH_SixDOFConstraint_GetMotorSettings(c.cast(), axis.to_jph(), out)
                        }
                    }),
                ));
            }
            springs
        }
        ConstraintType::Path => vec![(
            Part::Translation,
            read_motor_spring(|out| {
                // SAFETY: see `current_springs`.
                unsafe { JPH_PathConstraint_GetPositionMotorSettings(c.cast(), out) }
            }),
        )],
        ConstraintType::Fixed
        | ConstraintType::Point
        | ConstraintType::Cone
        | ConstraintType::Gear
        | ConstraintType::RackAndPinion
        | ConstraintType::Pulley => Vec::new(),
    }
}

impl PhysicsWorld {
    /// `Err` with the rule broken unless every constraint that uses `body`, a dynamic body,
    /// still passes the lever-arm and spring checks of its creation once the body's centre of
    /// mass moves by `delta` in its frame and it gets `motion`. Changes nothing.
    pub(crate) fn check_reshaped_constraints(
        &self,
        body: BodyId,
        delta: Vec3,
        motion: &ReshapedMotion,
    ) -> Result<(), &'static str> {
        let Some(ids) = self.constraint_bodies.get(&body.to_raw()) else {
            return Ok(());
        };
        for raw in ids {
            let entry = &self.constraints[raw];
            let side = usize::from(entry.bodies[1] == body);
            if let Some(held) = entry.held[side] {
                if !limits::is_lever_arm_ratio(motion.ratio(held.shifted(delta))) {
                    return Err(LEVER_ARM_RULE);
                }
            }
            let other = self.body_mass_bound(entry.bodies[1 - side]);
            let bound = other.map_or(motion.bound(), |other| other.min(motion.bound()));
            for (part, spring) in current_springs(entry) {
                if !spring.fits_effective_mass(bound.of(part)) {
                    return Err(SPRING_BOUND_RULE);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::mass_properties;
    use crate::{BodySettings, CompoundChild, Quat, Shape, WorldSettings};

    /// A compound whose inertia is not diagonal in the body's frame, and the box it is made of
    /// alone, whose inertia is.
    fn shapes() -> [Shape; 3] {
        let block = Shape::new_box(Vec3::new(0.4, 0.2, 0.3)).unwrap();
        let ball = Shape::new_sphere(0.3).unwrap();
        let turn = 0.25f32;
        let tilted = Shape::new_compound(&[
            CompoundChild {
                shape: &block,
                position: Vec3::new(0.2, 0.0, 0.0),
                rotation: Quat::from_xyzw(0.0, 0.6 * turn.sin(), 0.8 * turn.sin(), turn.cos()),
                user_data: 0,
            },
            CompoundChild {
                shape: &ball,
                position: Vec3::new(-0.3, 0.4, 0.1),
                rotation: Quat::IDENTITY,
                user_data: 1,
            },
        ])
        .unwrap();
        [tilted, block, ball]
    }

    /// The predicted mass bounds are at least Jolt's and close to them, and the predicted
    /// lever-arm ratios match those computed from Jolt's principal moments.
    #[test]
    fn the_prediction_matches_what_jolt_stores() {
        let levers = [
            Vec3::new(0.7, 0.0, 0.0),
            Vec3::new(0.0, -0.5, 0.3),
            Vec3::new(0.3, 0.4, -0.6),
        ];
        for (index, shape) in shapes().iter().enumerate() {
            let mut world = PhysicsWorld::new(WorldSettings::default()).unwrap();
            let id = world
                .create_body(shape, &BodySettings::new_dynamic())
                .unwrap();
            let motion = ReshapedMotion::new(&mass_properties(shape, None), AllowedDofs::ALL);
            let actual = world.body_mass_bound(id).unwrap();
            let predicted = motion.bound();
            assert_eq!(
                predicted.of(Part::Translation),
                actual.of(Part::Translation)
            );
            let (p, a) = (predicted.of(Part::Rotation), actual.of(Part::Rotation));
            assert!(
                p >= a && p <= a * (1.0 + 2.0 * MOMENT_MARGIN),
                "{index}: {p} {a}"
            );

            let body = world.body(id).unwrap();
            let inverse_inertia = body.inverse_inertia().unwrap();
            let inverse_mass = 1.0 / body.mass().unwrap();
            for lever in levers {
                let held = HeldPoints { lever, radius: 0.0 };
                // The body is not rotated, so its world inverse inertia is the body frame's.
                let r = [lever.x, lever.y, lever.z].map(f64::from);
                let w = inverse_inertia.map(|row| row.map(f64::from));
                let squared: f64 = r.iter().map(|c| c * c).sum();
                let trace = w[0][0] + w[1][1] + w[2][2];
                let along: f64 = (0..3)
                    .map(|i| r[i] * (0..3).map(|j| w[i][j] * r[j]).sum::<f64>())
                    .sum();
                let expected = (squared * trace - along) / f64::from(inverse_mass);
                let exact = motion.exact_ratio(held);
                assert!(
                    (exact - expected).abs() <= 1e-4 * expected,
                    "{index}: {exact} {expected}"
                );
                assert!(motion.ratio(held) >= expected, "{index}");
            }
        }
    }

    /// The ratio Jolt's decomposition gives at `lever` on body `id`, which is not rotated: the
    /// creation check's ratio, from the world inverse inertia Jolt derives.
    fn jolt_ratio(world: &PhysicsWorld, id: BodyId, lever: Vec3) -> f64 {
        let body = world.body(id).unwrap();
        let w = body
            .inverse_inertia()
            .unwrap()
            .map(|row| row.map(f64::from));
        let r = [lever.x, lever.y, lever.z].map(f64::from);
        let squared: f64 = r.iter().map(|c| c * c).sum();
        let trace = w[0][0] + w[1][1] + w[2][2];
        let along: f64 = (0..3)
            .map(|i| r[i] * (0..3).map(|j| w[i][j] * r[j]).sum::<f64>())
            .sum();
        (squared * trace - along) * f64::from(body.mass().unwrap())
    }

    /// Near the worst conditioning oxijolt accepts, the padded prediction bounds the ratio from
    /// Jolt's `f32` decomposition at every lever tried, though the exact one does not have to.
    #[test]
    fn the_padded_ratio_bounds_jolts_near_the_worst_conditioning() {
        // Moments 1, 1 and 7e-4 kg·m² about axes turned off the body's: the smallest moment is
        // about 4.95e-4 times the norm, just above `limits::is_rigid_body_inertia`'s 4.8e-4.
        let moments = [1.0f64, 1.0, 7.0e-4];
        let (c, s) = (0.6f64, 0.8f64);
        let (c2, s2) = (0.28f64, 0.96f64);
        // Rows of an orthonormal frame: a turn about z by atan(4/3), then about x.
        let frame = [[c, -s * c2, s * s2], [s, c * c2, -c * s2], [0.0, s2, c2]];
        let mut tensor = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in i..3 {
                let value: f64 = (0..3).map(|k| frame[i][k] * moments[k] * frame[j][k]).sum();
                tensor[i][j] = value as f32;
                tensor[j][i] = value as f32;
            }
        }
        let inertia = crate::Inertia::Tensor(tensor);
        let mut world = PhysicsWorld::new(WorldSettings::default()).unwrap();
        let shape = Shape::new_sphere(0.5).unwrap();
        let id = world
            .create_body(
                &shape,
                &BodySettings::new_dynamic().mass_and_inertia(1.0, inertia),
            )
            .unwrap();
        let provided = crate::body::MassOverride::MassAndInertia { mass: 1.0, inertia };
        let motion =
            ReshapedMotion::new(&mass_properties(&shape, Some(provided)), AllowedDofs::ALL);
        let mut worst_exact = 0.0f64;
        for step in 0..2000 {
            // Points spread over the unit sphere (a spiral).
            let t = (step as f64 + 0.5) / 2000.0;
            let z = 1.0 - 2.0 * t;
            let angle = step as f64 * 2.399963;
            let radial = (1.0 - z * z).sqrt();
            let lever = Vec3::new(
                (radial * angle.cos()) as f32,
                (radial * angle.sin()) as f32,
                z as f32,
            );
            let held = HeldPoints { lever, radius: 0.0 };
            let jolt = jolt_ratio(&world, id, lever);
            assert!(
                motion.ratio(held) >= jolt,
                "{lever:?}: {} < {jolt}",
                motion.ratio(held)
            );
            worst_exact = worst_exact.max(jolt / motion.exact_ratio(held) - 1.0);
        }
        println!("largest excess of Jolt's ratio over the exact one: {worst_exact:e}");
        assert!(worst_exact < RATIO_MARGIN);
    }

    #[test]
    fn symmetric_eigenvalues_and_inverse_are_exact_enough() {
        let m = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let mut values = symmetric_eigenvalues(m);
        values.sort_by(f64::total_cmp);
        let trace: f64 = values.iter().sum();
        assert!((trace - 9.0).abs() < 1e-12);
        let product: f64 = values.iter().product();
        let det = 4.0 * (3.0 * 2.0 - 0.04) - 1.0 * (2.0 - 0.1) + 0.5 * (0.2 - 1.5);
        assert!((product - det).abs() < 1e-12);
        let inv = inverse(m);
        for (i, row) in m.iter().enumerate() {
            for j in 0..3 {
                let value: f64 = row.iter().zip(&inv).map(|(a, b)| a * b[j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((value - expected).abs() < 1e-12);
            }
        }
    }
}
