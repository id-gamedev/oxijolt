//! The lever-arm and spring bounds a constraint must meet before it is created.

use std::ptr::NonNull;

use oxijolt_sys::*;

use super::world::sealed::{self, Part};
use super::SpringSettings;
use crate::body::with_read_locked_body;
use crate::limits;
use crate::{AllowedDofs, BodyId, ConstraintError, PhysicsWorld, Quat, RVec3, Real, Vec3};

/// `Err(InvalidValue)` unless `spring` is valid and fits `bound`.
pub(crate) fn check_spring(spring: SpringSettings, bound: f64) -> Result<(), ConstraintError> {
    spring.validate().map_err(ConstraintError::InvalidValue)?;
    if spring.fits_effective_mass(bound) {
        Ok(())
    } else {
        Err(ConstraintError::InvalidValue(SPRING_BOUND_RULE))
    }
}

/// Upper bounds of the effective mass (kg) of a constraint's translation parts and of the
/// effective inertia (kg·m²) of its rotation parts, which frequency-mode springs are checked
/// against; infinite where nothing bounds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EffectiveMassBound {
    translation: f64,
    rotation: f64,
}

impl EffectiveMassBound {
    /// The bounds a dynamic body of `inverse_mass` and smallest principal inverse inertia
    /// `smallest_inverse_inertia` with `dofs` gives: its mass, and its largest principal moment
    /// when it may rotate about every axis, infinite otherwise
    /// ([`PhysicsWorld::effective_mass_bound`]).
    pub(super) fn from_inverses(
        inverse_mass: f32,
        smallest_inverse_inertia: f32,
        dofs: AllowedDofs,
    ) -> Self {
        // Shapes and provided inertias give every body a positive inverse inertia, so the
        // second test is defensive.
        let rotation = if dofs.contains(AllowedDofs::ROTATIONS) && smallest_inverse_inertia > 0.0 {
            1.0 / f64::from(smallest_inverse_inertia)
        } else {
            f64::INFINITY
        };
        Self {
            translation: 1.0 / f64::from(inverse_mass),
            rotation,
        }
    }

    /// The smaller bound of each part.
    pub(super) fn min(self, other: Self) -> Self {
        Self {
            translation: self.translation.min(other.translation),
            rotation: self.rotation.min(other.rotation),
        }
    }

    /// The bound of a `part`.
    pub(crate) fn of(self, part: Part) -> f64 {
        match part {
            Part::Translation => self.translation,
            Part::Rotation => self.rotation,
        }
    }
}

/// Where a world constraint holds a dynamic body: the points within `radius` of the end of
/// `lever`, a vector from the body's centre of mass in the body's own frame. Jolt keeps a
/// constraint's points relative to the centre of mass in the body's frame, so the lever
/// changes only with the shape ([`HeldPoints::shifted`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeldPoints {
    pub(super) lever: Vec3,
    pub(super) radius: f64,
}

impl HeldPoints {
    /// The points after the centre of mass moved by `delta` in the body's frame, as Jolt's
    /// `Constraint::NotifyShapeChanged` moves them: lane by lane in `f32`.
    pub(crate) fn shifted(self, delta: Vec3) -> Self {
        let lever = self.lever;
        Self {
            lever: Vec3::new(lever.x - delta.x, lever.y - delta.y, lever.z - delta.z),
            radius: self.radius,
        }
    }
}

/// What every point a world constraint holds a dynamic body by must satisfy: a lever-arm
/// ratio of at most [`limits::MAX_LEVER_ARM_RATIO`].
pub(super) const LEVER_ARM_RULE: &str =
    "lever-arm ratio must be at most limits::MAX_LEVER_ARM_RATIO";

/// The pose of a body and, for a dynamic one, its mass properties, as the lever-arm check of
/// [`PhysicsWorld::create_constraint`] reads them.
struct LeverState {
    /// Jolt's `CanBeKinematicOrDynamic`: whether the body has motion properties.
    can_move: bool,
    /// The inverse mass of a body that can move, 0 for one that cannot.
    inverse_mass: f32,
    position: RVec3,
    rotation: Quat,
    center_of_mass: RVec3,
    motion: Option<LeverMotion>,
}

/// The mass properties of a dynamic body, with the rotation from its principal frame to the
/// world.
#[derive(Clone, Copy)]
struct LeverMotion {
    inverse_mass: f32,
    inverse_inertia: Vec3,
    principal_to_world: Quat,
    /// Whether the body was created with a locked rotation axis
    /// ([`AllowedDofs`](crate::AllowedDofs)): Jolt then masks the rows and columns of those
    /// world axes out of its world-space inverse inertia, which changes with the body's
    /// rotation.
    rotation_locked: bool,
}

impl LeverState {
    /// Reads the state of `body`.
    ///
    /// # Safety
    /// `body` is a live body, locked for reading for the call.
    unsafe fn read(body: NonNull<JPH_Body>) -> Self {
        let body = body.as_ptr();
        let mut position = RVec3::ZERO.to_jph();
        let mut rotation = Quat::IDENTITY.to_jph();
        let mut center_of_mass = RVec3::ZERO.to_jph();
        // SAFETY: the caller's contract; the getters only read the body and write the live
        // locals.
        unsafe {
            JPH_Body_GetPosition(body, &mut position);
            JPH_Body_GetRotation(body, &mut rotation);
            JPH_Body_GetCenterOfMassPosition(body, &mut center_of_mass);
        }
        let rotation = Quat::from_jph(rotation);
        // SAFETY: as above; the getter reads whether the body has motion properties.
        let can_move = unsafe { JPH_Body_CanBeKinematicOrDynamic(body) };
        let inverse_mass = if can_move {
            // SAFETY: as above. A body that can move has motion properties, so the unchecked
            // getters read a live member, also for a static body that may move, on which the
            // checked getter asserts (Jolt's `FixedConstraint` reads it the same way).
            unsafe {
                JPH_MotionProperties_GetInverseMassUnchecked(JPH_Body_GetMotionPropertiesUnchecked(
                    body,
                ))
            }
        } else {
            0.0
        };
        // SAFETY: as above. A dynamic body has motion properties, so the unchecked getters read
        // live members, and the getters write only the live locals.
        let motion = unsafe { JPH_Body_IsDynamic(body) }.then(|| unsafe {
            let properties = JPH_Body_GetMotionProperties(body);
            let mut inverse_inertia = Vec3::ZERO.to_jph();
            let mut inertia_rotation = Quat::IDENTITY.to_jph();
            JPH_MotionProperties_GetInverseInertiaDiagonal(properties, &mut inverse_inertia);
            JPH_MotionProperties_GetInertiaRotation(properties, &mut inertia_rotation);
            let dofs = AllowedDofs::from_jph(JPH_MotionProperties_GetAllowedDOFs(properties));
            LeverMotion {
                inverse_mass: JPH_MotionProperties_GetInverseMassUnchecked(properties),
                inverse_inertia: Vec3::from_jph(inverse_inertia),
                principal_to_world: rotation.product(Quat::from_jph(inertia_rotation)),
                rotation_locked: !dofs.contains(AllowedDofs::ROTATIONS),
            }
        });
        Self {
            can_move,
            inverse_mass,
            position: RVec3::from_jph(position),
            rotation,
            center_of_mass: RVec3::from_jph(center_of_mass),
            motion,
        }
    }

    /// The vector from the centre of mass to the world point `point`, in `f32` as Jolt keeps
    /// levers.
    fn lever_from_world(&self, point: RVec3) -> Vec3 {
        // `Real` is `f32` without the `double-precision` feature, so the casts are no-ops there.
        #[allow(clippy::unnecessary_cast)]
        Vec3::new(
            (point.x - self.center_of_mass.x) as f32,
            (point.y - self.center_of_mass.y) as f32,
            (point.z - self.center_of_mass.z) as f32,
        )
    }
}

/// The world point where Jolt puts an automatic point between `states` (`FixedConstraint.cpp`,
/// `SliderConstraint.cpp`): the centre of mass of one body when the other cannot move, and
/// otherwise the centres of mass weighted by their inverse masses, so the point lies near the
/// lighter body.
fn automatic_point([first, second]: &[LeverState; 2]) -> RVec3 {
    if !first.can_move {
        return second.center_of_mass;
    }
    if !second.can_move {
        return first.center_of_mass;
    }
    let (weight1, weight2) = (
        Real::from(first.inverse_mass),
        Real::from(second.inverse_mass),
    );
    let total = weight1 + weight2;
    if total == 0.0 {
        return first.center_of_mass;
    }
    let (c1, c2) = (first.center_of_mass, second.center_of_mass);
    RVec3::new(
        (weight1 * c1.x + weight2 * c2.x) / total,
        (weight1 * c1.y + weight2 * c2.y) / total,
        (weight1 * c1.z + weight2 * c2.z) / total,
    )
}

impl LeverMotion {
    /// The lever-arm ratio at `lever`, a world vector from the centre of mass, or for a body
    /// with a locked rotation an upper bound of it over every rotation of the body.
    fn ratio_at(self, lever: Vec3) -> f64 {
        if self.rotation_locked {
            return self.ratio_within(limits::f64_length(lever));
        }
        let principal = self.principal_to_world.conjugated().rotate(lever);
        limits::lever_arm_ratio(self.inverse_mass, self.inverse_inertia, principal)
    }

    /// The largest lever-arm ratio at any point within `distance` of the centre of mass. For a
    /// body with a locked rotation, the bound holds for every rotation of the body:
    /// Jolt's masked world-space inverse inertia `P W P` has a trace of at most that of `W`.
    fn ratio_within(self, distance: f64) -> f64 {
        if self.rotation_locked {
            limits::masked_lever_arm_ratio_within(self.inverse_mass, self.inverse_inertia, distance)
        } else {
            limits::lever_arm_ratio_within(self.inverse_mass, self.inverse_inertia, distance)
        }
    }
}

/// What every frequency-mode spring of a world constraint must satisfy: the stiffness and
/// damping derived from the bodies' effective mass are at most
/// [`limits::MAX_SPRING_COEFFICIENT`].
pub(super) const SPRING_BOUND_RULE: &str =
    "derived spring stiffness or damping exceeds limits::MAX_SPRING_COEFFICIENT";

impl PhysicsWorld {
    /// `Err(InvalidValue)` unless every point where `anchors` hold the dynamic ones of
    /// `bodies` has a lever-arm ratio of at most [`limits::MAX_LEVER_ARM_RATIO`]. Returns where
    /// the constraint holds each dynamic body, for the checks of a later shape change.
    pub(super) fn check_lever_arms(
        &self,
        bodies: [BodyId; 2],
        anchors: [sealed::Anchor; 2],
    ) -> Result<[Option<HeldPoints>; 2], ConstraintError> {
        let states = bodies.map(|id| {
            with_read_locked_body(self.body_lock_interface, id, |body| {
                // SAFETY: `body` is locked for reading for the duration of the closure.
                unsafe { LeverState::read(body) }
            })
            .unwrap_or_else(|| unreachable!("checked by the caller"))
        });
        let mut held = [None; 2];
        for ((state, anchor), held) in states.iter().zip(anchors).zip(&mut held) {
            let Some(motion) = state.motion else {
                continue;
            };
            // The lever from the centre of mass in world space, and how far around its end the
            // held points may lie.
            let (lever, radius) = match anchor {
                sealed::Anchor::World(point) => (state.lever_from_world(point), 0.0),
                sealed::Anchor::CenterOfMass(lever) => (state.rotation.rotate(lever), 0.0),
                sealed::Anchor::OnBody1 { offset, radius } => {
                    let body1 = &states[0];
                    let turned = body1.rotation.rotate(offset);
                    let point = RVec3::new(
                        body1.position.x + Real::from(turned.x),
                        body1.position.y + Real::from(turned.y),
                        body1.position.z + Real::from(turned.z),
                    );
                    (state.lever_from_world(point), radius)
                }
                sealed::Anchor::BetweenCentersOfMass => {
                    (state.lever_from_world(automatic_point(&states)), 0.0)
                }
            };
            let ratio = if radius == 0.0 {
                motion.ratio_at(lever)
            } else {
                motion.ratio_within(limits::f64_length(lever) + radius)
            };
            if !limits::is_lever_arm_ratio(ratio) {
                return Err(ConstraintError::InvalidValue(LEVER_ARM_RULE));
            }
            *held = Some(HeldPoints {
                lever: state.rotation.conjugated().rotate(lever),
                radius,
            });
        }
        Ok(held)
    }

    /// Upper bounds of the effective mass and inertia the parts of a constraint between
    /// `bodies` see: over the dynamic bodies, the smallest mass and the smallest largest
    /// principal moment of inertia; 0 for both without a dynamic body.
    ///
    /// Jolt sums the bodies' terms into the inverse effective mass of a part, each term at
    /// least 0, so the part's effective mass is at most the inverse of each dynamic body's
    /// term. A translation part's term is at least the body's inverse mass, which a locked
    /// axis does not change (Jolt masks the velocity instead, `MotionProperties::LockTranslation`).
    /// A rotation part's term is at least the body's smallest principal inverse inertia when
    /// the body may rotate about every axis. With a locked rotation Jolt masks the inverse
    /// inertia, and the term about an axis close to a locked one has no lower bound above
    /// Jolt's cut-off of `FLT_MIN`, so such a body bounds nothing there.
    pub(super) fn effective_mass_bound(&self, bodies: [BodyId; 2]) -> EffectiveMassBound {
        bodies
            .into_iter()
            .filter_map(|id| self.body_mass_bound(id))
            .reduce(EffectiveMassBound::min)
            .unwrap_or(EffectiveMassBound {
                translation: 0.0,
                rotation: 0.0,
            })
    }

    /// The bounds one body gives the parts of a constraint, `None` unless it is dynamic
    /// ([`effective_mass_bound`](Self::effective_mass_bound)).
    pub(super) fn body_mass_bound(&self, id: BodyId) -> Option<EffectiveMassBound> {
        with_read_locked_body(self.body_lock_interface, id, |body| {
            // SAFETY: `body` is locked for reading for the duration of the closure. A dynamic
            // body has motion properties, so the unchecked getter reads a live member; the
            // getters only read, and `inverse_inertia` is a live local.
            unsafe {
                if !JPH_Body_IsDynamic(body.as_ptr()) {
                    return None;
                }
                let motion = JPH_Body_GetMotionProperties(body.as_ptr());
                let mut inverse_inertia = crate::Vec3::ZERO.to_jph();
                JPH_MotionProperties_GetInverseInertiaDiagonal(motion, &mut inverse_inertia);
                let inverse_mass = JPH_MotionProperties_GetInverseMassUnchecked(motion);
                let dofs = AllowedDofs::from_jph(JPH_MotionProperties_GetAllowedDOFs(motion));
                let smallest = inverse_inertia
                    .x
                    .min(inverse_inertia.y)
                    .min(inverse_inertia.z);
                Some(EffectiveMassBound::from_inverses(
                    inverse_mass,
                    smallest,
                    dofs,
                ))
            }
        })
        .unwrap_or_else(|| unreachable!("checked by the caller"))
    }
}
