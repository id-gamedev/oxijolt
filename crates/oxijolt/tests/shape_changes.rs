//! Shape changes of bodies: the mass properties they give, the bodies they wake, and the bodies
//! and shapes they refuse.

mod common;

use common::constraint_kinds::create_every_kind;
use common::controls::*;
use common::events::add_cloth;
use common::meshes::grid;
use common::ragdoll::{humanoid_settings, ragdoll_world};
use common::vehicle::{add_car, car_world};
use common::*;
use oxijolt::*;

const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

/// A compound of a box and a sphere, its centre of mass off its origin and its inertia not
/// diagonal.
fn lopsided() -> Shape {
    let block = Shape::new_box(Vec3::new(0.4, 0.2, 0.3)).unwrap();
    let ball = Shape::new_sphere(0.3).unwrap();
    Shape::new_compound(&[
        CompoundChild {
            shape: &block,
            position: Vec3::new(0.2, 0.0, 0.0),
            rotation: quat_about(Vec3::new(0.0, 0.6, 0.8), 0.5),
            user_data: 0,
        },
        CompoundChild {
            shape: &ball,
            position: Vec3::new(-0.3, 0.4, 0.1),
            rotation: Quat::IDENTITY,
            user_data: 1,
        },
    ])
    .unwrap()
}

/// What a dynamic body's mass and inertia show: its mass, and its velocities after the same
/// impulses, as bits.
fn mass_response(world: &mut PhysicsWorld, id: BodyId) -> Vec<u32> {
    let mut body = world.body_mut(id).unwrap();
    let at = body.position();
    body.add_angular_impulse(Vec3::new(0.3, -0.2, 0.5)).unwrap();
    body.add_impulse_at_point(
        Vec3::new(1.0, 2.0, -0.5),
        RVec3::new(at.x + 0.1, at.y - 0.2, at.z + 0.3),
    )
    .unwrap();
    let (v, w) = (body.linear_velocity(), body.angular_velocity());
    let mut bits = vec![body.mass().unwrap().to_bits()];
    bits.extend([v.x, v.y, v.z, w.x, w.y, w.z].map(f32::to_bits));
    bits
}

/// A world without gravity holding one body of `settings` and `shape`.
fn single(shape: &Shape, settings: &BodySettings) -> (PhysicsWorld, BodyId) {
    let mut world = world(Vec3::ZERO, 1);
    let id = world.create_body(shape, settings).unwrap();
    (world, id)
}

#[test]
fn set_shape_gives_the_mass_properties_of_a_fresh_body() {
    let posed = |settings: BodySettings| {
        settings
            .position(RVec3::new(1.0, 2.0, 3.0))
            .rotation(quat_about(Vec3::new(0.48, 0.6, -0.64), 0.7))
    };
    let new_shape = lopsided();
    for mass in [None, Some(3.0)] {
        let with_mass = |settings: BodySettings| match mass {
            Some(mass) => settings.mass(mass),
            None => settings,
        };
        let (mut fresh_world, fresh) =
            single(&new_shape, &with_mass(posed(BodySettings::new_dynamic())));
        let expected = mass_response(&mut fresh_world, fresh);
        step(&mut fresh_world, 1);
        let expected_motion = motion(&fresh_world, fresh);

        // A dynamic body is inspected directly.
        let (mut world, id) = single(&cube_shape(), &posed(BodySettings::new_dynamic().mass(7.0)));
        world
            .body_mut(id)
            .unwrap()
            .set_shape(&new_shape, mass, Activation::Activate)
            .unwrap();
        assert_eq!(mass_response(&mut world, id), expected, "{mass:?}");
        step(&mut world, 1);
        assert_eq!(motion(&world, id), expected_motion, "{mass:?}");

        // A kinematic body and a static one that may move are made dynamic after the change.
        for start in [
            BodySettings::new_kinematic(),
            BodySettings::new_static()
                .object_layer(ObjectLayer::MOVING)
                .allow_dynamic_or_kinematic(true),
        ] {
            let (mut world, id) = single(&cube_shape(), &posed(start));
            let mut body = world.body_mut(id).unwrap();
            body.set_shape(&new_shape, mass, Activation::Activate)
                .unwrap();
            body.set_motion_type(MotionType::Dynamic, Activation::Activate)
                .unwrap();
            assert_eq!(mass_response(&mut world, id), expected, "{mass:?}");
        }
    }
}

#[test]
fn set_shape_with_the_same_shape_and_a_new_mass_changes_the_mass_and_refuses_earlier_states() {
    let shape = cube_shape();
    let (mut world, id) = single(&shape, &BodySettings::new_dynamic().mass(2.0));
    let (mut fresh_world, fresh) = single(&shape, &BodySettings::new_dynamic().mass(5.0));
    let saved = world.save_state();
    world
        .body_mut(id)
        .unwrap()
        .set_shape(&shape, Some(5.0), Activation::Activate)
        .unwrap();
    assert_eq!(
        mass_response(&mut world, id),
        mass_response(&mut fresh_world, fresh)
    );
    assert_eq!(world.restore_state(&saved), Err(StateError::WorldChanged));
    // The very same shape and mass are a change too: Jolt does not save shapes.
    let saved = world.save_state();
    world
        .body_mut(id)
        .unwrap()
        .set_shape(&shape, Some(5.0), Activation::DontActivate)
        .unwrap();
    assert_eq!(world.restore_state(&saved), Err(StateError::WorldChanged));
}

#[test]
fn set_shape_with_none_restores_the_shapes_own_mass() {
    let shape = cube_shape();
    let (mut world, id) = single(&shape, &BodySettings::new_dynamic().mass(2.0));
    world
        .body_mut(id)
        .unwrap()
        .set_shape(&shape, None, Activation::Activate)
        .unwrap();
    let (mut fresh_world, fresh) = single(&shape, &BodySettings::new_dynamic());
    assert_eq!(
        mass_response(&mut world, id),
        mass_response(&mut fresh_world, fresh)
    );
}

#[test]
fn set_shape_keeps_the_origin_and_moves_the_centre_of_mass() {
    let (mut world, id) = single(
        &cube_shape(),
        &BodySettings::new_dynamic()
            .position(RVec3::new(1.0, 0.0, 0.0))
            .angular_damping(0.0),
    );
    let off_centre =
        Shape::new_offset_center_of_mass(&cube_shape(), Vec3::new(0.5, 0.0, 0.0)).unwrap();
    let mut body = world.body_mut(id).unwrap();
    body.set_shape(&off_centre, None, Activation::Activate)
        .unwrap();
    assert_eq!(body.position(), RVec3::new(1.0, 0.0, 0.0));
    // Spinning about its centre of mass at x = 1.5 swings the origin around it.
    body.set_angular_velocity(Vec3::new(0.0, 0.0, 1.0)).unwrap();
    step(&mut world, 30);
    let p = world.body(id).unwrap().position();
    let radius = distance(p, RVec3::new(1.5, 0.0, 0.0));
    assert!((radius - 0.5).abs() < 1.0e-4, "{radius}");
    assert!(p.y < -0.1, "{p:?}");
}

#[test]
fn set_shape_keeps_the_allowed_dofs() {
    let (mut world, id) = single(
        &cube_shape(),
        &BodySettings::new_dynamic().allowed_dofs(AllowedDofs::PLANE_2D),
    );
    let mut body = world.body_mut(id).unwrap();
    body.set_shape(&lopsided(), Some(2.0), Activation::Activate)
        .unwrap();
    assert_eq!(body.allowed_dofs(), AllowedDofs::PLANE_2D);
    body.add_angular_impulse(Vec3::new(1.0, 1.0, 1.0)).unwrap();
    let w = body.angular_velocity();
    assert_eq!((w.x, w.y), (0.0, 0.0));
    assert!(w.z != 0.0);
}

/// A static 10 x 1 x 10 slab with its top at y = 0, and a cube resting asleep on it.
fn resting_cube(world: &mut PhysicsWorld) -> (BodyId, BodyId) {
    let slab = Shape::new_box(Vec3::new(5.0, 0.5, 5.0)).unwrap();
    let floor = world
        .create_body(
            &slab,
            &BodySettings::new_static().position(RVec3::new(0.0, -0.5, 0.0)),
        )
        .unwrap();
    let cube = add_cube(world, RVec3::new(0.0, 0.5, 0.0));
    for _ in 0..600 {
        if world.body(cube).unwrap().is_sleeping() {
            break;
        }
        step(world, 1);
    }
    assert!(world.body(cube).unwrap().is_sleeping());
    world.take_events();
    (floor, cube)
}

#[test]
fn a_growing_shape_pushes_a_resting_cube_up() {
    let mut world = world(GRAVITY, 1);
    world.set_event_settings(EventSettings::default().body_activation(true));
    let (floor, cube) = resting_cube(&mut world);
    let thick = Shape::new_box(Vec3::new(5.0, 0.8, 5.0)).unwrap();
    world
        .body_mut(floor)
        .unwrap()
        .set_shape(&thick, None, Activation::Activate)
        .unwrap();
    assert_eq!(
        world.take_events().activations,
        [ActivationEvent::Activated(cube)]
    );
    step(&mut world, 60);
    let y = world.body(cube).unwrap().position().y;
    assert!(y > 0.7, "{y}");
}

#[test]
fn a_shrinking_static_floor_wakes_the_cube_on_it() {
    let mut world = world(GRAVITY, 1);
    world.set_event_settings(EventSettings::default().body_activation(true));
    let (floor, cube) = resting_cube(&mut world);
    let thin = Shape::new_box(Vec3::new(5.0, 0.2, 5.0)).unwrap();
    world.take_events();
    world
        .body_mut(floor)
        .unwrap()
        .set_shape(&thin, None, Activation::Activate)
        .unwrap();
    assert_eq!(
        world.take_events().activations,
        [ActivationEvent::Activated(cube)]
    );
    step(&mut world, 30);
    // The thin slab's top is at y = -0.3, where the cube lands.
    let y = world.body(cube).unwrap().position().y;
    assert!((y - 0.2).abs() < 0.03, "{y}");
}

/// A sleeper resting within the speculative contact distance of the reshaped body is in Jolt's
/// contact range without touching its bounds; it wakes and falls onto the thinner slab.
#[test]
fn set_shape_wakes_a_sleeper_within_speculative_distance() {
    let mut world = world(GRAVITY, 1);
    world.set_event_settings(EventSettings::default().body_activation(true));
    let (floor, cube) = resting_cube(&mut world);
    let gap = 0.5 * world.speculative_contact_distance();
    let lifted = RVec3::new(0.0, 0.5 + Real::from(gap), 0.0);
    world
        .body_mut(cube)
        .unwrap()
        .set_position(lifted, Activation::DontActivate)
        .unwrap();
    assert!(world.body(cube).unwrap().is_sleeping());
    world.take_events();
    let thin = Shape::new_box(Vec3::new(5.0, 0.2, 5.0)).unwrap();
    world
        .body_mut(floor)
        .unwrap()
        .set_shape(&thin, None, Activation::DontActivate)
        .unwrap();
    assert_eq!(
        world.take_events().activations,
        [ActivationEvent::Activated(cube)]
    );
    step(&mut world, 30);
    // The thin slab's top is at y = -0.3, where the cube lands.
    let y = world.body(cube).unwrap().position().y;
    assert!((y - 0.2).abs() < 0.03, "{y}");
}

#[test]
fn set_shape_wakes_bodies_between_old_and_new_bounds() {
    let mut world = world(GRAVITY, 1);
    world.set_event_settings(EventSettings::default().body_activation(true));
    add_floor(&mut world);
    let post_at = |x| {
        let post = Shape::new_box(Vec3::new(0.5, 0.5, 0.5)).unwrap();
        Shape::new_compound(&[child(&post, Vec3::new(x, 0.5, 0.0), 0)]).unwrap()
    };
    let post = world
        .create_body(&post_at(-10.0), &BodySettings::new_static())
        .unwrap();
    // Touches neither post, but lies inside the box enclosing both.
    let cube = add_cube(&mut world, RVec3::new(0.0, 0.5, 0.0));
    fall_asleep(&mut world, cube);
    world.take_events();
    world
        .body_mut(post)
        .unwrap()
        .set_shape(&post_at(10.0), None, Activation::DontActivate)
        .unwrap();
    assert_eq!(
        world.take_events().activations,
        [ActivationEvent::Activated(cube)]
    );
}

#[test]
fn set_shape_wakes_the_same_bodies_whether_or_not_the_broad_phase_was_optimized() {
    let woken = |optimize: bool| {
        let mut world = world(GRAVITY, 1);
        world.set_event_settings(EventSettings::default().body_activation(true));
        let (floor, _) = resting_cube(&mut world);
        // A sleeping cube moved away from the floor: Jolt's broad phase may still hold its old
        // bounds until the next maintenance.
        let moved = add_cube(&mut world, RVec3::new(3.0, 0.5, 0.0));
        for _ in 0..600 {
            if world.body(moved).unwrap().is_sleeping() {
                break;
            }
            step(&mut world, 1);
        }
        world
            .body_mut(moved)
            .unwrap()
            .set_position(RVec3::new(30.0, 0.5, 0.0), Activation::DontActivate)
            .unwrap();
        if optimize {
            world.optimize_broad_phase();
        }
        world.take_events();
        let thin = Shape::new_box(Vec3::new(5.0, 0.2, 5.0)).unwrap();
        world
            .body_mut(floor)
            .unwrap()
            .set_shape(&thin, None, Activation::Activate)
            .unwrap();
        // Raw ids: the two runs are different worlds.
        let events = world.take_events().activations;
        events
            .iter()
            .map(|event| {
                (
                    matches!(event, ActivationEvent::Activated(_)),
                    event.body().to_raw(),
                )
            })
            .collect::<Vec<_>>()
    };
    let plain = woken(false);
    assert_eq!(plain.len(), 1);
    assert_eq!(plain, woken(true));
}

#[test]
fn set_shape_applies_the_creation_rules_per_motion_type() {
    let mut world = world(Vec3::ZERO, 1);
    let terrain = flat_height_field();
    let (vertices, triangles) = grid(2, 1.0, |_, _| 0.0);
    let (mesh, _) = Shape::new_mesh(&vertices, &triangles).unwrap();
    let tiny = Shape::new_sphere(1.0e-20).unwrap();
    let dynamic = add_cube(&mut world, RVec3::ZERO);
    let kinematic = world
        .create_body(
            &cube_shape(),
            &BodySettings::new_kinematic().position(RVec3::new(3.0, 0.0, 0.0)),
        )
        .unwrap();
    let movable = world
        .create_body(
            &cube_shape(),
            &BodySettings::new_static()
                .position(RVec3::new(6.0, 0.0, 0.0))
                .allow_dynamic_or_kinematic(true),
        )
        .unwrap();
    let sensor = world
        .create_body(
            &cube_shape(),
            &BodySettings::new_static()
                .position(RVec3::new(9.0, 0.0, 0.0))
                .sensor(true),
        )
        .unwrap();
    let plain = world
        .create_body(
            &cube_shape(),
            &BodySettings::new_static().position(RVec3::new(12.0, 0.0, 0.0)),
        )
        .unwrap();
    let saved = world.save_state();
    let refused: [(BodyId, &Shape, Option<f32>); 12] = [
        (dynamic, &terrain, Some(1.0)),
        (kinematic, &terrain, Some(1.0)),
        (movable, &terrain, Some(1.0)),
        (dynamic, &mesh, Some(1.0)),
        (kinematic, &mesh, None),
        (movable, &mesh, None),
        (dynamic, &tiny, None),
        (kinematic, &tiny, None),
        (dynamic, &cube_shape(), Some(limits::MIN_MASS / 2.0)),
        (plain, &cube_shape(), Some(limits::MAX_MASS * 2.0)),
        (sensor, &mesh, None),
        (sensor, &terrain, None),
    ];
    for (id, shape, mass) in refused {
        let mut before = Vec::new();
        record_body(&world, id, &mut before);
        assert!(
            invalid(
                world
                    .body_mut(id)
                    .unwrap()
                    .set_shape(shape, mass, Activation::Activate)
            ),
            "{id:?} {mass:?}"
        );
        let mut after = Vec::new();
        record_body(&world, id, &mut after);
        assert_eq!(after, before);
    }
    world.restore_state(&saved).unwrap();
    // A plain static body takes static-only shapes; a kinematic one a mesh with a mass.
    world
        .body_mut(plain)
        .unwrap()
        .set_shape(&terrain, None, Activation::Activate)
        .unwrap();
    world
        .body_mut(kinematic)
        .unwrap()
        .set_shape(&mesh, Some(10.0), Activation::Activate)
        .unwrap();
    step(&mut world, 5);
}

#[test]
fn set_shape_refuses_pending_forces() {
    let (mut world, id) = single(&cube_shape(), &BodySettings::new_dynamic());
    let mut body = world.body_mut(id).unwrap();
    body.add_force(Vec3::new(1.0, 0.0, 0.0)).unwrap();
    assert!(invalid(body.set_shape(
        &lopsided(),
        None,
        Activation::Activate
    )));
    body.reset_forces();
    body.add_torque(Vec3::new(0.0, 1.0, 0.0)).unwrap();
    assert!(invalid(body.set_shape(
        &lopsided(),
        None,
        Activation::Activate
    )));
    body.reset_forces();
    body.set_shape(&lopsided(), None, Activation::Activate)
        .unwrap();
}

#[test]
fn set_shape_accepts_dynamic_bodies_that_every_constraint_kind_uses() {
    let other = lopsided();
    let mut world = world(Vec3::ZERO, 1);
    let first = add_cube(&mut world, RVec3::ZERO);
    let second = add_cube(&mut world, RVec3::new(1.5, 0.0, 0.0));
    let created = create_every_kind(&mut world, first, second);
    assert!(created.iter().all(Result::is_ok), "{created:?}");
    for id in [first, second] {
        let mut body = world.body_mut(id).unwrap();
        assert_eq!(body.check_shape(&other, None), Ok(()));
        body.set_shape(&other, None, Activation::Activate).unwrap();
    }
    step(&mut world, 30);
    for id in [first, second] {
        assert_finite(&world, id);
    }
}

/// A static anchor and a dynamic sphere of radius 1 below it, held by a point constraint 1 m
/// above the sphere's centre.
fn ball_on_a_point(world: &mut PhysicsWorld) -> (BodyId, ConstraintId<PointConstraint>) {
    let anchor = world
        .create_body(
            &Shape::new_sphere(0.5).unwrap(),
            &BodySettings::new_static().position(RVec3::new(0.0, 3.0, 0.0)),
        )
        .unwrap();
    let ball = world
        .create_body(
            &Shape::new_sphere(1.0).unwrap(),
            &BodySettings::new_dynamic(),
        )
        .unwrap();
    let point = PointConstraintSettings::new(RVec3::new(0.0, 1.0, 0.0));
    let joint = world.create_constraint(anchor, ball, &point).unwrap();
    (ball, joint)
}

#[test]
fn set_shape_refuses_a_shape_that_breaks_a_constraints_lever_arm_check() {
    // A sphere's lever-arm ratio at 1 m from its centre is 5 / r²: 5 for the radius of 1 m,
    // 12500 above limits::MAX_LEVER_ARM_RATIO for 2 cm, 20 for half a metre.
    let mut world = world(Vec3::ZERO, 1);
    let (ball, _) = ball_on_a_point(&mut world);
    let pebble = Shape::new_sphere(0.02).unwrap();
    let mut body = world.body_mut(ball).unwrap();
    assert!(invalid(body.check_shape(&pebble, None)));
    let inertia = body.inverse_inertia();
    assert!(invalid(body.set_shape(&pebble, None, Activation::Activate)));
    assert_eq!(body.inverse_inertia(), inertia);
    let half = Shape::new_sphere(0.5).unwrap();
    assert_eq!(body.check_shape(&half, None), Ok(()));
    body.set_shape(&half, None, Activation::Activate).unwrap();
}

/// Whether `result` is the refusal of a constraint's lever-arm check.
fn lever_refused(result: Result<(), BodyError>) -> bool {
    matches!(result, Err(BodyError::InvalidValue(rule)) if rule.contains("lever-arm"))
}

/// A sphere of radius `radius` whose centre lies `offset` along x from the body origin.
fn offset_sphere(radius: f32, offset: f32) -> Shape {
    let ball = Shape::new_sphere(radius).unwrap();
    Shape::new_compound(&[CompoundChild {
        shape: &ball,
        position: Vec3::new(offset, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        user_data: 0,
    }])
    .unwrap()
}

#[test]
fn moving_the_centre_of_mass_alone_can_break_a_constraints_lever_arm_check() {
    // A sphere of radius 0.1 m held 1.3 m from its centre has the ratio 5 · 1.3² / 0.01 = 845.
    // The same sphere 0.3 m further from the point has 1280, above
    // limits::MAX_LEVER_ARM_RATIO, though its mass and inertia about the centre are the same;
    // 0.3 m nearer, it has 500.
    let mut world = world(Vec3::ZERO, 1);
    let anchor = world
        .create_body(
            &Shape::new_sphere(0.1).unwrap(),
            &BodySettings::new_static().position(RVec3::new(-3.0, 0.0, 0.0)),
        )
        .unwrap();
    let ball = world
        .create_body(&offset_sphere(0.1, 0.0), &BodySettings::new_dynamic())
        .unwrap();
    let point = PointConstraintSettings::new(RVec3::new(-1.3, 0.0, 0.0));
    world.create_constraint(anchor, ball, &point).unwrap();
    let mut body = world.body_mut(ball).unwrap();
    let away = offset_sphere(0.1, 0.3);
    assert!(lever_refused(body.check_shape(&away, None)));
    assert!(lever_refused(body.set_shape(
        &away,
        None,
        Activation::Activate
    )));
    assert_eq!(body.center_of_mass_position(), RVec3::ZERO);
    let near = offset_sphere(0.1, -0.3);
    assert_eq!(body.check_shape(&near, None), Ok(()));
    body.set_shape(&near, None, Activation::Activate).unwrap();
}

#[test]
fn a_constrained_body_with_locked_axes_changes_shape_and_keeps_to_its_plane() {
    // A 2D pendulum: a cube in the XY plane on a hinge about z, with a velocity motor whose
    // default spring does not fit the locked body but is unused out of position mode.
    let mut world = world(GRAVITY, 1);
    let anchor = world
        .create_body(
            &Shape::new_box(Vec3::new(0.5, 0.5, 0.5)).unwrap(),
            &BodySettings::new_static().position(RVec3::new(0.0, 3.0, 0.0)),
        )
        .unwrap();
    let bob = add_locked_cube(&mut world, RVec3::new(1.5, 3.0, 0.0), AllowedDofs::PLANE_2D);
    let z = Vec3::new(0.0, 0.0, 1.0);
    let hinge = world
        .create_constraint(
            anchor,
            bob,
            &HingeConstraintSettings::new(RVec3::new(0.75, 3.0, 0.0), z, Vec3::new(1.0, 0.0, 0.0)),
        )
        .unwrap();
    let mut joint = world.constraint_mut(hinge).unwrap();
    joint.set_motor_state(MotorState::Velocity).unwrap();
    joint.set_target_angular_velocity(-1.0).unwrap();
    step(&mut world, 10);
    // A larger box: the check bounds the locked body by its whole inverse inertia trace.
    let mut body = world.body_mut(bob).unwrap();
    let larger = Shape::new_box(Vec3::new(0.6, 0.4, 0.5)).unwrap();
    assert_eq!(body.check_shape(&larger, None), Ok(()));
    body.set_shape(&larger, None, Activation::Activate).unwrap();
    assert_eq!(body.allowed_dofs(), AllowedDofs::PLANE_2D);
    // A thin rod, whose inverse inertia about its axis makes the trace about 7500 / m, is
    // refused: 0.75² of that is above limits::MAX_LEVER_ARM_RATIO.
    let rod = Shape::new_box(Vec3::new(0.5, 0.02, 0.02)).unwrap();
    assert!(lever_refused(body.set_shape(
        &rod,
        None,
        Activation::Activate
    )));
    for _ in 0..60 {
        step(&mut world, 1);
        let body = world.body(bob).unwrap();
        let (p, q) = (body.position(), body.rotation());
        assert_eq!(p.z, 0.0);
        assert_eq!((q.x, q.y), (0.0, 0.0));
        // The point stays 0.75 m from the bob's origin.
        let arm = distance(p, RVec3::new(0.75, 3.0, 0.0));
        assert!((arm - 0.75).abs() < 0.02, "{arm}");
    }
}

#[test]
fn set_shape_with_mass_and_inertia_checks_a_constrained_bodys_lever_arms() {
    // The ball is held 1 m from its centre. With 1 kg and three equal moments `i`, the ratio
    // there is 2 / i: 2000, above limits::MAX_LEVER_ARM_RATIO, for i = 1e-3 kg·m², and 20 for
    // i = 0.1 kg·m².
    let mut world = world(Vec3::ZERO, 1);
    let (ball, _) = ball_on_a_point(&mut world);
    let shape = Shape::new_sphere(0.8).unwrap();
    let mut body = world.body_mut(ball).unwrap();
    let small = Inertia::Principal(Vec3::new(1.0e-3, 1.0e-3, 1.0e-3));
    assert!(lever_refused(
        body.check_shape_with_mass_and_inertia(&shape, 1.0, small)
    ));
    let inverse = body.inverse_inertia();
    assert!(lever_refused(body.set_shape_with_mass_and_inertia(
        &shape,
        1.0,
        small,
        Activation::Activate
    )));
    assert_eq!(body.inverse_inertia(), inverse);
    let provided = Inertia::Principal(Vec3::new(0.1, 0.1, 0.1));
    assert_eq!(
        body.check_shape_with_mass_and_inertia(&shape, 1.0, provided),
        Ok(())
    );
    body.set_shape_with_mass_and_inertia(&shape, 1.0, provided, Activation::Activate)
        .unwrap();
    let inverse = body.inverse_inertia().unwrap();
    assert_eq!([inverse[0][0], inverse[1][1], inverse[2][2]], [10.0; 3]);
}

#[test]
fn a_constrained_dynamic_body_keeps_hanging_from_its_point_after_a_shape_change() {
    let mut world = world(GRAVITY, 1);
    let (ball, _) = ball_on_a_point(&mut world);
    // A shape whose centre of mass lies 0.3 m off the origin to the side: the body swings
    // about the point, which stays where it was, 1 m above the origin in the body's frame and
    // √1.09 m from the new centre of mass.
    let ball_shape = Shape::new_sphere(0.6).unwrap();
    let shifted = Shape::new_compound(&[CompoundChild {
        shape: &ball_shape,
        position: Vec3::new(0.3, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        user_data: 0,
    }])
    .unwrap();
    world
        .body_mut(ball)
        .unwrap()
        .set_shape(&shifted, None, Activation::Activate)
        .unwrap();
    let pivot = RVec3::new(0.0, 1.0, 0.0);
    let mut lowest = f64::INFINITY;
    for _ in 0..120 {
        step(&mut world, 5);
        let centre = world.body(ball).unwrap().center_of_mass_position();
        assert!(
            (distance(centre, pivot) - 1.09f64.sqrt()).abs() < 1e-2,
            "{centre:?}"
        );
        lowest = lowest.min(Real::into(centre.y));
    }
    // It swings through the bottom, where the centre hangs straight below the point.
    assert!((lowest - (1.0 - 1.09f64.sqrt())).abs() < 1e-2, "{lowest}");
}

#[test]
fn set_shape_refuses_owned_bodies() {
    let other = lopsided();
    let (mut world, layers) = ragdoll_world(1);
    let ragdoll = world
        .create_ragdoll(
            &humanoid_settings(layers.ragdoll),
            None,
            Activation::Activate,
        )
        .unwrap();
    let part = world.ragdoll(ragdoll).unwrap().body_ids()[0];
    let capsule = Shape::new_capsule(0.7, 0.4).unwrap();
    let character = world
        .create_character(
            &CharacterSettings::new(&capsule).inner_body(Some(InnerBody {
                shape: &capsule,
                object_layer: layers.ragdoll,
            })),
            RVec3::new(5.0, 1.0, 0.0),
            Quat::IDENTITY,
        )
        .unwrap();
    let inner = world.character(character).unwrap().inner_body().unwrap();
    let cloth = add_cloth(&mut world, RVec3::new(-5.0, 1.0, 0.0), Quat::IDENTITY);
    let saved = world.save_state();
    for (id, error) in [
        (part, BodyError::OwnedByRagdoll(part)),
        (inner, BodyError::OwnedByCharacter(inner)),
        (cloth, BodyError::NotRigidBody(cloth)),
    ] {
        assert_eq!(
            world
                .body_mut(id)
                .unwrap()
                .set_shape(&other, None, Activation::Activate),
            Err(error)
        );
    }
    world.restore_state(&saved).unwrap();

    let (mut world, layers) = car_world(GRAVITY, 1);
    let (chassis, _) = add_car(
        &mut world,
        &layers,
        RVec3::new(0.0, 2.0, 0.0),
        Quat::IDENTITY,
    );
    assert_eq!(
        world
            .body_mut(chassis)
            .unwrap()
            .set_shape(&other, None, Activation::Activate),
        Err(BodyError::UsedByVehicle(chassis))
    );
}

#[test]
fn a_dropped_shape_lives_on_in_its_body() {
    let mut world = world(GRAVITY, 1);
    add_floor(&mut world);
    let cube = add_cube(&mut world, RVec3::new(0.0, 3.0, 0.0));
    {
        let ball = Shape::new_sphere(0.7).unwrap();
        world
            .body_mut(cube)
            .unwrap()
            .set_shape(&ball, None, Activation::Activate)
            .unwrap();
    }
    step(&mut world, 120);
    let y = world.body(cube).unwrap().position().y;
    assert!((y - 0.7).abs() < 0.03, "{y}");
    let hit = world
        .cast_ray(
            &RayCast::new(RVec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -10.0, 0.0)),
            &QueryFilter::new(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.body, cube);
}
