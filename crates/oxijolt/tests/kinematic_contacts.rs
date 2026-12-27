//! Contacts of kinematic bodies with static and kinematic bodies (Jolt
//! `mCollideKinematicVsNonDynamic`): the switch at creation and at run time, what it reports,
//! and the shapes it refuses.

mod common;

use std::sync::{Arc, Mutex};

use common::controls::*;
use common::events::add_cloth;
use common::meshes::flat_grid;
use common::*;
use oxijolt::*;

/// A kinematic cube at `(-4, 0, z)` moving at 3 m/s along +X.
fn crossing(z: Real) -> BodySettings {
    BodySettings::new_kinematic()
        .position(RVec3::new(-4.0, 0.0, z))
        .linear_velocity(Vec3::new(3.0, 0.0, 0.0))
}

/// A static cube at `(0, 0, z)`.
fn wall(z: Real) -> BodySettings {
    BodySettings::new_static().position(RVec3::new(0.0, 0.0, z))
}

#[test]
fn a_kinematic_body_with_the_switch_reports_static_and_kinematic_bodies() {
    let mut world = world(Vec3::ZERO, 1);
    world.set_event_settings(EventSettings::default().contacts(true));
    let cube = cube_shape();
    let plain_wall = world.create_body(&cube, &wall(0.0)).unwrap();
    let plain = world.create_body(&cube, &crossing(0.0)).unwrap();
    let switched_wall = world.create_body(&cube, &wall(6.0)).unwrap();
    let switched = world
        .create_body(&cube, &crossing(6.0).collide_kinematic_vs_non_dynamic(true))
        .unwrap();
    // A kinematic body at rest in the path of the switched one, without the switch itself.
    let parked = world
        .create_body(
            &cube,
            &BodySettings::new_kinematic().position(RVec3::new(4.0, 0.0, 6.0)),
        )
        .unwrap();
    assert!(!world
        .body(plain)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());
    assert!(world
        .body(switched)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());

    let events = contact_events(&mut world, 240);
    assert!(sensor_contacts(&events, plain, plain_wall).is_empty());
    let kinds = contact_kinds(&events, switched, switched_wall);
    assert!(kinds.starts_with('a') && kinds.ends_with('r'), "{kinds}");
    let kinds = contact_kinds(&events, switched, parked);
    assert!(kinds.starts_with('a') && kinds.ends_with('r'), "{kinds}");
    // Ordinary contacts, which move neither body: both kept their course.
    assert!(sensor_contacts(&events, switched, switched_wall)
        .iter()
        .filter_map(|(_, settings)| *settings)
        .all(|settings| !settings.is_sensor()));
    let moved = world.body(switched).unwrap();
    assert_eq!(moved.linear_velocity(), Vec3::new(3.0, 0.0, 0.0));
    assert_eq!(moved.position().z, 6.0);
    assert_eq!(
        world.body(parked).unwrap().position(),
        RVec3::new(4.0, 0.0, 6.0)
    );
}

#[test]
fn the_switch_on_a_static_body_reports_kinematic_bodies() {
    let mut world = world(Vec3::ZERO, 1);
    world.set_event_settings(EventSettings::default().contacts(true));
    let cube = cube_shape();
    let switched_wall = world
        .create_body(&cube, &wall(0.0).collide_kinematic_vs_non_dynamic(true))
        .unwrap();
    let kinematic = world.create_body(&cube, &crossing(0.0)).unwrap();
    let events = contact_events(&mut world, 150);
    let kinds = contact_kinds(&events, switched_wall, kinematic);
    assert!(kinds.starts_with('a') && kinds.ends_with('r'), "{kinds}");
}

/// Records the bodies of every contact Jolt adds.
#[derive(Default)]
struct Recorder {
    added: Mutex<Vec<(BodyId, BodyId)>>,
}

impl ContactListener for Recorder {
    fn contact_added(&self, manifold: &ContactManifold, _: &mut ContactSettings) {
        let pair = manifold.pair;
        self.added.lock().unwrap().push((pair.body1, pair.body2));
    }
}

#[test]
fn a_contact_listener_sees_the_kinematic_contact() {
    let mut world = world(Vec3::ZERO, 1);
    let cube = cube_shape();
    let static_wall = world.create_body(&cube, &wall(0.0)).unwrap();
    let kinematic = world
        .create_body(&cube, &crossing(0.0).collide_kinematic_vs_non_dynamic(true))
        .unwrap();
    let recorder = Arc::new(Recorder::default());
    world.set_contact_listener(Some(recorder.clone()));
    step(&mut world, 150);
    let added = recorder.added.lock().unwrap();
    assert!(
        added.contains(&(static_wall, kinematic)) || added.contains(&(kinematic, static_wall)),
        "{added:?}"
    );
}

#[test]
fn the_switch_changes_at_run_time() {
    let mut world = world(Vec3::ZERO, 1);
    world.set_event_settings(EventSettings::default().contacts(true));
    let cube = cube_shape();
    let static_wall = world.create_body(&cube, &wall(0.0)).unwrap();
    let kinematic = world.create_body(&cube, &crossing(0.0)).unwrap();
    // Halfway in, without the switch: no contact.
    let events = contact_events(&mut world, 75);
    assert!(sensor_contacts(&events, kinematic, static_wall).is_empty());

    let mut body = world.body_mut(kinematic).unwrap();
    body.set_collide_kinematic_vs_non_dynamic(true).unwrap();
    assert!(body.collide_kinematic_vs_non_dynamic());
    let events = contact_events(&mut world, 5);
    assert_eq!(contact_kinds(&events, kinematic, static_wall), "a");

    world
        .body_mut(kinematic)
        .unwrap()
        .set_collide_kinematic_vs_non_dynamic(false)
        .unwrap();
    assert!(!world
        .body(kinematic)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());
    let events = contact_events(&mut world, 5);
    assert_eq!(contact_kinds(&events, kinematic, static_wall), "r");
}

#[track_caller]
fn refused<T: std::fmt::Debug>(result: Result<T, BodyError>) {
    assert!(
        matches!(result, Err(BodyError::InvalidValue(_))),
        "{result:?}"
    );
}

#[test]
fn the_switch_refuses_shapes_for_static_bodies_only() {
    let mut world = world(Vec3::ZERO, 1);
    let mesh = flat_grid(2, 1.0);
    let height_field = flat_height_field();
    let cube = cube_shape();
    // Jolt cannot collide a mesh with a mesh or a heightfield, which a kinematic body with a
    // mesh would meet through a switched static or kinematic body.
    for settings in [
        BodySettings::new_static(),
        BodySettings::new_static()
            .allow_dynamic_or_kinematic(true)
            .mass(10.0),
        BodySettings::new_kinematic().mass(10.0),
    ] {
        let switched = settings.clone().collide_kinematic_vs_non_dynamic(true);
        refused(world.check_body(&mesh, &switched));
        refused(world.create_body(&mesh, &switched));
        world.check_body(&mesh, &settings).unwrap();
    }
    refused(world.create_body(
        &height_field,
        &BodySettings::new_static().collide_kinematic_vs_non_dynamic(true),
    ));
    let compound = Shape::new_compound(&[
        child(&cube, Vec3::ZERO, 0),
        child(&mesh, Vec3::new(0.0, -2.0, 0.0), 1),
    ])
    .unwrap();
    refused(world.create_body(
        &compound,
        &BodySettings::new_static().collide_kinematic_vs_non_dynamic(true),
    ));
    assert_eq!(world.body_count(), 0);

    // At run time: a static mesh cannot take the switch, a switched body cannot take a mesh.
    let ground = world
        .create_body(&mesh, &BodySettings::new_static())
        .unwrap();
    refused(
        world
            .body_mut(ground)
            .unwrap()
            .set_collide_kinematic_vs_non_dynamic(true),
    );
    assert!(!world
        .body(ground)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());
    let switched = world
        .create_body(
            &cube,
            &BodySettings::new_static().collide_kinematic_vs_non_dynamic(true),
        )
        .unwrap();
    let mut body = world.body_mut(switched).unwrap();
    refused(body.check_shape(&mesh, None));
    refused(body.set_shape(&mesh, None, Activation::DontActivate));
    assert!(body.collide_kinematic_vs_non_dynamic());
    // Switched off, the body takes the mesh.
    body.set_collide_kinematic_vs_non_dynamic(false).unwrap();
    body.set_shape(&mesh, None, Activation::DontActivate)
        .unwrap();
}

#[test]
fn a_soft_body_has_no_switch() {
    let mut world = world(Vec3::ZERO, 1);
    let cloth = add_cloth(&mut world, RVec3::ZERO, Quat::IDENTITY);
    assert!(!world
        .body(cloth)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());
    assert_eq!(
        world
            .body_mut(cloth)
            .unwrap()
            .set_collide_kinematic_vs_non_dynamic(true),
        Err(BodyError::NotRigidBody(cloth))
    );
    assert!(!world
        .body(cloth)
        .unwrap()
        .collide_kinematic_vs_non_dynamic());
}
