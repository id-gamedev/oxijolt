//! Wheeled vehicles: wheel contacts against known geometry, driver input, gravity override,
//! sleep policy, lifecycle guards, and the acceptance drive over terrain.

mod common;

use common::math::{f3, rotate, v3};
use common::vehicle::*;
use common::*;
use oxijolt::*;

/// The three tester kinds on the probe layer: ray, sphere of radius 0.2, cylinder.
fn testers(layers: &CarLayers) -> [VehicleCollisionTester; 3] {
    [
        VehicleCollisionTester::ray(layers.probe),
        VehicleCollisionTester::cast_sphere(layers.probe, 0.2),
        VehicleCollisionTester::cast_cylinder(layers.probe),
    ]
}

/// A static ground whose surface is the plane y = 0: a box floor or the flat heightfield.
fn add_ground(world: &mut PhysicsWorld, layers: &CarLayers, height_field: bool) -> BodyId {
    let (shape, position) = if height_field {
        (flat_height_field(), RVec3::ZERO)
    } else {
        (
            Shape::new_box(Vec3::new(20.0, 1.0, 20.0)).unwrap(),
            RVec3::new(0.0, -1.0, 0.0),
        )
    };
    world
        .create_body(
            &shape,
            &BodySettings::new_static()
                .position(position)
                .object_layer(layers.ground),
        )
        .unwrap()
}

/// A level test car whose wheel attachment points are `attachment_height` above y = 0, with
/// `tester`, stepped once in a world without gravity. Returns the world, the chassis, the
/// vehicle and the chassis pose before the step.
fn car_stepped_once(
    tester_index: usize,
    height_field: bool,
    attachment_height: f32,
) -> (PhysicsWorld, BodyId, BodyId, VehicleId, RVec3, Quat) {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    let ground = add_ground(&mut world, &layers, height_field);
    let origin_height = attachment_height - WHEEL_POSITIONS[0].y;
    let body = chassis_settings(
        &layers,
        RVec3::new(0.0, origin_height as Real, 0.0),
        Quat::IDENTITY,
    );
    let (chassis, car) = add_car_with(&mut world, &body, testers(&layers)[tester_index]);
    let before = world.body(chassis).unwrap();
    let (position, rotation) = (before.position(), before.rotation());
    assert!(world.step(DT).unwrap().is_complete());
    (world, ground, chassis, car, position, rotation)
}

#[test]
fn wheel_contacts_match_the_ground_geometry() {
    for height_field in [false, true] {
        for tester in 0..3 {
            let case = format!("tester {tester}, height field {height_field}");
            let (world, ground, _, car, p0, rotation) =
                car_stepped_once(tester, height_field, WHEEL_RADIUS + 0.4);
            let vehicle = world.vehicle(car).unwrap();
            assert_eq!(vehicle.wheel_count(), 4);
            assert_eq!(vehicle.wheel(4), None);
            for (index, wheel) in vehicle.wheels().into_iter().enumerate() {
                let contact = wheel
                    .contact
                    .unwrap_or_else(|| panic!("{case}: wheel {index}"));
                // The suspension starts at the attachment point and runs along the rotated
                // suspension direction; the ground is the plane y = 0.
                let offset = rotate(rotation, f3(WHEEL_POSITIONS[index]));
                let origin = [
                    v3(p0)[0] + offset[0],
                    v3(p0)[1] + offset[1],
                    v3(p0)[2] + offset[2],
                ];
                let direction = rotate(rotation, [0.0, -1.0, 0.0]);
                let distance = origin[1] / -direction[1];
                // Ray: ray_length * f - r; sphere: cast_length * f + R - r; cylinder: max * f.
                // For a vertical suspension over a plane each is the distance minus the wheel
                // radius.
                let expected = distance - f64::from(WHEEL_RADIUS);
                // A tester that stopped skipping the vehicle's own chassis reports it here.
                assert_eq!(contact.body, ground, "{case}");
                let normal = f3(contact.normal);
                assert!(
                    normal[0].abs() < 1e-4
                        && (normal[1] - 1.0).abs() < 1e-4
                        && normal[2].abs() < 1e-4,
                    "{case}: wheel {index} normal {normal:?}"
                );
                let position = v3(contact.position);
                assert!(
                    position[1].abs() < 1e-3,
                    "{case}: wheel {index} at {position:?}"
                );
                assert!(
                    (f64::from(wheel.suspension_length) - expected).abs() < 1e-3,
                    "{case}: wheel {index} length {} expected {expected}",
                    wheel.suspension_length
                );
                assert!(!wheel.hit_hard_point, "{case}: wheel {index}");
                let horizontal = |axis: usize| (position[axis] - origin[axis]).abs();
                if tester == 2 {
                    // The cylinder touches along its axle, anywhere across its width.
                    assert!(
                        horizontal(0) <= f64::from(WHEEL_WIDTH) / 2.0 + 1e-3,
                        "{case}: wheel {index} at {position:?}, origin {origin:?}"
                    );
                } else {
                    assert!(
                        horizontal(0) < 1e-3 && horizontal(2) < 1e-3,
                        "{case}: wheel {index} at {position:?}, origin {origin:?}"
                    );
                }
            }

            // Out of reach: attachment 1.75 above the ground, the wheels reach 0.85.
            let (world, _, _, car, _, _) = car_stepped_once(tester, height_field, 1.75);
            for wheel in world.vehicle(car).unwrap().wheels() {
                assert_eq!(wheel.contact, None, "{case}");
                assert_eq!(wheel.suspension_length, SUSPENSION_MAX, "{case}");
            }
        }
    }
}

#[test]
fn a_scaled_car_touches_the_ground_where_its_scaled_wheels_reach() {
    const SCALE: f32 = 2.5;
    for tester in 0..3 {
        let (mut world, layers) = car_world(Vec3::ZERO, 1);
        add_ground(&mut world, &layers, false);
        // The unscaled car's attachment points 0.75 above the ground, scaled with the car.
        let origin_height = SCALE * (WHEEL_RADIUS + 0.4 - WHEEL_POSITIONS[0].y);
        let chassis = world
            .create_body(
                &Shape::new_scaled(&chassis_shape(), Vec3::new(SCALE, SCALE, SCALE)).unwrap(),
                &chassis_settings(
                    &layers,
                    RVec3::new(0.0, origin_height as Real, 0.0),
                    Quat::IDENTITY,
                ),
            )
            .unwrap();
        let settings = car_settings(testers(&layers)[tester])
            .scaled(SCALE)
            .unwrap();
        let car = world.create_wheeled_vehicle(chassis, &settings).unwrap();
        assert!(world.step(DT).unwrap().is_complete());
        for (index, wheel) in world.vehicle(car).unwrap().wheels().into_iter().enumerate() {
            // The attachment point is SCALE * 0.75 above the ground and the wheel radius
            // SCALE * 0.35, which leaves SCALE * 0.4 of suspension.
            let expected = SCALE * 0.4;
            assert!(wheel.contact.is_some(), "tester {tester}: wheel {index}");
            assert!(
                (wheel.suspension_length - expected).abs() < 1e-3,
                "tester {tester}: wheel {index} length {} expected {expected}",
                wheel.suspension_length
            );
        }
    }
}

#[test]
fn start_overlap_reports_a_hard_point_without_depth() {
    // A heightfield is a surface, not a solid, so a wheel under it is not inside anything; the
    // start overlap is shown on the box floor.
    for tester in 0..3 {
        let (world, ground, _, car, _, _) = car_stepped_once(tester, false, -0.1);
        for (index, wheel) in world.vehicle(car).unwrap().wheels().into_iter().enumerate() {
            let contact = wheel
                .contact
                .unwrap_or_else(|| panic!("tester {tester}: wheel {index}"));
            assert_eq!(contact.body, ground);
            assert_eq!(
                wheel.suspension_length, 0.0,
                "tester {tester}: wheel {index}"
            );
            assert!(wheel.hit_hard_point, "tester {tester}: wheel {index}");
        }
    }
}

#[test]
fn start_overlap_depth_comes_from_collide_shape() {
    let (world, ground, chassis, car, p0, _) = car_stepped_once(0, false, -0.1);
    let layers = [ObjectLayer::new(0), ObjectLayer::new(1)];
    assert_eq!(
        world
            .vehicle(car)
            .unwrap()
            .collision_tester()
            .object_layer(),
        ObjectLayer::new(2)
    );
    let wheel = Shape::new_sphere(WHEEL_RADIUS).unwrap();
    let attachment = WHEEL_POSITIONS[0];
    let position = RVec3::new(
        p0.x + attachment.x as Real,
        p0.y + attachment.y as Real,
        p0.z + attachment.z as Real,
    );
    // The layers the probe layer collides with, without the chassis: the same bodies the
    // tester sees.
    let filter = QueryFilter::new()
        .object_layers(&layers)
        .exclude_body(chassis);
    let hits = world
        .collide_shape(
            &CollideShape::new(&wheel, position, Quat::IDENTITY),
            &filter,
        )
        .unwrap();
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].body, ground);
    // The sphere's centre is 0.1 below the floor top, so it overlaps by 0.35 + 0.1.
    assert!(
        (hits[0].penetration_depth - 0.45).abs() < 1e-2,
        "{:?}",
        hits[0]
    );
}

/// A car on a box floor under the override gravity, settled for 30 ticks.
fn settled_car() -> (PhysicsWorld, BodyId, VehicleId) {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    add_ground(&mut world, &layers, false);
    let (chassis, car) = add_car(
        &mut world,
        &layers,
        RVec3::new(0.0, 0.9, 0.0),
        Quat::IDENTITY,
    );
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    step(&mut world, 30);
    (world, chassis, car)
}

fn drive(world: &mut PhysicsWorld, car: VehicleId, input: DriverInput, ticks: usize) {
    world
        .vehicle_mut(car)
        .unwrap()
        .set_driver_input(input)
        .unwrap();
    step(world, ticks);
}

fn throttle(right: f32) -> DriverInput {
    DriverInput {
        forward: 1.0,
        right,
        ..DriverInput::default()
    }
}

#[test]
fn driver_input_drives_steers_and_brakes() {
    let (mut world, chassis, car) = settled_car();
    drive(&mut world, car, throttle(0.0), 120);
    let body = world.body(chassis).unwrap();
    let position = v3(body.position());
    assert!(position[2] > 2.0, "{position:?}");
    assert!(position[0].abs() < 0.5, "{position:?}");
    assert!(world.vehicle(car).unwrap().current_gear() >= 1);
    assert!(world.vehicle(car).unwrap().engine_rpm() > 1000.0);
    assert_eq!(world.vehicle(car).unwrap().driver_input(), throttle(0.0));

    let brake = DriverInput {
        brake: 1.0,
        ..DriverInput::default()
    };
    world
        .vehicle_mut(car)
        .unwrap()
        .set_driver_input(brake)
        .unwrap();
    let stopped = (0..180).any(|_| {
        step(&mut world, 1);
        length(world.body(chassis).unwrap().linear_velocity()) < 0.1
    });
    assert!(
        stopped,
        "{:?}",
        world.body(chassis).unwrap().linear_velocity()
    );

    // Steering right bends the path toward the vehicle's right, −X for forward +Z.
    let (mut world, chassis, car) = settled_car();
    drive(&mut world, car, throttle(1.0), 120);
    let position = v3(world.body(chassis).unwrap().position());
    assert!(position[0] < -1.0, "{position:?}");
    let steer = world.vehicle(car).unwrap().wheel(0).unwrap().steer_angle;
    assert!(
        steer < 0.0,
        "steering right is a negative steer angle: {steer}"
    );

    let invalid = [
        DriverInput {
            forward: 1.5,
            ..DriverInput::default()
        },
        DriverInput {
            right: f32::NAN,
            ..DriverInput::default()
        },
        DriverInput {
            brake: -0.1,
            ..DriverInput::default()
        },
        DriverInput {
            hand_brake: 2.0,
            ..DriverInput::default()
        },
    ];
    for input in invalid {
        assert!(matches!(
            world.vehicle_mut(car).unwrap().set_driver_input(input),
            Err(VehicleError::InvalidValue(_))
        ));
    }
}

#[test]
fn braking_at_the_smallest_step_stays_finite() {
    let (mut world, chassis, car) = settled_car();
    drive(&mut world, car, throttle(0.0), 30);
    let brake = DriverInput {
        brake: 1.0,
        ..DriverInput::default()
    };
    world
        .vehicle_mut(car)
        .unwrap()
        .set_driver_input(brake)
        .unwrap();
    // The brake-lock torque is `|w| * inertia / dt`, largest at the smallest step.
    assert!(world
        .step(PhysicsWorld::MIN_DELTA_TIME)
        .unwrap()
        .is_complete());
    let body = world.body(chassis).unwrap();
    let position: [Real; 3] = body.position().into();
    let rotation: [f32; 4] = body.rotation().into();
    assert!(
        position.iter().all(|value| value.is_finite()),
        "{position:?}"
    );
    assert!(
        rotation.iter().all(|value| value.is_finite()),
        "{rotation:?}"
    );
    for wheel in world.vehicle(car).unwrap().wheels() {
        assert!(wheel.angular_velocity.is_finite(), "{wheel:?}");
    }
}

#[test]
fn gravity_override_replaces_world_gravity() {
    let (mut world, layers) = car_world(Vec3::new(0.0, -5.0, 0.0), 1);
    let body =
        chassis_settings(&layers, RVec3::new(0.0, 50.0, 0.0), Quat::IDENTITY).gravity_factor(1.0);
    let (chassis, car) = add_car_with(&mut world, &body, VehicleCollisionTester::ray(layers.probe));
    assert_eq!(world.vehicle(car).unwrap().gravity(), None);
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    assert!(matches!(
        world
            .vehicle_mut(car)
            .unwrap()
            .set_gravity(Vec3::new(0.0, f32::INFINITY, 0.0)),
        Err(VehicleError::InvalidValue(_))
    ));
    step(&mut world, 30);
    // Jolt adds the force and then damps the velocity by its default linear damping of 0.05/s
    // on every step.
    let mut expected = 0.0_f64;
    for _ in 0..30 {
        expected = (expected + 9.81 * f64::from(DT)) * (1.0 - 0.05 * f64::from(DT));
    }
    let fall = -f64::from(world.body(chassis).unwrap().linear_velocity().y);
    assert!(
        (fall - expected).abs() < 0.01 * expected,
        "fall speed {fall}, expected {expected}"
    );
    let vehicle = world.vehicle(car).unwrap();
    assert_eq!(vehicle.gravity(), Some(GRAVITY));
    assert_eq!(vehicle.world_up(), Vec3::new(0.0, 1.0, 0.0));
}

#[test]
fn clearing_the_gravity_override_brings_back_world_gravity() {
    let (mut world, layers) = car_world(Vec3::new(0.0, -5.0, 0.0), 1);
    let body =
        chassis_settings(&layers, RVec3::new(0.0, 50.0, 0.0), Quat::IDENTITY).gravity_factor(1.0);
    let (chassis, car) = add_car_with(&mut world, &body, VehicleCollisionTester::ray(layers.probe));
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    step(&mut world, 5);
    world.vehicle_mut(car).unwrap().clear_gravity();
    assert_eq!(world.vehicle(car).unwrap().gravity(), None);
    // Jolt's reset writes gravity factor 1 into the chassis.
    assert_eq!(world.body(chassis).unwrap().gravity_factor(), Some(1.0));
    world
        .body_mut(chassis)
        .unwrap()
        .set_gravity_factor(0.5)
        .unwrap();
    let before = world.body(chassis).unwrap().linear_velocity().y;
    step(&mut world, 10);
    let gained = before - world.body(chassis).unwrap().linear_velocity().y;
    // Half of the world's 5 m/s² for 10 steps, less a little damping of the speed it had.
    let expected = 0.5 * 5.0 * 10.0 * DT;
    assert!(
        (gained - expected).abs() < 0.05 * expected,
        "gained {gained} m/s, expected about {expected}"
    );
}

#[test]
fn gravity_is_bounded_by_max_acceleration() {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    let ground = add_ground(&mut world, &layers, false);
    let body = chassis_settings(&layers, RVec3::new(0.0, 0.9, 0.0), Quat::IDENTITY);
    let (chassis, car) = add_car_with(&mut world, &body, VehicleCollisionTester::ray(layers.probe));
    let accepted = Vec3::new(0.0, -limits::MAX_ACCELERATION, 0.0);
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(accepted)
        .unwrap();
    for rejected in [
        Vec3::new(0.0, -limits::MAX_ACCELERATION.next_up(), 0.0),
        Vec3::new(f32::MAX, 0.0, 0.0),
    ] {
        assert!(matches!(
            world.vehicle_mut(car).unwrap().set_gravity(rejected),
            Err(VehicleError::InvalidValue(_))
        ));
    }
    assert_eq!(world.vehicle(car).unwrap().gravity(), Some(accepted));

    // A rotation keeps the override's length, so rotating the bound-length override succeeds.
    let angle = std::f32::consts::FRAC_PI_8;
    let eighth_turn_about_z = Quat::from_xyzw(0.0, 0.0, angle.sin(), angle.cos());
    world
        .rebase(&[ground, chassis], eighth_turn_about_z, RVec3::ZERO)
        .unwrap();
    let rotated = world.vehicle(car).unwrap().gravity().unwrap();
    assert!(rotated.x.is_finite() && rotated.y.is_finite() && rotated.z.is_finite());
    assert!(rotated.x != 0.0, "{rotated:?}");

    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    step(&mut world, 10);
    let chassis = world.body(chassis).unwrap();
    let state = [v3(chassis.position()), f3(chassis.linear_velocity())];
    assert!(
        state.iter().flatten().all(|value| value.is_finite()),
        "{state:?}"
    );
}

#[test]
fn sleeping_chassis_gets_no_override_force() {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    add_ground(&mut world, &layers, false);
    let body =
        chassis_settings(&layers, RVec3::new(0.0, 0.9, 0.0), Quat::IDENTITY).allow_sleeping(true);
    let (chassis, car) = add_car_with(&mut world, &body, VehicleCollisionTester::ray(layers.probe));
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    let asleep = (0..600).any(|_| {
        step(&mut world, 1);
        world.body(chassis).unwrap().is_sleeping()
    });
    assert!(asleep, "the chassis never fell asleep");
    let bits = |world: &PhysicsWorld| <[Real; 3]>::from(world.body(chassis).unwrap().position());
    let before = bits(&world);
    for _ in 0..120 {
        step(&mut world, 1);
        assert!(world.body(chassis).unwrap().is_sleeping());
    }
    assert_eq!(bits(&world).map(Real::to_bits), before.map(Real::to_bits));
}

#[test]
fn never_sleeping_chassis_stays_awake() {
    let (mut world, chassis, car) = settled_car();
    let hand_brake = DriverInput {
        hand_brake: 1.0,
        ..DriverInput::default()
    };
    world
        .vehicle_mut(car)
        .unwrap()
        .set_driver_input(hand_brake)
        .unwrap();
    for _ in 0..300 {
        step(&mut world, 1);
        assert!(!world.body(chassis).unwrap().is_sleeping());
    }
}

#[test]
fn chassis_cannot_be_removed_while_a_vehicle_uses_it() {
    let (mut world, chassis, car) = settled_car();
    assert_eq!(
        world.remove_body(chassis),
        Err(BodyError::UsedByVehicle(chassis))
    );
    assert_eq!(world.vehicle_of_body(chassis), Some(car.into()));
    world.remove_vehicle(car).unwrap();
    assert_eq!(world.vehicle_of_body(chassis), None);
    assert!(matches!(world.vehicle(car), Err(VehicleError::NotFound(_))));
    assert!(matches!(
        world.remove_vehicle(car),
        Err(VehicleError::NotFound(_))
    ));
    world.remove_body(chassis).unwrap();
    step(&mut world, 10);
}

#[test]
fn invalid_vehicles_create_nothing() {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    add_ground(&mut world, &layers, false);
    let chassis = world
        .create_body(
            &chassis_shape(),
            &chassis_settings(&layers, RVec3::new(0.0, 0.9, 0.0), Quat::IDENTITY),
        )
        .unwrap();
    let bodies = world.body_count();
    let unchanged = |world: &PhysicsWorld| {
        assert_eq!(world.body_count(), bodies);
        assert_eq!(world.vehicle_ids().count(), 0);
        assert_eq!(world.vehicle_of_body(chassis), None);
    };

    let bad_layer = car_settings(VehicleCollisionTester::ray(ObjectLayer::new(3)));
    assert!(matches!(
        world.create_wheeled_vehicle(chassis, &bad_layer),
        Err(VehicleError::InvalidValue(_))
    ));
    unchanged(&world);

    let fixed = world
        .create_body(&chassis_shape(), &BodySettings::new_static())
        .unwrap();
    let kinematic = world
        .create_body(&chassis_shape(), &BodySettings::new_kinematic())
        .unwrap();
    let settings = car_settings(VehicleCollisionTester::ray(layers.probe));
    for body in [fixed, kinematic] {
        assert_eq!(
            world.create_wheeled_vehicle(body, &settings),
            Err(VehicleError::NotDynamic(body))
        );
    }

    let capsule = Shape::new_capsule(0.7, 0.4).unwrap();
    let character = world
        .create_character(
            &CharacterSettings::new(&capsule).inner_body(Some(InnerBody {
                shape: &capsule,
                object_layer: layers.moving,
            })),
            RVec3::new(5.0, 1.0, 0.0),
            Quat::IDENTITY,
        )
        .unwrap();
    let inner = world.character(character).unwrap().inner_body().unwrap();
    assert_eq!(
        world.create_wheeled_vehicle(inner, &settings),
        Err(VehicleError::Body(BodyError::OwnedByCharacter(inner)))
    );

    let (mut other, _) = car_world(Vec3::ZERO, 1);
    let foreign = other
        .create_body(&chassis_shape(), &BodySettings::new_dynamic())
        .unwrap();
    assert_eq!(
        world.create_wheeled_vehicle(foreign, &settings),
        Err(VehicleError::Body(BodyError::WrongWorld(foreign)))
    );
    let removed = world
        .create_body(&chassis_shape(), &BodySettings::new_dynamic())
        .unwrap();
    world.remove_body(removed).unwrap();
    assert_eq!(
        world.create_wheeled_vehicle(removed, &settings),
        Err(VehicleError::Body(BodyError::NotFound(removed)))
    );
    assert_eq!(world.vehicle_ids().count(), 0);

    let car = world.create_wheeled_vehicle(chassis, &settings).unwrap();
    assert_eq!(
        world.create_wheeled_vehicle(chassis, &settings),
        Err(VehicleError::AlreadyHasVehicle(chassis))
    );
    assert_eq!(world.vehicle_ids().collect::<Vec<_>>(), vec![car.into()]);

    let other_car = {
        let (mut other_world, other_layers) = car_world(Vec3::ZERO, 1);
        add_car(&mut other_world, &other_layers, RVec3::ZERO, Quat::IDENTITY).1
    };
    assert!(matches!(
        world.vehicle(other_car),
        Err(VehicleError::WrongWorld(_))
    ));
    assert!(matches!(
        world
            .vehicle_mut(car)
            .unwrap()
            .set_max_pitch_roll_angle(4.0),
        Err(VehicleError::InvalidValue(_))
    ));
    assert!(matches!(
        world
            .vehicle_mut(car)
            .unwrap()
            .set_collision_tester(VehicleCollisionTester::cast_sphere(layers.probe, 1.0)),
        Err(VehicleError::InvalidValue(_))
    ));
    assert_eq!(
        world.vehicle(car).unwrap().collision_tester(),
        VehicleCollisionTester::ray(layers.probe)
    );
}

#[test]
fn vehicle_ids_are_sequential_and_never_reused() {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    let mut ids = Vec::new();
    for i in 0..3 {
        let (_, car) = add_car(
            &mut world,
            &layers,
            RVec3::new(10.0 * i as Real, 1.0, 0.0),
            Quat::IDENTITY,
        );
        ids.push(car);
    }
    assert_eq!(
        ids.iter().map(|id| id.to_raw()).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(world.vehicle_count(), 3);
    assert!(world.contains_vehicle(ids[1]));
    world.remove_vehicle(ids[1]).unwrap();
    assert_eq!(
        world.vehicle_ids().collect::<Vec<_>>(),
        [ids[0].into(), ids[2].into()]
    );
    assert_eq!(world.vehicle_count(), 2);
    assert!(!world.contains_vehicle(ids[1]));
    let (other, _) = car_world(Vec3::ZERO, 1);
    assert!(!other.contains_vehicle(ids[0]));
    let (_, fourth) = add_car(
        &mut world,
        &layers,
        RVec3::new(40.0, 1.0, 0.0),
        Quat::IDENTITY,
    );
    assert_eq!(fourth.to_raw(), 4);
}

#[test]
fn a_removed_vehicle_no_longer_drives() {
    let (mut world, chassis, car) = settled_car();
    world
        .vehicle_mut(car)
        .unwrap()
        .set_driver_input(throttle(0.0))
        .unwrap();
    world.remove_vehicle(car).unwrap();
    step(&mut world, 60);
    let velocity = world.body(chassis).unwrap().linear_velocity();
    assert!(velocity.z.abs() < 0.01, "{velocity:?}");
}

#[test]
fn dropping_a_world_with_vehicles_is_clean() {
    for _ in 0..20 {
        let (mut world, layers) = car_world(Vec3::ZERO, 2);
        add_ground(&mut world, &layers, false);
        for x in [0.0, 5.0] {
            let (_, car) = add_car(&mut world, &layers, RVec3::new(x, 0.9, 0.0), Quat::IDENTITY);
            world
                .vehicle_mut(car)
                .unwrap()
                .set_gravity(GRAVITY)
                .unwrap();
        }
        step(&mut world, 2);
        drop(world);
    }
}

#[test]
fn collision_tester_can_be_replaced() {
    let (mut world, _, car) = settled_car();
    let sphere = VehicleCollisionTester::cast_sphere(ObjectLayer::new(2), 0.2);
    world
        .vehicle_mut(car)
        .unwrap()
        .set_collision_tester(sphere)
        .unwrap();
    assert_eq!(world.vehicle(car).unwrap().collision_tester(), sphere);
    step(&mut world, 5);
    assert!(world
        .vehicle(car)
        .unwrap()
        .wheels()
        .iter()
        .all(|wheel| wheel.contact.is_some()));
    // A tester on the ground layer sees only moving bodies, and its own chassis is skipped.
    let blind = VehicleCollisionTester::ray(ObjectLayer::new(0));
    world
        .vehicle_mut(car)
        .unwrap()
        .set_collision_tester(blind)
        .unwrap();
    step(&mut world, 1);
    assert!(world
        .vehicle(car)
        .unwrap()
        .wheels()
        .iter()
        .all(|wheel| wheel.contact.is_none()));
}

#[test]
fn drive_a_route_over_terrain() {
    let report = drive_route(1, |_, _| {});
    assert_eq!(
        report.reached.len(),
        WAYPOINTS.len(),
        "reached {:?} in {} ticks",
        report.reached,
        report.ticks
    );
    assert!(report.min_up_dot >= 0.5, "{report:?}");
    assert!(
        report.ticks_with_two_wheels as f64 >= 0.95 * report.ticks as f64,
        "{report:?}"
    );
    assert!(report.all_complete, "{report:?}");
}

#[test]
fn drive_a_route_twice_gives_identical_bits() {
    let mut first = Vec::new();
    let mut second = Vec::new();
    drive_route(1, |world, car| record_vehicle(world, car, &mut first));
    drive_route(1, |world, car| record_vehicle(world, car, &mut second));
    assert!(!first.is_empty());
    assert!(first == second, "the two drives differ");
}

/// A pressurised ball of radius 1 whose 162 vertices of 1 kg are all free.
fn free_soft_ball() -> SoftBodySharedSettings {
    let (vertices, faces) = common::soft_body::sphere(1.0, 9, 20);
    SoftBodySharedSettings::builder(vertices, faces)
        .create_constraints(
            SoftBodyBendType::None,
            SoftBodyVertexAttributes::default()
                .compliance(1.0e-4)
                .shear_compliance(1.0e-4)
                .bend_compliance(Some(1.0e-3)),
        )
        .build()
        .unwrap()
}

/// Jolt's vehicle constraint solves the body under a wheel as a rigid body (in an asserts build
/// a wheel on a free soft body aborts in `Body::AddPositionStep`), so the wheels look through
/// soft bodies: a car driving onto a pressurised ball and one standing on a cloth only ever
/// report the ground.
#[test]
fn wheels_pass_through_soft_bodies_to_the_ground() {
    for tester_index in 0..3 {
        let (mut world, layers) = car_world(GRAVITY, 2);
        let ground = add_ground(&mut world, &layers, false);
        let ball = world
            .create_soft_body(
                &free_soft_ball(),
                &SoftBodySettings::default()
                    .object_layer(layers.moving)
                    .position(RVec3::new(0.0, 1.0, 1.5))
                    .pressure(2000.0)
                    .allow_sleeping(false),
            )
            .unwrap();
        let (chassis, car) = add_car_with(
            &mut world,
            &chassis_settings(&layers, RVec3::new(0.0, 2.5, 0.0), Quat::IDENTITY)
                .gravity_factor(1.0),
            testers(&layers)[tester_index],
        );
        let mut ground_contacts = 0;
        for _ in 0..240 {
            drive(&mut world, car, throttle(0.3), 1);
            for wheel in world.vehicle(car).unwrap().wheels() {
                if let Some(contact) = wheel.contact {
                    assert_eq!(contact.body, ground, "tester {tester_index}");
                    ground_contacts += 1;
                }
            }
            let [x, y, z] = v3(world.body(chassis).unwrap().position());
            assert!(x.is_finite() && y.is_finite() && z.is_finite());
        }
        assert!(ground_contacts > 0, "tester {tester_index}");
        assert!(world.body(ball).is_ok());

        // A car resting on a cloth that lies on the ground stands on the ground through it.
        let (mut world, layers) = car_world(GRAVITY, 2);
        let ground = add_ground(&mut world, &layers, false);
        let cloth = common::soft_body::Cloth::new(12, 0.5)
            .builder()
            .create_constraints(
                SoftBodyBendType::Dihedral,
                SoftBodyVertexAttributes::default(),
            )
            .build()
            .unwrap();
        world
            .create_soft_body(
                &cloth,
                &SoftBodySettings::default()
                    .object_layer(layers.moving)
                    .position(RVec3::new(0.0, 0.05, 0.0))
                    .faces_double_sided(true),
            )
            .unwrap();
        let (_, car) = add_car_with(
            &mut world,
            &chassis_settings(&layers, RVec3::new(0.0, 1.0, 0.0), Quat::IDENTITY)
                .gravity_factor(1.0),
            testers(&layers)[tester_index],
        );
        step(&mut world, 60);
        let wheels = world.vehicle(car).unwrap().wheels();
        assert!(
            wheels
                .iter()
                .all(|wheel| wheel.contact.is_some_and(|contact| contact.body == ground)),
            "tester {tester_index}: {wheels:?}"
        );
    }
}

#[test]
fn a_chassis_with_provided_inertia_drives_finitely() {
    let (mut world, layers) = car_world(Vec3::ZERO, 1);
    add_ground(&mut world, &layers, false);
    // About the inertia of the chassis box at 1500 kg, rounded.
    let inertia = Inertia::Principal(Vec3::new(2000.0, 2500.0, 500.0));
    let body = chassis_settings(&layers, RVec3::new(0.0, 0.9, 0.0), Quat::IDENTITY)
        .mass_and_inertia(1500.0, inertia);
    let (chassis, car) = add_car_with(&mut world, &body, VehicleCollisionTester::ray(layers.probe));
    world
        .vehicle_mut(car)
        .unwrap()
        .set_gravity(GRAVITY)
        .unwrap();
    step(&mut world, 30);
    drive(&mut world, car, throttle(0.5), 120);
    let body = world.body(chassis).unwrap();
    let position = v3(body.position());
    assert!(position.iter().all(|c| c.is_finite()), "{position:?}");
    assert!(length(body.angular_velocity()).is_finite());
    assert!(position[2] > 2.0, "{position:?}");
}

/// The wheel, engine and transmission state a rebuild restores.
#[derive(Clone, Debug, PartialEq)]
struct DriveState {
    wheel_speeds: Vec<f32>,
    wheel_angles: Vec<f32>,
    rpm: f32,
    gear: i32,
    clutch: f32,
}

fn drive_state(world: &PhysicsWorld, car: VehicleId) -> DriveState {
    let vehicle = world.vehicle(car).unwrap();
    let wheels = vehicle.wheels();
    DriveState {
        wheel_speeds: wheels.iter().map(|w| w.angular_velocity).collect(),
        wheel_angles: wheels.iter().map(|w| w.rotation_angle).collect(),
        rpm: vehicle.engine_rpm(),
        gear: vehicle.current_gear(),
        clutch: vehicle.clutch_friction(),
    }
}

fn restore_drive_state(world: &mut PhysicsWorld, car: VehicleId, state: &DriveState) {
    let mut vehicle = world.vehicle_mut(car).unwrap();
    for (index, (&speed, &angle)) in state
        .wheel_speeds
        .iter()
        .zip(&state.wheel_angles)
        .enumerate()
    {
        let index = index as u32;
        vehicle.set_wheel_angular_velocity(index, speed).unwrap();
        vehicle.set_wheel_rotation_angle(index, angle).unwrap();
    }
    vehicle.set_engine_rpm(state.rpm).unwrap();
    vehicle.set_gear(state.gear, state.clutch).unwrap();
}

#[test]
fn a_rebuilt_car_takes_back_its_wheel_engine_and_transmission_state() {
    // Three identical worlds drive the same car; two rebuild their vehicle on the same
    // chassis, and one of those restores the drive state.
    let gentle = DriverInput {
        forward: 0.3,
        ..DriverInput::default()
    };
    let mut worlds: Vec<(PhysicsWorld, BodyId, VehicleId)> =
        (0..3).map(|_| settled_car()).collect();
    for (world, _, car) in &mut worlds {
        drive(world, *car, gentle, 90);
    }
    let state = drive_state(&worlds[0].0, worlds[0].2);
    assert!(state.gear >= 1 && state.rpm > 1000.0, "{state:?}");
    assert!(state.wheel_speeds.iter().all(|&w| w > 1.0), "{state:?}");
    let tester = worlds[0].0.vehicle(worlds[0].2).unwrap().collision_tester();
    for (index, (world, chassis, car)) in worlds.iter_mut().enumerate().skip(1) {
        world.remove_vehicle(*car).unwrap();
        *car = world
            .create_wheeled_vehicle(*chassis, &car_settings(tester))
            .unwrap();
        assert_ne!(drive_state(world, *car), state);
        if index == 1 {
            restore_drive_state(world, *car, &state);
            assert_eq!(drive_state(world, *car), state);
        }
        world
            .vehicle_mut(*car)
            .unwrap()
            .set_gravity(GRAVITY)
            .unwrap();
    }

    // One step later the restored engine and wheels carry on from where they were, much closer
    // to the car that was never rebuilt than the rebuilt car that starts from rest. They are not
    // the same: the tire impulses of the last step, which Jolt's next step reads and no setter
    // restores, start at 0.
    for (world, _, car) in &mut worlds {
        drive(world, *car, gentle, 1);
    }
    let [expected, restored, fresh] = [0, 1, 2].map(|i| drive_state(&worlds[i].0, worlds[i].2));
    assert_eq!(restored.gear, expected.gear);
    let error = |got: &DriveState| {
        let wheels: f32 = got
            .wheel_speeds
            .iter()
            .zip(&expected.wheel_speeds)
            .map(|(a, b)| (a - b).abs())
            .sum();
        (wheels, (got.rpm - expected.rpm).abs())
    };
    let (restored_wheels, restored_rpm) = error(&restored);
    let (fresh_wheels, fresh_rpm) = error(&fresh);
    assert!(
        restored_wheels < fresh_wheels && restored_rpm < 0.25 * fresh_rpm,
        "{expected:?}\n{restored:?}\n{fresh:?}"
    );
    assert_eq!(restored.wheel_angles, expected.wheel_angles);
    assert_eq!(restored.clutch, expected.clutch);
}

#[test]
fn drive_state_setters_refuse_values_out_of_range_and_change_nothing() {
    let (mut world, _, car) = settled_car();
    drive(&mut world, car, throttle(0.0), 30);
    let before = drive_state(&world, car);
    let invalid = |result: Result<(), VehicleError>| {
        assert!(
            matches!(result, Err(VehicleError::InvalidValue(_))),
            "{result:?}"
        )
    };
    let tau = 2.0 * std::f32::consts::PI;
    // The wheel rim may turn at most as fast as the fastest body may move, measured in f64.
    let rim_fits = |w: f32| {
        f64::from(w) * f64::from(WHEEL_RADIUS) <= f64::from(limits::MAX_BODY_LINEAR_VELOCITY)
    };
    let mut fastest = limits::MAX_BODY_LINEAR_VELOCITY / WHEEL_RADIUS;
    while !rim_fits(fastest) {
        fastest = fastest.next_down();
    }
    while rim_fits(fastest.next_up()) {
        fastest = fastest.next_up();
    }
    let mut vehicle = world.vehicle_mut(car).unwrap();
    let wheels = before.wheel_speeds.len() as u32;
    invalid(vehicle.set_wheel_angular_velocity(wheels, 1.0));
    invalid(vehicle.set_wheel_rotation_angle(wheels, 1.0));
    for speed in [
        f32::NAN,
        f32::INFINITY,
        fastest.next_up(),
        -fastest.next_up(),
    ] {
        invalid(vehicle.set_wheel_angular_velocity(0, speed));
    }
    for angle in [f32::NAN, tau, -tau, f32::INFINITY] {
        invalid(vehicle.set_wheel_rotation_angle(0, angle));
    }
    // Jolt's default engine turns between 1000 and 6000 rpm.
    for rpm in [f32::NAN, 999.9, 6000.1] {
        invalid(vehicle.set_engine_rpm(rpm));
    }
    // Jolt's default transmission has five forward gears and one reverse gear.
    for (gear, clutch) in [(6, 1.0), (-2, 1.0), (1, -0.1), (1, 1.1), (1, f32::NAN)] {
        invalid(vehicle.set_gear(gear, clutch));
    }
    assert_eq!(drive_state(&world, car), before);

    let mut vehicle = world.vehicle_mut(car).unwrap();
    vehicle.set_wheel_angular_velocity(0, fastest).unwrap();
    vehicle.set_wheel_angular_velocity(1, -fastest).unwrap();
    vehicle
        .set_wheel_rotation_angle(0, tau.next_down())
        .unwrap();
    vehicle
        .set_wheel_rotation_angle(1, -tau.next_down())
        .unwrap();
    vehicle.set_engine_rpm(1000.0).unwrap();
    vehicle.set_engine_rpm(6000.0).unwrap();
    vehicle.set_gear(-1, 0.0).unwrap();
    vehicle.set_gear(0, 0.5).unwrap();
    vehicle.set_gear(5, 1.0).unwrap();
    let vehicle = world.vehicle(car).unwrap();
    assert_eq!(vehicle.wheel(0).unwrap().angular_velocity, fastest);
    assert_eq!(vehicle.engine_rpm(), 6000.0);
    assert_eq!(
        (vehicle.current_gear(), vehicle.clutch_friction()),
        (5, 1.0)
    );
    for _ in 0..30 {
        step(&mut world, 1);
        let state = drive_state(&world, car);
        assert!(
            state.wheel_speeds.iter().all(|w| w.is_finite()),
            "{state:?}"
        );
        assert!(
            state.wheel_angles.iter().all(|a| a.abs() < tau),
            "{state:?}"
        );
    }
}
