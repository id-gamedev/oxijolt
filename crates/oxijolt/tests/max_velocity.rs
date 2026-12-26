//! A body's maximum linear and angular velocity (`BodySettings::max_linear_velocity`,
//! `max_angular_velocity`): Jolt clamps the body's velocity to them, creation checks them, and
//! velocities given to a live body are clamped to them.

mod common;

use common::*;
use oxijolt::*;

fn ball() -> Shape {
    Shape::new_sphere(0.5).unwrap()
}

fn length(v: Vec3) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

fn invalid(result: Result<impl Sized, BodyError>) -> bool {
    matches!(result, Err(BodyError::InvalidValue(_)))
}

#[test]
fn a_lowered_maximum_caps_a_falling_body() {
    let mut world = world(Vec3::new(0.0, -10.0, 0.0), 1);
    let settings = BodySettings::new_dynamic().max_linear_velocity(3.0);
    let id = world.create_body(&ball(), &settings).unwrap();
    for _ in 0..120 {
        assert!(world.step(1.0 / 60.0).unwrap().is_complete());
    }
    let speed = length(world.body(id).unwrap().linear_velocity());
    assert!(speed <= 3.0 + 1e-4, "speed {speed}");
    assert!(speed > 2.9, "still falls: {speed}");
}

#[test]
fn a_raised_maximum_lets_a_body_start_faster_than_the_default() {
    let mut world = world(Vec3::ZERO, 1);
    let fast = Vec3::new(900.0, 0.0, 0.0);
    let default = BodySettings::new_dynamic().linear_velocity(fast);
    assert!(
        invalid(world.create_body(&ball(), &default)),
        "above Jolt's default maximum"
    );
    let raised = default.max_linear_velocity(1_000.0);
    let id = world.create_body(&ball(), &raised).unwrap();
    assert!(world.step(1.0 / 60.0).unwrap().is_complete());
    let velocity = world.body(id).unwrap().linear_velocity();
    assert!(
        (velocity.x - fast.x).abs() < 1.0 && velocity.y.abs() < 1.0,
        "{velocity:?}"
    );
}

#[test]
fn live_velocities_are_clamped_to_the_bodys_maximum() {
    let mut world = world(Vec3::ZERO, 1);
    let settings = BodySettings::new_dynamic()
        .max_linear_velocity(10.0)
        .max_angular_velocity(2.0);
    let id = world.create_body(&ball(), &settings).unwrap();
    let mut body = world.body_mut(id).unwrap();
    body.set_linear_velocity(Vec3::new(0.0, 0.0, 50.0)).unwrap();
    body.set_angular_velocity(Vec3::new(0.0, 7.0, 0.0)).unwrap();
    let body = world.body(id).unwrap();
    assert!((length(body.linear_velocity()) - 10.0).abs() < 1e-4);
    assert!((length(body.angular_velocity()) - 2.0).abs() < 1e-4);
}

#[test]
fn maxima_are_bounded() {
    let mut world = world(Vec3::ZERO, 1);
    for max in [
        0.0,
        -1.0,
        f32::NAN,
        limits::MAX_BODY_LINEAR_VELOCITY.next_up(),
    ] {
        assert!(
            invalid(world.create_body(
                &ball(),
                &BodySettings::new_dynamic().max_linear_velocity(max)
            )),
            "{max}"
        );
    }
    for max in [
        0.0,
        f32::INFINITY,
        limits::MAX_BODY_ANGULAR_VELOCITY.next_up(),
    ] {
        assert!(
            invalid(world.create_body(
                &ball(),
                &BodySettings::new_dynamic().max_angular_velocity(max)
            )),
            "{max}"
        );
    }
    let spin = BodySettings::new_dynamic()
        .max_angular_velocity(1.0)
        .angular_velocity(Vec3::new(0.0, 2.0, 0.0));
    assert!(
        invalid(world.create_body(&ball(), &spin)),
        "initial spin above the body's maximum"
    );
    let top = BodySettings::new_dynamic()
        .max_linear_velocity(limits::MAX_BODY_LINEAR_VELOCITY)
        .max_angular_velocity(limits::MAX_BODY_ANGULAR_VELOCITY);
    let id = world.create_body(&ball(), &top).unwrap();
    let mut body = world.body_mut(id).unwrap();
    body.set_linear_velocity(Vec3::new(limits::MAX_BODY_LINEAR_VELOCITY, 0.0, 0.0))
        .unwrap();
    assert!(invalid(body.set_linear_velocity(Vec3::new(
        limits::MAX_BODY_LINEAR_VELOCITY * 1.01,
        0.0,
        0.0
    ))));
    assert!(world.step(1.0 / 60.0).unwrap().is_complete());
    let p = world.body(id).unwrap().position();
    assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
}
