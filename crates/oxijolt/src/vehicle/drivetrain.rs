//! Reading and changing the drivetrain of a live vehicle: engine and transmission of every
//! kind, differentials of wheeled vehicles and motorcycles, tracks of tracked vehicles.

use oxijolt_sys::*;

use super::{
    engine_and_transmission, TrackedVehicle, VehicleKind, VehicleMut, VehicleRef,
    WheeledControllerKind,
};
use crate::{
    limits, TrackSide, VehicleDifferentialSettings, VehicleEngineSettings, VehicleError,
    VehicleTrackSettings, VehicleTransmissionSettings,
};

/// What a wheel's rotation angle must satisfy: finite, within `(-2π, 2π)`, the range Jolt's
/// `fmod` keeps it in.
const WHEEL_ANGLE_RULE: &str = "wheel rotation angle must be finite and within (-2 pi, 2 pi)";

/// What a wheel's angular velocity must satisfy: finite, its rim no faster than
/// [`limits::MAX_BODY_LINEAR_VELOCITY`].
const WHEEL_SPEED_RULE: &str =
    "wheel angular velocity times radius must be finite and at most limits::MAX_BODY_LINEAR_VELOCITY";

/// What a wheel index must satisfy.
const WHEEL_INDEX_RULE: &str = "wheel index must be below the wheel count";

impl<K: VehicleKind> VehicleRef<'_, K> {
    /// The engine settings the vehicle was created with or last given by
    /// [`VehicleMut::set_engine`]. The engine's speed is [`engine_rpm`](Self::engine_rpm).
    pub fn engine_settings(&self) -> &VehicleEngineSettings {
        self.entry.drivetrain.engine()
    }

    /// The transmission settings the vehicle was created with or last given by
    /// [`VehicleMut::set_transmission`]. The gear it is in is
    /// [`current_gear`](Self::current_gear).
    pub fn transmission_settings(&self) -> &VehicleTransmissionSettings {
        self.entry.drivetrain.transmission()
    }
}

impl<K: VehicleKind> VehicleMut<'_, K> {
    /// Replaces the engine's settings (Jolt `GetEngine` of the vehicle's controller).
    ///
    /// The engine is validated as at creation, against the rest of this vehicle's drivetrain,
    /// its wheels and its current collision tester; for a tracked vehicle the
    /// [track drive envelope] also covers the track speeds every earlier configuration allowed.
    /// The next step uses the new engine. The engine's rpm is kept, and Jolt clamps it to the
    /// new rpm range before it uses it. The settings are not part of
    /// [`WorldState`](crate::WorldState):
    /// [`PhysicsWorld::restore_state`](crate::PhysicsWorld::restore_state) does not undo them.
    ///
    /// Fails with [`VehicleError::InvalidValue`] as at creation; nothing changes then.
    ///
    /// [track drive envelope]: https://github.com/pockerhead/oxijolt/blob/main/docs/limits.md#track-drive-envelope
    pub fn set_engine(&mut self, engine: VehicleEngineSettings) -> Result<(), VehicleError> {
        let candidate = self.entry.drivetrain.with_engine(
            engine,
            self.entry.collision_tester,
            self.object_layer_count,
        )?;
        let controller = self.controller();
        // SAFETY: the controller is this vehicle's, whose kind the drivetrain was created for;
        // the world is borrowed mutably through this view, so no step runs.
        unsafe { candidate.apply_engine(controller) };
        self.entry.drivetrain = candidate;
        Ok(())
    }

    /// Replaces the transmission's settings (Jolt `GetTransmission` of the vehicle's
    /// controller).
    ///
    /// The transmission is validated as at creation, against the rest of this vehicle's
    /// drivetrain, its wheels and its current collision tester; for a tracked vehicle the
    /// [track drive envelope] also covers the track speeds every earlier configuration allowed.
    /// The next step uses the new transmission. The current gear, the clutch state and the
    /// switch timers are kept. The settings are not part of [`WorldState`](crate::WorldState):
    /// [`PhysicsWorld::restore_state`](crate::PhysicsWorld::restore_state) does not undo them.
    ///
    /// Fails with [`VehicleError::FixedAtCreation`] when the number of forward or reverse gears
    /// or the clutch release time differs from the vehicle's: Jolt's state saves the current
    /// gear and the clutch release countdown, but not the ratios or the release time they rely
    /// on. Fails with [`VehicleError::InvalidValue`] as at creation. Nothing changes on failure.
    ///
    /// [track drive envelope]: https://github.com/pockerhead/oxijolt/blob/main/docs/limits.md#track-drive-envelope
    pub fn set_transmission(
        &mut self,
        transmission: VehicleTransmissionSettings,
    ) -> Result<(), VehicleError> {
        let candidate = self.entry.drivetrain.with_transmission(
            transmission,
            self.entry.collision_tester,
            self.object_layer_count,
        )?;
        let controller = self.controller();
        // SAFETY: as in `set_engine`; `with_transmission` kept the controller's gear counts and
        // clutch release time.
        unsafe { candidate.apply_transmission(controller) };
        self.entry.drivetrain = candidate;
        Ok(())
    }
}

impl<K: VehicleKind> VehicleMut<'_, K> {
    /// The engine and the transmission of the vehicle's controller, writable: the world is
    /// borrowed mutably through this view and owns the constraint, which owns the controller,
    /// whose members they are.
    fn engine_and_transmission_mut(
        &mut self,
    ) -> (*mut JPH_VehicleEngine, *mut JPH_VehicleTransmission) {
        let (engine, transmission) = engine_and_transmission(self.entry);
        // The members are not `const` objects; joltc's getters return them as `const` only
        // because the controller getters are `const`.
        (engine.cast_mut(), transmission.cast_mut())
    }

    /// Sets the engine's speed, rpm, within the engine's
    /// [`min_rpm`](VehicleEngineSettings::min_rpm) and
    /// [`max_rpm`](VehicleEngineSettings::max_rpm) (Jolt `VehicleEngine::SetCurrentRPM`). With
    /// [`set_gear`](Self::set_gear) and the wheel setters it restores a vehicle's drivetrain
    /// state after a rebuild, from [`VehicleRef::engine_rpm`]. The next step goes on from it; it
    /// does not wake the chassis.
    ///
    /// Fails with [`VehicleError::InvalidValue`], changing nothing, for a value outside the
    /// range or not finite.
    pub fn set_engine_rpm(&mut self, rpm: f32) -> Result<(), VehicleError> {
        if !self.entry.drivetrain.engine().rpm_range().contains(&rpm) {
            return Err(VehicleError::InvalidValue(
                "engine rpm must be within the engine's min_rpm and max_rpm",
            ));
        }
        let (engine, _) = self.engine_and_transmission_mut();
        // SAFETY: the engine is a live member of this vehicle's controller (see
        // `engine_and_transmission_mut`) and no step runs; Jolt clamps the rpm to the range,
        // which already holds it.
        unsafe { JPH_VehicleEngine_SetCurrentRPM(engine, rpm) };
        Ok(())
    }

    /// Puts the transmission in `gear` with the clutch friction `clutch_friction` (Jolt
    /// `VehicleTransmission::Set`): −1 and below are the reverse gears, 0 neutral, 1 and up the
    /// forward gears of the vehicle's [`VehicleTransmissionSettings`]; the clutch friction is
    /// within `[0, 1]`. With [`set_engine_rpm`](Self::set_engine_rpm) and the wheel setters it
    /// restores a vehicle's drivetrain state after a rebuild, from
    /// [`VehicleRef::current_gear`] and [`VehicleRef::clutch_friction`]. The gear switch
    /// timers are kept; an automatic transmission goes on shifting from the new gear. Does not
    /// wake the chassis.
    ///
    /// Fails with [`VehicleError::InvalidValue`], changing nothing, for a gear the
    /// transmission does not have (Jolt would index its gear ratios out of bounds) or a clutch
    /// friction outside `[0, 1]`.
    pub fn set_gear(&mut self, gear: i32, clutch_friction: f32) -> Result<(), VehicleError> {
        if !self
            .entry
            .drivetrain
            .transmission()
            .gear_range()
            .contains(&gear)
        {
            return Err(VehicleError::InvalidValue(
                "gear must be one the transmission has, from minus its reverse gear count to its forward gear count",
            ));
        }
        if !(0.0..=1.0).contains(&clutch_friction) {
            return Err(VehicleError::InvalidValue(
                "clutch friction must be within [0, 1]",
            ));
        }
        let (_, transmission) = self.engine_and_transmission_mut();
        // SAFETY: as in `set_engine_rpm`, for the transmission; the gear indexes its ratios.
        unsafe { JPH_VehicleTransmission_Set(transmission, gear, clutch_friction) };
        Ok(())
    }

    /// Sets the rotation angle of wheel `index`, radians within `(−2π, 2π)`, the range Jolt
    /// keeps it in (Jolt `Wheel::SetRotationAngle`); it only turns the wheel's drawn pose
    /// ([`VehicleRef::wheel_world_transform`]). Restores
    /// [`WheelState::rotation_angle`](crate::WheelState::rotation_angle) after a rebuild.
    ///
    /// Fails with [`VehicleError::InvalidValue`], changing nothing, for an index without a wheel
    /// or an angle out of range.
    pub fn set_wheel_rotation_angle(&mut self, index: u32, angle: f32) -> Result<(), VehicleError> {
        let wheel = self.wheel_ptr(index)?;
        let tau = 2.0 * std::f32::consts::PI;
        if !(angle.is_finite() && angle.abs() < tau) {
            return Err(VehicleError::InvalidValue(WHEEL_ANGLE_RULE));
        }
        // SAFETY: the wheel is a live member of this vehicle's constraint (`wheel_ptr`) and no
        // step runs; the setter writes a member.
        unsafe { JPH_Wheel_SetRotationAngle(wheel, angle) };
        Ok(())
    }

    /// Wheel `index` of the constraint, or `InvalidValue` for an index without a wheel.
    fn wheel_ptr(&mut self, index: u32) -> Result<*mut JPH_Wheel, VehicleError> {
        if index as usize >= self.entry.wheels.len() {
            return Err(VehicleError::InvalidValue(WHEEL_INDEX_RULE));
        }
        // SAFETY: the world is borrowed mutably through this view and owns the constraint;
        // `index` is below the wheel count, as Jolt asserts. The getter returns a member.
        Ok(unsafe { JPH_VehicleConstraint_GetWheel(self.ptr(), index) })
    }
}

impl<K: WheeledControllerKind> VehicleMut<'_, K> {
    /// Sets the angular velocity of wheel `index`, rad/s, positive when it rolls the vehicle
    /// forward (Jolt `Wheel::SetAngularVelocity`). Restores
    /// [`WheelState::angular_velocity`](crate::WheelState::angular_velocity) after a rebuild;
    /// the next step goes on from it, coupled to the engine through the clutch. Does not wake
    /// the chassis. A tracked vehicle's wheels turn with their track, which Jolt sets them to
    /// on every step, so tracked vehicles have no such setter.
    ///
    /// The value must be finite and the wheel's rim, `|angular_velocity| · radius`, no faster
    /// than [`limits::MAX_BODY_LINEAR_VELOCITY`]: Jolt never clamps a wheel's speed, and the
    /// tire impulse and the engine coupling multiply it by the wheel's radius and inertia.
    /// Fails with [`VehicleError::InvalidValue`], changing nothing, otherwise or for an index
    /// without a wheel.
    ///
    /// A rebuilt vehicle does not go on bit for bit: Jolt's next step also reads the tire
    /// impulses of the last step to estimate the ground's torque on each wheel, and those start
    /// at 0 on a new vehicle; no setter restores them. A restored [`WorldState`](crate::WorldState)
    /// replays exactly.
    ///
    /// ```compile_fail,E0599
    /// use oxijolt::*;
    ///
    /// fn spin(world: &mut PhysicsWorld, tank: VehicleId<TrackedVehicle>) -> Result<(), VehicleError> {
    ///     world.vehicle_mut(tank)?.set_wheel_angular_velocity(0, 1.0)
    /// }
    /// ```
    pub fn set_wheel_angular_velocity(
        &mut self,
        index: u32,
        angular_velocity: f32,
    ) -> Result<(), VehicleError> {
        let wheel = self.wheel_ptr(index)?;
        let radius = self.entry.wheels[index as usize].radius;
        let rim = f64::from(angular_velocity).abs() * f64::from(radius);
        if !(rim.is_finite() && rim <= f64::from(limits::MAX_BODY_LINEAR_VELOCITY)) {
            return Err(VehicleError::InvalidValue(WHEEL_SPEED_RULE));
        }
        // SAFETY: as in `set_wheel_rotation_angle`.
        unsafe { JPH_Wheel_SetAngularVelocity(wheel, angular_velocity) };
        Ok(())
    }
}

impl<K: WheeledControllerKind> VehicleRef<'_, K> {
    /// The differentials the vehicle was created with or last given by
    /// [`VehicleMut::set_differentials`].
    pub fn differentials(&self) -> &[VehicleDifferentialSettings] {
        self.entry.drivetrain.differentials()
    }

    /// The limited slip ratio between the differentials, as created or last given by
    /// [`VehicleMut::set_differentials`].
    pub fn differential_limited_slip_ratio(&self) -> f32 {
        self.entry.drivetrain.differential_limited_slip_ratio()
    }
}

impl<K: WheeledControllerKind> VehicleMut<'_, K> {
    /// Replaces the differentials and the limited slip ratio between them (Jolt
    /// `GetDifferentials` and `SetDifferentialLimitedSlipRatio` of the vehicle's
    /// `WheeledVehicleController`). Both go together: the engine torque ratios must add up to 1
    /// over the whole list, and the step coefficients depend on every differential.
    ///
    /// The differentials are validated as at creation
    /// ([`WheeledVehicleSettings::differential_limited_slip_ratio`](crate::WheeledVehicleSettings::differential_limited_slip_ratio)
    /// states the ratio's rule), against this vehicle's wheels, engine, transmission and current
    /// collision tester. The next step uses them. Jolt keeps no state of its own in a
    /// differential, so the wheel and engine speeds carry over. The settings are not part of
    /// [`WorldState`](crate::WorldState):
    /// [`PhysicsWorld::restore_state`](crate::PhysicsWorld::restore_state) does not undo them.
    ///
    /// Fails with [`VehicleError::InvalidValue`] as at creation; nothing changes then.
    pub fn set_differentials(
        &mut self,
        differentials: Vec<VehicleDifferentialSettings>,
        limited_slip_ratio: f32,
    ) -> Result<(), VehicleError> {
        let candidate = self.entry.drivetrain.with_differentials(
            differentials,
            limited_slip_ratio,
            self.entry.collision_tester,
            self.object_layer_count,
        )?;
        let controller = self.controller();
        // SAFETY: the controller is this vehicle's, a `WheeledVehicleController` or a
        // `MotorcycleController` (`K: WheeledControllerKind`), whose drivetrain is wheeled; the
        // world is borrowed mutably through this view, so no step runs.
        unsafe { candidate.apply_differentials(controller) };
        self.entry.drivetrain = candidate;
        Ok(())
    }
}

impl VehicleRef<'_, TrackedVehicle> {
    /// The settings of the track on `side`, as created or last given by
    /// [`VehicleMut::set_tracks`]. The track's speed is [`track`](Self::track).
    pub fn track_settings(&self, side: TrackSide) -> &VehicleTrackSettings {
        self.entry.drivetrain.track(side)
    }
}

impl VehicleMut<'_, TrackedVehicle> {
    /// Replaces the settings of both tracks (Jolt `GetTracks` of the vehicle's
    /// `TrackedVehicleController`): inertia, angular damping, max brake torque and differential
    /// ratio. Both go together because the inertia ratio rule couples the tracks.
    ///
    /// The tracks are validated as at creation, against this vehicle's drivetrain, its current
    /// collision tester and its chassis ([`limits::MAX_TRACK_MASS_RATIO`](crate::limits::MAX_TRACK_MASS_RATIO));
    /// the [track drive envelope] also covers the track speeds every earlier configuration
    /// allowed. The next step uses them. The tracks' speeds are kept. The settings are not part
    /// of [`WorldState`](crate::WorldState):
    /// [`PhysicsWorld::restore_state`](crate::PhysicsWorld::restore_state) does not undo them.
    ///
    /// Fails with [`VehicleError::FixedAtCreation`] when a track's wheels or driven wheel differ
    /// from the vehicle's: Jolt reads them on every step, and the vehicle's wheels are fixed.
    /// Fails with [`VehicleError::InvalidValue`] as at creation. Nothing changes on failure.
    ///
    /// [track drive envelope]: https://github.com/pockerhead/oxijolt/blob/main/docs/limits.md#track-drive-envelope
    pub fn set_tracks(
        &mut self,
        left: VehicleTrackSettings,
        right: VehicleTrackSettings,
    ) -> Result<(), VehicleError> {
        let candidate = self.entry.drivetrain.with_tracks(
            left,
            right,
            self.entry.collision_tester,
            self.object_layer_count,
        )?;
        let controller = self.controller();
        // SAFETY: the controller is this vehicle's `TrackedVehicleController`, whose drivetrain
        // is tracked; the world is borrowed mutably through this view, so no step runs.
        // `with_tracks` kept the controller's track wheels and driven wheels.
        unsafe { candidate.apply_tracks(controller) };
        self.entry.drivetrain = candidate;
        Ok(())
    }
}
