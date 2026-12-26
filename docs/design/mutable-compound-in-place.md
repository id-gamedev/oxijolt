# Design note: editing a body's compound shape in place

Status: not implemented. This note records why, and what an implementation would need.

## The question

A game that animates the children of a compound (a turret on a tank, a door in a vehicle hull, a
child collider that follows an animated bone) changes the compound every frame. oxijolt's
`MutableCompound` publishes a new immutable `Shape` per change and `BodyMut::set_shape` installs
it. Jolt's `MutableCompoundShape` can instead move its children in place
(`ModifyShape`, `ModifyShapes`, `AdjustCenterOfMass`), followed by
`BodyInterface::NotifyShapeChanged`. Could oxijolt offer that?

## What the current path costs

- `MutableCompound` edits are O(n) in the number of children; `to_shape` builds a static compound,
  O(n log n), plus the children's mass properties.
- `set_shape` keeps the body: its id, velocities, sleep state and, since the change that accepts
  constrained bodies, its constraints (attachment points stay on the body, and a dynamic body's
  lever-arm and spring checks run again). `set_shape_with_mass_and_inertia` keeps a provided mass
  and inertia. Nothing is rebuilt except the shape.
- It wakes the bodies near the old and new bounds (or only near given regions with
  `set_shape_waking_in`), invalidates the body's contact cache, and makes earlier `WorldState`s
  unrestorable, because Jolt does not save shapes.
- A vehicle's chassis still refuses shape changes (`BodyError::UsedByVehicle`): the vehicle's
  wheel and drivetrain checks used the chassis' mass and inertia, and checking them again is not
  done yet.

For a handful of children per body at frame rate this is a few small allocations per change.

## Why not in place today

oxijolt's rule is that a `Shape` never changes once built:

- `Shape` is a reference-counted handle. The same Jolt shape can be held by several bodies, by
  scaled and offset shapes built on it, by characters, by other compounds, and by the caller.
  Editing it in place would change all of them, including bodies in other worlds, without their
  wake, contact-cache, constraint or state bookkeeping.
- Jolt's own documentation of `MutableCompoundShape` warns that querying a shape while it is being
  modified is a race, and recommends cloning and `SetShape` instead.
- A modification renumbers sub-shape ids; oxijolt's decoders and stored hits assume an id refers to
  the shape it was reported for.
- `WorldState` cannot restore a shape, so every in-place edit must still mark the world changed.
- joltc exposes no way to read a shape's reference count, so oxijolt cannot check at run time that
  nobody else holds the shape.

## What a sound implementation would need

1. A compound that only one body owns, enforced by the type: created by the body, never handed out
   as a `Shape`, not cloneable, and not usable as a child of another shape.
2. Edits only through `&mut PhysicsWorld` (so no step or query runs), via
   `JPH_MutableCompoundShape_ModifyShape` and `JPH_MutableCompoundShape_AdjustCenterOfMass`.
3. Then the bookkeeping `set_shape` does: `JPH_BodyInterface_NotifyShapeChanged` with the previous
   centre of mass, the shape rules and mass properties (or a provided mass and inertia), the
   constraint notification and the lever-arm and spring checks for constraints, contact-cache
   invalidation, the neighbour wake, and `note_structure_change`.
4. The checks of step 3 must run before the edit, so a refused edit changes nothing: on a copy of
   the children, or by predicting the new centre of mass and mass properties as the constrained
   shape change does.

The gain over the current path is the static compound build and the new shape allocation per
change; the bookkeeping stays. It is worth doing only if profiling of a real scene shows the
compound rebuild as a cost.
