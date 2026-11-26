# AFSIM code-authoring reference

Use this reference for model-authored AFSIM, not as a scenario renderer. Derive identifiers, coordinates, component values, timing and event requirements from the read-only request or ScenarioIR. Do not substitute the illustrative values below for requested values.

## Version and authority

The syntax below was verified against AFSIM 2.9.0. Check the target installation's manual and examples before claiming support for another version. Resolve installation and documentation locations at runtime; never assume a drive, username, desktop shortcut or `bin` layout.

Use actual mission diagnostics as the grammar authority. Static rules cover only part of the language. A Skill provides knowledge, not permission to bypass the host's execution profile, workspace guard or sandbox.

## Source and script grammar

- Use lowercase scenario commands. Do not add a `scenario` / `end_scenario` wrapper.
- Define types before references. Declare `radar_signature <name> WSF_RADAR_SIGNATURE` before assigning the signature to platforms; otherwise mission may use a default and issue warnings. Choose signature values from the specification, not invented real equipment data.
- Use decimal coordinates with n/s/e/w, route points with altitude and speed, and an initial route point matching the initial position. Platform-level `speed` is invalid.
- Sensor flags `on`, `reports_location` and `ignore_same_side` do not take `true` or `false`. To retain same-side sensing, omit `ignore_same_side`.
- Put `execute at_time <positive seconds> sec absolute` inside the shooter platform for a platform-context firing action. Do not wrap it in `script execute`; use normal script braces for `if`, not scenario-style `end_if`.
- Find a target with `WsfSimulation.FindPlatform("target_id")`, guard `IsValid()`, then use `Weapon("weapon_instance").Fire(target.MakeTrack());`. `Fire` takes the track, not a second target-name string. End the scheduled block with `end_execute`.
- Keep RF radars as `WSF_RADAR_SENSOR`; a renamed geometric sensor is not an RF radar. Keep the requested weapon inventory; an empty mount is not a stocked weapon.
- `WSF_IMPLICIT_WEAPON` models an implicit effect, not missile flight or guidance. Do not claim a physical missile trajectory from its fire/hit events.

## RF and inventory syntax

Declare antenna patterns separately before the radar and reference them in the transmitter and receiver. Do not inline `antenna_gain`. Express receiver `noise_power` in dBW where required: 1e-13 W is -130 dBW. Respect the requested RF scalars, range, gain, frame time and signature.

The following is a small syntax example with synthetic integration-test values, not a fixed scenario or a real equipment model:

```text
weapon_effects TEST_EFFECT WSF_SPHERICAL_LETHALITY
   maximum_damage 1
   minimum_damage 0.99
   maximum_radius 100000 m
   minimum_radius 0 m
end_weapon_effects
weapon STOCKED_TEST WSF_IMPLICIT_WEAPON
   weapon_effects TEST_EFFECT
end_weapon
```

Instance syntax; replace names and inventory according to the read-only specification:

```text
add sensor rf_radar TEST_RF_RADAR
   on
   initial_mode search
end_sensor
add weapon test_weapon STOCKED_TEST
   quantity 2
   update_interval 1 sec
end_weapon
```

RF mode syntax; declare `TX_GAIN` and `RX_GAIN` as top-level `antenna_pattern` definitions using `uniform_pattern` / `peak_gain` before this example:

```text
sensor TEST_RF_RADAR WSF_RADAR_SENSOR
   mode_template
      frame_time 2 sec
      reports_location
      transmitter
         frequency 3000000000 hz
         power 1000 watts
         antenna_pattern TX_GAIN
      end_transmitter
      receiver
         antenna_pattern RX_GAIN
         noise_power -130 dbw
      end_receiver
   end_mode_template
   mode search
      maximum_range 5000 m
   end_mode
end_sensor
```

## Event evidence and Mystic replay

Keep textual assertions in `event_output` and output them to `output/events.evt` under the current backend profile. If replay is requested, also generate an `event_pipe` block in the model-authored source. Use an allowed simple basename under `output/`; select the filename from the request. For example:

```text
event_pipe
   file output/recording.aer
   use_preset default
end_event_pipe
```

AFSIM 2.9.0 `event_pipe.html`, Overview / Commands (`file`, `use_preset`), defines binary AER recording and presets `default`, `low`, `high`, `full`. Existing recordings can be overwritten. Use a fresh version/output directory; do not reuse an old AER to prove a new run.

A nonempty AER is recording evidence only. Mystic must actually load and replay it before reporting replay success. Warlock runs a text scenario interactively; it is not an AER player. Read the separate `afsim-review` Skill for environment discovery and the manual-derived UI workflow.

Do not add network, DIS/XIO, includes or external resources to bypass the code backend's single-file profile. Never launch GUI applications or change their preferences merely because a reference mentions them.
