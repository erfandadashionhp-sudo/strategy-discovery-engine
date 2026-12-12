# Behavioral Discovery Engine (M1)

Research module for causal short-horizon behavior features and recurring-state discovery.

- `build_tick_features(ticks, rule="1min")`: requires BID/ASK; accepts a DatetimeIndex, Time, or DATE + TIME. LAST and VOLUME are optional.
- `build_candle_features(candles)`: requires OPEN/HIGH/LOW/CLOSE; TICKVOL is optional.
- `classify_crowd_behavior(features)`: labels synchronized directional activity, disagreement, and high activity with little price progress.
- `discover_recurring_patterns(features, close, horizon=5)`: quantizes feature states and evaluates subsequent close-to-close outcomes.

Features at timestamp t use current and past observations only. Forward returns are evaluation-only and must not enter model features. Use chronological train/validation/holdout splits before selecting patterns. "Herd-like" is an observable proxy, not proof of trader identities, intentions, or coordination.

Run tests: `python -m unittest tests.test_behavioral_engine -v`
