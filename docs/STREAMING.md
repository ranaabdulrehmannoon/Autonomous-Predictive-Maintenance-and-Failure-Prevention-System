# Industrial Sensor Simulation & Real-Time Streaming Ingestion

This document covers the sensor simulator (`predmaint.simulation`), the
WebSocket streaming ingestion and live event fan-out endpoints
(`predmaint_api.api.routes.streaming`), the configurable inference and sensor-limit
monitoring policies (`predmaint_api.services.monitoring`), and the `predmaint-api simulate`
command-line client.

---

## 1. Synthetic Machine Simulator (`ml/src/predmaint/simulation/`)

Everything produced by `predmaint.simulation` is **synthetic** (`data_origin = "simulated"`,
or `"dataset_replay"` for replayed NASA C-MAPSS turbofan trajectories) and is
explicitly labelled in every message and stored database record.

### 1.1 Physically Correlated Channels & Ornstein-Uhlenbeck Noise
Rather than drawing independent random numbers per channel, `MachineSimulator`
evolves a hidden physical state (`load`, `air_offset_k`, `process_temperature_k`,
`bearing_damage`, `imbalance_mm_s`, `pressure_loss_bar`, `tool_wear_min`,
`operating_hours`) with first-order thermal/mechanical lag and Ornstein-Uhlenbeck
autocorrelated noise:

- **Mechanical load** raises shaft `torque_nm` and lowers `rotational_speed_rpm`
  via motor droop ($r(\text{load}, \text{torque}) \approx +0.90$,
  $r(\text{load}, \text{speed}) \approx -0.94$).
- **Process temperature** (`process_temperature_k`) tracks ambient temperature
  (`air_temperature_k`), mechanical load, and bearing friction with thermal lag.
- **Vibration velocity** (`vibration_mm_s`, RMS) scales with rotational speed,
  load, rotor imbalance, and nonlinearly with bearing damage ($1 + 4.5 \, d^{1.5}$).
- **Hydraulic pressure** (`pressure_bar`) droops under high load, thermal
  expansion, or hydraulic pressure loss.
- **Tool wear** (`tool_wear_min`) accumulates faster under load ($\propto \text{load}^{1.5}$),
  increases cutting torque as the edge dulls past 150 minutes, and resets on
  scheduled tool changes (or maintenance recovery).

### 1.2 Operating States & Built-In Scenarios
All eight operating states are implemented in `OperatingState`:
1. `normal`: Nominal cutting with scheduled tool changes at `200 min`.
2. `increased_load`: Heavier cutting load raising torque and lowering RPM.
3. `excessive_temperature`: Loss of enclosure cooling/ventilation, shrinking the
   heat-dissipation margin between air and process temperature.
4. `abnormal_vibration`: Sudden rotor imbalance or mechanical looseness.
5. `bearing_degradation`: Gradual, accelerating bearing wear ($d \propto \text{progress}^2$).
6. `tool_wear_progression`: Accelerated wear (`2.2x`) with routine tool replacement skipped.
7. `failure_development`: Compound late-stage fault combining bearing wear, load,
   heating, and hydraulic pressure drop.
8. `maintenance_recovery`: Replaces worn bearings and cutting tools, rebalances the
   rotor, restores pressure, and lets temperatures relax back to nominal.

Named scenarios (`SCENARIOS` in `ml/src/predmaint/simulation/scenarios.py`):
`normal`, `increased_load`, `torque_overload`, `thermal_overload`,
`abnormal_vibration`, `bearing_degradation`, `tool_wear`, and `full_lifecycle`.

---

## 2. WebSocket Protocols (`/api/v1/ws/ingest` and `/api/v1/ws/events`)

Authentication accepts either `Authorization: Bearer <token>` or `?token=<token>`.

### 2.1 Ingestion WebSocket: `WS /api/v1/ws/ingest` (`engineer` or `admin`)

1. **Handshake:** Server sends a `ready` frame containing the active `inference_policy`.
2. **Client Reading Frame (`ReadingMessage`):**
   ```json
   {
     "type": "reading",
     "machine": "SIM-CNC-001",
     "seq": 1,
     "stream_id": "9f8c2a1b4e5d6f708192a3b4c5d6e7f8",
     "source": "simulated",
     "snapshot": {
       "type": "M",
       "air_temperature_k": 299.42,
       "process_temperature_k": 309.48,
       "rotational_speed_rpm": 1498.3,
       "torque_nm": 40.25,
       "tool_wear_min": 18.4,
       "vibration_mm_s": 1.812,
       "pressure_bar": 5.994,
       "operating_hours": 1420.5167
     },
     "context": {
       "data_origin": "simulated",
       "simulator": {
         "state": "normal",
         "scenario": "bearing_degradation",
         "seed": 42,
         "step": 1,
         "elapsed_seconds": 60.0
       }
     }
   }
   ```
3. **Server Acknowledgement Frame (`ack`):**
   ```json
   {
     "type": "ack",
     "seq": 1,
     "machine_id": 1,
     "reading_id": 1,
     "duplicate": false,
     "inference": {
       "reason": "first_reading",
       "health_assessment_id": 1,
       "risk_level": "healthy",
       "failure_probability": 0.0012,
       "is_failure_predicted": false,
       "anomaly_score": 0.2145,
       "is_anomaly": false
     },
     "inference_error": null,
     "events": [
       {
         "type": "event",
         "id": 1,
         "event_type": "health_changed",
         "severity": "info",
         "machine_id": 1,
         "machine": "SIM-CNC-001",
         "title": "SIM-CNC-001: health unknown -> healthy",
         "message": "NORMAL OPERATION: Telemetry is within nominal operating envelope and risk thresholds.",
         "payload": {"from": null, "to": "healthy"},
         "health_assessment_id": 1,
         "sensor_reading_id": 1,
         "created_at": "2026-11-11T16:45:00+00:00"
       }
     ],
     "ticket": null
   }
   ```
4. **Error Handling & Reconnection:**
   - Invalid frames return `{"type": "error", "seq": ..., "code": "...", "message": "..."}`
     while keeping the WebSocket open (closing with `1008` only after
     `PDM_API_STREAM_MAX_CONSECUTIVE_ERRORS`, default `25`).
   - Reconnecting senders resend any unacknowledged `(stream_id, seq)` reading; if
     already committed, the server replies with `"duplicate": true` without storing a
     second row or re-running inference.

### 2.2 Live Event Feed WebSocket: `WS /api/v1/ws/events` (`viewer` or above)

- Optional query parameters:
  - `machine_id=<id>` (repeatable): subscribe only to specific machines.
  - `replay=<N>` (`0..200`): immediately replay the last `N` published events with `"replayed": true`.
  - `readings=true`: also receive every accepted reading as a `{"type": "reading", ...}`
    message (machine, reading id, timestamp, cycle, source, channel values, the
    risk level if a model ran, and the inference reason). Off by default; readings
    are never replayed and never counted as events. The dashboard uses this to
    draw live charts without polling.
- Events are published from an SQLAlchemy `after_commit` hook, guaranteeing that
  subscribers never receive events from rolled-back transactions.

---

## 3. Automated Inference Policy & Rule-Based Sensor Limits

To avoid running expensive SHAP-backed model inference on every steady reading:
- **Snapshot machines (`ai4i_snapshot`):**
  - Runs on the first reading (`first_reading`), then every
    `PDM_API_STREAM_ASSESS_EVERY_N_READINGS` (default `10`, `scheduled`).
  - Runs early (`limit_change` or `input_change:<channels>`) when a sensor limit
    worsens or a model input jumps by more than `PDM_API_STREAM_CHANGE_TRIGGER_SIGMA`
    (default `4.0` standard deviations from its EWMA baseline), respecting a
    cooldown of `PDM_API_STREAM_MIN_READINGS_BETWEEN_INFERENCE` (default `3`).
- **Turbofan engines (`cmapss_engine`):**
  - Waits until `PDM_API_STREAM_RUL_MIN_CYCLES` (default `30` cycles, matching the
    LSTM sequence window) are stored (`window_filled`), then runs every
    `PDM_API_STREAM_RUL_EVERY_N_CYCLES` (default `5` cycles, `scheduled`).
- **Rule-Based Sensor Limits (`ChannelLimit`):**
  - Watches `vibration_mm_s` (`warning=4.5`, `alarm=7.1`), `pressure_bar`
    (`warning=5.0`, `alarm=4.2`, low), and `process_temperature_k`
    (`warning=315.0`, `alarm=318.0`) on every reading with configurable `debounce`
    (default `3` readings) and `hysteresis` (`5%`).

---

## 4. CLI Simulation Commands

```bash
# List all built-in operating scenarios and their phase lengths
uv run predmaint-api simulate --list-scenarios

# Dry-run: print JSON messages to stdout without connecting to a server
uv run predmaint-api simulate --dry-run --machines 2 --engines 1 --steps 5 --seed 42

# Stream 3 simulated CNC machines and 1 C-MAPSS turbofan engine to a running server
uv run predmaint-api simulate --url http://127.0.0.1:8000 --email you@example.com \
  --machines 3 --engines 1 --interval 0.2 --seed 42
```
