# V3.5C — CAD, USD and live MJWarp inertial comparison

Source `logs/argo_cad_inertia_audit.zip` SHA256 `6df8aa5bd6ae41eb0af7bc973fd0e20d60d5ec7abb6d36b80f19a76e201458c8`. Verified 47 manifest entries. No supplied executable required. Reconstructed the 11 straight FLU bodies from individual component tensors using *equivalent* parent transforms (linkage masses frozen to shank); checked against straight_reference.json. The saved −0.53° posture is not a hardware offset. Canonical USD unchanged (SHA256 `3f3fc13e70d21e2b96d4d4fac0c1b20e79b6ee994532790a9fa10516a0cd99a7`).

```bash
mkdir -p outputs/v35c
.venv/bin/python scripts/probe_v35c.py >outputs/v35c/live.log
.venv/bin/python scripts/audit_v35c.py >outputs/v35c/audit.txt
for mode in fixed native dense equal half quarter ankles combined; do
  .venv/bin/python scripts/identify_v35c.py "$mode" >"outputs/v35c/$mode.log" || exit 1
done
.venv/bin/python scripts/report_v35c.py
```

## Straight-reference comparison

Mass kg, Z relative to hip midpoint in mm, I about aggregate COM in kg m². Solver row is elementwise median of 320 startup-randomized worlds (seed 151) reconstructed straight, not the measured standing posture. These are rigid-body properties, excluding armature and equivalent external torques.

|Source|Total|Torso|Z|Ixx|Iyy|Izz|
|---|---:|---:|---:|---:|---:|---:|
|CAD as supplied|1.7721|.8182|−66.63|.06338|.05721|.00716|
|CAD measured pad proxy|1.7756|.8182|−67.33|.06384|.05765|.00719|
|CAD dense hardware + pad proxy|1.9077|.8290|−76.43|.07020|.06330|.00798|
|Canonical USD|1.9505|.9843|−54.20|.06842|.06202|.00738|
|V3.4B live physics used for G qualification|2.0043|~1.03|−51.82|.07056|.06407|.00750|

USD torso mass exceeds native CAD by 166.1 g, COM within 0.007 mm. USD has diagonal-only tensors, including isotropic 1e−6 intermediate ankles vs CAD principal moments 4.35e−8 to 1.325e−7. Largest local COM mismatch 3.16 mm at shank. Straight body-origin differences ≤0.142 mm. Solver axes match CAD. Reconstructing live tensors using wxyz inertial rotations, all mass-normalized tensors agree with USD to <1e−6 relative Frobenius error. Principal-axis reordering is not a conversion error. All ten armatures are 0.01 kg m². Neither rotor inertia nor actual battery/fastener masses are identified by this comparison.

Step 192: supplied rounded joint pose gives +0.587 mm L−R flat sole in torso coordinates. Actual logged angles give +0.446 mm; using measured attitude and CAD lowest vertices plus 1 mm underside maps gives −4.050 mm. First left scheduled window range −7.39 to −1.12 mm. Step 238 and 240 right minus left +15.41 and +3.83 mm (previous box estimate +18.63 and +7.59). These are relative FK, not absolute clearance/contact. Step 179 already −4.01 mm; mounting, calibration, sampling skew, EVA and structural errors remain.

## Recorded-target experiments

5,120 simulations. Same V3.5B trajectory, thresholds, delay, randomization seeds and five friction groups. Disable base and foot mass randomization for all eight conditions. Keep joint geometry, collider, external wrench model and servo gains fixed. Temporary USD layers change only mass, COM and full central inertia expressed via principal axes. Reject runs failing live tensor or armature checks. Reference all matched settings to `fixed`, not to the randomized V3.5B group. `outputs/v35c/comparison.csv` gives all valid through 200 per case and 245 common valid draws; identical non-mass static draws checked. Open-loop validity is not policy survival.

- `fixed`: canonical USD including 46.69 g feet. `native`: CAD with only pad mass changed to 34.25 g each, normalized pad distribution retained. `dense`: additionally change 225 suspect hardware densities to 7800 kg/m³. `equal`: distribute remaining 42.82 g proportionally over dense-case torso to match fixed total. Both CAD batteries retained. These are sensitivities, not proposed hardware values.
- `half`, `quarter`: fixed with 0.005 or 0.0025 armature all joints. `ankles`: 0.0025 ankles only. `combined`: equal with 0.005 all. No retuning of gains, so reduced armature also changes the servo response.

No complete matches among 2,861 valid replays; 2,837 had left <1 N and right >5 N at 192. Common median roll change +9.01…9.29° vs +0.25° measured. Equal-mass redistribution changed median 192 left gap from 26.25 to 26.04 mm. Quarter armature increased yaw at 200 from 2.33 to 4.34° vs physical 25.71°, but worsened displacement RMSE from 0.78 to 1.12°. No promotion. The missing transfer remains unexplained. Next compare measured and simulated angular impulse, use per-servo and native gyro chronology, and bound feasible support moments rather than fitting further mass multipliers. No policy, physical code, or hardware changes.
