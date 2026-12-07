# What each number represents

| Model input or test decision | Value or method | Origin |
|---|---|---|
| Object and support | `rect1` steel square on plywood | MIT validation archive; filenames identify shape, surface, edge, contact coordinate, angle and repeat. |
| Side, thickness, mass | 90 mm, 13 mm, 0.8374 kg | MIT shape configuration; Yu et al., §IV and Table III report 837 g rounded. |
| Yaw inertia | 0.00113049 kg m² | Uniform solid square, computed from the model's side and mass. MIT's shape configuration lists 0.001131 kg m². |
| Pusher radius | 4.75 mm | The experiment used a 9.5 mm diameter cylindrical tip. |
| Pusher actuation | Two horizontal slide coordinates driven by the measured tip trajectory; 100 kg surrogate, modelled active cylinder half-height 9 mm | Numerical approximation in the baseline. This mass belongs to the proxy used for replay; physical pusher mass was not fitted. |
| Plywood sliding friction | A grid fit minimizing planar force-vector RMSE on centred pushes; historical values 1.0 and 0.25 | 1.0 is MuJoCo's default sliding-friction comparison; 0.25 was selected in the small historical support fit. |
| Tip–steel sliding friction | Literature reference about 0.25; historical endpoint fit 0.50; stage F estimates sliding from measured force and motion | Yu et al., §IV reports an independent variable-slope experiment. The paper's value, a motion-conditioned estimate and an equivalent simulation fit have different meanings. |
| Integration and solver | Nominal 1 ms, Newton, implicitfast, elliptic friction cone, 80 iterations | Historical model settings, held fixed in the main comparison aside from the declared interventions. |
| Contact pairs | 3 contact dimensions, solref=(0.006,1), explicit friction per pair | Historical numerical settings. The compiled XML and model audit record resolved values. |
| Support interventions | Box vs grid of massless distributed pads; NoSlip disabled or 5 iterations in the designated arm | Controlled numerical interventions. Preserved body mass, inertia and pusher-side contact. The unit output records the interventions actually run and control settings. |
| Pose and force signals | Robot-frame tip x/y, object x/y/yaw, reaction on the pusher | MIT's independently timestamped channels. The simulation consumes the measured pusher motion and the initial object state; pose and force at later times provide the scores. |
| Placement rule | Advance ≥6 mm, absolute lateral shift ≤2 mm, absolute yaw change ≤3° | Study-defined tolerance on the first/last 10 ms median poses. The public dataset supplies continuous measurements, and no factory acceptance policy is implied. |
| Force score | RMSE of the two-dimensional force-vector difference in N, between 10% and 90% of the measured pusher displacement | Historical scoring convention, distinct from averaging the RMSE of each force axis. |
| Placement loss | Squared lateral error / (2 mm)² + squared wrapped yaw error / (3°)² | Study-defined endpoint objective; use the per-trial component errors and confusion counts to interpret its value. |

## Upstream references

- Experiments, file conventions, data links and unreliable records. [MIT MCube Push Dataset](https://mcube.mit.edu/push-dataset/)
- K.-T. Yu, M. Bauza, N. Fazeli and A. Rodriguez. *More than a Million Ways to Be Pushed: A High-Fidelity Experimental Dataset of Planar Pushing.* IROS, 2016. [Paper](https://arxiv.org/abs/1604.04038)
- M. Bauza and A. Rodriguez. *A Probabilistic Data-Driven Model for Planar Pushing.* ICRA, 2017. [Paper](https://arxiv.org/abs/1704.03033)
- MIT acquisition code, frozen revision. [Shape configuration](https://github.com/peterkty/pnpush/blob/c8352f5fe9a4f03aa07bf3753e04ca7898df6e1f/catkin_ws/src/pnpush_config/src/config/shape_db.py) · [Collection script](https://github.com/peterkty/pnpush/blob/c8352f5fe9a4f03aa07bf3753e04ca7898df6e1f/catkin_ws/src/pnpush_planning/src/collect_grid_for_validation.py)
- Simulation method and numerical settings. [MuJoCo 3.3.7 modeling](https://mujoco.readthedocs.io/en/3.3.7/modeling.html) · [XML reference](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html)

The source archive and unreliable-record URLs and metadata digests are recorded in `design/sampling/inputs/provenance.json`. The selection uses the website's *Validation dataset for modeling*, specifically the rect1 JSON archive.
