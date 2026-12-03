# config

Machine configuration for the workshop. Each file matches the config shown on the workshop pages.

- `cell.json`: the machine config from Phase 2. It configures every resource in the cell: the xArm6 and its gripper, both cameras, the SO-ARM101 leader and its gripper, the table obstacle, the two home-pose switches, and the `teleop` service. The four captured components carry disabled 10 Hz capture configs that Phase 3's capture control sensor turns on. Paste it into your machine's JSON config, keep the resource names, then edit the per-cell values:
  - `components.xarm.attributes.host`
  - `components.leader-arm.attributes.port`
  - `components.scene-cam.attributes.video_path`
  - the `table` geometry and frame
  - the teleop mapping: `scale`, `origin_translation_mm`, `origin_orientation`, and, if your gripper mirrors backwards, `gripper_invert`
- `policy.json`: the module, model package, and policy and controller services from Phase 6, plus the optional `episode-runner` service from Phase 7. Add its entries to your machine's JSON config, and replace `<org-id>` and `<model-version>` with your organization ID and the model version your training job produced.

The capture control sensor and data manager from Phase 3 aren't here. The Phase 3 page shows them in full.

Module versions are pinned to the versions the workshop pages were written against. `viam:obstacle-pack` has only prereleases, so it's pinned to one.
