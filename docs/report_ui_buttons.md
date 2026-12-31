# ToEdge UI and model compilation audit

31 December 2026 · `bug_fix` · audited code `a084b7a`

**Hailo has the remaining discrepancies.** Five controls work only in part. The clearest failure is **NMS → None (Disabled)**. Both the preview and worker leave the bundled YOLOv5 NMS command active. The other five vendors had no confirmed application-level failures in the paths checked.

## Results by vendor

| Vendor | PASS | PASS (Conditional) | PARTIAL | FAIL | N/A | Fields |
|---|---:|---:|---:|---:|---:|---:|
| DEEPX | 4 | 16 | 0 | 0 | 3 | 23 |
| Hailo | 3 | 30 | 5 | 0 | 5 | 43 |
| NXP | 2 | 13 | 0 | 0 | 3 | 18 |
| Qualcomm QAIRT | 4 | 9 | 0 | 0 | 3 | 16 |
| Qualcomm AI Hub | 2 | 3 | 0 | 0 | 1 | 6 |
| Axelera Metis | 4 | 9 | 0 | 0 | 3 | 16 |
| **Total** | 19 | 80 | 5 | 0 | 18 | **122** |

**99 of 104 compilation-related fields passed** within the checks described below. The new Hailo control for clearing uploaded compression ratios brings the inventory to 122. The 18 N/A entries are analysis controls and export notes. Shared actions are listed separately.

- **PASS** — The selected value reaches the intended application or worker operation.
- **PASS (Conditional)** — Works when its stated prerequisite is met. For example, DEEPX PPU Architecture Type writes 0, 1 or 2 when PPU is enabled and a valid layer map is supplied. This is expected behavior.
- **PARTIAL** — Some settings work, but an option, interaction or promised effect has a gap.
- **FAIL** — The specified action does not produce its stated effect. No entire field failed across all choices. H1 identifies a failing option.
- **N/A** — The control is intentionally outside model compilation.

## What still needs work

The four findings below account for five PARTIAL field rows. The model script row summarizes several interactions. The option-level FAIL is included in its parent field’s PARTIAL rating and is not counted twice.

| ID | Control and verdict | Reproduction and observed effect | Acceptance check |
|---|---|---|---|
| H1 | **FAIL** for Hailo NMS → None (Disabled) | Use the bundled `vendor_containers/hailo/cmon/model_script.alls:3` and set `meta_arch=""`. Both preview and worker retained `nms_postprocess(meta_arch=yolov5, engine=cpu)`. The UI says disabled while NMS remains in the optimization script. | Give “inherit” and “disable” distinct meanings. Verify explicit disable removes active NMS from the text loaded by the runner. |
| H2 | **PARTIAL** for NMS overrides | Start with YOLOv8, `nms_scores_th=0.3` and `classes=80` in the script. Select YOLOv8 and set only IoU to 0.6. Both paths emitted `nms_postprocess(meta_arch=yolov8, engine=cpu, nms_iou_th=0.6)`. The uploaded score and class count disappeared. | Merge compatible inline arguments or warn before replacing them. Keep intentional exclusions for JSON and decode-only modes. |
| H3 | **PARTIAL** for input conversion and resize | Replacing uploaded `colors = input_conversion(...)` and `scale = resize(...)` changed the names to `input_conversion1` and `resize1` in both paths. Later references to old names were left unchanged. Selecting None (RGB) also kept an uploaded RGB-to-BGR conversion. | Preserve assignment names and references. Distinguish keeping an uploaded conversion from removing it. Test named calls in the saved script and runner input. |
| H4 | **PARTIAL** for deterministic optimization | The help promises TensorFlow determinism. The traced setting emits `set_seed(seed=...)`. No separate deterministic-operation setting was found. This is a gap in the promise, not evidence that two real builds differed. | Describe the control as seeding or verify deterministic operations and repeatability with a supported SDK. |

**Practical check before a Hailo export.** Compare As uploaded, Optimization and Compilation. Inspect NMS, resize and color conversion in Optimization. Inspect the resource limit in Compilation. The download button exports the optimization script. The compiler consumes the optimized HAR plus the separate compile script. The compile stage extracts allocator, platform, performance and resources directives. Optimization-only commands need not appear twice.

## Verification

- Ran `python -m unittest discover -s tests` against a fresh archive of the branch. **204 tests passed**. The production frontend build passed. Lint exited successfully with eight warnings.
- Loaded all six registered adapters and checked every declared field against the tables below. For **109 editable fields**, made **238 temporary save and reload checks** through the workspace service, including every serialized select choice, both switch states and slider endpoints. These isolate persistence from validation of complete combinations. The other 13 entries use file, folder or analysis routes.
- Compared 36 combinations of resize, interpolation, pad position and channel order per vendor against the host preview function using a nonsquare image and pad value 17. DEEPX, NXP, Axelera and QAIRT each matched **36/36**. QAIRT used None for this comparison. Hailo uses the host calibration pipeline. AI Hub has no local calibration panel.
- Rechecked the Hailo patches directly in Python. The original size 128 survived a batch change to 8. Uploaded level 1 retained resource cap 0.7 despite UI max. The suite also checked zero-ratio inheritance, explicit clearing, failed-upload rollback, NMS paths, both performance priorities and recovery from stale caps.
- `tests/test_ui_controls.py` exercises FastAPI uploads and a DEEPX model with the compiler subprocess mocked. It verifies both minmax and ema in the JSON at the actual command boundary. AI Hub checks cover the device-filter dictionary. No live browser clicks, vendor SDK compilations, cloud submissions or hardware inference were performed. PASS describes the application path through the indicated boundary.

## Shared actions

These actions are separate from the field counts. React paths start at `frontend/src/features/workspace/`. API lines refer to `app/api/v1.py`.

| Action | Verdict | Scope and evidence |
|---|---|---|
| Advanced, section toggles, search and clear filter | N/A | All vendors. Visibility only. `fields.ts` and `settings-card.tsx`. |
| Select, switch, slider, text, number, reset | PASS | Typed values and defaults flow through `field-controls.tsx`, API 152–172 and `app/services/workspace.py:250–315`. Individual exceptions appear below. |
| Upload ONNX, simplify on upload, clear model | PASS (Conditional) | All vendors. Simplify applies to the next upload. Clear removes the selection. API 222–264 and `app/services/uploads.py:80–174`. |
| Import recipe | PASS (Conditional) | Accepted settings populate the workspace. API 174–220 and `app/services/recipes.py`. |
| Export recipe | N/A | Downloads a configuration without launching a job. API 174–186. |
| Upload or clear calibration images | PASS (Conditional) | Local vendors. Clear permits synthetic fallback. Sample controls appear for uploads. NXP FP16 skips representative data. API 266–316. |
| Previous and next preview image | N/A | Changes the displayed sample. API 317–345. BGR previews are rendered in RGB for display. |
| SDK package upload, build, cancel build, remove version and save token | N/A | Manage installation or credentials where supported. API 782–850. |
| SDK selection | PASS (Conditional) | Multiple installed versions without a visible runtime profile. NXP i.MX 95 uses the profile instead. `export-panel.tsx:90–96,142–158` and `app/core/converter.py:1345–1374`. |
| Hailo preflight and refresh | N/A | Environment and effective settings diagnostics. API 516–526. |
| Run analysis, cancel analysis and open report | N/A | Local vendors. Analysis now waits for pending saves. `analytics-section.tsx:45–66` and API 575–663. |
| Apply analysis suggestion | PASS (Conditional) | Where offered, writes overrides for a subsequent export. API 663–710. |
| Start export and keyboard shortcut | PASS (Conditional) | Requires readiness and successful save flush. `export-panel.tsx:99–122`, API 712–729 and `app/core/converter.py:1251–1374`. |
| Cancel export, open run and download artifacts | N/A | Job management and retrieval. API 729–780. No compiler setting is expected. |

## Field evidence

Declaration references use `app/vendors/<slug>.py`, `app/vendors/base.py` or `app/core/normalization.py`. Worker line numbers are relative to the file named under each vendor. Shared analysis worker references use `vendor_containers/onnx/cmon/app/sensitivity.py`. Conditions describe when a control takes effect. Each reused field counts once for each vendor that exposes it.

## DEEPX

23 controls · `vendor_containers/deepx/cmon/app/convert.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| Target NPU | **PASS (Conditional)** | `target.npu` | deepx:194 | DX-M1 is the only supported target. The worker rejects others and uses the fixed compiler target without a separate chip flag. 402–405,477–488. |
| Calibration Directory | **PASS (Conditional)** | `calibration.directory` | base:503 | Uploaded data is staged for calibration. Without images, synthetic fallback is available. |
| Resize Strategy | **PASS (Conditional)** | `calibration.preprocessing.resize_strategy` | base:165 | Resize strategy for uploaded images. PNG preparation 105–160,443–458. BGR also reverses RGB statistics. |
| Interpolation | **PASS (Conditional)** | `calibration.preprocessing.interpolation` | base:182 | Interpolation filter for uploaded images. PNG preparation 105–160,443–458. BGR also reverses RGB statistics. |
| Pad Value (0–255) | **PASS (Conditional)** | `calibration.preprocessing.pad_value` | base:199 | Letterbox fill for uploaded images. PNG preparation 105–160,443–458. BGR also reverses RGB statistics. |
| Pad Position | **PASS (Conditional)** | `calibration.preprocessing.pad_position` | base:211 | Letterbox placement for uploaded images. PNG preparation 105–160,443–458. BGR also reverses RGB statistics. |
| Color Format | **PASS (Conditional)** | `calibration.preprocessing.color_format` | base:228 | Channel order for uploaded images. PNG preparation 105–160,443–458. BGR also reverses RGB statistics. |
| Calibration Sample Count | **N/A** | `analytics.data_count` | base:38 | limits ONNX sensitivity samples. onnx/cmon/app/sensitivity.py:861–881 |
| Quantization Sensitivity Analysis | **N/A** | `analytics.action` | base:52 | separate sensitivity run, cancel and report. See shared actions. |
| Calibration Method | **PASS** | `calibration.method` | deepx:211 | Both ema and minmax reached calibration_method in the JSON supplied with dxcom -c. Tested through FastAPI and a mocked compiler. 409–411,443–488. |
| Calibration Samples | **PASS (Conditional)** | `calibration.num_samples` | deepx:223 | With uploaded images, positive integers are capped at available images. Zero, negative and fractional values are rejected. 383–412,443–454. |
| Input Normalization | **PASS** | `calibration.normalization.preset` | normalization:235 | dx_config default_loader uses div, normalize or neither. 223–245,347–380 |
| Normalization Mean (RGB) | **PASS (Conditional)** | `calibration.normalization.mean` | normalization:250 | dx_config default_loader uses div, normalize or neither. 223–245,347–380 Custom preset only. |
| Normalization Std (RGB) | **PASS (Conditional)** | `calibration.normalization.std` | normalization:263 | dx_config default_loader uses div, normalize or neither. 223–245,347–380 Custom preset only. |
| Enable NPU Post-Processing (PPU) | **PASS** | `ppu.enabled` | deepx:243 | Off omits ppu. On validates the layer map and includes the object. 246–330,378–381. |
| PPU Architecture Type | **PASS (Conditional)** | `ppu.type` | deepx:256 | Enable PPU and supply a compatible head map. YOLO_BASE, YOLO_ANCHORFREE and YOLOV8 emit 0, 1 and 2 respectively. 246–258,310–326. |
| Number of Classes | **PASS (Conditional)** | `ppu.num_classes` | deepx:270 | Enabled PPU writes num_classes. 258–265,319–326. |
| Confidence Threshold | **PASS (Conditional)** | `ppu.conf_thres` | deepx:284 | Enabled PPU writes conf_thres. 265–272,319–326. |
| Score Activation | **PASS (Conditional)** | `ppu.activation` | deepx:299 | Enabled PPU emits Sigmoid or Linear. None omits activation. The SDK default for an omitted field remains unverified. 272–279,327–329. |
| Top-K Detections | **PASS (Conditional)** | `ppu.topk` | deepx:312 | Enabled PPU writes topk. 279–286,319–326. |
| Detection Head Layer Map (JSON) | **PASS (Conditional)** | `ppu.layer` | deepx:326 | Upload, view or clear JSON. With PPU enabled, type 0 requires an object and types 1/2 require a list of heads. Contents become layer. 286–326. |
| Output Name | **PASS** | `output.name` | base:560 | Names the DXNN output and checks that the binary exists and is fresh. 414–420,469–521. |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |

## Hailo

43 controls · `vendor_containers/hailo/cmon/app/converter.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| Target Chip Architecture | **PASS** | `hardware.hw_arch` | hailo:1715 | SDK-compatible chip selection feeds ClientRunner and chip restrictions. 2426,2710–2720. |
| Calibration Directory | **PASS (Conditional)** | `calibration.directory` | base:503 | Uploaded data is staged for calibration. Without images, synthetic fallback is available. |
| Resize Strategy | **PASS (Conditional)** | `calibration.preprocessing.resize_strategy` | base:165 | Resize strategy for uploaded images. Host builds stacked data.npy. Adapter 2471–2508 and worker 2722–2757. |
| Interpolation | **PASS (Conditional)** | `calibration.preprocessing.interpolation` | base:182 | Interpolation filter for uploaded images. Host builds stacked data.npy. Adapter 2471–2508 and worker 2722–2757. |
| Pad Value (0–255) | **PASS (Conditional)** | `calibration.preprocessing.pad_value` | base:199 | Letterbox fill for uploaded images. Host builds stacked data.npy. Adapter 2471–2508 and worker 2722–2757. |
| Pad Position | **PASS (Conditional)** | `calibration.preprocessing.pad_position` | base:211 | Letterbox placement for uploaded images. Host builds stacked data.npy. Adapter 2471–2508 and worker 2722–2757. |
| Color Format | **PASS (Conditional)** | `calibration.preprocessing.color_format` | base:228 | Channel order for uploaded images. Host builds stacked data.npy. Adapter 2471–2508 and worker 2722–2757. |
| Insert normalization from UI | **PASS (Conditional)** | `optimize.normalization.mode` | hailo:1737 | ui patches normalization, script preserves normalization calls only. 601–685 |
| Input Normalization | **PASS (Conditional)** | `optimize.normalization.preset` | normalization:235 | UI mode emits normalization in the optimization script. 601–685 |
| Normalization Mean (RGB) | **PASS (Conditional)** | `optimize.normalization.mean` | normalization:250 | UI mode emits normalization in the optimization script. 601–685 Custom preset only. |
| Normalization Std (RGB) | **PASS (Conditional)** | `optimize.normalization.std` | normalization:263 | UI mode emits normalization in the optimization script. 601–685 Custom preset only. |
| Noise Analysis Sample Count | **N/A** | `analytics.data_count` | hailo:1767 | Limits analysis samples to available data. 3060–3127. |
| Analysis Dataset Folder | **N/A** | `analytics.dataset_directory` | hailo:1783 | Optional separate analysis dataset, otherwise calibration data. 3068–3099. |
| Analysis Batch Size | **N/A** | `analytics.batch_size` | hailo:1795 | Passed to the analysis call. 3127. |
| Layer Noise & Sensitivity Analysis | **N/A** | `analytics.action` | hailo:1806 | Run, cancel and open the analysis report. Applying suggested overrides changes the next export. API 575–710. |
| Model Script (.alls) | **PARTIAL** | `optimize.model_script` | hailo:1820 | Upload and rollback work. Preview shows both stages. UI overrides can still remove uploaded settings or rename assignments. See H1–H3. 2656–2720,2773–2821. |
| Optimization Level | **PASS (Conditional)** | `optimize.flavor.optimization_level` | hailo:1835 | Slider 0–4 sets the requested level while preserving unrelated keywords. GPU and dataset limits can reduce effective effort. 1158–1182,2722–2757. |
| Compression Level | **PASS** | `optimize.flavor.compression_level` | hailo:1850 | Slider 0–5 updates compression_level without dropping extra flavor arguments. 1158–1182. |
| Per-Layer .alls Overrides | **PASS (Conditional)** | `optimize.layer_overrides` | hailo:1865 | Nonempty, validated lines are appended once before optimization. Hailo-15L restrictions apply. 687–716,2677–2678,2710–2720. |
| End Node Names | **PASS (Conditional)** | `parser.end_node_names` | hailo:1877 | A JSON list or comma-separated names goes to the parser. Blank uses model outputs. 2364–2371,2432,2534. |
| Compiler Optimization Level | **PASS (Conditional)** | `compile.compiler_optimization_level` | hailo:1889 | The UI supplies the level when the script has no performance_param. An uploaded command disables the selector and takes precedence. 1468–1508. |
| Max Resource Utilization | **PASS (Conditional)** | `compile.resources.max_utilization` | hailo:1906 | Effective levels 0/1 permit a cap. Levels 2/max require automatic allocation. A conflicting saved cap stays visible for clearing. 1506–1530 and tests/test_ui_controls.py:127–167. |
| Calibset Size | **PASS (Conditional)** | `optimize.calibration_params.calibset_size` | hailo:1926 | A supplied value updates calibset_size only. Blank inherits the script. 1125–1157. |
| Calibration Batch Size | **PASS (Conditional)** | `optimize.calibration_params.batch_size` | hailo:1940 | Changing batch size from 4 to 8 retained the uploaded calibset_size of 128. Blank inherits. 1125–1157. |
| Clear uploaded ratios when both UI ratios are zero | **PASS (Conditional)** | `optimize.compression_params.clear_uploaded_ratios` | hailo:1954 | When both UI ratios are zero, checking this explicitly clears existing ratios. Unchecked preserves them. 1183–1213. |
| Auto 4-bit Weights Ratio | **PASS (Conditional)** | `optimize.compression_params.auto_4bit_weights_ratio` | hailo:1965 | A nonzero UI ratio overrides the pair. Both zero inherit unless clearing is selected. Extra arguments survive. 1183–1213. |
| Auto 16-bit Weights Ratio | **PASS (Conditional)** | `optimize.compression_params.auto_16bit_weights_ratio` | hailo:1979 | Full 16-bit requires zero 4-bit and supported hardware. Both zero inherit unless explicitly cleared. 1027–1070,1183–1213. |
| Deterministic Optimization | **PARTIAL** | `optimize.determinism.enabled` | hailo:1992 | The switch inserts set_seed. The help promises TensorFlow determinism beyond the seed operation traced here. See H4. 1214–1231,2686–2687. |
| Random Seed | **PASS (Conditional)** | `optimize.determinism.seed` | hailo:2004 | Enabled determinism emits set_seed with the selected integer. Off leaves an uploaded seed intact. 1214–1231. |
| Input Conversion | **PARTIAL** | `optimize.input_conversion.mode` | hailo:2018 | Explicit conversion works but renames an uploaded assignment. None (RGB) retains an uploaded conversion. See H3. 916–940. |
| Enable on-chip / CPU input resize | **PARTIAL** | `optimize.resize.enabled` | hailo:2034 | Enabling writes resize and changes calibration dimensions. Replacing an existing command renames its assignment. Off inherits the script. See H3. 882–915 and adapter 2471–2508. |
| Resize Input Height | **PASS (Conditional)** | `optimize.resize.height` | hailo:2046 | first resize_shapes value when enabled. 891–899 |
| Resize Input Width | **PASS (Conditional)** | `optimize.resize.width` | hailo:2061 | second resize_shapes value when enabled. 891–899 |
| Resize Method | **PASS (Conditional)** | `optimize.resize.method` | hailo:2076 | resize_method when enabled. 891–899 |
| Resize Engine | **PASS (Conditional)** | `optimize.resize.engine` | hailo:2090 | engine when enabled. 891–899 |
| NMS Meta Architecture | **PARTIAL** | `optimize.nms.meta_arch` | hailo:2104 | Explicit selection emits CPU NMS. None (Disabled) leaves existing NMS active. Replacing a call can drop other values. See H1–H2. 1318–1371. |
| NMS Config JSON | **PASS (Conditional)** | `optimize.nms.config_json` | hailo:2119 | With an architecture selected, the attached JSON supplies the path and supersedes inline thresholds and classes. Upload, view and clear use the file API. 1336–1346,2690–2703. |
| BBox Decoding Only | **PASS (Conditional)** | `optimize.nms.bbox_decoding_only` | hailo:2134 | With NMS configured, true emits bbox_decoding_only and skips inline thresholds. 1339–1356. |
| NMS Score Threshold | **PASS (Conditional)** | `optimize.nms.nms_scores_th` | hailo:2150 | An entered score threshold is emitted for inline NMS without JSON or decode-only. See H2 for inherited values. 1355–1362. |
| NMS IoU Threshold | **PASS (Conditional)** | `optimize.nms.nms_iou_th` | hailo:2171 | An entered IoU threshold is emitted for inline NMS without JSON or decode-only. See H2 for inherited values. 1355–1362. |
| Classes | **PASS (Conditional)** | `optimize.nms.classes` | hailo:2192 | An explicit class count works with inline NMS, including decode-only. JSON owns the count when attached. 1346–1363. |
| Output Name | **PASS** | `output.name` | base:560 | HAR and HEF paths in app/core/converter.py:153–157 |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |

## NXP

18 controls · `vendor_containers/nxp/cmon/app/converter.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| Target SoC | **PASS** | `target.soc` | nxp:59 | imx8mp generates generic TFLite. imx95 adds Neutron --target imx95. 74–88,195–212,310–330 |
| Neutron SDK / BSP | **PASS (Conditional)** | `target.runtime_profile` | nxp:71 | imx95 selects the Neutron image tag through app/vendors/nxp.py:253–263. No profile argument for imx8mp. |
| Calibration Directory | **PASS (Conditional)** | `calibration.directory` | base:503 | Uploaded data is staged for calibration. Without images, synthetic fallback is available. INT8 only. |
| Resize Strategy | **PASS (Conditional)** | `calibration.preprocessing.resize_strategy` | base:165 | Resize strategy for uploaded images. INT8 only. Adapter 217–244 and dataloader.py:242–314. |
| Interpolation | **PASS (Conditional)** | `calibration.preprocessing.interpolation` | base:182 | Interpolation filter for uploaded images. INT8 only. Adapter 217–244 and dataloader.py:242–314. |
| Pad Value (0–255) | **PASS (Conditional)** | `calibration.preprocessing.pad_value` | base:199 | Letterbox fill for uploaded images. INT8 only. Adapter 217–244 and dataloader.py:242–314. |
| Pad Position | **PASS (Conditional)** | `calibration.preprocessing.pad_position` | base:211 | Letterbox placement for uploaded images. INT8 only. Adapter 217–244 and dataloader.py:242–314. |
| Color Format | **PASS (Conditional)** | `calibration.preprocessing.color_format` | base:228 | Channel order for uploaded images. INT8 only. Adapter 217–244 and dataloader.py:242–314. |
| Calibration Samples | **PASS (Conditional)** | `calibration.num_samples` | nxp:92 | INT8 dataset cap 1–1024. Adapter 149–160,217–247 and dataloader.py:251–272 limit available samples. |
| Input Normalization | **PASS (Conditional)** | `calibration.normalization.preset` | normalization:235 | INT8 uint8 samples or raw images. dataloader.py:144–163,213–236,303–311 |
| Normalization Mean (RGB) | **PASS (Conditional)** | `calibration.normalization.mean` | normalization:250 | INT8 uint8 samples or raw images. dataloader.py:144–163,213–236,303–311 Custom preset only. |
| Normalization Std (RGB) | **PASS (Conditional)** | `calibration.normalization.std` | normalization:263 | INT8 uint8 samples or raw images. dataloader.py:144–163,213–236,303–311 Custom preset only. |
| Calibration Sample Count | **N/A** | `analytics.data_count` | base:38 | limits ONNX sensitivity samples. onnx/cmon/app/sensitivity.py:861–881 |
| Quantization Sensitivity Analysis | **N/A** | `analytics.action` | base:52 | separate sensitivity run, cancel and report. See shared actions. |
| Weights Bitwidth | **PASS (Conditional)** | `quantization.weights_bitwidth` | nxp:114 | W8 with A8 selects INT8. W16 with A16 selects FP16 on imx8mp. 42–57,310–323 |
| Activation Bitwidth | **PASS (Conditional)** | `quantization.act_bitwidth` | nxp:126 | must match weights. Adapter 167–189 rejects mixed widths and FP16 on imx95. 74–87,314–326 |
| Output Name | **PASS** | `output.name` | base:560 | TFLite path 155–170,324–330 |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |

## Qualcomm QAIRT

16 controls · `vendor_containers/qualcomm/cmon/app/convert.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| Calibration Directory | **PASS (Conditional)** | `calibration.directory` | base:503 | Uploaded data is staged for calibration. Without images, synthetic fallback is available. |
| Resize Strategy | **PASS (Conditional)** | `calibration.preprocessing.resize_strategy` | base:165 | Resize strategy for uploaded images. Host NPY to 2raw.py:55–90 and input list 101–149. |
| Interpolation | **PASS (Conditional)** | `calibration.preprocessing.interpolation` | base:182 | Interpolation filter for uploaded images. Host NPY to 2raw.py:55–90 and input list 101–149. |
| Pad Value (0–255) | **PASS (Conditional)** | `calibration.preprocessing.pad_value` | base:199 | Letterbox fill for uploaded images. Host NPY to 2raw.py:55–90 and input list 101–149. |
| Pad Position | **PASS (Conditional)** | `calibration.preprocessing.pad_position` | base:211 | Letterbox placement for uploaded images. Host NPY to 2raw.py:55–90 and input list 101–149. |
| Color Format | **PASS (Conditional)** | `calibration.preprocessing.color_format` | base:228 | Channel order for uploaded images. Host NPY to 2raw.py:55–90 and input list 101–149. |
| Calibration Sample Count | **N/A** | `analytics.data_count` | base:38 | limits ONNX sensitivity samples. onnx/cmon/app/sensitivity.py:861–881 |
| Quantization Sensitivity Analysis | **N/A** | `analytics.action` | base:52 | separate sensitivity run, cancel and report. See shared actions. |
| Input Normalization | **PASS (Conditional)** | `calibration.normalization.preset` | normalization:235 | For uploaded pixels, None keeps the 0–255 scale on float cast. The warning now matches 2raw.py:55–88 and adapter 55–60. |
| Normalization Mean (RGB) | **PASS (Conditional)** | `calibration.normalization.mean` | normalization:250 | uint8 to RAW via 2raw.py:55–88. BGR reverses statistics. Custom preset only. |
| Normalization Std (RGB) | **PASS (Conditional)** | `calibration.normalization.std` | normalization:263 | uint8 to RAW via 2raw.py:55–88. BGR reverses statistics. Custom preset only. |
| Weights Bitwidth | **PASS** | `quantization.weights_bitwidth` | base:519 | 4, 8 or 16 → --weights_bitwidth. 84–91,143–144 |
| Activation Bitwidth | **PASS** | `quantization.act_bitwidth` | base:531 | 8 or 16 → --act_bitwidth. 84–91,145–146 |
| Float Fallback Bitwidth | **PASS** | `quantization.float_bitwidth` | base:543 | 16 or 32 → --float_bitwidth. 84–91,147–148 |
| Output Name | **PASS** | `output.name` | base:560 | QNN CPP/BIN paths 133–159 |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |

## Qualcomm AI Hub

6 controls · `vendor_containers/qaihub/cmon/app/convert.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| Target Device | **PASS (Conditional)** | `target.device` | qaihub:68 | Supplies the device name when no chipset override is present. The selector is hidden during override. 173–178,210–225. |
| Target OS Version | **PASS (Conditional)** | `target.os` | qaihub:81 | A nonblank OS is included for both named and chipset-based devices. Verified filter dictionary, no cloud submission. 173–178,210. |
| Target Chipset | **PASS (Conditional)** | `target.chipset` | qaihub:93 | Replaces name with a chipset attribute and keeps the optional OS filter. The header and job metadata identify the selected target. 173–178,210–240. |
| Target Runtime | **PASS** | `target.runtime` | qaihub:105 | The four runtime choices feed --target_runtime in submit_compile_job. 194–201,213–229. |
| Output Name | **PASS** | `output.name` | base:560 | Local download name and runtime extension. 202–205,245–249. |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |

## Axelera Metis

16 controls · `vendor_containers/axelera/cmon/app/convert.py`

| Control | Verdict | Config key | Declaration | Effect and evidence |
|---|---|---|---|---|
| AIPU Cores Used | **PASS** | `target.aipu_cores_used` | axelera:69 | CompilerConfig.aipu_cores_used reaches compile. Changing cores resets resources to cores × 0.25. Adapter 25–35,69–80 and worker 390–435,516–521 |
| Resources Used | **PASS** | `target.resources_used` | axelera:82 | Selector now offers only 0.25, 0.5, 0.75 and 1.0. CompilerConfig receives resources_used. Adapter 81–96,147–160 and worker 390–435,516–521. |
| Calibration Directory | **PASS (Conditional)** | `calibration.directory` | base:503 | Uploaded data is staged for calibration. Without images, synthetic fallback is available. |
| Resize Strategy | **PASS (Conditional)** | `calibration.preprocessing.resize_strategy` | base:165 | Resize strategy for uploaded images. Image batches 219–263,306–325 feed quantize at 496. |
| Interpolation | **PASS (Conditional)** | `calibration.preprocessing.interpolation` | base:182 | Interpolation filter for uploaded images. Image batches 219–263,306–325 feed quantize at 496. |
| Pad Value (0–255) | **PASS (Conditional)** | `calibration.preprocessing.pad_value` | base:199 | Letterbox fill for uploaded images. Image batches 219–263,306–325 feed quantize at 496. |
| Pad Position | **PASS (Conditional)** | `calibration.preprocessing.pad_position` | base:211 | Letterbox placement for uploaded images. Image batches 219–263,306–325 feed quantize at 496. |
| Color Format | **PASS (Conditional)** | `calibration.preprocessing.color_format` | base:228 | Channel order for uploaded images. Image batches 219–263,306–325 feed quantize at 496. |
| Calibration Sample Count | **N/A** | `analytics.data_count` | base:38 | limits ONNX sensitivity samples. onnx/cmon/app/sensitivity.py:861–881 |
| Quantization Sensitivity Analysis | **N/A** | `analytics.action` | base:52 | separate sensitivity run, cancel and report. See shared actions. |
| Calibration Samples | **PASS (Conditional)** | `calibration.num_samples` | axelera:102 | Uploaded sample count limits batches passed to compiler.quantize. 308–325,464–496. |
| Input Normalization | **PASS** | `calibration.normalization.preset` | normalization:235 | normalization before quantize. 197–215,276–286,306–325 |
| Normalization Mean (RGB) | **PASS (Conditional)** | `calibration.normalization.mean` | normalization:250 | normalization before quantize. 197–215,276–286,306–325 Custom preset only. |
| Normalization Std (RGB) | **PASS (Conditional)** | `calibration.normalization.std` | normalization:263 | normalization before quantize. 197–215,276–286,306–325 Custom preset only. |
| Output Name | **PASS** | `output.name` | base:560 | model_name and AXM destination 390–398,468–471,516–560 |
| Export Note | **N/A** | `output.note` | base:571 | writes note.txt when artifacts exist. app/core/history_db.py:607–616 |
