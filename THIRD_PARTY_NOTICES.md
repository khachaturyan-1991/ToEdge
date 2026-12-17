# Third-Party Notices & Vendor SDK Boundaries

ToEdge is distributed as **application source code only** under the root `LICENSE` file. That license applies only to ToEdge's own code and documentation. It does **not** license third-party SDKs, compilers, container base images, models, datasets, benchmark data, or generated outputs.

## 1. Direct Open-Source Dependencies
* UI and core application packages (`fastapi==0.168.3`, `uvicorn==0.58.0`, `python-multipart==0.0.36`, `httpx2==2.18.1`, `PyYAML==6.0.4`, `docker==7.2.0`, `onnx==1.23.2`, `Pillow==13.0.0`, `numpy==2.5.5`) are installed from public package indexes under their respective upstream licenses.
* Transitive Python dependencies and base container OS packages are governed by their own upstream licenses and are not granted under ToEdge's license.

## 2. Vendor SDKs & External Services
ToEdge does **not** bundle or redistribute proprietary vendor SDK archives, wheels, or prebuilt SDK container images. Users must obtain authorized SDKs or accounts directly from each vendor and follow their terms:

* **Qualcomm QAIRT / QNN:** Obtain the SDK archive directly from Qualcomm under its applicable license and notices (`LICENSE.pdf`, `NOTICE.txt`, `QNN_NOTICE.txt`). Rights regarding generated outputs and downstream tools are governed by Qualcomm's agreement.
* **Qualcomm AI Hub:** Requires a user account and token; submitting jobs uploads models to Qualcomm AI Hub cloud infrastructure under Qualcomm AI Hub's terms.
* **Hailo Dataflow Compiler:** Obtain the wheel directly from Hailo under the Hailo End-User License Agreement (EULA), which restricts use, distribution, modification, and publication of benchmark or technical performance data without prior written permission.
* **DEEPX Compiler (`dx-com`):** Governed by the DEEPX compiler license, which restricts use and sharing to authorized users/customers. Availability on PyPI does not grant unrestricted redistribution rights, and rights in generated `.dxnn` outputs require confirmation against DEEPX's applicable terms.
* **NXP (`onnx2tf` / LiteRT / eIQ):** Uses public conversion packages to produce generic `.tflite` files; proprietary NXP eIQ tools, board BSPs, and target runtime terms are governed separately by NXP.

## 3. Excluded Materials & User Responsibility
* Release archives and commits exclude SDK archives/wheels, credentials/tokens, local config overrides, user models, calibration datasets, run history, and generated artifacts.
* Users are responsible for holding rights to any models, datasets, or inputs they process, and for verifying vendor permissions before redistributing outputs or publishing benchmarks.