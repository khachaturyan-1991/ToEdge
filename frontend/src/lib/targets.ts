import { CircuitBoard, CloudUpload, Cpu, Factory, type LucideIcon, Microchip, Wrench, Zap } from "lucide-react"

export type TargetMeta = {
  title: string
  icon: LucideIcon
  chipFamily: string
  outputFormat: string
  execution: "Local" | "Cloud"
}

const TARGET_META: Record<string, TargetMeta> = {
  qualcomm: {
    title: "Qualcomm QAIRT",
    icon: Cpu,
    chipFamily: "Snapdragon / Hexagon",
    outputFormat: ".bin / .cpp",
    execution: "Local",
  },
  qaihub: {
    title: "Qualcomm AI Hub",
    icon: CloudUpload,
    chipFamily: "Snapdragon",
    outputFormat: "QNN, TFLite, ONNX",
    execution: "Cloud",
  },
  hailo: {
    title: "Hailo",
    icon: CircuitBoard,
    chipFamily: "Hailo-8 / 10 / 15",
    outputFormat: ".hef",
    execution: "Local",
  },
  nxp: { title: "NXP", icon: Microchip, chipFamily: "i.MX 8MP / i.MX 95", outputFormat: ".tflite", execution: "Local" },
  deepx: { title: "DEEPX", icon: Factory, chipFamily: "DX-M1", outputFormat: ".dxnn", execution: "Local" },
  axelera: { title: "Axelera", icon: Zap, chipFamily: "Metis AIPU", outputFormat: ".axm", execution: "Local" },
}

export function targetMeta(slug: string): TargetMeta | undefined {
  return TARGET_META[slug]
}

/** Icon of a target; anything that is not a target (the ONNX utilities image) gets a wrench. */
export function targetIcon(slug: string): LucideIcon {
  return TARGET_META[slug]?.icon ?? Wrench
}
