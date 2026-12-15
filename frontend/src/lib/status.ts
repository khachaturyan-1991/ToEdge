export type Tone = "success" | "warning" | "danger" | "info" | "neutral"

export function runStatusTone(status: string): Tone {
  switch (status) {
    case "completed":
      return "success"
    case "running":
    case "pending":
      return "info"
    case "failed":
    case "unknown":
      return "danger"
    case "cancelled":
      return "warning"
    default:
      return "neutral"
  }
}

export function runStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    idle: "Not started",
    pending: "Starting",
    running: "Running",
    completed: "Completed",
    failed: "Failed",
    cancelled: "Cancelled",
    unknown: "Unknown",
  }
  return labels[status] ?? status
}
