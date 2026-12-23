import { useQuery } from "@tanstack/react-query"
import { RefreshCw } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Spinner } from "@/components/ui/spinner"
import { api, errorMessage } from "@/lib/api"
import type { PreflightResult, Workspace } from "@/lib/types"

function formatPreflightSummary(pf: PreflightResult): string {
  const mode = pf.gpu_available ? "GPU" : "CPU"
  const parts: string[] = [mode]
  if (pf.hailo_sdk_version) parts.push(`SDK ${pf.hailo_sdk_version}`)
  if (pf.python_version) parts.push(`Python ${pf.python_version}`)
  if (pf.arch) parts.push(pf.arch)
  if (typeof pf.ram_total_gb === "number") parts.push(`RAM ${pf.ram_total_gb.toFixed(1)} GB`)
  const gpus = pf.tf_gpus ?? []
  parts.push(`TF GPUs: ${gpus.length ? gpus.join(", ") : "none"}`)
  return parts.join(" · ")
}

export function PreflightControl({ ws }: { ws: Workspace }) {
  const slug = ws.vendor.slug
  const [triggered, setTriggered] = useState(false)
  const [refreshCount, setRefreshCount] = useState(0)
  const sdkInstalled = ws.sdk.installed.length > 0

  const query = useQuery({
    queryKey: ["preflight", slug, refreshCount],
    queryFn: () => api.preflight(slug, refreshCount > 0),
    enabled: Boolean(ws.vendor.supports_preflight && triggered && sdkInstalled),
    retry: false,
  })

  if (!ws.vendor.supports_preflight) return null

  const pf = query.data?.preflight ?? null
  const eff = query.data?.effective_settings ?? null
  const busy = query.isFetching

  let summaryText = "Not checked yet"
  if (!sdkInstalled) {
    summaryText = "SDK image not installed"
  } else if (query.isError) {
    summaryText = `Check failed: ${errorMessage(query.error)}`
  } else if (pf) {
    summaryText = formatPreflightSummary(pf)
  }

  return (
    <div className="space-y-2">
      <h3 className="text-muted-foreground text-xs font-medium">Environment</h3>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={!sdkInstalled || busy}
          onClick={() => {
            if (!triggered) {
              setTriggered(true)
            } else {
              setRefreshCount((c) => c + 1)
            }
          }}
        >
          {busy ? <Spinner /> : <RefreshCw className="size-3.5" aria-hidden />}
          {pf ? "Refresh" : "Check environment"}
        </Button>
        <Input
          readOnly
          value={summaryText}
          aria-label="Environment preflight summary"
          className="min-w-64 flex-1 font-mono text-xs"
        />
      </div>
      {eff?.differs && (
        <p className="text-xs text-yellow-700 dark:text-yellow-400">
          Effective optimization level: {eff.effective_optimization_level} (requested {eff.requested_optimization_level},{" "}
          {eff.execution_mode.toUpperCase()})
          {eff.reasons.length ? ` — ${eff.reasons.join(" ")}` : ""}
        </p>
      )}
    </div>
  )
}
