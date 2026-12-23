import { useQuery } from "@tanstack/react-query"
import { RefreshCw } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Item, ItemActions, ItemContent, ItemDescription, ItemTitle } from "@/components/ui/item"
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
    <Item variant="muted">
      <ItemContent className="min-w-48">
        <ItemTitle>Environment</ItemTitle>
        <ItemDescription className="line-clamp-none text-xs" aria-live="polite">
          {summaryText}
        </ItemDescription>
        {eff?.differs && (
          <p className="text-warning text-xs">
            Effective optimization level: {eff.effective_optimization_level} (requested {eff.requested_optimization_level},{" "}
            {eff.execution_mode.toUpperCase()}){eff.reasons.length ? ` — ${eff.reasons.join(" ")}` : ""}
          </p>
        )}
      </ItemContent>
      <ItemActions>
        <Button
          type="button"
          variant="outline"
          disabled={!sdkInstalled || busy}
          onClick={() => (triggered ? setRefreshCount((c) => c + 1) : setTriggered(true))}
        >
          {busy ? <Spinner /> : <RefreshCw />}
          {pf ? "Refresh" : "Check environment"}
        </Button>
      </ItemActions>
    </Item>
  )
}
