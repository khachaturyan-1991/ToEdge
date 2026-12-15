import { useQuery } from "@tanstack/react-query"
import { RefreshCw } from "lucide-react"
import { useState } from "react"

import { Section } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { api } from "@/lib/api"
import type { Workspace } from "@/lib/types"

export function PreflightSection({ ws }: { ws: Workspace }) {
  const slug = ws.vendor.slug
  const [refreshCount, setRefreshCount] = useState(0)

  const optKey = JSON.stringify(
    ws.fields
      .filter((f) => f.key.includes("optimization_level"))
      .map((f) => [f.key, f.value]),
  )

  const query = useQuery({
    queryKey: ["preflight", slug, refreshCount, optKey],
    queryFn: () => api.preflight(slug, refreshCount > 0),
    enabled: ws.vendor.supports_preflight && ws.sdk.installed.length > 0 && refreshCount > 0,
    staleTime: 60_000,
  })

  if (!ws.vendor.supports_preflight) return null

  const pf = query.data?.preflight ?? null
  const eff = query.data?.effective_settings ?? null
  const isGpu = pf?.execution_mode === "gpu"
  const lowRam = (pf?.ram_total_gb ?? 0) > 0 && (pf?.ram_total_gb ?? 0) < 16

  return (
    <Section
      title="Environment preflight"
      description="Check GPU acceleration, SDK/TensorFlow versions, and host RAM."
      meta={
        pf ? (
          <StatusIndicator tone={isGpu ? "success" : "warning"}>{isGpu ? "GPU" : "CPU only"}</StatusIndicator>
        ) : (
          <StatusIndicator tone="neutral">Not checked</StatusIndicator>
        )
      }
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-muted-foreground text-xs">
            {pf ? (
              <>
                SDK <span className="text-foreground font-mono">{pf.hailo_sdk_version ?? "?"}</span> · Python{" "}
                <span className="text-foreground font-mono">{pf.python_version ?? "?"}</span> ·{" "}
                <span className="text-foreground font-mono">{pf.arch ?? "?"}</span> · RAM{" "}
                <span className={lowRam ? "text-amber-700 dark:text-amber-400 font-medium" : "text-foreground"}>
                  {(pf.ram_total_gb ?? 0).toFixed(1)} GB{lowRam ? " (< 16 GB!)" : ""}
                </span>{" "}
                · TF GPUs: {(pf.tf_gpus ?? []).length ? (pf.tf_gpus ?? []).join(", ") : "none"}
              </>
            ) : (
              "Run preflight to inspect the installed container runtime."
            )}
          </div>
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={query.isFetching || ws.sdk.installed.length === 0}
            onClick={() => setRefreshCount((c) => c + 1)}
          >
            <RefreshCw className={query.isFetching ? "size-3.5 animate-spin" : "size-3.5"} aria-hidden />
            {pf ? "Refresh" : "Check environment"}
          </Button>
        </div>

        {eff?.differs && (
          <Alert>
            <AlertDescription className="text-xs">
              <strong>
                Requested optimization_level={eff.requested_optimization_level} → Effective level{" "}
                {eff.effective_optimization_level} ({eff.execution_mode}):
              </strong>{" "}
              {eff.reasons.join("; ")}
            </AlertDescription>
          </Alert>
        )}
      </div>
    </Section>
  )
}
