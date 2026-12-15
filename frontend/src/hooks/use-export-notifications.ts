import { useQueryClient } from "@tanstack/react-query"
import { useEffect, useRef } from "react"
import { useLocation, useNavigate } from "react-router"
import { toast } from "sonner"

import { useVendors } from "@/hooks/queries"
import { api } from "@/lib/api"
import { formatDuration, formatFps } from "@/lib/format"

/**
 * Toast when an export finishes anywhere in the app, so a long conversion can run while you work
 * elsewhere. The workspace that ran it already shows the result, so it gets no toast.
 */
export function useExportNotifications() {
  const { data: vendors } = useVendors()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const wasBusy = useRef<Set<string> | null>(null)
  const pathRef = useRef(pathname)

  useEffect(() => {
    pathRef.current = pathname
  }, [pathname])

  useEffect(() => {
    if (!vendors) return
    const busy = new Set(vendors.filter((v) => v.busy).map((v) => v.slug))
    const previous = wasBusy.current
    wasBusy.current = busy
    if (!previous) return

    for (const slug of previous) {
      if (busy.has(slug)) continue
      const vendor = vendors.find((v) => v.slug === slug)
      void queryClient.invalidateQueries({ queryKey: ["history"] })
      if (pathRef.current === `/vendors/${slug}`) continue
      void api.exportStatus(slug).then((snap) => {
        const title = vendor?.title ?? slug
        const took = snap.started_at && snap.finished_at ? formatDuration(snap.finished_at - snap.started_at) : null
        const what = [snap.model_name, took && `in ${took}`].filter(Boolean).join(" ")
        // Long enough to notice after looking away; the action opens the run.
        const duration = 10_000
        const view = snap.run_id
          ? { label: "View", onClick: () => navigate(`/history?run=${snap.run_id}`) }
          : { label: "Open", onClick: () => navigate(`/vendors/${slug}`) }
        if (snap.status === "completed") {
          const fps = formatFps(snap.metrics?.fps)
          toast.success(`${title} export finished`, { description: [what, fps].filter(Boolean).join(" · "), action: view, duration })
        } else if (snap.status === "failed") {
          toast.error(`${title} export failed`, { description: snap.error ?? what, action: view, duration })
        } else if (snap.status === "cancelled") {
          toast(`${title} export cancelled`, { description: what })
        }
      })
    }
  }, [vendors, queryClient, navigate])
}
