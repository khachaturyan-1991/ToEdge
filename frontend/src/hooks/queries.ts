import { type QueryClient, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"

import { api, errorMessage } from "@/lib/api"
import type { ExportSnapshot, Workspace } from "@/lib/types"

export const queryKeys = {
  vendors: ["vendors"] as const,
  workspace: (slug: string) => ["workspace", slug] as const,
  exportStatus: (slug: string) => ["export", slug] as const,
  analytics: (slug: string) => ["analytics", slug] as const,
  history: (vendor: string, q: string) => ["history", vendor, q] as const,
  run: (runId: string) => ["history", "run", runId] as const,
  sdks: ["sdks"] as const,
}

const LIVE_POLL_MS = 1000

/** Vendors with readiness; polled while any job runs so the app notices when it finishes. */
export function useVendors() {
  return useQuery({
    queryKey: queryKeys.vendors,
    queryFn: api.vendors,
    refetchInterval: (query) => (query.state.data?.some((v) => v.busy) ? 3000 : false),
  })
}

export function useWorkspace(slug: string) {
  return useQuery({ queryKey: queryKeys.workspace(slug), queryFn: () => api.workspace(slug) })
}

/** Layer-noise analysis of a workspace, polled while it runs. */
export function useAnalytics(ws: Workspace) {
  const slug = ws.vendor.slug
  return useQuery({
    queryKey: queryKeys.analytics(slug),
    queryFn: () => api.analytics(slug),
    enabled: ws.vendor.supports_analytics,
    refetchInterval: (query) => (query.state.data?.is_running ? 1500 : false),
  })
}

/** Export status query, polled every second while a run is active; shared by every view that shows it. */
export function exportStatusQuery(slug: string, queryClient: QueryClient, initial?: ExportSnapshot) {
  return {
    queryKey: queryKeys.exportStatus(slug),
    queryFn: async () => {
      const previous = queryClient.getQueryData<ExportSnapshot>(queryKeys.exportStatus(slug))
      const next = await api.exportStatus(slug)
      // When a run finishes, readiness and history change too.
      if (previous?.status === "running" && next.status !== "running") {
        void queryClient.invalidateQueries({ queryKey: queryKeys.workspace(slug) })
        void queryClient.invalidateQueries({ queryKey: ["history"] })
        void queryClient.invalidateQueries({ queryKey: queryKeys.vendors })
      }
      return next
    },
    initialData: initial,
    refetchInterval: (query: { state: { data?: ExportSnapshot } }) =>
      query.state.data?.status === "running" ? LIVE_POLL_MS : false,
  }
}

export function useExportStatus(slug: string, initial?: ExportSnapshot) {
  const queryClient = useQueryClient()
  return useQuery(exportStatusQuery(slug, queryClient, initial))
}

/** Live export status of several workspaces at once (the overview's "In progress"). */
export function useExportStatuses(slugs: string[]) {
  const queryClient = useQueryClient()
  return useQueries({ queries: slugs.map((slug) => exportStatusQuery(slug, queryClient)) })
}

/** Apply the server's workspace response to the cache so the UI reflects dependent changes at once. */
function useSetWorkspace(slug: string) {
  const queryClient = useQueryClient()
  return (ws: Workspace) => {
    queryClient.setQueryData(queryKeys.workspace(slug), ws)
    queryClient.setQueryData(queryKeys.exportStatus(slug), ws.export)
  }
}

export function useUpdateField(slug: string) {
  const setWorkspace = useSetWorkspace(slug)
  return useMutation({
    mutationFn: ({ key, value }: { key: string; value: unknown }) => api.updateField(slug, key, value),
    onSuccess: setWorkspace,
    onError: (err) => toast.error("Setting not saved", { description: errorMessage(err) }),
  })
}

export function useStartExport(slug: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => api.startExport(slug),
    onSuccess: (snapshot) => {
      queryClient.setQueryData(queryKeys.exportStatus(slug), snapshot)
      void queryClient.invalidateQueries({ queryKey: queryKeys.workspace(slug) })
      void queryClient.invalidateQueries({ queryKey: queryKeys.vendors })
    },
    onError: (err) => toast.error("Export did not start", { description: errorMessage(err) }),
  })
}

export function useCancelExport(slug: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => api.cancelExport(slug),
    onSuccess: ({ message, export: snapshot }) => {
      queryClient.setQueryData(queryKeys.exportStatus(slug), snapshot)
      void queryClient.invalidateQueries({ queryKey: queryKeys.workspace(slug) })
      toast(message)
    },
    onError: (err) => toast.error("Cancellation failed", { description: errorMessage(err) }),
  })
}

export function useSdks() {
  return useQuery({
    queryKey: queryKeys.sdks,
    queryFn: api.sdks,
    refetchInterval: (query) =>
      query.state.data?.sdks.some((s) => s.build?.status === "running" || s.build?.status === "pending")
        ? LIVE_POLL_MS
        : false,
  })
}

export function useHistory(vendor: string, q: string) {
  return useQuery({ queryKey: queryKeys.history(vendor, q), queryFn: () => api.history(vendor, q) })
}

export function useRunDetail(runId: string | null) {
  return useQuery({
    queryKey: queryKeys.run(runId ?? ""),
    queryFn: () => api.historyRun(runId ?? ""),
    enabled: Boolean(runId),
  })
}
