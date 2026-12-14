import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"

import { api, errorMessage } from "@/lib/api"
import type { ExportSnapshot, Workspace } from "@/lib/types"

export const queryKeys = {
  vendors: ["vendors"] as const,
  workspace: (slug: string) => ["workspace", slug] as const,
  exportStatus: (slug: string) => ["export", slug] as const,
  history: (vendor: string, q: string) => ["history", vendor, q] as const,
  sdks: ["sdks"] as const,
}

const LIVE_POLL_MS = 1000

export function useVendors() {
  return useQuery({ queryKey: queryKeys.vendors, queryFn: api.vendors })
}

export function useWorkspace(slug: string) {
  return useQuery({ queryKey: queryKeys.workspace(slug), queryFn: () => api.workspace(slug) })
}

/** Export status, polled every second while a run is active. */
export function useExportStatus(slug: string, initial?: ExportSnapshot) {
  const queryClient = useQueryClient()
  return useQuery({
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
    refetchInterval: (query) => (query.state.data?.status === "running" ? LIVE_POLL_MS : false),
  })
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
