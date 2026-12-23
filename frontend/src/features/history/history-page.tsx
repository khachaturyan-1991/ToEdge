import { useMutation, useQueryClient } from "@tanstack/react-query"
import {
  type ColumnDef,
  type RowSelectionState,
  type SortingState,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table"
import { ArrowUpDown, Download, FileCode2, Search, X } from "lucide-react"
import { useEffect, useMemo, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { toast } from "sonner"

import { PageHeader } from "@/components/page-header"
import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { useHistory, useVendors } from "@/hooks/queries"
import { useRunParam } from "@/hooks/use-run-param"
import { MAX_COMPARE } from "@/features/compare/constants"
import { StatTiles } from "@/features/overview/stat-tiles"
import { api, errorMessage } from "@/lib/api"
import { formatDateTime, formatFps, formatLatency, metricSourceLabel } from "@/lib/format"
import type { HistoryRow } from "@/lib/types"

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const t = window.setTimeout(() => setDebounced(value), ms)
    return () => window.clearTimeout(t)
  }, [value, ms])
  return debounced
}

const columns: ColumnDef<HistoryRow>[] = [
  {
    id: "select",
    header: ({ table }) => (
      <Checkbox
        aria-label="Select all"
        checked={table.getIsAllRowsSelected() || (table.getIsSomeRowsSelected() && "indeterminate")}
        onCheckedChange={(v) => table.toggleAllRowsSelected(!!v)}
      />
    ),
    cell: ({ row }) => (
      <Checkbox
        aria-label={`Select ${row.original.original_model_name}`}
        checked={row.getIsSelected()}
        onCheckedChange={(v) => row.toggleSelected(!!v)}
      />
    ),
    enableSorting: false,
  },
  {
    accessorKey: "created_at",
    header: ({ column }) => (
      <Button variant="ghost" size="sm" className="-ml-2 h-7 px-2 text-xs" onClick={() => column.toggleSorting(column.getIsSorted() === "asc")}>
        Date <ArrowUpDown />
      </Button>
    ),
    cell: ({ getValue }) => <span className="font-mono text-xs whitespace-nowrap tabular-nums">{formatDateTime(getValue<string>())}</span>,
  },
  {
    accessorKey: "vendor_name",
    header: "Vendor",
    cell: ({ getValue }) => <span className="text-sm">{getValue<string>()}</span>,
  },
  {
    accessorKey: "original_model_name",
    header: "Model",
    cell: ({ row }) => (
      <div className="min-w-40">
        <div className="font-medium">{row.original.original_model_name}</div>
        <div className="text-muted-foreground max-w-56 truncate font-mono text-xs" title={row.original.io_details}>
          {row.original.io_details}
        </div>
      </div>
    ),
  },
  {
    accessorKey: "settings_summary",
    header: "Settings",
    cell: ({ row }) => (
      <div className="max-w-72 min-w-48 space-y-1 whitespace-normal">
        <div className="font-mono text-xs break-words">{row.original.settings_summary}</div>
        {(row.original.is_synthetic || row.original.calibration_source === "synthetic") && (
          <StatusIndicator tone="warning" className="font-normal">
            Synthetic calibration — accuracy unvalidated
          </StatusIndicator>
        )}
      </div>
    ),
  },
  {
    accessorKey: "status",
    header: "Status",
    cell: ({ getValue }) => <StatusIndicator tone={runStatusTone(getValue<string>())}>{runStatusLabel(getValue<string>())}</StatusIndicator>,
  },
  {
    id: "performance",
    header: "Performance",
    cell: ({ row }) => {
      const { fps, latency_ms, metric_source } = row.original
      const parts = [formatFps(fps), formatLatency(latency_ms)].filter(Boolean)
      if (!parts.length) return <span className="text-muted-foreground">—</span>
      return (
        <div>
          <div className="font-mono text-xs whitespace-nowrap tabular-nums">{parts.join(" · ")}</div>
          <div className="text-muted-foreground text-xs">{metricSourceLabel(metric_source)}</div>
        </div>
      )
    },
  },
  {
    id: "artifact",
    header: () => <span className="sr-only">Download</span>,
    cell: ({ row }) => {
      const canArtifact = row.original.status === "completed" && row.original.artifact_paths.length > 0
      const canRecipe = Boolean(row.original.has_recipe)
      if (!canArtifact && !canRecipe) return null
      return (
        <div className="flex items-center justify-end gap-1">
          {canRecipe && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="ghost" size="icon-sm" asChild>
                  <a href={api.historyRecipeUrl(row.original.id)} download aria-label="Download recipe">
                    <FileCode2 />
                  </a>
                </Button>
              </TooltipTrigger>
              <TooltipContent>Download recipe</TooltipContent>
            </Tooltip>
          )}
          {canArtifact && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="ghost" size="icon-sm" asChild>
                  <a href={api.downloadUrl(row.original.id)} download aria-label={`Download ${row.original.artifact_name}`}>
                    <Download />
                  </a>
                </Button>
              </TooltipTrigger>
              <TooltipContent className="font-mono">{row.original.artifact_name}</TooltipContent>
            </Tooltip>
          )}
        </div>
      )
    },
  },
]

export function HistoryPage() {
  const [params, setParams] = useSearchParams()
  const vendor = params.get("vendor") ?? "all"
  const [search, setSearch] = useState("")
  const q = useDebounced(search, 300)
  const { data: rows, isPending } = useHistory(vendor, q)
  const { data: allRuns } = useHistory("all", "")
  const { data: vendors } = useVendors()
  const enabledVendors = useMemo(() => (vendors ?? []).filter((v) => v.enabled), [vendors])
  const [sorting, setSorting] = useState<SortingState>([{ id: "created_at", desc: true }])
  const [rowSelection, setRowSelection] = useState<RowSelectionState>({})

  const data = useMemo(() => rows ?? [], [rows])
  const table = useReactTable({
    data,
    columns,
    state: { sorting, rowSelection },
    getRowId: (row) => row.id,
    onSortingChange: setSorting,
    onRowSelectionChange: setRowSelection,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  })
  const selectedIds = Object.keys(rowSelection).filter((id) => rowSelection[id])
  const { openRun } = useRunParam()

  return (
    <div className="space-y-6">
      <PageHeader title="History" description="Every export with its settings, performance and artifacts. Select a row for details." />

      <StatTiles vendors={enabledVendors} runs={allRuns ?? []} />

      <div className="flex flex-col gap-3 sm:flex-row">
        <InputGroup className="sm:max-w-sm">
          <InputGroupAddon>
            <Search />
          </InputGroupAddon>
          <InputGroupInput
            placeholder="Search model, settings, artifact…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Search history"
          />
        </InputGroup>
        <Select
          value={vendor}
          onValueChange={(v) => {
            setRowSelection({})
            setParams(v === "all" ? {} : { vendor: v })
          }}
        >
          <SelectTrigger className="sm:w-56" aria-label="Filter by vendor">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All vendors</SelectItem>
            {(vendors ?? []).map((v) => (
              <SelectItem key={v.slug} value={v.slug}>
                {v.title}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <Panel className="overflow-hidden">
        {isPending ? (
          <div className="space-y-2 p-4">
            {Array.from({ length: 5 }, (_, i) => (
              <Skeleton key={i} className="h-10" />
            ))}
          </div>
        ) : data.length === 0 ? (
          <Empty className="py-16">
            <EmptyHeader>
              <EmptyTitle>No exports yet</EmptyTitle>
              <EmptyDescription>
                {q || vendor !== "all" ? "Nothing matches these filters." : "Finished exports appear here with their artifacts."}
              </EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <Table>
            <TableHeader>
              {table.getHeaderGroups().map((group) => (
                <TableRow key={group.id}>
                  {group.headers.map((header) => (
                    <TableHead key={header.id} className="text-muted-foreground h-9 text-xs">
                      {header.isPlaceholder ? null : flexRender(header.column.columnDef.header, header.getContext())}
                    </TableHead>
                  ))}
                </TableRow>
              ))}
            </TableHeader>
            <TableBody>
              {table.getRowModel().rows.map((row) => (
                <TableRow
                  key={row.id}
                  data-state={row.getIsSelected() ? "selected" : undefined}
                  className="cursor-pointer"
                  onClick={(e) => {
                    // Checkboxes and the download link act on their own; anywhere else opens the details.
                    if (!(e.target as HTMLElement).closest("button, a, [role=checkbox]")) openRun(row.original.id)
                  }}
                >
                  {row.getVisibleCells().map((cell) => (
                    <TableCell key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>

      {selectedIds.length > 0 && <SelectionBar ids={selectedIds} onClear={() => setRowSelection({})} />}
    </div>
  )
}

/** Floating actions for the selected rows; stays in view while scrolling the table. */
function SelectionBar({ ids, onClear }: { ids: string[]; onClear: () => void }) {
  const navigate = useNavigate()
  const canCompare = ids.length >= 2 && ids.length <= MAX_COMPARE
  return (
    <div className="sticky bottom-4 z-20 flex justify-center">
      <div className="bg-popover text-popover-foreground flex items-center gap-1 rounded-lg border p-1 pl-3 shadow-lg">
        <span className="text-sm tabular-nums">{ids.length} selected</span>
        <Button variant="ghost" size="icon-sm" aria-label="Clear selection" onClick={onClear}>
          <X />
        </Button>
        <span className="bg-border mx-1 h-5 w-px" aria-hidden />
        <DeleteSelected ids={ids} onDone={onClear} />
        <Tooltip>
          <TooltipTrigger asChild>
            <span tabIndex={canCompare ? -1 : 0}>
              <Button size="sm" disabled={!canCompare} onClick={() => navigate(`/compare?ids=${ids.join(",")}`)}>
                Compare
              </Button>
            </span>
          </TooltipTrigger>
          {!canCompare && <TooltipContent>Select 2 to {MAX_COMPARE} runs to compare</TooltipContent>}
        </Tooltip>
      </div>
    </div>
  )
}

function DeleteSelected({ ids, onDone }: { ids: string[]; onDone: () => void }) {
  const [deleteFiles, setDeleteFiles] = useState(false)
  const queryClient = useQueryClient()
  const remove = useMutation({
    mutationFn: () => api.deleteHistory(ids, deleteFiles),
    onSuccess: ({ deleted }) => {
      toast.success(`Deleted ${deleted} record(s)${deleteFiles ? " and their files" : ""}`)
      onDone()
      void queryClient.invalidateQueries({ queryKey: ["history"] })
    },
    onError: (err) => toast.error("Delete failed", { description: errorMessage(err) }),
  })
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button variant="ghost" size="sm">
          Delete
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete {ids.length} history record(s)?</AlertDialogTitle>
          <AlertDialogDescription>
            Records are removed from History. Artifact files stay on disk unless you choose to delete them too; that
            cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex items-center gap-2">
          <Switch id="delete-files" checked={deleteFiles} onCheckedChange={setDeleteFiles} />
          <Label htmlFor="delete-files">Also delete artifact files</Label>
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={() => remove.mutate()}>
            Delete
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
