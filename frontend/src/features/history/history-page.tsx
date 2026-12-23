import { useMutation, useQueryClient } from "@tanstack/react-query"
import {
  type Column,
  type ColumnDef,
  type RowSelectionState,
  type SortingState,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table"
import { ArrowDown, ArrowUp, ArrowUpDown, Download, FileCode2, Search, X } from "lucide-react"
import { useEffect, useMemo, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { toast } from "sonner"

import { PageHeader } from "@/components/page-header"
import { StatusIndicator } from "@/components/status-indicator"
import { TargetIcon } from "@/components/target-icon"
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
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group"
import { Field, FieldLabel } from "@/components/ui/field"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { useHistory, useVendors } from "@/hooks/queries"
import { useRunParam } from "@/hooks/use-run-param"
import { MAX_COMPARE } from "@/features/compare/constants"
import { StatTiles } from "@/features/overview/stat-tiles"
import { api, errorMessage } from "@/lib/api"
import { formatDateTime, formatFps, formatLatency, formatRelative, metricSourceLabel } from "@/lib/format"
import type { HistoryRow } from "@/lib/types"
import { cn } from "@/lib/utils"

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const t = window.setTimeout(() => setDebounced(value), ms)
    return () => window.clearTimeout(t)
  }, [value, ms])
  return debounced
}

/** Numbers and dates align right so their digits line up. */
const isNumeric = (column: Column<HistoryRow>) =>
  Boolean((column.columnDef.meta as { numeric?: boolean } | undefined)?.numeric)

function SortHeader({ column, children }: { column: Column<HistoryRow>; children: React.ReactNode }) {
  const sorted = column.getIsSorted()
  const Icon = sorted === "asc" ? ArrowUp : sorted === "desc" ? ArrowDown : ArrowUpDown
  return (
    <Button
      variant="ghost"
      size="xs"
      className={cn(isNumeric(column) ? "-mr-2" : "-ml-2", sorted && "text-foreground")}
      onClick={() => column.toggleSorting(sorted ? sorted === "asc" : isNumeric(column))}
    >
      {children} <Icon className={cn(!sorted && "opacity-40")} />
    </Button>
  )
}

function MetricCell({ value, note }: { value: string | null; note?: string | null }) {
  if (!value) return <span className="text-muted-foreground">—</span>
  return (
    <div className="tabular-nums">
      <p className="font-medium">{value}</p>
      {note && <p className="text-muted-foreground text-xs">{note}</p>}
    </div>
  )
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
    accessorKey: "original_model_name",
    header: ({ column }) => <SortHeader column={column}>Model</SortHeader>,
    cell: ({ row: { original: run } }) => (
      <div className="flex min-w-48 items-center gap-3">
        <span className="bg-muted flex size-9 shrink-0 items-center justify-center rounded-full">
          <TargetIcon slug={run.vendor_slug} className="size-4" />
        </span>
        <div className="min-w-0">
          <p className="font-medium">{run.original_model_name}</p>
          <p className="text-muted-foreground text-xs">{run.vendor_name}</p>
        </div>
      </div>
    ),
  },
  {
    accessorKey: "status",
    header: "Status",
    cell: ({ row: { original: run } }) => (
      <div className="flex items-center gap-2">
        <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
        {(run.is_synthetic || run.calibration_source === "synthetic") && (
          <Tooltip>
            <TooltipTrigger asChild>
              <Badge variant="warning" tabIndex={0}>
                Synthetic
              </Badge>
            </TooltipTrigger>
            <TooltipContent>Synthetic calibration — accuracy unvalidated</TooltipContent>
          </Tooltip>
        )}
      </div>
    ),
  },
  {
    accessorKey: "settings_summary",
    header: "Input and settings",
    cell: ({ row: { original: run } }) => (
      <div className="max-w-md min-w-56 text-xs">
        <p className="truncate" title={run.io_details}>
          {run.io_details}
        </p>
        <p className="text-muted-foreground truncate" title={run.settings_summary}>
          {run.settings_summary}
        </p>
      </div>
    ),
  },
  {
    accessorKey: "fps",
    header: ({ column }) => <SortHeader column={column}>Throughput</SortHeader>,
    meta: { numeric: true },
    cell: ({ row: { original: run } }) => (
      <MetricCell value={formatFps(run.fps)} note={metricSourceLabel(run.metric_source)} />
    ),
  },
  {
    accessorKey: "latency_ms",
    header: ({ column }) => <SortHeader column={column}>Latency</SortHeader>,
    meta: { numeric: true },
    cell: ({ row }) => <MetricCell value={formatLatency(row.original.latency_ms)} />,
  },
  {
    accessorKey: "created_at",
    header: ({ column }) => <SortHeader column={column}>Date</SortHeader>,
    meta: { numeric: true },
    cell: ({ getValue }) => (
      <div className="tabular-nums">
        <p>{formatRelative(getValue<string>())}</p>
        <p className="text-muted-foreground text-xs">{formatDateTime(getValue<string>())}</p>
      </div>
    ),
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
    <div className="space-y-5">
      <PageHeader title="History" description="Every export with its settings, performance and artifacts. Select a row for details." />

      <StatTiles runs={allRuns ?? []} />

      <Card className="gap-0 py-0">
        <div className="flex flex-col gap-3 border-b p-4 sm:flex-row">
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
        {isPending ? (
          <div className="space-y-2 p-4">
            {Array.from({ length: 5 }, (_, i) => (
              <Skeleton key={i} className="h-10" />
            ))}
          </div>
        ) : data.length === 0 ? (
          <Empty className="py-16">
            <EmptyHeader>
              <EmptyTitle>{q || vendor !== "all" ? "No matching exports" : "No exports yet"}</EmptyTitle>
              <EmptyDescription>
                {q || vendor !== "all" ? "Try another search or target." : "Finished exports appear here with their artifacts."}
              </EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <Table className="[&_td:first-child]:pl-4 [&_td:last-child]:pr-4 [&_th:first-child]:pl-4 [&_th:last-child]:pr-4">
            <TableHeader>
              {table.getHeaderGroups().map((group) => (
                <TableRow key={group.id}>
                  {group.headers.map((header) => (
                    <TableHead key={header.id} className={cn(isNumeric(header.column) && "text-right")}>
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
                    <TableCell key={cell.id} className={cn("py-2.5", isNumeric(cell.column) && "text-right")}>
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Card>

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
      <div className="bg-popover text-popover-foreground ring-foreground/10 flex items-center gap-1 rounded-xl p-1.5 pl-4 shadow-lg ring-1">
        <span className="text-sm tabular-nums">{ids.length} selected</span>
        <Button variant="ghost" size="icon-sm" aria-label="Clear selection" onClick={onClear}>
          <X />
        </Button>
        <Separator orientation="vertical" className="mx-1 data-vertical:h-5 data-vertical:self-center" />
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
        <Field orientation="horizontal">
          <Switch id="delete-files" checked={deleteFiles} onCheckedChange={setDeleteFiles} />
          <FieldLabel htmlFor="delete-files">Also delete artifact files</FieldLabel>
        </Field>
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
