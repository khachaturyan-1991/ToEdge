import { Search, X } from "lucide-react"
import { useState } from "react"

import { StatusIndicator } from "@/components/status-indicator"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardHeader } from "@/components/ui/card"
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group"
import { Separator } from "@/components/ui/separator"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useAnalytics } from "@/hooks/queries"
import type { ConfigField, Workspace } from "@/lib/types"
import { cn } from "@/lib/utils"

import { AnalyticsSection } from "./analytics-section"
import { FieldGrid } from "./field-controls"
import { groupBySection, matchesFilter, type OnFieldChange, type WorkspaceFields } from "./fields"
import { PreflightControl } from "./preflight-section"
import { PreprocessingPreview } from "./preprocessing-preview"

/** Field types with a dedicated section (calibration upload, analytics). */
const HANDLED_ELSEWHERE = new Set(["folder", "analytics_panel"])

type PanelProps = { ws: Workspace; fields: ConfigField[]; disabled: boolean; onChange: OnFieldChange }

/** Every setting of the workspace, one topic per tab. Tabs without content are left out. */
export function SettingsCard({
  ws,
  fields,
  disabled,
  onChange,
}: {
  ws: Workspace
  fields: WorkspaceFields
  disabled: boolean
  onChange: OnFieldChange
}) {
  const { data: analytics } = useAnalytics(ws)
  const other = fields.other.filter(
    (f) =>
      f.visible &&
      !HANDLED_ELSEWHERE.has(f.type) &&
      (f.key !== "calibration.num_samples" || ws.calibration.source === "uploaded"),
  )
  const general = [...fields.target, ...other.filter((f) => !f.advanced)]
  const advanced = other.filter((f) => f.advanced)
  const common = { ws, disabled, onChange }

  const tabs = [
    {
      value: "general",
      label: "General",
      shown: general.length > 0,
      badge: <ChangedCount count={countModified(general)} />,
      content: <SectionedFields fields={general} {...common} />,
    },
    {
      value: "preprocessing",
      label: "Preprocessing",
      shown: fields.preprocessing.length > 0,
      badge: <ChangedCount count={countModified(fields.preprocessing)} />,
      content: <PreprocessingPanel fields={fields.preprocessing} {...common} />,
    },
    {
      value: "advanced",
      label: "Advanced",
      shown: advanced.length > 0 || ws.vendor.supports_preflight,
      badge: <ChangedCount count={ws.advanced_modified} />,
      content: <AdvancedPanel fields={advanced} {...common} />,
    },
    {
      value: "analytics",
      label: "Layer noise",
      shown: ws.vendor.supports_analytics,
      badge: analytics?.is_running && (
        <StatusIndicator tone="info">
          <span className="sr-only">Analyzing</span>
        </StatusIndicator>
      ),
      content: <AnalyticsSection fields={fields.analytics} {...common} />,
    },
  ].filter((tab) => tab.shown)

  if (!tabs.length) return null

  return (
    <Card className="[--card-spacing:--spacing(5)]">
      <Tabs key={ws.vendor.slug} defaultValue={tabs[0].value} className="gap-5">
        <CardHeader className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-heading text-base font-medium">Settings</h2>
          <TabsList className="max-w-full justify-start overflow-x-auto overflow-y-hidden [scrollbar-width:none]">
            {tabs.map((tab) => (
              <TabsTrigger key={tab.value} value={tab.value} className="px-2 sm:px-3">
                {tab.label}
                {tab.badge}
              </TabsTrigger>
            ))}
          </TabsList>
        </CardHeader>
        {tabs.map((tab) => (
          <TabsContent key={tab.value} value={tab.value}>
            <CardContent>{tab.content}</CardContent>
          </TabsContent>
        ))}
      </Tabs>
    </Card>
  )
}

const countModified = (fields: ConfigField[]) => fields.filter((f) => f.modified).length

function ChangedCount({ count }: { count: number }) {
  if (!count) return null
  return (
    <Badge variant="accent" className="px-1.5 tabular-nums">
      {count}
      <span className="sr-only"> changed</span>
    </Badge>
  )
}

/** Settings beside a live preview of what they do to an uploaded image. */
function PreprocessingPanel({ ws, fields, disabled, onChange }: PanelProps) {
  const hasPreview = ws.vendor.uses_local_calibration && ws.calibration.source === "uploaded"
  return (
    <div className={cn("grid gap-x-8 gap-y-6", hasPreview && "2xl:grid-cols-2")}>
      <FieldGrid slug={ws.vendor.slug} fields={fields} disabled={disabled} onChange={onChange} />
      {hasPreview && <PreprocessingPreview ws={ws} />}
    </div>
  )
}

function AdvancedPanel({ ws, fields, ...rest }: PanelProps) {
  const [query, setQuery] = useState("")
  const matches = fields.filter((f) => matchesFilter(f, query))

  return (
    <div className="space-y-6">
      {fields.length > 6 && (
        <InputGroup className="max-w-sm">
          <InputGroupAddon>
            <Search />
          </InputGroupAddon>
          <InputGroupInput
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by label, key or help…"
            aria-label="Filter advanced settings"
          />
          {query && (
            <InputGroupAddon align="inline-end">
              <InputGroupButton size="icon-xs" aria-label="Clear filter" onClick={() => setQuery("")}>
                <X />
              </InputGroupButton>
            </InputGroupAddon>
          )}
        </InputGroup>
      )}
      <SectionedFields ws={ws} fields={matches} {...rest} />
      {query && !matches.length && (
        <p className="text-muted-foreground text-sm">No advanced settings match &ldquo;{query.trim()}&rdquo;.</p>
      )}
      {ws.vendor.supports_preflight && <PreflightControl ws={ws} />}
    </div>
  )
}

/** Fields under their section names; the name sits beside its fields where there is room. */
function SectionedFields({ ws, fields, disabled, onChange }: PanelProps) {
  return (
    <div className="space-y-6">
      {groupBySection(fields).map(([section, sectionFields], i) => (
        <section key={section} aria-label={section} className="@container">
          {i > 0 && <Separator className="mb-6" />}
          <div className="grid gap-x-8 gap-y-4 @4xl:grid-cols-[10rem_minmax(0,1fr)]">
            <h3 className="text-muted-foreground text-sm font-medium">{section}</h3>
            <FieldGrid
              slug={ws.vendor.slug}
              fields={sectionFields}
              disabled={disabled}
              onChange={onChange}
              scriptRefreshKey={scriptRefreshKey(ws)}
            />
          </div>
        </section>
      ))}
    </div>
  )
}

/** The generated script depends on the optimization settings, so it reloads when one of them changes. */
function scriptRefreshKey(ws: Workspace): string {
  return JSON.stringify(ws.fields.filter((f) => f.key.startsWith("optimize.") || f.key.startsWith("compile.")).map((f) => [f.key, f.value]))
}
