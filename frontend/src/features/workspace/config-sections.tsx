import { ChevronDown, RotateCcw, Search, X } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { Section } from "@/components/section"
import { Checkbox } from "@/components/ui/checkbox"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { ConfigField, Workspace } from "@/lib/types"
import { cn } from "@/lib/utils"

import { usePendingSaves } from "./pending-saves"
import { PreflightControl } from "./preflight-section"
import { ScriptFileControl } from "./script-section"

/** Field types rendered by dedicated sections (calibration upload) or the classic UI (analytics, script files). */
const HANDLED_ELSEWHERE = new Set(["folder", "analytics_panel"])

type OnChange = (key: string, value: unknown) => void

/** The vendor's declarative settings as panel sections; advanced ones collapse into a single section. */
export function ConfigSections({
  ws,
  slug,
  fields,
  advancedModified,
  disabled,
  onChange,
}: {
  ws?: Workspace
  slug: string
  fields: ConfigField[]
  advancedModified: number
  disabled: boolean
  onChange: OnChange
}) {
  const shown = fields.filter(
    (f) =>
      f.visible &&
      !HANDLED_ELSEWHERE.has(f.type) &&
      (f.key !== "calibration.num_samples" || ws?.calibration.source === "uploaded"),
  )
  const basic = groupBySection(shown.filter((f) => !f.advanced))
  const advanced = groupBySection(shown.filter((f) => f.advanced))
  const [advQuery, setAdvQuery] = useState("")
  const normalizedAdvQuery = advQuery.trim().toLowerCase()
  const filteredAdvanced = !normalizedAdvQuery
    ? advanced
    : advanced
        .map(([section, sectionFields]) => {
          const matchesSection = section.toLowerCase().includes(normalizedAdvQuery)
          if (matchesSection) return [section, sectionFields] as [string, ConfigField[]]
          const matched = sectionFields.filter(
            (f) =>
              f.label.toLowerCase().includes(normalizedAdvQuery) ||
              f.key.toLowerCase().includes(normalizedAdvQuery) ||
              (f.help ?? "").toLowerCase().includes(normalizedAdvQuery),
          )
          return [section, matched] as [string, ConfigField[]]
        })
        .filter(([, sectionFields]) => sectionFields.length > 0)
  const scriptRefreshKey = JSON.stringify(
    fields
      .filter((f) => f.key.startsWith("optimize."))
      .map((f) => [f.key, f.value]),
  )

  return (
    <>
      {basic.map(([section, sectionFields]) => (
        <Section key={section} title={section} meta={<ModifiedCount fields={sectionFields} />}>
          <FieldGrid slug={slug} fields={sectionFields} disabled={disabled} onChange={onChange} scriptRefreshKey={scriptRefreshKey} />
        </Section>
      ))}

      {(advanced.length > 0 || ws?.vendor.supports_preflight) && (
        <Collapsible defaultOpen={false} className="group/adv">
          <CollapsibleTrigger className="hover:bg-muted/40 focus-visible:bg-muted/40 flex w-full items-center gap-3 px-5 py-4 text-left transition-colors outline-none">
            <span className="flex-1 text-sm font-medium">Advanced</span>
            <span className="text-muted-foreground text-xs">
              {advancedModified ? `${advancedModified} changed from default` : "Defaults"}
            </span>
            <ChevronDown
              className="text-muted-foreground size-4 transition-transform group-data-[state=open]/adv:rotate-180"
              aria-hidden
            />
          </CollapsibleTrigger>
          <CollapsibleContent className="space-y-6 px-5 pb-6">
            {advanced.length > 0 && (
              <div className="relative">
                <Search className="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2" aria-hidden />
                <Input
                  type="search"
                  value={advQuery}
                  onChange={(e) => setAdvQuery(e.target.value)}
                  placeholder="Filter advanced flags by label, key, or help…"
                  aria-label="Filter advanced vendor flags"
                  className="h-8 pr-8 pl-8 text-xs"
                />
                {advQuery && (
                  <button
                    type="button"
                    onClick={() => setAdvQuery("")}
                    aria-label="Clear filter"
                    className="text-muted-foreground hover:text-foreground absolute top-1/2 right-2 -translate-y-1/2 p-0.5"
                  >
                    <X className="size-3.5" aria-hidden />
                  </button>
                )}
              </div>
            )}
            {filteredAdvanced.length > 0 ? (
              filteredAdvanced.map(([section, sectionFields]) => (
                <div key={section} className="space-y-4">
                  <h3 className="text-muted-foreground text-xs font-medium">{section}</h3>
                  <FieldGrid slug={slug} fields={sectionFields} disabled={disabled} onChange={onChange} scriptRefreshKey={scriptRefreshKey} />
                </div>
              ))
            ) : (
              normalizedAdvQuery && (
                <p className="text-muted-foreground text-xs">No advanced flags match &ldquo;{advQuery.trim()}&rdquo;.</p>
              )
            )}
            {ws?.vendor.supports_preflight && <PreflightControl ws={ws} />}
          </CollapsibleContent>
        </Collapsible>
      )}
    </>
  )
}

export function FieldGrid({
  slug,
  fields,
  disabled,
  onChange,
  scriptRefreshKey,
}: {
  slug: string
  fields: ConfigField[]
  disabled: boolean
  onChange: OnChange
  scriptRefreshKey: string
}) {
  return (
    <FieldGroup className="grid grid-cols-1 gap-x-6 gap-y-5 md:grid-cols-2">
      {fields.map((f) => (
        <ConfigFieldControl key={f.key} slug={slug} field={f} disabled={disabled} onChange={onChange} scriptRefreshKey={scriptRefreshKey} />
      ))}
    </FieldGroup>
  )
}

export function ModifiedCount({ fields }: { fields: ConfigField[] }) {
  const n = fields.filter((f) => f.modified).length
  return n ? <span className="text-muted-foreground text-xs">{n} changed from default</span> : null
}

/** The default as the user would recognise it: the option label for selects, the level label for sliders. */
function describeDefault(field: ConfigField): string {
  if (field.type === "select") {
    const opt = field.options.find((o) => o.value === field.default)
    if (opt) return opt.label
  }
  if (field.type === "slider") return field.level_labels[String(field.default)] ?? String(field.default)
  const text = toText(field.default)
  return text === "" ? "empty" : text
}

function groupBySection(fields: ConfigField[]): [string, ConfigField[]][] {
  const groups = new Map<string, ConfigField[]>()
  for (const f of fields) groups.set(f.section, [...(groups.get(f.section) ?? []), f])
  return [...groups.entries()]
}

function fieldId(key: string) {
  return `field-${key.replaceAll(".", "-")}`
}

function ConfigFieldControl({
  slug,
  field,
  disabled,
  onChange,
  scriptRefreshKey,
}: {
  slug: string
  field: ConfigField
  disabled: boolean
  onChange: OnChange
  scriptRefreshKey: string
}) {
  const id = fieldId(field.key)
  const wide = field.type === "slider" || field.type === "file" || field.help.length > 120
  return (
    <Field data-invalid={field.warning ? true : undefined} className={cn(wide && "md:col-span-2")}>
      {(field.type !== "checkbox" || field.modified) && (
        <div className="flex min-h-5 items-center gap-2">
          {field.type !== "checkbox" && (
            <FieldLabel htmlFor={id}>
              {field.label}
              {!field.required && <span className="text-muted-foreground font-normal">(optional)</span>}
            </FieldLabel>
          )}
          {field.modified && (
            <>
              <span className="bg-foreground size-1.5 shrink-0 rounded-full" aria-hidden />
              <span className="sr-only">Changed from default</span>
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => onChange(field.key, field.default)}
                    className="text-muted-foreground hover:text-foreground ml-auto inline-flex items-center gap-1 text-xs disabled:opacity-50"
                    aria-label={`Reset ${field.label} to its default, ${describeDefault(field)}`}
                  >
                    <RotateCcw className="size-3" aria-hidden /> Reset
                  </button>
                </TooltipTrigger>
                <TooltipContent>
                  Default: <span className="font-mono">{describeDefault(field)}</span>
                </TooltipContent>
              </Tooltip>
            </>
          )}
        </div>
      )}
      <FieldControl id={id} slug={slug} field={field} disabled={disabled} onChange={onChange} scriptRefreshKey={scriptRefreshKey} />
      {field.help && <FieldDescription>{field.help}</FieldDescription>}
      {field.warning && (
        <p role="status" className="text-xs text-yellow-700 dark:text-yellow-400">
          {field.warning}
        </p>
      )}
    </Field>
  )
}

function FieldControl({
  id,
  slug,
  field,
  disabled,
  onChange,
  scriptRefreshKey,
}: {
  id: string
  slug: string
  field: ConfigField
  disabled: boolean
  onChange: OnChange
  scriptRefreshKey: string
}) {
  switch (field.type) {
    case "select":
      return <SelectControl id={id} field={field} disabled={disabled} onChange={onChange} />
    case "slider":
      return <SliderControl id={id} field={field} disabled={disabled} onChange={onChange} />
    case "checkbox": {
      const checkedVal = field.checked_value ?? true
      const uncheckedVal = field.unchecked_value ?? false
      const isChecked = field.value === checkedVal
      return (
        <div className="flex items-center gap-2.5 pt-1">
          <Checkbox
            id={id}
            checked={isChecked}
            disabled={disabled}
            onCheckedChange={(c) => onChange(field.key, c === true ? checkedVal : uncheckedVal)}
          />
          <FieldLabel htmlFor={id} className="cursor-pointer font-normal">
            {field.label}
          </FieldLabel>
        </div>
      )
    }
    case "number":
      return <TextControl id={id} field={field} disabled={disabled} onChange={onChange} numeric />
    case "file":
      return <ScriptFileControl slug={slug} field={field} disabled={disabled} refreshKey={scriptRefreshKey} />
    default:
      return <TextControl id={id} field={field} disabled={disabled} onChange={onChange} />
  }
}

function toText(value: unknown): string {
  if (Array.isArray(value)) return value.length ? JSON.stringify(value) : ""
  if (value && typeof value === "object") return Object.keys(value).length ? JSON.stringify(value) : ""
  return value == null ? "" : String(value)
}

const SAVE_DELAY_MS = 500

/** Text/number input that saves after typing pauses or on blur, and follows server-side changes otherwise. */
function TextControl({ id, field, disabled, onChange, numeric }: { id: string; field: ConfigField; disabled: boolean; onChange: OnChange; numeric?: boolean }) {
  const { registerFlusher } = usePendingSaves()
  const serverText = toText(field.value)
  const [text, setText] = useState(serverText)
  const [editing, setEditing] = useState(false)
  const [lastServerText, setLastServerText] = useState(serverText)
  const timer = useRef<number | undefined>(undefined)
  const latestTextRef = useRef(serverText)
  const editingRef = useRef(false)
  const serverTextRef = useRef(serverText)

  // Follow server-side changes (e.g. dependent field updates) unless the user is mid-edit.
  if (serverText !== lastServerText) {
    setLastServerText(serverText)
    if (!editing) setText(serverText)
  }

  useEffect(() => {
    serverTextRef.current = serverText
    if (!editingRef.current) {
      latestTextRef.current = serverText
    }
  }, [serverText])

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const commit = useCallback(
    (next: string): boolean => {
      window.clearTimeout(timer.current)
      editingRef.current = false
      setEditing(false)
      if (next === serverTextRef.current) return true
      if (numeric) {
        const n = Number(next)
        if (next.trim() === "" || Number.isNaN(n)) return false
        onChange(field.key, n)
      } else {
        onChange(field.key, next)
      }
      return true
    },
    [field.key, numeric, onChange],
  )

  useEffect(() => {
    return registerFlusher(field.key, () => {
      if (!editingRef.current) return true
      return commit(latestTextRef.current)
    })
  }, [commit, field.key, registerFlusher])

  return (
    <Input
      id={id}
      type={numeric ? "number" : "text"}
      inputMode={numeric ? "decimal" : undefined}
      min={numeric && field.min != null ? field.min : undefined}
      max={numeric && field.max != null ? field.max : undefined}
      step={numeric ? (field.step ?? "any") : undefined}
      value={text}
      disabled={disabled}
      aria-invalid={field.warning ? true : undefined}
      onChange={(e) => {
        const next = e.target.value
        latestTextRef.current = next
        editingRef.current = true
        setText(next)
        setEditing(true)
        window.clearTimeout(timer.current)
        timer.current = window.setTimeout(() => commit(next), SAVE_DELAY_MS)
      }}
      onBlur={() => editingRef.current && commit(latestTextRef.current)}
    />
  )
}

function SelectControl({ id, field, disabled, onChange }: { id: string; field: ConfigField; disabled: boolean; onChange: OnChange }) {
  // Option values can be numbers or booleans; Radix Select needs strings, so key them by index.
  const keyed = useMemo(() => field.options.map((o, i) => ({ ...o, id: String(i) })), [field.options])
  const current = keyed.find((o) => o.value === field.value)?.id
  return (
    <Select
      value={current}
      disabled={disabled}
      onValueChange={(v) => {
        const opt = keyed.find((o) => o.id === v)
        if (opt) onChange(field.key, opt.value)
      }}
    >
      <SelectTrigger id={id} className="w-full">
        <SelectValue placeholder={field.value == null ? "Select…" : String(field.value)} />
      </SelectTrigger>
      <SelectContent>
        {keyed.map((o) => (
          <SelectItem key={o.id} value={o.id}>
            {o.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

function SliderControl({ id, field, disabled, onChange }: { id: string; field: ConfigField; disabled: boolean; onChange: OnChange }) {
  const min = field.min ?? 0
  const max = field.max ?? 10
  const step = field.step ?? 1
  const serverValue = Number(field.value ?? min)
  const [value, setValue] = useState(serverValue)
  const [lastServerValue, setLastServerValue] = useState(serverValue)
  if (serverValue !== lastServerValue) {
    setLastServerValue(serverValue)
    setValue(serverValue)
  }
  const ticks = Array.from({ length: Math.floor((max - min) / step) + 1 }, (_, i) => min + i * step)

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-sm">
        <span className="text-muted-foreground">Level</span>
        <span className="font-mono text-xs tabular-nums">{field.level_labels[String(value)] ?? value}</span>
      </div>
      <Slider
        id={id}
        min={min}
        max={max}
        step={step}
        value={[value]}
        disabled={disabled}
        aria-label={field.label}
        onValueChange={([v]) => setValue(v)}
        onValueCommit={([v]) => v !== serverValue && onChange(field.key, v)}
      />
      {ticks.length <= 8 && (
        <div className="text-muted-foreground flex justify-between text-xs">
          {ticks.map((t) => (
            <span key={t}>{field.level_labels[String(t)] ?? t}</span>
          ))}
        </div>
      )}
    </div>
  )
}
