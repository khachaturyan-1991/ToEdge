import { ArrowUpRight, History, LayoutDashboard, Monitor, Moon, Package, Search, Sun } from "lucide-react"
import { useTheme } from "next-themes"
import { useEffect } from "react"
import { useNavigate } from "react-router"

import { StatusIndicator } from "@/components/status-indicator"
import { Button } from "@/components/ui/button"
import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command"
import { Kbd, KbdGroup } from "@/components/ui/kbd"
import { useHistory, useVendors } from "@/hooks/queries"
import { useRunParam } from "@/hooks/use-run-param"
import { formatRelative } from "@/lib/format"
import { MOD_KEY } from "@/lib/keyboard"
import { runStatusTone } from "@/lib/status"

/** ⌘K / Ctrl+K: jump to any page, workspace or recent run, or switch theme. */
export function CommandMenu({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const navigate = useNavigate()
  const { openRun } = useRunParam()
  const { setTheme } = useTheme()
  const { data: vendors } = useVendors()
  const { data: runs } = useHistory("all", "")

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        onOpenChange(!open)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [open, onOpenChange])

  const run = (action: () => void) => {
    onOpenChange(false)
    action()
  }
  const enabled = (vendors ?? []).filter((v) => v.enabled)

  return (
    <CommandDialog
      open={open}
      onOpenChange={onOpenChange}
      title="Search ToEdge"
      description="Jump to a page, workspace or run"
    >
      <Command>
        <CommandInput placeholder="Search pages, targets and runs…" />
        <CommandList className="max-h-[min(28rem,60vh)]">
          <CommandEmpty>No matches.</CommandEmpty>
          <CommandGroup heading="Pages">
            <CommandItem onSelect={() => run(() => navigate("/"))}>
              <LayoutDashboard /> Main
            </CommandItem>
            <CommandItem onSelect={() => run(() => navigate("/history"))}>
              <History /> History
            </CommandItem>
            <CommandItem onSelect={() => run(() => navigate("/sdks"))}>
              <Package /> Install SDKs
            </CommandItem>
          </CommandGroup>
          <CommandSeparator />
          <CommandGroup heading="Targets">
            {enabled.map((v) => (
              <CommandItem
                key={v.slug}
                value={`target ${v.title} ${v.name} ${v.slug}`}
                onSelect={() => run(() => navigate(v.ready ? `/vendors/${v.slug}` : `/sdks#${v.slug}`))}
              >
                <span className="flex-1 truncate">{v.title}</span>
                {v.busy ? (
                  <StatusIndicator tone="info">Running</StatusIndicator>
                ) : v.ready ? null : (
                  <span className="text-muted-foreground text-xs">Install SDK</span>
                )}
              </CommandItem>
            ))}
          </CommandGroup>
          {(runs ?? []).length > 0 && (
            <>
              <CommandSeparator />
              <CommandGroup heading="Recent runs">
                {(runs ?? []).slice(0, 8).map((r) => (
                  <CommandItem
                    key={r.id}
                    value={`run ${r.original_model_name} ${r.vendor_name} ${r.id}`}
                    onSelect={() => run(() => openRun(r.id))}
                  >
                    <StatusIndicator tone={runStatusTone(r.status)}>
                      <span className="sr-only">{r.status}</span>
                    </StatusIndicator>
                    <span className="truncate font-mono text-xs">{r.original_model_name}</span>
                    <span className="text-muted-foreground truncate text-xs">{r.vendor_name}</span>
                    <CommandShortcut className="tracking-normal">{formatRelative(r.created_at)}</CommandShortcut>
                  </CommandItem>
                ))}
              </CommandGroup>
            </>
          )}
          <CommandSeparator />
          <CommandGroup heading="Preferences">
            <CommandItem onSelect={() => run(() => setTheme("light"))}>
              <Sun /> Light theme
            </CommandItem>
            <CommandItem onSelect={() => run(() => setTheme("dark"))}>
              <Moon /> Dark theme
            </CommandItem>
            <CommandItem onSelect={() => run(() => setTheme("system"))}>
              <Monitor /> System theme
            </CommandItem>
            <CommandItem onSelect={() => run(() => window.location.assign("/classic"))}>
              <ArrowUpRight /> Classic interface
            </CommandItem>
          </CommandGroup>
        </CommandList>
      </Command>
    </CommandDialog>
  )
}

/** Header trigger: a search field look-alike on wide screens, an icon on narrow ones. */
export function CommandMenuTrigger({ onOpen }: { onOpen: () => void }) {
  return (
    <>
      <Button
        variant="outline"
        size="sm"
        onClick={onOpen}
        className="text-muted-foreground hidden w-64 justify-start gap-2 font-normal md:inline-flex"
      >
        <Search />
        <span className="flex-1 text-left">Search…</span>
        <KbdGroup>
          <Kbd>{MOD_KEY}</Kbd>
          <Kbd>K</Kbd>
        </KbdGroup>
      </Button>
      <Button variant="ghost" size="icon" onClick={onOpen} aria-label="Search" className="md:hidden">
        <Search />
      </Button>
    </>
  )
}
