import { useState } from "react"
import { Outlet, useMatches } from "react-router"

import { AppSidebar } from "@/components/app-sidebar"
import { CommandMenu, CommandMenuTrigger } from "@/components/command-menu"
import { ThemeToggle } from "@/components/theme-toggle"
import { Separator } from "@/components/ui/separator"
import { SidebarInset, SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar"
import { RunDetailSheet } from "@/features/runs/run-detail-sheet"
import { useExportNotifications } from "@/hooks/use-export-notifications"

type RouteHandle = { crumb?: string }

export function AppLayout() {
  const matches = useMatches()
  const crumb = [...matches].reverse().find((m) => (m.handle as RouteHandle | undefined)?.crumb)?.handle as
    | RouteHandle
    | undefined
  const [commandOpen, setCommandOpen] = useState(false)
  useExportNotifications()

  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset className="min-w-0">
        <header className="bg-background/90 sticky top-0 z-10 flex h-12 shrink-0 items-center gap-2 border-b px-4 backdrop-blur">
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="mr-1 data-[orientation=vertical]:h-4" />
          <span className="text-muted-foreground truncate text-sm">{crumb?.crumb ?? "ToEdge"}</span>
          <div className="ml-auto flex items-center gap-2">
            <CommandMenuTrigger onOpen={() => setCommandOpen(true)} />
            <ThemeToggle />
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 md:px-8 md:py-10">
          <Outlet />
        </main>
        <RunDetailSheet />
        <CommandMenu open={commandOpen} onOpenChange={setCommandOpen} />
      </SidebarInset>
    </SidebarProvider>
  )
}
