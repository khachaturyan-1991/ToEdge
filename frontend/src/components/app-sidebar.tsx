import { ArrowUpRight, History, LayoutDashboard, Package } from "lucide-react"
import { NavLink, useLocation } from "react-router"

import { StatusIndicator } from "@/components/status-indicator"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar"
import { useVendors } from "@/hooks/queries"

const NAV = [
  { to: "/", label: "Main", icon: LayoutDashboard, end: true },
  { to: "/history", label: "History", icon: History, end: false, also: "/compare" },
  { to: "/sdks", label: "Install SDKs", icon: Package, end: false },
]

export function AppSidebar() {
  const { pathname } = useLocation()
  const { data: vendors } = useVendors()
  const readyVendors = (vendors ?? []).filter((v) => v.enabled && v.ready)

  return (
    <Sidebar collapsible="offcanvas">
      <SidebarHeader className="h-12 justify-center border-b px-4">
        <NavLink to="/" className="text-[15px] font-semibold tracking-tight">
          ToEdge
        </NavLink>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
            <SidebarMenu>
              {NAV.map((item) => {
                const active = item.end
                  ? pathname === item.to
                  : pathname.startsWith(item.to) || Boolean(item.also && pathname.startsWith(item.also))
                return (
                  <SidebarMenuItem key={item.to}>
                    <SidebarMenuButton asChild isActive={active}>
                      <NavLink to={item.to} end={item.end}>
                        <item.icon aria-hidden />
                        <span>{item.label}</span>
                      </NavLink>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>

        {readyVendors.length > 0 && (
          <SidebarGroup>
            <SidebarGroupLabel>Workspaces</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                {readyVendors.map((v) => (
                  <SidebarMenuItem key={v.slug}>
                    <SidebarMenuButton asChild isActive={pathname === `/vendors/${v.slug}`}>
                      <NavLink to={`/vendors/${v.slug}`}>
                        <span>{v.title}</span>
                      </NavLink>
                    </SidebarMenuButton>
                    {v.busy && (
                      <SidebarMenuBadge>
                        <StatusIndicator tone="info">
                          <span className="sr-only">Running</span>
                        </StatusIndicator>
                      </SidebarMenuBadge>
                    )}
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        )}
      </SidebarContent>

      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild size="sm" className="text-muted-foreground">
              <a href="/classic">
                <span>Classic interface</span>
                <ArrowUpRight className="ml-auto" aria-hidden />
              </a>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
    </Sidebar>
  )
}
