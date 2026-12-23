import { createBrowserRouter, Link, RouterProvider } from "react-router"

import { AppLayout } from "@/components/app-layout"
import { Button } from "@/components/ui/button"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { OverviewPage } from "@/features/overview/overview-page"

function NotFound() {
  return (
    <Empty className="py-24">
      <EmptyHeader>
        <EmptyTitle>Page not found</EmptyTitle>
        <EmptyDescription>That page does not exist in ToEdge.</EmptyDescription>
      </EmptyHeader>
      <EmptyContent>
        <Button asChild>
          <Link to="/">Back to targets</Link>
        </Button>
      </EmptyContent>
    </Empty>
  )
}

const router = createBrowserRouter(
  [
    {
      element: <AppLayout />,
      children: [
        { index: true, element: <OverviewPage />, handle: { crumb: "Targets" } },
        // Secondary pages load on demand to keep the first paint small.
        {
          path: "vendors/:slug",
          lazy: () => import("@/features/workspace/workspace-page").then((m) => ({ Component: m.WorkspacePage })),
          handle: { crumb: "Workspace", parent: { to: "/", label: "Targets" } },
        },
        {
          path: "sdks",
          lazy: () => import("@/features/sdks/sdks-page").then((m) => ({ Component: m.SdksPage })),
          handle: { crumb: "Manage SDKs" },
        },
        {
          path: "compare",
          lazy: () => import("@/features/compare/compare-page").then((m) => ({ Component: m.ComparePage })),
          handle: { crumb: "Compare", parent: { to: "/history", label: "History" } },
        },
        {
          path: "history",
          lazy: () => import("@/features/history/history-page").then((m) => ({ Component: m.HistoryPage })),
          handle: { crumb: "History" },
        },
        { path: "*", element: <NotFound /> },
      ],
    },
  ],
  { basename: "/app" },
)

export default function App() {
  return <RouterProvider router={router} />
}
