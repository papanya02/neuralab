import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Boxes,
  Cpu,
  Database,
  Grid3X3,
  History,
  Layers,
  LayoutDashboard,
  Menu,
  Network,
  Play,
  Settings,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { cn } from "../lib/format";

const NAV = [
  {
    section: "Workspace",
    items: [
      { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
      { to: "/playground", label: "Playground", icon: Play },
      { to: "/training", label: "Training", icon: Activity },
    ],
  },
  {
    section: "Build & inspect",
    items: [
      { to: "/network-editor", label: "Network Editor", icon: Network },
      { to: "/cnn-explorer", label: "CNN Explorer", icon: Layers },
      { to: "/inspector", label: "Weights & Biases", icon: Grid3X3 },
    ],
  },
  {
    section: "Workspace data",
    items: [
      { to: "/datasets", label: "Datasets", icon: Database },
      { to: "/models", label: "Models", icon: Boxes },
      { to: "/experiments", label: "Experiments", icon: History },
    ],
  },
  {
    section: "System",
    items: [{ to: "/settings", label: "Settings", icon: Settings }],
  },
];

function useRuntimeStatus() {
  const [status, setStatus] = useState<{ online: boolean; label: string }>({
    online: false,
    label: "Checking runtime",
  });
  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const data = await api.legacyStatus();
        if (!active) return;
        setStatus({
          online: Boolean(data.service_available),
          label: data.service_available
            ? `Legacy online · Python ${data.service?.python ?? "2.7"}`
            : "Legacy runtime unavailable",
        });
      } catch {
        if (active) setStatus({ online: false, label: "API unavailable" });
      }
    };
    void load();
    const timer = window.setInterval(load, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);
  return status;
}

function crumbFor(pathname: string): string {
  const map: Record<string, string> = {
    "/": "Overview",
    "/playground": "Playground",
    "/training": "Training",
    "/network-editor": "Network Editor",
    "/cnn-explorer": "CNN Explorer",
    "/inspector": "Weights & Biases",
    "/datasets": "Datasets",
    "/models": "Models",
    "/experiments": "Experiments",
    "/settings": "Settings",
  };
  return map[pathname] ?? "Workspace";
}

export function Layout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const runtime = useRuntimeStatus();

  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  return (
    <div className="app-shell">
      <aside className={cn("sidebar", open && "open")}>
        <div className="sidebar-mobile-bar">
          <button
            className="btn btn-ghost btn-icon mobile-menu"
            onClick={() => setOpen(false)}
            aria-label="Close menu"
          >
            <X size={17} />
          </button>
        </div>

        <nav className="nav">
          {NAV.map((group) => (
            <div key={group.section}>
              <div className="nav-section">{group.section}</div>
              {group.items.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) => cn("nav-item", isActive && "active")}
                  >
                    <Icon size={15} />
                    <span>{item.label}</span>
                    {item.to === "/cnn-explorer" && <span className="nav-badge">CNN</span>}
                  </NavLink>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="runtime-chip">
            <span className={cn("status-dot", runtime.online ? "live" : "error")} />
            <span className="truncate">
              <strong>{runtime.online ? "Legacy" : "Offline"}</strong> · {runtime.label}
            </span>
          </div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <button
            className="btn btn-ghost btn-icon mobile-menu"
            onClick={() => setOpen(true)}
            aria-label="Open menu"
          >
            <Menu size={17} />
          </button>
          <div className="topbar-crumbs">
            <span className="current">{crumbFor(location.pathname)}</span>
          </div>
          <div className="topbar-spacer" />
          <div className="topbar-chip" title="Original algorithms run in an isolated Python 2.7 runtime">
            <Cpu size={13} />
            <span>Python 2.7</span>
          </div>
          <div className="topbar-status">
            <span className={cn("status-dot", runtime.online ? "live" : "error")} />
            {runtime.online ? "ENGINE READY" : "ENGINE OFFLINE"}
          </div>
        </header>
        <main className="content">
          <Outlet />
          <footer className="app-footer">
            Created by{" "}
            <a href="https://github.com/papanya02" target="_blank" rel="noreferrer">
              Andrii Tyshkevych
            </a>
          </footer>
        </main>
      </div>
    </div>
  );
}
