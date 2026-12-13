/**
 * Sidebar — mirrors Streamlit's sidebar composition.
 *
 * Streamlit renders the page navigation *above* whatever the page adds with
 * ``st.sidebar`` (``stSidebarNav`` then ``stSidebarUserContent``).  The page
 * content is the logo, divider, live metrics, plus anything a page injects
 * (Preseason Outlook adds a "Filters" block).
 *
 * ``showLogo`` mirrors ``render_sidebar(show_logo=...)`` — the home page passes
 * False, every other page leaves it at the default.
 *
 * In static mode a one-line "Data snapshot" stamp under the metrics surfaces
 * the manifest generation time, mirroring the snapshot timestamps the other
 * static sites show for their cached odds/markets.
 */
import { useEffect, useState } from "react";
import { NavLink } from "react-router-dom";
import { isStaticDataOnly } from "../api";
import { staticSnapshotGeneratedAt } from "../staticApi";
import { Divider, Metric } from "./ui";

function formatSnapshotStamp(iso) {
  try {
    const formatted = new Intl.DateTimeFormat("en-US", {
      timeZone: "UTC",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(new Date(iso));
    return `${formatted} UTC`;
  } catch {
    return null;
  }
}

export function Sidebar({ meta, extra, showLogo = true }) {
  const [snapshotStamp, setSnapshotStamp] = useState(null);

  useEffect(() => {
    if (!isStaticDataOnly()) return undefined;
    let cancelled = false;
    staticSnapshotGeneratedAt().then((iso) => {
      if (!cancelled && iso) setSnapshotStamp(formatSnapshotStamp(iso));
    });
    return () => { cancelled = true; };
  }, []);

  if (!meta) {
    return <aside className="sidebar" data-testid="stSidebar" />;
  }
  const { sidebar, nav } = meta;

  return (
    <aside className="sidebar" data-testid="stSidebar">
      <nav className="sidebar-nav" data-testid="stSidebarNav">
        {nav.map((section, index) => (
          <div key={section.section || `section-${index}`}>
            {section.section ? (
              <div className="nav-section-label" data-testid="stNavSectionHeader">
                {section.section}
              </div>
            ) : null}
            <div data-testid="stSidebarNavItems">
              {section.pages.map((page) => (
                <NavLink
                  key={page.path}
                  to={page.path}
                  end={page.path === "/"}
                  className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
                  data-testid="stSidebarNavLink"
                >
                  <span className="nav-icon">{page.icon}</span> {page.title}
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div className="sidebar-user-content" data-testid="stSidebarUserContent">
        {showLogo && sidebar?.logo ? (
          <img className="sidebar-logo" src={sidebar.logo} alt="Tailgate Edge" />
        ) : null}

        <Divider />

        {(sidebar?.metrics || []).map((metric) => (
          <Metric key={metric.label} {...metric} />
        ))}

        {snapshotStamp ? (
          <div
            className="sidebar-snapshot"
            title="Time the GitHub Actions pipeline generated this static data"
          >
            Data snapshot · {snapshotStamp}
          </div>
        ) : null}

        {extra}
      </div>
    </aside>
  );
}

export default Sidebar;
