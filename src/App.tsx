import {
  Component,
  useEffect,
  useRef,
  useState,
  type ErrorInfo,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import {
  BarChart3,
  Bell,
  Download,
  MapPin,
  Menu,
  Search,
  ShieldCheck,
  X,
} from 'lucide-react';
import { AlertsLeaWorkspace } from './components/AlertsLeaWorkspace';
import { CitizenSafetyWorkspace } from './components/CitizenSafetyWorkspace';
import { MlLabWorkspace } from './components/MlLabWorkspace';
import { PredictorWorkspace } from './components/PredictorWorkspace';
import { GeographicForecastMap } from './components/phase7/GeographicForecastMap';
import type { AlertDraftInput } from './lib/alertsModel';
import type { Phase7DashboardBundle } from './types/phase7';

class WorkspaceErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Unexpected rendering error.' };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Handled via fallback UI
  }

  render() {
    if (this.state.hasError) {
      return (
        <div role="alert" className="bg-white border border-red-200 rounded-lg p-6 space-y-3">
          <h2 className="text-base font-semibold text-red-800">Something went wrong</h2>
          <p className="text-sm text-slate-600">{this.state.message}</p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md cursor-pointer"
          >
            Reload Application
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

type ActiveView = 'citizen' | 'predict' | 'map' | 'alerts' | 'mllab';

const NAV_LINKS: Array<{ id: ActiveView; label: string; icon: typeof Search }> = [
  { id: 'citizen', label: 'Citizen Help', icon: ShieldCheck },
  { id: 'predict', label: 'Forecast', icon: Search },
  { id: 'map', label: 'Risk Map', icon: MapPin },
  { id: 'alerts', label: 'LEA & Alerts', icon: Bell },
  { id: 'mllab', label: 'ML & Reports', icon: BarChart3 },
];

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>('citizen');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [bundle, setBundle] = useState<Phase7DashboardBundle | null>(null);
  const [selectedDistrictId, setSelectedDistrictId] = useState<string>('IND_DIST_013');
  const [bundleLoading, setBundleLoading] = useState(false);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [alertPrefill, setAlertPrefill] = useState<AlertDraftInput | null>(null);
  const [newAlertCount, setNewAlertCount] = useState<number>(4);

  const mobileToggleRef = useRef<HTMLButtonElement | null>(null);
  const navButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);

  // Close mobile drawer on Escape and restore focus to toggle button
  useEffect(() => {
    if (!mobileMenuOpen) return;
    const handleKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMobileMenuOpen(false);
        mobileToggleRef.current?.focus();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [mobileMenuOpen]);

  // Lazy-load full map/ML/report bundle only when user opens Risk Map or ML & Reports
  useEffect(() => {
    if ((activeView !== 'map' && activeView !== 'mllab') || bundle) return;
    let cancelled = false;
    async function loadBundle() {
      try {
        setBundleLoading(true);
        setBundleError(null);
        const res = await fetch('/api/dashboard/bundle', { credentials: 'same-origin' });
        if (!res.ok) {
          throw new Error(`Unable to load data (${res.status}).`);
        }
        const data = (await res.json()) as Phase7DashboardBundle;
        if (!cancelled) {
          setBundle(data);
          if (data.areas.length > 0) {
            const top = [...data.areas].sort(
              (a, b) => a.classification_rank - b.classification_rank
            )[0];
            if (top) setSelectedDistrictId(top.geographic_id);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setBundleError(err instanceof Error ? err.message : 'Unable to load dashboard data.');
        }
      } finally {
        if (!cancelled) {
          setBundleLoading(false);
        }
      }
    }
    loadBundle();
    return () => {
      cancelled = true;
    };
  }, [activeView, bundle]);

  const handleSelectView = (view: ActiveView) => {
    setActiveView(view);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleOpenAlertDispatch = (draft: AlertDraftInput) => {
    setAlertPrefill(draft);
    handleSelectView('alerts');
  };

  const handleNavKeyDown = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (e.key === 'ArrowRight') nextIndex = (index + 1) % NAV_LINKS.length;
    else if (e.key === 'ArrowLeft') nextIndex = (index - 1 + NAV_LINKS.length) % NAV_LINKS.length;
    else if (e.key === 'Home') nextIndex = 0;
    else if (e.key === 'End') nextIndex = NAV_LINKS.length - 1;

    if (nextIndex !== null) {
      e.preventDefault();
      navButtonRefs.current[nextIndex]?.focus();
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Skip to Main Content Link for Keyboard Users */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:px-4 focus:py-2 focus:bg-slate-900 focus:text-white focus:text-xs focus:font-semibold focus:rounded-md focus:shadow-lg"
      >
        Skip to main content
      </a>

      {/* Clean 3-Zone Top Navigation Bar */}
      <header className="h-16 bg-white border-b border-slate-200 sticky top-0 z-30 no-print">
        <div className="max-w-[1320px] h-full mx-auto px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-8">
          {/* Left: Single-element Brand Wordmark */}
          <div className="flex items-center gap-3 shrink-0">
            <button
              ref={mobileToggleRef}
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={mobileMenuOpen}
              aria-controls="mobile-nav-menu"
              className="md:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded-md cursor-pointer"
            >
              {mobileMenuOpen ? (
                <X className="w-5 h-5" aria-hidden="true" />
              ) : (
                <Menu className="w-5 h-5" aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              onClick={() => handleSelectView('citizen')}
              aria-label="CyberShield India — Return to Citizen Help"
              className="font-display font-bold text-base tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer rounded-sm"
            >
              CyberShield India
            </button>
          </div>

          {/* Center: 5 Concise Single-Line Navigation Links */}
          <nav className="hidden md:flex items-center gap-1" aria-label="Main Navigation">
            {NAV_LINKS.map((item, idx) => {
              const Icon = item.icon;
              const active = activeView === item.id;
              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    navButtonRefs.current[idx] = el;
                  }}
                  type="button"
                  onClick={() => handleSelectView(item.id)}
                  onKeyDown={(e) => handleNavKeyDown(e, idx)}
                  aria-current={active ? 'page' : undefined}
                  className={`px-3 py-2 text-sm font-medium rounded-md inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'bg-slate-100 text-slate-900'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                  {item.id === 'alerts' && newAlertCount > 0 && (
                    <span className="font-mono text-[11px] font-semibold text-red-700 tabular-nums">
                      ({newAlertCount})
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right: 1 Primary Action Button */}
          <a
            href="/api/reports/intelligence?state=ALL&format=pdf"
            download
            aria-label="Download All-India cybercrime forecast report as PDF"
            className="px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Download PDF</span>
          </a>
        </div>

        {/* Mobile Nav Dropdown */}
        {mobileMenuOpen && (
          <nav
            id="mobile-nav-menu"
            className="md:hidden bg-white border-b border-slate-200 px-4 py-3 space-y-1 shadow-sm"
            aria-label="Mobile Navigation"
          >
            {NAV_LINKS.map((item) => {
              const Icon = item.icon;
              const active = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectView(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`w-full px-3 py-2.5 text-sm font-medium rounded-md flex items-center gap-2.5 cursor-pointer ${
                    active ? 'bg-slate-100 text-slate-900' : 'text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        )}
      </header>

      {/* Main Workspace */}
      <main
        id="main-content"
        tabIndex={-1}
        className="flex-1 max-w-[1320px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8 focus:outline-none"
      >
        <WorkspaceErrorBoundary>
          {activeView === 'citizen' && (
            <CitizenSafetyWorkspace
              onDispatchAlert={handleOpenAlertDispatch}
              onOpenForecast={() => handleSelectView('predict')}
            />
          )}

          {activeView === 'predict' && (
            <PredictorWorkspace
              onDispatchAlert={handleOpenAlertDispatch}
              onAutoAlertDispatched={() => setNewAlertCount((c) => c + 1)}
            />
          )}

          {activeView === 'alerts' && (
            <AlertsLeaWorkspace
              prefillDraft={alertPrefill}
              onClearPrefill={() => setAlertPrefill(null)}
              onAlertCountChange={setNewAlertCount}
            />
          )}

          {(activeView === 'map' || activeView === 'mllab') && bundleLoading && (
            <div
              className="space-y-6"
              role="status"
              aria-busy="true"
              aria-label="Loading dashboard view"
            >
              <span className="sr-only">Loading dashboard data...</span>
              <div className="h-24 bg-white border border-slate-200 rounded-lg animate-pulse" />
              <div className="h-[520px] bg-white border border-slate-200 rounded-lg animate-pulse" />
            </div>
          )}

          {(activeView === 'map' || activeView === 'mllab') && !bundleLoading && bundleError && (
            <div role="alert" className="bg-white border border-red-200 rounded-lg p-6 space-y-3">
              <h2 className="text-base font-semibold text-red-800">Unable to load view</h2>
              <p className="text-sm text-slate-600">{bundleError}</p>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md cursor-pointer"
              >
                Retry
              </button>
            </div>
          )}

          {activeView === 'map' && bundle && (
            <GeographicForecastMap
              bundle={bundle}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
              onDispatchAlert={handleOpenAlertDispatch}
            />
          )}

          {activeView === 'mllab' && bundle && <MlLabWorkspace bundle={bundle} />}
        </WorkspaceErrorBoundary>
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 px-4 sm:px-6 lg:px-8 no-print">
        <div className="max-w-[1320px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Decision-support risk estimates &amp; 1930 recovery tools. Zero personal data is stored.
          </span>
          <span>National Cyber Crime Helpline: 1930 · cybercrime.gov.in</span>
        </div>
      </footer>
    </div>
  );
}
