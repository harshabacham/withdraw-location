import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Flame, MapPin, RotateCcw } from 'lucide-react';
import verifiedData from '../../data/verifiedPredictionData.json';
import { IndiaRiskMapCanvas, type MapDistrictPoint } from '../IndiaRiskMapCanvas';
import type {
  DistrictForecastArea,
  DistrictWeeklySeriesResponse,
  Phase7DashboardBundle,
} from '../../types/phase7';

type MapLayer = 'classification' | 'regression' | 'historical';
type TimeFilter = 'ALL' | 'morning' | 'afternoon' | 'evening' | 'night';

interface GeographicForecastMapProps {
  bundle?: Phase7DashboardBundle | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
}

interface NormalizedRiskArea {
  geographic_id: string;
  geographic_name: string;
  state: string;
  latitude: number;
  longitude: number;
  predicted_probability: number;
  decision_threshold: number;
  predicted_class: 0 | 1;
  classification_rank: number;
  predicted_event_count: number;
  regression_rank: number;
  reg_conformal_80_lower: number;
  reg_conformal_80_upper: number;
  observed_weekly_avg_events: number;
  observed_recent_4w_weekly_avg: number;
  observed_last_7d_display: string;
  top_bank_name: string;
  observed_dominant_channel: string;
  observed_median_amount_inr: number;
}

interface DistrictProfile {
  totalEvents: number;
  bankCounts: Record<string, number>;
  channelCounts: Record<string, number>;
  fraudTypeCounts: Record<string, number>;
  timeCounts: Record<string, number>;
}

function buildFallbackAreas(): NormalizedRiskArea[] {
  const byProb = [...verifiedData.areas].sort(
    (a, b) => b.predicted_probability - a.predicted_probability
  );
  const byCount = [...verifiedData.areas].sort(
    (a, b) => b.predicted_event_count - a.predicted_event_count
  );
  const clsRank = new Map(byProb.map((a, i) => [a.geographic_id, i + 1]));
  const regRank = new Map(byCount.map((a, i) => [a.geographic_id, i + 1]));

  return verifiedData.areas.map((a) => ({
    geographic_id: a.geographic_id,
    geographic_name: a.geographic_name,
    state: a.state,
    latitude: a.latitude,
    longitude: a.longitude,
    predicted_probability: a.predicted_probability,
    decision_threshold: a.decision_threshold,
    predicted_class: a.predicted_probability >= a.decision_threshold ? 1 : 0,
    classification_rank: clsRank.get(a.geographic_id) ?? 1,
    predicted_event_count: a.predicted_event_count,
    regression_rank: regRank.get(a.geographic_id) ?? 1,
    reg_conformal_80_lower: Number(Math.max(0, a.predicted_event_count - 4.78).toFixed(1)),
    reg_conformal_80_upper: Number((a.predicted_event_count + 4.78).toFixed(1)),
    observed_weekly_avg_events: a.observed_recent_4w_weekly_avg,
    observed_recent_4w_weekly_avg: a.observed_recent_4w_weekly_avg,
    observed_last_7d_display: `${Math.round(a.observed_recent_4w_weekly_avg)}`,
    top_bank_name: a.top_bank_name,
    observed_dominant_channel: a.observed_dominant_channel,
    observed_median_amount_inr: a.observed_median_amount_inr,
  }));
}

function normalizeBundleAreas(areas: DistrictForecastArea[]): NormalizedRiskArea[] {
  return areas.map((a) => ({
    geographic_id: a.geographic_id,
    geographic_name: a.geographic_name,
    state: a.state,
    latitude: a.latitude,
    longitude: a.longitude,
    predicted_probability: a.predicted_probability,
    decision_threshold: a.decision_threshold,
    predicted_class: a.predicted_class === 1 ? 1 : 0,
    classification_rank: a.classification_rank,
    predicted_event_count: a.predicted_event_count,
    regression_rank: a.regression_rank,
    reg_conformal_80_lower: a.reg_conformal_80_lower,
    reg_conformal_80_upper: a.reg_conformal_80_upper,
    observed_weekly_avg_events: a.observed_weekly_avg_events,
    observed_recent_4w_weekly_avg: a.observed_recent_4w_weekly_avg,
    observed_last_7d_display: a.observed_last_7d_display,
    top_bank_name: a.top_bank_name,
    observed_dominant_channel: a.observed_dominant_channel,
    observed_median_amount_inr: a.observed_median_amount_inr,
  }));
}

export function GeographicForecastMap({
  bundle,
  selectedDistrictId,
  onSelectDistrict,
}: GeographicForecastMapProps) {
  const [activeLayer, setActiveLayer] = useState<MapLayer>('classification');
  const [stateFilter, setStateFilter] = useState<string>('ALL');
  const [fraudFilter, setFraudFilter] = useState<string>('ALL');
  const [channelFilter, setChannelFilter] = useState<string>('ALL');
  const [timeFilter, setTimeFilter] = useState<TimeFilter>('ALL');
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true);
  const [districtSeries, setDistrictSeries] = useState<DistrictWeeklySeriesResponse | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);

  const layerRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const allAreas = useMemo<NormalizedRiskArea[]>(() => {
    if (bundle && Array.isArray(bundle.areas) && bundle.areas.length > 0) {
      return normalizeBundleAreas(bundle.areas);
    }
    return buildFallbackAreas();
  }, [bundle]);

  const allStates = useMemo(() => {
    if (bundle && Array.isArray(bundle.states) && bundle.states.length > 0) {
      return bundle.states;
    }
    return verifiedData.states;
  }, [bundle]);

  const filteredAreas = useMemo(() => {
    if (stateFilter === 'ALL') return allAreas;
    return allAreas.filter((a) => a.state === stateFilter);
  }, [allAreas, stateFilter]);

  const districtDrilldownIntensity = useMemo(() => {
    const profiles = verifiedData.profiles as Record<string, DistrictProfile>;
    const map = new Map<string, { multiplier: number; note: string }>();
    for (const area of allAreas) {
      const p = profiles[area.geographic_name];
      if (!p || p.totalEvents <= 0) {
        map.set(area.geographic_id, { multiplier: 1, note: '' });
        continue;
      }
      let mult = 1;
      const notes: string[] = [];
      if (fraudFilter !== 'ALL') {
        const share = (p.fraudTypeCounts[fraudFilter] ?? 0) / p.totalEvents;
        const gShare =
          (verifiedData.globalFraudTypeShares as Record<string, number>)[fraudFilter] ?? 0.16;
        mult *= Math.max(0.55, Math.min(1.5, share / Math.max(gShare, 0.02)));
        notes.push(`${fraudFilter}: ${(share * 100).toFixed(1)}%`);
      }
      if (channelFilter !== 'ALL') {
        const share = (p.channelCounts[channelFilter] ?? 0) / p.totalEvents;
        const gShare =
          (verifiedData.globalChannelShares as Record<string, number>)[channelFilter] ?? 0.25;
        mult *= Math.max(0.55, Math.min(1.5, share / Math.max(gShare, 0.02)));
        notes.push(`${channelFilter}: ${(share * 100).toFixed(0)}%`);
      }
      if (timeFilter !== 'ALL') {
        const share = (p.timeCounts[timeFilter] ?? 0) / p.totalEvents;
        const gShare =
          (verifiedData.globalTimeShares as Record<string, number>)[timeFilter] ?? 0.25;
        mult *= Math.max(0.6, Math.min(1.45, share / Math.max(gShare, 0.05)));
        notes.push(`${timeFilter}: ${(share * 100).toFixed(0)}%`);
      }
      map.set(area.geographic_id, { multiplier: mult, note: notes.join(' · ') });
    }
    return map;
  }, [allAreas, fraudFilter, channelFilter, timeFilter]);

  const rankedFilteredAreas = useMemo(() => {
    return [...filteredAreas]
      .map((area) => {
        const drill = districtDrilldownIntensity.get(area.geographic_id) ?? {
          multiplier: 1,
          note: '',
        };
        const adjProb = Math.min(0.98, Math.max(0.03, area.predicted_probability * drill.multiplier));
        const adjCount = Math.max(0.5, area.predicted_event_count * drill.multiplier);
        return { area, drill, adjProb, adjCount };
      })
      .sort((a, b) =>
        activeLayer === 'regression'
          ? b.adjCount - a.adjCount
          : activeLayer === 'historical'
            ? b.area.observed_weekly_avg_events * b.drill.multiplier -
              a.area.observed_weekly_avg_events * a.drill.multiplier
            : b.adjProb - a.adjProb
      );
  }, [filteredAreas, districtDrilldownIntensity, activeLayer]);

  const selectedArea = useMemo(() => {
    const inFiltered = filteredAreas.find((a) => a.geographic_id === selectedDistrictId);
    if (inFiltered) return inFiltered;
    return rankedFilteredAreas[0]?.area ?? allAreas[0];
  }, [filteredAreas, selectedDistrictId, rankedFilteredAreas, allAreas]);

  const selectedDrill = useMemo(() => {
    if (!selectedArea) return { multiplier: 1, note: '' };
    return districtDrilldownIntensity.get(selectedArea.geographic_id) ?? { multiplier: 1, note: '' };
  }, [selectedArea, districtDrilldownIntensity]);

  // Build normalized interactive vector map points
  const mapPoints = useMemo<MapDistrictPoint[]>(() => {
    return rankedFilteredAreas.map(({ area, drill, adjProb, adjCount }, idx) => {
      let color = '#2563eb';
      let radius = 8;

      if (activeLayer === 'classification') {
        if (adjProb >= area.decision_threshold) {
          color = '#dc2626';
          radius = 9 + Math.round(adjProb * 9);
        } else if (adjProb >= area.decision_threshold - 0.1) {
          color = '#d97706';
          radius = 9 + Math.round(adjProb * 6);
        } else {
          color = '#2563eb';
          radius = 6 + Math.round(adjProb * 7);
        }
      } else if (activeLayer === 'regression') {
        radius = Math.max(6, Math.min(18, Math.round(adjCount * 1.0)));
        if (adjCount >= 13) color = '#dc2626';
        else if (adjCount >= 9.5) color = '#d97706';
        else color = '#0284c7';
      } else {
        const obs = area.observed_weekly_avg_events * drill.multiplier;
        radius = Math.max(6, Math.min(18, Math.round(obs * 0.95)));
        if (obs >= 13) color = '#0f172a';
        else if (obs >= 9) color = '#475569';
        else color = '#64748b';
      }

      const heatIntensity = Math.min(1, Math.max(0.15, adjProb * 0.65 + (adjCount / 28) * 0.35));
      const heatColor =
        heatIntensity >= 0.52 ? '#dc2626' : heatIntensity >= 0.36 ? '#f59e0b' : '#3b82f6';

      return {
        id: area.geographic_id,
        name: area.geographic_name,
        state: area.state,
        latitude: area.latitude,
        longitude: area.longitude,
        probability: adjProb,
        expected7dCount: adjCount,
        color,
        radius,
        heatIntensity,
        heatColor,
        rankLabel: `#${idx + 1}`,
        subtitle: `${area.observed_dominant_channel} · ${area.top_bank_name}`,
        filterNote: drill.note || undefined,
        showLabel: idx < 6 || stateFilter !== 'ALL',
      };
    });
  }, [rankedFilteredAreas, activeLayer, stateFilter]);

  useEffect(() => {
    if (!selectedArea) return;
    let cancelled = false;
    async function loadSeries() {
      try {
        setSeriesLoading(true);
        const res = await fetch(`/api/districts/${selectedArea.geographic_id}/series`, {
          credentials: 'same-origin',
        });
        const ct = res.headers.get('content-type') || '';
        if (!res.ok || !ct.includes('application/json')) {
          if (!cancelled) setDistrictSeries(null);
          return;
        }
        const json = (await res.json()) as DistrictWeeklySeriesResponse;
        if (!cancelled) {
          setDistrictSeries(json);
        }
      } catch {
        if (!cancelled) setDistrictSeries(null);
      } finally {
        if (!cancelled) {
          setSeriesLoading(false);
        }
      }
    }
    loadSeries();
    return () => {
      cancelled = true;
    };
  }, [selectedArea?.geographic_id]);

  const handleGroupKeyDown = (
    e: KeyboardEvent<HTMLButtonElement>,
    index: number,
    refs: Array<HTMLButtonElement | null>,
    onActivate: (nextIdx: number) => void
  ) => {
    const count = refs.filter(Boolean).length;
    if (count === 0) return;
    let next: number | null = null;
    if (e.key === 'ArrowRight') next = (index + 1) % count;
    else if (e.key === 'ArrowLeft') next = (index - 1 + count) % count;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = count - 1;
    if (next !== null) {
      e.preventDefault();
      onActivate(next);
      refs[next]?.focus();
    }
  };

  const handleResetView = () => {
    setStateFilter('ALL');
    setFraudFilter('ALL');
    setChannelFilter('ALL');
    setTimeFilter('ALL');
    setShowHeatmap(true);
  };

  const districtTrendData = useMemo(() => {
    if (!districtSeries) return [];
    const recentObserved = districtSeries.weeklyObserved.slice(-26).map((pt) => ({
      label: pt.weekStart.slice(5),
      observed: pt.observedEvents,
      predicted: null as number | null,
    }));
    const pf = districtSeries.prospectiveForecast;
    recentObserved.push({
      label: 'Next 7d',
      observed: null as unknown as number,
      predicted: Number(pf.predictedCount.toFixed(2)),
    });
    return recentObserved;
  }, [districtSeries]);

  const fallbackChannelBars = useMemo(() => {
    if (!selectedArea) return [];
    const profiles = verifiedData.profiles as Record<string, DistrictProfile>;
    const p = profiles[selectedArea.geographic_name];
    if (!p) return [];
    return Object.entries(p.channelCounts)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count);
  }, [selectedArea]);

  const activeFiltersCount =
    (stateFilter !== 'ALL' ? 1 : 0) +
    (fraudFilter !== 'ALL' ? 1 : 0) +
    (channelFilter !== 'ALL' ? 1 : 0) +
    (timeFilter !== 'ALL' ? 1 : 0);

  const highRiskCount = useMemo(
    () => rankedFilteredAreas.filter((r) => r.adjProb >= r.area.decision_threshold).length,
    [rankedFilteredAreas]
  );

  const selectedEffectiveProb = selectedArea
    ? Math.min(0.98, Math.max(0.03, selectedArea.predicted_probability * selectedDrill.multiplier))
    : 0;
  const selectedEffectiveCount = selectedArea
    ? Math.max(0.5, selectedArea.predicted_event_count * selectedDrill.multiplier)
    : 0;

  return (
    <div className="space-y-6">
      {/* Map Controls & Drill-Down Filter Bar */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              India Cash-Withdrawal Risk Map
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Interactive GIS risk heatmap across {filteredAreas.length} districts ({highRiskCount}{' '}
              high-risk hotspots). Filter by state, crime category, withdrawal channel, or time of day.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div
              role="group"
              aria-label="Map forecast data layer"
              className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md"
            >
              {(
                [
                  { id: 'classification', label: 'Risk Likelihood' },
                  { id: 'regression', label: '7-Day Volume' },
                  { id: 'historical', label: 'Observed Avg' },
                ] as const
              ).map((layer, idx, arr) => (
                <button
                  key={layer.id}
                  ref={(el) => {
                    layerRefs.current[idx] = el;
                  }}
                  type="button"
                  aria-pressed={activeLayer === layer.id}
                  onClick={() => setActiveLayer(layer.id)}
                  onKeyDown={(e) =>
                    handleGroupKeyDown(e, idx, layerRefs.current, (next) =>
                      setActiveLayer(arr[next].id)
                    )
                  }
                  className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeLayer === layer.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {layer.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              aria-pressed={showHeatmap}
              onClick={() => setShowHeatmap((v) => !v)}
              className={`px-2.5 py-1.5 text-xs font-medium rounded-md border inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
                showHeatmap
                  ? 'bg-red-50 text-red-800 border-red-200'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              <Flame className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Heatmap {showHeatmap ? 'On' : 'Off'}</span>
            </button>

            <button
              type="button"
              onClick={handleResetView}
              aria-label="Reset map zoom and all drill-down filters"
              className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md inline-flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Reset{activeFiltersCount > 0 ? ` (${activeFiltersCount})` : ''}</span>
            </button>
          </div>
        </div>

        {/* 4 Drill-Down Filters */}
        <div className="pt-3 border-t border-slate-200 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="space-y-1">
            <label htmlFor="map-state-filter" className="block font-medium text-slate-700">
              Location (State)
            </label>
            <select
              id="map-state-filter"
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
            >
              <option value="ALL">All 10 States (40 Districts)</option>
              {allStates.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <label htmlFor="map-fraud-filter" className="block font-medium text-slate-700">
              Crime Category
            </label>
            <select
              id="map-fraud-filter"
              value={fraudFilter}
              onChange={(e) => setFraudFilter(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
            >
              <option value="ALL">All Fraud Categories</option>
              {verifiedData.fraudTypes.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <label htmlFor="map-channel-filter" className="block font-medium text-slate-700">
              Withdrawal Channel
            </label>
            <select
              id="map-channel-filter"
              value={channelFilter}
              onChange={(e) => setChannelFilter(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
            >
              <option value="ALL">All Channels</option>
              {verifiedData.channels.map((ch) => (
                <option key={ch} value={ch}>
                  {ch}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <label htmlFor="map-time-filter" className="block font-medium text-slate-700">
              Time Window
            </label>
            <select
              id="map-time-filter"
              value={timeFilter}
              onChange={(e) => setTimeFilter(e.target.value as TimeFilter)}
              className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-2 bg-white text-slate-900"
            >
              <option value="ALL">All Day (24h)</option>
              <option value="morning">Morning (6 AM – 12 PM)</option>
              <option value="afternoon">Afternoon (12 PM – 6 PM)</option>
              <option value="evening">Evening (6 PM – 12 AM)</option>
              <option value="night">Night (12 AM – 6 AM)</option>
            </select>
          </div>
        </div>
      </section>

      {/* Main Vector GIS Risk Map + District Risk Inspector */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
          <IndiaRiskMapCanvas
            points={mapPoints}
            selectedId={selectedArea?.geographic_id ?? null}
            onSelectPoint={onSelectDistrict}
            showHeatmap={showHeatmap}
            highlightState={stateFilter}
            autoFitPoints={stateFilter !== 'ALL'}
            heightClassName="h-[520px] lg:h-[600px]"
            ariaLabel={`Interactive India risk map showing ${filteredAreas.length} districts`}
          />
          <div className="px-5 py-3 border-t border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
            <div className="flex flex-wrap items-center gap-4">
              {activeLayer === 'classification' && (
                <>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-red-600 inline-block" /> High Risk (≥ 42%)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" /> Watchlist (32–41%)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-blue-600 inline-block" /> Baseline (&lt; 32%)
                  </span>
                </>
              )}
              {activeLayer === 'regression' && (
                <>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-red-600 inline-block" /> ≥ 13 events/7d
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" /> 9.5–12.9 events/7d
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-sky-600 inline-block" /> &lt; 9.5 events/7d
                  </span>
                </>
              )}
              {activeLayer === 'historical' && (
                <>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-slate-900 inline-block" /> ≥ 13 weekly avg
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-slate-500 inline-block" /> 9–12.9 weekly avg
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-slate-400 inline-block" /> &lt; 9 weekly avg
                  </span>
                </>
              )}
            </div>
            <span className="font-mono text-slate-500">Click any marker to inspect district</span>
          </div>
        </div>

        {/* Right District Risk Inspector */}
        {selectedArea && (
          <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
            <div className="space-y-5">
              <div className="flex items-start justify-between gap-3 pb-4 border-b border-slate-200">
                <div>
                  <div className="flex items-center gap-1.5 text-xs font-mono text-slate-500">
                    <MapPin className="w-3.5 h-3.5 text-blue-700 shrink-0" aria-hidden="true" />
                    <span>
                      {selectedArea.state} · {selectedArea.latitude.toFixed(2)}°N,{' '}
                      {selectedArea.longitude.toFixed(2)}°E
                    </span>
                  </div>
                  <h2 className="text-xl font-bold text-slate-900 mt-1">
                    {selectedArea.geographic_name}
                  </h2>
                  {selectedDrill.note && (
                    <p className="text-xs text-blue-700 mt-1">
                      Active filter slice: {selectedDrill.note}
                    </p>
                  )}
                </div>
                <select
                  aria-label="Quick switch inspected district"
                  value={selectedArea.geographic_id}
                  onChange={(e) => onSelectDistrict(e.target.value)}
                  className="text-xs border border-slate-300 rounded-md px-2 py-1.5 bg-white text-slate-900 max-w-[165px]"
                >
                  {[...filteredAreas]
                    .sort((a, b) => a.geographic_name.localeCompare(b.geographic_name))
                    .map((a) => (
                      <option key={a.geographic_id} value={a.geographic_id}>
                        {a.geographic_name}
                      </option>
                    ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-1">
                  <p className="text-xs font-medium text-slate-500">High-Risk Likelihood</p>
                  <p
                    className={`text-3xl font-bold font-mono tabular-nums ${
                      selectedEffectiveProb >= selectedArea.decision_threshold
                        ? 'text-red-700'
                        : selectedEffectiveProb >= selectedArea.decision_threshold - 0.1
                          ? 'text-amber-700'
                          : 'text-slate-900'
                    }`}
                  >
                    {(selectedEffectiveProb * 100).toFixed(1)}%
                  </p>
                  <p className="text-xs text-slate-600">
                    {selectedEffectiveProb >= selectedArea.decision_threshold
                      ? 'High Activity Risk'
                      : selectedEffectiveProb >= selectedArea.decision_threshold - 0.1
                        ? 'Moderate Watchlist'
                        : 'Baseline Activity'}
                  </p>
                </div>

                <div className="space-y-1 pl-4 border-l border-slate-200">
                  <p className="text-xs font-medium text-slate-500">Expected 7-Day Volume</p>
                  <p className="text-3xl font-bold font-mono tabular-nums text-blue-800">
                    {selectedEffectiveCount.toFixed(1)}
                  </p>
                  <p className="text-xs font-mono tabular-nums text-slate-600">
                    Range: {selectedArea.reg_conformal_80_lower.toFixed(1)} –{' '}
                    {selectedArea.reg_conformal_80_upper.toFixed(1)} events
                  </p>
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200 grid grid-cols-3 gap-3 text-xs">
                <div>
                  <p className="text-slate-500">4-Week Avg</p>
                  <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {selectedArea.observed_recent_4w_weekly_avg.toFixed(1)}/wk
                  </p>
                </div>
                <div>
                  <p className="text-slate-500">Top Channel</p>
                  <p className="font-semibold text-slate-900 mt-0.5">
                    {selectedArea.observed_dominant_channel}
                  </p>
                </div>
                <div>
                  <p className="text-slate-500">Median Amount</p>
                  <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    ₹{Math.round(selectedArea.observed_median_amount_inr).toLocaleString('en-IN')}
                  </p>
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200">
                <h3 className="text-xs font-semibold text-slate-800 mb-2">
                  {districtTrendData.length > 0
                    ? `26-Week Observed Activity + Next 7-Day Forecast (${selectedArea.geographic_name})`
                    : `Withdrawal Channel Breakdown (${selectedArea.geographic_name})`}
                </h3>
                <div className="h-44 w-full">
                  {seriesLoading ? (
                    <div
                      className="h-full bg-slate-100 rounded-md animate-pulse"
                      role="status"
                      aria-label="Loading district trend chart"
                    />
                  ) : districtTrendData.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart
                        data={districtTrendData}
                        margin={{ top: 8, right: 8, left: -18, bottom: 0 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                        <XAxis dataKey="label" tick={{ fontSize: 10, fill: '#64748b' }} interval={4} />
                        <YAxis tick={{ fontSize: 10, fill: '#64748b' }} />
                        <Tooltip
                          contentStyle={{
                            fontSize: '11px',
                            borderRadius: '6px',
                            borderColor: '#cbd5e1',
                          }}
                        />
                        <ReferenceLine y={13} stroke="#dc2626" strokeDasharray="3 3" />
                        <Area
                          type="monotone"
                          dataKey="observed"
                          name="Observed Weekly Count"
                          stroke="#334155"
                          fill="#e2e8f0"
                          strokeWidth={1.75}
                        />
                        <Line
                          type="monotone"
                          dataKey="predicted"
                          name="Next 7-Day Forecast"
                          stroke="#1d4ed8"
                          strokeWidth={2}
                          dot={{ r: 5, fill: '#1d4ed8', stroke: '#ffffff', strokeWidth: 1.5 }}
                        />
                      </ComposedChart>
                    </ResponsiveContainer>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={fallbackChannelBars}
                        margin={{ top: 8, right: 8, left: -16, bottom: 0 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                        <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#64748b' }} />
                        <YAxis tick={{ fontSize: 10, fill: '#64748b' }} />
                        <Tooltip
                          contentStyle={{
                            fontSize: '11px',
                            borderRadius: '6px',
                            borderColor: '#cbd5e1',
                          }}
                        />
                        <Bar
                          dataKey="count"
                          name="Historical Events"
                          fill="#1d4ed8"
                          radius={[3, 3, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 text-xs text-slate-600 flex items-center justify-between gap-3">
              <span>
                Most frequent bank in complaints:{' '}
                <strong className="text-slate-900">{selectedArea.top_bank_name}</strong>
              </span>
              <span className="font-mono text-slate-500">
                Rank #{selectedArea.classification_rank}
              </span>
            </div>
          </div>
        )}
      </section>

      {/* Top Ranked Districts Under Active Map Filters */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Top Risk Hotspots ({rankedFilteredAreas.length} districts)
          </h2>
          <span className="text-xs text-slate-500">
            Select any row to highlight and inspect on the map
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-medium">
                <th scope="col" className="py-2.5 px-4">Rank &amp; District</th>
                <th scope="col" className="py-2.5 px-4">State</th>
                <th scope="col" className="py-2.5 px-4 text-right">Risk Likelihood</th>
                <th scope="col" className="py-2.5 px-4 text-right">Expected 7-Day Vol.</th>
                <th scope="col" className="py-2.5 px-4">Dominant Channel &amp; Bank</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {rankedFilteredAreas.slice(0, 10).map(({ area, adjProb, adjCount }, idx) => {
                const isSelected = area.geographic_id === selectedArea?.geographic_id;
                return (
                  <tr
                    key={area.geographic_id}
                    onClick={() => onSelectDistrict(area.geographic_id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 px-4 font-semibold text-slate-900">
                      <span className="font-mono text-slate-500 mr-2">#{idx + 1}</span>
                      {area.geographic_name}
                    </td>
                    <td className="py-2.5 px-4 text-slate-600">{area.state}</td>
                    <td
                      className={`py-2.5 px-4 text-right font-mono tabular-nums font-semibold ${
                        adjProb >= area.decision_threshold
                          ? 'text-red-700'
                          : adjProb >= area.decision_threshold - 0.1
                            ? 'text-amber-700'
                            : 'text-slate-700'
                      }`}
                    >
                      {(adjProb * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-800">
                      {adjCount.toFixed(1)}
                    </td>
                    <td className="py-2.5 px-4 text-slate-700">
                      {area.observed_dominant_channel} · {area.top_bank_name}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
