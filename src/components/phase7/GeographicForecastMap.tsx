import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import L from 'leaflet';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Bell, Flame, RotateCcw } from 'lucide-react';
import verifiedData from '../../data/verifiedPredictionData.json';
import type { AlertDraftInput } from '../../lib/alertsModel';
import type {
  DistrictForecastArea,
  DistrictWeeklySeriesResponse,
  Phase7DashboardBundle,
} from '../../types/phase7';

type MapEngine = 'interactive' | 'folium' | 'plotly';
type MapLayer = 'classification' | 'regression' | 'historical' | 'disagreement';
type TimeFilter = 'ALL' | 'morning' | 'afternoon' | 'evening' | 'night';

interface GeographicForecastMapProps {
  bundle: Phase7DashboardBundle;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
  onDispatchAlert?: (draft: AlertDraftInput) => void;
}

function getMarkerStyle(area: DistrictForecastArea, layer: MapLayer, isSelected: boolean) {
  let fillColor = '#334155';
  let radius = 8;

  if (layer === 'classification') {
    if (area.predicted_class === 1) {
      fillColor = '#dc2626';
      radius = 9 + Math.round(area.predicted_probability * 10);
    } else if (area.cls_near_threshold_flag) {
      fillColor = '#d97706';
      radius = 10;
    } else {
      fillColor = '#2563eb';
      radius = 6 + Math.round(area.predicted_probability * 8);
    }
  } else if (layer === 'regression') {
    radius = Math.max(6, Math.min(20, Math.round(area.predicted_event_count * 1.05)));
    if (area.predicted_event_count >= 13) {
      fillColor = '#dc2626';
    } else if (area.predicted_event_count >= 9.5) {
      fillColor = '#d97706';
    } else {
      fillColor = '#0284c7';
    }
  } else if (layer === 'historical') {
    radius = Math.max(6, Math.min(20, Math.round(area.observed_weekly_avg_events * 0.95)));
    if (area.observed_weekly_avg_events >= 13) {
      fillColor = '#0f172a';
    } else if (area.observed_weekly_avg_events >= 9) {
      fillColor = '#475569';
    } else {
      fillColor = '#94a3b8';
    }
  } else {
    if (area.disagreement_flag) {
      fillColor = '#d97706';
      radius = 12 + Math.min(6, area.abs_rank_difference);
    } else if (area.predicted_class === 1) {
      fillColor = '#dc2626';
      radius = 10;
    } else {
      fillColor = '#94a3b8';
      radius = 6;
    }
  }

  return {
    radius: isSelected ? radius + 3 : radius,
    fillColor,
    color: isSelected ? '#0f172a' : '#ffffff',
    weight: isSelected ? 3 : 1.5,
    opacity: 1,
    fillOpacity: isSelected ? 0.95 : 0.78,
  };
}

export function GeographicForecastMap({
  bundle,
  selectedDistrictId,
  onSelectDistrict,
  onDispatchAlert,
}: GeographicForecastMapProps) {
  const [mapEngine, setMapEngine] = useState<MapEngine>('interactive');
  const [activeLayer, setActiveLayer] = useState<MapLayer>('classification');
  const [stateFilter, setStateFilter] = useState<string>('ALL');
  const [fraudFilter, setFraudFilter] = useState<string>('ALL');
  const [channelFilter, setChannelFilter] = useState<string>('ALL');
  const [timeFilter, setTimeFilter] = useState<TimeFilter>('ALL');
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true);
  const [districtSeries, setDistrictSeries] = useState<DistrictWeeklySeriesResponse | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const heatmapLayerRef = useRef<L.LayerGroup | null>(null);
  const engineRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const layerRefs = useRef<Array<HTMLButtonElement | null>>([]);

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

  const filteredAreas = useMemo(() => {
    if (stateFilter === 'ALL') return bundle.areas;
    return bundle.areas.filter((a) => a.state === stateFilter);
  }, [bundle.areas, stateFilter]);

  const selectedArea = useMemo(() => {
    return (
      bundle.areas.find((a) => a.geographic_id === selectedDistrictId) ??
      bundle.areas[0]
    );
  }, [bundle.areas, selectedDistrictId]);

  // Fetch 104-week historical series for the selected district
  useEffect(() => {
    if (!selectedArea) return;
    let cancelled = false;
    async function loadSeries() {
      try {
        setSeriesLoading(true);
        const res = await fetch(`/api/districts/${selectedArea.geographic_id}/series`);
        if (!res.ok) return;
        const json = (await res.json()) as DistrictWeeklySeriesResponse;
        if (!cancelled) {
          setDistrictSeries(json);
        }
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

  // Initialize Leaflet map when in interactive mode
  useEffect(() => {
    if (mapEngine !== 'interactive' || !mapContainerRef.current) return;

    if (!mapInstanceRef.current) {
      const map = L.map(mapContainerRef.current, {
        center: [22.4, 79.2],
        zoom: 5,
        minZoom: 4,
        maxZoom: 12,
        scrollWheelZoom: true,
      });

      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors · District Centroids Only',
        maxZoom: 18,
      }).addTo(map);

      heatmapLayerRef.current = L.layerGroup().addTo(map);
      markersLayerRef.current = L.layerGroup().addTo(map);
      mapInstanceRef.current = map;
    }

    return () => {
      if (mapEngine !== 'interactive' && mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
        markersLayerRef.current = null;
        heatmapLayerRef.current = null;
      }
    };
  }, [mapEngine]);

  // Cleanup Leaflet on unmount
  useEffect(() => {
    return () => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
        markersLayerRef.current = null;
        heatmapLayerRef.current = null;
      }
    };
  }, []);

  // Compute drill-down intensity multiplier per district from verified CSV profiles
  const districtDrilldownIntensity = useMemo(() => {
    const profiles = verifiedData.profiles as Record<
      string,
      {
        totalEvents: number;
        channelCounts: Record<string, number>;
        fraudTypeCounts: Record<string, number>;
        timeCounts: Record<string, number>;
      }
    >;
    const map = new Map<string, { multiplier: number; note: string }>();
    for (const area of bundle.areas) {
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
  }, [bundle.areas, fraudFilter, channelFilter, timeFilter]);

  // Re-render heatmap halos + circle markers whenever layer, drill-down filters, or selection change
  useEffect(() => {
    const map = mapInstanceRef.current;
    const layerGroup = markersLayerRef.current;
    const heatGroup = heatmapLayerRef.current;
    if (!map || !layerGroup || mapEngine !== 'interactive') return;

    layerGroup.clearLayers();
    heatGroup?.clearLayers();

    for (const area of filteredAreas) {
      const isSelected = area.geographic_id === selectedArea?.geographic_id;
      const drill = districtDrilldownIntensity.get(area.geographic_id) ?? { multiplier: 1, note: '' };
      const style = getMarkerStyle(area, activeLayer, isSelected);
      const scaledRadius = Math.max(
        5,
        Math.min(24, Math.round(style.radius * Math.pow(drill.multiplier, 0.45)))
      );

      if (showHeatmap && heatGroup) {
        const intensity = Math.min(
          1,
          Math.max(0.15, (area.predicted_probability * 0.65 + area.predicted_event_count / 28 * 0.35) * drill.multiplier)
        );
        const heatColor =
          intensity >= 0.58 ? '#dc2626' : intensity >= 0.38 ? '#f59e0b' : '#3b82f6';
        // Outer soft thermal halo
        L.circle([area.latitude, area.longitude], {
          radius: 58000 + intensity * 65000,
          stroke: false,
          fillColor: heatColor,
          fillOpacity: 0.1 + intensity * 0.12,
          interactive: false,
        }).addTo(heatGroup);
        // Inner hot core halo
        L.circle([area.latitude, area.longitude], {
          radius: 26000 + intensity * 28000,
          stroke: false,
          fillColor: heatColor,
          fillOpacity: 0.14 + intensity * 0.14,
          interactive: false,
        }).addTo(heatGroup);
      }

      const marker = L.circleMarker([area.latitude, area.longitude], {
        ...style,
        radius: scaledRadius,
      });

      const tooltipEl = document.createElement('div');
      const titleEl = document.createElement('div');
      titleEl.style.fontWeight = '600';
      titleEl.style.color = '#0f172a';
      titleEl.style.marginBottom = '2px';
      titleEl.textContent = `${area.geographic_name}, ${area.state}`;
      tooltipEl.appendChild(titleEl);

      const metaEl = document.createElement('div');
      metaEl.style.fontFamily = 'IBM Plex Mono, monospace';
      metaEl.style.fontSize = '11px';
      metaEl.style.color = '#334155';

      const line1 = document.createElement('div');
      line1.textContent = `Cls #${area.classification_rank} · P=${(area.predicted_probability * 100).toFixed(1)}% (${area.predicted_class === 1 ? 'High' : 'Baseline'})`;
      const line2 = document.createElement('div');
      line2.textContent = `Reg #${area.regression_rank} · Pred ${area.predicted_event_count.toFixed(1)} [${area.reg_conformal_80_lower.toFixed(1)}–${area.reg_conformal_80_upper.toFixed(1)}]`;
      const line3 = document.createElement('div');
      line3.textContent = `Obs 4w Avg: ${area.observed_recent_4w_weekly_avg.toFixed(1)} · Last 7d: ${area.observed_last_7d_display}`;

      metaEl.append(line1, line2, line3);
      if (drill.note) {
        const line4 = document.createElement('div');
        line4.style.color = '#1d4ed8';
        line4.style.marginTop = '2px';
        line4.textContent = `Filter slice: ${drill.note}`;
        metaEl.append(line4);
      }
      tooltipEl.appendChild(metaEl);

      marker.bindTooltip(tooltipEl, {
        direction: 'top',
        offset: [0, -8],
      });

      marker.on('click', () => {
        onSelectDistrict(area.geographic_id);
      });

      marker.addTo(layerGroup);
    }
  }, [
    filteredAreas,
    activeLayer,
    selectedArea?.geographic_id,
    mapEngine,
    showHeatmap,
    districtDrilldownIntensity,
    onSelectDistrict,
  ]);

  // Fit bounds when state filter changes
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || mapEngine !== 'interactive') return;
    if (stateFilter === 'ALL') {
      map.setView([22.4, 79.2], 5, { animate: true });
    } else if (filteredAreas.length > 0) {
      const bounds = L.latLngBounds(filteredAreas.map((a) => [a.latitude, a.longitude] as [number, number]));
      map.fitBounds(bounds.pad(0.45), { maxZoom: 8, animate: true });
    }
  }, [stateFilter, filteredAreas, mapEngine]);

  const handleResetView = () => {
    setStateFilter('ALL');
    setFraudFilter('ALL');
    setChannelFilter('ALL');
    setTimeFilter('ALL');
    setShowHeatmap(true);
    mapInstanceRef.current?.setView([22.4, 79.2], 5, { animate: true });
  };

  // Build recent 26-week observed + 1 prospective week chart for selected district
  const districtTrendData = useMemo(() => {
    if (!districtSeries) return [];
    const recentObserved = districtSeries.weeklyObserved.slice(-26).map((pt) => ({
      label: pt.weekStart.slice(5),
      observed: pt.observedEvents,
      predicted: null as number | null,
      ci80Range: null as [number, number] | null,
    }));
    const pf = districtSeries.prospectiveForecast;
    recentObserved.push({
      label: 'Jan 1–7*',
      observed: null as unknown as number,
      predicted: Number(pf.predictedCount.toFixed(2)),
      ci80Range: [Number(pf.conformal80Lower.toFixed(2)), Number(pf.conformal80Upper.toFixed(2))],
    });
    return recentObserved;
  }, [districtSeries]);

  return (
    <div className="space-y-6">
      {/* Map Controls Toolbar */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">
              National Cash-Withdrawal Hotspot Map
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any district to inspect its high-activity likelihood, expected 7-day volume, and 26-week trend
            </p>
          </div>

          {/* Engine Selector */}
          <div
            role="group"
            aria-label="Map view engine"
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-md self-start shrink-0"
          >
            {(
              [
                { id: 'interactive', label: 'Interactive Map' },
                { id: 'folium', label: 'Layer View' },
                { id: 'plotly', label: 'Density View' },
              ] as const
            ).map((opt, idx, arr) => (
              <button
                key={opt.id}
                ref={(el) => {
                  engineRefs.current[idx] = el;
                }}
                type="button"
                aria-pressed={mapEngine === opt.id}
                onClick={() => setMapEngine(opt.id)}
                onKeyDown={(e) =>
                  handleGroupKeyDown(e, idx, engineRefs.current, (next) =>
                    setMapEngine(arr[next].id)
                  )
                }
                className={`px-3 py-1.5 text-xs font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  mapEngine === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {mapEngine === 'interactive' && (
          <div className="pt-3 border-t border-slate-200 flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div
              role="group"
              aria-label="Map forecast data layer"
              className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md"
            >
              {(
                [
                  { id: 'classification', label: 'Classification P(High)' },
                  { id: 'regression', label: 'Regression Count' },
                  { id: 'historical', label: 'Observed Baseline' },
                  { id: 'disagreement', label: 'Model Disagreements' },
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

            <div className="flex flex-wrap items-center gap-2.5">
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
                <span>Risk Heatmap {showHeatmap ? 'On' : 'Off'}</span>
              </button>

              <button
                type="button"
                onClick={handleResetView}
                aria-label="Reset map zoom and all drill-down filters"
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Reset</span>
              </button>
            </div>
          </div>
        )}

        {mapEngine === 'interactive' && (
          <div className="pt-3 border-t border-slate-200 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="space-y-1">
              <label htmlFor="map-state-filter" className="block font-medium text-slate-600">
                Location (State)
              </label>
              <select
                id="map-state-filter"
                value={stateFilter}
                onChange={(e) => setStateFilter(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-1.5 bg-white text-slate-900"
              >
                <option value="ALL">All 10 States (40 Districts)</option>
                {bundle.states.map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label htmlFor="map-fraud-filter" className="block font-medium text-slate-600">
                Crime Category
              </label>
              <select
                id="map-fraud-filter"
                value={fraudFilter}
                onChange={(e) => setFraudFilter(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-1.5 bg-white text-slate-900"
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
              <label htmlFor="map-channel-filter" className="block font-medium text-slate-600">
                Withdrawal Channel
              </label>
              <select
                id="map-channel-filter"
                value={channelFilter}
                onChange={(e) => setChannelFilter(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-1.5 bg-white text-slate-900"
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
              <label htmlFor="map-time-filter" className="block font-medium text-slate-600">
                Time Window
              </label>
              <select
                id="map-time-filter"
                value={timeFilter}
                onChange={(e) => setTimeFilter(e.target.value as TimeFilter)}
                className="w-full text-xs border border-slate-300 rounded-md px-2.5 py-1.5 bg-white text-slate-900"
              >
                <option value="ALL">All Day (24h)</option>
                <option value="morning">Morning (6 AM – 12 PM)</option>
                <option value="afternoon">Afternoon (12 PM – 6 PM)</option>
                <option value="evening">Evening (6 PM – 12 AM)</option>
                <option value="night">Night (12 AM – 6 AM)</option>
              </select>
            </div>
          </div>
        )}
      </section>

      {/* Main Spatial Canvas + Inspector */}
      {mapEngine === 'interactive' ? (
        <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
          {/* Leaflet Map Container */}
          <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
            <div
              ref={mapContainerRef}
              role="region"
              aria-label={`Interactive national map showing ${filteredAreas.length} districts for the ${activeLayer} layer`}
              className="w-full h-[540px] lg:h-[620px] z-10"
            />
            <div className="px-5 py-3 border-t border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
              <div className="flex flex-wrap items-center gap-4">
                {activeLayer === 'classification' && (
                  <>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-red-600 inline-block" /> High Activity (P ≥ 0.42)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" /> Borderline (±0.10)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-blue-600 inline-block" /> Baseline Activity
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
                      <span className="w-2.5 h-2.5 rounded-full bg-slate-900 inline-block" /> ≥ 13 weekly avg (Observed)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-slate-500 inline-block" /> 9–12.9 weekly avg
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-slate-400 inline-block" /> &lt; 9 weekly avg
                    </span>
                  </>
                )}
                {activeLayer === 'disagreement' && (
                  <>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" /> Flagged Disagreement (7)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-red-600 inline-block" /> High-Activity Consensus
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-slate-400 inline-block" /> Low/Moderate Consensus
                    </span>
                  </>
                )}
              </div>
              <span className="font-mono text-slate-500">Radius ∝ Magnitude · OpenStreetMap</span>
            </div>
          </div>

          {/* Right District Intelligence Inspector */}
          {selectedArea && (
            <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
              <div className="space-y-5">
                {/* Header & Selector */}
                <div className="flex items-start justify-between gap-3 pb-4 border-b border-slate-200">
                  <div>
                    <div className="text-xs font-mono text-slate-500">
                      {selectedArea.geographic_id} · {selectedArea.state} · {selectedArea.latitude.toFixed(3)}°N, {selectedArea.longitude.toFixed(3)}°E
                    </div>
                    <h2 className="text-xl font-bold text-slate-900 mt-0.5">
                      {selectedArea.geographic_name}
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Precision: {selectedArea.coordinate_precision_level.replace(/_/g, ' ')}
                    </p>
                  </div>
                  <select
                    aria-label="Quick switch inspected district"
                    value={selectedArea.geographic_id}
                    onChange={(e) => onSelectDistrict(e.target.value)}
                    className="text-xs border border-slate-300 rounded-md px-2 py-1.5 bg-white text-slate-900 max-w-[165px]"
                  >
                    {[...bundle.areas]
                      .sort((a, b) => a.geographic_name.localeCompare(b.geographic_name))
                      .map((a) => (
                        <option key={a.geographic_id} value={a.geographic_id}>
                          {a.geographic_name}
                        </option>
                      ))}
                  </select>
                </div>

                {/* Prospective Forecast Outputs (Strictly Separate) */}
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-1">
                    <p className="text-xs font-medium text-slate-500">
                      Classification Forecast (Rank #{selectedArea.classification_rank})
                    </p>
                    <p
                      className={`text-2xl font-bold font-mono tabular-nums ${
                        selectedArea.predicted_class === 1 ? 'text-red-700' : 'text-slate-900'
                      }`}
                    >
                      {(selectedArea.predicted_probability * 100).toFixed(1)}%
                    </p>
                    <p className="text-xs text-slate-600">
                      {selectedArea.predicted_class === 1 ? 'High Activity (≥13)' : 'Baseline (<13)'} · Band {selectedArea.cls_prob_calibration_band}
                    </p>
                    <p className="text-xs font-mono tabular-nums text-slate-500">
                      Val Rate {(selectedArea.cls_band_val_empirical_rate * 100).toFixed(1)}% [Wilson {(selectedArea.cls_band_wilson_95_lower * 100).toFixed(0)}–{(selectedArea.cls_band_wilson_95_upper * 100).toFixed(0)}%]
                    </p>
                  </div>

                  <div className="space-y-1 pl-4 border-l border-slate-200">
                    <p className="text-xs font-medium text-slate-500">
                      Regression Forecast (Rank #{selectedArea.regression_rank})
                    </p>
                    <p className="text-2xl font-bold font-mono tabular-nums text-blue-800">
                      {selectedArea.predicted_event_count.toFixed(2)}
                    </p>
                    <p className="text-xs font-mono tabular-nums text-slate-600">
                      80% CI: [{selectedArea.reg_conformal_80_lower.toFixed(1)}, {selectedArea.reg_conformal_80_upper.toFixed(1)}]
                    </p>
                    <p className="text-xs font-mono tabular-nums text-slate-500">
                      90% CI: [{selectedArea.reg_conformal_90_lower.toFixed(1)}, {selectedArea.reg_conformal_90_upper.toFixed(1)}]
                    </p>
                  </div>
                </div>

                {/* Agreement / Interpretation Note */}
                <div className="pt-3 border-t border-slate-200 text-xs space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800">Model Agreement Assessment</span>
                    <span
                      className={`font-medium ${
                        selectedArea.disagreement_flag ? 'text-amber-700' : 'text-emerald-700'
                      }`}
                    >
                      {selectedArea.agreement_category}
                    </span>
                  </div>
                  <p className="text-slate-600 leading-relaxed">{selectedArea.interpretation_note}</p>
                </div>

                {/* Observed Historical Baseline vs Prospective */}
                <div className="pt-3 border-t border-slate-200 grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <p className="text-slate-500">Obs Weekly Avg</p>
                    <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                      {selectedArea.observed_weekly_avg_events.toFixed(2)}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Obs Recent 4w Avg</p>
                    <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                      {selectedArea.observed_recent_4w_weekly_avg.toFixed(2)}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Obs Last 7d</p>
                    <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                      {selectedArea.observed_last_7d_display}
                      {selectedArea.small_count_flag_last_7d ? ' (Suppressed)' : ''}
                    </p>
                  </div>
                </div>

                {/* 26-Week Observed + Prospective Chart */}
                <div className="pt-3 border-t border-slate-200">
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="text-xs font-semibold text-slate-800">
                      Recent 26-Week Observed Trajectory + Jan 1–7 Forecast
                    </h3>
                    <span className="text-xs font-mono text-slate-500">
                      Δ vs 4w: {selectedArea.forecast_minus_recent_4w_avg >= 0 ? '+' : ''}
                      {selectedArea.forecast_minus_recent_4w_avg.toFixed(1)}
                    </span>
                  </div>
                  <div
                    className="h-44 w-full"
                    role="img"
                    aria-label={`26-week observed weekly withdrawal trend and prospective forecast of ${selectedArea.predicted_event_count.toFixed(1)} events for ${selectedArea.geographic_name}`}
                  >
                    {seriesLoading ? (
                      <div className="h-full bg-slate-100 rounded-md animate-pulse" role="status" aria-label="Loading district trend chart" />
                    ) : (
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={districtTrendData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                          <XAxis dataKey="label" tick={{ fontSize: 10, fill: '#64748b' }} interval={4} />
                          <YAxis tick={{ fontSize: 10, fill: '#64748b' }} />
                          <Tooltip
                            contentStyle={{ fontSize: '11px', borderRadius: '6px', borderColor: '#cbd5e1' }}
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
                            name="Prospective Forecast"
                            stroke="#1d4ed8"
                            strokeWidth={2}
                            dot={{ r: 5, fill: '#1d4ed8', stroke: '#ffffff', strokeWidth: 1.5 }}
                          />
                        </ComposedChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>
              </div>

              {/* Financial Metadata Footer + Quick Alert Action */}
              <div className="pt-3 border-t border-slate-200 text-xs text-slate-600 flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div>
                    Top Bank (Observed): <strong className="text-slate-800">{selectedArea.top_bank_name}</strong> ({(selectedArea.observed_top_bank_share * 100).toFixed(1)}%)
                  </div>
                  <div className="font-mono tabular-nums">
                    Median ₹{Math.round(selectedArea.observed_median_amount_inr).toLocaleString('en-IN')} · {selectedArea.observed_dominant_channel}
                  </div>
                </div>

                {onDispatchAlert && (
                  <button
                    type="button"
                    onClick={() =>
                      onDispatchAlert({
                        geographicId: selectedArea.geographic_id,
                        district: selectedArea.geographic_name,
                        state: selectedArea.state,
                        probability: selectedArea.predicted_probability,
                        expected7dCount: selectedArea.predicted_event_count,
                        bankName: selectedArea.top_bank_name,
                        channel:
                          channelFilter !== 'ALL'
                            ? channelFilter
                            : selectedArea.observed_dominant_channel,
                        fraudType:
                          fraudFilter !== 'ALL' ? fraudFilter : 'UPI / QR Fraud',
                        amountInr: Math.round(selectedArea.observed_median_amount_inr),
                      })
                    }
                    className="px-3 py-1.5 text-xs font-semibold text-white bg-red-700 hover:bg-red-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Bell className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Trigger LEA Alert</span>
                  </button>
                )}
              </div>
            </div>
          )}
        </section>
      ) : (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-200 bg-slate-50 flex items-center justify-between text-xs text-slate-600">
            <span>
              {mapEngine === 'folium' ? 'Multi-Layer District Map' : 'Interactive Density Map'}
            </span>
            <a
              href={`/api/assets/map/${mapEngine}`}
              target="_blank"
              rel="noreferrer"
              className="text-blue-700 font-medium hover:underline whitespace-nowrap"
            >
              Open Fullscreen
            </a>
          </div>
          <iframe
            title="Interactive forecast map"
            src={`/api/assets/map/${mapEngine}`}
            className="w-full h-[640px] border-0"
          />
        </section>
      )}
    </div>
  );
}
