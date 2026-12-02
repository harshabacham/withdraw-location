import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from 'react';
import { Minus, Plus, RotateCcw } from 'lucide-react';
import indiaGeo from '../data/indiaStatesGeo.json';

export interface MapDistrictPoint {
  id: string;
  name: string;
  state: string;
  latitude: number;
  longitude: number;
  probability: number;
  expected7dCount: number;
  color: string;
  radius: number;
  heatIntensity: number; // 0..1
  heatColor: string;
  rankLabel?: string;
  subtitle?: string;
  filterNote?: string;
  showLabel?: boolean;
}

interface IndiaRiskMapCanvasProps {
  points: MapDistrictPoint[];
  selectedId: string | null;
  onSelectPoint: (id: string) => void;
  showHeatmap?: boolean;
  highlightState?: string; // 'ALL' or state name
  autoFitPoints?: boolean;
  heightClassName?: string;
  ariaLabel?: string;
}

const VIEW_W = 680;
const VIEW_H = 740;
const PAD = 24;

// Aspect-corrected equirectangular projection for India (cos(22 deg) ~ 0.927)
const MIN_LON = 67.5;
const MAX_LON = 97.8;
const MIN_LAT = 6.2;
const MAX_LAT = 37.6;
const COS_MID_LAT = Math.cos((22 * Math.PI) / 180);
const LON_SPAN = (MAX_LON - MIN_LON) * COS_MID_LAT;
const LAT_SPAN = MAX_LAT - MIN_LAT;

const SCALE = Math.min((VIEW_W - PAD * 2) / LON_SPAN, (VIEW_H - PAD * 2) / LAT_SPAN);
const OFFSET_X = (VIEW_W - LON_SPAN * SCALE) / 2;
const OFFSET_Y = (VIEW_H - LAT_SPAN * SCALE) / 2;

function project(lon: number, lat: number): [number, number] {
  const x = OFFSET_X + (lon - MIN_LON) * COS_MID_LAT * SCALE;
  const y = OFFSET_Y + (MAX_LAT - lat) * SCALE;
  return [x, y];
}

function ringToPath(ring: number[][]): string {
  if (ring.length === 0) return '';
  let d = '';
  for (let i = 0; i < ring.length; i += 1) {
    const [x, y] = project(ring[i][0], ring[i][1]);
    d += `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
  }
  return `${d}Z`;
}

function normalizeStateAlias(name: string): string {
  const lower = name.trim().toLowerCase();
  if (lower === 'orissa') return 'odisha';
  if (lower === 'uttaranchal') return 'uttarakhand';
  if (lower === 'nct of delhi') return 'delhi';
  return lower;
}

function stateMatchesFilter(geoStateName: string, filterState: string): boolean {
  if (!filterState || filterState === 'ALL') return false;
  const g = normalizeStateAlias(geoStateName);
  const f = normalizeStateAlias(filterState);
  if (g === f) return true;
  if (f === 'telangana' && g === 'andhra pradesh') return true;
  return false;
}

interface ViewBoxState {
  x: number;
  y: number;
  w: number;
  h: number;
}

const DEFAULT_VB: ViewBoxState = { x: 0, y: 0, w: VIEW_W, h: VIEW_H };

export function IndiaRiskMapCanvas({
  points,
  selectedId,
  onSelectPoint,
  showHeatmap = true,
  highlightState = 'ALL',
  autoFitPoints = false,
  heightClassName = 'h-[520px] lg:h-[600px]',
  ariaLabel = 'Interactive India cash-withdrawal risk map',
}: IndiaRiskMapCanvasProps) {
  const [vb, setVb] = useState<ViewBoxState>(DEFAULT_VB);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef<{ clientX: number; clientY: number; vb: ViewBoxState } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const statePaths = useMemo(() => {
    return indiaGeo.states.map((st) => ({
      name: st.name,
      d: st.rings.map((ring) => ringToPath(ring)).join(' '),
    }));
  }, []);

  const projectedPoints = useMemo(() => {
    return points.map((pt) => {
      const [cx, cy] = project(pt.longitude, pt.latitude);
      return { ...pt, cx, cy };
    });
  }, [points]);

  // Compute zoom target whenever highlightState changes or autoFitPoints triggers
  const fitToPoints = useMemo(() => {
    if (projectedPoints.length === 0) return DEFAULT_VB;
    if (!autoFitPoints && (!highlightState || highlightState === 'ALL')) {
      return DEFAULT_VB;
    }
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of projectedPoints) {
      if (p.cx < minX) minX = p.cx;
      if (p.cx > maxX) maxX = p.cx;
      if (p.cy < minY) minY = p.cy;
      if (p.cy > maxY) maxY = p.cy;
    }
    const spanX = Math.max(150, maxX - minX + 120);
    const spanY = Math.max(165, maxY - minY + 130);
    const aspect = VIEW_W / VIEW_H;
    let w = spanX;
    let h = spanY;
    if (w / h > aspect) {
      h = w / aspect;
    } else {
      w = h * aspect;
    }
    w = Math.min(VIEW_W, Math.max(170, w));
    h = Math.min(VIEW_H, Math.max(185, h));
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const x = Math.max(-40, Math.min(VIEW_W - w + 40, cx - w / 2));
    const y = Math.max(-40, Math.min(VIEW_H - h + 40, cy - h / 2));
    return { x, y, w, h };
  }, [projectedPoints, highlightState, autoFitPoints]);

  useEffect(() => {
    setVb(fitToPoints);
  }, [fitToPoints]);

  const zoomBy = (factor: number) => {
    setVb((prev) => {
      const nextW = Math.min(VIEW_W, Math.max(140, prev.w * factor));
      const nextH = (nextW * VIEW_H) / VIEW_W;
      const cx = prev.x + prev.w / 2;
      const cy = prev.y + prev.h / 2;
      const nextX = Math.max(-50, Math.min(VIEW_W - nextW + 50, cx - nextW / 2));
      const nextY = Math.max(-50, Math.min(VIEW_H - nextH + 50, cy - nextH / 2));
      return { x: nextX, y: nextY, w: nextW, h: nextH };
    });
  };

  const handleResetZoom = () => {
    setVb(DEFAULT_VB);
  };

  const handleMouseDown = (e: ReactMouseEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    setDragging(true);
    dragStartRef.current = { clientX: e.clientX, clientY: e.clientY, vb };
  };

  const handleMouseMove = (e: ReactMouseEvent<SVGSVGElement>) => {
    if (!dragging || !dragStartRef.current || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const { clientX, clientY, vb: startVb } = dragStartRef.current;
    const dx = ((e.clientX - clientX) / rect.width) * startVb.w;
    const dy = ((e.clientY - clientY) / rect.height) * startVb.h;
    const nextX = Math.max(-60, Math.min(VIEW_W - startVb.w + 60, startVb.x - dx));
    const nextY = Math.max(-60, Math.min(VIEW_H - startVb.h + 60, startVb.y - dy));
    setVb({ x: nextX, y: nextY, w: startVb.w, h: startVb.h });
  };

  const handleMouseUpOrLeave = () => {
    setDragging(false);
    dragStartRef.current = null;
  };

  const zoomRatio = VIEW_W / vb.w;
  const invScale = 1 / Math.pow(zoomRatio, 0.55);

  const hoveredPoint = useMemo(
    () => projectedPoints.find((p) => p.id === hoveredId) ?? null,
    [projectedPoints, hoveredId]
  );

  // Graticule grid lines (lat/lon)
  const gridLons = [70, 75, 80, 85, 90, 95];
  const gridLats = [10, 15, 20, 25, 30, 35];

  return (
    <div
      role="region"
      aria-label={ariaLabel}
      className={`relative w-full ${heightClassName} bg-slate-100 select-none overflow-hidden`}
    >
      {/* Interactive Vector GIS SVG */}
      <svg
        ref={svgRef}
        viewBox={`${vb.x.toFixed(1)} ${vb.y.toFixed(1)} ${vb.w.toFixed(1)} ${vb.h.toFixed(1)}`}
        preserveAspectRatio="xMidYMid meet"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUpOrLeave}
        onMouseLeave={() => {
          handleMouseUpOrLeave();
          setHoveredId(null);
        }}
        className={`w-full h-full block ${dragging ? 'cursor-grabbing' : 'cursor-grab'}`}
      >
        <defs>
          <radialGradient id="heat-red" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#dc2626" stopOpacity="0.48" />
            <stop offset="45%" stopColor="#ef4444" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#ef4444" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="heat-amber" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#d97706" stopOpacity="0.42" />
            <stop offset="50%" stopColor="#f59e0b" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#f59e0b" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="heat-blue" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#2563eb" stopOpacity="0.34" />
            <stop offset="50%" stopColor="#3b82f6" stopOpacity="0.14" />
            <stop offset="100%" stopColor="#3b82f6" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Ocean / Canvas Backdrop */}
        <rect x={-120} y={-120} width={VIEW_W + 240} height={VIEW_H + 240} fill="#e8eff6" />

        {/* Subtle Lat/Lon Coordinate Graticule */}
        <g stroke="#cbd5e1" strokeWidth={0.6 * invScale} strokeDasharray="3 4" opacity="0.65">
          {gridLons.map((lon) => {
            const [x] = project(lon, MIN_LAT);
            return <line key={`lon-${lon}`} x1={x} y1={-40} x2={x} y2={VIEW_H + 40} />;
          })}
          {gridLats.map((lat) => {
            const [, y] = project(MIN_LON, lat);
            return <line key={`lat-${lat}`} x1={-40} y1={y} x2={VIEW_W + 40} y2={y} />;
          })}
        </g>

        {/* Accurate India State Polygons */}
        <g>
          {statePaths.map((st) => {
            const isHighlighted = stateMatchesFilter(st.name, highlightState);
            return (
              <path
                key={st.name}
                d={st.d}
                fill={isHighlighted ? '#dbeafe' : '#ffffff'}
                stroke={isHighlighted ? '#2563eb' : '#94a3b8'}
                strokeWidth={(isHighlighted ? 1.4 : 0.85) * invScale}
                strokeLinejoin="round"
              />
            );
          })}
        </g>

        {/* Risk Heatmap Radial Thermal Halos */}
        {showHeatmap && (
          <g pointerEvents="none">
            {projectedPoints.map((pt) => {
              const gradId =
                pt.heatColor === '#dc2626'
                  ? 'url(#heat-red)'
                  : pt.heatColor === '#f59e0b'
                    ? 'url(#heat-amber)'
                    : 'url(#heat-blue)';
              const heatRadius = (24 + pt.heatIntensity * 42) * invScale;
              return (
                <circle
                  key={`heat-${pt.id}`}
                  cx={pt.cx}
                  cy={pt.cy}
                  r={heatRadius}
                  fill={gradId}
                />
              );
            })}
          </g>
        )}

        {/* Interactive District Markers */}
        <g>
          {projectedPoints.map((pt) => {
            const isSelected = pt.id === selectedId;
            const isHovered = pt.id === hoveredId;
            const r = Math.max(4.5, pt.radius * 0.68) * invScale;
            return (
              <g
                key={pt.id}
                role="button"
                tabIndex={0}
                aria-label={`${pt.name}, ${pt.state}: ${(pt.probability * 100).toFixed(
                  1
                )}% high-activity likelihood, ${pt.expected7dCount.toFixed(1)} expected 7-day events`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectPoint(pt.id);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectPoint(pt.id);
                  }
                }}
                onMouseEnter={() => setHoveredId(pt.id)}
                onMouseLeave={() => setHoveredId((prev) => (prev === pt.id ? null : prev))}
                className="cursor-pointer focus:outline-none"
              >
                {isSelected && (
                  <circle
                    cx={pt.cx}
                    cy={pt.cy}
                    r={r + 4.5 * invScale}
                    fill="none"
                    stroke="#0f172a"
                    strokeWidth={1.8 * invScale}
                    strokeDasharray={`${3 * invScale} ${2 * invScale}`}
                  />
                )}
                <circle
                  cx={pt.cx}
                  cy={pt.cy}
                  r={isHovered || isSelected ? r + 1.8 * invScale : r}
                  fill={pt.color}
                  fillOpacity={isSelected || isHovered ? 0.96 : 0.86}
                  stroke={isSelected ? '#0f172a' : '#ffffff'}
                  strokeWidth={(isSelected ? 2.2 : 1.4) * invScale}
                />
                {(pt.showLabel || isSelected || isHovered || zoomRatio >= 1.55) && (
                  <text
                    x={pt.cx}
                    y={pt.cy - r - 4.5 * invScale}
                    textAnchor="middle"
                    fontSize={10.5 * invScale}
                    fontWeight={isSelected ? '700' : '600'}
                    fill="#0f172a"
                    stroke="#ffffff"
                    strokeWidth={2.6 * invScale}
                    paintOrder="stroke"
                    pointerEvents="none"
                  >
                    {pt.name}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      </svg>

      {/* Top-Left Map Zoom & Reset Controls */}
      <div className="absolute top-3 left-3 flex flex-col bg-white border border-slate-300 rounded-md shadow-xs overflow-hidden z-10">
        <button
          type="button"
          onClick={() => zoomBy(0.75)}
          aria-label="Zoom in map"
          title="Zoom in"
          className="p-2 text-slate-700 hover:bg-slate-100 border-b border-slate-200 cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
        <button
          type="button"
          onClick={() => zoomBy(1.33)}
          aria-label="Zoom out map"
          title="Zoom out"
          className="p-2 text-slate-700 hover:bg-slate-100 border-b border-slate-200 cursor-pointer"
        >
          <Minus className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
        <button
          type="button"
          onClick={handleResetZoom}
          aria-label="Reset map zoom to All India"
          title="Reset All-India view"
          className="p-2 text-slate-700 hover:bg-slate-100 cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Top-Right Hover Inspector Tooltip */}
      {hoveredPoint && (
        <div
          role="status"
          className="absolute top-3 right-3 max-w-[260px] bg-white/95 border border-slate-300 rounded-md shadow-sm px-3 py-2.5 text-xs pointer-events-none z-10"
        >
          <div className="font-semibold text-slate-900">
            {hoveredPoint.rankLabel ? `${hoveredPoint.rankLabel} ` : ''}
            {hoveredPoint.name}, <span className="font-normal text-slate-600">{hoveredPoint.state}</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-700 space-y-0.5 tabular-nums">
            <div>Risk Likelihood: {(hoveredPoint.probability * 100).toFixed(1)}%</div>
            <div>Expected 7-Day Vol: {hoveredPoint.expected7dCount.toFixed(1)} events</div>
            {hoveredPoint.subtitle && <div className="text-slate-600">{hoveredPoint.subtitle}</div>}
            {hoveredPoint.filterNote && (
              <div className="text-blue-700 pt-0.5">Filter: {hoveredPoint.filterNote}</div>
            )}
          </div>
        </div>
      )}

      {/* Bottom-Right Subtle Attribution */}
      <div className="absolute bottom-2 right-2.5 px-2 py-0.5 rounded-sm bg-white/85 text-[10px] font-mono text-slate-600 pointer-events-none">
        India Vector GIS · {zoomRatio.toFixed(1)}x · Drag to pan
      </div>
    </div>
  );
}
