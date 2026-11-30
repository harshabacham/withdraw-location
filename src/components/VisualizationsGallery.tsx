import { useMemo, useState } from 'react';
import { Maximize2, Search, X } from 'lucide-react';
import { PHASE3_CHARTS, type ChartCategory, type ChartItem } from '../data/catalog';

const CATEGORIES: Array<'All' | ChartCategory> = [
  'All',
  'Univariate',
  'Bivariate',
  'Temporal',
  'Geographic',
  'Features & Targets',
];

export function VisualizationsGallery() {
  const [selectedCategory, setSelectedCategory] = useState<'All' | ChartCategory>('All');
  const [query, setQuery] = useState('');
  const [activeChart, setActiveChart] = useState<ChartItem | null>(null);
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});

  const filteredCharts = useMemo(() => {
    const q = query.trim().toLowerCase();
    return PHASE3_CHARTS.filter((c) => {
      const catMatch = selectedCategory === 'All' || c.category === selectedCategory;
      const textMatch =
        !q ||
        c.title.toLowerCase().includes(q) ||
        c.summary.toLowerCase().includes(q) ||
        c.verifiedFinding.toLowerCase().includes(q);
      return catMatch && textMatch;
    });
  }, [selectedCategory, query]);

  return (
    <div className="space-y-6">
      {/* Header & Interactive Filters */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">
              Phase 3 Exploratory Data Analysis Visualizations
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              13 verified Matplotlib/Seaborn figures generated directly from cleaned Phase 3 outputs · Click any figure
              to inspect full resolution
            </p>
          </div>
          <div className="relative w-full md:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter charts by topic or metric..."
              aria-label="Filter EDA visualizations"
              className="w-full pl-9 pr-3 py-2 text-sm bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:bg-white"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-100 rounded-lg w-fit">
          {CATEGORIES.map((cat) => {
            const active = selectedCategory === cat;
            return (
              <button
                key={cat}
                type="button"
                onClick={() => setSelectedCategory(cat)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {cat}
              </button>
            );
          })}
        </div>
      </div>

      {/* Empty Search State */}
      {filteredCharts.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center space-y-3">
          <p className="text-sm font-medium text-slate-800">
            No visualizations match "{query}".
          </p>
          <button
            type="button"
            onClick={() => {
              setQuery('');
              setSelectedCategory('All');
            }}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md cursor-pointer"
          >
            Reset Filters
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
          {filteredCharts.map((chart) => {
            const imgSrc = `/sih26184/charts/${chart.filename}`;
            const hasFailed = failedImages[chart.id];
            return (
              <article
                key={chart.id}
                className="bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col"
              >
                <div className="px-5 py-4 border-b border-slate-200 flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs text-slate-500 font-mono tabular-nums">
                      Figure {chart.id} · {chart.category}
                    </p>
                    <h2 className="text-sm font-semibold text-slate-900 mt-0.5">{chart.title}</h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveChart(chart)}
                    aria-label={`Expand ${chart.title}`}
                    className="p-2 text-slate-500 hover:text-slate-900 hover:bg-slate-100 rounded-md transition-colors shrink-0 cursor-pointer"
                  >
                    <Maximize2 className="w-4 h-4" />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => setActiveChart(chart)}
                  className="bg-slate-50 p-3 flex items-center justify-center min-h-[260px] cursor-pointer group text-left"
                >
                  {hasFailed ? (
                    <div className="text-center p-6 text-xs text-slate-500">
                      Chart image unavailable ({chart.filename})
                    </div>
                  ) : (
                    <img
                      src={imgSrc}
                      alt={chart.title}
                      referrerPolicy="no-referrer"
                      loading="lazy"
                      onError={() => setFailedImages((prev) => ({ ...prev, [chart.id]: true }))}
                      className="w-full h-auto max-h-[340px] object-contain transition-transform duration-200 group-hover:scale-[1.01]"
                    />
                  )}
                </button>

                <div className="px-5 py-4 border-t border-slate-100 space-y-1.5 text-xs">
                  <p className="text-slate-600">{chart.summary}</p>
                  <p className="text-slate-900 font-medium">
                    Verified takeaway: <span className="font-normal text-slate-700">{chart.verifiedFinding}</span>
                  </p>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Lightbox Modal */}
      {activeChart && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={activeChart.title}
          className="fixed inset-0 z-50 bg-slate-950/80 flex items-center justify-center p-4 md:p-8"
          onClick={() => setActiveChart(null)}
        >
          <div
            className="bg-white border border-slate-200 rounded-lg max-w-6xl w-full max-h-[92vh] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
              <div>
                <p className="text-xs text-slate-500 font-mono">
                  Figure {activeChart.id} · {activeChart.category} · {activeChart.filename}
                </p>
                <h3 className="text-base font-semibold text-slate-900 mt-0.5">{activeChart.title}</h3>
              </div>
              <button
                type="button"
                onClick={() => setActiveChart(null)}
                aria-label="Close figure preview"
                className="p-2 text-slate-500 hover:text-slate-900 hover:bg-slate-100 rounded-md cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-4 bg-slate-50 overflow-auto flex-1 flex items-center justify-center">
              <img
                src={`/sih26184/charts/${activeChart.filename}`}
                alt={activeChart.title}
                referrerPolicy="no-referrer"
                className="max-w-full max-h-[70vh] object-contain"
              />
            </div>
            <div className="px-6 py-3.5 border-t border-slate-200 text-xs text-slate-700">
              <span className="font-semibold text-slate-900">Verified takeaway: </span>
              {activeChart.verifiedFinding}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
