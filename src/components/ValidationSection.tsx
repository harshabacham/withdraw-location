import { useState } from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import { DELIVERABLE_CATALOG } from '../data/catalog';
import type { Phase3Bundle } from '../types/sih26184';

interface ValidationSectionProps {
  data: Phase3Bundle;
}

export function ValidationSection({ data }: ValidationSectionProps) {
  const { validation } = data;
  const [phaseFilter, setPhaseFilter] = useState<'All' | 'Phase 1' | 'Phase 2' | 'Phase 3'>('All');

  const filteredDeliverables =
    phaseFilter === 'All'
      ? DELIVERABLE_CATALOG
      : DELIVERABLE_CATALOG.filter((d) => d.phase === phaseFilter);

  return (
    <div className="space-y-6">
      {/* Automated Validation Gate */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-xl font-bold text-slate-900">
              12-Point Automated Anti-Leakage &amp; Schema Validation Gate
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              Executed by `src/preprocessing/validate_processed_data.py` · Verified output from
              `outputs/phase_3/validation/validation_report.json`
            </p>
          </div>
          <p className="text-sm font-mono tabular-nums font-semibold text-emerald-700 whitespace-nowrap shrink-0">
            {validation.passed_count} / {validation.total_checks} CHECKS PASSED
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 font-medium text-slate-500">
                <th className="py-2.5 px-6">#</th>
                <th className="py-2.5 px-4">Assertion Name</th>
                <th className="py-2.5 px-4">Result</th>
                <th className="py-2.5 px-6">Verified Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {validation.checks.map((chk, idx) => (
                <tr key={chk.check} className="hover:bg-slate-50/70 align-top">
                  <td className="py-3 px-6 font-mono tabular-nums text-slate-500">{idx + 1}</td>
                  <td className="py-3 px-4 font-mono font-medium text-slate-900 whitespace-nowrap">{chk.check}</td>
                  <td className="py-3 px-4 whitespace-nowrap">
                    {chk.passed ? (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-700">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        PASS
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-red-700">
                        <XCircle className="w-3.5 h-3.5" />
                        FAIL
                      </span>
                    )}
                  </td>
                  <td className="py-3 px-6 font-mono text-slate-600 break-words">{chk.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Deliverables Catalog */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Completed Repository Deliverables (Phases 1–3)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              All artifacts live under `Cybercrime_Cash_Withdrawal_Forecasting/`
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
            {(['All', 'Phase 1', 'Phase 2', 'Phase 3'] as const).map((ph) => (
              <button
                key={ph}
                type="button"
                onClick={() => setPhaseFilter(ph)}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  phaseFilter === ph
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {ph}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 font-medium text-slate-500">
                <th className="py-2.5 px-6">Phase</th>
                <th className="py-2.5 px-4">Category</th>
                <th className="py-2.5 px-4">Path</th>
                <th className="py-2.5 px-6">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredDeliverables.map((d) => (
                <tr key={d.path} className="hover:bg-slate-50/70 align-top">
                  <td className="py-3 px-6 font-mono font-semibold text-slate-900 whitespace-nowrap">{d.phase}</td>
                  <td className="py-3 px-4 font-medium text-slate-800 whitespace-nowrap">{d.category}</td>
                  <td className="py-3 px-4 font-mono text-blue-800">{d.path}</td>
                  <td className="py-3 px-6 text-slate-600">{d.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
