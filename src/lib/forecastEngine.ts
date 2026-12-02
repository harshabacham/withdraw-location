import verifiedData from '../data/verifiedPredictionData.json';

export type TimeBucket = 'morning' | 'afternoon' | 'evening' | 'night';

export interface PredictOptionsResponse {
  states: string[];
  districtsByState: Record<string, Array<{ id: string; name: string }>>;
  banks: string[];
  channels: string[];
  fraudTypes: string[];
  timeBuckets: Array<{ id: TimeBucket; label: string }>;
}

export interface PredictedLocation {
  rank: number;
  geographicId: string;
  district: string;
  state: string;
  latitude: number;
  longitude: number;
  estimatedProbability: number;
  decisionThreshold: number;
  isHighActivity: boolean;
  activityStatus: 'High Activity' | 'Moderate Watch' | 'Normal Activity';
  expected7dCount: number;
  expectedRange80: [number, number];
  recentWeeklyAvg: number;
  matchStrengthPct: number;
  topBank: string;
  dominantChannel: string;
  medianAmountInr: number;
  reasons: string[];
}

export interface PredictRequestPayload {
  state: string;
  district?: string;
  amountInr: number;
  bankName: string;
  channel: string;
  fraudType?: string;
  timeOfDay: TimeBucket;
  incidentDate?: string;
}

export interface PredictResponse {
  engine?: string;
  inputSummary: {
    state: string;
    district: string;
    amountInr: number;
    bankName: string;
    channel: string;
    fraudType: string;
    timeOfDay: TimeBucket;
    incidentDate: string;
  };
  primaryResult: PredictedLocation;
  topLocations: PredictedLocation[];
  totalEvaluated: number;
}

interface VerifiedArea {
  geographic_id: string;
  geographic_name: string;
  state: string;
  latitude: number;
  longitude: number;
  predicted_probability: number;
  decision_threshold: number;
  predicted_event_count: number;
  observed_recent_4w_weekly_avg: number;
  top_bank_name: string;
  observed_dominant_channel: string;
  observed_median_amount_inr: number;
}

interface VerifiedProfile {
  totalEvents: number;
  bankCounts: Record<string, number>;
  channelCounts: Record<string, number>;
  fraudTypeCounts: Record<string, number>;
  timeCounts: Record<TimeBucket, number>;
  logAmountMean: number;
  logAmountStd: number;
}

interface VerifiedDataset {
  states: string[];
  banks: string[];
  channels: string[];
  fraudTypes: string[];
  globalBankShares: Record<string, number>;
  globalChannelShares: Record<string, number>;
  globalFraudTypeShares: Record<string, number>;
  globalTimeShares: Record<TimeBucket, number>;
  areas: VerifiedArea[];
  profiles: Record<string, VerifiedProfile>;
}

const dataset = verifiedData as unknown as VerifiedDataset;

export function getLocalPredictOptions(): PredictOptionsResponse {
  const districtsByState: Record<string, Array<{ id: string; name: string }>> = {};
  for (const area of dataset.areas) {
    if (!districtsByState[area.state]) districtsByState[area.state] = [];
    districtsByState[area.state].push({ id: area.geographic_id, name: area.geographic_name });
  }
  for (const st of Object.keys(districtsByState)) {
    districtsByState[st].sort((a, b) => a.name.localeCompare(b.name));
  }

  return {
    states: dataset.states,
    districtsByState,
    banks: dataset.banks,
    channels: dataset.channels,
    fraudTypes: dataset.fraudTypes,
    timeBuckets: [
      { id: 'morning', label: 'Morning (6 AM – 12 PM)' },
      { id: 'afternoon', label: 'Afternoon (12 PM – 6 PM)' },
      { id: 'evening', label: 'Evening (6 PM – 12 AM)' },
      { id: 'night', label: 'Night (12 AM – 6 AM)' },
    ],
  };
}

export function computeLocalForecast(input: PredictRequestPayload): PredictResponse {
  const stateValue =
    input.state && input.state !== 'ALL' && dataset.states.includes(input.state)
      ? input.state
      : 'ALL';
  const selectedDistrictId =
    input.district && input.district !== 'AUTO' && input.district !== 'ALL'
      ? input.district
      : null;
  const bankName = input.bankName && input.bankName !== 'ANY' ? input.bankName : 'ANY';
  const channel = input.channel && input.channel !== 'ANY' ? input.channel : 'ANY';
  const fraudType = input.fraudType && input.fraudType !== 'ANY' ? input.fraudType : 'ANY';
  const timeOfDay: TimeBucket = input.timeOfDay || 'evening';
  const rawDate = input.incidentDate || '2026-01-01';
  const rawAmount = Math.min(100_000_000, Math.max(100, Number(input.amountInr) || 45000));

  const parsedDate = new Date(`${rawDate}T12:00:00Z`);
  const dayOfWeek = Number.isNaN(parsedDate.getTime()) ? 4 : parsedDate.getUTCDay();
  const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;

  const scopedAreas =
    stateValue === 'ALL'
      ? dataset.areas
      : dataset.areas.filter((a) => a.state === stateValue);

  const logInputAmount = Math.log1p(rawAmount);
  const conformal80Half = 3.72;
  const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
  const logit = (p: number) =>
    Math.log(clamp(p, 0.005, 0.995) / (1 - clamp(p, 0.005, 0.995)));
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

  const scored = scopedAreas.map((area) => {
    const profile = dataset.profiles[area.geographic_name];
    const total = Math.max(profile?.totalEvents ?? 1, 1);

    let logLift = 0;
    let affinityParts = 0;
    let affinityScoreSum = 0;
    const reasons: string[] = [];

    if (bankName !== 'ANY' && profile) {
      const localShare = (profile.bankCounts[bankName] ?? 0) / total;
      const globalShare = Math.max(dataset.globalBankShares[bankName] ?? 0.05, 0.01);
      const ratio = (localShare + 0.01) / (globalShare + 0.01);
      logLift += clamp(Math.log(ratio) * 0.45, -0.35, 0.45);
      affinityParts += 1;
      affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.35, 0.15, 0.98);
      if (localShare >= globalShare * 0.95) {
        reasons.push(
          `${bankName} accounts for ${(localShare * 100).toFixed(1)}% of recorded withdrawals in ${area.geographic_name}.`
        );
      }
    }

    if (channel !== 'ANY' && profile) {
      const localShare = (profile.channelCounts[channel] ?? 0) / total;
      const globalShare = Math.max(dataset.globalChannelShares[channel] ?? 0.2, 0.02);
      const ratio = (localShare + 0.02) / (globalShare + 0.02);
      logLift += clamp(Math.log(ratio) * 0.42, -0.3, 0.4);
      affinityParts += 1;
      affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.4, 0.15, 0.98);
      if (area.observed_dominant_channel === channel || localShare >= globalShare) {
        reasons.push(
          `${channel} is a frequent cash-out channel here (${(localShare * 100).toFixed(0)}% of local incidents).`
        );
      }
    }

    if (fraudType !== 'ANY' && profile) {
      const localShare = (profile.fraudTypeCounts[fraudType] ?? 0) / total;
      const globalShare = Math.max(dataset.globalFraudTypeShares[fraudType] ?? 0.12, 0.02);
      const ratio = (localShare + 0.015) / (globalShare + 0.015);
      logLift += clamp(Math.log(ratio) * 0.35, -0.25, 0.35);
      affinityParts += 1;
      affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.35, 0.15, 0.98);
      if (localShare >= globalShare) {
        reasons.push(
          `${fraudType} represents ${(localShare * 100).toFixed(1)}% of historical cases in this district.`
        );
      }
    }

    if (profile) {
      const localTimeShare = (profile.timeCounts[timeOfDay] ?? 0) / total;
      const globalTimeShare = Math.max(dataset.globalTimeShares[timeOfDay] ?? 0.25, 0.05);
      const ratio = (localTimeShare + 0.02) / (globalTimeShare + 0.02);
      logLift += clamp(Math.log(ratio) * 0.28, -0.2, 0.25);
      affinityParts += 1;
      affinityScoreSum += clamp(0.5 + (ratio - 1) * 0.45, 0.2, 0.95);
      if (localTimeShare >= globalTimeShare * 1.02) {
        reasons.push(
          `${timeOfDay.charAt(0).toUpperCase() + timeOfDay.slice(1)} timing matches ${(localTimeShare * 100).toFixed(0)}% of local withdrawal activity.`
        );
      }
    }

    const localLogMean = profile?.logAmountMean ?? Math.log1p(area.observed_median_amount_inr);
    const localLogStd = Math.max(profile?.logAmountStd ?? 0.85, 0.45);
    const zDist = Math.abs(logInputAmount - localLogMean) / localLogStd;
    const amountSim = Math.exp(-0.35 * zDist * zDist);
    const highAmountLift = rawAmount >= 100_000 ? 0.12 : rawAmount >= 40_000 ? 0.05 : -0.03;
    const weekendLift = isWeekend ? 0.04 : 0;
    logLift += (amountSim - 0.65) * 0.32 + highAmountLift + weekendLift;
    affinityParts += 1;
    affinityScoreSum += amountSim;

    if (amountSim >= 0.72) {
      reasons.push(
        `Transaction amount aligns closely with the local median (₹${Math.round(area.observed_median_amount_inr).toLocaleString('en-IN')}).`
      );
    }

    if (reasons.length < 3) {
      reasons.push(
        area.predicted_probability >= 0.42
          ? `Sustained high recent volume averaging ${area.observed_recent_4w_weekly_avg.toFixed(1)} withdrawals per week.`
          : `Steady baseline volume averaging ${area.observed_recent_4w_weekly_avg.toFixed(1)} withdrawals per week.`
      );
    }

    const estimatedProbability = Number(
      clamp(
        sigmoid(logit(area.predicted_probability) + clamp(logLift, -0.55, 0.65)),
        0.01,
        0.985
      ).toFixed(4)
    );
    const countMultiplier = clamp(1 + logLift * 0.16, 0.86, 1.18);
    const expected7dCount = Number(
      Math.max(0.5, area.predicted_event_count * countMultiplier).toFixed(1)
    );
    const range80Low = Number(Math.max(0, expected7dCount - conformal80Half).toFixed(1));
    const range80High = Number((expected7dCount + conformal80Half).toFixed(1));

    const rawAffinity = affinityParts > 0 ? affinityScoreSum / affinityParts : 0.6;
    const matchStrengthPct = Math.round(
      clamp((rawAffinity * 0.45 + estimatedProbability * 0.55) * 100, 12, 97)
    );

    const activityStatus: PredictedLocation['activityStatus'] =
      estimatedProbability >= area.decision_threshold
        ? 'High Activity'
        : estimatedProbability >= area.decision_threshold - 0.1
        ? 'Moderate Watch'
        : 'Normal Activity';

    const combinedOrderScore =
      estimatedProbability * 0.62 +
      rawAffinity * 0.23 +
      Math.min(1, expected7dCount / 22) * 0.15;

    return {
      geographicId: area.geographic_id,
      district: area.geographic_name,
      state: area.state,
      latitude: area.latitude,
      longitude: area.longitude,
      estimatedProbability,
      decisionThreshold: area.decision_threshold,
      isHighActivity: estimatedProbability >= area.decision_threshold,
      activityStatus,
      expected7dCount,
      expectedRange80: [range80Low, range80High] as [number, number],
      recentWeeklyAvg: Number(area.observed_recent_4w_weekly_avg.toFixed(1)),
      matchStrengthPct,
      topBank: area.top_bank_name,
      dominantChannel: area.observed_dominant_channel,
      medianAmountInr: Math.round(area.observed_median_amount_inr),
      reasons: reasons.slice(0, 3),
      _orderScore: combinedOrderScore,
    };
  });

  scored.sort((a, b) => b._orderScore - a._orderScore);

  const ranked: PredictedLocation[] = scored.map((item, index) => {
    const { _orderScore: _unused, ...clean } = item;
    return {
      rank: index + 1,
      ...clean,
    };
  });

  let primaryResult = ranked[0];
  let topLocations = ranked.slice(0, 6);

  if (selectedDistrictId) {
    const focused = ranked.find((r) => r.geographicId === selectedDistrictId);
    if (focused) {
      primaryResult = focused;
      const others = ranked.filter((r) => r.geographicId !== selectedDistrictId).slice(0, 5);
      topLocations = [focused, ...others];
    }
  }

  return {
    inputSummary: {
      state: stateValue,
      district: selectedDistrictId ?? 'AUTO',
      amountInr: rawAmount,
      bankName,
      channel,
      fraudType,
      timeOfDay,
      incidentDate: rawDate,
    },
    primaryResult,
    topLocations,
    totalEvaluated: ranked.length,
  };
}
