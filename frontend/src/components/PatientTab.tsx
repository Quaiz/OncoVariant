import { useState } from "react";
import { Upload, ShieldAlert, Sliders, Printer, GitCompare, X, Dna } from "lucide-react";
import { BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { GeneCell, PhenotypeBadges } from "./TelemetryWidgets";
import { exportPatientClinicalReport } from "../utils/clinicalReportExport";

interface PatientTabProps {
  vcfList: string[];
  selectedPatientVcf: string;
  setSelectedPatientVcf: (v: string) => void;
  uploadedPatientVcf: File | null;
  setUploadedPatientVcf: (f: File | null) => void;
  pathogenicityThreshold: number;
  setPathogenicityThreshold: (n: number) => void;
  patientLoading: boolean;
  handlePatientAnalysis: () => void;
  patientResult: any;
  selectedXaiVariant: any;
  setSelectedXaiVariant: (v: any) => void;
}

const PATIENT_LABELS: Record<string, string> = {
  "patient_01_high_risk_hboc.vcf": "BN 01 — Ung thư Vú/Buồng trứng di truyền (BRCA1/BRCA2 • High Risk)",
  "patient_02_li_fraumeni_tp53.vcf": "BN 02 — Hội chứng Li-Fraumeni & Đại trực tràng (TP53/APC/PTEN • High Risk)",
  "patient_03_vus_novel_ai_showcase.vcf": "BN 03 — Vùng xám VUS & Biến thể mới (Demo AI NT-v2-50M + Ngưỡng nhạy)",
  "patient_04_healthy_benign_control.vcf": "BN 04 — Ca đối chứng Khỏe mạnh (Chỉ biến thể lành tính • Low Risk)",
  "patient_05_multi_system_clinvar.vcf": "BN 05 — Đa hệ gen: Ung thư (KRAS/EGFR) + Bệnh di truyền (HBB/CFTR)",
};

export function PatientTab({
  vcfList,
  selectedPatientVcf,
  setSelectedPatientVcf,
  uploadedPatientVcf,
  setUploadedPatientVcf,
  pathogenicityThreshold,
  setPathogenicityThreshold,
  patientLoading,
  handlePatientAnalysis,
  patientResult,
  selectedXaiVariant,
  setSelectedXaiVariant,
}: PatientTabProps) {
  const [pinnedPatient, setPinnedPatient] = useState<{
    label: string;
    threshold: number;
    result: any;
  } | null>(null);
  const [activeKmerIdx, setActiveKmerIdx] = useState<number | null>(null);

  const patientVcfs = vcfList.filter((name) => !name.startsWith("father_") && !name.startsWith("mother_"));
  const displayVcfs = patientVcfs.length > 0 ? patientVcfs : vcfList;

  const currentProfileLabel = uploadedPatientVcf
    ? uploadedPatientVcf.name
    : PATIENT_LABELS[selectedPatientVcf] || selectedPatientVcf || "Patient VCF";

  const driverVariants = patientResult ? patientResult.variants.filter((v: any) => v.is_driver) : [];
  const otherVariants = patientResult ? patientResult.variants.filter((v: any) => !v.is_driver) : [];
  const getPeakAiRisk = (res: any) =>
    res?.variants?.length > 0 ? Math.max(...res.variants.map((v: any) => v.pathogenicity_prob ?? 0)) : 0;
  const maxAiRisk = getPeakAiRisk(patientResult);

  // Active k-mer for interactive DNA Sequence Track inspector (defaults to center MUT block)
  const xaiBins: any[] = selectedXaiVariant?.xai_profile || [];
  const centerIdx = xaiBins.findIndex((b: any) => b.is_center);
  const inspectedIdx =
    activeKmerIdx !== null && activeKmerIdx < xaiBins.length
      ? activeKmerIdx
      : centerIdx >= 0
        ? centerIdx
        : 0;
  const inspectedBin = xaiBins[inspectedIdx];

  const renderVariantTable = (variants: any[], isDriverTable: boolean) => (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs font-mono-hud border-collapse">
        <thead>
          <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/60">
            <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">GENE</th>
            <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">CHROM:POS</th>
            <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">MUTATION</th>
            <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap min-w-[165px]">AI_PATHOGENICITY</th>
            <th
              className="px-4 py-3 font-bold tracking-wider whitespace-nowrap text-right"
              title="Evolutionary Log-Likelihood Ratio from NT-v2-50M (negative = evolutionarily deleterious)"
            >
              EVO_LLR
            </th>
            <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">CLASSIFICATION</th>
            <th className="px-4 py-3 font-bold tracking-wider min-w-[300px]">
              {isDriverTable ? "CLINICAL ANNOTATION" : "PATHOLOGY LINK"}
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800/40">
          {variants.map((v: any, idx: number) => (
            <tr
              key={idx}
              onClick={() => {
                if (v.xai_profile?.length) {
                  setSelectedXaiVariant(v);
                  setActiveKmerIdx(null);
                }
              }}
              className={`hover:bg-[#121820]/70 transition-colors ${v.xai_profile?.length ? "cursor-pointer" : ""} ${
                selectedXaiVariant?.pos === v.pos && selectedXaiVariant?.chrom === v.chrom ? "bg-[#9eff00]/5" : ""
              }`}
            >
              <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                <GeneCell gene={v.gene} aliases={v.gene_aliases} isSky={!isDriverTable} />
              </td>
              <td className="px-4 py-3.5 align-middle text-slate-400 whitespace-nowrap font-mono">{`${v.chrom}:${v.pos}`}</td>
              <td className="px-4 py-3.5 align-middle text-white whitespace-nowrap font-bold">{v.mutation}</td>
              <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                {v.pathogenicity_prob !== undefined && v.pathogenicity_prob !== null ? (
                  <div className="flex items-center space-x-2.5 min-w-[145px]">
                    <div className="flex-1 bg-slate-800 rounded-full h-2 overflow-hidden border border-slate-700/50">
                      <div
                        className={`h-full transition-all duration-300 ${
                          v.pathogenicity_prob >= pathogenicityThreshold
                            ? "bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.6)]"
                            : v.pathogenicity_prob >= Math.max(30, pathogenicityThreshold - 25)
                              ? "bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.6)]"
                              : "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.6)]"
                        }`}
                        style={{ width: `${Math.min(100, Math.max(0, v.pathogenicity_prob))}%` }}
                      />
                    </div>
                    <span
                      className={`text-[11px] font-bold font-mono min-w-[42px] text-right ${
                        v.pathogenicity_prob >= pathogenicityThreshold
                          ? "text-rose-400"
                          : v.pathogenicity_prob >= Math.max(30, pathogenicityThreshold - 25)
                            ? "text-amber-300"
                            : "text-emerald-400"
                      }`}
                    >
                      {v.pathogenicity_prob}%
                    </span>
                  </div>
                ) : (
                  <span className="text-slate-500 text-[10px]">N/A</span>
                )}
              </td>
              <td
                className={`px-4 py-3.5 align-middle text-right whitespace-nowrap font-mono font-bold ${
                  v.llr_shift !== null && v.llr_shift !== undefined && v.llr_shift < -0.1
                    ? "text-amber-400"
                    : "text-slate-400"
                }`}
              >
                {v.llr_shift !== null && v.llr_shift !== undefined
                  ? v.llr_shift > 0
                    ? `+${v.llr_shift.toFixed(3)}`
                    : v.llr_shift.toFixed(3)
                  : "-"}
              </td>
              <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                <span
                  className={`px-2.5 py-1 rounded border text-[10px] font-bold tracking-wide ${
                    v.classification.includes("gây bệnh") ||
                    v.classification.includes("Pathogenic") ||
                    v.classification.includes("Nguy cơ cao")
                      ? "bg-rose-500/10 border-rose-500/30 text-rose-400"
                      : v.classification.includes("Lành tính") || v.classification.includes("Benign")
                        ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                        : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                  }`}
                >
                  {v.classification}
                </span>
              </td>
              <td className="px-4 py-3.5 align-middle min-w-[300px]">
                <PhenotypeBadges text={v.description} phenotypes={v.phenotypes} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );

  return (
    <div className="space-y-6 animate-slide-up">
      {/* VCF SELECTOR */}
      <div className="hud-panel p-6 flex flex-col md:flex-row md:items-end gap-6">
        <span className="corner-bl"></span>
        <span className="corner-br"></span>
        <div className="flex-1">
          <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">SELECT PATIENT CLINICAL PROFILE</label>
          <select
            value={selectedPatientVcf}
            onChange={(e) => {
              setSelectedPatientVcf(e.target.value);
              setUploadedPatientVcf(null);
            }}
            className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2.5 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
          >
            <option value="">-- CHỌN HỒ SƠ BỆNH NHÂN --</option>
            {displayVcfs.map((name) => (
              <option key={name} value={name}>
                {PATIENT_LABELS[name] || name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex-1 font-mono-hud">
          <label className="text-[10px] text-slate-500 block mb-1">UPLOAD EXTERNAL EXOME FILE</label>
          <div className="relative border border-dashed border-slate-800 rounded px-3 py-2 bg-[#080b0f] hover:border-[#9eff00]/40 transition-all flex items-center gap-2 cursor-pointer">
            <Upload className="w-4 h-4 text-[#9eff00]" />
            <input
              type="file"
              accept=".vcf"
              onChange={(e) => {
                if (e.target.files && e.target.files[0]) {
                  setUploadedPatientVcf(e.target.files[0]);
                  setSelectedPatientVcf("");
                }
              }}
              className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
            />
            <span className="text-xs text-slate-300 truncate">
              {uploadedPatientVcf ? uploadedPatientVcf.name : "LOAD .VCF FILE"}
            </span>
          </div>
        </div>

        {/* SENSITIVITY THRESHOLD */}
        <div className="w-full md:w-52 font-mono-hud">
          <div className="flex justify-between items-center mb-1">
            <label className="text-[10px] text-slate-500">NGƯỠNG GÂY BỆNH AI</label>
            <span className="text-[10px] text-[#9eff00] font-bold">{pathogenicityThreshold}%</span>
          </div>
          <div className="flex items-center gap-2 bg-[#080b0f] border border-slate-800 rounded px-2.5 py-2">
            <Sliders className="w-3.5 h-3.5 text-slate-500 flex-shrink-0" />
            <input
              type="range"
              min="40"
              max="90"
              step="5"
              value={pathogenicityThreshold}
              onChange={(e) => setPathogenicityThreshold(parseInt(e.target.value))}
              className="w-full accent-[#9eff00] cursor-pointer"
            />
          </div>
        </div>

        <button
          onClick={handlePatientAnalysis}
          disabled={patientLoading}
          className="w-full md:w-auto px-6 py-2.5 bg-[#9eff00] text-black font-mono-hud font-bold rounded text-xs transition-all hover:bg-[#aef010]"
        >
          {patientLoading ? "RUNNING_ANALYSIS..." : "ENGAGE_DIAGNOSTICS"}
        </button>
      </div>

      {/* RESULTS METRICS & TABLES */}
      {patientResult && (
        <div className="space-y-6">
          {/* CONCLUSION BOX + REPORT / COMPARE ACTIONS */}
          <div
            className={`p-4 border flex flex-col lg:flex-row lg:items-center justify-between gap-4 relative overflow-hidden ${
              patientResult.conclusion === "High Risk"
                ? "bg-rose-500/10 border-rose-500/30 text-rose-400"
                : patientResult.conclusion === "Moderate Risk"
                  ? "bg-amber-500/10 border-amber-500/30 text-amber-400"
                  : "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
            }`}
          >
            <div className="flex items-center gap-3">
              <ShieldAlert className="w-5 h-5 flex-shrink-0" />
              <div>
                <h4 className="font-mono-hud font-bold text-xs uppercase tracking-wider">DIAGNOSTIC OUTCOME SUMMARY</h4>
                <p className="text-[11px] text-slate-300 mt-1 font-mono-hud">
                  {patientResult.conclusion === "High Risk" &&
                    "[ WARNING ] Phát hiện biến thể gây bệnh hoặc nguy cơ cao trên gen ung thư đích. Khuyến nghị hội chẩn di truyền lâm sàng."}
                  {patientResult.conclusion === "Moderate Risk" &&
                    "[ CAUTION ] Phát hiện biến thể chưa rõ ý nghĩa lâm sàng (VUS). Khuyến nghị theo dõi định kỳ."}
                  {patientResult.conclusion === "Low Risk" &&
                    "[ SECURE ] Hồ sơ gen an toàn — chỉ ghi nhận các đa hình lành tính."}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 flex-shrink-0">
              <span className="text-xs font-mono-hud font-extrabold uppercase tracking-widest px-3 py-1.5 rounded bg-black/40 border border-current">
                {patientResult.conclusion}
              </span>
              <button
                type="button"
                onClick={() =>
                  setPinnedPatient({
                    label: currentProfileLabel,
                    threshold: pathogenicityThreshold,
                    result: patientResult,
                  })
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-[11px] font-mono-hud font-bold bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-sky-300 transition-all"
              >
                <GitCompare className="w-3.5 h-3.5" />
                {pinnedPatient ? "CẬP NHẬT GHIM (A)" : "GHIM SO SÁNH"}
              </button>
              <button
                type="button"
                onClick={() =>
                  exportPatientClinicalReport(patientResult, currentProfileLabel, pathogenicityThreshold)
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-[11px] font-mono-hud font-bold bg-[#9eff00]/15 hover:bg-[#9eff00]/25 border border-[#9eff00]/45 text-[#9eff00] transition-all"
              >
                <Printer className="w-3.5 h-3.5" />
                XUẤT PDF
              </button>
            </div>
          </div>

          {/* SIDE-BY-SIDE PATIENT COMPARISON DIFF CARD */}
          {pinnedPatient && (
            <div className="hud-panel p-5 border-sky-500/30">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <GitCompare className="w-4 h-4 text-sky-400" />
                  <h3 className="text-xs font-mono-hud font-bold text-sky-400 tracking-widest uppercase">
                    SIDE-BY-SIDE PATIENT PROFILE COMPARISON (A vs B)
                  </h3>
                </div>
                <button
                  type="button"
                  onClick={() => setPinnedPatient(null)}
                  className="inline-flex items-center gap-1 text-[10px] font-mono-hud text-slate-400 hover:text-rose-400"
                >
                  <X className="w-3.5 h-3.5" /> ĐÓNG SO SÁNH
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono-hud border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/60">
                      <th className="px-3 py-2">CHỈ SỐ LÂM SÀNG</th>
                      <th className="px-3 py-2 text-sky-300">
                        HỒ SƠ GHIM (A): {pinnedPatient.label.split("—")[0].trim()}
                      </th>
                      <th className="px-3 py-2 text-[#9eff00]">
                        HỒ SƠ HIỆN TẠI (B): {currentProfileLabel.split("—")[0].trim()}
                      </th>
                      <th className="px-3 py-2 text-right">CHÊNH LỆCH (B − A)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    <tr>
                      <td className="px-3 py-2 text-slate-300">Kết luận phân tầng</td>
                      <td className="px-3 py-2 font-bold text-white">{pinnedPatient.result.conclusion}</td>
                      <td className="px-3 py-2 font-bold text-white">{patientResult.conclusion}</td>
                      <td className="px-3 py-2 text-right text-slate-400">
                        {pinnedPatient.result.conclusion === patientResult.conclusion ? "Tương đồng" : "Khác mức nguy cơ"}
                      </td>
                    </tr>
                    {[
                      {
                        label: "Peak AI Risk Probability",
                        a: getPeakAiRisk(pinnedPatient.result),
                        b: maxAiRisk,
                        fmt: (v: number) => `${v.toFixed(1)}%`,
                      },
                      {
                        label: "Cancer Panel Hits",
                        a: pinnedPatient.result.driver_hits || 0,
                        b: patientResult.driver_hits || 0,
                        fmt: (v: number) => `${v}`,
                      },
                      {
                        label: "Pathogenic / High Risk",
                        a: pinnedPatient.result.pathogenic_count || 0,
                        b: patientResult.pathogenic_count || 0,
                        fmt: (v: number) => `${v}`,
                      },
                      {
                        label: "VUS (Uncertain)",
                        a: pinnedPatient.result.vus_count || 0,
                        b: patientResult.vus_count || 0,
                        fmt: (v: number) => `${v}`,
                      },
                    ].map((r, i) => {
                      const diff = r.b - r.a;
                      return (
                        <tr key={i}>
                          <td className="px-3 py-2 text-slate-300">{r.label}</td>
                          <td className="px-3 py-2 font-bold text-slate-200">{r.fmt(r.a)}</td>
                          <td className="px-3 py-2 font-bold text-white">{r.fmt(r.b)}</td>
                          <td
                            className={`px-3 py-2 text-right font-bold ${
                              Math.abs(diff) < 1e-6
                                ? "text-slate-500"
                                : diff > 0
                                  ? "text-rose-400"
                                  : "text-emerald-400"
                            }`}
                          >
                            {Math.abs(diff) < 1e-6
                              ? "0"
                              : `${diff > 0 ? "+" : ""}${r.label.includes("Peak") ? `${diff.toFixed(1)}%` : diff}`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 4 CLEAN CLINICAL KPI METRICS */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-5">
            {[
              { label: "PEAK AI RISK PROB", val: `${maxAiRisk.toFixed(1)}%`, highlight: maxAiRisk >= pathogenicityThreshold },
              { label: "CANCER PANEL VARIANTS", val: patientResult.driver_hits, highlight: false },
              { label: "PATHOGENIC / HIGH RISK", val: patientResult.pathogenic_count, highlight: patientResult.pathogenic_count > 0 },
              { label: "VUS (UNCERTAIN)", val: patientResult.vus_count, highlight: false },
            ].map((m, idx) => (
              <div key={idx} className="hud-panel p-4 text-center">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <span className="text-[10px] font-mono-hud text-slate-500 uppercase tracking-widest block">
                  {m.label}
                </span>
                <span className={`font-mono-hud font-extrabold text-xl block mt-1 ${m.highlight ? "text-rose-400" : "text-white"}`}>
                  {m.val}
                </span>
              </div>
            ))}
          </div>

          {/* INTERACTIVE XAI ATTENTION HOTSPOT + DNA 6-MER SEQUENCE TRACK */}
          {selectedXaiVariant && xaiBins.length > 0 && (
            <div className="hud-panel p-5 space-y-4">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                <div>
                  <h3 className="text-xs font-mono-hud font-bold text-[#9eff00] tracking-widest uppercase flex items-center gap-1.5">
                    <Dna className="w-4 h-4" />
                    EXPLAINABLE AI (XAI) // DNA 6-MER SEQUENCE TRACK & ATTENTION MAP
                  </h3>
                  <p className="text-[11px] font-mono-hud text-slate-400 mt-1">
                    Biến thể đang giải thích: <span className="text-white font-bold">{selectedXaiVariant.gene}</span> (
                    {selectedXaiVariant.chrom}:{selectedXaiVariant.pos}{" "}
                    <span className="text-[#9eff00]">{selectedXaiVariant.mutation}</span>) — Động cơ:{" "}
                    <span className="text-sky-400">{selectedXaiVariant.engine_used}</span>
                  </p>
                </div>
                <div className="flex flex-wrap gap-3 font-mono-hud text-[10px]">
                  {selectedXaiVariant.semantic_shift !== null && selectedXaiVariant.semantic_shift !== undefined && (
                    <div className="bg-[#080b0f] border border-slate-800 px-3 py-1.5 rounded">
                      <span className="text-slate-500 block">SEMANTIC SHIFT</span>
                      <span className="text-rose-400 font-bold text-xs">{selectedXaiVariant.semantic_shift}</span>
                    </div>
                  )}
                  {selectedXaiVariant.llr_shift !== null && selectedXaiVariant.llr_shift !== undefined && (
                    <div className="bg-[#080b0f] border border-slate-800 px-3 py-1.5 rounded">
                      <span className="text-slate-500 block">EVOLUTIONARY LLR</span>
                      <span
                        className={`font-bold text-xs ${
                          selectedXaiVariant.llr_shift < 0 ? "text-amber-400" : "text-emerald-400"
                        }`}
                      >
                        {selectedXaiVariant.llr_shift > 0
                          ? `+${selectedXaiVariant.llr_shift}`
                          : selectedXaiVariant.llr_shift}
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {/* INTERACTIVE DNA 6-MER HEATMAP TRACK */}
              <div className="bg-[#080b0f] border border-slate-800/80 rounded p-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono-hud">
                  <span className="text-slate-400 uppercase tracking-wider">
                    INTERACTIVE 6-MER DNA MOTIF TRACK (-72 bp .. MUT .. +72 bp) — RÊ/NHẤN ĐỂ SOI TOKEN
                  </span>
                  {inspectedBin && (
                    <div className="flex flex-wrap items-center gap-2.5 bg-[#0c0f14] border border-slate-700/80 rounded px-2.5 py-1">
                      <span className="text-slate-400">
                        POS: <strong className={inspectedBin.is_center ? "text-rose-400" : "text-white"}>{inspectedBin.label}</strong>
                      </span>
                      {inspectedBin.ref_kmer && inspectedBin.ref_kmer !== inspectedBin.kmer ? (
                        <span className="text-slate-300">
                          REF <code className="text-sky-300">{inspectedBin.ref_kmer}</code> → ALT{" "}
                          <code className="text-rose-400 font-bold">{inspectedBin.kmer}</code>
                        </span>
                      ) : (
                        <span className="text-slate-300">
                          6-MER: <code className="text-[#9eff00] font-bold">{inspectedBin.kmer}</code>
                        </span>
                      )}
                      <span className="text-slate-400">
                        ATTN: <strong className="text-[#9eff00]">{Number(inspectedBin.attention).toFixed(3)}</strong>
                      </span>
                      <span className="text-slate-400">
                        ΔA: <strong className="text-sky-300">{Number(inspectedBin.delta).toFixed(3)}</strong>
                      </span>
                    </div>
                  )}
                </div>

                <div className="flex gap-1 overflow-x-auto pb-1">
                  {xaiBins.map((bin: any, i: number) => {
                    const isSelected = i === inspectedIdx;
                    const bgStyle = bin.is_center
                      ? "bg-rose-500/25 border-rose-500 text-rose-200"
                      : bin.attention >= 0.65
                        ? "bg-[#9eff00]/20 border-[#9eff00]/60 text-[#d9ff99]"
                        : bin.attention >= 0.35
                          ? "bg-sky-500/15 border-sky-500/40 text-sky-200"
                          : "bg-slate-900 border-slate-800 text-slate-400";
                    return (
                      <button
                        key={i}
                        type="button"
                        onMouseEnter={() => setActiveKmerIdx(i)}
                        onClick={() => setActiveKmerIdx(i)}
                        className={`flex-shrink-0 px-1.5 py-1.5 rounded border text-center font-mono transition-all ${bgStyle} ${
                          isSelected ? "ring-1 ring-white scale-[1.03]" : "opacity-85 hover:opacity-100"
                        }`}
                      >
                        <span className="block text-[9px] font-bold tracking-wider leading-none">{bin.kmer}</span>
                        <span className="block text-[8px] opacity-75 mt-1 leading-none">{bin.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* SYNCHRONIZED ATTENTION BAR CHART */}
              <div className="h-48 w-full bg-[#080b0f] border border-slate-800/80 rounded p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={xaiBins} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0c0f14", borderColor: "#334155", fontSize: "11px" }}
                      formatter={(val: any, name: any) => [
                        Number(val).toFixed(3),
                        name === "attention" ? "XAI Importance (Attention + ΔA)" : "Mutation Attention Shift (ΔA)",
                      ]}
                      labelFormatter={(label: any, payload: any) => {
                        const p = payload?.[0]?.payload;
                        if (p?.ref_kmer && p.ref_kmer !== p.kmer) {
                          return `Vị trí ${label} bp | Ref: ${p.ref_kmer} → Alt: ${p.kmer}`;
                        }
                        return `Vị trí ${label} bp | 6-mer: ${p?.kmer || ""}`;
                      }}
                    />
                    <Bar dataKey="attention" radius={[3, 3, 0, 0]}>
                      {xaiBins.map((entry: any, i: number) => (
                        <Cell
                          key={i}
                          fill={entry.is_center ? "#f43f5e" : entry.attention >= 0.65 ? "#9eff00" : "#38bdf8"}
                          stroke={i === inspectedIdx ? "#ffffff" : "none"}
                          strokeWidth={i === inspectedIdx ? 1.5 : 0}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[10px] font-mono-hud text-slate-500">
                * Cột đỏ (<span className="text-rose-400 font-bold">MUT</span>) là khối 6-mer chứa đột biến; cột xanh neon là các motif lân cận bị dịch chuyển Attention mạnh nhất. Nhấn vào bất kỳ dòng biến thể nào bên dưới để đổi biểu đồ XAI.
              </p>
            </div>
          )}

          {/* TABLES */}
          <div className="space-y-6">
            <div className="hud-panel p-5">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-3">
                SECTION 1: ONCOGENE PROFILE (CANCER PANEL)
              </h3>
              {driverVariants.length === 0 ? (
                <p className="text-slate-500 font-mono-hud text-xs py-3">[ NO COMPROMISING VARIANTS LOCATED ]</p>
              ) : (
                renderVariantTable(driverVariants, true)
              )}
            </div>

            {otherVariants.length > 0 && (
              <div className="hud-panel p-5">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-3">
                  SECTION 2: OTHER CLINVAR PATHOLOGY FINDINGS
                </h3>
                {renderVariantTable(otherVariants, false)}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
