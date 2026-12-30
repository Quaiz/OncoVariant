import { useState } from "react";
import { AlertTriangle, Upload, Printer, GitCompare, X, CheckCircle2 } from "lucide-react";
import { BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { GeneCell } from "./TelemetryWidgets";
import { exportOffspringClinicalReport } from "../utils/clinicalReportExport";

interface OffspringTabProps {
  mounted: boolean;
  vcfList: string[];
  fatherVcf: string;
  setFatherVcf: (v: string) => void;
  motherVcf: string;
  setMotherVcf: (v: string) => void;
  uploadedFatherVcf: File | null;
  setUploadedFatherVcf: (f: File | null) => void;
  uploadedMotherVcf: File | null;
  setUploadedMotherVcf: (f: File | null) => void;
  numSimulations: number;
  setNumSimulations: (n: number) => void;
  offspringLoading: boolean;
  handleOffspringSimulation: () => void;
  offspringResult: any;
}

const PARENT_LABELS: Record<string, string> = {
  "father_01_healthy.vcf": "Bố 01 — Khỏe mạnh (Chỉ biến thể lành tính)",
  "father_02_cancer_tp53_brca2.vcf": "Bố 02 — Mang gen Ung thư trội (TP53 + BRCA2)",
  "father_03_recessive_hbb_cftr.vcf": "Bố 03 — Mang gen lặn Thalassemia (HBB) & Xơ nang (CFTR)",
  "father_04_pgx_dpyd_cyp2d6.vcf": "Bố 04 — Dược lý thuốc (DPYD 5-FU + CYP2D6) & HBB",
  "mother_01_healthy.vcf": "Mẹ 01 — Khỏe mạnh (Chỉ biến thể lành tính)",
  "mother_02_hboc_brca1_pten.vcf": "Mẹ 02 — Mang gen Ung thư vú trội (BRCA1 + PTEN)",
  "mother_03_recessive_xlinked_g6pd.vcf": "Mẹ 03 — Mang gen lặn HBB/CFTR + Liên kết X (G6PD)",
  "mother_04_pgx_cyp2c19_cancer.vcf": "Mẹ 04 — Dược lý thuốc (CYP2C19 + DPYD) & TP53",
};

const CATEGORY_COLORS: Record<string, string> = {
  Cancer: "#9eff00",
  "X-Linked": "#f43f5e",
  Hereditary: "#38bdf8",
  Pharmacogenomics: "#a855f7",
};

export function OffspringTab({
  mounted,
  vcfList,
  fatherVcf,
  setFatherVcf,
  motherVcf,
  setMotherVcf,
  uploadedFatherVcf,
  setUploadedFatherVcf,
  uploadedMotherVcf,
  setUploadedMotherVcf,
  numSimulations,
  setNumSimulations,
  offspringLoading,
  handleOffspringSimulation,
  offspringResult,
}: OffspringTabProps) {
  const [pinnedCouple, setPinnedCouple] = useState<{
    fatherLabel: string;
    motherLabel: string;
    result: any;
  } | null>(null);

  const fatherOptions = vcfList.filter((n) => n.startsWith("father_"));
  const motherOptions = vcfList.filter((n) => n.startsWith("mother_"));
  const otherOptions = vcfList.filter((n) => !n.startsWith("father_") && !n.startsWith("mother_"));

  const currentFatherLabel = uploadedFatherVcf
    ? uploadedFatherVcf.name
    : PARENT_LABELS[fatherVcf] || fatherVcf || "Chưa chọn";
  const currentMotherLabel = uploadedMotherVcf
    ? uploadedMotherVcf.name
    : PARENT_LABELS[motherVcf] || motherVcf || "Chưa chọn";

  const malePct = offspringResult
    ? (offspringResult.males_viable / Math.max(1, offspringResult.total_viable)) * 100
    : 50;
  const femalePct = offspringResult
    ? (offspringResult.females_viable / Math.max(1, offspringResult.total_viable)) * 100
    : 50;

  // Smart Section 2 data preparation: never render an empty 0..4 Recharts box
  const cancerEntries = offspringResult?.avg_gene_prs
    ? Object.entries(offspringResult.avg_gene_prs).map(([name, val]) => ({
        name,
        value: Number(val),
      }))
    : [];
  const maxCancerVal = cancerEntries.length > 0 ? Math.max(...cancerEntries.map((e) => e.value)) : 0;
  const hasCancerRisk = maxCancerVal > 0.0001;
  const activeLoci: any[] = offspringResult?.all_locus_risk || [];
  const hasOtherActiveLoci = !hasCancerRisk && activeLoci.length > 0;

  const pgxAlertCount = (res: any) =>
    (res?.pgx_results || []).filter((r: any) => r.phenotype && !r.phenotype.includes("Normal")).length;

  return (
    <div className="space-y-6 animate-slide-up">
      {/* FLEXIBLE MIX-AND-MATCH PARENT SELECTORS + FILE UPLOADS */}
      <div className="hud-panel p-5 space-y-4">
        <span className="corner-bl"></span>
        <span className="corner-br"></span>
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div>
            <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase">
              MENDELIAN MIX-AND-MATCH PARENTAL GENOTYPE CONFIG
            </h3>
            <p className="text-[11px] font-mono-hud text-slate-400 mt-0.5">
              Ghép chéo tự do bất kỳ hồ sơ Bố × Mẹ nào (16 tổ hợp sẵn có) hoặc tải lên file .VCF riêng từ máy.
            </p>
          </div>
          <span className="text-[10px] font-mono-hud px-2.5 py-1 rounded bg-[#9eff00]/10 border border-[#9eff00]/30 text-[#9eff00]">
            AI ENGINE: NT-V2-50M + LoRA
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* FATHER PANEL */}
          <div className="p-4 rounded bg-[#080b0f]/90 border border-slate-800/90 space-y-2.5 font-mono-hud">
            <label className="text-[10px] text-[#9eff00] font-bold tracking-wider block">
              PATERNAL GENOTYPE (HỒ SƠ BỐ)
            </label>
            <select
              value={fatherVcf}
              onChange={(e) => {
                setFatherVcf(e.target.value);
                setUploadedFatherVcf(null);
              }}
              className="w-full bg-[#0c0f14] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
            >
              <option value="">-- CHỌN HỒ SƠ BỐ --</option>
              {fatherOptions.map((name) => (
                <option key={name} value={name}>
                  {PARENT_LABELS[name] || name}
                </option>
              ))}
              {otherOptions.length > 0 && (
                <optgroup label="Hồ sơ VCF khác">
                  {otherOptions.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>

            <div className="relative border border-dashed border-slate-800 rounded px-3 py-1.5 bg-[#0c0f14] hover:border-[#9eff00]/40 transition-all flex items-center gap-2 cursor-pointer">
              <Upload className="w-3.5 h-3.5 text-[#9eff00] flex-shrink-0" />
              <input
                type="file"
                accept=".vcf"
                onChange={(e) => {
                  if (e.target.files && e.target.files[0]) {
                    setUploadedFatherVcf(e.target.files[0]);
                    setFatherVcf("");
                  }
                }}
                className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
              />
              <span className="text-[11px] text-slate-400 truncate">
                {uploadedFatherVcf ? `Đã tải: ${uploadedFatherVcf.name}` : "Hoặc tải file .VCF riêng của Bố..."}
              </span>
            </div>
          </div>

          {/* MOTHER PANEL */}
          <div className="p-4 rounded bg-[#080b0f]/90 border border-slate-800/90 space-y-2.5 font-mono-hud">
            <label className="text-[10px] text-sky-400 font-bold tracking-wider block">
              MATERNAL GENOTYPE (HỒ SƠ MẸ)
            </label>
            <select
              value={motherVcf}
              onChange={(e) => {
                setMotherVcf(e.target.value);
                setUploadedMotherVcf(null);
              }}
              className="w-full bg-[#0c0f14] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
            >
              <option value="">-- CHỌN HỒ SƠ MẸ --</option>
              {motherOptions.map((name) => (
                <option key={name} value={name}>
                  {PARENT_LABELS[name] || name}
                </option>
              ))}
              {otherOptions.length > 0 && (
                <optgroup label="Hồ sơ VCF khác">
                  {otherOptions.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>

            <div className="relative border border-dashed border-slate-800 rounded px-3 py-1.5 bg-[#0c0f14] hover:border-sky-400/40 transition-all flex items-center gap-2 cursor-pointer">
              <Upload className="w-3.5 h-3.5 text-sky-400 flex-shrink-0" />
              <input
                type="file"
                accept=".vcf"
                onChange={(e) => {
                  if (e.target.files && e.target.files[0]) {
                    setUploadedMotherVcf(e.target.files[0]);
                    setMotherVcf("");
                  }
                }}
                className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
              />
              <span className="text-[11px] text-slate-400 truncate">
                {uploadedMotherVcf ? `Đã tải: ${uploadedMotherVcf.name}` : "Hoặc tải file .VCF riêng của Mẹ..."}
              </span>
            </div>
          </div>
        </div>

        {/* RUN BAR */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pt-1">
          <div className="w-full sm:w-56">
            <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">
              MONTE CARLO EMBRYO RUNS (20 – 2000)
            </label>
            <input
              type="number"
              min={20}
              max={2000}
              value={numSimulations}
              onChange={(e) => setNumSimulations(parseInt(e.target.value) || 200)}
              className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
            />
          </div>

          <button
            onClick={handleOffspringSimulation}
            disabled={offspringLoading}
            className="w-full sm:w-auto px-8 py-2.5 bg-[#9eff00] text-black font-mono-hud font-bold rounded text-xs transition-all hover:bg-[#aef010]"
          >
            {offspringLoading ? "RUNNING_SIMULATION..." : "ENGAGE_PROJECTION"}
          </button>
        </div>
      </div>

      {/* RESULTS REPORT */}
      {offspringResult && (
        <div className="space-y-6">
          {/* REPORT ACTION TOOLBAR: PIN FOR SIDE-BY-SIDE COMPARE + EXPORT PDF */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-[#0c0f14] border border-slate-800 rounded font-mono-hud">
            <div className="text-[11px] text-slate-400">
              <span className="text-[#9eff00] font-bold">ACTIVE PAIRING:</span>{" "}
              <span className="text-slate-200">{currentFatherLabel.split("—")[0].trim()}</span> ×{" "}
              <span className="text-sky-300">{currentMotherLabel.split("—")[0].trim()}</span>
            </div>
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() =>
                  setPinnedCouple({
                    fatherLabel: currentFatherLabel,
                    motherLabel: currentMotherLabel,
                    result: offspringResult,
                  })
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-[11px] font-bold bg-sky-500/10 hover:bg-sky-500/20 border border-sky-500/35 text-sky-300 transition-all"
              >
                <GitCompare className="w-3.5 h-3.5" />
                {pinnedCouple ? "CẬP NHẬT CẶP GHIM (A)" : "GHIM ĐỂ SO SÁNH"}
              </button>
              <button
                type="button"
                onClick={() =>
                  exportOffspringClinicalReport(offspringResult, currentFatherLabel, currentMotherLabel)
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-[11px] font-bold bg-[#9eff00]/15 hover:bg-[#9eff00]/25 border border-[#9eff00]/40 text-[#9eff00] transition-all"
              >
                <Printer className="w-3.5 h-3.5" />
                XUẤT BÁO CÁO PDF
              </button>
            </div>
          </div>

          {/* SIDE-BY-SIDE COUPLE COMPARISON DIFF CARD (only shown when user pins a baseline couple) */}
          {pinnedCouple && (
            <div className="hud-panel p-5 border-sky-500/30">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <GitCompare className="w-4 h-4 text-sky-400" />
                  <h3 className="text-xs font-mono-hud font-bold text-sky-400 tracking-widest uppercase">
                    SIDE-BY-SIDE COUPLE COMPARISON (A vs B)
                  </h3>
                </div>
                <button
                  type="button"
                  onClick={() => setPinnedCouple(null)}
                  className="inline-flex items-center gap-1 text-[10px] font-mono-hud text-slate-400 hover:text-rose-400"
                >
                  <X className="w-3.5 h-3.5" /> ĐÓNG SO SÁNH
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono-hud border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/60">
                      <th className="px-3 py-2">CHỈ SỐ MÔ PHỎNG</th>
                      <th className="px-3 py-2 text-sky-300">
                        CẶP GHIM (A): {pinnedCouple.fatherLabel.split("—")[0].trim()} ×{" "}
                        {pinnedCouple.motherLabel.split("—")[0].trim()}
                      </th>
                      <th className="px-3 py-2 text-[#9eff00]">
                        CẶP HIỆN TẠI (B): {currentFatherLabel.split("—")[0].trim()} ×{" "}
                        {currentMotherLabel.split("—")[0].trim()}
                      </th>
                      <th className="px-3 py-2 text-right">CHÊNH LỆCH (B − A)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {[
                      {
                        label: "Tỷ lệ phôi sống sót",
                        a: (pinnedCouple.result.total_viable / Math.max(1, pinnedCouple.result.total_simulations)) * 100,
                        b: (offspringResult.total_viable / Math.max(1, offspringResult.total_simulations)) * 100,
                        fmt: (v: number) => `${v.toFixed(1)}%`,
                        higherIsWorse: false,
                      },
                      {
                        label: "Mean AI Cancer Risk",
                        a: Number(pinnedCouple.result.avg_prs_score || 0),
                        b: Number(offspringResult.avg_prs_score || 0),
                        fmt: (v: number) => v.toFixed(4),
                        higherIsWorse: true,
                      },
                      {
                        label: "Biến cố tử vong liên kết X",
                        a: pinnedCouple.result.death_events?.length || 0,
                        b: offspringResult.death_events?.length || 0,
                        fmt: (v: number) => `${v} phôi`,
                        higherIsWorse: true,
                      },
                      {
                        label: "Số bệnh lý ClinVar phát hiện",
                        a: pinnedCouple.result.clinvar_diseases?.length || 0,
                        b: offspringResult.clinvar_diseases?.length || 0,
                        fmt: (v: number) => `${v} bệnh`,
                        higherIsWorse: true,
                      },
                      {
                        label: "Cảnh báo dược lý PGx (Non-Normal)",
                        a: pgxAlertCount(pinnedCouple.result),
                        b: pgxAlertCount(offspringResult),
                        fmt: (v: number) => `${v} gen`,
                        higherIsWorse: true,
                      },
                    ].map((row, i) => {
                      const diff = row.b - row.a;
                      const diffColor =
                        Math.abs(diff) < 1e-6
                          ? "text-slate-500"
                          : (diff > 0) === row.higherIsWorse
                            ? "text-rose-400"
                            : "text-emerald-400";
                      return (
                        <tr key={i}>
                          <td className="px-3 py-2 text-slate-300">{row.label}</td>
                          <td className="px-3 py-2 text-slate-200 font-bold">{row.fmt(row.a)}</td>
                          <td className="px-3 py-2 text-white font-bold">{row.fmt(row.b)}</td>
                          <td className={`px-3 py-2 text-right font-bold ${diffColor}`}>
                            {Math.abs(diff) < 1e-6
                              ? "0"
                              : `${diff > 0 ? "+" : ""}${row.label.includes("Cancer") ? diff.toFixed(4) : row.label.includes("%") || row.label.includes("sống") ? `${diff.toFixed(1)}%` : diff}`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* X-LINKED LETHALITY WARNING */}
          {offspringResult.death_events.length > 0 && (
            <div className="border border-amber-500/30 bg-[#0c0f14] flex overflow-hidden">
              <div className="w-3 hazard-stripes"></div>
              <div className="p-4 flex-1">
                <div className="flex items-center gap-2 text-amber-400 mb-1">
                  <AlertTriangle className="w-5 h-5 flex-shrink-0" />
                  <h4 className="font-mono-hud font-bold text-xs uppercase tracking-wider">
                    CRITICAL X-LINKED LETHAL EVENT
                  </h4>
                </div>
                <p className="text-[11px] font-mono-hud text-slate-300 mt-1">
                  {`Phát hiện ${offspringResult.death_events.length} phôi nam (XY) mang biến thể gây bệnh liên kết NST X thừa hưởng từ mẹ.`}
                </p>
                <p className="text-[10px] text-slate-500 mt-1.5 font-mono-hud">{`CHI TIẾT: ${offspringResult.death_events[0]}`}</p>
              </div>
            </div>
          )}

          {/* COMPACT TOP ROW: VIABILITY + STACKED SEX RATIO BAR + SMART SECTION 2 CHART */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* LEFT SUMMARY CARD: VIABILITY + INLINE SEX RATIO + RISK BADGE */}
            <div className="hud-panel p-5 flex flex-col justify-between space-y-4">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="space-y-3 font-mono-hud text-xs">
                <h3 className="text-white font-bold text-xs uppercase tracking-wider">
                  SECTION 1: EMBRYO VIABILITY & RISK SUMMARY
                </h3>

                <div className="flex justify-between items-center pb-2 border-b border-slate-800">
                  <span className="text-slate-500">VIABLE EMBRYOS</span>
                  <span className="text-white font-bold">{`${offspringResult.total_viable} / ${offspringResult.total_simulations}`}</span>
                </div>

                {/* INLINE STACKED SEX RATIO BAR */}
                <div className="space-y-1.5 pb-2 border-b border-slate-800">
                  <div className="flex justify-between text-[10px]">
                    <span className="text-[#9eff00] font-bold">
                      MALE XY: {offspringResult.males_viable} ({malePct.toFixed(1)}%)
                    </span>
                    <span className="text-[#38bdf8] font-bold">
                      FEMALE XX: {offspringResult.females_viable} ({femalePct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="w-full h-2.5 rounded-full overflow-hidden bg-slate-900 flex border border-slate-800">
                    <div className="bg-[#9eff00] h-full transition-all duration-500" style={{ width: `${malePct}%` }} />
                    <div className="bg-[#38bdf8] h-full transition-all duration-500" style={{ width: `${femalePct}%` }} />
                  </div>
                </div>

                <div className="flex justify-between items-center">
                  <span className="text-slate-500">MEAN AI CANCER RISK</span>
                  <span className="text-white font-bold">{offspringResult.avg_prs_score.toFixed(4)}</span>
                </div>
              </div>

              <div
                className={`p-3 border font-mono-hud text-xs font-bold text-center tracking-widest ${
                  offspringResult.avg_prs_score >= 0.35
                    ? "bg-rose-500/10 border-rose-500/30 text-rose-400"
                    : offspringResult.avg_prs_score >= 0.12
                      ? "bg-amber-500/10 border-amber-500/30 text-amber-400"
                      : "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                }`}
              >
                {offspringResult.avg_prs_score >= 0.35 && "[ HIGH ONCOGENIC THREAT ]"}
                {offspringResult.avg_prs_score >= 0.12 && offspringResult.avg_prs_score < 0.35 && "[ MODERATE ONCOGENIC RISK ]"}
                {offspringResult.avg_prs_score < 0.12 && "[ LOW ONCOGENIC PROFILE ]"}
              </div>
            </div>

            {/* RIGHT 2 COLS: SMART SECTION 2 CHART (NEVER BLANK 0..4!) */}
            <div className="lg:col-span-2 hud-panel p-5 flex flex-col justify-between">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-white font-mono-hud font-bold text-xs uppercase tracking-wider">
                  {hasCancerRisk
                    ? "SECTION 2: ONCOGENIC AI RISK BY CANCER LOCUS"
                    : hasOtherActiveLoci
                      ? "SECTION 2: INHERITED GENETIC BURDEN BY ACTIVE LOCUS"
                      : "SECTION 2: CANCER & HEREDITARY LOCUS CLEARANCE"}
                </h3>
                <div className="flex items-center gap-2">
                  {!hasCancerRisk && (
                    <span className="text-[10px] font-mono-hud px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 font-bold">
                      7/7 CANCER LOCI: 0.00 (CLEAR)
                    </span>
                  )}
                  {offspringResult.engine_used && (
                    <span className="text-[10px] font-mono-hud text-sky-400">{offspringResult.engine_used}</span>
                  )}
                </div>
              </div>

              {hasCancerRisk && mounted && (
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={cancerEntries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <YAxis
                        domain={[0, Number(Math.max(1.0, maxCancerVal * 1.15).toFixed(2))]}
                        stroke="#64748b"
                        style={{ fontSize: 10, fontFamily: "Share Tech Mono" }}
                      />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00", fontSize: 11 }}
                        formatter={(val: any) => [Number(val).toFixed(4), "AI Risk Burden"]}
                      />
                      <Bar dataKey="value" name="AI_RISK_BURDEN" radius={[4, 4, 0, 0]} maxBarSize={48}>
                        {cancerEntries.map((entry, idx) => (
                          <Cell
                            key={idx}
                            fill={
                              entry.value >= 0.45
                                ? "#f43f5e"
                                : entry.value >= 0.15
                                  ? "#f59e0b"
                                  : entry.value > 0
                                    ? "#9eff00"
                                    : "#1e293b"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}

              {hasOtherActiveLoci && mounted && (
                <div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={activeLoci}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="gene" stroke="#94a3b8" style={{ fontSize: 11, fontFamily: "Share Tech Mono" }} />
                        <YAxis
                          domain={[0, 100]}
                          tickFormatter={(v) => `${v}%`}
                          stroke="#64748b"
                          style={{ fontSize: 10, fontFamily: "Share Tech Mono" }}
                        />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #38bdf8", fontSize: 11 }}
                          formatter={(val: any, _name: any, item: any) => [
                            `${Number(val).toFixed(1)}% phôi mang/ảnh hưởng (${item?.payload?.category || ""})`,
                            "Tỷ lệ di truyền",
                          ]}
                        />
                        <Bar dataKey="carrier_pct" name="EMBRYO_CARRIER_PCT" radius={[4, 4, 0, 0]} maxBarSize={56}>
                          {activeLoci.map((entry: any, idx: number) => (
                            <Cell key={idx} fill={CATEGORY_COLORS[entry.category] || "#38bdf8"} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mt-2 pt-2 border-t border-slate-800/70 text-[10px] font-mono-hud text-slate-400">
                    <span>* Không có đột biến trên 7 gen ung thư — biểu đồ tự động hiển thị tỷ lệ phôi mang các gen bệnh/dược lý đang hoạt động.</span>
                    <div className="flex items-center gap-3">
                      <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-rose-500" /> X-Linked</span>
                      <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-sky-400" /> Hereditary</span>
                      <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-purple-500" /> PGx</span>
                    </div>
                  </div>
                </div>
              )}

              {!hasCancerRisk && !hasOtherActiveLoci && (
                <div className="py-4 space-y-3">
                  <div className="flex items-center gap-2 text-emerald-400 font-mono-hud text-xs font-bold">
                    <CheckCircle2 className="w-4 h-4" />
                    Tất cả 7 locus ung thư đích và các gen bệnh lý di truyền đều ở trạng thái an toàn (0.00%).
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2 font-mono-hud">
                    {cancerEntries.map((g) => (
                      <div
                        key={g.name}
                        className="bg-[#080b0f] border border-emerald-500/25 rounded p-2.5 text-center"
                      >
                        <span className="text-[11px] font-bold text-white block">{g.name}</span>
                        <span className="text-[10px] text-emerald-400 block mt-0.5">0.0% CLEAR</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* SECTION 3: PHARMACOGENOMICS */}
          <div className="hud-panel p-5">
            <span className="corner-bl"></span>
            <span className="corner-br"></span>
            <h3 className="text-white font-mono-hud font-bold text-xs mb-3 uppercase tracking-wider">
              SECTION 3: PHARMACOGENOMICS READOUT
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono-hud border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/60">
                    <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">GEN</th>
                    <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">KIỂU HÌNH DƯỢC LÝ</th>
                    <th className="px-4 py-3 font-bold tracking-wider">THUỐC BỊ ẢNH HƯỞNG</th>
                    <th className="px-4 py-3 font-bold tracking-wider min-w-[300px]">KHUYẾN NGHỊ LÂM SÀNG</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/40">
                  {offspringResult.pgx_results.map((r: any, idx: number) => (
                    <tr key={idx} className="hover:bg-[#121820]/70 transition-colors">
                      <td className="px-4 py-3.5 align-middle font-bold text-[#9eff00] whitespace-nowrap">{r.gene}</td>
                      <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                        <span
                          className={`px-2.5 py-1 rounded text-[11px] font-bold border ${
                            r.phenotype.includes("Poor")
                              ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
                              : r.phenotype.includes("Intermediate")
                                ? "bg-amber-500/10 border-amber-500/30 text-amber-300"
                                : "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                          }`}
                        >
                          {r.phenotype}
                        </span>
                      </td>
                      <td className="px-4 py-3.5 align-middle text-slate-300 font-mono text-[11px] font-semibold">
                        {r.drugs}
                      </td>
                      <td className="px-4 py-3.5 align-middle text-slate-200 text-xs leading-relaxed">
                        {r.recommendation}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* SECTION 4: CLINVAR GENERAL DISEASES */}
          <div className="hud-panel p-5">
            <span className="corner-bl"></span>
            <span className="corner-br"></span>
            <h3 className="text-white font-mono-hud font-bold text-xs mb-3 uppercase tracking-wider">
              SECTION 4: CLINVAR INHERITED DISORDERS
            </h3>
            {offspringResult.clinvar_diseases.length === 0 ? (
              <p className="text-emerald-400 font-mono-hud text-xs py-3">
                [ KHÔNG PHÁT HIỆN NGUY CƠ BỆNH LÝ DI TRUYỀN GÂY BỆNH TRÊN PHÔI ]
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono-hud border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 bg-slate-900/60">
                      <th className="px-4 py-3 font-bold tracking-wider min-w-[280px]">BỆNH LÝ DI TRUYỀN</th>
                      <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">GEN</th>
                      <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap">CƠ CHẾ DI TRUYỀN</th>
                      <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap text-right">% MẮC BỆNH</th>
                      <th className="px-4 py-3 font-bold tracking-wider whitespace-nowrap text-right">% MANG GEN</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40">
                    {offspringResult.clinvar_diseases.map((r: any, idx: number) => (
                      <tr key={idx} className="hover:bg-[#121820]/70 transition-colors">
                        <td className="px-4 py-3.5 align-middle min-w-[280px]">
                          <div className="font-bold text-sky-300 text-xs mb-1">{r.disease}</div>
                          {r.other_diseases && r.other_diseases.length > 0 && (
                            <div className="flex flex-wrap gap-1 mt-1.5">
                              {r.other_diseases.slice(0, 3).map((od: string, oidx: number) => (
                                <span
                                  key={oidx}
                                  className="px-1.5 py-0.5 rounded text-[9px] bg-slate-800/90 text-slate-400 border border-slate-700/50"
                                >
                                  {od}
                                </span>
                              ))}
                              {r.other_diseases.length > 3 && (
                                <span className="text-[9px] text-slate-500 self-center">
                                  +{r.other_diseases.length - 3} bệnh lý liên quan
                                </span>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                          <GeneCell gene={r.gene} />
                        </td>
                        <td className="px-4 py-3.5 align-middle whitespace-nowrap">
                          <span
                            className={`px-2.5 py-1 rounded text-[10px] font-bold border ${
                              r.inheritance.includes("Dominant") || r.inheritance.includes("trội")
                                ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
                                : r.inheritance.includes("X-linked")
                                  ? "bg-purple-500/10 border-purple-500/30 text-purple-300"
                                  : "bg-sky-500/10 border-sky-500/30 text-sky-300"
                            }`}
                          >
                            {r.inheritance}
                          </span>
                        </td>
                        <td className="px-4 py-3.5 align-middle text-right whitespace-nowrap">
                          <span
                            className={`px-2.5 py-1 rounded font-mono font-bold text-xs ${
                              r.pct_affected > 0
                                ? "bg-rose-500/15 border border-rose-500/30 text-rose-400"
                                : "text-emerald-400"
                            }`}
                          >
                            {`${r.pct_affected.toFixed(1)}%`}
                          </span>
                        </td>
                        <td className="px-4 py-3.5 align-middle text-right whitespace-nowrap font-mono text-slate-400">
                          {r.inheritance.includes("Dominant") || r.inheritance.includes("trội") ? (
                            <span className="text-slate-600 font-bold">-</span>
                          ) : (
                            <span
                              className={`px-2.5 py-1 rounded font-bold text-xs ${
                                r.pct_carrier > 0
                                  ? "bg-amber-500/10 border border-amber-500/25 text-amber-300"
                                  : "text-slate-500"
                              }`}
                            >
                              {`${r.pct_carrier.toFixed(1)}%`}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
