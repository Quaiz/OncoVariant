import { Database, Cpu, Layers, Download, Award } from "lucide-react";
import { API_BASE, NeuralTopologyMap, SystemTelemetryWidget } from "./TelemetryWidgets";

export function DashboardTab({ refStatus }: { refStatus: any }) {
  const bench = refStatus?.nt_benchmark;
  const test = bench?.test_metrics_chr21_22;
  const baselineAuc = bench?.baseline_cnn_bilstm_test_auc ?? 0.6058;

  const handleDownloadPng = () => {
    const link = document.createElement("a");
    link.href = `${API_BASE}/api/train/report-image?t=${Date.now()}`;
    link.download = "OncoVariant_v2_Benchmark_300DPI.png";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-6 animate-slide-up">
      {/* TOP 3 STATUS CARDS */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="hud-panel p-5">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <div className="flex justify-between items-start mb-3">
            <div className="text-[#9eff00]">
              <Database className="w-5 h-5" />
            </div>
            <span
              className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                refStatus?.fasta_exists
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                  : "bg-amber-500/10 border-amber-500/30 text-amber-400"
              }`}
            >
              {refStatus?.fasta_exists ? "[ FASTA_FOUND ]" : "[ FASTA_MISSING ]"}
            </span>
          </div>
          <h3 className="text-slate-400 text-[11px] font-mono-hud tracking-widest uppercase">REFERENCE GENOME</h3>
          <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
            {refStatus?.fasta_exists ? "Homo_sapiens.GRCh38.p14" : "N/A"}
          </p>
        </div>

        <div className="hud-panel p-5">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <div className="flex justify-between items-start mb-3">
            <div className="text-[#38bdf8]">
              <Cpu className="w-5 h-5" />
            </div>
            <span
              className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                refStatus?.weights_exists
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-400"
              }`}
            >
              {refStatus?.weights_exists ? "[ WEIGHTS_READY ]" : "[ UNTRAINED ]"}
            </span>
          </div>
          <h3 className="text-slate-400 text-[11px] font-mono-hud tracking-widest uppercase">ACTIVE AI ENGINE</h3>
          <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
            {refStatus?.active_engine || (refStatus?.weights_exists ? "best_model.pth" : "TRAINING REQUIRED")}
          </p>
        </div>

        <div className="hud-panel p-5">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <div className="flex justify-between items-start mb-3">
            <div className="text-[#eab308]">
              <Layers className="w-5 h-5" />
            </div>
            <span
              className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                refStatus?.clinvar_exists
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-400"
              }`}
            >
              {refStatus?.clinvar_exists ? "[ CLINVAR_OK ]" : "[ DISCONNECTED ]"}
            </span>
          </div>
          <h3 className="text-slate-400 text-[11px] font-mono-hud tracking-widest uppercase">CLINICAL KNOWLEDGE BASE</h3>
          <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
            {refStatus?.clinvar_exists ? "NCBI ClinVar SQLite (4.62M)" : "SQLITE DISCONNECTED"}
          </p>
        </div>
      </div>

      {/* PIPELINE FLOW + VERIFIED BENCHMARK CARD (replaces redundant static System Environment) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="hud-panel p-6 lg:col-span-2 flex flex-col justify-between space-y-4">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase">
            ONCOVARIANT v2.0 // CLINICAL INFERENCE PIPELINE
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3.5">
            {[
              { step: "01 // INPUT", title: "VCF INGESTION", desc: "SNP & Indel parsing on GRCh38 with exact 510bp centered windows." },
              { step: "02 // CLINVAR", title: "SQL CLINVAR MATCH", desc: "Sub-millisecond cross-check across 4.62M curated clinical records." },
              { step: "03 // NEURAL", title: "NT-V2-50M + LoRA", desc: "Siamese DNA Foundation Model + Evolutionary LLR + XAI hotspots." },
              { step: "04 // CLINICAL", title: "MENDEL & PGX", desc: "Mix-and-match parental Monte Carlo simulation & drug safety." },
            ].map((item, idx) => (
              <div
                key={idx}
                className="bg-[#080b0f] p-3.5 border border-slate-800 relative hover:border-[#9eff00]/30 transition-all rounded"
              >
                <span className="text-[#9eff00] font-mono-hud font-bold text-[10px] block mb-1">{item.step}</span>
                <h4 className="text-white font-mono-hud font-bold text-[10px] mb-1 uppercase tracking-wider">
                  {item.title}
                </h4>
                <p className="text-slate-400 text-[10px] leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>

        {/* VERIFIED UNSEEN BENCHMARK CARD */}
        <div className="hud-panel p-6 flex flex-col justify-between border-[#9eff00]/25">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="inline-flex items-center gap-1.5 text-xs font-mono-hud font-bold text-[#9eff00] tracking-widest uppercase">
                <Award className="w-4 h-4" />
                CHR 21–22 BENCHMARK
              </span>
              {test && (
                <span className="text-[9px] font-mono-hud px-1.5 py-0.5 rounded bg-[#9eff00]/15 text-[#9eff00] font-bold">
                  +{(test.auc_roc - baselineAuc).toFixed(3)} vs v1
                </span>
              )}
            </div>

            {test ? (
              <div className="grid grid-cols-2 gap-2.5 font-mono-hud">
                <div className="bg-[#080b0f] p-2.5 rounded border border-slate-800">
                  <span className="text-[9px] text-slate-500 block">OVERALL AUC</span>
                  <span className="text-base font-extrabold text-[#9eff00]">{test.auc_roc.toFixed(4)}</span>
                </div>
                <div className="bg-[#080b0f] p-2.5 rounded border border-slate-800">
                  <span className="text-[9px] text-slate-500 block">SNP-ONLY AUC</span>
                  <span className="text-base font-extrabold text-sky-400">{test.snp_only_auc_roc.toFixed(4)}</span>
                </div>
                <div className="bg-[#080b0f] p-2.5 rounded border border-slate-800">
                  <span className="text-[9px] text-slate-500 block">AUPRC</span>
                  <span className="text-sm font-bold text-white">{test.auprc.toFixed(4)}</span>
                </div>
                <div className="bg-[#080b0f] p-2.5 rounded border border-slate-800">
                  <span className="text-[9px] text-slate-500 block">F1-SCORE</span>
                  <span className="text-sm font-bold text-emerald-400">{test.f1.toFixed(4)}</span>
                </div>
              </div>
            ) : (
              <p className="text-xs font-mono-hud text-slate-500 py-4">Chưa có báo cáo benchmark. Hãy train ở Tab 2.</p>
            )}
          </div>

          {test && (
            <button
              type="button"
              onClick={handleDownloadPng}
              className="mt-4 w-full flex items-center justify-center gap-1.5 bg-[#9eff00]/15 hover:bg-[#9eff00]/25 border border-[#9eff00]/40 text-[#9eff00] font-mono-hud font-bold py-2 rounded text-[11px] transition-all"
            >
              <Download className="w-3.5 h-3.5" />
              XUẤT ẢNH BÁO CÁO (PNG 300 DPI)
            </button>
          )}
        </div>
      </div>

      {/* NEURAL NETWORK DESIGN SCHEMATIC */}
      <div className="hud-panel p-5">
        <span className="corner-bl"></span>
        <span className="corner-br"></span>
        <NeuralTopologyMap />
      </div>

      {/* REAL-TIME SYSTEM HARDWARE TELEMETRY */}
      <div className="hud-panel p-5">
        <span className="corner-bl"></span>
        <span className="corner-br"></span>
        <SystemTelemetryWidget />
      </div>
    </div>
  );
}
