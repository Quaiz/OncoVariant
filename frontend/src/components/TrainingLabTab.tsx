import type { RefObject } from "react";
import { Activity, Play, Sliders, ChevronDown, ChevronUp, Download } from "lucide-react";
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
} from "recharts";
import { API_BASE, TrainingHeartbeatTelemetry } from "./TelemetryWidgets";

interface TrainingLabTabProps {
  mounted: boolean;
  trainConfig: any;
  setTrainConfig: (cfg: any) => void;
  showAdvancedTrain: boolean;
  setShowAdvancedTrain: (v: boolean) => void;
  switchTrainMode: (mode: "nt_lora" | "cnn_bilstm") => void;
  trainingInfo: any;
  startingTrain: boolean;
  startTraining: () => void;
  stopTraining: () => void;
  logsContainerRef: RefObject<HTMLDivElement | null>;
  savedBenchmark: any;
}

export function TrainingLabTab({
  mounted,
  trainConfig,
  setTrainConfig,
  showAdvancedTrain,
  setShowAdvancedTrain,
  switchTrainMode,
  trainingInfo,
  startingTrain,
  startTraining,
  stopTraining,
  logsContainerRef,
  savedBenchmark,
}: TrainingLabTabProps) {
  const activeMode = trainingInfo.is_training ? trainingInfo.model_mode : trainConfig.model_mode;

  // Hydrate saved benchmark history & test metrics when idle so charts are never empty on tab open
  const isShowingSaved =
    !trainingInfo.is_training &&
    trainingInfo.history.length === 0 &&
    activeMode === "nt_lora" &&
    Boolean(savedBenchmark?.history?.length);

  const displayHistory = isShowingSaved ? savedBenchmark.history : trainingInfo.history;
  const displayTestMetrics =
    trainingInfo.test_metrics || (isShowingSaved ? savedBenchmark?.test_metrics_chr21_22 : null);

  const ablationBars = displayTestMetrics
    ? [
        { name: "Random", auc: 0.5, fill: "#475569" },
        { name: "v1 CNN-BiLSTM", auc: savedBenchmark?.baseline_cnn_bilstm_test_auc ?? 0.6058, fill: "#f59e0b" },
        { name: "v2 SNP-Only", auc: displayTestMetrics.snp_only_auc_roc, fill: "#38bdf8" },
        { name: "v2 Overall", auc: displayTestMetrics.auc_roc, fill: "#9eff00" },
      ]
    : [];

  const handleDownloadReportPng = () => {
    const link = document.createElement("a");
    link.href = `${API_BASE}/api/train/report-image?t=${Date.now()}`;
    link.download = "OncoVariant_v2_Benchmark_300DPI.png";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 animate-slide-up">
      {/* LEFT: TRAINING CONFIG */}
      <div className={`hud-panel p-6 h-fit relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
        <span className="corner-bl"></span>
        <span className="corner-br"></span>
        <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">
          TRAINING LAB PARAMS
        </h3>
        <div className="space-y-4 font-mono-hud">
          <div>
            <label className="text-[10px] text-slate-500 block mb-1.5">AI ARCHITECTURE ENGINE</label>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={trainingInfo.is_training}
                onClick={() => switchTrainMode("nt_lora")}
                className={`px-2.5 py-2 rounded text-[10px] font-bold border transition-all text-left ${
                  trainConfig.model_mode === "nt_lora"
                    ? "bg-[#9eff00]/15 border-[#9eff00] text-[#9eff00]"
                    : "bg-[#080b0f] border-slate-800 text-slate-400 hover:border-slate-700"
                }`}
              >
                <div className="uppercase">NT-v2-50M + LoRA</div>
                <div className="text-[8px] text-slate-400 font-normal mt-0.5">ClinVar • 510bp • v2.0</div>
              </button>
              <button
                type="button"
                disabled={trainingInfo.is_training}
                onClick={() => switchTrainMode("cnn_bilstm")}
                className={`px-2.5 py-2 rounded text-[10px] font-bold border transition-all text-left ${
                  trainConfig.model_mode === "cnn_bilstm"
                    ? "bg-sky-500/15 border-sky-400 text-sky-400"
                    : "bg-[#080b0f] border-slate-800 text-slate-400 hover:border-slate-700"
                }`}
              >
                <div className="uppercase">CNN-BiLSTM</div>
                <div className="text-[8px] text-slate-400 font-normal mt-0.5">MAF Baseline • 101bp</div>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-[10px] text-slate-500 block mb-1">NUM_EPOCHS</label>
              <input
                type="number"
                value={trainConfig.epochs}
                onChange={(e) => setTrainConfig({ ...trainConfig, epochs: parseInt(e.target.value) || 1 })}
                className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
              />
            </div>
            <div>
              <label className="text-[10px] text-slate-500 block mb-1">BATCH_SIZE</label>
              <input
                type="number"
                value={trainConfig.batch_size}
                onChange={(e) => setTrainConfig({ ...trainConfig, batch_size: parseInt(e.target.value) || 16 })}
                className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-[10px] text-slate-500 block mb-1">TRAIN_SAMPLES</label>
              <input
                type="number"
                value={trainConfig.max_train_samples}
                onChange={(e) => setTrainConfig({ ...trainConfig, max_train_samples: parseInt(e.target.value) || 1000 })}
                className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
              />
            </div>
            <div>
              <label className="text-[10px] text-slate-500 block mb-1">VAL_SAMPLES</label>
              <input
                type="number"
                value={trainConfig.max_val_samples}
                onChange={(e) => setTrainConfig({ ...trainConfig, max_val_samples: parseInt(e.target.value) || 400 })}
                className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
              />
            </div>
          </div>

          {/* ADVANCED HYPERPARAMETERS COLLAPSIBLE */}
          <div className="pt-2 border-t border-slate-900/80">
            <button
              type="button"
              onClick={() => setShowAdvancedTrain(!showAdvancedTrain)}
              className="w-full flex items-center justify-between text-[11px] text-[#9eff00]/80 hover:text-[#9eff00] transition-colors py-1.5 font-bold uppercase tracking-wider"
            >
              <span className="flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5" />
                TRỌNG SỐ & SIÊU THAM SỐ
              </span>
              {showAdvancedTrain ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>

            {showAdvancedTrain && (
              <div className="mt-2 space-y-3 p-3 rounded bg-[#040608] border border-slate-900/90">
                <div>
                  <div className="flex justify-between items-center mb-1">
                    <label className="text-[10px] text-slate-400">LEARNING RATE</label>
                    <span className="text-[10px] text-[#9eff00] font-mono">{trainConfig.learning_rate}</span>
                  </div>
                  <input
                    type="number"
                    step="0.0001"
                    min="0.00001"
                    max="0.05"
                    value={trainConfig.learning_rate}
                    onChange={(e) =>
                      setTrainConfig({ ...trainConfig, learning_rate: parseFloat(e.target.value) || 0.0003 })
                    }
                    className="w-full bg-[#080b0f] border border-slate-800 rounded px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
                  />
                </div>

                {trainConfig.model_mode === "nt_lora" ? (
                  <>
                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <label className="text-[10px] text-slate-400">LORA RANK (r)</label>
                        <span className="text-[10px] text-[#9eff00] font-mono">r = {trainConfig.lora_r}</span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        {[4, 8, 16].map((rVal) => (
                          <button
                            key={rVal}
                            type="button"
                            onClick={() => setTrainConfig({ ...trainConfig, lora_r: rVal })}
                            className={`py-1 rounded text-[10px] font-bold border ${
                              trainConfig.lora_r === rVal
                                ? "bg-[#9eff00]/20 border-[#9eff00] text-[#9eff00]"
                                : "bg-[#080b0f] border-slate-800 text-slate-400"
                            }`}
                          >
                            r = {rVal}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between items-center mb-1">
                        <label className="text-[10px] text-slate-400">DNA CONTEXT WINDOW</label>
                        <span className="text-[10px] text-sky-400 font-mono">{trainConfig.window_size} bp</span>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[300, 510].map((wVal) => (
                          <button
                            key={wVal}
                            type="button"
                            onClick={() => setTrainConfig({ ...trainConfig, window_size: wVal })}
                            className={`py-1 rounded text-[10px] font-bold border ${
                              trainConfig.window_size === wVal
                                ? "bg-sky-500/20 border-sky-400 text-sky-400"
                                : "bg-[#080b0f] border-slate-800 text-slate-400"
                            }`}
                          >
                            {wVal}bp ({wVal / 6} 6-mers)
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                ) : (
                  <div>
                    <div className="flex justify-between items-center mb-1">
                      <label className="text-[10px] text-slate-400">PEARSON LOSS WEIGHT</label>
                      <span className="text-[10px] text-[#9eff00] font-mono">{trainConfig.pearson_weight}</span>
                    </div>
                    <input
                      type="range"
                      step="0.05"
                      min="0"
                      max="2.0"
                      value={trainConfig.pearson_weight}
                      onChange={(e) => setTrainConfig({ ...trainConfig, pearson_weight: parseFloat(e.target.value) })}
                      className="w-full accent-[#9eff00] cursor-pointer"
                    />
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="text-[10px] text-slate-400 block mb-1">WEIGHT DECAY</label>
                    <input
                      type="number"
                      step="0.0005"
                      min="0"
                      max="0.1"
                      value={trainConfig.weight_decay}
                      onChange={(e) =>
                        setTrainConfig({ ...trainConfig, weight_decay: parseFloat(e.target.value) || 0.0001 })
                      }
                      className="w-full bg-[#080b0f] border border-slate-800 rounded px-2 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between items-center mb-1">
                      <label className="text-[10px] text-slate-400">DROPOUT</label>
                      <span className="text-[10px] text-[#9eff00] font-mono">{Math.round(trainConfig.dropout * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      step="0.05"
                      min="0"
                      max="0.7"
                      value={trainConfig.dropout}
                      onChange={(e) => setTrainConfig({ ...trainConfig, dropout: parseFloat(e.target.value) })}
                      className="w-full accent-[#9eff00] cursor-pointer mt-1.5"
                    />
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* LIVE PROGRESS BAR */}
          {trainingInfo.is_training && (
            <div className="p-2.5 rounded bg-[#040608] border border-[#9eff00]/30 space-y-1.5">
              <div className="flex justify-between text-[10px]">
                <span className="text-[#9eff00] font-bold">
                  EPOCH {trainingInfo.current_epoch}/{trainingInfo.total_epochs}
                  {trainingInfo.total_batches > 0
                    ? ` • BATCH ${trainingInfo.current_batch}/${trainingInfo.total_batches}`
                    : ""}
                </span>
                <span className="text-white font-bold">{trainingInfo.progress_pct || 0}%</span>
              </div>
              <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
                <div
                  className="bg-[#9eff00] h-full transition-all duration-300"
                  style={{ width: `${Math.min(100, trainingInfo.progress_pct || 0)}%` }}
                />
              </div>
            </div>
          )}

          {/* ACTION BUTTONS */}
          <div className="flex gap-2 mt-4">
            <button
              onClick={startTraining}
              disabled={startingTrain || trainingInfo.is_training}
              className="flex-1 flex items-center justify-center gap-2 bg-[#9eff00] text-black font-mono-hud font-bold py-2.5 rounded text-xs hover:bg-[#aef010] disabled:bg-slate-800 disabled:text-slate-500 transition-all hover:scale-[1.02] active:scale-[0.98]"
            >
              <Play className="w-4 h-4" />
              {trainingInfo.is_training ? "TRAINING..." : startingTrain ? "STARTING..." : "EXECUTE_TRAINING"}
            </button>
            {trainingInfo.is_training && (
              <button
                onClick={stopTraining}
                disabled={trainingInfo.stop_requested}
                className="px-3.5 py-2.5 bg-rose-600/90 hover:bg-rose-500 disabled:bg-slate-800 text-white font-mono-hud font-bold rounded text-xs transition-all"
              >
                {trainingInfo.stop_requested ? "STOPPING..." : "STOP"}
              </button>
            )}
          </div>

          <div className="pt-4 border-t border-slate-900">
            <TrainingHeartbeatTelemetry isTraining={trainingInfo.is_training} batchMetrics={trainingInfo.batch_metrics} />
          </div>
        </div>
      </div>

      {/* RIGHT: CHARTS & LOGS PANEL */}
      <div className="lg:col-span-2 space-y-6">
        {/* HELD-OUT CHR 21-22 TEST RESULT BANNER (SINGLE CLEAN PNG BUTTON) */}
        {displayTestMetrics && (
          <div className="hud-panel p-5 border-[#9eff00]/40 bg-[#9eff00]/5">
            <span className="corner-bl"></span>
            <span className="corner-br"></span>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                <h3 className="text-xs font-mono-hud font-bold text-[#9eff00] tracking-widest uppercase">
                  HELD-OUT BENCHMARK // CHR 21 & 22 ({displayTestMetrics.num_samples} VARIANTS)
                </h3>
                <span className="text-[9px] font-mono-hud px-2 py-0.5 rounded bg-slate-900 text-slate-300 border border-slate-700">
                  {isShowingSaved ? "LAST SAVED RUN" : "CURRENT RUN"}
                </span>
              </div>
              <button
                type="button"
                onClick={handleDownloadReportPng}
                className="inline-flex items-center gap-1.5 text-[10px] font-mono-hud px-3 py-1 rounded bg-[#9eff00] text-black font-bold hover:bg-[#aef010] transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                TẢI ẢNH PNG (300 DPI)
              </button>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3 font-mono-hud">
              <div className="bg-[#080b0f] p-3 rounded border border-slate-800 text-center">
                <span className="text-[9px] text-slate-500 block">OVERALL AUC-ROC</span>
                <span className="text-lg font-extrabold text-[#9eff00]">{displayTestMetrics.auc_roc.toFixed(4)}</span>
              </div>
              <div className="bg-[#080b0f] p-3 rounded border border-slate-800 text-center">
                <span className="text-[9px] text-slate-500 block">SNP-ONLY AUC</span>
                <span className="text-lg font-extrabold text-sky-400">
                  {displayTestMetrics.snp_only_auc_roc.toFixed(4)}
                </span>
              </div>
              <div className="bg-[#080b0f] p-3 rounded border border-slate-800 text-center">
                <span className="text-[9px] text-slate-500 block">AUPRC</span>
                <span className="text-lg font-extrabold text-white">{displayTestMetrics.auprc.toFixed(4)}</span>
              </div>
              <div className="bg-[#080b0f] p-3 rounded border border-slate-800 text-center">
                <span className="text-[9px] text-slate-500 block">F1-SCORE</span>
                <span className="text-lg font-extrabold text-emerald-400">{displayTestMetrics.f1.toFixed(4)}</span>
              </div>
              <div className="bg-[#080b0f] p-3 rounded border border-slate-800 text-center">
                <span className="text-[9px] text-slate-500 block">SENS / SPEC</span>
                <span className="text-sm font-bold text-slate-200 mt-1 block">
                  {(displayTestMetrics.sensitivity * 100).toFixed(1)}% /{" "}
                  {(displayTestMetrics.specificity * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>
        )}

        {/* SPLIT TELEMETRY CHARTS */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* LOSS CHART */}
          <div className={`hud-panel p-5 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
            <span className="corner-bl"></span>
            <span className="corner-br"></span>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase">LOSS TELEMETRY</h3>
              {trainingInfo.is_training && displayHistory.length === 0 && trainingInfo.batch_metrics?.length > 0 && (
                <span className="text-[9px] font-mono-hud px-2 py-0.5 rounded bg-[#9eff00]/15 text-[#9eff00] border border-[#9eff00]/30 animate-pulse">
                  LIVE BATCH
                </span>
              )}
            </div>
            {mounted && displayHistory.length > 0 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={displayHistory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <YAxis stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                    <Legend wrapperStyle={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#3b82f6" strokeWidth={2} activeDot={{ r: 6 }} />
                    <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : mounted && trainingInfo.batch_metrics?.length > 1 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trainingInfo.batch_metrics.map((m: any, i: number) => ({ step: m.step || i + 1, loss: m.loss }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="step" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <YAxis domain={["auto", "auto"]} stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                    <Legend wrapperStyle={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Line type="monotone" dataKey="loss" name="Live Batch Loss" stroke="#3b82f6" strokeWidth={2} dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-56 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                <Activity className="w-7 h-7 text-slate-600 mb-2" />
                <p className="text-slate-500 font-mono-hud text-xs">[ LOSS_PENDING ]</p>
              </div>
            )}
          </div>

          {/* AUC-ROC / CORRELATION CHART */}
          <div className={`hud-panel p-5 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
            <span className="corner-bl"></span>
            <span className="corner-br"></span>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase">
                {activeMode === "nt_lora"
                  ? displayHistory.length > 0
                    ? "VAL AUC-ROC (CHR 8 & 9)"
                    : "LIVE BATCH ACCURACY"
                  : "CORRELATION TELEMETRY"}
              </h3>
              {trainingInfo.is_training && displayHistory.length === 0 && trainingInfo.batch_metrics?.some((m: any) => m.acc !== undefined) && (
                <span className="text-[9px] font-mono-hud px-2 py-0.5 rounded bg-sky-500/15 text-sky-400 border border-sky-400/30 animate-pulse">
                  LIVE BATCH
                </span>
              )}
            </div>
            {mounted && displayHistory.length > 0 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  {activeMode === "nt_lora" ? (
                    <LineChart data={displayHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <YAxis domain={[0.7, 1.0]} stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                      <Legend wrapperStyle={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <Line type="monotone" dataKey="auc_roc" name="Val AUC" stroke="#9eff00" strokeWidth={2} activeDot={{ r: 6 }} />
                      <Line type="monotone" dataKey="snp_only_auc_roc" name="SNP-Only" stroke="#38bdf8" strokeWidth={2} />
                      <Line type="monotone" dataKey="auprc" name="AUPRC" stroke="#f59e0b" />
                    </LineChart>
                  ) : (
                    <LineChart data={displayHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <YAxis domain={[-0.2, 1.0]} stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                      <Legend wrapperStyle={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                      <Line type="monotone" dataKey="pearson_r" name="Pearson r" stroke="#9eff00" />
                      <Line type="monotone" dataKey="spearman_rho" name="Spearman rho" stroke="#38bdf8" />
                    </LineChart>
                  )}
                </ResponsiveContainer>
              </div>
            ) : mounted && activeMode === "nt_lora" && trainingInfo.batch_metrics?.some((m: any) => m.acc !== undefined) ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={trainingInfo.batch_metrics
                      .filter((m: any) => m.acc !== undefined)
                      .map((m: any, i: number) => ({ step: m.step || i + 1, acc: m.acc }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="step" stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <YAxis domain={[0.3, 1.0]} stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                    <Legend wrapperStyle={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Line type="monotone" dataKey="acc" name="Live Batch Acc" stroke="#9eff00" strokeWidth={2} dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-56 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                <Activity className="w-7 h-7 text-slate-600 mb-2" />
                <p className="text-slate-500 font-mono-hud text-xs">
                  {activeMode === "nt_lora" ? "[ AUC_PENDING ]" : "[ CORR_PENDING ]"}
                </p>
              </div>
            )}
          </div>
        </div>

        {/* THIRD CHART: LIVE ROC CURVE OR ABLATION COMPARISON (ZERO EMPTY STATE!) */}
        <div className={`hud-panel p-5 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-3">
            {activeMode === "nt_lora"
              ? trainingInfo.roc_data?.length > 0
                ? "LIVE VALIDATION ROC CURVE (PATHOGENIC VS BENIGN — CHR 8 & 9)"
                : "ABLATION COMPARISON ON UNSEEN TEST (CHR 21 & 22 AUC-ROC)"
              : "VALIDATION PREDICTIONS VS TARGETS SCATTER"}
          </h3>
          {activeMode === "nt_lora" ? (
            mounted && trainingInfo.roc_data?.length > 0 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trainingInfo.roc_data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="fpr"
                      type="number"
                      domain={[0, 1]}
                      stroke="#64748b"
                      style={{ fontSize: 10, fontFamily: "Share Tech Mono" }}
                      label={{ value: "False Positive Rate", position: "insideBottom", offset: -5, fill: "#64748b", fontSize: 10 }}
                    />
                    <YAxis
                      domain={[0, 1]}
                      stroke="#64748b"
                      style={{ fontSize: 10, fontFamily: "Share Tech Mono" }}
                      label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", offset: 12, fill: "#64748b", fontSize: 10 }}
                    />
                    <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                    <Line type="monotone" dataKey="tpr" name="OncoVariant v2.0 ROC" stroke="#9eff00" strokeWidth={2.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : mounted && ablationBars.length > 0 ? (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ablationBars} margin={{ top: 10, right: 16, bottom: 0, left: -12 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <YAxis domain={[0, 1.0]} stroke="#64748b" style={{ fontSize: 10, fontFamily: "Share Tech Mono" }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }}
                      formatter={(val: any) => [Number(val).toFixed(4), "Test AUC-ROC"]}
                    />
                    <Bar dataKey="auc" radius={[4, 4, 0, 0]} barSize={56}>
                      {ablationBars.map((entry, idx) => (
                        <Cell key={idx} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="h-56 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                <Activity className="w-7 h-7 text-slate-600 mb-2" />
                <p className="text-slate-500 font-mono-hud text-xs">[ ROC_CURVE_PENDING // EXECUTE TRAINING FIRST ]</p>
              </div>
            )
          ) : mounted && trainingInfo.scatter_data?.length > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" dataKey="x" name="Predicted" stroke="#64748b" style={{ fontSize: 10 }} />
                  <YAxis type="number" dataKey="y" name="Target" stroke="#64748b" style={{ fontSize: 10 }} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                  <Scatter name="Validation Samples" data={trainingInfo.scatter_data} fill="#9eff00" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
              <Activity className="w-7 h-7 text-slate-600 mb-2" />
              <p className="text-slate-500 font-mono-hud text-xs">[ SCATTER_PENDING // EXECUTE TRAINING FIRST ]</p>
            </div>
          )}
        </div>

        {/* LOGS TERMINAL */}
        <div className="hud-panel p-5 bg-black/40">
          <span className="corner-bl"></span>
          <span className="corner-br"></span>
          <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-3">TERMINAL LOG</h3>
          <div
            ref={logsContainerRef}
            className="h-40 overflow-y-auto font-mono-hud text-[11px] text-emerald-400 space-y-1.5 p-3.5 rounded border border-slate-800 bg-[#080b0f]/80"
          >
            {trainingInfo.logs.length === 0 && !trainingInfo.is_training && (
              <div className="text-slate-500">
                {`> Sẵn sàng huấn luyện. Biểu đồ phía trên đang hiển thị kết quả lượt train đã lưu gần nhất (Chr 21-22 AUC: ${
                  displayTestMetrics ? displayTestMetrics.auc_roc.toFixed(4) : "N/A"
                }).`}
              </div>
            )}
            {trainingInfo.logs.map((log: string, idx: number) => (
              <div key={idx}>{`> ${log}`}</div>
            ))}
            {trainingInfo.is_training && (
              <div className="animate-pulse text-[#9eff00]">
                {`> [LIVE] Đang xử lý Epoch ${trainingInfo.current_epoch}/${trainingInfo.total_epochs} • Batch ${trainingInfo.current_batch}/${trainingInfo.total_batches} (${trainingInfo.progress_pct || 0}%)...`}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
