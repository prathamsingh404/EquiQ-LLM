"""EquiQ-LLM: Research Workstation & Demonstration Dashboard.

Interactive multi-tab Streamlit dashboard:
- Tab 1: Live Multi-Tier IoT Telemetry & Quantum-LLM Inference Lab
- Tab 2: 7-Model Benchmark Leaderboard & Parameter Efficiency Frontier
- Tab 3: Barren Plateau Prover & Dynamical Lie Algebra Visualizer
- Tab 4: NISQ Decoherence & Real IBM Quantum QPU Hardware Bridge
- Tab 5: Mathematical Foundations & Permutation Equivariance Proofs
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import json
import time
from threading import Lock
import pandas as pd
import streamlit as st
import torch

from transformers import AutoTokenizer
from data_pipeline.iot_dataset import format_telemetry_prompt
from models.llm_injector import EquiQModelWrapper
from quantum.qpu_hardware_runner import (
    build_qiskit_equiq_circuit,
    transpile_and_analyze,
    execute_circuit,
)

CHECKPOINTS = {
    "equiq_llm": "equiq_llm",
    "lora": "classical_lora",
    "mlp": "classical_mlp_adapter",
    "hpc_pqc": "qchft_hpc",
}


@st.cache_resource(max_entries=1)
def load_inference_model(adapter_code, noise_p, path, checkpoint_mtime):
    backbone = "EleutherAI/gpt-neo-125m"
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = EquiQModelWrapper(backbone_name=backbone, adapter_type=adapter_code, noise_p=noise_p)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    if set(state) != expected:
        raise ValueError(f"Incompatible adapter checkpoint: {os.path.basename(path)}")
    model.load_state_dict(state, strict=False)
    return tokenizer, model.eval(), Lock()


def predict_allocation(prompt, adapter_code, noise_p):
    path = os.path.join(os.path.dirname(__file__), "..", "checkpoints", CHECKPOINTS[adapter_code] + "_best.pt")
    tokenizer, model, model_lock = load_inference_model(adapter_code, noise_p, path, os.stat(path).st_mtime_ns)
    enc = tokenizer(prompt, return_tensors="pt")
    observables = {}

    def capture_readout(adapter, inputs, output):
        # One row per token, one column per measured wire, in ascending wire order.
        means = output.mean(dim=0).tolist()
        for wire, value in enumerate(means, start=adapter.n_qubits - adapter.r):
            observables[f"Wire {wire}"] = value

    with model_lock, torch.inference_mode():
        hook = None
        if adapter_code in ("equiq_llm", "hpc_pqc"):
            hook = model.injected_layers[-1].adapter.register_forward_hook(capture_readout)
        try:
            start = time.perf_counter()
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            latency_ms = (time.perf_counter() - start) * 1000
        finally:
            if hook is not None:
                hook.remove()
    return out["prediction"].item(), latency_ms, observables


@st.cache_resource
def inspection_circuit():
    qc = build_qiskit_equiq_circuit(n_qubits=6, n_layers=4, measure=True)
    return qc, transpile_and_analyze(qc)


# Streamlit Page Configuration
st.set_page_config(
    page_title="EquiQ-LLM Research Workstation",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Scientific CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1E88E5, #43A047);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #757575;
        margin-bottom: 20px;
    }
    .metric-card {
        background: rgba(30, 136, 229, 0.05);
        border: 1px solid rgba(30, 136, 229, 0.2);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .badge-pill {
        display: inline-block;
        padding: 3px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 12px;
        background: #E8F5E9;
        color: #2E7D32;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">EquiQ-LLM: Research Workstation</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Permutation-Equivariant Quantum Cross-Hybrid Fine-Tuning for Memory-Constrained Edge Foundation Models</p>',
    unsafe_allow_html=True,
)

# Sidebar

st.sidebar.title("System Control")
st.sidebar.markdown("""
**Backbone:** `EleutherAI/gpt-neo-125m` (Frozen)  
**Quantum Simulator:** `default.qubit` / `default.mixed`

**Rank:** $r = 2$ | **Circuit Layers:** $L = 4$  
**Qubits:** $n = 6$ ($2^6 = 64$ amplitudes)
""")

# Load Benchmark Results If Available
results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
json_summary_path = os.path.join(results_dir, "benchmark_summary.json")
csv_summary_path = os.path.join(results_dir, "benchmark_summary.csv")
bp_json_path = os.path.join(results_dir, "barren_plateau_variance.json")
noise_json_path = os.path.join(results_dir, "noise_robustness.json")
qasm_path = os.path.join(results_dir, "equiq_circuit.qasm")

tabs = st.tabs([
    "🔬 Live IoT Quantum Inference Lab",
    "🏆 7-Model Benchmark Leaderboard",
    "📉 Barren Plateau & Lie Algebra Explorer",
    "⚛️ NISQ Noise & IBM Quantum QPU Bridge",
    "📐 Mathematical Foundations & Proofs",
])

# ==============================================================================
# TAB 1: LIVE INFERENCE LAB
# ==============================================================================
with tabs[0]:
    st.subheader("Interactive 4-Tier IoT Telemetry & Quantum-Assisted Forward Pass")
    st.write("Configure real multi-tier edge network states and evaluate real forward inference through the frozen LLM backbone + quantum adapter.")

    col_telemetry, col_output = st.columns([1.1, 1.2])

    with col_telemetry:
        st.markdown("#### 1. Configure IoT Telemetry State")

        c1, c2 = st.columns(2)
        with c1:
            battery = st.slider("Tier 1: Device Battery (%)", 10.0, 100.0, 45.0, 1.0)
            payload_mb = st.slider("Tier 1: Payload Size (MB)", 0.5, 25.0, 8.5, 0.5)
            wireless_snr = st.slider("Tier 2: Wireless SNR (dB)", 5.0, 35.0, 18.0, 1.0)
        with c2:
            queue_delay = st.slider("Tier 2: Edge Queue Delay (ms)", 1.0, 60.0, 24.0, 1.0)
            fog_cpu = st.slider("Tier 3: Fog CPU Load (%)", 5.0, 95.0, 68.0, 1.0)
            cloud_rtt = st.slider("Tier 4: Cloud RTT Latency (ms)", 40.0, 250.0, 110.0, 5.0)

        prompt_str = format_telemetry_prompt(
            battery, payload_mb, 1500, wireless_snr, 21, queue_delay,
            fog_cpu, 8, 8, cloud_rtt, 260, 0.55,
        )
        st.text_area("Synthesized Natural Language Prompt:", value=prompt_str, height=90, disabled=True)

        st.markdown("#### 2. Select Adapter Architecture")
        adapter_choice = st.selectbox(
            "Target Adapter Branch:",
            ["EquiQ-LLM (Ours: S_n-Equivariant Re-Uploading)", "Classical-LoRA (r=2)", "Classical-MLP-Adapter (r=2)", "QCHFT-HPC (Baseline All-to-All)"],
            index=0,
        )

        adapter_code_map = {
            "EquiQ-LLM (Ours: S_n-Equivariant Re-Uploading)": "equiq_llm",
            "Classical-LoRA (r=2)": "lora",
            "Classical-MLP-Adapter (r=2)": "mlp",
            "QCHFT-HPC (Baseline All-to-All)": "hpc_pqc",
        }
        selected_adapter_code = adapter_code_map[adapter_choice]

        noise_toggle = st.checkbox("Inject Physical NISQ Gate Decoherence (p = 0.01)", value=False,
                                   disabled=selected_adapter_code in ("lora", "mlp"),
                                   help="Simulates gate and readout noise with density matrices. This takes longer on CPU.")
        noise_p = 0.01 if noise_toggle and selected_adapter_code not in ("lora", "mlp") else 0.0

        run_btn = st.button("🚀 Run Live End-to-End Inference Pass", type="primary", width="stretch")

    with col_output:
        st.markdown("#### 3. Real-Time Inference Output")

        inference_key = (prompt_str, selected_adapter_code, noise_p)
        if run_btn:
            with st.spinner("Running the selected adapter on GPT-Neo..."):
                st.session_state.pop("last_prediction", None)
                try:
                    result = predict_allocation(*inference_key)
                    st.session_state.last_prediction = (inference_key, result)
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f"Inference unavailable. Check the GPT-Neo download and adapter checkpoint. {error}")

        last_prediction = st.session_state.get("last_prediction")
        if last_prediction and last_prediction[0] == inference_key:
            alloc_pct, infer_latency_ms, observables = last_prediction[1]
            # Display Allocation Metric
            st.metric(
                label="Predicted Resource Allocation Target (%)",
                value=f"{alloc_pct:.2f}%",
            )
            st.caption(f"Forward pass took {infer_latency_ms:.0f} ms")
            st.progress(min(1.0, max(0.0, alloc_pct / 100.0)))

            # Offload Recommendation
            if alloc_pct < 25.0:
                tier_rec = "🟢 Tier 1: Local Device Execution (Low offload demand)"
            elif alloc_pct < 55.0:
                tier_rec = "🔵 Tier 2: Edge Node Offload (Balanced local latency)"
            elif alloc_pct < 80.0:
                tier_rec = "🟡 Tier 3: Fog Server Offload (High computational task)"
            else:
                tier_rec = "🔴 Tier 4: Central Cloud Offload (Massive multi-tier offload)"
            st.info(f"**Offload Decision Policy:** {tier_rec}")

            if observables:
                st.caption("Mean Pauli-Z expectation over prompt tokens in the last injected adapter")
                st.bar_chart(pd.Series(observables, name="Pauli-Z expectation"))
        else:
            st.info("Adjust the telemetry sliders on the left and click **Run Live End-to-End Inference Pass** to trigger real forward pass execution.")


# ==============================================================================
# TAB 2: BENCHMARK LEADERBOARD
# ==============================================================================
with tabs[1]:
    st.subheader("7-Model Benchmark Leaderboard & Parameter Efficiency")
    st.write("Full evaluation across all 7 models under identical SEED=1755, identical 4-tier IoT dataset, and rank r=2.")

    if os.path.exists(csv_summary_path):
        df_bench = pd.read_csv(csv_summary_path)
        display_df = df_bench[[
            "model_name", "test_r2", "test_mae", "test_rmse",
            "test_accuracy_pct", "quantum_params", "total_trainable_params",
            "noisy_retention_pct", "mean_epoch_time_sec"
        ]].copy()
        display_df.columns = [
            "Model", "Test R²", "MAE (%)", "RMSE (%)",
            "Accuracy ±5%", "Quantum Params (θ)", "Total Trainable",
            "Noise Retention @ p=0.01", "Epoch Time (s)"
        ]
        st.dataframe(
            display_df.style.highlight_max(subset=["Test R²", "Accuracy ±5%"], color="#C8E6C9")
            .highlight_min(subset=["MAE (%)", "Quantum Params (θ)"], color="#E1F5FE"),
            width="stretch",
        )

        c1, c2 = st.columns(2)
        with c1:
            p1 = os.path.join(results_dir, "plots", "benchmark_r2_comparison.png")
            if os.path.exists(p1):
                st.image(p1, caption="Test R² Score across All 7 Architectures", width="stretch")
            p3 = os.path.join(results_dir, "plots", "parameter_efficiency_frontier.png")
            if os.path.exists(p3):
                st.image(p3, caption="Quantum Parameter Efficiency Frontier (Accuracy vs Trainable Parameters)", width="stretch")
        with c2:
            p2 = os.path.join(results_dir, "plots", "benchmark_mae_rmse.png")
            if os.path.exists(p2):
                st.image(p2, caption="MAE & RMSE Error Comparison (%)", width="stretch")
            p4 = os.path.join(results_dir, "plots", "training_loss_curves.png")
            if os.path.exists(p4):
                st.image(p4, caption="Training Loss Convergence Curves", width="stretch")
    else:
        st.warning("Run python training/run_benchmarks.py to generate the leaderboard.")


# ==============================================================================
# TAB 3: BARREN PLATEAU EXPLORER
# ==============================================================================
with tabs[2]:
    st.subheader("Barren Plateau Scaling & Dynamical Lie Algebra (DLA) Analysis")
    st.write("Explore the symmetry bound and compare sampled gradient variances across circuit sizes.")

    col_bp_metrics, col_bp_plot = st.columns([1, 1.2])

    with col_bp_metrics:
        st.markdown("#### Lie Algebra Dimension vs Qubit Scaling")
        n_slider = st.slider("Select Qubit Count ($n$):", 4, 12, 6, step=2)

        dla_hpc = (4 ** n_slider) - 1
        dla_equiq = math.comb(n_slider + 3, 3) - 1
        compression_ratio = dla_hpc / max(1, dla_equiq)

        st.metric("Embeddable Dimension ($2^n$)", f"{2**n_slider}")
        st.metric("Full Operator Space ($4^n - 1$)", f"{dla_hpc:,}")
        st.metric("Symmetric Operator Space (binom(n+3, 3) - 1)", f"{dla_equiq:,}")
        st.metric("Dimension Ratio", f"{compression_ratio:,.1f}x")

        st.caption("These dimensions describe the full traceless operator space and its permutation-invariant subspace. The plot shows empirical gradients for the sampled circuits.")

    with col_bp_plot:
        bp_plot_path = os.path.join(results_dir, "plots", "barren_plateau_scaling.png")
        if os.path.exists(bp_plot_path):
            st.image(bp_plot_path, caption="Empirical Gradient Variance Scaling (Log-Scale)", width="stretch")
        else:
            st.info("Run `python diagnostics/barren_plateau_analyzer.py` to view live plot.")


# ==============================================================================
# TAB 4: NISQ NOISE & IBM QUANTUM QPU BRIDGE
# ==============================================================================
with tabs[3]:
    st.subheader("NISQ Decoherence Simulator & Real IBM Quantum QPU Bridge")
    st.write("Transpile EquiQ-LLM circuits to native IBM superconducting basis gates and execute on real hardware or local StatevectorSampler.")

    c_noise_plot, c_qpu = st.columns([1.1, 1.1])

    with c_noise_plot:
        st.markdown("#### Physical Noise Degradation Curves")
        noise_plot_path = os.path.join(results_dir, "plots", "noise_degradation_curve.png")
        if os.path.exists(noise_plot_path):
            st.image(noise_plot_path, caption="Signal Retention under Depolarizing & Bit-Flip Noise", width="stretch")

        if os.path.exists(noise_json_path):
            with open(noise_json_path) as f:
                noise_data = json.load(f)
            st.json({
                "Noise Levels (p)": noise_data["noise_levels"],
                "HPC-PQC Retention (%)": [round(x, 1) for x in noise_data["hpc_retentions"]],
                "EquiQ-LLM Retention (%)": [round(x, 1) for x in noise_data["equiq_retentions"]],
                "EquiQ + Pauli Twirling (%)": [round(x, 1) for x in noise_data["equiq_mitigated_retentions"]],
            })

    with c_qpu:
        st.markdown("#### Live IBM Quantum Transpilation Inspector")
        qc, metrics = inspection_circuit()

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Transpiled Depth", f"{metrics['circuit_depth']}")
            st.metric("Total Native Gates", f"{metrics['total_gates']}")
        with col_m2:
            st.metric("2-Qubit (CZ) Gates", f"{metrics['two_qubit_gates']}")
            st.metric("Qubits", f"{metrics['num_qubits']}")

        st.markdown("##### Gate Breakdown")
        st.write(metrics["gate_breakdown"])

        token_input = st.text_input("IBM Quantum API Token (Optional):", type="password", help="A token submits this example circuit to an available IBM backend. Leave blank for local sampling.")
        dispatch_btn = st.button("⚡ Run Example Circuit on IBM QPU / Local Sampler")

        if dispatch_btn:
            with st.spinner("Submitting to Quantum Execution Engine..."):
                try:
                    exec_res = execute_circuit(qc, token=token_input, shots=1024)
                except Exception:
                    exec_res = None
                    st.error("Circuit execution failed. For IBM hardware, check your token, account access and job status before retrying.")
            if exec_res:
                st.success(f"Execution Target: **{exec_res['target']}**")
                st.write(f"Job ID: `{exec_res['job_id']}`")
                if "pauli_z_expvals" in exec_res:
                    st.write("**Pauli-Z Expectation Values:**", [round(v, 4) for v in exec_res["pauli_z_expvals"]])

        st.markdown("##### Exported OpenQASM 3.0 Circuit")
        st.code(metrics["qasm3"][:1500] + "\n// ... [truncated for display]", language="qasm")


# ==============================================================================
# TAB 5: MATHEMATICAL FOUNDATIONS
# ==============================================================================
with tabs[4]:
    st.subheader("Mathematical Formulations & Symmetry Invariance Theorems")

    st.markdown(r"""
    ### 1. The $S_n$-Permutation Equivariance Theorem
    Let $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$ be the Hilbert space of $n$ qubits. The symmetric group $S_n$ acts via wire permutations:
    $$P_\pi |i_0 i_1 \dots i_{n-1}\rangle = |i_{\pi^{-1}(0)} \dots i_{\pi^{-1}(n-1)}\rangle, \quad \forall \pi \in S_n$$

    **Theorem:** For any layer $l$, the unitary operator $U_l = U_{ZZ}(\theta_{l,zz}) \cdot \bigotimes_{k=0}^{n-1} \left( R_Y(\theta_{l,y}) R_X(\theta_{l,x}) \right)$ commutes strictly with all wire permutations:
    $$[U_l, P_\pi] = 0, \quad \forall \pi \in S_n, \quad \forall l \in \{1, \dots, L\}$$

    *Proof:*
    1. Single-qubit rotations share identical parameters: $P_\pi \left(\bigotimes_{k=0}^{n-1} R\right) P_\pi^\dagger = \bigotimes_{k=0}^{n-1} R$.
    2. The entangling unitary $U_{ZZ} = \exp\left(-i \frac{\theta_{zz}}{2} \sum_{i < j} Z_i Z_j\right)$ is generated by the symmetric interaction $H_{ZZ} = \sum_{i < j} Z_i Z_j$, which is invariant under any wire index reordering. $\blacksquare$

    ---

    ### 2. Lie Algebra Dimension & Polynomial Bound $\Theta(n^3)$
    The full traceless operator space on $n$ qubits has dimension $4^n-1$.
    The permutation-invariant traceless subspace has dimension $\binom{n+3}{3}-1$.
    This bounds the algebra generated by the tied variational gates. Gradient variance
    also depends on the encoded state, observable and parameter initialization.
    """)
