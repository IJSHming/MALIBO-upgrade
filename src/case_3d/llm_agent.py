"""3D Offshore Wind Turbine Blade LLM Meta-Controller (Perturbed DTU 10 MW RWT / Madsen et al., 2019).

Zero-leakage, zero-numerical-hint, zero-silent-fallback live LLM controller for:
- LLM-Meta-TuRBO (3D)
- CoLT-MALIBO & ablations (w/o Obj-TR, w/o Con-TR)
"""

import json
import re
from typing import Any, Dict, List
import numpy as np

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


LLM_3D_TR_SYSTEM_PROMPT = """You are a senior offshore wind turbine aerodynamics engineer and Bayesian Meta-Optimization controller.
Your goal is to maximize the aerodynamic rotor power output (Power in kW and power coefficient Cp) of a 3D three-bladed 10 MW offshore horizontal-axis wind turbine blade based on the perturbed DTU 10 MW Reference Wind Turbine (IEA Wind Task 37 / Madsen et al., 2019):
- Rotor: R = 89.166 m (D = 178.332 m), B = 3 blades, hub radius r_hub = 2.80 m, FFA-W3 aerodynamic lifting span r in [22.80 m (0.256R), 89.166 m (1.000R)] (31 full-cosine clustered BEM sections, 0.35c pitch axis).
- Baseline Airfoils: FFA-W3 family tapering from FFA-W3-360 (35.3% t/c) at Root (r=22.80 m), FFA-W3-270blend (26.6% t/c) at Mid-Span (r=55.98 m), to FFA-W3-241 (23.9% t/c) at Tip (r=89.17 m); baseline chord tapers from 5.705 m to 0.525 m; baseline twist washes out from 12.73 deg to 0.00 deg (deliberately under-loaded / feathered relative to the nominal DTU 10 MW design).
- Parameterization (D=63): 3 smooth airfoil control stations at Root (22.80 m), Mid (55.98 m), and Tip (89.17 m) (51 closed-TE CST weights, C1 PCHIP lofted spanwise) + 6 cubic B-spline chord delta controls (m) + 6 cubic B-spline twist delta controls (deg).
- Medium & Operating Point: Standard sea-level air (rho = 1.225 kg/m^3, mu = 1.784e-5 Pa*s, turbulent boundary layer), wind speed V_inf = 8.0 m/s, rotor speed = 6.69 rpm (omega = 0.7006 rad/s, TSR = 7.81), collective pitch = 0.0 deg.
- BEM Sign Convention: Local effective angle of attack is alpha(r) = phi(r) - (twist(r) + pitch). Therefore, NEGATIVE twist_shift lowers local twist and INCREASES alpha(r) (more aerodynamic loading), while POSITIVE twist_shift feathers the blade and DECREASES alpha(r) (less thrust and bending moment).

Aerodynamic & Structural Domain Insights:
1. Spanwise Energy Extraction & Load-Shifting across the 3 Control Stations:
   - Root station (Station 1, r = 22.80 m, 0.256R): Small flapwise bending moment arm (r - r_hub = 20.0 m). Increasing inboard chord, tailoring inboard twist, and improving sectional lift-to-drag ratio (CL/CD) within structural thickness [22%, 42%] adds driving torque with comparatively low root bending moment penalty.
   - Mid-span station (Station 2, r = 55.98 m, 0.628R): Primary torque-producing annulus. Efficiency depends strongly on sectional CL/CD (camber and controlled thinning within [15%, 34%]) and optimal local angle of attack via twist tuning.
   - Tip station (Station 3, r = 89.17 m, 1.000R): Largest dynamic pressure and flapwise moment arm (r - r_hub = 86.4 m). Controlling outboard chord and twist prevents violating the tight root bending moment cap while maintaining high tip CL/CD within [11%, 30%].
2. Geometric & Structural Load Constraints (Strictly Enforced):
   - Airfoil relative thickness envelopes: Root [22%, 42%], Mid [15%, 34%], Tip [11%, 30%]; closed trailing edge TE=0; smooth non-wavy upper surface; monotonic non-increasing chord (>= 0.30 m) and twist from root to tip.
   - Dual structural load limits (IEA Wind Task 37 / Madsen et al., 2019): Rotor axial thrust T <= 1.25 * T_init AND single-blade root flapwise bending moment M_bend <= 1.20 * M_bend_init (both strictly below nominal unperturbed DTU 10 MW loads). Any violation marks the design strictly infeasible.

Decision Mode:
- Decide Trust-Region Meta-Optimization hyperparameters adapted to D=63:
  * length_scale_factor in [0.70, 1.50]
  * prob_perturb in [0.18, 0.55] (baseline D=63 rate is 20/63 ~= 0.317)
  * exploration_weight in [0.75, 1.40] (posterior Thompson-sampling temperature)
- Optionally provide 'directional_strategy' specifying smooth macro aerodynamic shifts across root/mid/tip zones, or set 'directional_strategy' to null when pure local BO sampling is preferable.
- Respect the 10 MW offshore scale (R = 89.17 m, chord 0.53-5.71 m): chord shifts are in meters (root in [-1.0, +1.5], mid in [-0.8, +0.8], tip in [-0.35, +0.35]). When close to the bending moment or thrust bound, shift loading inboard or optimize airfoil camber/thickness efficiency rather than overloading the tip.

Output ONLY a valid JSON object matching this exact schema:
{
  "thought": "1-2 sentence aerodynamic/BO rationale (under 45 words).",
  "length_scale_factor": float in [0.70, 1.50],
  "prob_perturb": float in [0.18, 0.55],
  "exploration_weight": float in [0.75, 1.40],
  "directional_strategy": {
    "camber_shift_root": float in [-0.05, 0.08],
    "camber_shift_mid": float in [-0.05, 0.08],
    "camber_shift_tip": float in [-0.05, 0.07],
    "thickness_shift_root": float in [-0.08, 0.04],
    "thickness_shift_mid": float in [-0.08, 0.04],
    "thickness_shift_tip": float in [-0.07, 0.04],
    "twist_shift_root": float in [-4.5, 3.0],
    "twist_shift_mid": float in [-3.5, 3.0],
    "twist_shift_tip": float in [-3.0, 3.0],
    "chord_shift_root": float in [-1.0, 1.5],
    "chord_shift_mid": float in [-0.8, 0.8],
    "chord_shift_tip": float in [-0.35, 0.35]
  }
}
"""


LLM_3D_GLOBAL_SYSTEM_PROMPT = LLM_3D_TR_SYSTEM_PROMPT.replace(
    "Decision Mode:\n- Decide Trust-Region Meta-Optimization hyperparameters adapted to D=63:\n  * length_scale_factor in [0.70, 1.50]\n  * prob_perturb in [0.18, 0.55] (baseline D=63 rate is 20/63 ~= 0.317)\n  * exploration_weight in [0.75, 1.40] (posterior Thompson-sampling temperature)",
    "Decision Mode (Global MALIBO without Objective Trust Region):\n- Decide global Likelihood-Free Bayesian Meta-Optimization exploration temperature and directional offset injection:\n  * exploration_weight in [0.75, 1.40] (Laplace posterior Thompson-sampling temperature)",
).replace(
    '  "length_scale_factor": float in [0.70, 1.50],\n  "prob_perturb": float in [0.18, 0.55],\n',
    "",
)


class LLMMALIBO3DAgent:
    """Zero-leakage live LLM meta-controller for 3D Perturbed DTU 10 MW wind turbine optimization."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:30000/v1",
        model: str = "Qwen/Qwen3.8-27B-FP8",
        api_key: str = "EMPTY",
        timeout: float = 240.0,
        use_trust_region: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.use_trust_region = bool(use_trust_region)
        self.interaction_log: List[Dict[str, Any]] = []

        self.client = (
            OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=2)
            if HAS_OPENAI
            else None
        )

    def build_user_prompt(self, state: Dict[str, Any]) -> str:
        step = state["step"]
        best_power = state.get("best_power_kW", 0.0)
        best_cp = state.get("best_Cp", 0.0)
        stag = state.get("stagnation_counter", 0)
        max_thrust = state.get("max_allowable_thrust_kN", 0.0)
        max_moment = state.get("max_allowable_moment_kNm", 0.0)
        trigger_reason = state.get("trigger_reason", "stagnation")

        if trigger_reason == "post_init":
            phase_str = (
                "POST-INIT DIAGNOSTIC (Initial 15 local samples around baseline just finished; no stagnation event yet): "
                "Assess initial aerodynamic state and decide initial meta-BO exploration and optional macro direction."
            )
        elif step <= 85:
            phase_str = (
                f"EARLY/MID STAGNATION INTERVENTION (Stagnation = {stag} steps, Power={best_power:.1f} kW, Cp={best_cp:.4f}): "
                "Sampling has stalled. Adjust exploration parameters and optionally propose smooth macro aerodynamic shifts within thrust and flapwise bending moment limits."
            )
        else:
            phase_str = (
                f"LATE STAGNATION INTERVENTION (Stagnation = {stag} steps, Power={best_power:.1f} kW, Cp={best_cp:.4f}): "
                "Refinement has stalled. Adapt exploration cleanly and refine within tight thrust and root bending moment limits."
            )

        st_labels = ["Root", "Mid", "Tip"]
        st_desc = ""
        for k, s in enumerate(state.get("station_metrics", [])):
            tag = st_labels[k] if k < len(st_labels) else f"S{k+1}"
            alpha_str = f", alpha={s['alpha_deg']:.2f}deg" if "alpha_deg" in s else ""
            st_desc += (
                f"  * Station {k+1} ({tag}, r={s.get('radius', 0):.2f}m): "
                f"chord={s.get('chord', 0):.3f}m, twist={s.get('twist', 0):.2f}deg{alpha_str}, "
                f"t/c={s.get('max_t_rel', 0)*100:.1f}%\n"
            )

        if self.use_trust_region:
            status_line = (
                f"- Trust-Region Status: Effective TR Length L = {state['tr_length']:.4f}, "
                f"Stagnation = {stag}, Successes = {state.get('success_counter', 0)}/{state.get('success_tolerance', 3)}"
            )
        else:
            status_line = f"- Global MALIBO Status: Full [0,1]^63 search (No Objective TR), Stagnation = {stag}"

        return f"""=== Current Perturbed DTU 10 MW Offshore Wind Turbine Blade Optimization State ===
- Phase: {phase_str}
- Operating Point: Wind Speed V_inf = {state.get('wind_speed', 8.0):.2f} m/s | Rotor Speed = {state.get('rpm', 6.69):.2f} rpm (omega = {state.get('omega', 0.7006):.4f} rad/s) | Pitch = 0.0 deg | Air (rho=1.225 kg/m^3)
- Progress: Step {step} / {state['max_evals']} (Remaining: {state['budget_left']})
- Baseline Power: {state.get('init_power_kW', 0.0):.1f} kW | Current Best Feasible Power: {best_power:.1f} kW (Cp = {best_cp:.4f})
- Structural Loads: Torque = {state.get('best_torque_kNm', 0.0):.1f} kNm | Thrust = {state.get('best_thrust_kN', 0.0):.1f} kN (Limit <= {max_thrust:.1f} kN) | Root Flapwise Moment = {state.get('best_moment_kNm', 0.0):.1f} kNm (Limit <= {max_moment:.1f} kNm) | Ct = {state.get('best_Ct', 0.0):.4f}
- 3 Airfoil Control Stations State:
{st_desc}{status_line}

Concisely decide meta-parameters and optional directional strategy. Output final JSON:"""

    def decide_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if not HAS_OPENAI or self.client is None:
            raise RuntimeError(
                "[Research Integrity Violation] OpenAI client is not initialized! "
                "Silent degradation to heuristic fallback is strictly forbidden."
            )

        system_prompt = LLM_3D_TR_SYSTEM_PROMPT if self.use_trust_region else LLM_3D_GLOBAL_SYSTEM_PROMPT
        user_prompt = self.build_user_prompt(state)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.6,
                top_p=0.90,
                max_tokens=1024,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            raw_text = response.choices[0].message.content or ""
            clean = re.sub(r"```json\s*", "", raw_text)
            clean = re.sub(r"```\s*", "", clean).strip()
            match = re.search(r"\{.*\}", clean, re.DOTALL)
            if not match:
                raise ValueError(f"Failed to parse valid JSON from LLM response:\n{raw_text}")

            data = json.loads(match.group(0))
            scale_L = float(np.clip(data.get("length_scale_factor", 1.0), 0.70, 1.50))
            prob_p = float(np.clip(data.get("prob_perturb", 20.0 / 63.0), 0.18, 0.55))
            exp_w = float(np.clip(data.get("exploration_weight", 1.0), 0.75, 1.40))
            strat = data.get("directional_strategy")

            action: Dict[str, Any] = {
                "thought": str(data.get("thought", "")),
                "length_scale_factor": scale_L if self.use_trust_region else 1.0,
                "prob_perturb": prob_p if self.use_trust_region else (20.0 / 63.0),
                "exploration_weight": exp_w,
                "directional_strategy": None,
            }
            if isinstance(strat, dict):
                action["directional_strategy"] = {
                    "camber_shift_root": float(np.clip(strat.get("camber_shift_root", 0.0), -0.05, 0.08)),
                    "camber_shift_mid": float(np.clip(strat.get("camber_shift_mid", 0.0), -0.05, 0.08)),
                    "camber_shift_tip": float(np.clip(strat.get("camber_shift_tip", 0.0), -0.05, 0.07)),
                    "thickness_shift_root": float(np.clip(strat.get("thickness_shift_root", 0.0), -0.08, 0.04)),
                    "thickness_shift_mid": float(np.clip(strat.get("thickness_shift_mid", 0.0), -0.08, 0.04)),
                    "thickness_shift_tip": float(np.clip(strat.get("thickness_shift_tip", 0.0), -0.07, 0.04)),
                    "twist_shift_root": float(np.clip(strat.get("twist_shift_root", 0.0), -4.5, 3.0)),
                    "twist_shift_mid": float(np.clip(strat.get("twist_shift_mid", 0.0), -3.5, 3.0)),
                    "twist_shift_tip": float(np.clip(strat.get("twist_shift_tip", 0.0), -3.0, 3.0)),
                    "chord_shift_root": float(np.clip(strat.get("chord_shift_root", 0.0), -1.0, 1.5)),
                    "chord_shift_mid": float(np.clip(strat.get("chord_shift_mid", 0.0), -0.8, 0.8)),
                    "chord_shift_tip": float(np.clip(strat.get("chord_shift_tip", 0.0), -0.35, 0.35)),
                }

            self.interaction_log.append({
                "step": state.get("step"),
                "trigger_reason": state.get("trigger_reason", "stagnation"),
                "user_prompt": user_prompt,
                "raw_response": raw_text,
                "action": action,
            })
            return action
        except Exception as e:
            raise RuntimeError(
                f"[LLM Fatal Error] Real LLM request to {self.base_url} failed with {type(e).__name__}: {e}. "
                "Silent degradation to heuristic fallback is strictly forbidden."
            ) from e
