"""3D Marine Hydrokinetic / Tidal Current Turbine Blade LLM Meta-Controller (Bahaj et al., 2007).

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


LLM_3D_TR_SYSTEM_PROMPT = """You are a senior marine hydrodynamics engineer and Bayesian Meta-Optimization controller.
Your goal is to maximize the hydrodynamic rotor power output (Power in W and power coefficient Cp) of a 3D horizontal-axis marine tidal current turbine blade modeled on the University of Southampton Bahaj et al. (2007) reference rotor:
- Rotor: R = 0.400 m (D = 0.800 m), B = 3 blades, hydrodynamic lifting span r in [0.080 m (0.20R), 0.400 m (1.00R)] (31 full-cosine clustered BEM sections, 0.30c pitch axis).
- Baseline Hydrofoils: NACA 63-8xx series tapering from 24.0% t/c at Root (r=0.080 m), 16.6% t/c at Mid-Span (r=0.240 m), to 12.6% t/c at Tip (r=0.400 m); baseline chord tapers from 0.0500 m to 0.0200 m; baseline pre-twist spans 15.0 deg to 0.0 deg plus collective tip pitch.
- Parameterization (D=63): 3 smooth hydrofoil control stations at Root (0.080 m), Mid (0.240 m), and Tip (0.400 m) (51 closed-TE CST weights, C1 PCHIP lofted spanwise) + 6 cubic B-spline chord delta controls (m) + 6 cubic B-spline twist delta controls (deg).
- Medium & Operating Point: Seawater (rho = 1025 kg/m^3, mu = 1.08e-3 Pa*s), uniform current inflow V_inf = 1.73 m/s, rotor speed = 206.5 rpm (TSR = 5.0), collective hub pitch = 25.0 deg (tip pitch = 10.0 deg).
- BEM Sign Convention: Local effective angle of attack is alpha(r) = phi(r) - (twist(r) + tip_pitch). Therefore, NEGATIVE twist_shift lowers local pitch and INCREASES alpha(r) (more hydrodynamic loading), while POSITIVE twist_shift feathers the blade and DECREASES alpha(r) (less loading/thrust).

Hydrodynamic & Structural Domain Insights:
1. Spanwise Energy Extraction across the 3 Control Stations:
   - Root station (Station 1, r = 0.080 m, 0.20R): High structural bending moment; requires thick hydrofoil (t/c in [16%, 30%]) and steep inflow angle matching without root stall.
   - Mid-span station (Station 2, r = 0.240 m, 0.60R): Primary torque-producing annulus. Efficiency depends strongly on sectional lift-to-drag ratio (CL/CD), optimal local angle of attack via twist tuning, smooth camber, and chord taper.
   - Tip station (Station 3, r = 0.400 m, 1.00R): Highest dynamic pressure and tip-loss / thrust sensitivity. Moderate thickness (t/c in [8%, 20%]), smooth twist wash-out, and controlled chord balance power against axial thrust.
2. Geometric & Structural Constraints (Strictly Enforced):
   - Hydrofoil thickness envelopes: Root [16%, 30%], Mid [11%, 24%], Tip [8%, 20%]; closed trailing edge TE=0; smooth non-wavy upper surface; monotonic non-increasing chord (>= 0.012 m) and twist from root to tip.
   - Rotor axial thrust must strictly satisfy: T <= 1.15 * T_baseline. Any violation marks the design infeasible.

Decision Mode:
- Decide Trust-Region Meta-Optimization hyperparameters adapted to D=63:
  * length_scale_factor in [0.70, 1.50]
  * prob_perturb in [0.18, 0.55] (baseline D=63 rate is 20/63 ~= 0.317)
  * exploration_weight in [0.75, 1.40] (posterior Thompson-sampling temperature)
- Optionally provide 'directional_strategy' specifying smooth macro hydrodynamic shifts across root/mid/tip zones, or set 'directional_strategy' to null when pure local BO sampling is preferable.
- Respect the small model scale (R = 0.40 m, chord 0.020-0.050 m): chord shifts are in meters within [-0.008, +0.008] m. When close to the thrust bound, prefer twist/camber/thickness efficiency tuning over large outboard chord increases.

Output ONLY a valid JSON object matching this exact schema:
{
  "thought": "1-2 sentence hydrodynamic/BO rationale (under 45 words).",
  "length_scale_factor": float in [0.70, 1.50],
  "prob_perturb": float in [0.18, 0.55],
  "exploration_weight": float in [0.75, 1.40],
  "directional_strategy": {
    "camber_shift_root": float in [-0.05, 0.06],
    "camber_shift_mid": float in [-0.05, 0.06],
    "camber_shift_tip": float in [-0.05, 0.06],
    "thickness_shift_root": float in [-0.04, 0.04],
    "thickness_shift_mid": float in [-0.04, 0.04],
    "thickness_shift_tip": float in [-0.04, 0.04],
    "twist_shift_root": float in [-4.0, 3.0],
    "twist_shift_mid": float in [-3.5, 3.0],
    "twist_shift_tip": float in [-3.0, 3.0],
    "chord_shift_root": float in [-0.008, 0.008],
    "chord_shift_mid": float in [-0.007, 0.007],
    "chord_shift_tip": float in [-0.005, 0.005]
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
    """Zero-leakage live LLM meta-controller for 3D Bahaj (2007) tidal turbine optimization."""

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
        best_power = state.get("best_power_W", 0.0)
        best_cp = state.get("best_Cp", 0.0)
        stag = state.get("stagnation_counter", 0)
        max_thrust = state.get("max_allowable_thrust_N", 0.0)
        trigger_reason = state.get("trigger_reason", "stagnation")

        if trigger_reason == "post_init":
            phase_str = (
                "POST-INIT DIAGNOSTIC (Initial 15 local samples around baseline just finished; no stagnation event yet): "
                "Assess initial hydrodynamic state and decide initial meta-BO exploration and optional macro direction."
            )
        elif step <= 85:
            phase_str = (
                f"EARLY/MID STAGNATION INTERVENTION (Stagnation = {stag} steps, Power={best_power:.1f} W, Cp={best_cp:.4f}): "
                "Sampling has stalled. Adjust exploration parameters and optionally propose smooth macro hydrodynamic shifts within thrust limits."
            )
        else:
            phase_str = (
                f"LATE STAGNATION INTERVENTION (Stagnation = {stag} steps, Power={best_power:.1f} W, Cp={best_cp:.4f}): "
                "Refinement has stalled. Adapt exploration cleanly and refine within tight structural thrust limits."
            )

        st_labels = ["Root", "Mid", "Tip"]
        st_desc = ""
        for k, s in enumerate(state.get("station_metrics", [])):
            tag = st_labels[k] if k < len(st_labels) else f"S{k+1}"
            alpha_str = f", alpha={s['alpha_deg']:.2f}deg" if "alpha_deg" in s else ""
            st_desc += (
                f"  * Station {k+1} ({tag}, r={s.get('radius', 0):.3f}m): "
                f"chord={s.get('chord', 0):.4f}m, twist={s.get('twist', 0):.2f}deg{alpha_str}, "
                f"t/c={s.get('max_t_rel', 0)*100:.1f}%\n"
            )

        if self.use_trust_region:
            status_line = (
                f"- Trust-Region Status: Effective TR Length L = {state['tr_length']:.4f}, "
                f"Stagnation = {stag}, Successes = {state.get('success_counter', 0)}/{state.get('success_tolerance', 3)}"
            )
        else:
            status_line = f"- Global MALIBO Status: Full [0,1]^63 search (No Objective TR), Stagnation = {stag}"

        return f"""=== Current Bahaj (2007) 3D Marine Tidal Turbine Blade Optimization State ===
- Phase: {phase_str}
- Operating Point: Flow Speed V_inf = {state.get('flow_speed', 1.73):.2f} m/s | Rotor Speed = {state.get('rpm', 206.5):.1f} rpm (omega = {state.get('omega', 21.625):.3f} rad/s) | Medium: Seawater (rho=1025 kg/m^3)
- Progress: Step {step} / {state['max_evals']} (Remaining: {state['budget_left']})
- Baseline Power: {state.get('init_power_W', 0.0):.1f} W | Current Best Feasible Power: {best_power:.1f} W (Cp = {best_cp:.4f})
- Hydrodynamic Loads: Torque = {state.get('best_torque_Nm', 0.0):.2f} N*m, Thrust = {state.get('best_thrust_N', 0.0):.1f} N (Limit <= {max_thrust:.1f} N), Ct = {state.get('best_Ct', 0.0):.4f}
- 3 Hydrofoil Control Stations State:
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
                    "camber_shift_root": float(np.clip(strat.get("camber_shift_root", 0.0), -0.05, 0.06)),
                    "camber_shift_mid": float(np.clip(strat.get("camber_shift_mid", 0.0), -0.05, 0.06)),
                    "camber_shift_tip": float(np.clip(strat.get("camber_shift_tip", 0.0), -0.05, 0.06)),
                    "thickness_shift_root": float(np.clip(strat.get("thickness_shift_root", 0.0), -0.04, 0.04)),
                    "thickness_shift_mid": float(np.clip(strat.get("thickness_shift_mid", 0.0), -0.04, 0.04)),
                    "thickness_shift_tip": float(np.clip(strat.get("thickness_shift_tip", 0.0), -0.04, 0.04)),
                    "twist_shift_root": float(np.clip(strat.get("twist_shift_root", 0.0), -4.0, 3.0)),
                    "twist_shift_mid": float(np.clip(strat.get("twist_shift_mid", 0.0), -3.5, 3.0)),
                    "twist_shift_tip": float(np.clip(strat.get("twist_shift_tip", 0.0), -3.0, 3.0)),
                    "chord_shift_root": float(np.clip(strat.get("chord_shift_root", 0.0), -0.008, 0.008)),
                    "chord_shift_mid": float(np.clip(strat.get("chord_shift_mid", 0.0), -0.007, 0.007)),
                    "chord_shift_tip": float(np.clip(strat.get("chord_shift_tip", 0.0), -0.005, 0.005)),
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
