"""Adapter: v3 fixed-Micro nine-ball PUCT behind the self-play interface."""

from dataclasses import replace

from src.game.nine_ball_encoding_v3 import MACRO_STATE_V3_DIM
from src.game.nine_ball_learned_agent import NineBallMicroSACAgent
from src.game.nine_ball_cue_placement_experiment import geometry_placement_ranking
from src.game.nine_ball_mcts_v3 import NineBallMCTS
from src.game.nine_ball_rules import NineBallRules
from src.game.nine_ball_value_v3 import load_state_v_v3
from src.micro.shot_control import WPA_NINE_BALL_BREAK_DECODER


class NineBallMCTSAgent(NineBallMicroSACAgent):
    def __init__(
        self, micro_checkpoint, *,
        macro_policy_checkpoint=None,
        state_value_checkpoint=None,
        simulations=24,
        max_depth=2,
        c_puct=1.5,
        gamma=0.99,
        root_min_visits=1,
        root_foul_guard=False,
        kick_recovery=False,
        position_witness_fallback=False,
        break_recovery=False,
        device="cpu",
        learned_safety=False,
        learned_break=False,
        outcome_position=False,
        match_aware=False,
        wpa_break_rules=False,
        layout_split=None,
        cue_placement_mode="legacy",
    ):
        if cue_placement_mode not in ("legacy", "geometry"):
            raise ValueError("cue_placement_mode must be 'legacy' or 'geometry'")
        self.cue_placement_mode = cue_placement_mode
        super().__init__(
            micro_checkpoint,
            macro_policy_checkpoint=macro_policy_checkpoint,
            deterministic=True,
            learned_safety=learned_safety,
            learned_break=learned_break,
            outcome_position=outcome_position,
            match_aware=match_aware,
            device=device,
        )
        state_v = None
        rack_value = False
        if state_value_checkpoint is not None:
            state_v, metadata = load_state_v_v3(
                state_value_checkpoint, device=device, match_aware=match_aware,
            )
            rack_value = metadata["state_dim"] == MACRO_STATE_V3_DIM
        self.searcher = NineBallMCTS(
            self,
            policy_network=self.macro_policy,
            value_network=state_v,
            simulations=simulations,
            max_depth=max_depth,
            c_puct=c_puct,
            gamma=gamma,
            root_min_visits=root_min_visits,
            root_foul_guard=root_foul_guard,
            kick_recovery=kick_recovery,
            position_witness_fallback=position_witness_fallback,
            break_recovery=break_recovery,
            learned_safety=learned_safety,
            learned_break=learned_break,
            outcome_position=outcome_position,
            match_aware=match_aware,
            rack_value=rack_value,
            layout_split=layout_split,
            rules=NineBallRules(wpa_break_rules=wpa_break_rules),
        )
        if wpa_break_rules:
            self.break_decoder = WPA_NINE_BALL_BREAK_DECODER

    def cue_placement_candidates(self, state):
        """One placement policy for both actual matches and MCTS replies.

        Preserve every legacy candidate as a native-legality fallback. The
        geometry heuristic only changes the preference order, not physics,
        rewards, model weights, or the set of available locations.
        """
        candidates = super().cue_placement_candidates(state)
        if self.cue_placement_mode == "legacy":
            return candidates
        ranked = geometry_placement_ranking(state, candidates)
        preferred = tuple(tuple(entry["xy"]) for entry in ranked)
        seen = set(preferred)
        return preferred + tuple(xy for xy in candidates if xy not in seen)

    def choose_shot(self, state, context=None):
        return self.choose_match_shot(state, context, None)

    def choose_match_shot(self, state, context, match_position):
        goal = self.searcher.search(state, context, match_position)
        return replace(
            self.searcher.last_plan,
            goal_label=f"{goal.kind}_MCTS_V3",
            macro_search=self.searcher.last_report,
        )
