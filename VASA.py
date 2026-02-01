import copy
import gc
import json
import logging
import math
import os
import time
import random
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import backend as K, mixed_precision

try:
    from sklearn.ensemble import ExtraTreesRegressor
except ImportError:
    print("tree regress not working")
    exit(0)

import CNNModel as cnnObject
from Hyperparameters import parameters
from CNNConfigurator import CNNConfigurator

random.seed(parameters["seedNumber"])

class SA:
    def __init__(
        self,
        cost_function: Callable[[np.ndarray], float],
        parameter_ranges: List[Tuple[float, float]],
        temperature_initial: float = 1.0,
        temperature_scale: float = 1.0,
        quenching_factor: float = 0.8,
        reanneal_frequency: int = 50,
        max_generated_states: int = 100000,
        max_accepted_states: int = 1000,
        cost_precision: float = 1e-8,
        parameter_precision: float = 1e-8,
        max_consecutive_rejections: int = 1000,
        integer_parameters: List[int] = None,
        debug: bool = False,
        weight_adaptation_k: int = 5,
        diversification_threshold: float = 0.01,
        elite_memory_size: int = 10,
        memory_size: int = 50,
        perturbation_strength: float = 0.3,
        min_acceptable_objective: float = 0.01,
        enable_elite: bool = True,
        enable_tabu: bool = True,
        enable_adaptive_weights: bool = True,
        enable_dynamic_step: bool = True
    ):
        self.cost_function = cost_function
        self.parameter_ranges = parameter_ranges
        self.dimension = len(parameter_ranges)
        
        # Configuration
        self.temperature_initial = temperature_initial
        self.temperature_scale = temperature_scale
        self.quenching_factor = quenching_factor
        self.reanneal_frequency = reanneal_frequency
        self.max_generated_states = max_generated_states
        self.max_accepted_states = max_accepted_states
        self.cost_precision = cost_precision
        self.parameter_precision = parameter_precision
        self.max_consecutive_rejections = max_consecutive_rejections
        self.integer_parameters = integer_parameters if integer_parameters else []
        self.debug = debug
        self.weight_adaptation_k = weight_adaptation_k
        self.logger = None

        # Ablation & Advanced Features
        self.enable_elite = enable_elite
        self.enable_tabu = enable_tabu
        self.enable_adaptive_weights = enable_adaptive_weights
        self.enable_dynamic_step = enable_dynamic_step
        self.diversification_threshold = diversification_threshold
        self.elite_memory_size = elite_memory_size
        self.memory_size = memory_size
        self.perturbation_strength = perturbation_strength
        self.min_acceptable_objective = min_acceptable_objective

        # State Variables
        self.parameter_temps = np.ones(self.dimension)
        self.parameter_temp_scales = np.ones(self.dimension) * self.temperature_scale
        self.cost_temp = self.temperature_initial
        self.cost_temp_scale = self.temperature_scale
        
        self.num_generated_states = 0
        self.num_accepted_states = 0
        self.best_state = None
        self.best_cost = float("inf")
        self.current_state = None
        self.current_cost = float("inf")
        self.consecutive_rejections = 0
        self.stagnation_counter = 0

        self.last_reanneal_best_state = None
        self.last_reanneal = 0
        self.parameter_effectiveness = np.zeros(self.dimension)
        self.sensitivities = np.ones(self.dimension)
        
        # Weights & History
        self.parameter_weights = np.ones(self.dimension)
        self.parameter_weights = (self.parameter_weights / np.sum(self.parameter_weights) * self.dimension)
        self.recent_states = []
        self.recent_costs = []
        self.solution_history = []
        self.cost_history = []

        # Memories
        self.elite_states = []
        self.elite_costs = []
        self.tabu_list = []
        self.tabu_hash_list = []
        self.parameter_variances = np.zeros(self.dimension)
        self.parameter_interactions = np.zeros((self.dimension, self.dimension))
        
        # Phase Control
        self.smoothing = 0.3
        self.parameter_effectiveness = np.ones(self.dimension)
        self.exploration_phase = True
        self.last_improvement = 0
        self.improvement_threshold = 70
        self.diversity_score = 1.0
        self.last_diversification = 0
        self.last_soft_restart = 0

    def initialize(self, initial_state: np.ndarray = None) -> np.ndarray:
        if initial_state is not None:
            if len(initial_state) != self.dimension:
                raise ValueError(f"Initial state must have dimension {self.dimension}")
            self.current_state = np.array(initial_state, dtype=float)
        else:
            self.current_state = np.array([
                r[0] + np.random.random() * (r[1] - r[0]) for r in self.parameter_ranges
            ])
            if self.dimension > 2:
                for i in range(min(2, self.dimension)):
                    r_min, r_max = self.parameter_ranges[i]
                    self.current_state[i] = max(self.current_state[i], r_min + 0.25 * (r_max - r_min))

        for i in self.integer_parameters:
            self.current_state[i] = round(self.current_state[i])

        try:
            self.current_cost = self.cost_function(self.current_state)
        except Exception as e:
            raise ValueError(f"Error evaluating cost function: {e}")

        self.best_state = self.current_state.copy()
        self.best_cost = self.current_cost
        self.solution_history.append(self.current_state.copy())
        self.cost_history.append(self.current_cost)
        self._update_elite_memory(self.current_state, self.current_cost)
        return self.current_state

    # --- Core Optimization Logic ---

    def optimize(self, initial_state: np.ndarray = None) -> Dict[str, Any]:
        start_time = time.time()
        if initial_state is not None: self.initialize(initial_state)
        if self.best_state is not None:
            self.current_state = self.best_state.copy()
            self.current_cost = self.best_cost

        self.consecutive_rejections = 0
        k = 1
        last_weight_update = 0
        diversification_applied = False
        soft_restart_applied = False

        while (
            self.num_generated_states < self.max_generated_states
            and self.num_accepted_states < self.max_accepted_states
            and self.consecutive_rejections < self.max_consecutive_rejections
        ):
            self._check_phase_transition()

            # Check Stagnation Remedies
            steps_since_imp = self.num_accepted_states - self.last_improvement
            steps_since_soft = self.num_accepted_states - self.last_soft_restart
            
            if (steps_since_imp > int(self.improvement_threshold * 0.6) 
                and steps_since_soft > 30 and self.enable_elite):
                self._perform_soft_restart()
                soft_restart_applied = True
                continue

            print(self.get_diversity_diagnostics())

            if self._should_diversify():
                self._diversify()
                diversification_applied = True
                continue

            self.update_temperatures(k)
            new_state = self.generate_state()
            self.num_generated_states += 1

            try:
                new_cost = self.cost_function(new_state)
            except Exception as e:
                if self.debug: print(f"Cost function error: {e}")
                new_cost = float("inf")

            self._record_state(new_state, new_cost)
            accept_prob = self.acceptance_probability(self.current_cost, new_cost)

            if np.random.random() < accept_prob:
                self._accept_state(new_state, new_cost)
                last_weight_update = self._check_periodic_updates(last_weight_update)
            else:
                self.consecutive_rejections += 1
            k += 1

        return self._build_result(start_time, diversification_applied, soft_restart_applied)

    def _accept_state(self, new_state, new_cost):
        self.current_state = new_state
        self.current_cost = new_cost
        self.num_accepted_states += 1
        self.consecutive_rejections = 0

        if new_cost < self.best_cost:
            changed = np.where(new_state != self.current_state)[0]
            rel_imp = (self.current_cost - new_cost) / (abs(self.current_cost) + 1e-9)
            if hasattr(self, 'param_improvements'):
                self.param_improvements[changed] += (1.0 + rel_imp * 100.0)
            
            self.best_state = new_state.copy()
            self.best_cost = new_cost
            self.last_improvement = self.num_accepted_states
            self._update_elite_memory(new_state, new_cost)
        elif new_cost > self.min_acceptable_objective * 1.5:
            self._update_tabu_list(new_state, new_cost)

    def _check_periodic_updates(self, last_weight_update):
        if (self.num_accepted_states - self.last_reanneal) >= self.reanneal_frequency:
            self.reanneal()
            self.last_reanneal = self.num_accepted_states
        
        if (self.num_accepted_states - last_weight_update) >= self.weight_adaptation_k:
            self.update_parameter_weights()
            return self.num_accepted_states
        return last_weight_update

    def _record_state(self, state, cost):
        self.recent_states.append(state)
        self.recent_costs.append(cost)
        self.solution_history.append(state.copy())
        self.cost_history.append(cost)

    def acceptance_probability(self, current_cost: float, new_cost: float) -> float:
        if not np.isfinite(new_cost): return 0.0
        if new_cost <= current_cost: return 1.0
        if self.cost_temp < 0.01 and (new_cost - current_cost) > 1.0: return 0.0

        scale = max(abs(current_cost), 1.0)
        delta_normalized = (new_cost - current_cost) / scale
        try:
            return math.exp(-delta_normalized / self.cost_temp)
        except OverflowError:
            return 0.0

    # --- State Generation ---

    def generate_state(self) -> np.ndarray:
        if self.consecutive_rejections > 0.5 * self.max_consecutive_rejections:
            return self._generate_diversified_state()
        elif self.enable_elite and not self.exploration_phase and np.random.random() < 0.6:
            return self._generate_from_elite()
        else:
            return self._generate_standard_state()

    def _generate_standard_state(self) -> np.ndarray:
        new_state = self.current_state.copy()
        if not hasattr(self, 'param_improvements'):
            self.param_improvements = np.zeros(self.dimension)
            self.param_attempts = np.zeros(self.dimension) + 1e-10

        probs = self.parameter_weights / np.sum(self.parameter_weights) if self.enable_adaptive_weights and np.sum(self.parameter_weights) > 0 else np.ones(self.dimension) / self.dimension
        num_mod = np.random.randint(1, max(2, int(self.dimension * 0.4)))
        params_to_modify = np.random.choice(self.dimension, num_mod, p=probs, replace=False)

        step_scale = max(0.05, math.sqrt(self.cost_temp / (self.temperature_initial + 1e-10))) if self.enable_dynamic_step else 0.5

        for i in params_to_modify:
            self.param_attempts[i] += 1
            r_min, r_max = self.parameter_ranges[i]
            sens_factor = 1.0 / (1.0 + 2.0 * self.sensitivities[i]) if hasattr(self, 'sensitivities') else 1.0
            
            perturbation = math.tan(math.pi * (np.random.random() - 0.5)) * 0.1 * (r_max - r_min) * step_scale * sens_factor
            new_val = np.clip(self.current_state[i] + perturbation, r_min, r_max)
            
            # Reflection
            if new_val < r_min: new_val = r_min + (r_min - new_val)
            if new_val > r_max: new_val = r_max - (new_val - r_max)
            new_val = np.clip(new_val, r_min, r_max)

            if i in self.integer_parameters: new_val = round(new_val)
            new_state[i] = new_val
        return new_state

    def _generate_from_elite(self) -> np.ndarray:
        if not self.elite_states or not self.enable_elite: return self._generate_standard_state()
        
        num = len(self.elite_states)
        probs = 1.0 / (np.arange(num) + 1)
        base_state = self.elite_states[np.random.choice(num, p=probs/np.sum(probs))].copy()
        
        idx_to_mod = np.where(np.random.random(self.dimension) < 0.3)[0]
        if len(idx_to_mod) > 0:
            ranges = np.array(self.parameter_ranges)
            mins, maxs = ranges[idx_to_mod, 0], ranges[idx_to_mod, 1]
            noise = (np.random.random(len(idx_to_mod)) - 0.5) * (maxs - mins) * 0.1
            new_vals = np.clip(base_state[idx_to_mod] + noise, mins, maxs)
            
            if hasattr(self, "integer_parameters"):
                int_mask = np.isin(idx_to_mod, self.integer_parameters)
                new_vals[int_mask] = np.round(new_vals[int_mask])
            base_state[idx_to_mod] = new_vals
        return base_state

    def _generate_diversified_state(self) -> np.ndarray:
        new_state = np.array([r[0] + np.random.random() * (r[1] - r[0]) for r in self.parameter_ranges])
        
        if self.enable_tabu and self.tabu_hash_list and np.random.random() < 0.7:
            for _ in range(10):
                if not self._is_similar_to_tabu(new_state): break
                for i in range(self.dimension):
                    if np.random.random() < 0.5:
                        new_state[i] = self.parameter_ranges[i][0] + np.random.random() * (self.parameter_ranges[i][1] - self.parameter_ranges[i][0])

        for i in range(min(2, self.dimension)):
            if self.parameter_ranges[i][1] > 1:
                new_state[i] = max(new_state[i], self.parameter_ranges[i][0] + 0.2 * (self.parameter_ranges[i][1] - self.parameter_ranges[i][0]))

        for i in self.integer_parameters: new_state[i] = round(new_state[i])
        return new_state

    # --- Parameter & Temperature Management ---

    def update_temperatures(self, k: int) -> None:
        cycle_length = 1000
        k_local = (k % cycle_length) + 1
        cycle_idx = k // cycle_length
        
        eff_quenching = self.quenching_factor * (1.2 if not self.exploration_phase else 1.0)
        current_T_init = self.temperature_initial * math.exp(-0.2 * cycle_idx * eff_quenching)
        exponent = eff_quenching / self.dimension
        decay = math.exp(-self.cost_temp_scale * (k_local ** exponent))
        
        self.cost_temp = max(current_T_init * decay, 1e-5)
        for i in range(self.dimension):
            self.parameter_temps[i] = max(current_T_init * math.exp(-self.parameter_temp_scales[i] * (k_local ** exponent)), 1e-5)
        
        if self.debug and k % 100 == 0:
            print(f"Iter {k} (Cycle {cycle_idx}): Temp {self.cost_temp:.5f} | Quench {eff_quenching}")

    def update_parameter_weights(self):
        if not hasattr(self, 'param_improvements'):
            self.param_improvements = np.zeros(self.dimension)
            self.param_attempts = np.zeros(self.dimension) + 1e-10

        if np.sum(self.param_improvements) == 0: return

        success_rates = self.param_improvements / self.param_attempts
        max_rate = np.max(success_rates)
        norm_rates = success_rates / max_rate if max_rate > 0 else np.zeros(self.dimension)
        
        target = 0.5 + (2.5 * norm_rates)
        self.parameter_weights = 0.9 * self.parameter_weights + 0.1 * target
        
        self.param_improvements *= 0.9
        self.param_attempts *= 0.9
        self.parameter_weights = np.clip(self.parameter_weights, 0.1, 2.0)

    def compute_sensitivities(self) -> None:
        if not hasattr(self, 'arch_cost_cache'): self.arch_cost_cache = {}
        base_state = self.best_state.copy()
        try: base_cost = self.cost_function(base_state)
        except: return

        grads = np.zeros(self.dimension)
        temp_factor = max(0.01, min(1.0, self.cost_temp / self.temperature_initial))

        for i in range(self.dimension):
            r_min, r_max = self.parameter_ranges[i]
            if (r_max - r_min) < 1e-8: continue
            
            h = (r_max - r_min) * 0.05 * temp_factor
            if i in self.integer_parameters: h = max(1.0, round(h))

            s_high = base_state.copy()
            s_high[i] = min(r_max, s_high[i] + h)
            try: c_high = self.cost_function(s_high)
            except: c_high = base_cost

            s_low = base_state.copy()
            s_low[i] = max(r_min, s_low[i] - h)
            try: c_low = self.cost_function(s_low)
            except: c_low = base_cost
            
            grads[i] = abs(c_high - c_low) / (h + 1e-10)

        max_grad = np.max(grads)
        if max_grad > 0: grads /= max_grad
        
        if not hasattr(self, 'sensitivities_ema_init'):
            self.sensitivities = grads
            self.sensitivities_ema_init = True
        else:
            self.sensitivities = 0.7 * self.sensitivities + 0.3 * grads
        self.sensitivities = np.clip(self.sensitivities, 0.01, 1.0)

    def reanneal(self) -> None:
        self.compute_sensitivities()
        max_sens = np.max(self.sensitivities)
        for i in range(self.dimension):
            if self.sensitivities[i] > 1e-9:
                ratio = np.clip(max_sens / self.sensitivities[i], 0.01, 100)
                curr = self.parameter_temps[i]
                if curr > 1e-10:
                    k_term = max(1, self.num_accepted_states ** (self.quenching_factor / self.dimension))
                    self.parameter_temp_scales[i] = (-np.log(curr / self.temperature_initial) / k_term) / ratio
        
        self.parameter_temps = np.clip(self.parameter_temps, 0.05 * self.temperature_initial, None)
        self.last_reanneal_best_state = self.best_state.copy()

    # --- Diversity & Diagnostics ---

    def _calculate_diversity_score(self, recent_max: int = 50) -> float:
        if len(self.solution_history) < 10: return 1.0
        
        recent = np.array(self.solution_history[-recent_max:])
        n = len(recent)
        norm_recent = np.zeros_like(recent)
        
        for d in range(self.dimension):
            rmin, rmax = self.parameter_ranges[d]
            norm_recent[:, d] = (recent[:, d] - rmin) / (rmax - rmin) if (rmax - rmin) > 1e-10 else 0.5

        # Metric 1: Distance
        avg_dist = np.mean(pdist(norm_recent, 'euclidean') / np.sqrt(self.dimension)) if n > 1 else 0.0

        # Metric 2: Coverage
        coverage = []
        for d in range(self.dimension):
            rmin, rmax = self.parameter_ranges[d]
            if (rmax - rmin) > 1e-10:
                coverage.append((np.max(recent[:, d]) - np.min(recent[:, d])) / (rmax - rmin))
            else:
                coverage.append(1.0)
        avg_cov = np.mean(coverage)

        # Metric 3: Clustering
        if n > 5:
            d_mat = squareform(pdist(norm_recent, 'euclidean'))
            np.fill_diagonal(d_mat, np.inf)
            nn_dists = np.min(d_mat, axis=1)
            mean_nn, std_nn = np.mean(nn_dists), np.std(nn_dists)
            cluster_score = max(0.0, 1.0 - (std_nn / mean_nn)/2.0) if mean_nn > 1e-10 else 0.0
        else:
            cluster_score = 0.5

        score = np.clip(0.50 * avg_dist + 0.30 * avg_cov + 0.20 * cluster_score, 0.0, 1.0)
        
        if self.debug:
            print(f"Diversity: {score:.4f} (Dist: {avg_dist:.2f}, Cov: {avg_cov:.2f}, Clust: {cluster_score:.2f})")
        return score

    def _should_diversify(self) -> bool:
        div_score = self._calculate_diversity_score()
        stagnant = (self.num_accepted_states - self.last_improvement) > self.improvement_threshold
        poor_quality = self.best_cost > self.min_acceptable_objective * 1.2
        recent_div = (self.num_accepted_states - self.last_diversification) > 40
        extreme_stag = (self.num_accepted_states - self.last_improvement) > (2 * self.improvement_threshold)

        if self.debug:
             print(f"Check Div: Score {div_score:.2f}, Stag {stagnant}, Poor {poor_quality}, Recent {recent_div}")

        if div_score < self.diversification_threshold and stagnant and poor_quality and recent_div:
            return True
        if extreme_stag and poor_quality and recent_div:
            return True
        if div_score < (self.diversification_threshold * 0.5) and recent_div:
            return True
        return False

    def _diversify(self) -> None:
        if self.debug: print("Applying diversification")
        self.parameter_temps = np.ones(self.dimension) * self.temperature_initial * 0.5

        if self.enable_elite and np.random.random() < 0.3 and len(self.elite_states) > 0:
            idx = np.random.randint(len(self.elite_states))
            self.current_state = self.elite_states[idx].copy()
            for i in range(self.dimension):
                if np.random.random() < 0.7:
                    rmin, rmax = self.parameter_ranges[i]
                    self.current_state[i] = np.clip(self.current_state[i] + (np.random.random() - 0.5) * (rmax - rmin) * 0.5, rmin, rmax)
                    if i in self.integer_parameters: self.current_state[i] = round(self.current_state[i])
        else:
            self.current_state = self._generate_diversified_state()

        self.current_cost = self.cost_function(self.current_state)
        self._record_state(self.current_state, self.current_cost)
        self.last_diversification = self.num_accepted_states
        self.consecutive_rejections = 0

    def _perform_soft_restart(self) -> None:
        if self.debug: print("Soft Restart")
        self.parameter_temps = np.ones(self.dimension) * self.temperature_initial * 0.4
        self.cost_temp = self.temperature_initial * 0.4

        base = self.elite_states[np.random.randint(len(self.elite_states))] if self.enable_elite and self.elite_states else self.best_state
        self.current_state = base.copy()

        for i in range(self.dimension):
            if np.random.random() < 0.4:
                rmin, rmax = self.parameter_ranges[i]
                self.current_state[i] = np.clip(self.current_state[i] + (np.random.random() - 0.5) * (rmax - rmin) * 0.4, rmin, rmax)
                if i in self.integer_parameters: self.current_state[i] = round(self.current_state[i])

        try: self.current_cost = self.cost_function(self.current_state)
        except: self.current_cost = float('inf')

        self._record_state(self.current_state, self.current_cost)
        self.last_soft_restart = self.num_accepted_states
        self.consecutive_rejections = int(self.consecutive_rejections * 0.5)

    # --- Helpers ---

    def _check_phase_transition(self) -> None:
        since_imp = self.num_accepted_states - self.last_improvement
        if self.exploration_phase and since_imp > self.improvement_threshold:
            self.exploration_phase = False
            if self.debug: print("Switch -> Exploitation")
            self.parameter_temps *= 0.5
            self.cost_temp *= 0.5
        elif not self.exploration_phase and since_imp > 2 * self.improvement_threshold:
            self.exploration_phase = True
            if self.debug: print("Switch -> Exploration")
            self.parameter_temps = np.ones(self.dimension) * self.temperature_initial * 0.3
            self.cost_temp = self.temperature_initial * 0.3

    def _is_similar_to_tabu(self, state: np.ndarray) -> bool:
        if not self.tabu_list or not self.enable_tabu: return False
        
        dynamic_scaler = max(0.05, min(1.0, self.cost_temp / (self.temperature_initial + 1e-10)))
        thresholds = np.array([0.1 * (r[1] - r[0]) * dynamic_scaler for r in self.parameter_ranges])
        
        for t_state in self.tabu_list:
            if np.all(np.abs(state - t_state) < thresholds): return True
        return False

    def _update_elite_memory(self, state: np.ndarray, cost: float) -> None:
        if not self.enable_elite: return
        if not self.elite_states or len(self.elite_states) < self.elite_memory_size or cost < max(self.elite_costs):
            self.elite_states.append(state.copy())
            self.elite_costs.append(cost)
            
            # Sort and Trim
            sorted_idx = np.argsort(self.elite_costs)
            self.elite_states = [self.elite_states[i] for i in sorted_idx][:self.elite_memory_size]
            self.elite_costs = [self.elite_costs[i] for i in sorted_idx][:self.elite_memory_size]

    def _update_tabu_list(self, state: np.ndarray, cost: float) -> None:
        if not self.enable_tabu: return
        if cost > self.min_acceptable_objective and np.isfinite(cost):
            h = str([round(state[i], 2) for i in range(self.dimension)])
            if h not in self.tabu_hash_list:
                self.tabu_list.append(state.copy())
                self.tabu_hash_list.append(h)
                if len(self.tabu_list) > self.memory_size:
                    self.tabu_list.pop(0)
                    self.tabu_hash_list.pop(0)

    def get_diversity_diagnostics(self) -> dict:
        recent = np.array(self.solution_history[-50:]) if len(self.solution_history) >= 10 else []
        return {
            'overall_score': self._calculate_diversity_score(),
            'samples_analyzed': len(recent),
            'threshold': self.diversification_threshold,
            'should_diversify': self._should_diversify()
        }

    def _interpret_diversity(self, score: float) -> str:
        if score < 0.15: return "CRITICALLY LOW"
        elif score < 0.30: return "LOW"
        elif score < 0.50: return "MODERATE"
        elif score < 0.70: return "GOOD"
        else: return "HIGH"

    def _build_result(self, start_time, div_applied, soft_applied):
        if self.num_generated_states >= self.max_generated_states: reason = "Max generated states"
        elif self.num_accepted_states >= self.max_accepted_states: reason = "Max accepted states"
        elif self.consecutive_rejections >= self.max_consecutive_rejections: reason = "Max rejections"
        else: reason = "Converged"

        return {
            "best_cost": self.best_cost,
            "best_parameters": self.best_state,
            "parameter_weights": self.parameter_weights,
            "parameter_effectiveness": self.parameter_effectiveness,
            "generated_states": self.num_generated_states,
            "accepted_states": self.num_accepted_states,
            "elite_solutions": {"states": self.elite_states[:5], "costs": self.elite_costs[:5]},
            "exploration_metrics": {
                "diversity_score": self._calculate_diversity_score(),
                "parameter_interactions": self.parameter_interactions.tolist(),
                "sensitivities": self.sensitivities.tolist(),
            },
            "termination_reason": reason,
            "duration": time.time() - start_time,
            "diversification_applied": div_applied,
            "soft_restarts_applied": soft_applied
        }