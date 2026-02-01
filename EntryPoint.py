import copy
import gc
import json
import logging
import os
import time
import traceback
import random
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
import CNNModel as cnnObject
from Hyperparameters import parameters
from CNNConfigurator import CNNConfigurator
from CNNModel import CNNModel
from CNNConfigurator import CNNConfigurator
from VASA import SA

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Runner:
    def __init__(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        batch_size: int,
        learning_rate: float,
        ablation_seeds: Optional[List[int]] = None,
        sample_limit_per_experiment: Optional[int] = None,
        random_sample_seed: int = 0,
        experiment_name: str = "AblationStudy",
    ) -> None:
        self.parameters = parameters

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join("runs", timestamp)
        self.log_dir, self.model_dir, self.result_dir = (
            os.path.join(base_dir, d) for d in ["logs", "models", "results"]
        )
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)

        self.initParameters = {
            "x_train": x_train,
            "y_train": y_train,
            "x_valid": x_valid,
            "y_valid": y_valid,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        }

        self.best_cost = float("inf")
        self.best_topology = None
        self.modelNo = 0

        self.cnn_configurator = CNNConfigurator(
            initParameters=self.initParameters, parameters=self.parameters
        )

        self._write_log("MA Initialized with FULL TRAINING Evaluation (No Proxies)")
        self._write_log("MA Initializing... creating initial solution.")

        initial_topology = {
            "Topology": {"#ConvBlock": 1, "#FullyBlock": 0, "outputLayer": True, "activation": "relu"},
            "CONV_BLOCK_1": {
                "#Conv": 1,
                "#Pool": 0,
                "#Strive": 1,
                "Conv": {"kernelSize": 3, "kernelCount": 32, "padding": "SAME", "stride": 1, "activation": "relu"},
                "Pool": {},
                "Strive": {"kernelSize": 2, "kernelCount": 32, "padding": "VALID", "stride": 2, "activation": "relu", "dropoutRate": 0.2},
            },
            "CONV_BLOCK_2": {
                "#Conv": 2,
                "#Pool": 0,
                "#Strive": 1,
                "Conv": {"kernelSize": 3, "kernelCount": np.int64(128), "padding": "SAME", "stride": 1, "activation": "relu"},
                "Pool": {},
                "Strive": {"kernelSize": 2, "kernelCount": np.int64(128), "padding": "VALID", "stride": 2, "activation": "relu", "dropoutRate": np.float64(0.3)},
            },
            "CONV_BLOCK_3": {
                "#Conv": 2,
                "#Pool": 0,
                "#Strive": 1,
                "Conv": {"kernelSize": 3, "kernelCount": np.int64(160), "padding": "SAME", "stride": 1, "activation": "relu"},
                "Pool": {},
                "Strive": {"kernelSize": 2, "kernelCount": np.int64(160), "padding": "VALID", "stride": 2, "activation": "relu", "dropoutRate": np.float64(0.3)},
            },
        }

        self.s = CNNModel()
        self.s.filePath = self.log_dir + "/"
        self.s.buildCNN(initial_topology)

        self.s.trainModel(
            x_train=self.initParameters["x_train"],
            y_train=self.initParameters["y_train"],
            x_valid=self.initParameters["x_valid"],
            y_valid=self.initParameters["y_valid"],
            batch_size=self.initParameters["batch_size"],
            learning_rate=self.initParameters["learning_rate"],
            modelNo=self.modelNo,
        )
        self.s.cleanup_between_models()

        self.s_best = copy.deepcopy(self.s)
        self.modelNo += 1

        self._write_log(f"Initial Objective: {getattr(self.s, 'objectiveValue', float('nan')):.4f}")
        self.current_run_name = "initial_run"

        if ablation_seeds is None:
            base_seed = int(self.parameters.get("seedNumber", 0))
            self.ablation_seeds = [base_seed, base_seed + 1, base_seed + 2]
        else:
            self.ablation_seeds = ablation_seeds

        self.experiment_name = experiment_name
        self.sample_limit_per_experiment = sample_limit_per_experiment or 20
        self.random_sample_seed = random_sample_seed

        self.ablation_configs = self.get_ablation_configurations(
            sample_limit=self.sample_limit_per_experiment, random_sample_seed=self.random_sample_seed
        )

    def _write_log(self, message: str) -> None:
        fpath = os.path.join(self.log_dir, "ma_run.log")
        with open(fpath, "a") as f:
            f.write(f"[{datetime.now().isoformat()}] {message}\n")
        logger.info(message)

    def _set_run_dirs(self, run_name: str) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join("runs", f"{run_name}_{timestamp}")
        self.log_dir, self.model_dir, self.result_dir = (
            os.path.join(base_dir, d) for d in ["logs", "models", "results"]
        )
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)

    def cnn_cost_function(self, state: np.ndarray) -> float:
        self.modelNo += 1
        self._write_log(f"--- Evaluating Model #{self.modelNo} (Full Training) ---")

        cost = float("inf")
        model_instance = None

        try:
            topology_dict = self.cnn_configurator.state_to_topology(state)
            self._write_log(f"Topology: {json.dumps(topology_dict, indent=2, default=str)}")

            model_instance = CNNModel()
            model_instance.filePath = self.log_dir + "/"
            model_instance.buildCNN(topology_dict)

            model_instance.trainModel(
                x_train=self.initParameters["x_train"],
                y_train=self.initParameters["y_train"],
                x_valid=self.initParameters["x_valid"],
                y_valid=self.initParameters["y_valid"],
                batch_size=self.initParameters["batch_size"],
                learning_rate=self.initParameters["learning_rate"],
                modelNo=self.modelNo,
                max_epochs=100,
            )

            if model_instance.objectiveValue is not None:
                cost = float(model_instance.objectiveValue)
                val_acc = float(getattr(model_instance, "validationAccuracy", 0.0))
            else:
                cost = float("inf")
                val_acc = 0.0

            self._write_log(f"Model #{self.modelNo} Result | Val Acc: {val_acc:.4f} | Cost: {cost:.4f}")

            if cost < self.best_cost:
                self.best_cost = cost
                self.best_topology = topology_dict

                if getattr(model_instance, "kerasModel", None) is not None:
                    best_model_path = os.path.join(self.model_dir, f"best_model_{self.modelNo}_acc_{val_acc:.4f}.h5")
                    try:
                        model_instance.kerasModel.save(best_model_path)
                        self._write_log(f"*** NEW BEST! Cost: {cost:.4f} ***")
                        self._write_log(f"Model saved: {best_model_path}")
                    except Exception as e:
                        self._write_log(f"Failed saving model: {e}")

        except Exception as e:
            self._write_log(f"!!! Error evaluating Model #{self.modelNo}: {e} !!!")
            self._write_log(traceback.format_exc())
            cost = float("inf")

        finally:
            if model_instance:
                try:
                    model_instance.cleanup_between_models()
                    if getattr(model_instance, "kerasModel", None) is not None:
                        del model_instance.kerasModel
                except Exception:
                    pass
                del model_instance

            try:
                K.clear_session()
            except Exception:
                pass
            try:
                tf.keras.backend.clear_session()
            except Exception:
                pass
            gc.collect()

        return cost

    def setup_parameter_ranges(self) -> List[tuple]:
        p = self.parameters
        ranges: List[tuple] = []
        ranges.append((2, p["max_conv_blocks"]))
        ranges.append((0, p["max_fully_blocks"]))
        activation_choices = p.get("activations", ["relu", "elu", "leaky_relu", "swish"])
        ranges.append((0, len(activation_choices) - 1))

        for _ in range(p["max_conv_blocks"]):
            ranges.append((0, p.get("max_convs_per_block", 3) - 1))
            ranges.append((0, len(p["conv"]["kernelSize"]) - 1))
            ranges.append((0, len(p["conv"]["kernelCount"]) - 1))
            ranges.append((0, 1))
            ranges.append((0, len(p["pool"]["poolType"]) - 1))
            ranges.append((0, len(p["pool"]["dropoutRate"]) - 1))
            ranges.append((0, len(p["pool"]["kernelSize"]) - 1))
            ranges.append((0, len(p["strive"]["kernelSize"]) - 1))
            ranges.append((0, len(p["strive"]["activation"]) - 1))
            ranges.append((0, len(p["strive"]["dropoutRate"]) - 1))

        for _ in range(p["max_fully_blocks"]):
            ranges.append((0, len(p["fullyConnected"]["unitCount"]) - 1))
            ranges.append((0, len(p["fullyConnected"]["dropoutRate"]) - 1))
            ranges.append((0, len(p["fullyConnected"]["activation"]) - 1))

        return ranges

    def get_integer_params(self, parameter_ranges: List[tuple]) -> List[int]:
        return list(range(len(parameter_ranges)))

    def get_ablation_configurations(self, sample_limit: Optional[int] = None, random_sample_seed: int = 0) -> Dict[str, Dict[str, Any]]:
        base_config = {
            "temperature_initial": 10.0,
            "temperature_scale": 0.95,
            "quenching_factor": 1.0,
            "reanneal_frequency": 500,
            "max_generated_states": 4000,
            "max_accepted_states": 4000,
            "perturbation_strength": 0.5,
            "elite_memory_size": 20,
            "memory_size": 50,
            "weight_adaptation_k": 50,
            "enable_elite": True,
            "enable_tabu": True,
            "enable_adaptive_weights": True,
            "enable_dynamic_step": True,
            "cost_precision": 1e-5,
            "parameter_precision": 1e-7,
            "debug": False,
        }

        numeric_candidates = {
            "temperature_initial": [2.0, 5.0, 10.0, 20.0],
            "temperature_scale": [0.90, 0.95, 0.98],
            "quenching_factor": [0.8, 1.0, 1.2],
            "reanneal_frequency": [100, 500, 1000],
            "max_generated_states": [500, 5000, 40000],
            "perturbation_strength": [0.2, 0.5, 0.8],
            "elite_memory_size": [0, 10, 20, 50],
            "memory_size": [10, 50, 100],
            "weight_adaptation_k": [10, 50, 100],
        }

        ablation_configs: Dict[str, Dict[str, Any]] = {}
        ablation_configs["Full_System"] = base_config.copy()

        ablation_configs["No_Elite_Memory"] = base_config.copy()
        ablation_configs["No_Elite_Memory"]["enable_elite"] = False
        ablation_configs["No_Tabu_Search"] = base_config.copy()
        ablation_configs["No_Tabu_Search"]["enable_tabu"] = False
        ablation_configs["No_Adaptive_Weights"] = base_config.copy()
        ablation_configs["No_Adaptive_Weights"]["enable_adaptive_weights"] = False
        ablation_configs["No_Dynamic_Step"] = base_config.copy()
        ablation_configs["No_Dynamic_Step"]["enable_dynamic_step"] = False
        ablation_configs["Baseline_SA"] = base_config.copy()
        ablation_configs["Baseline_SA"].update({"enable_elite": False, "enable_tabu": False, "enable_adaptive_weights": False, "enable_dynamic_step": False})

        for param, candidates in numeric_candidates.items():
            for val in candidates:
                name = f"{param}_{str(val).replace('.', '_')}"
                cfg = base_config.copy()
                cfg[param] = val
                ablation_configs[name] = cfg

        extreme_low = base_config.copy()
        extreme_low.update(
            {
                "temperature_initial": 2.0,
                "temperature_scale": 0.90,
                "quenching_factor": 0.8,
                "perturbation_strength": 0.2,
                "elite_memory_size": 0,
            }
        )
        ablation_configs["Extreme_LowHeat_WeakPerturb"] = extreme_low

        extreme_high = base_config.copy()
        extreme_high.update(
            {
                "temperature_initial": 20.0,
                "temperature_scale": 0.98,
                "quenching_factor": 1.2,
                "perturbation_strength": 0.8,
                "elite_memory_size": 50,
            }
        )
        ablation_configs["Extreme_HighHeat_StrongPerturb"] = extreme_high

        if sample_limit is not None and sample_limit > 0:
            keys = sorted(list(ablation_configs.keys()))
            if len(keys) > sample_limit:
                random.seed(random_sample_seed)
                sampled_keys = random.sample(keys, k=sample_limit)
                return {k: ablation_configs[k] for k in sampled_keys}

        return ablation_configs

    def startAlgorithm(self, run_ablation: bool = True) -> Dict[str, Any]:
        parameter_ranges = self.setup_parameter_ranges()
        integer_params = self.get_integer_params(parameter_ranges)

        initial_state = np.zeros(len(parameter_ranges))
        if len(initial_state) > 0:
            initial_state[0] = 3
        if len(initial_state) > 1:
            initial_state[1] = 2
        if len(initial_state) > 2:
            initial_state[2] = 0

        configs = self.ablation_configs
        seeds = self.ablation_seeds
        aggregated_results: Dict[str, Dict[str, Any]] = {}

        self._write_log("\n" + "=" * 50)
        self._write_log(f"STARTING NUMERIC + BOOLEAN ABLATION SWEEP: {self.experiment_name}")
        self._write_log(f"Total configs: {len(configs)}")
        self._write_log(f"Seeds: {seeds}")
        self._write_log("=" * 50 + "\n")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        master_results_dir = os.path.join("runs", f"{self.experiment_name}_aggregated_{timestamp}")
        os.makedirs(master_results_dir, exist_ok=True)

        for cfg_name, cfg in configs.items():
            aggregated_results[cfg_name] = {}
            for seed in seeds:
                self.parameters["seedNumber"] = int(seed)
                np.random.seed(seed)
                random.seed(seed)
                try:
                    tf.random.set_seed(seed)
                except Exception:
                    pass

                run_name = f"{self.experiment_name}_{cfg_name}_seed{seed}"
                safe_run_name = re.sub(r"[^A-Za-z0-9_\-\.]", "_", run_name)

                self._set_run_dirs(safe_run_name)

                self.best_cost = float("inf")
                self.best_topology = None
                self.modelNo = 0

                self._write_log(f"\n--- START RUN: {safe_run_name} ---")
                try:
                    self._write_log(f"CONFIG: {json.dumps(cfg, indent=2)}")
                except Exception:
                    self._write_log("CONFIG: <unserializable config>")

                cfg_meta = dict(cfg)
                cfg_meta.update(
                    {
                        "cfg_name": cfg_name,
                        "seed": seed,
                        "run_name": safe_run_name,
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                cfg_file = os.path.join(self.result_dir, f"config_{safe_run_name}.json")
                try:
                    with open(cfg_file, "w") as cf:
                        json.dump(cfg_meta, cf, indent=2)
                    self._write_log(f"Saved run config to {cfg_file}")
                except Exception as e:
                    self._write_log(f"Failed to save config file for {safe_run_name}: {e}")

                try:
                    asa = SA(cost_function=self.cnn_cost_function, parameter_ranges=parameter_ranges, integer_parameters=integer_params, **cfg)
                except Exception as e:
                    self._write_log(f"Failed to instantiate SA for {safe_run_name}: {e}")
                    aggregated_results[cfg_name][f"seed_{seed}"] = {"error": str(e), "timestamp": datetime.now().isoformat()}
                    continue

                start_t = time.time()
                try:
                    result = asa.optimize(initial_state)
                    duration = time.time() - start_t

                    if isinstance(result, dict):
                        best_cost = result.get("best_cost", result.get("best_obj", None))
                        termination_reason = result.get("termination_reason", "unknown")
                        soft_restarts = result.get("soft_restarts_applied", False)
                        diversification = result.get("diversification_applied", False)
                    elif isinstance(result, (tuple, list)) and len(result) >= 2:
                        best_state, best_cost = result[0], result[1]
                        termination_reason = "tuple_return"
                        soft_restarts = False
                        diversification = False
                    else:
                        best_cost = float("inf")
                        termination_reason = "unexpected_return"
                        soft_restarts = False
                        diversification = False

                    run_result = {
                        "best_cost": best_cost,
                        "duration_s": duration,
                        "termination_reason": termination_reason,
                        "soft_restarts": soft_restarts,
                        "diversification": diversification,
                        "timestamp": datetime.now().isoformat(),
                        "seed": seed,
                        "config": cfg_name,
                        "config_file": cfg_file,
                        "config_values": cfg,
                    }

                    if getattr(self, "best_topology", None) is not None:
                        topology_file = os.path.join(self.result_dir, f"best_topology_{safe_run_name}.json")
                        try:
                            with open(topology_file, "w") as tfp:
                                json.dump(self.best_topology, tfp, indent=2)
                            run_result["best_topology_file"] = topology_file
                            self._write_log(f"Saved best topology to {topology_file}")
                        except Exception as e:
                            self._write_log(f"Failed to save topology JSON for {safe_run_name}: {e}")

                    run_result_file = os.path.join(self.result_dir, f"results_{safe_run_name}.json")
                    try:
                        with open(run_result_file, "w") as rf:
                            json.dump(run_result, rf, indent=2)
                        self._write_log(f"Saved run result to {run_result_file}")
                    except Exception as e:
                        self._write_log(f"Failed to write run result file for {safe_run_name}: {e}")

                    aggregated_results[cfg_name][f"seed_{seed}"] = run_result
                    self._write_log(f"Completed run {safe_run_name} | Best cost: {best_cost} | Duration: {duration:.2f}s")

                except Exception as e:
                    self._write_log(f"Error during run {safe_run_name}: {e}")
                    traceback.print_exc()
                    aggregated_results[cfg_name][f"seed_{seed}"] = {"error": str(e), "timestamp": datetime.now().isoformat()}

                try:
                    tf.keras.backend.clear_session()
                except Exception:
                    pass
                gc.collect()

        master_results_file = os.path.join(master_results_dir, "ablation_aggregated_results.json")
        try:
            with open(master_results_file, "w") as mf:
                json.dump(aggregated_results, mf, indent=2)
            self._write_log(f"\nSaved aggregated ablation results to {master_results_file}")
        except Exception as e:
            self._write_log(f"Failed to save aggregated results: {e}")

        self._write_log("Ablation sweep finished.")
        return aggregated_results
