from typing import Dict, List, Any, Optional
import numpy as np

class CNNConfigurator:
    def __init__(self, initParameters: Dict[str, Any], parameters: Dict[str, Any]) -> None:
        self.initParameters = initParameters
        self.parameters = parameters
        self.max_state_len = len(self._get_max_state_vector_ranges())

    def _get_max_state_vector_ranges(self) -> List[int]:
        p = self.parameters
        ranges: List[int] = []
        ranges.extend([0, 0, 0])
        for _ in range(p["max_conv_blocks"]):
            ranges.extend([0, 0, 0, 0])
            ranges.extend([0, 0, 0])
            ranges.extend([0, 0, 0])
        for _ in range(p["max_fully_blocks"]):
            ranges.extend([0, 0, 0])
        return ranges

    def _clamp_blocks(self, desired: float, key: str) -> int:
        M = self.parameters[f"max_{key}_blocks"]
        return int(max(1, min(M, round(desired))))

    def state_to_topology(self, state: np.ndarray) -> Dict[str, Any]:
        p = self.parameters
        padded_state = np.copy(state)
        if len(padded_state) < self.max_state_len:
            padded_state = np.concatenate([padded_state, np.zeros(self.max_state_len - len(padded_state))])
        state_iter = iter(padded_state)
        def get() -> float:
            return float(next(state_iter, 0.0))

        num_conv = self._clamp_blocks(get(), "conv")
        num_fc = self._clamp_blocks(get(), "fully")
        activation_choices = p.get("activations", ['relu', 'elu', 'leaky_relu', 'swish'])
        global_activation = activation_choices[int(get()) % len(activation_choices)]

        topology: Dict[str, Any] = {
            "Topology": {
                "#ConvBlock": num_conv,
                "#FullyBlock": num_fc,
                "outputLayer": True,
                "activation": global_activation
            }
        }

        prev_conv_kernel_size: int = int(1e9)
        prev_pool_dropout: float = 0.0
        prev_kernel_count: int = 0
        global_downsampling: Optional[str] = None

        for i in range(p["max_conv_blocks"]):
            s_num_conv_in_block = get()
            s_conv_kernel_size = get()
            s_conv_kernel_count = get()
            s_downsample_method = get()
            s_pool_type = get()
            s_pool_dropout = get()
            s_pool_kernel_size = get()
            s_strive_kernel_size = get()
            s_strive_activation = get()
            s_strive_dropout = get()

            if i < num_conv:
                block_key = f"CONV_BLOCK_{i+1}"
                if i == 0:
                    global_downsampling = "POOL" if s_downsample_method < 0.5 else "STRIVE"
                    topology["Topology"]["downsamplingMethod"] = global_downsampling
                downsample_method = global_downsampling or "POOL"

                num_conv_in_block = 1 + int(s_num_conv_in_block) % p.get("max_convs_per_block", 3)

                if i == 0:
                    k_size_choices = [k for k in p["conv"]["kernelSize"] if k <= 5]
                    if not k_size_choices:
                        k_size_choices = [min(p["conv"]["kernelSize"])]
                    conv_kernel_size = int(k_size_choices[int(s_conv_kernel_size) % len(k_size_choices)])
                else:
                    k_size_choices = [k for k in p["conv"]["kernelSize"] if k <= prev_conv_kernel_size]
                    if not k_size_choices:
                        k_size_choices = [min(p["conv"]["kernelSize"])]
                    conv_kernel_size = int(k_size_choices[int(s_conv_kernel_size) % len(k_size_choices)])

                conv_kernel_count = int(self._select_gradual_kernel_count(
                    i, prev_kernel_count, s_conv_kernel_count, p["conv"]["kernelCount"]
                ))

                conv_config = {
                    "kernelSize": conv_kernel_size,
                    "kernelCount": int(conv_kernel_count),
                    "stride": 1,
                    "padding": "SAME",
                    "activation": global_activation
                }

                topology[block_key] = {
                    "#Conv": num_conv_in_block,
                    "#Pool": 1 if downsample_method == "POOL" else 0,
                    "#Strive": 1 if downsample_method == "STRIVE" else 0,
                    "Conv": conv_config
                }

                if downsample_method == "POOL":
                    pool_type_val = p["pool"]["poolType"][int(s_pool_type) % len(p["pool"]["poolType"])]
                    pool_kernel_size = p["pool"]["kernelSize"][int(s_pool_kernel_size) % len(p["pool"]["kernelSize"])]

                    if i == 0:
                        pool_dropout = 0.2
                    else:
                        valid_dropouts = [d for d in p["pool"]["dropoutRate"] if d >= prev_pool_dropout and d <= 0.5]
                        if not valid_dropouts:
                            pool_dropout = float(min(0.5, max(prev_pool_dropout, min(p["pool"]["dropoutRate"]))))
                        else:
                            pool_dropout = float(valid_dropouts[int(s_pool_dropout) % len(valid_dropouts)])

                    topology[block_key]["Pool"] = {
                        "kernelSize": pool_kernel_size,
                        "stride": 2,
                        "poolType": pool_type_val,
                        "padding": "SAME",
                        "dropoutRate": float(pool_dropout)
                    }
                    topology[block_key]["Strive"] = {}
                    prev_pool_dropout = pool_dropout
                else:
                    strive_kernel_size = p["strive"]["kernelSize"][int(s_strive_kernel_size) % len(p["strive"]["kernelSize"])]
                    strive_activation = p["strive"]["activation"][int(s_strive_activation) % len(p["strive"]["activation"])]

                    if i == 0:
                        strive_dropout = 0.2
                    else:
                        valid_dropouts = [d for d in p["strive"]["dropoutRate"] if d >= prev_pool_dropout and d <= 0.5]
                        if not valid_dropouts:
                            strive_dropout = float(min(0.5, max(prev_pool_dropout, min(p["strive"]["dropoutRate"]))))
                        else:
                            strive_dropout = float(valid_dropouts[int(s_strive_dropout) % len(valid_dropouts)])

                    topology[block_key]["Pool"] = {}
                    topology[block_key]["Strive"] = {
                        "kernelSize": strive_kernel_size,
                        "kernelCount": int(conv_kernel_count),
                        "stride": 2,
                        "padding": "SAME",
                        "activation": strive_activation,
                        "dropoutRate": float(strive_dropout)
                    }
                    prev_pool_dropout = strive_dropout

                prev_conv_kernel_size = conv_kernel_size
                prev_kernel_count = conv_kernel_count

        prev_fc_units = 0
        prev_fc_dropout = 0.0

        for i in range(p["max_fully_blocks"]):
            s_fc_units = get()
            s_fc_dropout = get()
            s_fc_activation = get()

            if i < num_fc:
                block_key = f"FULLY_BLOCK_{i+1}"
                fc_units = int(self._select_gradual_fc_units(
                    i, prev_fc_units, s_fc_units, p["fullyConnected"]["unitCount"]
                ))

                if i == 0:
                    fc_dropout = 0.3
                else:
                    valid_dropouts = [d for d in p["fullyConnected"]["dropoutRate"] if d >= prev_fc_dropout]
                    if not valid_dropouts:
                        fc_dropout = float(max(prev_fc_dropout, min(p["fullyConnected"]["dropoutRate"])))
                    else:
                        fc_dropout = float(valid_dropouts[int(s_fc_dropout) % len(valid_dropouts)])

                fc_act_choices = p["fullyConnected"]["activation"]
                fc_activation = fc_act_choices[int(s_fc_activation) % len(fc_act_choices)]

                topology[block_key] = {
                    "Fully": {
                        "unitCount": int(fc_units),
                        "dropoutRate": float(fc_dropout),
                        "activation": fc_activation
                    }
                }

                prev_fc_units = fc_units
                prev_fc_dropout = fc_dropout

        return topology

    def _select_gradual_kernel_count(self, block_index: int, prev_kernel_count: int, selection_param: float, kernel_count_options: List[int]) -> int:
        if block_index == 0:
            small = [k for k in kernel_count_options if k <= 96]
            if not small:
                small = [min(kernel_count_options)]
            return int(small[int(selection_param) % len(small)])
        else:
            gradual_options: List[int] = []
            if prev_kernel_count in kernel_count_options:
                gradual_options.append(prev_kernel_count)
            plus32 = prev_kernel_count + 32
            candidates_plus32 = [k for k in kernel_count_options if k >= plus32]
            if candidates_plus32:
                gradual_options.append(min(candidates_plus32))
            plus64 = prev_kernel_count + 64
            candidates_plus64 = [k for k in kernel_count_options if k >= plus64]
            if candidates_plus64:
                gradual_options.append(min(candidates_plus64))
            next_opts = [k for k in kernel_count_options if k >= prev_kernel_count + 32 and k <= prev_kernel_count + 96]
            for opt in next_opts:
                if opt not in gradual_options:
                    gradual_options.append(opt)
            if not gradual_options:
                valid = [k for k in kernel_count_options if k >= prev_kernel_count + 32]
                gradual_options = [min(valid)] if valid else [max(kernel_count_options)]
            gradual_options = sorted(list(dict.fromkeys(gradual_options)))
            return int(gradual_options[int(selection_param) % len(gradual_options)])

    def _select_gradual_fc_units(self, block_index: int, prev_fc_units: int, selection_param: float, fc_unit_options: List[int]) -> int:
        if block_index == 0:
            small = [u for u in fc_unit_options if u <= 256]
            if not small:
                small = [min(fc_unit_options)]
            return int(small[int(selection_param) % len(small)])
        else:
            valid_options: List[int] = []
            if prev_fc_units in fc_unit_options:
                valid_options.append(prev_fc_units)
            double_prev = prev_fc_units * 2
            if double_prev in fc_unit_options:
                valid_options.append(double_prev)
            intermediate = int(prev_fc_units * 1.5)
            closest_intermediate = min(fc_unit_options, key=lambda x: abs(x - intermediate))
            if closest_intermediate >= prev_fc_units and closest_intermediate not in valid_options:
                valid_options.append(closest_intermediate)
            if not valid_options:
                ge = [u for u in fc_unit_options if u >= prev_fc_units]
                valid_options = ge if ge else [min(fc_unit_options, key=lambda x: abs(x - prev_fc_units))]
            return int(valid_options[int(selection_param) % len(valid_options)])

    def topology_to_state(self, topo: Dict[str, Any]) -> np.ndarray:
        p = self.parameters
        state: List[float] = []
        topo_params = topo["Topology"]
        state.append(float(topo_params["#ConvBlock"]))
        state.append(float(topo_params["#FullyBlock"]))
        activation_choices = p.get("activations", ['relu', 'elu', 'leaky_relu', 'swish'])
        state.append(float(activation_choices.index(topo_params.get("activation", "relu"))))

        for i in range(p["max_conv_blocks"]):
            block_key = f"CONV_BLOCK_{i+1}"
            if block_key in topo:
                block = topo[block_key]
                conv = block["Conv"]
                state.append(float(block["#Conv"] - 1))
                state.append(float(p["conv"]["kernelSize"].index(conv["kernelSize"])))
                state.append(float(p["conv"]["kernelCount"].index(int(conv["kernelCount"]))))
                state.append(0.0 if block["#Pool"] == 1 else 1.0)
                if block["#Pool"] == 1:
                    pool = block["Pool"]
                    state.append(float(p["pool"]["poolType"].index(pool["poolType"])))
                    state.append(float(p["pool"]["dropoutRate"].index(pool["dropoutRate"])))
                    state.append(float(p["pool"]["kernelSize"].index(pool["kernelSize"])))
                    state.extend([0.0, 0.0, 0.0])
                else:
                    strive = block["Strive"]
                    state.extend([0.0, 0.0, 0.0])
                    state.append(float(p["strive"]["kernelSize"].index(strive["kernelSize"])))
                    state.append(float(p["strive"]["activation"].index(strive["activation"])))
                    state.append(float(p["strive"]["dropoutRate"].index(strive["dropoutRate"])))
            else:
                state.extend([0.0] * 10)

        for i in range(p["max_fully_blocks"]):
            block_key = f"FULLY_BLOCK_{i+1}"
            if block_key in topo:
                fc = topo[block_key]["Fully"]
                state.append(float(p["fullyConnected"]["unitCount"].index(int(fc["unitCount"]))))
                state.append(float(p["fullyConnected"]["dropoutRate"].index(float(fc["dropoutRate"]))))
                state.append(float(p["fullyConnected"]["activation"].index(fc["activation"])))
            else:
                state.extend([0.0] * 3)

        return np.array(state, dtype=float)




def preprocess_custom_topology(raw_topo):
    processed = {
        "conv": [],
        "fullyConnected": [],
        "activation": raw_topo.get("Topology", {}).get("activation", "relu"),
    }

    num_conv_blocks = raw_topo["Topology"].get("#ConvBlock", 0)
    for i in range(num_conv_blocks):
        block_key = f"CONV_BLOCK_{i+1}"
        block = raw_topo.get(block_key, {})

        # Extract conv configuration
        conv_config = block.get("Conv", {})

        # Build block configuration
        block_config = {
            "kernelSize": conv_config.get("kernelSize", 3),
            "kernelCount": int(conv_config.get("kernelCount", 32)),  
            "stride": conv_config.get("stride", 1),
            "padding": conv_config.get("padding", "SAME"),  
            "activation": conv_config.get("activation", "relu"),
            "num_convs": block.get("#Conv", 1),
            "has_pool": block.get("#Pool", 0) > 0,
            "has_strive": block.get("#Strive", 0) > 0
        }

        if block_config["has_pool"]:
            pool_config = block.get("Pool", {})
            block_config["pool"] = {
                "kernelSize": pool_config.get("kernelSize", 2),
                "stride": pool_config.get("stride", 2),
                "poolType": pool_config.get("poolType", "MAX"),
                "dropoutRate": float(pool_config.get("dropoutRate", 0.0))
            }

        if block_config["has_strive"]:
            strive_config = block.get("Strive", {})
            block_config["strive"] = {
                "kernelSize": strive_config.get("kernelSize", 2),
                "kernelCount": int(strive_config.get("kernelCount", block_config["kernelCount"])),
                "stride": strive_config.get("stride", 2),
                "padding": strive_config.get("padding", "VALID"),
                "activation": strive_config.get("activation", "relu"),
                "dropoutRate": float(strive_config.get("dropoutRate", 0.0))
            }

        processed["conv"].append(block_config)

    num_fc_blocks = raw_topo["Topology"].get("#FullyBlock", 0)
    for i in range(num_fc_blocks):
        block_key = f"FULLY_BLOCK_{i+1}"
        block = raw_topo.get(block_key, {})
        if "Fully" in block:
            fc_config = {
                "unitCount": int(block["Fully"].get("unitCount", 128)),
                "dropoutRate": float(block["Fully"].get("dropoutRate", 0.0)),
                "activation": block["Fully"].get("activation", "relu")
            }
            processed["fullyConnected"].append(fc_config)

    return processed

