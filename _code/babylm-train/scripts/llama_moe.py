from pathlib import Path
import time
from typing import List, Set

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers import LlamaForCausalLM
from .llama_moe_config import LlamaMoEConfig

class LlamaMoELogger:

    def __init__(self):
        self._buffer_size: int = 100
        self._log_id = time.strftime("%Y%m%d-%H%M%S")
        self._buffer = [
            "-----------------------------",
            f"Starting LOG with ID: {self._log_id}",
            "-----------------------------",
        ]
        self._dest_folder = Path(__file__).parent.parent / "log"
        self._dest_folder.mkdir(parents=True, exist_ok=True)
        self._dest_file = self._dest_folder / f"log_run_{self._log_id}.txt"


    def log(self, msg):
        self._buffer.append(msg)
        if len(self._buffer) > self._buffer_size:
            with open(self._dest_file, "a") as f:
                f.write("\n".join(self._buffer + ["\n"]))
                self._buffer = []

    def flush(self):
        with open(self._dest_file, "a") as f:
            f.write("\n".join(self._buffer + ["\n"]))
            self._buffer = []

class LlamaMoEExpert(nn.Module):
    def __init__(self, config, expert_intermediate_size):
        super().__init__()
        bias = config.mlp_bias
        self.gate_proj = nn.Linear(config.hidden_size, expert_intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, expert_intermediate_size, bias=bias)
        self.down_proj = nn.Linear(expert_intermediate_size, config.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SparseLlamaMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self.router_aux_loss = None
        self.router_supervised_loss = None
        self.experts = nn.ModuleList(
            LlamaMoEExpert(config, config.expert_intermediate_size)
            for _ in range(config.num_experts)
        )
        # Shared expert initialization
        if self._config.use_shared_expert:
            self.shared_expert = LlamaMoEExpert(config, config.shared_expert_intermediate_size)
            if self._config.use_shared_expert_weighting:
                self.shared_expert_gate = nn.Linear(config.hidden_size + config.num_experts, 1, bias=config.mlp_bias)
                nn.init.normal_(self.shared_expert_gate.weight, std=config.shared_expert_gate_init_std)
        else:
            self.shared_expert = None
        # Router initialization
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=config.router_init_std)
        # Device name for efficient routing
        self.device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def _normalize_probs_with_noise(self, probs, noise_scale=0.00005):
        if probs is None:
            raise ValueError("probs must be provided for training.")
        noise = torch.rand_like(probs) * noise_scale
        probs = probs + noise
        row_sum = torch.sum(probs, dim=-1, keepdim=True)
        probs = probs / row_sum
        return probs

    def _expert_gold_to_external_mapping(self, probs, expert_gold_to_internal_mapping):
        if probs is None:
            raise ValueError(f"Probs must be provided for training but are {str(probs)[:100]}")
        if expert_gold_to_internal_mapping is None:
            raise ValueError(f"Expert_gold_to_internal_mapping must be provided for training but is {expert_gold_to_internal_mapping}")
        mapped_values = torch.zeros_like(probs)
        for src, dst in expert_gold_to_internal_mapping.items():
            mapped_values[:, dst] = probs[:, src]
        return mapped_values

    def logger_log(self, logger, msg: str):
        if logger:
            logger.log(msg)

    def inspect_layer_flat_output(self, layer_flat_output) -> str:
        if layer_flat_output is None:
            return "None"
        else:
            mean = torch.mean(layer_flat_output).item()
            max_val = torch.max(layer_flat_output).item()
            min_val = torch.min(layer_flat_output).item()
            variance = torch.var(layer_flat_output).item()
            return f"flat_layer_output -> mean: {mean:.4f}, max: {max_val:.4f}, min: {min_val:.4f}, var: {variance:.6f}"

    def forward(self, x):

        logger = getattr(self, "current_logger", None)
        expert_routing_probabilities = getattr(self, "current_expert_routing_probabilities", None)
        single_expert_target_idx = getattr(self, "current_single_expert_target_idx", None)
        attention_mask = getattr(self, "current_attention_mask", None)

        batch_size, seq_len, hidden_size = x.shape
        flat_x = x.reshape(-1, hidden_size)

        '''
        flat_mask is the usual attention mask that contains either 1 for tokens that need to be attended to and 0 for
        others such as padding tokens.
        '''
        if attention_mask is not None:
            flat_mask = attention_mask.reshape(-1).float()
            active_tokens = flat_mask.sum().clamp(min=1.0)
        else:
            flat_mask = torch.ones(flat_x.shape[0], device=flat_x.device, dtype=torch.float)
            active_tokens = flat_mask.sum()

        '''
        This routing_mode is active during the base training phase. There are no routing weights available and every
        token is routed to the shared expert.
        NOTE: This only works if 'use_shared_expert' is enabled in the configuration.
        '''
        if self._config.routing_mode == "only_shared_expert":
            # 1. Determine shared expert output
            if not self._config.use_shared_expert:
                raise ValueError("use_shared_expert must be enabled for routing_mode 'only_shared_expert'")
            flat_output = self.shared_expert(flat_x)
            if self._config.activate_debug_log:
                self.logger_log(logger, f"[only-shared-expert] Shared expert active")
            # 2. Apply the flat mask to set masked token output to 0.0
            flat_output = flat_output * flat_mask.unsqueeze(-1)
            # 3. Set load balancing loss and supervised loss to 0.0 since no load balancing takes place and no gold labels are available
            self.router_aux_loss = None
            self.router_supervised_loss = torch.tensor(0.0, device=flat_x.device, dtype=flat_x.dtype)
            if self._config.activate_debug_log:
                self.logger_log(logger, f"[only-shared-expert] {self.inspect_layer_flat_output(flat_output)}")
            return flat_output.reshape(batch_size, seq_len, hidden_size)

        '''
        This routing_mode is active during the base training phase. There are no routing weights available and every
        expert is weighted the same amount.
        '''
        if self._config.routing_mode == "all_experts":
            # 1. Artificially create a weight matrix that weights every expert the same
            weights = torch.full((self._config.num_experts,), 1.0 / self._config.num_experts, device=flat_x.device, dtype=flat_x.dtype)
            # 2. Determine each token weighted expert output
            layer_outputs = [expert(flat_x) for expert in self.experts]
            stacked_outputs = torch.stack(layer_outputs)
            weighted_outputs = stacked_outputs * weights.view(self._config.num_experts, 1, 1)
            flat_output = torch.sum(weighted_outputs, dim=0)
            # 3. Add shared expert output and shared expert weighting if enabled
            if self._config.use_shared_expert:
                if self._config.use_shared_expert_weighting:
                    expanded_weights = weights.unsqueeze(0).expand(flat_x.shape[0], -1)
                    shared_expert_weight = torch.sigmoid(
                        self.shared_expert_gate(
                            torch.cat([flat_x, expanded_weights], dim=1)
                        )
                    )
                    flat_output += self.shared_expert(flat_x) * shared_expert_weight
                    if self._config.activate_debug_log:
                        self.logger_log(logger, f"[all-experts] Shared weighted expert active")
                else:
                    flat_output += self.shared_expert(flat_x)
                    if self._config.activate_debug_log:
                        self.logger_log(logger, f"[all-experts] Shared expert active")
            # 4. Apply the flat mask to set masked token output to 0.0
            flat_output = flat_output * flat_mask.unsqueeze(-1)
            # 5. Set load balancing loss and supervised loss to 0.0 since no load balancing takes place and no gold labels are available
            self.router_aux_loss = None
            self.router_supervised_loss = torch.tensor(0.0, device=flat_x.device, dtype=flat_x.dtype)
            if self._config.activate_debug_log:
                self.logger_log(logger, f"[all-experts] {self.inspect_layer_flat_output(flat_output)}")
            return flat_output.reshape(batch_size, seq_len, hidden_size)

        '''
        This routing_mode is active inbetween the base and expert training phase if the expert to topic matching is
        loss_based. There are no routing weights available and exactly one expert is active and weighted fully.
        'single_expert_target_idx' is needed during to determine what exact expert is active.
        '''
        if self._config.routing_mode == "single_expert":
            # 1. Determine the single 'single_expert_target_idx' expert token output
            if single_expert_target_idx is None:
                raise ValueError("single_expert_target_idx must be provided for training.")
            if self._config.activate_debug_log:
                self.logger_log(logger, f"[single-expert] Target expert is {single_expert_target_idx}")
            expert = self.experts[single_expert_target_idx]
            output = expert(flat_x)
            # 2. Add shared expert output and shared expert weighting if enabled
            if self._config.use_shared_expert:
                if self._config.use_shared_expert_weighting:
                    routing_probs = torch.zeros((1, self._config.num_experts), device=flat_x.device, dtype=flat_x.dtype)
                    routing_probs[0, single_expert_target_idx] = 1.0
                    expanded_routing_probs = routing_probs.expand(flat_x.shape[0], -1)
                    shared_expert_weight = torch.sigmoid(
                        self.shared_expert_gate(
                            torch.cat([flat_x, expanded_routing_probs], dim=1)
                        )
                    )
                    output += self.shared_expert(flat_x) * shared_expert_weight
                    if self._config.activate_debug_log:
                        self.logger_log(logger, f"[single-expert] Shared weighted expert active")
                else:
                    output += self.shared_expert(flat_x)
                    if self._config.activate_debug_log:
                        self.logger_log(logger, f"[single-expert] Shared expert active")
            # 3. Apply the flat mask to set masked token output to 0.0
            output = output * flat_mask.unsqueeze(-1)
            # 4. Set load balancing loss and supervised loss to 0.0 since no load balancing takes place and no gold labels are available
            self.router_aux_loss = None
            self.router_supervised_loss = torch.tensor(0.0, device=flat_x.device, dtype=flat_x.dtype)
            if self._config.activate_debug_log:
                self.logger_log(logger, f"[single-expert] {self.inspect_layer_flat_output(output)}")
            return output.reshape(batch_size, seq_len, hidden_size)

        '''
        This routing_mode is active during the expert training phase where gold label 'expert_routing_probabilities' are
        available. Configurable options include
        1. 'routing_mode' Top-p ('top_p_experts') with 'top_p_experts__threshold' or top-k ('top_k_experts') with 'experts_top_k'
        2. Routing by gold labels during training ('router_teacher_forcing'), or routing by router prediction
        3.  Enable shared experts with 'use_shared_expert' and weighting with 'use_shared_expert_weighting'
        '''
        if self._config.routing_mode in ["top_p_experts", "top_k_experts"]:
            # 1. Calculate the predicted router logits and probs
            router_logits = self.router(flat_x).float()
            router_probs = torch.softmax(router_logits, dim=-1)
            # 2. Calculate gold label routing probs, set supervised loss, and perform router "teacher forcing" (if enabled)
            if expert_routing_probabilities is not None:
                # 1. Calculate gold label routing probs
                gold_probs = expert_routing_probabilities.reshape(-1, self._config.num_experts)
                # 1.1 Either use fixed expert to topic mapping (Gold labels default order) or a custom one
                if self._config.use_fixed_expert_mapping:
                    gold_probs_reordered = gold_probs
                else:
                    gold_probs_reordered = self._expert_gold_to_external_mapping(gold_probs, self._config.expert_gold_to_internal_mapping)
                final_gold_probs = self._normalize_probs_with_noise(gold_probs_reordered)
                # 2. Set supervised loss
                if self._config.router_loss_type == "kl":
                    # Calculate KL divergence router loss
                    raw_loss = torch.nn.functional.kl_div(
                        torch.log(router_probs + 1e-9),
                        final_gold_probs,
                        reduction='none'
                    ).sum(-1)
                elif self._config.router_loss_type == "ce":
                    # Calculate Cross-Entropy router loss using raw logits because CE loss in PyTorch expects raw logits and not probabilities
                    raw_loss = torch.nn.functional.cross_entropy(
                        router_logits,
                        final_gold_probs,
                        reduction='none'
                    )
                else:
                    raise ValueError(f"Unsupported router_loss_type: {self._config.router_loss_type}")
                self.router_supervised_loss = (raw_loss * flat_mask).sum() / active_tokens
                if self._config.activate_debug_log:
                    self.logger_log(logger, f"[{self._config.routing_mode}] {self._config.router_loss_type}-loss: {self.router_supervised_loss.item()}")
                # 3. Perform router "teacher forcing" (if enabled)
                if self._config.router_teacher_forcing:
                    routing_source_probs = final_gold_probs
                else:
                    routing_source_probs = router_probs
            else:
                # 1. Calculate gold label routing probs (NO GOLD LABELS AVAILABLE DURING INFERENCE)
                # 2. Set supervised loss (NO LOSS DURING INFERENCE)
                self.router_supervised_loss = torch.tensor(0.0, device=flat_x.device, dtype=flat_x.dtype)
                if self._config.activate_debug_log:
                    self.logger_log(logger, f"[{self._config.routing_mode}] {self._config.router_loss_type}-loss: (No gold probs give)")
                # 3. Perform router "teacher forcing" (NO GOLD LABELS AVAILABLE DURING INFERENCE)
                routing_source_probs = router_probs

            # 3. Calculate routing weights masked out and normalized based on the current strategy top_k or top_p
            '''
            NOTE: Here it is possible that 'routing_source_probs' is either gold label probs, if provided and 
            'router_teacher_forcing' is enabled in the configuration, or the models own predicted probabilities by
            the router during inference or when 'router_teacher_forcing' is disabled.
            '''
            if self._config.routing_mode == "top_p_experts":
                # If 'top_p_experts' is selected as a 'routing_mode', 'top_p_experts__threshold' can be modified
                top_p_threshold = self._config.top_p_experts__threshold
                if not top_p_threshold:
                    raise ValueError("top_p_experts__threshold must be provided for training with routing mode top_p_experts")
                sorted_probs, sorted_idx = torch.sort(routing_source_probs, descending=True, dim=-1)
                cums_probs = torch.cumsum(sorted_probs, dim=-1)
                top_p_mask = (cums_probs - sorted_probs) < top_p_threshold
                selected_probs = sorted_probs * top_p_mask
                selected_probs = selected_probs / (selected_probs.sum(dim=-1, keepdim=True) + 1e-9)
                routing_weights = torch.zeros_like(routing_source_probs).scatter_(-1, sorted_idx, selected_probs)
            elif self._config.routing_mode == "top_k_experts":
                # If 'top_k_experts' is selected as a 'routing_mode', 'experts_top_k' can be modified
                top_k_probs, top_k_indices = torch.topk(routing_source_probs, self._config.experts_top_k, dim=-1)
                selected_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-9)
                routing_weights = torch.zeros_like(routing_source_probs).scatter_(-1, top_k_indices, selected_probs)
            else:
                raise ValueError(f"Unsupported routing mode: {self._config.routing_mode}")

            # 4. Mask out the tokens to not attend to in the routing weights
            routing_weights = routing_weights * flat_mask.unsqueeze(-1)

            # 5. Calculate load balancing loss based on predicted original router_probs and final routing weights
            '''
            NOTE: It is usually useless to enable 'router_teacher_forcing' and 'use_router_aux_loss' at the
            same time since we force the router into a distribution which we predetermined by the gold labels. When
            'teacher_forcing' is disable, a 'use_router_aux_loss' can be useful to find a beneficial tradeoff
            between the gold label and the expert label (possibly more explorative).
            '''
            if self._config.use_router_aux_loss and expert_routing_probabilities is not None:
                selected_experts_mask = (routing_weights > 0).float()
                router_probs_masked = router_probs * flat_mask.unsqueeze(-1)
                tokens_per_expert = selected_experts_mask.sum(dim=0) / active_tokens
                prob_per_expert = router_probs_masked.sum(dim=0) / active_tokens
                self.router_aux_loss = self._config.num_experts * (tokens_per_expert * prob_per_expert).sum()
                if self._config.activate_debug_log:
                    self.logger_log(logger,f"[{self._config.routing_mode}] Tokens per expert: {[round(x, 4) for x in tokens_per_expert.tolist()]}")
                    self.logger_log(logger,f"[{self._config.routing_mode}] Probs per expert: {[round(x, 4) for x in prob_per_expert.tolist()]}")
                    self.logger_log(logger, f"[{self._config.routing_mode}] Router auxiliary loss: {self.router_aux_loss.item()}")
            else:
                self.router_aux_loss = None

            # 6. Define the output, assemble expert outputs, and add the shared expert
            if self.device_name == "cuda":
                # 1. Define the output and assemble expert outputs
                output = torch.zeros_like(flat_x)
                for expert_idx, expert in enumerate(self.experts):
                    token_idx = (routing_weights[:, expert_idx] > 0).nonzero(as_tuple=True)[0]
                    if token_idx.numel() == 0:
                        continue
                    expert_out = expert(flat_x[token_idx])
                    expert_weight = routing_weights[token_idx, expert_idx].to(expert_out.dtype)
                    scaled_expert_out = expert_out * expert_weight[:, None]
                    output.index_add_(0, token_idx, scaled_expert_out.to(output.dtype))
                # 2. Add shared expert output and shared expert weighting if enabled
                if self._config.use_shared_expert:
                    if self._config.use_shared_expert_weighting:
                        shared_expert_weight = torch.sigmoid(
                            self.shared_expert_gate(torch.cat([flat_x, router_probs], dim=1))
                        )
                        output += self.shared_expert(flat_x) * shared_expert_weight
                        if self._config.activate_debug_log:
                            self.logger_log(logger, f"[{self._config.routing_mode}] Weighted shared expert active")
                    else:
                        output += self.shared_expert(flat_x)
                        if self._config.activate_debug_log:
                            self.logger_log(logger, f"[{self._config.routing_mode}] Shared expert active")
                if self._config.activate_debug_log:
                    self.logger_log(logger, f"[{self._config.routing_mode}] {self.inspect_layer_flat_output(output)}")
                return output.reshape(batch_size, seq_len, hidden_size)

            elif self.device_name == "mps":
                # 1. Define the output and assemble expert outputs
                output = torch.zeros_like(flat_x)
                for expert_idx, expert in enumerate(self.experts):
                    expert_weights = routing_weights[:, expert_idx].unsqueeze(1).to(flat_x.dtype)
                    expert_out = expert(flat_x)
                    output += expert_out * expert_weights
                # 2. Add shared expert output and shared expert weighting if enabled
                if self._config.use_shared_expert:
                    if self._config.use_shared_expert_weighting:
                        shared_expert_weight = torch.sigmoid(
                            self.shared_expert_gate(torch.cat([flat_x, router_probs], dim=1))
                        )
                        output += self.shared_expert(flat_x) * shared_expert_weight
                        if self._config.activate_debug_log:
                            self.logger_log(logger, f"[{self._config.routing_mode}] Weighted shared expert active")
                    else:
                        output += self.shared_expert(flat_x)
                        if self._config.activate_debug_log:
                            self.logger_log(logger, f"[{self._config.routing_mode}] Shared expert active")
                if self._config.activate_debug_log:
                    self.logger_log(logger, f"[t{self._config.routing_mode}] {self.inspect_layer_flat_output(output)}")

                return output.reshape(batch_size, seq_len, hidden_size)

        raise ValueError(f"Unexpected Error in {self._config.routing_mode}")


class LlamaMoEForCausalLM(LlamaForCausalLM):

    config_class = LlamaMoEConfig

    def __init__(self, config):
        super().__init__(config)
        if config.activate_debug_log:
            self._logger = LlamaMoELogger()
        else:
            self._logger = None
        self._step: int = 0
        replace_mlp_with_moe(self)

    def forward(self, *args, **kwargs):

        # Store custom variables in the MoE layers before the forward pass
        current_expert_routing_probabilities_tmp = kwargs.pop("expert_routing_probabilities", None)
        current_single_expert_target_idx_tmp = kwargs.pop("single_expert_target_idx", None)
        current_attention_mask_tmp = kwargs.get("attention_mask", None)
        current_logger_tmp = self._logger

        for layer in self.model.layers:
            if hasattr(layer, "mlp") and isinstance(layer.mlp, SparseLlamaMoE):
                layer.mlp.current_expert_routing_probabilities = current_expert_routing_probabilities_tmp
                layer.mlp.current_single_expert_target_idx = current_single_expert_target_idx_tmp
                layer.mlp.current_logger = current_logger_tmp
                layer.mlp.current_attention_mask = current_attention_mask_tmp

        # Forward pass
        out = super().forward(*args, **kwargs)

        if self.config.activate_debug_log and out.loss is not None and self.training:
            self._logger.log(f"[LOSS_LOG]step-{self._step}|cross-entropy-loss:{out.loss.item()}")

        # Collect auxiliary losses from all layers
        if out.loss is not None:
            aux_losses = [
                layer.mlp.router_aux_loss
                for layer in self.model.layers
                if getattr(layer.mlp, "router_aux_loss", None) is not None
            ]
            if aux_losses:
                out.loss = out.loss + self.config.router_aux_loss_coef * torch.stack(aux_losses).sum()
                if self.config.activate_debug_log and self.training:
                    self._logger.log(f"[LOSS_LOG]step-{self._step}|auxiliary-loss:{torch.stack(aux_losses).sum().item() * self.config.router_aux_loss_coef}")

        # Collect supervised losses from all layers
        if out.loss is not None:
            supervised_losses = [
                layer.mlp.router_supervised_loss
                for layer in self.model.layers
                if getattr(layer.mlp, "router_supervised_loss", None) is not None
            ]
            if supervised_losses:
                out.loss = out.loss + self.config.router_supervised_loss_coef * torch.stack(supervised_losses).sum()
                if self.config.activate_debug_log and self.training:
                    self._logger.log(f"[LOSS_LOG]step-{self._step}|supervised-loss:{torch.stack(supervised_losses).sum().item() * self.config.router_supervised_loss_coef}")

        # Clean up references
        for layer in self.model.layers:
            if hasattr(layer, "mlp") and isinstance(layer.mlp, SparseLlamaMoE):
                layer.mlp.current_expert_routing_probabilities = None
                layer.mlp.current_single_expert_target_idx = None
                layer.mlp.current_logger = None
                layer.mlp.current_attention_mask = None

        # Increase step count
        self._step += 1

        # Flush logger
        if self._logger is not None:
            self._logger.flush()

        return out

def get_moe_layer_indices(cfg) -> Set[int]:
    total_layers = cfg.num_hidden_layers
    num_moe_layers = cfg.num_moe_layers_of_total
    moe_layers_position = cfg.moe_layers_position

    if moe_layers_position != "all" and num_moe_layers > total_layers:
        raise ValueError(f"Requested {num_moe_layers} MoE layers, but model only has {total_layers}.")

    if moe_layers_position == "bottom":
        target_indices = set(range(num_moe_layers))
    elif moe_layers_position == "top":
        target_indices = set(range(total_layers - num_moe_layers, total_layers))
    elif moe_layers_position == "middle":
        start_idx = (total_layers - num_moe_layers) // 2
        target_indices = set(range(start_idx, start_idx + num_moe_layers))
    elif moe_layers_position == "alternating":
        step_size = total_layers // num_moe_layers
        current_layer = 1
        target_indices = set()
        while len(target_indices) < num_moe_layers and current_layer < total_layers:
            target_indices.add(current_layer)
            current_layer += step_size
    elif moe_layers_position == "all":
        target_indices = set(range(total_layers))
    else:
        raise ValueError(f"Unknown position strategy: {moe_layers_position}")

    return target_indices


def replace_mlp_with_moe(model):
    target_indices = get_moe_layer_indices(model.config)

    print(f"Applying MoE to layers: {sorted(list(target_indices))}")

    for i, layer in enumerate(model.model.layers):
        if i in target_indices:
            layer.mlp = SparseLlamaMoE(model.config)

    return model

def copy_mlp(source_mlp, target_mlp):
    '''
    Copies the mlp from source LLamaMoEExpert to target LLamaMoEExpert.
    '''
    for name in ("gate_proj", "up_proj", "down_proj"):
        source = getattr(source_mlp, name)
        target = getattr(target_mlp, name)

        if source.weight.shape != target.weight.shape:
            raise ValueError(f"Cannot copy {name}: {source.weight.shape} -> {target.weight.shape}")
        target.weight.data.copy_(source.weight.data)
        if source.bias is not None:
            target.bias.data.copy_(source.bias.data)
