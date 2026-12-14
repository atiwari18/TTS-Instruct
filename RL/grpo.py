import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from utils.utils import save_policy

class GRPO():
    def __init__(self, exploration=0.1):
        if not 0 <= exploration < 1:
            raise ValueError("exploration must be in [0, 1)")
        
        self.exploration = exploration
        self.max_prompt_tokens=4096
    
    def _get_action_log_probs(self, model, tokenizer, sentences, boundary, selected, budget):
        numbered_script = "\n".join(
            f"[{i}] {sentence}"
            for i, sentence in enumerate(sentences, start=1)
        )

        pauses_left = budget - len(selected)
        boundaries_left = len(sentences) - boundary + 1

        prompt = (
            f"Full script:\n{numbered_script}\n\n"
            f"Consider a pause immediately after sentence [{boundary}].\n"
            f"Pauses already placed after sentences: {selected}.\n"
            f"Pauses left, including this boundary: {pauses_left}.\n"
            "Should a pause go here? Answer 0 (no) or 1 (yes):"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=False,
            return_token_type_ids=False,
        )

        if inputs["input_ids"].shape[1] > self.max_prompt_tokens:
            raise ValueError("Full script prompt exceeds the token limit")

        device = next(model.parameters()).device

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        logits = model(**inputs)["logits"][0].float()

        pauses_left = budget - len(selected)
        boundaries_left = len(sentences) - boundary + 1

        q = pauses_left / boundaries_left

        # This helper is called only for free decisions.
        assert 0 < q < 1

        # Difference between the two learned logits.
        learned_logit = logits[1] - logits[0]

        # Convert budget probability to log-odds.
        budget_logit = torch.logit(logits.new_tensor(q))

        # Combine learned preference with budget preference.
        adjusted_logit = learned_logit + budget_logit

        # Convert into a two-action log-probability distribution.
        log_probs = F.log_softmax(
            torch.stack([
                torch.zeros_like(adjusted_logit),
                adjusted_logit
            ]),
            dim=-1
        )

        return log_probs

    @torch.no_grad()
    def sample_pause_sequence(self, model, tokenizer, sentences, budget):
        decisions = []
        selected = []
        free_decisions = []

        for boundary in range(1, len(sentences) + 1):
            pauses_left = budget - len(selected)
            boundaries_left = len(sentences) - boundary + 1

            if pauses_left == 0:
                action = 0
            elif pauses_left == boundaries_left:
                action = 1
            else:
                log_probs = self._get_action_log_probs(model, tokenizer, sentences, boundary, selected, budget)

                action = torch.multinomial(log_probs.exp(), 1).item()

                free_decisions.append({
                    "boundary" : boundary, 
                    "selected_before" : selected.copy(), 
                    "action": action
                })

            decisions.append(action)

            if action == 1:
                selected.append(boundary)

        return {
            "decisions" : decisions, 
            "free_decisions" : free_decisions
        }

    # def longest_reward(self, decisions, sentences, budget):
    #     # Length is measured in characters. Earlier sentences win ties.
    #     target = set(sorted(range(len(sentences)), key=lambda i: -len(sentences[i]))[:budget])

    #     chosen = {i for i, action in enumerate(decisions) if action == 1}

    #     return len(chosen & target) / budget


    def longest_reward(self, decisions, sentences, budget):
        if budget == 0:
            return 1.0

        lengths = [len(s) for s in sentences]

        target = sorted(
            range(len(sentences)),
            key=lambda i: (-lengths[i], i)
        )[:budget]

        chosen = [
            i for i, action in enumerate(decisions)
            if action == 1
        ]

        optimal_total = sum(lengths[i] for i in target)
        selected_total = sum(lengths[i] for i in chosen)

        if optimal_total == 0:
            return 1.0

        return selected_total / optimal_total

    @torch.no_grad()
    def inspect_policy(self, model, tokenizer, script, label):
        model.eval()

        sentences = script["sentences"]
        budget = script["budget_K"]

        log_probs = self._get_action_log_probs(
            model=model,
            tokenizer=tokenizer,
            sentences=sentences,
            boundary=1,
            selected=[],
            budget=budget
        )

        probs = log_probs.exp()
        q = budget / len(sentences)

        print(
            f"{label} | "
            f"Budget baseline={q:.6f} | "
            f"P(pause)={probs[1].item():.8f} | "
            f"P(no pause)={probs[0].item():.8f}"
        )


    def grpo_steps(self, model, tokenizer, script, group_size):
        sentences, budget = script["sentences"], script["budget_K"]

        if not sentences or not 0 <= budget <= len(sentences):
            raise ValueError("Expected a nonempty script and a valid pause budget")
        if group_size < 2:
            raise ValueError("G >= 2")
        if budget == 0 or budget == len(sentences):
            return None, 1.0

        model.eval()  # Gradients still flow through the classifier head.

        rewards = []
        decisions = []

        #Collecting decisions
        for _ in range(group_size):
            pause_sequence = self.sample_pause_sequence(
                model, tokenizer, sentences, budget
            )

            reward = self.longest_reward(pause_sequence["decisions"], sentences, budget)

            rewards.append(reward)
            decisions.append(pause_sequence)

        unique_sequences = {
            tuple(t["decisions"])
            for t in decisions
        }

        # print(
        #     f"Unique sequences: "
        #     f"{len(unique_sequences)}/{group_size}"
        # )

        # print(
        #     "Selected pauses:",
        #     [
        #         [i + 1 for i, a in enumerate(t["decisions"]) if a == 1]
        #         for t in decisions
        #     ]
        # )

        #Calculating advantages
        rewards = torch.tensor(rewards, dtype=torch.float32)
        mean_reward = rewards.mean().item()
        std_reward = rewards.std(unbiased=False).item()

        # print(
        #     f"Rollout rewards: {rewards.tolist()} | "
        #     f"Mean: {mean_reward:.3f} | "
        #     f"Std: {std_reward:.3f}"
        # )

        positive_reward_rate = (
            (rewards > 0).float().mean().item()
        )

        # print(f"Positive reward rate: {positive_reward_rate:.3f}")

        reward_spread = (
            rewards.max() - rewards.min()
        ).item()

        if reward_spread < 1e-6:
            return None, mean_reward

        # advantages = (
        #     (rewards - rewards.mean()) / std_reward
        # ).tolist()

        advantages = (
            rewards - rewards.mean()
        ).tolist()

        #Replay with gradients
        total_loss = 0.0
        for pause_sequence, advantage in zip(decisions, advantages):
            for d in pause_sequence["free_decisions"]:
                #Reconstruct original decision 
                log_probs = self._get_action_log_probs(model, tokenizer, sentences, d["boundary"], d["selected_before"], budget)

                # probs = log_probs.exp()
                # entropy = -(probs * log_probs).sum()
                # boundary = d["boundary"]

                # print(
                #     f"Boundary {boundary} | "
                #     f"P(pause)={probs[1].item():.4f} | "
                #     f"Entropy={entropy.item():.4f}"
                # )

                action = d["action"]

                #Original group-normalized loss
                loss = ( -advantage * log_probs[action] / group_size )

                #Store only a numerical value not the computational graph
                total_loss += loss.detach().item()

                #Accumulate gradients and release forward computation graph
                loss.backward()

        return total_loss, mean_reward


    def evaluate_policy(self, model, tokenizer, scripts, save_dir=None):
        model.eval()
        rewards = []
        all_decisions = []

        with torch.no_grad():
            for script in scripts:
                output = self.sample_pause_sequence(model, tokenizer, script["sentences"], script["budget_K"])

                decisions = output["decisions"]

                r = self.longest_reward(decisions, script["sentences"], script["budget_K"])
                rewards.append(r)
                all_decisions.append(decisions)

            if save_dir is not None:
                to_write = scripts[0]

                save_dir = save_dir + "/policy_evaluation.txt"
                Path(save_dir).parent.mkdir(parents=True, exist_ok=True)

                with open(save_dir, "w") as file:
                    file.write(f"Synthetic reward on novel script: {rewards[0]:.3f}\n\n")

                    for sentence, pause_duration in zip(to_write["sentences"], all_decisions[0]):
                        if pause_duration == 1:
                            text = sentence + " " + "[PAUSE]" + " \n"
                            file.write(text)
                        else:
                            text = sentence + " " + "[NO PAUSE]" + " \n"
                            file.write(text)

                return

            else: 
                return sum(rewards) / len(scripts)

    def train_synthetic(self, model, tokenizer, scripts, steps, group_size, lr, save_dir):
        if not scripts or steps < 1 or group_size < 2:
            raise ValueError("Training needs scripts, steps >= 1, and group_size >= 2")

        split_idx = int(len(scripts) * 0.8)
        train = scripts[:split_idx]
        holdout = scripts[split_idx:]

        groups = [{"params": list(model.classifier.parameters()), "lr": lr}]
        
        if model.use_lora:
            lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
            assert lora_params, "No trainable LoRA parameters were found"
            groups.insert(0, {"params": lora_params, "lr": 2e-4})

        optimizer = AdamW(groups, weight_decay=0.01)
        updates = 0
        total_reward = 0.0

        for step in range(steps):
            # if step == 0:
            #     self.inspect_policy(
            #         model, tokenizer, scripts[0], "BEFORE UPDATE"
            #     )

            script = train[step % len(train)]
            optimizer.zero_grad(set_to_none=True)
            
            loss, avg_reward = self.grpo_steps(model, tokenizer, script, group_size)
            total_reward += avg_reward

            if loss is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
                updates += 1

                # if step == 0:
                #     print(f"Gradient norm BEFORE clipping: {grad_norm.item():.6f}")

                optimizer.step()

                # if step == 0:
                #     self.inspect_policy(
                #         model, tokenizer, scripts[0], "AFTER UPDATE"
                #     )

            #if (step + 1) % 5 == 0 or step == 0 or step + 1 == steps:
            loss_str = f"{loss:.3f}" if loss is not None else "N/A (skipped)"
            if (step + 1) % 5 == 0 or step == 0 or step + 1 == steps:
                holdout_reward = self.evaluate_policy(model, tokenizer, holdout, None)

                print(
                    f"Step {step + 1:4d}/{steps} | Loss = {loss_str}| Total Mean reward "
                    f"{total_reward / (step + 1):.3f} | "
                    f"Holdout Reward = {holdout_reward:.3f} | updates {updates}/{step + 1}"
                )

            else: 
                print(
                    f"Step {step + 1:4d}/{steps} | Loss = {loss_str}| Total Mean reward "
                    f"{total_reward / (step + 1):.3f} | "
                    f"Holdout Reward = --.--- | updates {updates}/{step + 1}"
                )
            
        #Final Trained save and evaluation
        save_policy(model, save_dir)
        self.evaluate_policy(model, tokenizer, scripts, save_dir)