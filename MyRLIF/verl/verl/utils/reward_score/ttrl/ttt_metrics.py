from collections import Counter
from typing import List, Dict, Tuple, Optional, Any
import re
import math
import numpy as np
import torch
try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False
try:
    from transformers import AutoTokenizer, AutoModel
    _HAS_HF = True
except Exception:
    _HAS_HF = False
try:
    import hdbscan as _hdbscan
    _HAS_HDBSCAN = True
except Exception:
    _HAS_HDBSCAN = False

from verl.utils.reward_score.ttrl.auto_extract import auto_extract
from verl.utils.reward_score.ttrl.auto_verify import auto_verify
from verl.utils.reward_score.ttrl.qwen.qwen_math_parser import extract_answer


def test_time_train_metrics(
    solutions: List[str],
    ground_truth: List[str],
    task="math", extra_info=None):
    
    assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"

    assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"
    ground_truth = ground_truth[0]

    model_answers = auto_extract(task, solutions, extra_info=extra_info)
    counter = Counter(model_answers)
    
    estimated_label, majority_count = counter.most_common(1)[0]
    
    hit_rate = 1.0 if auto_verify(task, [estimated_label], [ground_truth], extra_info=extra_info)[0][0] else 0.0
    majority_ratio = majority_count / len(solutions)
    # true_label_ratio = counter.get(ground_truth, 0) / len(solutions)

    rewards, _ = auto_verify(task, solutions, [estimated_label] * len(solutions), extra_info=extra_info)
    true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)
    
    rewards_hit_rate = 0
    for reward, true_reward in zip(rewards, true_rewards):
        if reward == true_reward:
            rewards_hit_rate += 1
    rewards_hit_rate = rewards_hit_rate / len(rewards)

    assert len(rewards) == len(solutions), f"{len(rewards)} vs {len(solutions)}"

    ttrl_metrics = {
        "label_accuracy": hit_rate,
        "reward_accuracy": rewards_hit_rate,
        "majority_ratio": majority_ratio,
        "ground_truth_ratio": sum(true_rewards) / len(true_rewards),
        "majority_voting_reward": sum(rewards) / len(rewards),
        f"pass@{len(solutions)}": 1.0 if sum(true_rewards) >= 1 else 0.0,
    }
    return rewards, ttrl_metrics

def post_test_time_train_metrics(
    solutions: List[str],
    ground_truth: List[str],
    pred_rewards: List,
    task="math", extra_info=None):
    assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"
    assert len(solutions) == len(pred_rewards), f"{len(solutions)} vs {len(pred_rewards)}"
    assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"
    ground_truth = ground_truth[0]

    # Compute true binary rewards
    true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)

    # Robust comparison for continuous rewards
    pos = [r for r, t in zip(pred_rewards, true_rewards) if t == 1]
    neg = [r for r, t in zip(pred_rewards, true_rewards) if t == 0]

    # AUC-like metric: probability a random positive has higher score than a random negative
    def _pairwise_auc(pos_list, neg_list):
        if len(pos_list) == 0 or len(neg_list) == 0:
            return 0.0
        wins = 0.0
        total = 0.0
        for p in pos_list:
            for n in neg_list:
                total += 1.0
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / total if total > 0 else 0.0

    auc_pref = _pairwise_auc(pos, neg)

    # Mean rewards by class
    mean_pos = sum(pos) / len(pos) if len(pos) > 0 else 0.0
    mean_neg = sum(neg) / len(neg) if len(neg) > 0 else 0.0

    # Normalize reward accuracy via threshold at group mean (simple proxy)
    mean_all = sum(pred_rewards) / len(pred_rewards) if len(pred_rewards) > 0 else 0.0
    bin_pred = [1 if r >= mean_all else 0 for r in pred_rewards]
    rewards_hit_rate = sum(1 if bp == tr else 0 for bp, tr in zip(bin_pred, true_rewards)) / len(bin_pred)

    post_ttrl_metrics = {
        "post_reward_accuracy": rewards_hit_rate,
        "post_reward_auc_preference": auc_pref,
        "post_reward_mean_true": mean_pos,
        "post_reward_mean_false": mean_neg,
        "post_mean_train_accuracy": sum(true_rewards) / len(true_rewards),
        f"post_pass@{len(solutions)}": 1.0 if sum(true_rewards) > 0 else 0.0,
    }
    return post_ttrl_metrics


# --------------------
# Custom step-based reverse AUC rewards
# --------------------

_STEP_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:"
    r"Step\s*\d+|"           # English: Step 1:
    r"步骤\s*\d+|"            # Chinese: 步骤1：
    r"第\s*\d+\s*步|"        # Chinese: 第1步
    r"\d+[\.\):：、])\s+"   # 1.  2)  3:  4、
)


def _normalize_step_text(text: str) -> str:
    # Lowercase, remove excessive whitespace, and strip non-essential punctuation while
    # keeping common math symbols.
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff=+\-*/^()\[\]{}<>.,:; ]+", "", text)
    return text.strip()


def _split_into_steps(response: str) -> List[str]:
    if not response or not isinstance(response, str):
        return []
    matches = list(_STEP_PATTERN.finditer(response))
    if not matches:
        return []
    steps = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(response)
        step = response[start:end].strip()
        if step:
            steps.append(step)
    return steps


def _extract_answer_step(response: str) -> str:
    """Extract final answer text, prioritizing LaTeX \boxed{...} content.

    Tries parser `extract_answer` first; falls back to regex for
    "\\boxed{...}" and "\\box{...}" if needed. Returns empty string
    when no final answer is detected.
    """
    if not response or not isinstance(response, str):
        return ""
    # Preferred: robust parser
    try:
        ans = extract_answer(response)
        if isinstance(ans, str) and ans.strip():
            return ans.strip()
    except Exception:
        pass
    # Fallback: simple regex for latex boxed content
    for pattern in [r"\\boxed\s*\{([^{}]+)\}", r"\\box\s*\{([^{}]+)\}"]:
        m = re.search(pattern, response)
        if m:
            content = m.group(1).strip()
            if content:
                return content
    return ""



_EMBED_MODEL_CACHE: Dict[str, object] = {}
_EMBED_TOKENIZER_CACHE: Dict[str, object] = {}


class TextEmbedder:
    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.backend = None
        self.model = None
        self.tokenizer = None
        if _HAS_ST:
            try:
                self.model = SentenceTransformer(model_name, device=self.device)
                self.backend = 'st'
            except Exception:
                self.model = None
        if self.model is None and _HAS_HF:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name)
                self.model = self.model.to(self.device)
                self.backend = 'hf'
            except Exception:
                self.model = None
                self.tokenizer = None
                self.backend = None

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        if len(texts) == 0:
            return np.zeros((0, 1), dtype=np.float32)
        if self.model is None:
            return None
        if self.backend == 'st':
            try:
                emb = self.model.encode(texts, normalize_embeddings=True)
                return np.asarray(emb, dtype=np.float32)
            except Exception:
                return None
        if self.backend == 'hf':
            try:
                inputs = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)
                last = outputs.last_hidden_state  # [B, T, H]
                mask = inputs['attention_mask'].unsqueeze(-1)  # [B, T, 1]
                summed = (last * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp(min=1)
                mean = summed / denom  # [B, H]
                mean_norm = torch.nn.functional.normalize(mean, p=2, dim=1)
                return mean_norm.detach().cpu().numpy().astype(np.float32)
            except Exception:
                return None
        return None


def build_embedder(model_name: str, device: Optional[str] = None) -> Optional[TextEmbedder]:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
    elif device == 'cuda' and torch.cuda.device_count() == 0:
        device = 'cpu'
    embedder = TextEmbedder(model_name=model_name, device=device)
    if embedder.model is None:
        return None
    return embedder


def _embed_texts(texts: List[str], model_name: str, device: Optional[str] = None) -> Optional[np.ndarray]:
    if len(texts) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
    elif device == 'cuda' and torch.cuda.device_count() == 0:
        device = 'cpu'
    # Prefer sentence-transformers if available
    if _HAS_ST:
        if model_name not in _EMBED_MODEL_CACHE:
            _EMBED_MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)
        model = _EMBED_MODEL_CACHE[model_name]
        # Enforce a safe maximum sequence length to avoid position embedding overflow
        try:
            if hasattr(model, "max_seq_length"):
                current_max = int(getattr(model, "max_seq_length", 512))
                # Bound to 512 as a safe default for BERT-like encoders
                model.max_seq_length = min(current_max if current_max > 0 else 512, 512)
        except Exception:
            pass
        try:
            emb = model.encode(texts, normalize_embeddings=True)
            return np.asarray(emb, dtype=np.float32)
        except Exception:
            pass  # fall through to HF transformers
    # Fallback to plain transformers
    if _HAS_HF:
        if model_name not in _EMBED_TOKENIZER_CACHE:
            _EMBED_TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name)
        if model_name not in _EMBED_MODEL_CACHE:
            _EMBED_MODEL_CACHE[model_name] = AutoModel.from_pretrained(model_name)
        tok = _EMBED_TOKENIZER_CACHE[model_name]
        mdl = _EMBED_MODEL_CACHE[model_name]
        mdl = mdl.to(device)
        # Determine and enforce a safe max_length to prevent overflow vs. model position embeddings
        try:
            max_len = int(getattr(mdl.config, "max_position_embeddings", 512))
        except Exception:
            max_len = int(getattr(tok, "model_max_length", 512)) if hasattr(tok, "model_max_length") else 512
        # Guard against sentinel or unreasonable values
        if max_len is None or max_len <= 0 or max_len > 4096 or max_len >= 100000:
            max_len = 512
        inputs = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=max_len)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = mdl(**inputs)
        last = outputs.last_hidden_state  # [B, T, H]
        mask = inputs['attention_mask'].unsqueeze(-1)  # [B, T, 1]
        summed = (last * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1)
        mean = summed / denom  # [B, H]
        # L2 normalize
        mean_norm = torch.nn.functional.normalize(mean, p=2, dim=1)
        return mean_norm.detach().cpu().numpy().astype(np.float32)
    return None


# def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
#     if a.ndim == 1:
#         a = a[None, :]
#     if b.ndim == 1:
#         b = b[None, :]
#     num = float(np.dot(a, b.T))
#     den = float(np.linalg.norm(a) * np.linalg.norm(b))
#     if den == 0:
#         return 0.0
#     return num / den


# def _cluster_steps_embeddings(
#     all_steps: List[str],
#     model_name: str,
#     device: Optional[str],
#     sim_threshold: float,
#     embedder: Optional[TextEmbedder] = None,
#     return_sims: bool = False,
# ) -> Tuple[List[str], List[int], List[int]]:
#     reps: List[str] = []
#     counts: List[int] = []
#     assignments: List[int] = []
#     centroids: List[np.ndarray] = []
#     texts = [_normalize_step_text(s) for s in all_steps]
#     emb: Optional[np.ndarray] = None
#     if embedder is not None:
#         emb = embedder.encode(texts)
#     if emb is None:
#         emb = _embed_texts(texts, model_name=model_name, device=device)
#     if emb is None:
#         raise ValueError("emb返回为nan")

#     sims: List[float] = []
#     for i, vec in enumerate(emb):
#         t = texts[i]
#         if not t:
#             reps.append(t)
#             counts.append(1)
#             assignments.append(len(reps) - 1)
#             centroids.append(vec)
#             if return_sims:
#                 sims.append(1.0)
#             continue
#         found = False
#         for idx, c in enumerate(centroids):
#             if reps[idx] == "":
#                 continue
#             sim = _cosine_sim(vec, c)
#             if sim >= sim_threshold:
#                 # update centroid as running mean
#                 new_count = counts[idx] + 1
#                 centroids[idx] = (c * counts[idx] + vec) / new_count
#                 counts[idx] = new_count
#                 assignments.append(idx)
#                 if return_sims:
#                     sims.append(float(sim))
#                 found = True
#                 break
#         if not found:
#             reps.append(t)
#             counts.append(1)
#             assignments.append(len(reps) - 1)
#             centroids.append(vec)
#             if return_sims:
#                 sims.append(1.0)
#     if return_sims:
#         # type: ignore
#         return reps, counts, assignments, sims
#     return reps, counts, assignments




def _step_probabilities_hdbscan(
    texts: List[str],
    model_name: str,
    device: Optional[str],
    embedder: Optional[TextEmbedder] = None,
):
    emb: Optional[np.ndarray] = None

    if embedder is not None:

        emb = embedder.encode(texts)

    if emb is None:

        emb = _embed_texts(texts, model_name=model_name, device=device)

    if emb is None or not _HAS_HDBSCAN:
        return None, 0, None, None

    min_cluster_size = max(int(len(texts)*0.01),2) #max(2, int(max(2, int(math.sqrt(len(texts))))))

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / (norms + 1e-12)

    clusterer = _hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")

    clusterer.fit(emb)
    labels = clusterer.labels_
    
    # 1. 识别噪声和有效样本
    valid_labels = labels[labels >= 0]
    total_valid = len(valid_labels) # 分母：有效（非噪声）样本总数
    
    if total_valid == 0:
        # 没有形成任何有效簇，所有点都是噪声
        return np.full(len(texts), 1e-12, dtype=np.float32), 0, labels, {}
    
    # 2. 计算每个有效簇的大小 (频率)
    unique_labels, counts = np.unique(valid_labels, return_counts=True)
    cluster_map = dict(zip(unique_labels, counts / total_valid)) # P(Cluster) = Cluster_Size / Total_Valid
    
    # 3. 构建最终的概率数组 (共识频率)
    final_probs = np.zeros(len(texts), dtype=np.float32)
    
    for i, label in enumerate(labels):
        if label >= 0:
            # 属于有效簇：概率 = 该簇的共识频率
            final_probs[i] = cluster_map[label]
        else:
            # 属于噪声 (-1)：概率为极小值 (惩罚)
            final_probs[i] = 1e-12 
    
    cluster_count = len(unique_labels)
    cluster_map = dict(zip(unique_labels, counts / total_valid))
    return final_probs, cluster_count, labels, cluster_map

def separated_rewards_for_group(
    solutions: List[str],
    alpha: float = 0.5,
    penalty_reward: float = -1,
    sim_threshold: float = 0.8,
    cluster_backend: str = "hdbscan",
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    embed_device: Optional[str] = None,
    embedder: Optional[TextEmbedder] = None,
    log_path: Optional[str] = None,
    log_group_id: Optional[str] = None,
    task: str = "math",
    extra_info: Any = None,
):
    # --- 1. Answer Part (TTRL Logic) ---
    # 使用 TTRL 的逻辑提取答案并计算共识奖励
    model_answers = auto_extract(task, solutions, extra_info=extra_info)
    counter = Counter(model_answers)
    if counter:
        estimated_label, majority_count = counter.most_common(1)[0]
        # 基于共识计算 binary rewards
        r_ans_list, _ = auto_verify(task, solutions, [estimated_label] * len(solutions), extra_info=extra_info)
    else:
        r_ans_list = [0.0] * len(solutions)

    # --- 2. Step Part (HDBSCAN Clustering) ---
    steps_per_output: List[List[str]] = []
    # 注意：不再提取 answer step 并合并到 steps 中，仅保留推理步骤用于聚类
    for s in solutions:
        s = s or ""
        steps = _split_into_steps(s)
        steps_per_output.append(steps)
        
    all_steps: List[str] = []
    for steps in steps_per_output:
        all_steps.extend(steps)
        
    # 如果没有推理步骤，处理特殊情况
    if len(all_steps) == 0:
        rewards = []
        r_steps_list = []
        invalid = 0
        for i, s in enumerate(solutions):
            if not s:
                rewards.append(penalty_reward)
                invalid += 1
                r_steps_list.append(0.0)
            else:
                # 只有答案没有步骤的情况
                rewards.append(alpha * r_ans_list[i])
                r_steps_list.append(0.0)
                
        metrics = {
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "invalid_ratio": invalid / float(len(solutions)) if solutions else 0.0,
            "cluster_count": 0.0,
            "mean_r_answer": sum(r_ans_list) / float(len(r_ans_list)) if r_ans_list else 0.0,
            "mean_r_steps": 0.0,
        }
        return rewards, metrics

    texts = [_normalize_step_text(s) for s in all_steps]
    step_probs: Optional[np.ndarray] = None
    cluster_count = 0
    labels: Optional[Any] = None
    cluster_map: Optional[Dict[int, float]] = None
    sims: Optional[List[float]] = None

    if cluster_backend == "hdbscan":
        step_probs, cluster_count, labels, cluster_map = _step_probabilities_hdbscan(texts, embedding_model_name, embed_device, embedder)
    
    if step_probs is None:
        raise ValueError("step_probs为空")
        
    global_steps_offsets = []
    offset = 0
    for steps in steps_per_output:
        global_steps_offsets.append(offset)
        offset += len(steps)
        
    rewards: List[float] = []
    # r_ans_list 已经计算好
    r_steps_list: List[float] = []
    invalid = 0
    
    for i, steps in enumerate(steps_per_output):
        n = len(steps)
        r_ans = r_ans_list[i]
        
        if n == 0:
            if not solutions[i]:
                rewards.append(penalty_reward)
                r_steps_list.append(0.0)
                invalid += 1
            else:
                r_steps_list.append(0.0)
                rewards.append(alpha * r_ans)
            continue
            
        start = global_steps_offsets[i]
        # 数值稳定参数（训练友好）：
        eps = 1e-12
        eps_prob = 1e-6
        eps_denom = 1e-12
        GAMMA = 1.5 
        
        # 仅计算 Steps 的奖励
        current_probs = step_probs[start : start + n]
        indices = np.arange(n, dtype=np.float32)
        progress = indices / max(n - 1, 1)
        weights = np.exp(GAMMA * progress)
        log_probs = np.log(np.maximum(current_probs, 1e-9))
        sum_weighted_log_p = np.dot(weights, log_probs)
        sum_weights = np.sum(weights)
        
        r_steps = float(np.exp(sum_weighted_log_p / sum_weights))
        
        reward = alpha * r_ans + (1.0 - alpha) * r_steps
        rewards.append(reward)
        r_steps_list.append(r_steps)
        
    if rewards:
        mean_reward = float(sum(rewards)) / float(len(rewards))
    else:
        mean_reward = 0.0
        
    metrics = {
        "mean_reward": mean_reward,
        "invalid_ratio": invalid / float(len(solutions)) if solutions else 0.0,
        "cluster_count": float(cluster_count),
        "mean_r_answer": float(sum(r_ans_list) / float(len(r_ans_list))) if r_ans_list else 0.0,
        "mean_r_steps": float(sum(r_steps_list) / float(len(r_steps_list))) if r_steps_list else 0.0,
    }

    # 实时日志：保存聚类分配、相似度和奖励分解（封装函数调用，避免冗余）
    if log_path:
        _append_ttrl_log(
            log_path=log_path,
            log_group_id=log_group_id,
            cluster_backend=cluster_backend,
            sim_threshold=sim_threshold,
            cluster_count=float(cluster_count),
            solutions=solutions,
            steps_per_output=steps_per_output,
            texts=texts,
            step_probs=step_probs,
            labels=labels,
            cluster_map=cluster_map,
            #sims=sims,
            r_ans_list=r_ans_list,
            r_steps_list=r_steps_list,
            rewards=rewards,
            answer_present=answer_present,
        )
    return rewards, metrics


def _append_ttrl_log(
    log_path: str,
    log_group_id: Optional[str],
    cluster_backend: str,
    sim_threshold: float,
    cluster_count: float,
    solutions: List[str],
    steps_per_output: List[List[str]],
    texts: List[str],
    step_probs: np.ndarray,
    labels: Optional[Any],
    cluster_map: Optional[Dict[int, float]],
    r_ans_list: List[float],
    r_steps_list: List[float],
    rewards: List[float],
    answer_present: List[bool],
) -> None:
    """将当前组的聚类细节与奖励分解以 JSONL 形式追加写入日志文件。

    当提供 `log_group_id` 时，日志将分别追加到以该 group id 命名的子文件中，
    文件名格式为：`<basename>__<group_id>.jsonl`，位于 `log_path` 的同级目录。
    若未提供 `log_group_id`，则追加到原始的 `log_path` 文件。
    """
    try:
        import json, os, time
        parent = os.path.dirname(log_path) or "."
        os.makedirs(parent, exist_ok=True)

        # 基于 group_id 的子文件路径（例如：logs/ttrl__train-0001.jsonl）
        group_log_path = log_path
        if log_group_id:
            import re
            safe_gid = re.sub(r"[^A-Za-z0-9._-]", "_", str(log_group_id))
            base, ext = os.path.splitext(os.path.basename(log_path))
            if not ext:
                ext = ".jsonl"
            group_log_path = os.path.join(parent, f"{base}__{safe_gid}{ext}")
        step_details: List[Dict[str, Any]] = []
        offset_list = []
        off = 0
        for steps in steps_per_output:
            offset_list.append(off)
            off += len(steps)
        for sol_idx, steps in enumerate(steps_per_output):
            start = offset_list[sol_idx]
            for j, raw in enumerate(steps):
                global_idx = start + j
                norm_txt = texts[global_idx] if global_idx < len(texts) else ""
                detail: Dict[str, Any] = {
                    "solution_index": sol_idx,
                    "step_index": j,
                    "global_index": global_idx,
                    "raw_text": raw,
                    "normalized_text": norm_txt,
                    "cluster_backend": cluster_backend,
                }
                if cluster_backend == "hdbscan":
                    if labels is not None and isinstance(labels, np.ndarray):
                        lbl = int(labels[global_idx]) if global_idx < len(labels) else -1
                    else:
                        lbl = -1
                    detail["cluster_label"] = lbl
                    if cluster_map is not None and lbl in cluster_map:
                        detail["consensus_prob"] = float(cluster_map[lbl])
                    else:
                        detail["consensus_prob"] = float(step_probs[global_idx]) if global_idx < len(step_probs) else 0.0
                else:
                    pass
                try:
                    detail["log_prob"] = float(math.log(max(detail.get("consensus_prob", 0.0), 1e-12)))
                except Exception:
                    detail["log_prob"] = None
                detail["is_answer_step"] = bool(answer_present[sol_idx] and j == 0)
                step_details.append(detail)
        record = {
            "ts": time.time(),
            "group_id": log_group_id,
            "backend": cluster_backend,
            "sim_threshold": sim_threshold,
            "cluster_count": float(cluster_count),
            "solutions_count": len(solutions),
            "per_solution": [
                {
                    "index": i,
                    "r_answer": float(r_ans_list[i]) if i < len(r_ans_list) else None,
                    "r_steps": float(r_steps_list[i]) if i < len(r_steps_list) else None,
                    "reward": float(rewards[i]) if i < len(rewards) else None,
                }
                for i in range(len(solutions))
            ],
            "steps": step_details,
        }
        with open(group_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass