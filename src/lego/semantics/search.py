#!/usr/bin/env python3
"""
场景图构建与搜索模块

功能: 
1. 基于cluster外包球构建场景图(邻接矩阵)
2. 使用LLM解析查询为搜索链
3. 在场景图中执行链式搜索
"""

import json
import os
import re
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from dotenv import load_dotenv
from pathlib import Path
from typing import Dict, List, Tuple, Literal
from dataclasses import dataclass, field

from lego.levels import labels_at_scene_level
from lego.scene_graph.relation_graph import RelationGraph


# ============================================================================
# 外包球计算
# ============================================================================

def find_minimum_bounding_sphere_ritter(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    使用Ritter算法计算近似最小外接球 (O(n)时间复杂度)
    
    Args:
        points: 点云数据 [N, 3]
        
    Returns:
        (球心坐标, 半径)
    """
    if len(points) == 0:
        return np.zeros(3), 0.0
    
    if len(points) == 1:
        return points[0].copy(), 0.0
    
    # 步骤1: 选择初始点p1
    p1 = points[0]
    
    # 步骤2: 找到离p1最远的点p2
    distances_from_p1 = np.linalg.norm(points - p1, axis=1)
    p2_idx = np.argmax(distances_from_p1)
    p2 = points[p2_idx]
    
    # 初始球心和半径
    center = (p1 + p2) / 2
    radius = np.linalg.norm(p1 - p2) / 2
    
    # 步骤3: 逐步扩展球体
    for p in points:
        dist_to_center = np.linalg.norm(p - center)
        
        if dist_to_center > radius + 1e-10:
            direction = p - center
            distance_excess = dist_to_center - radius
            new_radius = (radius + dist_to_center) / 2
            center = center + (distance_excess / (2 * dist_to_center)) * direction
            radius = new_radius
    
    return center, radius


# ============================================================================
# 场景图构建
# ============================================================================

@dataclass
class ClusterInfo:
    """Cluster信息"""
    cluster_id: int
    scene_level: int
    center: np.ndarray
    radius: float
    gs_indices: np.ndarray  # GS索引


def compute_cluster_bounding_spheres(
    means: np.ndarray,  # [N, 3] GS位置
    label_matrix: np.ndarray,  # [N, num_levels]
    cluster_ids: List[int],
    cluster_to_scene_level: Dict[int, int],
) -> Dict[int, ClusterInfo]:
    """
    计算所有cluster的外包球
    
    Returns:
        {cluster_id: ClusterInfo}
    """
    cluster_infos = {}
    
    for cluster_id in cluster_ids:
        scene_level = cluster_to_scene_level.get(cluster_id, 0)
        if scene_level < 1 or scene_level > label_matrix.shape[1]:
            continue
        
        # 获取该cluster的GS索引
        gs_mask = labels_at_scene_level(label_matrix, scene_level) == cluster_id
        gs_indices = np.where(gs_mask)[0]
        
        if len(gs_indices) == 0:
            continue
        
        # 计算外包球
        cluster_points = means[gs_indices]
        center, radius = find_minimum_bounding_sphere_ritter(cluster_points)
        
        cluster_infos[cluster_id] = ClusterInfo(
            cluster_id=cluster_id,
            scene_level=scene_level,
            center=center,
            radius=radius,
            gs_indices=gs_indices,
        )
    
    return cluster_infos


def build_scene_graph(
    cluster_infos: Dict[int, ClusterInfo],
    distance_threshold: float = 0.2,
) -> Tuple[np.ndarray, List[int]]:
    """
    构建场景图邻接矩阵
    
    两个cluster连通条件: 
    1. 外包球相交 (distance < r1 + r2)
    2. 或者中心距离 < distance_threshold
    
    Args:
        cluster_infos: cluster信息字典
        distance_threshold: 中心距离阈值
        
    Returns:
        adjacency_matrix: [M, M] bool 邻接矩阵
        cluster_id_list: 索引到cluster_id的映射
    """
    cluster_id_list = sorted(cluster_infos.keys())
    n = len(cluster_id_list)
    
    if n == 0:
        return np.zeros((0, 0), dtype=bool), []
    
    # 预提取中心和半径
    centers = np.array([cluster_infos[cid].center for cid in cluster_id_list])  # [M, 3]
    radii = np.array([cluster_infos[cid].radius for cid in cluster_id_list])    # [M]
    
    # 计算所有对之间的距离矩阵
    # 使用broadcasting: [M, 1, 3] - [1, M, 3] -> [M, M, 3] -> [M, M]
    diff = centers[:, None, :] - centers[None, :, :]
    distances = np.linalg.norm(diff, axis=2)  # [M, M]
    
    # 计算半径之和矩阵
    radius_sum = radii[:, None] + radii[None, :]  # [M, M]
    
    # 连通条件: 外包球相交 或 中心距离小于阈值
    adjacency_matrix = (distances < radius_sum) | (distances < distance_threshold)
    
    # 对角线设为False(自己不与自己相连)
    np.fill_diagonal(adjacency_matrix, False)
    
    print(f"[SceneGraph] Built adjacency matrix: {n} nodes, {adjacency_matrix.sum()//2} edges")
    
    return adjacency_matrix, cluster_id_list


# ============================================================================
# LLM 查询解析
# ============================================================================

def load_llm_config(config_path: str = None) -> Dict:
    """Load public LLM settings and credentials from the environment."""
    config = {
        "model": "openai/gpt-5.6-luna",
        "base_url": "https://openrouter.ai/api/v1",
        "temperature": 0.0,
    }
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "llm_config.yaml")

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as file:
            config.update(yaml.safe_load(file) or {})

    # API credentials are intentionally never loaded from committed YAML.
    repo_env = Path(__file__).resolve().parents[3] / ".env"
    load_dotenv(repo_env, override=False)
    config.pop("api_key", None)
    config["api_key"] = os.environ.get("LLM_API_KEY", "")
    return config


def parse_query_chain(
    query: str,
    llm_config: Dict,
) -> List[str]:
    """
    使用LLM将自然语言查询解析为搜索链
    
    Examples:
        "find me the bottle on the wooden table" -> ["wooden table", "bottle"]
        "locate the person wearing dark blue jeans in the photo on the wall" 
            -> ["wall", "photo", "person wearing dark blue jeans"]
    
    Args:
        query: 用户输入的查询
        llm_config: LLM配置
        
    Returns:
        搜索链列表 (从粗到细)
    """
    try:
        from openai import OpenAI
    except ImportError:
        return [query]
    
    api_key = llm_config.get("api_key", "")
    if not api_key:
        return [query]
    
    client = OpenAI(
        base_url=llm_config.get("base_url", "https://openrouter.ai/api/v1"),
        api_key=api_key,
    )
    
    # 简化的 prompt
    prompt = f"""Parse this query into a search chain (coarse to fine). Output ONLY a JSON array.

Examples:
- "find me the bottle on the wooden table" -> ["wooden table", "bottle"]
- "locate the person wearing dark blue jeans in the photo on the wall" -> ["wall", "photo", "person wearing dark blue jeans"]
- "show me the red book on the shelf in the living room" -> ["living room", "shelf", "red book"]
- "find the keyboard on the desk" -> ["desk", "keyboard"]
- "where is the plant" -> ["plant"]

Query: "{query}"
Output:"""
    
    try:
        # 构建extra_body(仅在配置了reasoning_effort时添加)
        extra_body = {}
        if llm_config.get("reasoning_effort"):
            extra_body["reasoning"] = {"effort": llm_config["reasoning_effort"]}
        
        response = client.chat.completions.create(
            model=llm_config.get("model", "openai/gpt-5.6-luna"),
            messages=[{"role": "user", "content": prompt}],
            temperature=llm_config.get("temperature", 0.1),
            max_tokens=llm_config.get("max_tokens", 1024),
            extra_body=extra_body if extra_body else None,
        )
        
        result_text = response.choices[0].message.content
        
        if result_text is None:
            return [query]
        
        result_text = result_text.strip()
        
        # 解析JSON数组
        import json
        import re
        
        # 清理可能的markdown代码块
        if "```" in result_text:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)```', result_text)
            if match:
                result_text = match.group(1).strip()
        
        # 尝试直接提取JSON数组
        array_match = re.search(r'\[.*\]', result_text, re.DOTALL)
        if array_match:
            result_text = array_match.group(0)
        
        if not result_text:
            return [query]
        
        search_chain = json.loads(result_text)
        
        if isinstance(search_chain, list) and len(search_chain) > 0:
            print(f"[LLM] '{query}' -> {search_chain}")
            return search_chain
        else:
            return [query]
            
    except Exception as e:
        print(f"[LLM] Error: {e}")
        return [query]


QueryRelation = Literal["intra_object", "spatial"]
QUERY_PLAN_SCHEMA_VERSION = 1
QUERY_PLAN_PROMPT_VERSION = 3


@dataclass(frozen=True)
class QueryStep:
    term: str
    relation: QueryRelation | None = None
    predicate: str | None = None

    def to_dict(self) -> dict:
        payload = {"term": self.term}
        if self.relation is not None:
            payload["relation"] = self.relation
        if self.predicate:
            payload["predicate"] = self.predicate
        return payload


@dataclass(frozen=True)
class QueryPlan:
    query: str
    steps: tuple[QueryStep, ...]
    schema_version: int = QUERY_PLAN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != QUERY_PLAN_SCHEMA_VERSION:
            raise ValueError(f"unsupported query plan schema {self.schema_version}")
        if not self.steps:
            raise ValueError("query plan must contain at least one step")
        for index, step in enumerate(self.steps):
            if not step.term.strip():
                raise ValueError("query plan terms must be non-empty")
            if index == 0 and step.relation is not None:
                raise ValueError("the first query step cannot have an incoming relation")
            if index > 0 and step.relation not in ("intra_object", "spatial"):
                raise ValueError(f"invalid query relation: {step.relation}")

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "query": self.query,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, payload: dict, query: str | None = None) -> "QueryPlan":
        steps = tuple(
            QueryStep(
                term=str(step["term"]).strip(),
                relation=step.get("relation"),
                predicate=(str(step["predicate"]).strip() if step.get("predicate") else None),
            )
            for step in payload["steps"]
        )
        return cls(
            query=str(query if query is not None else payload.get("query", "")),
            steps=steps,
            schema_version=int(payload.get("schema_version", QUERY_PLAN_SCHEMA_VERSION)),
        )


def _direct_query_plan(query: str) -> QueryPlan:
    return QueryPlan(query=query, steps=(QueryStep(term=query),))


def _query_plan_prompt(query: str) -> str:
    return f"""Convert the user request into an anchor-to-target 3D scene search plan.
Output ONLY one JSON object with a `steps` array. The final step must be the object or part the
user wants returned.

Each step contains `term`. Every step after the first also contains:
- `relation`: `intra_object` for a part, material region, label, or subcomponent of the previous
  object; `spatial` for a separate item near, on, under, inside, attached to, or otherwise located
  relative to the previous item.
- `predicate`: preserve the short spatial or part relation, such as `part_of`, `near`, `on`,
  `inside`, or `hanging_from`.

Never collapse a part query into one compound term. Possessives (`object's part`), `part of object`,
and `part for object` must keep the whole object as an anchor followed by an `intra_object` step,
even when the compound phrase is a natural CLIP query.

Preserve every discriminative modifier in a term, including color, material, state, and object
identity. Never shorten `spilled coffee` to `coffee`, `white cup` to `cup`, or `pink ear` to `ear`.

Examples:
- "find me the handle of the white cup"
  -> {{"steps":[{{"term":"white cup"}},{{"relation":"intra_object","predicate":"part_of","term":"handle"}}]}}
- "find the ball next to the table leg"
  -> {{"steps":[{{"term":"table"}},{{"relation":"intra_object","predicate":"part_of","term":"leg"}},{{"relation":"spatial","predicate":"near","term":"ball"}}]}}
- "find the handle of the kettle next to the toaster"
  -> {{"steps":[{{"term":"toaster"}},{{"relation":"spatial","predicate":"near","term":"kettle"}},{{"relation":"intra_object","predicate":"part_of","term":"handle"}}]}}
- "segment the spoon in the coffee cup"
  -> {{"steps":[{{"term":"coffee cup"}},{{"relation":"spatial","predicate":"inside","term":"spoon"}}]}}
- "find the transparent area on the chocolate cookie bag"
  -> {{"steps":[{{"term":"chocolate cookie bag"}},{{"relation":"intra_object","predicate":"part_of","term":"transparent area"}}]}}
- "find the coffee spilled on the table"
  -> {{"steps":[{{"term":"table"}},{{"relation":"spatial","predicate":"on","term":"spilled coffee"}}]}}
- "segment the sheep's head"
  -> {{"steps":[{{"term":"sheep"}},{{"relation":"intra_object","predicate":"part_of","term":"head"}}]}}
- "find the black sealing sticker for chocolate cookies"
  -> {{"steps":[{{"term":"chocolate cookies"}},{{"relation":"intra_object","predicate":"part_of","term":"black sealing sticker"}}]}}
- "where is the plant"
  -> {{"steps":[{{"term":"plant"}}]}}

Query: {json.dumps(query)}
"""


def parse_query_plan(
    query: str,
    llm_config: Dict,
    *,
    allow_fallback: bool = False,
) -> QueryPlan:
    """Parse a natural-language request into typed object-relation steps."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        if allow_fallback:
            print("[QueryPlan] OpenAI-compatible SDK unavailable; using direct query")
            return _direct_query_plan(query)
        raise RuntimeError("typed scene-graph search requires the `openai` package") from exc

    api_key = llm_config.get("api_key", "")
    if not api_key:
        if allow_fallback:
            print("[QueryPlan] LLM_API_KEY is unset; using direct query")
            return _direct_query_plan(query)
        raise RuntimeError("typed scene-graph search requires LLM_API_KEY")

    client = OpenAI(
        base_url=llm_config.get("base_url", "https://openrouter.ai/api/v1"),
        api_key=api_key,
    )
    extra_body = {}
    if llm_config.get("reasoning_effort"):
        extra_body["reasoning"] = {"effort": llm_config["reasoning_effort"]}

    try:
        response = client.chat.completions.create(
            model=llm_config.get("model", "openai/gpt-5.6-luna"),
            messages=[{"role": "user", "content": _query_plan_prompt(query)}],
            temperature=llm_config.get("temperature", 0.0),
            max_tokens=llm_config.get("max_tokens", 1024),
            response_format={"type": "json_object"},
            extra_body=extra_body if extra_body else None,
        )
        result_text = response.choices[0].message.content
        if not result_text:
            raise ValueError("LLM returned an empty query plan")
        if "```" in result_text:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", result_text)
            if match:
                result_text = match.group(1).strip()
        object_match = re.search(r"\{[\s\S]*\}", result_text)
        if object_match:
            result_text = object_match.group(0)
        payload = json.loads(result_text)
        plan = QueryPlan.from_dict(payload, query=query)
        print(
            f"[QueryPlan] {query!r} -> "
            + " -> ".join(
                (
                    step.term
                    if step.relation is None
                    else f"{step.relation}:{step.term}"
                )
                for step in plan.steps
            )
        )
        return plan
    except Exception as exc:
        if allow_fallback:
            print(f"[QueryPlan] Parse failed ({exc}); using direct query")
            return _direct_query_plan(query)
        raise RuntimeError(f"failed to parse typed query plan for {query!r}: {exc}") from exc


def load_query_plan_cache(
    path: str | Path,
    *,
    expected_model: str | None = None,
) -> dict[str, QueryPlan]:
    path = Path(path)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != QUERY_PLAN_SCHEMA_VERSION:
        raise ValueError(f"unsupported query plan cache schema in {path}")
    if int(payload.get("prompt_version", -1)) != QUERY_PLAN_PROMPT_VERSION:
        raise ValueError(f"query plan prompt version mismatch in {path}")
    if expected_model is not None and payload.get("model") != expected_model:
        raise ValueError(
            f"query plan cache model {payload.get('model')!r} does not match "
            f"{expected_model!r}"
        )
    return {
        query: QueryPlan.from_dict(plan, query=query)
        for query, plan in payload.get("plans", {}).items()
    }


def save_query_plan_cache(
    path: str | Path,
    plans: dict[str, QueryPlan],
    *,
    model: str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": QUERY_PLAN_SCHEMA_VERSION,
        "prompt_version": QUERY_PLAN_PROMPT_VERSION,
        "model": model,
        "plans": {query: plan.to_dict() for query, plan in sorted(plans.items())},
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


# ============================================================================
# 场景图搜索
# ============================================================================

@dataclass
class SearchChainResult:
    """搜索链结果"""
    chain: List[Tuple[int, float]]  # [(cluster_id, score), ...]
    total_score: float
    final_cluster_id: int
    relations: List[str] = field(default_factory=list)
    relation_scores: List[float] = field(default_factory=list)


def compute_text_similarity(
    text_features: torch.Tensor,  # [1, D]
    cluster_features: torch.Tensor,  # [M, D]
    cluster_indices: List[int],  # cluster_id列表
) -> Dict[int, float]:
    """
    计算文本与cluster特征的相似度
    
    Returns:
        {cluster_id: similarity_score}
    """
    # 归一化
    cluster_features_norm = F.normalize(cluster_features.float(), p=2, dim=-1)
    text_features_norm = F.normalize(text_features.float(), p=2, dim=-1)
    
    # 计算余弦相似度
    similarities = (cluster_features_norm @ text_features_norm.T).squeeze()  # [M]
    
    return {cid: similarities[i].item() for i, cid in enumerate(cluster_indices)}


def search_scene_graph(
    search_chain: List[str],
    adjacency_matrix: np.ndarray,
    cluster_id_list: List[int],
    cluster_features: torch.Tensor,  # [N_clusters, D]
    cluster_ids: List[int],  # cluster_features对应的cluster_id
    encode_text_fn,  # 文本编码函数
    top_k: int = 50,
    device: str = "cuda",
) -> List[SearchChainResult]:
    """
    在场景图中执行链式搜索
    
    Args:
        search_chain: 搜索链 ["wooden table", "bottle"]
        adjacency_matrix: [M, M] 邻接矩阵
        cluster_id_list: 邻接矩阵索引到cluster_id的映射
        cluster_features: 所有cluster的特征
        cluster_ids: cluster_features对应的cluster_id
        encode_text_fn: 文本编码函数 (text) -> [1, D] tensor
        top_k: 每轮保留的top-k结果
        device: 设备
        
    Returns:
        排序后的搜索链结果列表
    """
    if len(search_chain) == 0:
        return []
    
    # 构建cluster_id到索引的映射
    cluster_id_to_feat_idx = {cid: idx for idx, cid in enumerate(cluster_ids)}
    cluster_id_to_adj_idx = {cid: idx for idx, cid in enumerate(cluster_id_list)}
    adj_idx_to_cluster_id = {idx: cid for idx, cid in enumerate(cluster_id_list)}
    
    # 当前活跃的搜索链: List[SearchChainResult]
    active_chains: List[SearchChainResult] = []
    
    for round_idx, query_term in enumerate(search_chain):
        print(f"[Search] Round {round_idx+1}: querying '{query_term}'")
        
        # 编码文本
        text_features = encode_text_fn(query_term)  # [1, D]
        
        if round_idx == 0:
            # 第一轮: 全局搜索所有cluster
            valid_cluster_ids = [cid for cid in cluster_id_list if cid in cluster_id_to_feat_idx]
            if len(valid_cluster_ids) == 0:
                print("[Search] No valid clusters found")
                return []
            
            valid_feat_indices = [cluster_id_to_feat_idx[cid] for cid in valid_cluster_ids]
            valid_features = cluster_features[valid_feat_indices]  # [K, D]
            
            # 计算相似度
            similarities = compute_text_similarity(text_features, valid_features, valid_cluster_ids)
            
            # 选择top-k
            sorted_clusters = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            # 初始化搜索链
            active_chains = [
                SearchChainResult(
                    chain=[(cid, score)],
                    total_score=score,
                    final_cluster_id=cid,
                )
                for cid, score in sorted_clusters
            ]
            
            print(f"[Search] Round 1: {len(active_chains)} chains, top score: {sorted_clusters[0][1]:.4f}")
            
        else:
            # 后续轮: 在连通节点中搜索
            # 用于去重: final_cluster_id -> best chain
            best_chains_by_target: Dict[int, SearchChainResult] = {}
            
            for chain in active_chains:
                last_cluster_id = chain.final_cluster_id
                
                # 获取连通的cluster
                if last_cluster_id not in cluster_id_to_adj_idx:
                    continue
                    
                adj_idx = cluster_id_to_adj_idx[last_cluster_id]
                connected_mask = adjacency_matrix[adj_idx]
                connected_adj_indices = np.where(connected_mask)[0]
                
                if len(connected_adj_indices) == 0:
                    continue
                
                # 获取连通的cluster_ids
                connected_cluster_ids = [adj_idx_to_cluster_id[i] for i in connected_adj_indices]
                connected_cluster_ids = [cid for cid in connected_cluster_ids if cid in cluster_id_to_feat_idx]
                
                if len(connected_cluster_ids) == 0:
                    continue
                
                # 计算相似度
                connected_feat_indices = [cluster_id_to_feat_idx[cid] for cid in connected_cluster_ids]
                connected_features = cluster_features[connected_feat_indices]
                
                similarities = compute_text_similarity(text_features, connected_features, connected_cluster_ids)
                
                # 扩展搜索链
                for next_cid, next_score in similarities.items():
                    new_chain = SearchChainResult(
                        chain=chain.chain + [(next_cid, next_score)],
                        total_score=chain.total_score + next_score,
                        final_cluster_id=next_cid,
                    )
                    
                    # 去重: 同一目标只保留总分最高的链
                    if next_cid in best_chains_by_target:
                        if new_chain.total_score > best_chains_by_target[next_cid].total_score:
                            best_chains_by_target[next_cid] = new_chain
                    else:
                        best_chains_by_target[next_cid] = new_chain
            
            # 合并并排序
            all_new_chains = list(best_chains_by_target.values())
            all_new_chains.sort(key=lambda x: x.total_score, reverse=True)
            active_chains = all_new_chains[:top_k]
            
            if len(active_chains) > 0:
                print(f"[Search] Round {round_idx+1}: {len(active_chains)} chains, top score: {active_chains[0].total_score:.4f}")
            else:
                print(f"[Search] Round {round_idx+1}: no chains found")
                break
    
    # 返回最终结果(top 10)
    return active_chains[:10]


def _normalize_similarity_scores(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=np.float32)
    minimum = float(values.min())
    maximum = float(values.max())
    scale = maximum - minimum
    if scale <= np.finfo(np.float32).eps:
        return {cluster_id: 0.0 for cluster_id in scores}
    return {
        cluster_id: (float(score) - minimum) / scale
        for cluster_id, score in scores.items()
    }


def _is_descendant(
    candidate_id: int,
    ancestor_id: int,
    parent_by_node: dict[int, int],
) -> bool:
    current = int(candidate_id)
    ancestor_id = int(ancestor_id)
    while current in parent_by_node and parent_by_node[current] != 0:
        current = parent_by_node[current]
        if current == ancestor_id:
            return True
    return False


def _score_typed_chain(
    semantic_scores: list[float],
    relation_scores: list[float],
    anchor_weight: float,
    relation_weight: float,
) -> float:
    target_score = semantic_scores[-1]
    anchor_score = float(np.mean(semantic_scores[:-1])) if len(semantic_scores) > 1 else 0.0
    relation_score = float(np.mean(relation_scores)) if relation_scores else 0.0
    return target_score + anchor_weight * anchor_score + relation_weight * relation_score


def search_typed_scene_graph(
    query_plan: QueryPlan,
    relation_graph: RelationGraph,
    cluster_features: torch.Tensor,
    cluster_ids: List[int],
    encode_text_fn,
    *,
    top_k: int = 50,
    result_k: int = 10,
    seed_object_k: int = 12,
    seed_nodes_per_object: int = 3,
    anchor_weight: float = 0.35,
    relation_weight: float = 0.15,
    similarity_score_mode: str = "relation_adaptive",
) -> List[SearchChainResult]:
    """Execute relation-aware beam search over a typed LEGO scene graph."""
    if not query_plan.steps:
        return []
    if similarity_score_mode not in {"relation_adaptive", "minmax", "raw"}:
        raise ValueError(
            "similarity_score_mode must be 'relation_adaptive', 'minmax', or 'raw', "
            f"got {similarity_score_mode!r}"
        )
    has_spatial_step = any(step.relation == "spatial" for step in query_plan.steps[1:])
    effective_score_mode = (
        "raw"
        if similarity_score_mode == "relation_adaptive" and has_spatial_step
        else "minmax"
        if similarity_score_mode == "relation_adaptive"
        else similarity_score_mode
    )
    effective_anchor_weight = (
        1.0
        if similarity_score_mode == "relation_adaptive" and has_spatial_step
        else anchor_weight
    )
    effective_relation_weight = (
        0.0
        if similarity_score_mode == "relation_adaptive" and has_spatial_step
        else relation_weight
    )
    node_ids = [int(value) for value in relation_graph.node_ids]
    graph_node_set = set(node_ids)
    cluster_id_to_feature = {int(cluster_id): index for index, cluster_id in enumerate(cluster_ids)}
    valid_node_ids = [node_id for node_id in node_ids if node_id in cluster_id_to_feature]
    if not valid_node_ids:
        return []

    feature_indices = [cluster_id_to_feature[node_id] for node_id in valid_node_ids]
    valid_features = cluster_features[feature_indices]
    node_to_object = relation_graph.node_to_object
    node_to_level = {
        int(node_id): int(level)
        for node_id, level in zip(relation_graph.node_ids, relation_graph.scene_levels)
    }
    parent_by_node = {
        int(node_id): int(parent_id)
        for node_id, parent_id in zip(relation_graph.node_ids, relation_graph.parent_ids)
    }
    nodes_by_object = {
        object_id: [int(value) for value in relation_graph.nodes_in_object(object_id)]
        for object_id in relation_graph.object_ids
    }
    external_neighbors: dict[int, dict[int, float]] = {
        node_id: {} for node_id in valid_node_ids
    }
    distance_scale = max(
        relation_graph.contact_distance, np.finfo(np.float32).eps
    )
    for source, target, distance in zip(
        relation_graph.external_edge_src,
        relation_graph.external_edge_dst,
        relation_graph.external_edge_distance,
    ):
        source_id, target_id = int(source), int(target)
        score = float(np.exp(-float(distance) / distance_scale))
        if source_id in external_neighbors and target_id in external_neighbors:
            external_neighbors[source_id][target_id] = score
            external_neighbors[target_id][source_id] = score

    step_similarities: list[dict[int, float]] = []
    for step in query_plan.steps:
        text_features = encode_text_fn(step.term)
        raw_scores = compute_text_similarity(text_features, valid_features, valid_node_ids)
        step_similarities.append(
            _normalize_similarity_scores(raw_scores)
            if effective_score_mode == "minmax"
            else raw_scores
        )

    first_scores = step_similarities[0]
    object_scores = {
        object_id: max((first_scores.get(node_id, 0.0) for node_id in nodes), default=0.0)
        for object_id, nodes in nodes_by_object.items()
    }
    selected_objects = [
        object_id
        for object_id, _ in sorted(
            object_scores.items(), key=lambda item: (-item[1], item[0])
        )[: max(1, seed_object_k)]
    ]
    active_chains: list[SearchChainResult] = []
    for object_id in selected_objects:
        object_nodes = sorted(
            nodes_by_object[object_id],
            key=lambda node_id: (-first_scores.get(node_id, 0.0), node_to_level[node_id], node_id),
        )[: max(1, seed_nodes_per_object)]
        for node_id in object_nodes:
            score = first_scores.get(node_id, 0.0)
            active_chains.append(
                SearchChainResult(
                    chain=[(node_id, score)],
                    total_score=score,
                    final_cluster_id=node_id,
                )
            )
    active_chains.sort(key=lambda result: (-result.total_score, result.final_cluster_id))
    active_chains = active_chains[:top_k]
    print(
        f"[TypedSearch] Step 1 {query_plan.steps[0].term!r}: "
        f"{len(active_chains)} beams across {len(selected_objects)} objects"
    )

    for step_index, step in enumerate(query_plan.steps[1:], start=1):
        step_scores = step_similarities[step_index]
        best_by_target: dict[int, SearchChainResult] = {}
        for chain in active_chains:
            current_id = chain.final_cluster_id
            current_object = node_to_object[current_id]
            visited = {node_id for node_id, _ in chain.chain}
            candidate_relation_scores: dict[int, float] = {}

            if step.relation == "intra_object":
                for candidate_id in nodes_by_object[current_object]:
                    if candidate_id in visited or candidate_id not in graph_node_set:
                        continue
                    if _is_descendant(candidate_id, current_id, parent_by_node):
                        relation_score = 1.0
                    elif node_to_level[candidate_id] > node_to_level[current_id]:
                        relation_score = 0.8
                    else:
                        relation_score = 0.55
                    candidate_relation_scores[candidate_id] = relation_score
            elif step.relation == "spatial":
                for candidate_id in nodes_by_object[current_object]:
                    if candidate_id not in visited:
                        candidate_relation_scores[candidate_id] = 0.75
                for candidate_id, edge_score in external_neighbors[current_id].items():
                    if candidate_id not in visited:
                        candidate_relation_scores[candidate_id] = edge_score
            else:
                raise ValueError(f"unsupported query relation: {step.relation}")

            for candidate_id, edge_score in candidate_relation_scores.items():
                semantic_score = step_scores.get(candidate_id)
                if semantic_score is None:
                    continue
                semantic_scores = [score for _, score in chain.chain] + [semantic_score]
                relation_scores = chain.relation_scores + [edge_score]
                total_score = _score_typed_chain(
                    semantic_scores,
                    relation_scores,
                    anchor_weight=effective_anchor_weight,
                    relation_weight=effective_relation_weight,
                )
                candidate = SearchChainResult(
                    chain=chain.chain + [(candidate_id, semantic_score)],
                    total_score=total_score,
                    final_cluster_id=candidate_id,
                    relations=chain.relations + [step.relation],
                    relation_scores=relation_scores,
                )
                previous = best_by_target.get(candidate_id)
                if previous is None or candidate.total_score > previous.total_score:
                    best_by_target[candidate_id] = candidate

        active_chains = sorted(
            best_by_target.values(),
            key=lambda result: (-result.total_score, result.final_cluster_id),
        )[:top_k]
        print(
            f"[TypedSearch] Step {step_index + 1} {step.relation}:{step.term!r}: "
            f"{len(active_chains)} beams"
        )
        if not active_chains:
            break

    return active_chains[:result_k]


def select_typed_search_results(
    search_results: List[SearchChainResult],
    relation_graph: RelationGraph,
    *,
    score_ratio: float = 0.9,
    object_consistent: bool = False,
) -> List[SearchChainResult]:
    """Select high-scoring clusters, optionally within one target object root."""
    if not search_results:
        return []
    if not 0.0 <= score_ratio <= 1.0:
        raise ValueError(f"score_ratio must be in [0, 1], got {score_ratio}")
    best = search_results[0]
    threshold = score_ratio * best.total_score
    selected = [result for result in search_results if result.total_score >= threshold]
    if not object_consistent:
        return selected
    node_to_object = relation_graph.node_to_object
    target_object = node_to_object[best.final_cluster_id]
    return [
        result
        for result in selected
        if node_to_object[result.final_cluster_id] == target_object
    ]


def get_search_result_colors(
    search_results: List[SearchChainResult],
    label_matrix: torch.Tensor,  # [N, num_levels] GPU
    cluster_to_scene_level: Dict[int, int],
    num_gaussians: int,
    device: str = "cuda",
    original_colors: torch.Tensor = None,  # [N, 3] 原始RGB颜色
) -> torch.Tensor:
    """
    根据搜索结果生成可视化颜色
    
    Args:
        search_results: 搜索结果列表
        label_matrix: 标签矩阵
        cluster_to_scene_level: cluster ID到1-based scene level的映射
        num_gaussians: GS数量
        device: 设备
        original_colors: 原始RGB颜色, 用于背景(降低到0.2倍)
        
    Returns:
        colors: [N, 3] RGB颜色
    """
    # 背景颜色: 使用原始RGB的0.2倍, 或默认灰色
    if original_colors is not None:
        colors = original_colors.clone() * 0.8
    else:
        colors = torch.ones((num_gaussians, 3), device=device) * 0.3
    
    if len(search_results) == 0:
        return colors
    
    # 获取分数范围用于归一化
    scores = [r.total_score for r in search_results]
    min_score = min(scores)
    max_score = max(scores)
    score_range = max_score - min_score if max_score > min_score else 1.0
    
    # 纯红色
    red_color = torch.tensor([1.0, 0.0, 0.0], device=device)
    
    # 按分数从低到高着色(这样高分的会覆盖低分的)
    for result in sorted(search_results, key=lambda x: x.total_score):
        cluster_id = result.final_cluster_id
        
        if cluster_id not in cluster_to_scene_level:
            continue
            
        scene_level = cluster_to_scene_level[cluster_id]
        if scene_level < 1 or scene_level > label_matrix.shape[1]:
            continue
        
        # 获取该cluster的GS mask
        mask = labels_at_scene_level(label_matrix, scene_level) == cluster_id
        
        # 归一化分数
        norm_score = (result.total_score - min_score) / score_range
        
        # Alpha blending: 红色叠加层与原始颜色混合
        # 高分数 -> 高alpha -> 更多红色
        # 低分数 -> 低alpha -> 更多原始颜色
        # alpha范围: 0.2(低分)到 0.9(高分)
        alpha = 0.2 + 0.7 * norm_score  # 线性映射到 [0.2, 0.9]
        
        # 获取这些点的原始颜色(如果有的话, 否则用灰色)
        if original_colors is not None:
            orig = original_colors[mask]  # [M, 3]
        else:
            orig = torch.ones((mask.sum(), 3), device=device) * 0.5
        
        # 混合: final = alpha * red + (1 - alpha) * original
        colors[mask] = alpha * red_color + (1 - alpha) * orig
    
    return colors
