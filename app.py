import base64
import difflib
import io
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


# ==============================================================================
# 1. 定数・マスタ正規化ロジック
# ==============================================================================
TRAINING_TYPES = ["スピード", "スタミナ", "パワー", "根性", "賢さ", "友人", "グループ"]
RARITIES = ["SSR", "SR", "R"]

# 「～の目覚め」因子と「～○」スキルの対応表
MEZAME_TO_SKILL = {
    "右回りの目覚め": "右回り○",
    "左回りの目覚め": "左回り○",
    "春の目覚め": "春ウマ娘○",
    "夏の目覚め": "夏ウマ娘○",
    "秋の目覚め": "秋ウマ娘○",
    "冬の目覚め": "冬ウマ娘○",
}

# 因子継承率計算の固定パラメータ
FIXED_COMPATIBILITY = 30
FIXED_COMMON_G1 = 20
STAR_BASE_RATES = {1: 0.03, 2: 0.06, 3: 0.09}

# 異体字・記号の統一テーブル
VARIANT_CHAR_TABLE = str.maketrans(
    {
        "吞": "呑",
        "繫": "繋",
        "摑": "掴",
        "拔": "抜",
        "步": "歩",
        "◯": "○",
        "〇": "○",
        "〜": "~",
        "－": "-",
        "―": "-",
        "‐": "-",
    }
)

# サイト・マスタ間の表記ゆれ吸収エイリアス
SKILL_ALIASES = {
    "おひとり○": "おひとり様○",
    "おひとり◎": "おひとり様◎",
}

DEFAULT_LOCAL_STATE_PATH = Path("data/master_state.json")
DEFAULT_CARD_XLSX_CANDIDATES = [
    Path("umamusume_support_skills_verified.xlsx"),
    Path("umamusume_support_skills.xlsx"),
]
DEFAULT_HIGH_EFF_XLSX = Path("高効率スキル一覧.xlsx")
DEFAULT_SKILLS_HIERARCHY_XLSX = Path("skills.xlsx")


def normalize_skill(name: Any) -> str:
    """スキル名の表記ゆれ（○/◯/〇、異体字、(レア)除去、全角半角、空白）を統一する。"""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).strip()
    if not s or s.lower() == "nan":
        return ""
    s = re.sub(r"[\(（]レア[\)）]$", "", s).strip()
    s = s.translate(VARIANT_CHAR_TABLE)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(VARIANT_CHAR_TABLE)
    s = s.replace(" ", "").replace("　", "")
    return SKILL_ALIASES.get(s, s)


# ==============================================================================
# 2. クラウド永続化ストレージ（GitHub REST API ＋ ローカルフォールバック）
# ==============================================================================
def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


class CloudStateManager:
    """GitHub Contents API によるクラウド永続化とローカルJSON保存を統合管理する。"""

    def __init__(self):
        self.github_token = get_secret_or_env("GITHUB_TOKEN")
        self.github_repo = get_secret_or_env("GITHUB_REPO")  # 例: "username/repo-name"
        self.github_branch = get_secret_or_env("GITHUB_BRANCH", "main")
        self.github_path = get_secret_or_env("GITHUB_DATA_PATH", "data/master_state.json")

    @property
    def is_cloud_enabled(self) -> bool:
        return bool(self.github_token and self.github_repo)

    def _github_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _github_api_url(self) -> str:
        return f"https://api.github.com/repos/{self.github_repo}/contents/{self.github_path}"

    def load_from_github(self) -> tuple[Optional[dict], Optional[str]]:
        if not self.is_cloud_enabled:
            return None, None
        url = self._github_api_url()
        params = {"ref": self.github_branch}
        resp = requests.get(url, headers=self._github_headers(), params=params, timeout=15)
        if resp.status_code == 404:
            return None, None
        resp.raise_for_status()
        payload = resp.json()
        sha = payload.get("sha")
        content_b64 = payload.get("content", "")
        raw_json = base64.b64decode(content_b64).decode("utf-8")
        return json.loads(raw_json), sha

    def save_to_github(self, state_dict: dict, message: str = "Update master state") -> tuple[bool, str]:
        if not self.is_cloud_enabled:
            return False, "GitHubクラウド未設定のためローカル保存のみ実行しました。"

        url = self._github_api_url()
        json_str = json.dumps(state_dict, ensure_ascii=False, indent=2)
        content_b64 = base64.b64encode(json_str.encode("utf-8")).decode("ascii")

        for attempt in range(3):
            try:
                _, current_sha = self.load_from_github()
                body: dict[str, Any] = {
                    "message": f"{message} ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
                    "content": content_b64,
                    "branch": self.github_branch,
                }
                if current_sha:
                    body["sha"] = current_sha

                put_resp = requests.put(url, headers=self._github_headers(), json=body, timeout=20)
                if put_resp.status_code in (200, 201):
                    return True, "クラウド（GitHub）へ保存しました。"
                if put_resp.status_code == 409:
                    time.sleep(0.5)
                    continue
                return False, f"GitHub APIエラー ({put_resp.status_code}): {put_resp.text[:200]}"
            except Exception as e:
                if attempt == 2:
                    return False, f"クラウド保存通信エラー: {e}"
                time.sleep(0.5)
        return False, "クラウド保存のリトライ上限に達しました。"

    def load_state(self) -> tuple[dict, str]:
        """クラウド（優先）またはローカルからマスタ状態を読み込む。"""
        if self.is_cloud_enabled:
            try:
                data, _ = self.load_from_github()
                if data is not None:
                    self._save_local(data)
                    return data, "☁️ クラウド（GitHub）から最新データを読み込みました。"
            except Exception as e:
                st.warning(f"クラウド読込時にエラーが発生したためローカルキャッシュを参照します: {e}")

        if DEFAULT_LOCAL_STATE_PATH.exists():
            data = json.loads(DEFAULT_LOCAL_STATE_PATH.read_text(encoding="utf-8"))
            return data, "💾 ローカルデータから読み込みました。"

        # 初回起動時は同梱Excelから初期状態を生成
        data = build_initial_state_from_excels()
        self.save_state(data, message="Initialize master state from Excel")
        return data, "✨ 初期Excelファイルからマスタデータを生成・保存しました。"

    def _save_local(self, state_dict: dict) -> None:
        DEFAULT_LOCAL_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_LOCAL_STATE_PATH.write_text(
            json.dumps(state_dict, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def save_state(self, state_dict: dict, message: str = "Update master state") -> tuple[bool, str]:
        state_dict["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_local(state_dict)
        if self.is_cloud_enabled:
            return self.save_to_github(state_dict, message=message)
        return True, "💾 ローカルファイルへ保存しました。"


# ==============================================================================
# 3. Excelパーサー & 初期データ構築ロジック
# ==============================================================================
def parse_support_cards_excel(file_like: Any) -> list[dict]:
    """サポートカード一覧Excel（A:レアリティ, B:練習種別, C:キャラ名, D:区別ID, E以降:スキル）を読み込む。"""
    df = pd.read_excel(file_like, sheet_name=0)
    cards: list[dict] = []
    for _, row in df.iterrows():
        rarity = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        t_type = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
        chara = str(row.iloc[2]).strip() if pd.notna(row.iloc[2]) else ""
        if not rarity or not chara or rarity.lower() == "nan":
            continue
        try:
            dist_id = int(float(row.iloc[3])) if pd.notna(row.iloc[3]) else 1
        except Exception:
            dist_id = 1

        raw_skills: list[str] = []
        for val in row.iloc[4:]:
            if pd.notna(val) and str(val).strip() and str(val).strip().lower() != "nan":
                sk = normalize_skill(val)
                if sk and sk not in raw_skills:
                    raw_skills.append(sk)

        card_uid = f"{rarity}_{t_type}_{chara}_{dist_id}"
        cards.append(
            {
                "uid": card_uid,
                "rarity": rarity,
                "training_type": t_type,
                "chara_name": chara,
                "distinguish_id": dist_id,
                "skills": raw_skills,
                "unowned": False,
            }
        )
    return cards


def parse_high_efficiency_excel(file_like: Any) -> list[dict]:
    """高効率スキル一覧Excel（スキル名・評価点・SP効率）を読み込む。"""
    df = pd.read_excel(file_like, sheet_name=0)
    items: list[dict] = []
    seen: set[str] = set()
    for _, row in df.iterrows():
        name_raw = row.iloc[0]
        norm = normalize_skill(name_raw)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        try:
            eval_pt = float(row.iloc[1]) if pd.notna(row.iloc[1]) else 0.0
        except Exception:
            eval_pt = 0.0
        try:
            sp_eff = float(row.iloc[2]) if pd.notna(row.iloc[2]) else 0.0
        except Exception:
            sp_eff = 0.0
        items.append(
            {
                "skill_name": norm,
                "eval_point": round(eval_pt, 2),
                "sp_efficiency": round(sp_eff, 4),
            }
        )
    return items


def parse_skills_hierarchy_excel(file_like: Any) -> dict[str, str]:
    """skills.xlsx の階層構造列から『ノーマルスキル（階層フラグ=1） -> 上位レアスキル』辞書を構築する。"""
    df = pd.read_excel(file_like, sheet_name=0)
    df["norm"] = df["スキル名"].apply(normalize_skill)

    normal_to_rare: dict[str, str] = {}
    if "階層構造" not in df.columns or "レアフラグ" not in df.columns:
        return normal_to_rare

    for _, grp in df.groupby("階層構造", dropna=True):
        rares = grp[grp["レアフラグ"].astype(str).str.strip() == "レア"]["norm"].tolist()
        if not rares:
            continue
        rare_name = rares[0]
        # 階層フラグ=1（またはノーマル全般）を下位スキルとして紐付け
        if "階層フラグ" in grp.columns:
            normals = grp[
                (grp["レアフラグ"].astype(str).str.strip() == "ノーマル")
                & (grp["階層フラグ"] == 1)
            ]["norm"].tolist()
        else:
            normals = grp[grp["レアフラグ"].astype(str).str.strip() == "ノーマル"]["norm"].tolist()

        for n_sk in normals:
            if n_sk and rare_name:
                normal_to_rare[n_sk] = rare_name

    return normal_to_rare


def build_initial_state_from_excels() -> dict:
    """カレントディレクトリのExcel群から初期マスタJSON構造を構築する。"""
    cards: list[dict] = []
    for cand in DEFAULT_CARD_XLSX_CANDIDATES:
        if cand.exists():
            cards = parse_support_cards_excel(cand)
            break

    high_skills: list[dict] = []
    if DEFAULT_HIGH_EFF_XLSX.exists():
        high_skills = parse_high_efficiency_excel(DEFAULT_HIGH_EFF_XLSX)

    normal_to_rare: dict[str, str] = {}
    if DEFAULT_SKILLS_HIERARCHY_XLSX.exists():
        normal_to_rare = parse_skills_hierarchy_excel(DEFAULT_SKILLS_HIERARCHY_XLSX)

    return {
        "version": 1,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "support_cards": cards,
        "high_efficiency_skills": high_skills,
        "normal_to_rare": normal_to_rare,
    }


# ==============================================================================
# 4. 階層換算・希少スキル判定・継承確率計算エンジン
# ==============================================================================
def analyze_master_metadata(state: dict) -> dict:
    """
    マスタデータから以下を事前計算する：
    - 評価対象の高効率スキル一覧（目覚め因子6種を除く）
    - 因子抽出対象スキル一覧（目覚め因子6種を含む全高効率スキル）
    - 各高効率スキル s に対する上位レアスキル対応表
    - 各サポカ c の各高効率スキル s に対する獲得単位 u_{c, s} ∈ {0, 1, 2}
    - 各高効率スキル s を取得できるサポカ枚数と、希少（1〜4枚）・超希少（0枚）判定
    - 各サポカ c の高効率外スキル数（ノイズスキル数）
    """
    high_list = state.get("high_efficiency_skills", [])
    cards = state.get("support_cards", [])
    normal_to_rare = state.get("normal_to_rare", {})

    # 全高効率スキル（因子OCR対象）
    all_factor_skills = [h["skill_name"] for h in high_list]
    high_info_map = {h["skill_name"]: h for h in high_list}

    # 目覚め因子6種は対応する「～○」に統合されるため、サポカ評価対象の高効率スキルからは除外
    mezame_keys_norm = {normalize_skill(k) for k in MEZAME_TO_SKILL.keys()}
    target_high_skills = [s for s in all_factor_skills if s not in mezame_keys_norm]

    # 高効率スキル（ノーマル） <-> 上位レアスキルの双方向マップ
    skill_to_rare: dict[str, str] = {}
    rare_to_skill: dict[str, str] = {}
    for s in target_high_skills:
        r_sk = normal_to_rare.get(s)
        if r_sk:
            r_sk_norm = normalize_skill(r_sk)
            skill_to_rare[s] = r_sk_norm
            rare_to_skill[r_sk_norm] = s

    # 全サポカのスキル評価
    card_contrib: dict[str, dict[str, int]] = {}  # card_uid -> {high_skill: 1 or 2}
    card_noise_count: dict[str, int] = {}
    card_noise_skills: dict[str, list[str]] = {}
    skill_holder_counts: dict[str, int] = {s: 0 for s in target_high_skills}

    target_set = set(target_high_skills)

    for c in cards:
        uid = c["uid"]
        c_skills = [normalize_skill(x) for x in c.get("skills", [])]
        c_skill_set = set(c_skills)

        contrib: dict[str, int] = {}
        for s in target_high_skills:
            r_sk = skill_to_rare.get(s)
            has_rare = bool(r_sk and r_sk in c_skill_set)
            has_norm = s in c_skill_set
            if has_rare:
                # レアスキル取得可能な場合は下位ノーマル2個分としてカウント（重複時も最大2）
                contrib[s] = 2
                skill_holder_counts[s] += 1
            elif has_norm:
                contrib[s] = 1
                skill_holder_counts[s] += 1

        # 高効率外スキル（ノイズスキル）の判定：
        # 高効率スキル（ノーマル）にも、その上位レアスキルにも該当しないスキル
        noise_list = [
            sk for sk in c_skills if sk not in target_set and sk not in rare_to_skill
        ]
        card_contrib[uid] = contrib
        card_noise_count[uid] = len(noise_list)
        card_noise_skills[uid] = noise_list

    # 希少スキル（1〜4枚）・超希少スキル（0枚）分類
    rarity_tier: dict[str, str] = {}
    for s in target_high_skills:
        cnt = skill_holder_counts[s]
        if cnt == 0:
            rarity_tier[s] = "超希少"
        elif 1 <= cnt <= 4:
            rarity_tier[s] = "希少"
        else:
            rarity_tier[s] = "通常"

    return {
        "all_factor_skills": all_factor_skills,
        "target_high_skills": target_high_skills,
        "high_info_map": high_info_map,
        "skill_to_rare": skill_to_rare,
        "rare_to_skill": rare_to_skill,
        "card_contrib": card_contrib,
        "card_noise_count": card_noise_count,
        "card_noise_skills": card_noise_skills,
        "skill_holder_counts": skill_holder_counts,
        "rarity_tier": rarity_tier,
    }


def compute_inheritance_probabilities(
    factor_tree: dict[str, list[dict]], meta: dict
) -> pd.DataFrame:
    """
    親10・祖11・祖12・親20・祖21・祖22 の因子データから、
    固定条件（相性値30, 共通G1勝利数20）および「～の目覚め」統合を含む全高効率スキルの継承率を計算する。
    """
    # 相性倍率（技能試験スキルチェッカー4.xlsx 準拠）
    # 親倍率 = 1 + (20*3*3 + 30*4)/100 = 4.00
    # 祖倍率 = 1 + (20*3 + 30)/100 = 1.90
    mult_parent = 1.0 + ((FIXED_COMMON_G1 * 3 * 3) + (FIXED_COMPATIBILITY * 4)) / 100.0
    mult_grand = 1.0 + ((FIXED_COMMON_G1 * 3) + FIXED_COMPATIBILITY) / 100.0

    slot_multipliers = {
        "parent_10": mult_parent,
        "grand_11": mult_grand,
        "grand_12": mult_grand,
        "parent_20": mult_parent,
        "grand_21": mult_grand,
        "grand_22": mult_grand,
    }

    # スロット・スキル別の単発継承確率 p_{slot, skill}
    slot_probs: dict[str, dict[str, float]] = {k: defaultdict(float) for k in slot_multipliers}

    for slot_key, mult in slot_multipliers.items():
        for entry in factor_tree.get(slot_key, []):
            sk = normalize_skill(entry.get("skill_name", ""))
            stars = int(entry.get("stars", 0))
            if not sk or stars not in STAR_BASE_RATES:
                continue
            p = STAR_BASE_RATES[stars] * mult
            # 万一同一枠に重複登録があった場合は高い方を採用
            slot_probs[slot_key][sk] = max(slot_probs[slot_key][sk], min(p, 1.0))

    # 全因子（目覚め含む）ごとの1育成（継承2回）継承率 P_raw を算出
    all_factors = set(meta["all_factor_skills"])
    raw_prob_map: dict[str, float] = {}

    for sk in all_factors:
        p10 = slot_probs["parent_10"].get(sk, 0.0)
        p11 = slot_probs["grand_11"].get(sk, 0.0)
        p12 = slot_probs["grand_12"].get(sk, 0.0)
        p_line1 = 1.0 - ((1.0 - p10) * (1.0 - p11) * (1.0 - p12)) ** 2

        p20 = slot_probs["parent_20"].get(sk, 0.0)
        p21 = slot_probs["grand_21"].get(sk, 0.0)
        p22 = slot_probs["grand_22"].get(sk, 0.0)
        p_line2 = 1.0 - ((1.0 - p20) * (1.0 - p21) * (1.0 - p22)) ** 2

        raw_prob_map[sk] = 1.0 - (1.0 - p_line1) * (1.0 - p_line2)

    # 目覚め因子と対応「～○」スキルの逆引きマップ
    skill_to_mezame = {
        normalize_skill(v): normalize_skill(k) for k, v in MEZAME_TO_SKILL.items()
    }

    rows = []
    for sk in meta["target_high_skills"]:
        p_direct = raw_prob_map.get(sk, 0.0)
        mezame_name = skill_to_mezame.get(sk)
        p_mezame = raw_prob_map.get(mezame_name, 0.0) if mezame_name else 0.0
        p_final = 1.0 - (1.0 - p_direct) * (1.0 - p_mezame)

        info = meta["high_info_map"].get(sk, {})
        rows.append(
            {
                "スキル名": sk,
                "上位レア": meta["skill_to_rare"].get(sk, "-"),
                "希少区分": meta["rarity_tier"].get(sk, "通常"),
                "所持サポカ数": meta["skill_holder_counts"].get(sk, 0),
                "直接継承率(%)": round(p_direct * 100.0, 2),
                "目覚め継承率(%)": round(p_mezame * 100.0, 2),
                "最終継承率(%)": round(p_final * 100.0, 2),
                "継承確率": p_final,
                "評価点": info.get("eval_point", 0.0),
                "SP効率": info.get("sp_efficiency", 0.0),
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# 5. サポカ単体提案 & MILP 6枚デッキ最適化エンジン
# ==============================================================================
def rank_single_support_cards(
    state: dict,
    meta: dict,
    skill_group_a: set[str],
    mode: str,
    excluded_charas: set[str],
    include_unowned: bool = True,
    filter_types: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    スキル群Aのスキルを取得できるサポートカードを評価し、優先モード順にランキングする。
    """
    cards = state.get("support_cards", [])
    rows = []

    for c in cards:
        if c["chara_name"] in excluded_charas:
            continue
        if not include_unowned and c.get("unowned", False):
            continue
        if filter_types and c["training_type"] not in filter_types:
            continue

        uid = c["uid"]
        contrib = meta["card_contrib"].get(uid, {})
        noise_cnt = meta["card_noise_count"].get(uid, 0)

        # スキル群Aの獲得数（レアスキルは2個換算、キャップ2）
        group_a_units = 0
        rare_tier_units_a = 0
        all_rare_tier_units = 0
        eff_sum_a = 0.0
        acquired_a_labels: list[str] = []

        for sk, unit in contrib.items():
            tier = meta["rarity_tier"].get(sk, "通常")
            is_rare_tier = tier in ("希少", "超希少")
            if is_rare_tier:
                all_rare_tier_units += unit

            if sk in skill_group_a:
                group_a_units += unit
                if is_rare_tier:
                    rare_tier_units_a += unit
                eff = meta["high_info_map"].get(sk, {}).get("sp_efficiency", 0.0)
                eff_sum_a += eff * unit

                if unit == 2:
                    r_name = meta["skill_to_rare"].get(sk, "")
                    acquired_a_labels.append(f"{r_name}(→{sk}×2)")
                else:
                    acquired_a_labels.append(sk)

        if group_a_units <= 0:
            continue

        # 重み付きスコア: スキル群A(+1点) + スキル群A外高効率(0点) + 高効率外(-1点)
        weighted_score = group_a_units - noise_cnt

        if mode == "skill_a_volume":
            sort_key = (group_a_units, rare_tier_units_a, round(eff_sum_a, 4))
        else:
            sort_key = (weighted_score, rare_tier_units_a, round(eff_sum_a, 4))

        rows.append(
            {
                "uid": uid,
                "sort_key": sort_key,
                "未所持": "未所持" if c.get("unowned", False) else "所持",
                "レアリティ": c["rarity"],
                "練習種別": c["training_type"],
                "キャラクター名": c["chara_name"],
                "区別ID": c["distinguish_id"],
                "スキル群A獲得数": group_a_units,
                "重み付きスコア": weighted_score,
                "高効率外スキル数": noise_cnt,
                "希少スキル数(群A内)": rare_tier_units_a,
                "希少スキル数(全体)": all_rare_tier_units,
                "SP効率合計(群A)": round(eff_sum_a, 3),
                "獲得できるスキル群A一覧": ", ".join(acquired_a_labels),
            }
        )

    if not rows:
        return pd.DataFrame()

    rows.sort(key=lambda x: x["sort_key"], reverse=True)
    df_res = pd.DataFrame(rows).drop(columns=["sort_key"])
    df_res.insert(0, "順位", range(1, len(df_res) + 1))
    return df_res


def solve_optimal_decks(
    state: dict,
    meta: dict,
    skill_group_a: set[str],
    mode: str,
    excluded_charas: set[str],
    required_uids: set[str],
    type_counts: dict[str, Optional[int]],
    top_k: int = 5,
) -> tuple[list[dict], Optional[str]]:
    """
    混合整数線形計画法（scipy.optimize.milp）により、条件を満たす最適6枚デッキを上位 top_k 個探索する。
    """
    all_cards = state.get("support_cards", [])
    # 必須指定されているカードは除外キャラ指定より優先（ただし矛盾チェック）
    candidate_cards = [
        c
        for c in all_cards
        if (c["uid"] in required_uids) or (c["chara_name"] not in excluded_charas)
    ]

    n_cards = len(candidate_cards)
    if n_cards < 6:
        return [], "候補となるサポートカードが6枚未満のため、デッキを構築できません。"

    uid_to_idx = {c["uid"]: i for i, c in enumerate(candidate_cards)}

    # 必須カードの存在確認
    for r_uid in required_uids:
        if r_uid not in uid_to_idx:
            return [], f"指定された必須サポートカード（{r_uid}）がマスタに見つかりません。"

    # 必須カードの事前整合性チェック
    req_cards = [candidate_cards[uid_to_idx[u]] for u in required_uids]
    if len(req_cards) > 6:
        return [], "必須サポートカードが7枚以上指定されています（最大6枚まで）。"
    if len({c["chara_name"] for c in req_cards}) < len(req_cards):
        return [], "必須サポートカードの中に同一キャラクターのカードが重複しています。"
    if sum(1 for c in req_cards if c.get("unowned", False)) > 1:
        return [], "必須サポートカードの中に未所持フラグのカードが2枚以上含まれています（未所持は最大1枚まで）。"

    specified_type_sum = sum(v for v in type_counts.values() if v is not None)
    if specified_type_sum > 6:
        return [], f"練習種別ごとの指定枚数の合計が {specified_type_sum} 枚となり、6枚を超えています。"

    target_skills = meta["target_high_skills"]
    n_skills = len(target_skills)
    total_vars = n_cards + n_skills

    # 変数定義:
    # x_0 .. x_{n_cards-1} ∈ {0, 1} (サポカ採用フラグ)
    # y_0 .. y_{n_skills-1} ∈ {0, 1, 2} (各高効率スキルの有効獲得カウント、最大2個キャップ)
    integrality = np.ones(total_vars, dtype=int)
    lb = np.zeros(total_vars, dtype=float)
    ub = np.ones(total_vars, dtype=float)
    ub[n_cards:] = 2.0  # y_s <= 2（レアスキル2個分、重複取得時も上限2個）

    # 必須サポカ制約: x_i = 1
    for r_uid in required_uids:
        idx = uid_to_idx[r_uid]
        lb[idx] = 1.0
        ub[idx] = 1.0

    # 目的関数（milpは最小化なので負号を付ける）
    # 辞書式重み付け:
    # 第1優先: 1e7 * (スキル群A獲得数 or 重み付きスコア)
    # 第2優先: 1e4 * (スキル群A内の希少・超希少スキル獲得数) + 1e1 * (全高効率内の希少・超希少スキル獲得数)
    # 第3優先: 1.0 * (スキル群AのSP効率合計)
    c_obj = np.zeros(total_vars, dtype=float)

    if mode == "noise_min_weighted":
        for i, card in enumerate(candidate_cards):
            noise_cnt = meta["card_noise_count"].get(card["uid"], 0)
            c_obj[i] = -1e7 * (-float(noise_cnt))  # -noise_cnt の最大化 -> +1e7 * noise_cnt

    for j, sk in enumerate(target_skills):
        var_idx = n_cards + j
        tier = meta["rarity_tier"].get(sk, "通常")
        is_rare_tier = 1.0 if tier in ("希少", "超希少") else 0.0
        eff = float(meta["high_info_map"].get(sk, {}).get("sp_efficiency", 0.0))

        if sk in skill_group_a:
            score_w = 1e7 * 1.0 + 1e4 * is_rare_tier + 1e1 * is_rare_tier + eff
        else:
            # スキル群A以外の高効率スキル: スコア0点、タイブレーク用微小重みのみ
            score_w = 1e1 * is_rare_tier
        c_obj[var_idx] = -score_w

    # 線形制約リスト構築
    rows_A = []
    lhs_list = []
    rhs_list = []

    # 1. デッキ総数 = 6枚
    row_total = np.zeros(total_vars, dtype=float)
    row_total[:n_cards] = 1.0
    rows_A.append(row_total)
    lhs_list.append(6.0)
    rhs_list.append(6.0)

    # 2. 同一キャラクター名の重複編成不可: sum_{c in chara} x_c <= 1
    chara_groups: dict[str, list[int]] = defaultdict(list)
    for i, card in enumerate(candidate_cards):
        chara_groups[card["chara_name"]].append(i)
    for indices in chara_groups.values():
        if len(indices) > 1:
            row_ch = np.zeros(total_vars, dtype=float)
            row_ch[indices] = 1.0
            rows_A.append(row_ch)
            lhs_list.append(-np.inf)
            rhs_list.append(1.0)

    # 3. 未所持フラグのカードは最大1枚まで: sum_{c in unowned} x_c <= 1
    unowned_indices = [i for i, card in enumerate(candidate_cards) if card.get("unowned", False)]
    if len(unowned_indices) > 1:
        row_uo = np.zeros(total_vars, dtype=float)
        row_uo[unowned_indices] = 1.0
        rows_A.append(row_uo)
        lhs_list.append(-np.inf)
        rhs_list.append(1.0)

    # 4. 練習種別ごとの枚数指定
    for t_name, req_cnt in type_counts.items():
        if req_cnt is None:
            continue
        t_indices = [i for i, card in enumerate(candidate_cards) if card["training_type"] == t_name]
        if len(t_indices) < req_cnt:
            return [], f"練習種別「{t_name}」の候補カードが {len(t_indices)} 枚しかなく、指定枚数（{req_cnt}枚）を満たせません。"
        row_t = np.zeros(total_vars, dtype=float)
        row_t[t_indices] = 1.0
        rows_A.append(row_t)
        lhs_list.append(float(req_cnt))
        rhs_list.append(float(req_cnt))

    # 5. スキル獲得カウント制約: y_j - sum_{i} u_{i, j} * x_i <= 0
    for j, sk in enumerate(target_skills):
        row_sk = np.zeros(total_vars, dtype=float)
        has_any = False
        for i, card in enumerate(candidate_cards):
            u_val = meta["card_contrib"].get(card["uid"], {}).get(sk, 0)
            if u_val > 0:
                row_sk[i] = -float(u_val)
                has_any = True
        row_sk[n_cards + j] = 1.0
        if not has_any:
            ub[n_cards + j] = 0.0
        else:
            rows_A.append(row_sk)
            lhs_list.append(-np.inf)
            rhs_list.append(0.0)

    A_mat = np.vstack(rows_A)
    lhs_arr = np.array(lhs_list, dtype=float)
    rhs_arr = np.array(rhs_list, dtype=float)

    found_decks: list[dict] = []

    for k_iter in range(top_k):
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_mat, lhs_arr, rhs_arr),
        )
        if not res.success or res.x is None:
            if k_iter == 0:
                return [], "指定された条件（必須サポカ・練習種別枚数・除外キャラ・未所持1枚制限）をすべて満たす6枚デッキが見つかりませんでした。"
            break

        x_sol = np.rint(res.x[:n_cards]).astype(int)
        selected_indices = [i for i in range(n_cards) if x_sol[i] == 1]
        if len(selected_indices) != 6:
            break

        selected_cards = [candidate_cards[i] for i in selected_indices]

        # デッキ詳細指標の集計
        y_actual: dict[str, int] = {}
        for sk in target_skills:
            raw_sum = sum(
                meta["card_contrib"].get(c["uid"], {}).get(sk, 0) for c in selected_cards
            )
            y_actual[sk] = min(2, raw_sum)

        group_a_total = sum(y_actual[sk] for sk in skill_group_a)
        noise_total = sum(meta["card_noise_count"].get(c["uid"], 0) for c in selected_cards)
        weighted_score = group_a_total - noise_total

        rare_a_count = sum(
            y_actual[sk]
            for sk in skill_group_a
            if meta["rarity_tier"].get(sk) == "希少"
        )
        super_rare_a_count = sum(
            y_actual[sk]
            for sk in skill_group_a
            if meta["rarity_tier"].get(sk) == "超希少"
        )
        rare_all_count = sum(
            y_actual[sk]
            for sk in target_skills
            if meta["rarity_tier"].get(sk) == "希少"
        )
        super_rare_all_count = sum(
            y_actual[sk]
            for sk in target_skills
            if meta["rarity_tier"].get(sk) == "超希少"
        )

        eff_sum_a = sum(
            y_actual[sk] * meta["high_info_map"].get(sk, {}).get("sp_efficiency", 0.0)
            for sk in skill_group_a
        )

        # スキル内訳リスト
        acquired_a_details = []
        rare_skills_in_deck = []
        for sk in target_skills:
            cnt = y_actual[sk]
            if cnt <= 0:
                continue
            tier = meta["rarity_tier"].get(sk, "通常")
            r_name = meta["skill_to_rare"].get(sk)
            has_rare_card = any(
                meta["card_contrib"].get(c["uid"], {}).get(sk, 0) == 2 for c in selected_cards
            )
            label = f"{r_name}(→{sk}×2)" if has_rare_card else (f"{sk}×{cnt}" if cnt > 1 else sk)
            if sk in skill_group_a:
                acquired_a_details.append(label)
            if tier in ("希少", "超希少"):
                rare_skills_in_deck.append(f"[{tier}] {label}")

        found_decks.append(
            {
                "rank": k_iter + 1,
                "cards": selected_cards,
                "y_actual": y_actual,
                "group_a_total": group_a_total,
                "weighted_score": weighted_score,
                "noise_total": noise_total,
                "rare_a_count": rare_a_count,
                "super_rare_a_count": super_rare_a_count,
                "rare_all_count": rare_all_count,
                "super_rare_all_count": super_rare_all_count,
                "eff_sum_a": round(eff_sum_a, 3),
                "acquired_a_details": acquired_a_details,
                "rare_skills_in_deck": rare_skills_in_deck,
            }
        )

        # 次候補探索のため、同一6枚組み合わせを禁止するカット制約を追加
        cut_row = np.zeros(total_vars, dtype=float)
        cut_row[selected_indices] = 1.0
        A_mat = np.vstack([A_mat, cut_row])
        lhs_arr = np.append(lhs_arr, -np.inf)
        rhs_arr = np.append(rhs_arr, 5.0)

    return found_decks, None


# ==============================================================================
# 6. Gemini API 動的モデル取得 & 因子スクリーンショットOCR
# ==============================================================================
class FactorItem(BaseModel):
    skill_name: str = Field(description="スキル因子名")
    stars: int = Field(description="星の数（1〜3の整数）", ge=1, le=3)


class FactorTreeExtraction(BaseModel):
    parent_10: list[FactorItem] = Field(default_factory=list, description="親10の白因子（スキル因子）")
    grand_11: list[FactorItem] = Field(default_factory=list, description="祖11（親10の1人目の親）の白因子")
    grand_12: list[FactorItem] = Field(default_factory=list, description="祖12（親10の2人目の親）の白因子")
    parent_20: list[FactorItem] = Field(default_factory=list, description="親20の白因子（スキル因子）")
    grand_21: list[FactorItem] = Field(default_factory=list, description="祖21（親20の1人目の親）の白因子")
    grand_22: list[FactorItem] = Field(default_factory=list, description="祖22（親20の2人目の親）の白因子")


def fetch_available_gemini_models(api_key: str) -> list[str]:
    """APIキーで現在利用可能な画像・テキスト生成対応Geminiモデル一覧を動的取得する。"""
    if not HAS_GENAI or not api_key:
        return []
    client = genai.Client(api_key=api_key)
    models = []
    exclude_keywords = ("embedding", "imagen", "veo", "tts", "aqa", "bisheng", "robotics")

    for m in client.models.list():
        name = getattr(m, "name", "") or ""
        short_name = name.replace("models/", "")
        lower_name = short_name.lower()
        if "gemini" not in lower_name:
            continue
        if any(kw in lower_name for kw in exclude_keywords):
            continue
        # supported_actions が取得可能な場合は generateContent 対応を確認
        actions = getattr(m, "supported_actions", None)
        if actions and not any("generateContent" in str(a) for a in actions):
            continue
        models.append(short_name)

    # 重複除去しつつ新しい世代・汎用モデルを上位にソート
    unique_models = sorted(
        set(models),
        key=lambda x: (
            0 if "2.5-flash" in x else (1 if "2.5-pro" in x else (2 if "3" in x else 3)),
            x,
        ),
    )
    return unique_models


def match_to_master_factor(raw_name: str, master_skills: list[str]) -> Optional[str]:
    """OCR抽出された因子名を高効率スキルマスタと照合し、対象外因子を除外する。"""
    norm = normalize_skill(raw_name)
    if not norm:
        return None
    master_set = set(master_skills)
    if norm in master_set:
        return norm

    # 〇/○の違いや末尾記号の軽微なOCR誤読をファジー照合（高い一致率のみ許可）
    close = difflib.get_close_matches(norm, master_skills, n=1, cutoff=0.82)
    if close:
        return close[0]
    return None


def extract_factors_with_gemini(
    api_key: str,
    model_name: str,
    uploaded_files: list[Any],
    master_factor_skills: list[str],
) -> tuple[Optional[dict[str, list[dict]]], Optional[str]]:
    """Gemini APIを用いて複数の因子スクリーンショットから6枠（10,11,12,20,21,22）の因子を抽出する。"""
    if not HAS_GENAI:
        return None, "google-genai ライブラリがインストールされていません。"
    if not api_key:
        return None, "Gemini APIキーを入力してください。"
    if not model_name:
        return None, "使用するGeminiモデルを選択または入力してください。"
    if not uploaded_files:
        return None, "因子スクリーンショット画像を1枚以上アップロードしてください。"

    pil_images = []
    for f in uploaded_files:
        f.seek(0)
        img = Image.open(f).convert("RGB")
        pil_images.append(img)

    target_skills_str = "、".join(master_factor_skills)
    prompt = f"""
あなたは『ウマ娘 プリティーダービー』の因子詳細画面を正確に読み取るOCRアシスタントです。
アップロードされた1枚以上のスクリーンショットから、育成に使用する2系統の継承元ウマ娘（合計6個体）の「白因子（スキル因子）」と「星の数（1〜3）」を抽出してください。

【6個体の配置ルール】
- 1系統目：親10（代表ウマ娘1人目）、祖11（親10の継承元1）、祖12（親10の継承元2）
- 2系統目：親20（代表ウマ娘2人目）、祖21（親20の継承元1）、祖22（親20の継承元2）
※画像が1枚ずつ（親10の画面と親20の画面の2枚など）に分かれている場合は、1枚目を1系統目（親10・祖11・祖12）、2枚目を2系統目（親20・祖21・祖22）に割り当ててください。

【抽出対象スキル一覧（このリストに含まれる因子のみ抽出し、それ以外はすべて無視してください）】
{target_skills_str}

【注意事項】
1. 青因子（スピード等）・赤因子（距離・脚質・バ場）・緑因子（固有スキル）は抽出しないでください。
2. 上記の【抽出対象スキル一覧】に該当しない白因子（レース因子や対象外スキル）は出力に含めないでください。
3. 「～の目覚め」因子（右回りの目覚め、左回りの目覚め、春の目覚め、夏の目覚め、秋の目覚め、冬の目覚め）は一覧に含まれているため必ず抽出してください。
4. 各因子の星の数はアイコンの★の個数（1, 2, または 3）を正確に読み取ってください。
""".strip()

    client = genai.Client(api_key=api_key)
    contents = [*pil_images, prompt]

    last_err = ""
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=FactorTreeExtraction,
                ),
            )
            raw_json = response.text
            parsed = FactorTreeExtraction.model_validate_json(raw_json)

            cleaned_tree: dict[str, list[dict]] = {}
            for slot_key in ["parent_10", "grand_11", "grand_12", "parent_20", "grand_21", "grand_22"]:
                items = getattr(parsed, slot_key, [])
                slot_list = []
                seen_in_slot = set()
                for it in items:
                    matched = match_to_master_factor(it.skill_name, master_factor_skills)
                    if matched and matched not in seen_in_slot:
                        seen_in_slot.add(matched)
                        slot_list.append({"skill_name": matched, "stars": int(it.stars)})
                cleaned_tree[slot_key] = slot_list

            return cleaned_tree, None
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * attempt)

    return None, f"Gemini APIによる解析に失敗しました: {last_err}"


# ==============================================================================
# 7. Streamlit UI・アプリケーション本体
# ==============================================================================
def inject_responsive_css() -> None:
    st.markdown(
        """
        <style>
        /* PC・スマートフォン両対応のレスポンシブ調整 */
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            max-width: 1100px;
        }
        /* iOS Safariでの入力フォーカス時自動ズーム防止 */
        input, select, textarea {
            font-size: 16px !important;
        }
        /* スマホでも押しやすいボタンサイズ */
        .stButton > button {
            min-height: 2.6rem;
            border-radius: 8px;
            font-weight: 600;
        }
        /* タブの横スクロール・視認性向上 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 14px;
            border-radius: 6px;
        }
        /* カード表示用スタイル */
        .deck-card-box {
            border: 1px solid rgba(128, 128, 128, 0.3);
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 8px;
            background-color: rgba(128, 128, 128, 0.05);
        }
        .badge-unowned {
            background-color: #d9534f;
            color: white;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: bold;
        }
        .badge-owned {
            background-color: #2e7d32;
            color: white;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: bold;
        }
        .badge-rare {
            background-color: #ef6c00;
            color: white;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: bold;
        }
        .badge-super-rare {
            background-color: #8e24aa;
            color: white;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: bold;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def check_optional_password() -> bool:
    """SecretsにAPP_PASSWORDが設定されている場合のみパスワード認証を要求する。"""
    app_pw = get_secret_or_env("APP_PASSWORD")
    if not app_pw:
        return True
    if st.session_state.get("authenticated", False):
        return True

    st.title("🔒 技能試験サポカ提案システム")
    st.info("アクセスパスワードが設定されています。パスワードを入力してください。")
    pw_input = st.text_input("パスワード", type="password")
    if st.button("ログイン", type="primary"):
        if pw_input == app_pw:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("パスワードが正しくありません。")
    return False


def init_session_state(storage: CloudStateManager) -> None:
    if "master_state" not in st.session_state:
        state_data, msg = storage.load_state()
        st.session_state["master_state"] = state_data
        st.session_state["storage_msg"] = msg

    if "factor_tree" not in st.session_state:
        st.session_state["factor_tree"] = {
            "parent_10": [],
            "grand_11": [],
            "grand_12": [],
            "parent_20": [],
            "grand_21": [],
            "grand_22": [],
        }

    if "gemini_models" not in st.session_state:
        st.session_state["gemini_models"] = []


def persist_and_notify(storage: CloudStateManager, message: str) -> None:
    ok, status_msg = storage.save_state(st.session_state["master_state"], message=message)
    st.session_state["storage_msg"] = status_msg
    if ok:
        st.toast(status_msg, icon="✅")
    else:
        st.error(status_msg)


def main() -> None:
    st.set_page_config(
        page_title="ウマ娘 技能試験サポカ提案システム",
        page_icon="🏆",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_responsive_css()

    if not check_optional_password():
        return

    storage = CloudStateManager()
    init_session_state(storage)

    state = st.session_state["master_state"]
    meta = analyze_master_metadata(state)

    # ===== ヘッダー & クラウド同期バー =====
    st.title("🏆 技能試験 サポートカード提案システム")

    top_col1, top_col2, top_col3 = st.columns([2.2, 1.5, 1.0])
    with top_col1:
        sync_badge = (
            "☁️ クラウド同期中（PC・スマホ共有）"
            if storage.is_cloud_enabled
            else "💾 ローカル保存モード（Secrets未設定）"
        )
        st.caption(f"{sync_badge} ｜ 最終更新: {state.get('updated_at', '-')}")
    with top_col2:
        device_mode = st.radio(
            "操作モード",
            options=["📱 通常／スマホモード", "💻 PCマスタ管理モード"],
            horizontal=True,
            label_visibility="collapsed",
        )
        is_pc_admin = device_mode == "💻 PCマスタ管理モード"
    with top_col3:
        if st.button("🔄 最新データ再読込", use_container_width=True):
            new_state, msg = storage.load_state()
            st.session_state["master_state"] = new_state
            st.session_state["storage_msg"] = msg
            st.toast("最新データを再読込しました。", icon="🔄")
            st.rerun()

    # ===== サイドバー：Gemini API設定 =====
    with st.sidebar:
        st.header("🤖 Gemini API 設定")
        default_api_key = get_secret_or_env("GEMINI_API_KEY")
        api_key_input = st.text_input(
            "Gemini APIキー",
            value=st.session_state.get("gemini_api_key", default_api_key),
            type="password",
            help="Google AI Studio で発行した APIキーを入力します。",
        )
        st.session_state["gemini_api_key"] = api_key_input.strip()

        if st.button("📡 利用可能モデル一覧を取得", use_container_width=True):
            if not st.session_state["gemini_api_key"]:
                st.error("先にAPIキーを入力してください。")
            else:
                with st.spinner("モデル一覧を取得中..."):
                    try:
                        models = fetch_available_gemini_models(st.session_state["gemini_api_key"])
                        st.session_state["gemini_models"] = models
                        if models:
                            st.success(f"{len(models)} 件のモデルを取得しました。")
                        else:
                            st.warning("利用可能なモデルが見つかりませんでした。下の欄にモデルIDを直接入力してください。")
                    except Exception as e:
                        st.error(f"モデル取得エラー: {e}")

        fetched_models = st.session_state.get("gemini_models", [])
        use_manual_model = st.checkbox(
            "モデルIDを直接手入力する",
            value=(len(fetched_models) == 0),
        )
        if use_manual_model or not fetched_models:
            selected_model = st.text_input(
                "使用モデルID",
                value=st.session_state.get("selected_gemini_model", "gemini-2.5-flash"),
                help="例: gemini-2.5-flash, gemini-2.5-pro など",
            ).strip()
        else:
            default_idx = 0
            prev_m = st.session_state.get("selected_gemini_model", "")
            if prev_m in fetched_models:
                default_idx = fetched_models.index(prev_m)
            selected_model = st.selectbox(
                "使用するGeminiモデル",
                options=fetched_models,
                index=default_idx,
            )
        st.session_state["selected_gemini_model"] = selected_model

        st.divider()
        st.markdown("**固定計算条件**")
        st.caption(f"・キャラ同士の相性値: **{FIXED_COMPATIBILITY}**（親倍率 4.00 / 祖倍率 1.90）")
        st.caption(f"・共通GI勝利数: **{FIXED_COMMON_G1}**")
        st.caption(f"・登録サポカ数: **{len(state.get('support_cards', []))}** 枚")
        st.caption(f"・高効率スキル数: **{len(meta['target_high_skills'])}** 種（＋目覚め因子6種）")

    # ===== メインタブ構成 =====
    tab_names = [
        "🧬 1. 因子OCR・継承率",
        "🃏 2. サポカ単体提案",
        "🏆 3. デッキ提案(6枚)",
        "🚫 4. 未所持管理",
    ]
    if is_pc_admin:
        tab_names.append("⚙️ 5. マスタ管理(PC専用)")

    tabs = st.tabs(tab_names)

    # ==========================================================================
    # タブ1: 因子OCR・継承率計算・スキル群A抽出
    # ==========================================================================
    with tabs[0]:
        st.subheader("🧬 因子スクリーンショットOCR & 継承率計算")
        st.caption(
            "親10・祖11・祖12（1系統目）および親20・祖21・祖22（2系統目）の因子を抽出し、"
            "設定閾値未満のスキルを「スキル群A（サポカ確保対象）」として抽出します。"
        )

        with st.expander("📷 スクリーンショットからAI自動抽出（Gemini API）", expanded=True):
            uploaded_imgs = st.file_uploader(
                "因子画面のスクリーンショットを選択（複数枚可・スマホのカメラ/写真対応）",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="factor_img_uploader",
            )
            if st.button("✨ 画像から高効率因子を抽出する", type="primary", use_container_width=True):
                extracted, err = extract_factors_with_gemini(
                    api_key=st.session_state.get("gemini_api_key", ""),
                    model_name=st.session_state.get("selected_gemini_model", ""),
                    uploaded_files=uploaded_imgs or [],
                    master_factor_skills=meta["all_factor_skills"],
                )
                if err:
                    st.error(err)
                elif extracted is not None:
                    st.session_state["factor_tree"] = extracted
                    total_found = sum(len(v) for v in extracted.values())
                    st.success(f"抽出完了！合計 {total_found} 件の高効率スキル因子を反映しました。")

        # 6枠の手動確認・補正UI
        st.markdown("#### 📋 因子ツリー確認・手動補正（10の位が同じ親・祖が直系）")
        slot_defs = [
            ("parent_10", "親10（代表1）"),
            ("grand_11", "祖11（親10の親①）"),
            ("grand_12", "祖12（親10の親②）"),
            ("parent_20", "親20（代表2）"),
            ("grand_21", "祖21（親20の親①）"),
            ("grand_22", "祖22（親20の親②）"),
        ]

        # 2列×3行でPC・スマホ双方で見やすく配置
        for row_pair in [(slot_defs[0], slot_defs[3]), (slot_defs[1], slot_defs[4]), (slot_defs[2], slot_defs[5])]:
            c_left, c_right = st.columns(2)
            for col_box, (s_key, s_label) in zip((c_left, c_right), row_pair):
                with col_box:
                    with st.container(border=True):
                        st.markdown(f"**{s_label}**")
                        current_items = st.session_state["factor_tree"].get(s_key, [])
                        if not current_items:
                            st.caption("（高効率因子なし）")
                        else:
                            for idx_item, item in enumerate(list(current_items)):
                                ic1, ic2, ic3 = st.columns([3.0, 1.3, 0.8])
                                ic1.write(f"・{item['skill_name']}")
                                new_star = ic2.selectbox(
                                    "星",
                                    options=[1, 2, 3],
                                    index=int(item["stars"]) - 1,
                                    format_func=lambda x: f"☆{x}",
                                    key=f"star_{s_key}_{idx_item}",
                                    label_visibility="collapsed",
                                )
                                st.session_state["factor_tree"][s_key][idx_item]["stars"] = new_star
                                if ic3.button("✕", key=f"del_{s_key}_{idx_item}"):
                                    st.session_state["factor_tree"][s_key].pop(idx_item)
                                    st.rerun()

                        # 手動追加フォーム
                        add_c1, add_c2, add_c3 = st.columns([3.0, 1.3, 1.0])
                        add_sk = add_c1.selectbox(
                            "因子追加",
                            options=[""] + meta["all_factor_skills"],
                            key=f"add_sk_{s_key}",
                            label_visibility="collapsed",
                        )
                        add_st = add_c2.selectbox(
                            "星数",
                            options=[3, 2, 1],
                            format_func=lambda x: f"☆{x}",
                            key=f"add_st_{s_key}",
                            label_visibility="collapsed",
                        )
                        if add_c3.button("追加", key=f"btn_add_{s_key}", use_container_width=True):
                            if add_sk:
                                existing = [
                                    x for x in st.session_state["factor_tree"][s_key] if x["skill_name"] != add_sk
                                ]
                                existing.append({"skill_name": add_sk, "stars": int(add_st)})
                                st.session_state["factor_tree"][s_key] = existing
                                st.rerun()

        if st.button("🗑️ 6枠の因子入力をすべてクリア", use_container_width=False):
            st.session_state["factor_tree"] = {k: [] for k, _ in slot_defs}
            st.rerun()

        st.divider()
        # 継承率閾値の設定
        st.markdown("#### 🎯 スキル継承率閾値と「スキル群A」判定")
        threshold_pct = st.slider(
            "因子から取得可とみなす継承率閾値（%）",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.get("threshold_pct", 30.0),
            step=0.5,
            help="最終継承率がこの値以上のスキルは『因子から取得可』、未満のスキルは『スキル群A（サポカ確保対象）』になります。",
        )
        st.session_state["threshold_pct"] = threshold_pct

        df_prob = compute_inheritance_probabilities(st.session_state["factor_tree"], meta)
        df_prob["判定"] = np.where(
            df_prob["最終継承率(%)"] >= threshold_pct,
            "✅ 因子から取得可",
            "📌 スキル群A（サポカ対象）",
        )

        inherited_df = df_prob[df_prob["最終継承率(%)"] >= threshold_pct].copy()
        skill_group_a_df = df_prob[df_prob["最終継承率(%)"] < threshold_pct].copy()
        skill_group_a = set(skill_group_a_df["スキル名"].tolist())
        st.session_state["skill_group_a"] = skill_group_a

        # 因子由来の希少・超希少スキル集計
        inh_rare_df = inherited_df[inherited_df["希少区分"] == "希少"]
        inh_super_rare_df = inherited_df[inherited_df["希少区分"] == "超希少"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("因子から取得可（閾値以上）", f"{len(inherited_df)} 種")
        m2.metric("スキル群A（閾値未満）", f"{len(skill_group_a_df)} 種")
        m3.metric("因子継承の希少スキル", f"{len(inh_rare_df)} 個")
        m4.metric("因子継承の超希少スキル", f"{len(inh_super_rare_df)} 個")

        if len(inh_rare_df) > 0 or len(inh_super_rare_df) > 0:
            rare_names = [f"[希少] {s}" for s in inh_rare_df["スキル名"]] + [
                f"[超希少] {s}" for s in inh_super_rare_df["スキル名"]
            ]
            st.success("🌟 **因子から継承できる希少・超希少スキル**: " + "、".join(rare_names))

        view_filter = st.radio(
            "表示フィルタ",
            options=["すべて表示", "因子から取得可のみ", "スキル群A（閾値未満）のみ"],
            horizontal=True,
        )
        disp_prob = df_prob
        if view_filter == "因子から取得可のみ":
            disp_prob = inherited_df
        elif view_filter == "スキル群A（閾値未満）のみ":
            disp_prob = skill_group_a_df

        st.dataframe(
            disp_prob.drop(columns=["継承確率"]),
            use_container_width=True,
            hide_index=True,
        )

    # 以降タブ用の共通変数
    skill_group_a = st.session_state.get("skill_group_a", set(meta["target_high_skills"]))
    all_charas = sorted({c["chara_name"] for c in state.get("support_cards", [])})

    # ==========================================================================
    # タブ2: サポートカード単体提案
    # ==========================================================================
    with tabs[1]:
        st.subheader("🃏 サポートカード単体提案")
        st.caption(
            f"現在のスキル群A（**{len(skill_group_a)} 種**）を効率よく獲得できるサポートカードをランキング表示します。"
            "（上位レアスキル所持時は下位ノーマル2個分としてカウント）"
        )

        sc1, sc2 = st.columns(2)
        with sc1:
            single_mode_label = st.radio(
                "優先順位モード（単体提案）",
                options=[
                    "スキル群Aの量を優先（獲得数 → 希少スキル数 → SP効率合計）",
                    "高効率外スキルの少なさを優先（重み付きスコア → 希少スキル数 → SP効率合計）",
                ],
                key="single_mode_radio",
            )
            single_mode = (
                "skill_a_volume"
                if single_mode_label.startswith("スキル群Aの量を優先")
                else "noise_min_weighted"
            )
        with sc2:
            single_excluded = set(
                st.multiselect(
                    "除外キャラクター（未指定可）",
                    options=all_charas,
                    key="single_excluded_charas",
                )
            )
            f_sub1, f_sub2 = st.columns(2)
            single_types = f_sub1.multiselect(
                "練習種別絞り込み（未指定で全種別）",
                options=TRAINING_TYPES,
                key="single_filter_types",
            )
            include_unowned_single = f_sub2.checkbox(
                "未所持フラグのカードも表示",
                value=True,
                key="single_include_unowned",
            )

        df_single = rank_single_support_cards(
            state=state,
            meta=meta,
            skill_group_a=skill_group_a,
            mode=single_mode,
            excluded_charas=single_excluded,
            include_unowned=include_unowned_single,
            filter_types=single_types or None,
        )

        if df_single.empty:
            st.warning("条件に一致し、スキル群Aを獲得できるサポートカードがありません。")
        else:
            st.info(f"該当サポートカード: **{len(df_single)} 枚**（上位から表示）")
            st.dataframe(
                df_single.drop(columns=["uid"]),
                use_container_width=True,
                hide_index=True,
            )

            # 上位カードの未所持フラグ即時切替エクスパンダ
            with st.expander("⚡ 上位候補カードの未所持フラグをここで切り替える"):
                top_n_cards = df_single.head(20).to_dict("records")
                card_map_by_uid = {c["uid"]: c for c in state["support_cards"]}
                for r in top_n_cards:
                    c_obj = card_map_by_uid.get(r["uid"])
                    if not c_obj:
                        continue
                    row_c1, row_c2 = st.columns([4, 1.3])
                    status_tag = "🚫 未所持" if c_obj.get("unowned") else "✅ 所持"
                    row_c1.write(
                        f"**{r['順位']}位** [{c_obj['rarity']}/{c_obj['training_type']}] "
                        f"**{c_obj['chara_name']}**（ID:{c_obj['distinguish_id']}） ｜ "
                        f"群A:{r['スキル群A獲得数']} / スコア:{r['重み付きスコア']} ｜ 現在: {status_tag}"
                    )
                    btn_label = "所持に戻す" if c_obj.get("unowned") else "未所持にする"
                    if row_c2.button(btn_label, key=f"toggle_single_{c_obj['uid']}", use_container_width=True):
                        c_obj["unowned"] = not c_obj.get("unowned", False)
                        persist_and_notify(storage, f"Toggle unowned: {c_obj['uid']}")
                        st.rerun()

    # ==========================================================================
    # タブ3: デッキ提案（6枚最適化）
    # ==========================================================================
    with tabs[2]:
        st.subheader("🏆 デッキ提案（6枚編成最適化）")
        st.caption(
            "同一キャラクター重複禁止・未所持サポカ最大1枚（レンタル枠）・レアスキル2個換算（上限2個）の制約下で"
            "最適な6枚デッキを探索します。"
        )

        dk_col1, dk_col2 = st.columns(2)
        with dk_col1:
            deck_mode_label = st.radio(
                "優先順位モード（デッキ提案）",
                options=[
                    "スキル群Aの量を優先（獲得数 → 希少スキル数 → SP効率合計）",
                    "高効率外スキルの少なさを優先（重み付きスコア → 希少スキル数 → SP効率合計）",
                ],
                key="deck_mode_radio",
            )
            deck_mode = (
                "skill_a_volume"
                if deck_mode_label.startswith("スキル群Aの量を優先")
                else "noise_min_weighted"
            )

            deck_excluded = set(
                st.multiselect(
                    "除外キャラクター（未指定可）",
                    options=all_charas,
                    key="deck_excluded_charas",
                )
            )

        with dk_col2:
            # 必須サポカ選択肢
            card_options = {
                c["uid"]: f"[{c['rarity']}/{c['training_type']}] {c['chara_name']} (ID:{c['distinguish_id']})"
                + (" [未所持]" if c.get("unowned") else "")
                for c in state.get("support_cards", [])
            }
            required_uids = set(
                st.multiselect(
                    "必須サポートカード指定（未指定可・最大6枚）",
                    options=list(card_options.keys()),
                    format_func=lambda u: card_options.get(u, u),
                    key="deck_required_uids",
                )
            )
            top_k_decks = st.number_input(
                "提案デッキ候補数",
                min_value=1,
                max_value=10,
                value=3,
                step=1,
                key="deck_top_k",
            )

        # 練習種別ごとの枚数指定
        st.markdown("**練習種別ごとの編成枚数指定（未指定可）**")
        t_cols = st.columns(len(TRAINING_TYPES))
        type_counts: dict[str, Optional[int]] = {}
        for idx_t, t_name in enumerate(TRAINING_TYPES):
            val_str = t_cols[idx_t].selectbox(
                t_name,
                options=["指定なし", "0", "1", "2", "3", "4", "5", "6"],
                key=f"type_cnt_{t_name}",
            )
            type_counts[t_name] = None if val_str == "指定なし" else int(val_str)

        if st.button("🚀 最適デッキを提案する", type="primary", use_container_width=True):
            with st.spinner("数理最適化エンジンで最適6枚デッキを探索中..."):
                decks, err_msg = solve_optimal_decks(
                    state=state,
                    meta=meta,
                    skill_group_a=skill_group_a,
                    mode=deck_mode,
                    excluded_charas=deck_excluded,
                    required_uids=required_uids,
                    type_counts=type_counts,
                    top_k=int(top_k_decks),
                )
                st.session_state["proposed_decks"] = decks
                st.session_state["proposed_decks_err"] = err_msg

        err_msg = st.session_state.get("proposed_decks_err")
        proposed_decks = st.session_state.get("proposed_decks", [])

        if err_msg:
            st.error(err_msg)
        elif proposed_decks:
            # 因子継承分の希少・超希少スキル数も併記して全体像を可視化
            df_prob_cur = compute_inheritance_probabilities(st.session_state["factor_tree"], meta)
            th_cur = st.session_state.get("threshold_pct", 30.0)
            inh_cur = df_prob_cur[df_prob_cur["最終継承率(%)"] >= th_cur]
            inh_rare_cnt = int((inh_cur["希少区分"] == "希少").sum())
            inh_super_rare_cnt = int((inh_cur["希少区分"] == "超希少").sum())

            for d in proposed_decks:
                with st.container(border=True):
                    st.markdown(f"### 🥇 第 {d['rank']} 候補デッキ")
                    dm1, dm2, dm3, dm4, dm5 = st.columns(5)
                    dm1.metric("スキル群A獲得数", f"{d['group_a_total']} 個")
                    dm2.metric("重み付きスコア", f"{d['weighted_score']} 点")
                    dm3.metric("SP効率合計(群A)", f"{d['eff_sum_a']:.2f}")
                    dm4.metric(
                        "希少スキル(デッキ/因子)",
                        f"{d['rare_a_count']}個 / {inh_rare_cnt}個",
                        help=f"デッキ全体(群A外含む)の希少スキル: {d['rare_all_count']}個",
                    )
                    dm5.metric(
                        "超希少スキル(デッキ/因子)",
                        f"{d['super_rare_a_count']}個 / {inh_super_rare_cnt}個",
                        help=f"デッキ全体(群A外含む)の超希少スキル: {d['super_rare_all_count']}個",
                    )

                    # 6枚カードを2列×3行で表示
                    cards_6 = d["cards"]
                    for r_i in range(0, 6, 2):
                        cc1, cc2 = st.columns(2)
                        for col_c, c_item in zip((cc1, cc2), cards_6[r_i : r_i + 2]):
                            u_badge = (
                                '<span class="badge-unowned">レンタル(未所持)</span>'
                                if c_item.get("unowned")
                                else '<span class="badge-owned">所持</span>'
                            )
                            req_badge = (
                                ' <span class="badge-rare">必須指定</span>'
                                if c_item["uid"] in required_uids
                                else ""
                            )
                            c_contrib = meta["card_contrib"].get(c_item["uid"], {})
                            c_a_sk = [
                                (f"{meta['skill_to_rare'][s]}(→{s}×2)" if u == 2 else s)
                                for s, u in c_contrib.items()
                                if s in skill_group_a
                            ]
                            noise_c = meta["card_noise_count"].get(c_item["uid"], 0)
                            col_c.markdown(
                                f"""
                                <div class="deck-card-box">
                                    <div><strong>[{c_item['rarity']} / {c_item['training_type']}] {c_item['chara_name']}</strong> (ID:{c_item['distinguish_id']}) {u_badge}{req_badge}</div>
                                    <div style="font-size:0.85rem; margin-top:4px;">
                                        スキル群A({sum(u for s, u in c_contrib.items() if s in skill_group_a)}個): {', '.join(c_a_sk) if c_a_sk else 'なし'}<br>
                                        高効率外スキル: {noise_c}個
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    with st.expander(f"📊 第 {d['rank']} 候補デッキの獲得スキル詳細一覧"):
                        st.write(
                            "**獲得スキル群A内訳（レアスキル2個換算・上限2個）**: "
                            + ("、".join(d["acquired_a_details"]) if d["acquired_a_details"] else "なし")
                        )
                        st.write(
                            "**デッキで獲得できる希少・超希少スキル**: "
                            + ("、".join(d["rare_skills_in_deck"]) if d["rare_skills_in_deck"] else "なし")
                        )

    # ==========================================================================
    # タブ4: 未所持フラグ管理
    # ==========================================================================
    with tabs[3]:
        st.subheader("🚫 未所持サポートカード管理")
        st.caption(
            "未所持フラグがONのカードは、デッキ提案時に「レンタル枠として最大1枚まで」使用されます。"
            "PC・スマートフォンどちらから変更してもクラウドへ即座に保存されます。"
        )

        unowned_cards = [c for c in state.get("support_cards", []) if c.get("unowned", False)]
        st.markdown(f"#### 📋 現在の未所持フラグ一覧（**{len(unowned_cards)} 枚**）")

        if not unowned_cards:
            st.info("現在、未所持フラグが付いているサポートカードはありません。")
        else:
            df_unowned = pd.DataFrame(
                [
                    {
                        "レアリティ": c["rarity"],
                        "練習種別": c["training_type"],
                        "キャラクター名": c["chara_name"],
                        "区別ID": c["distinguish_id"],
                        "所持スキル数": len(c.get("skills", [])),
                    }
                    for c in unowned_cards
                ]
            )
            st.dataframe(df_unowned, use_container_width=True, hide_index=True)

            if st.button("🔓 未所持フラグをすべて解除する", use_container_width=False):
                for c in state["support_cards"]:
                    c["unowned"] = False
                persist_and_notify(storage, "Clear all unowned flags")
                st.rerun()

        st.divider()
        st.markdown("#### 🔍 サポートカード検索 & 未所持フラグ切替")
        s_col1, s_col2, s_col3 = st.columns([2.5, 1.2, 1.2])
        kw_search = s_col1.text_input("キャラクター名・スキル名で検索", key="unowned_kw")
        r_filter = s_col2.multiselect("レアリティ", options=RARITIES, key="unowned_r_filter")
        t_filter = s_col3.multiselect("練習種別", options=TRAINING_TYPES, key="unowned_t_filter")

        filtered_cards = []
        for c in state.get("support_cards", []):
            if r_filter and c["rarity"] not in r_filter:
                continue
            if t_filter and c["training_type"] not in t_filter:
                continue
            if kw_search:
                kw_norm = normalize_skill(kw_search)
                in_chara = kw_search in c["chara_name"]
                in_sk = any(kw_norm in s for s in c.get("skills", []))
                if not (in_chara or in_sk):
                    continue
            filtered_cards.append(c)

        st.caption(f"検索結果: {len(filtered_cards)} 枚（最大50件まで表示）")
        for c in filtered_cards[:50]:
            fc1, fc2 = st.columns([4.0, 1.2])
            is_uo = c.get("unowned", False)
            badge = "🚫 未所持" if is_uo else "✅ 所持"
            fc1.write(
                f"[{c['rarity']} / {c['training_type']}] **{c['chara_name']}** (ID:{c['distinguish_id']}) ｜ {badge}"
            )
            btn_txt = "所持に変更" if is_uo else "未所持に設定"
            if fc2.button(btn_txt, key=f"uo_btn_{c['uid']}", use_container_width=True):
                c["unowned"] = not is_uo
                persist_and_notify(storage, f"Toggle unowned: {c['uid']}")
                st.rerun()

    # ==========================================================================
    # タブ5: PC専用マスタ管理（高効率スキル追加・サポカ追加・Excel一括更新）
    # ==========================================================================
    if is_pc_admin:
        with tabs[4]:
            st.subheader("⚙️ マスタ管理（PC専用）")
            st.caption("ここで追加・更新した内容は、自動的にクラウド（またはローカル）へ保存され、スマホ側にも反映されます。")

            m_sub1, m_sub2, m_sub3 = st.tabs(
                ["➕ 高効率スキルの追加", "🃏 サポートカードの追加", "📁 Excel一括更新・バックアップ"]
            )

            # --- 5-1. 高効率スキル追加 ---
            with m_sub1:
                st.markdown("#### 高効率スキルマスタへの新規追加・更新")
                with st.form("add_high_skill_form"):
                    hs_name = st.text_input("スキル名（例: 影打, 垂れウマ回避 など）")
                    hs_c1, hs_c2 = st.columns(2)
                    hs_eval = hs_c1.number_input("評価点", min_value=0.0, value=529.0, step=1.0)
                    hs_eff = hs_c2.number_input("SP効率", min_value=0.0, value=5.000, step=0.001, format="%.3f")
                    submitted_hs = st.form_submit_button("高効率スキルを登録する", type="primary")

                    if submitted_hs:
                        norm_hs = normalize_skill(hs_name)
                        if not norm_hs:
                            st.error("スキル名を入力してください。")
                        else:
                            h_list = state.get("high_efficiency_skills", [])
                            updated = False
                            for item in h_list:
                                if item["skill_name"] == norm_hs:
                                    item["eval_point"] = round(float(hs_eval), 2)
                                    item["sp_efficiency"] = round(float(hs_eff), 4)
                                    updated = True
                                    break
                            if not updated:
                                h_list.append(
                                    {
                                        "skill_name": norm_hs,
                                        "eval_point": round(float(hs_eval), 2),
                                        "sp_efficiency": round(float(hs_eff), 4),
                                    }
                                )
                            state["high_efficiency_skills"] = h_list
                            persist_and_notify(storage, f"Add/Update high efficiency skill: {norm_hs}")
                            st.rerun()

                st.markdown("#### 登録済み高効率スキル一覧（希少区分・サポカ枚数付き）")
                df_h_view = pd.DataFrame(
                    [
                        {
                            "スキル名": h["skill_name"],
                            "評価点": h["eval_point"],
                            "SP効率": h["sp_efficiency"],
                            "対応レアスキル": meta["skill_to_rare"].get(h["skill_name"], "-"),
                            "取得可能サポカ枚数": meta["skill_holder_counts"].get(h["skill_name"], "-"),
                            "希少区分": meta["rarity_tier"].get(h["skill_name"], "因子専用"),
                        }
                        for h in state.get("high_efficiency_skills", [])
                    ]
                )
                st.dataframe(df_h_view, use_container_width=True, hide_index=True)

            # --- 5-2. サポートカード追加 ---
            with m_sub2:
                st.markdown("#### 新規サポートカードの追加")
                with st.form("add_card_form"):
                    ac1, ac2, ac3, ac4 = st.columns([1, 1.2, 2.0, 1])
                    new_rarity = ac1.selectbox("レアリティ", options=RARITIES)
                    new_type = ac2.selectbox("練習種別", options=TRAINING_TYPES)
                    new_chara = ac3.text_input("キャラクター名（例: ビリーヴ）")
                    new_dist_id = ac4.number_input("区別ID", min_value=1, value=1, step=1)

                    new_skills_raw = st.text_area(
                        "取得スキル一覧（改行・カンマ・読点区切りで入力。ヒント＋イベントスキルすべて）",
                        height=120,
                        placeholder="例:\nコーナー加速○\nスプリントギア\n短距離直線○\n紫電円刃",
                    )
                    new_unowned = st.checkbox("未所持フラグをONにして登録する", value=False)
                    submitted_card = st.form_submit_button("サポートカードを追加する", type="primary")

                    if submitted_card:
                        chara_clean = new_chara.strip()
                        if not chara_clean:
                            st.error("キャラクター名を入力してください。")
                        else:
                            parts = re.split(r"[\n,、]+", new_skills_raw)
                            clean_skills = []
                            for p_sk in parts:
                                ns = normalize_skill(p_sk)
                                if ns and ns not in clean_skills:
                                    clean_skills.append(ns)

                            new_uid = f"{new_rarity}_{new_type}_{chara_clean}_{int(new_dist_id)}"
                            c_list = state.get("support_cards", [])
                            if any(c["uid"] == new_uid for c in c_list):
                                st.error(
                                    f"同じキーのカード（{new_uid}）が既に存在します。区別IDを増やして登録してください。"
                                )
                            else:
                                c_list.append(
                                    {
                                        "uid": new_uid,
                                        "rarity": new_rarity,
                                        "training_type": new_type,
                                        "chara_name": chara_clean,
                                        "distinguish_id": int(new_dist_id),
                                        "skills": clean_skills,
                                        "unowned": bool(new_unowned),
                                    }
                                )
                                state["support_cards"] = c_list
                                persist_and_notify(storage, f"Add support card: {new_uid}")
                                st.rerun()

            # --- 5-3. Excel一括更新・JSONバックアップ ---
            with m_sub3:
                st.markdown("#### Excelファイルからの一括更新")
                st.caption(
                    "新しいサポートカード一覧Excelをアップロードする際、既存の『未所持フラグ』は自動的に引き継がれます。"
                )

                up_card_xlsx = st.file_uploader(
                    "サポートカード一覧Excel（umamusume_support_skills_verified.xlsx 等）",
                    type=["xlsx"],
                    key="up_card_xlsx",
                )
                if up_card_xlsx and st.button("サポカ一覧Excelを反映する", type="primary"):
                    old_unowned = {
                        c["uid"]: c.get("unowned", False) for c in state.get("support_cards", [])
                    }
                    new_cards = parse_support_cards_excel(up_card_xlsx)
                    for nc in new_cards:
                        if nc["uid"] in old_unowned:
                            nc["unowned"] = old_unowned[nc["uid"]]
                    state["support_cards"] = new_cards
                    persist_and_notify(storage, "Bulk update support cards from Excel")
                    st.rerun()

                up_high_xlsx = st.file_uploader(
                    "高効率スキル一覧Excel（高効率スキル一覧.xlsx）",
                    type=["xlsx"],
                    key="up_high_xlsx",
                )
                if up_high_xlsx and st.button("高効率スキルExcelを反映する"):
                    state["high_efficiency_skills"] = parse_high_efficiency_excel(up_high_xlsx)
                    persist_and_notify(storage, "Bulk update high efficiency skills from Excel")
                    st.rerun()

                up_hier_xlsx = st.file_uploader(
                    "スキル階層構造Excel（skills.xlsx）",
                    type=["xlsx"],
                    key="up_hier_xlsx",
                )
                if up_hier_xlsx and st.button("スキル階層構造Excelを反映する"):
                    state["normal_to_rare"] = parse_skills_hierarchy_excel(up_hier_xlsx)
                    persist_and_notify(storage, "Bulk update skill hierarchy from Excel")
                    st.rerun()

                st.divider()
                st.markdown("#### バックアップ（JSONダウンロード / 復元）")
                json_bytes = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")
                st.download_button(
                    label="📥 現在のマスタ状態（JSON）をダウンロード",
                    data=json_bytes,
                    file_name=f"umamusume_master_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                )


if __name__ == "__main__":
    main()
