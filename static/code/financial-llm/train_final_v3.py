#!/usr/bin/env python3
"""
기업 재무 예측 모델 V3 (Information Leakage 방지 버전)

주요 변경사항:
1. Regression Head: reason_start_pos 사용 (정답 못 봄)
2. LM Head: 전체 시퀀스 학습 (정답 보고 설명 생성)
3. 추론 시 2-stage: Regression → LM 생성

사용법:
    CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29505 train_final_v3.py \
        --train_path ./final_data/train.parquet \
        --val_path ./final_data/val.parquet \
        --epochs 10 --batch_size 4 --grad_accum 4
"""

import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from typing import Dict, List, Optional, Tuple
from collections import Counter
import json
import warnings
import argparse
import shutil
from datetime import datetime

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

warnings.filterwarnings('ignore')

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, TaskType, get_peft_model


# =============================================================================
# Config
# =============================================================================

class Config:
    MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
    MAX_LENGTH = 2048
    
    MAX_PROMPT_TOKENS = 800
    MAX_REASONING_TOKENS = 1500
    
    BATCH_SIZE = 4
    GRADIENT_ACCUMULATION = 4
    EPOCHS = 10
    WARMUP_RATIO = 0.1
    
    LR_LM = 5e-6
    LR_HEAD = 1e-4
    
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    
    # 타겟 정의 (23개)
    TARGET_COLS = [
        "매출액_t1", "매출원가_t1", "영업이익_t1", "당기순이익_t1", "세전순이익_t1",
        "판매비와관리비_t1", "이자비용_t1", "영업외수익_t1", "영업외비용_t1",
        "총자산_t1", "유동자산_t1", "당좌자산_t1", "현금및현금성자산_t1",
        "유형자산_t1", "재고자산_t1", "무형자산_t1",
        "총자본_t1", "자본금_t1", "이익잉여금_t1",
        "부채총계_t1", "장기차입금_t1", "단기차입금_t1",
        "영업활동현금흐름_t1",
    ]
    
    CURRENT_COLS = [col.replace('_t1', '_t') for col in TARGET_COLS]
    NUM_TARGETS = 23
    
    TARGET_TYPES = [
        'rate', 'cost_ratio', 'margin', 'margin', 'margin',
        'cost_ratio', 'cost_ratio', 'cost_ratio', 'cost_ratio',
        'rate', 'rate', 'rate', 'rate', 'rate', 'rate', 'rate',
        'rate', 'rate', 'rate',
        'rate', 'rate', 'rate',
        'cf_ratio',
    ]
    
    TARGET_WEIGHTS = [
        2.0, 1.0, 2.0, 1.5, 1.0, 1.0, 0.5, 0.5, 0.5,
        1.5, 1.0, 0.8, 1.0, 0.8, 0.8, 0.5,
        1.5, 0.5, 1.0,
        1.5, 0.8, 0.8,
        1.2,
    ]
    
    TARGET_NAMES = [
        "매출액", "매출원가", "영업이익", "당기순이익", "세전순이익",
        "판관비", "이자비용", "영업외수익", "영업외비용",
        "총자산", "유동자산", "당좌자산", "현금성자산",
        "유형자산", "재고자산", "무형자산",
        "총자본", "자본금", "이익잉여금",
        "부채총계", "장기차입금", "단기차입금",
        "영업CF",
    ]
    
    MAX_CHANGE_RATE = 200.0
    MAX_MARGIN_RATE = 50.0
    MAX_COST_RATIO = 150.0
    MAX_CF_RATIO = 50.0
    MIN_DENOMINATOR = 1e7
    
    # Loss 가중치
    LAMBDA_REG = 1.0
    LAMBDA_RISK = 0.3
    LAMBDA_LM = 0.5
    
    REG_LOSS_BETA = 0.2
    MLP_HIDDEN_DIM = 1024
    
    RISK_CLASSES = ["정상", "주의", "경고", "위험"]
    NUM_RISK_CLASSES = 4
    
    USE_CLASS_WEIGHTS = True
    
    EARLY_STOPPING_PATIENCE = 3
    EARLY_STOPPING_MIN_DELTA = 0.001
    
    SAVE_DIR = "./checkpoints_v3"
    LOG_DIR = "./logs_v3"


# =============================================================================
# 유틸리티 함수
# =============================================================================

def calc_safe_change_rate(current: float, future: float,
                          min_denom: float = 1e7,
                          max_rate: float = 200.0) -> float:
    denom = max(abs(float(current)), float(min_denom))
    rate = (float(future) - float(current)) / denom * 100.0
    return float(np.clip(rate, -max_rate, max_rate))


def calc_ratio_to_revenue(value: float, revenue: float,
                          max_ratio: float = 50.0,
                          allow_negative: bool = True) -> float:
    if abs(revenue) < 1e6:
        return 0.0
    ratio = float(value) / float(revenue) * 100.0
    if allow_negative:
        return float(np.clip(ratio, -max_ratio, max_ratio))
    else:
        return float(np.clip(ratio, 0, max_ratio))


def ddp_setup():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, local_rank
    return False, 0


def is_main_process():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def format_money(val):
    if pd.isna(val) or val is None or val == 0:
        return "0원"
    val = float(val)
    abs_val = abs(val)
    sign = "" if val >= 0 else "마이너스 "
    if abs_val >= 1e12:
        return f"{sign}{abs_val/1e12:.1f}조원"
    elif abs_val >= 1e8:
        return f"{sign}{abs_val/1e8:.1f}억원"
    elif abs_val >= 1e4:
        return f"{sign}{abs_val/1e4:.0f}만원"
    return f"{sign}{abs_val:,.0f}원"


def safe_get(row, key, default=0):
    val = row.get(key, default)
    if pd.isna(val) or val is None:
        return default
    return val


def truncate_to_tokens(text: str, tokenizer, max_tokens: int) -> str:
    if not text:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=False)


def truncate_text(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars-3] + "..."


def weighted_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor,
                            weights: torch.Tensor, beta: float = 0.2) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    loss = loss * weights.view(1, -1).to(loss.device, loss.dtype)
    return loss.mean()


def detect_available_targets(df, target_cols):
    available = []
    indices = []
    for i, col in enumerate(target_cols):
        if col in df.columns:
            available.append(col)
            indices.append(i)
    return available, indices


# =============================================================================
# 위기 진단
# =============================================================================

def analyze_risk_factors_current_only(row) -> Tuple[str, List[str], int]:
    risk_factors = []
    risk_scores = []
    
    debt_ratio = safe_get(row, '부채비율_t', 0)
    if debt_ratio > 400:
        risk_factors.append(f"부채비율 {debt_ratio:.0f}%로 매우 높음")
        risk_scores.append(3)
    elif debt_ratio > 200:
        risk_factors.append(f"부채비율 {debt_ratio:.0f}%로 재무 부담")
        risk_scores.append(2)
    elif debt_ratio > 150:
        risk_scores.append(1)
    
    op_margin = safe_get(row, '영업이익률_t', 0)
    if op_margin < -10:
        risk_factors.append(f"영업이익률 {op_margin:.1f}%로 심각한 적자")
        risk_scores.append(3)
    elif op_margin < 0:
        risk_factors.append(f"영업이익률 {op_margin:.1f}%로 영업적자")
        risk_scores.append(2)
    elif op_margin < 3:
        risk_scores.append(1)
    
    current_ratio = safe_get(row, '유동비율_t', 0)
    if current_ratio > 0 and current_ratio < 50:
        risk_factors.append(f"유동비율 {current_ratio:.0f}%로 유동성 위기")
        risk_scores.append(3)
    elif current_ratio > 0 and current_ratio < 100:
        risk_scores.append(2)
    
    interest_coverage = safe_get(row, '이자보상배율_t', 0)
    if interest_coverage != 0 and interest_coverage < 1:
        risk_factors.append(f"이자보상배율 {interest_coverage:.1f}배로 이자 지급능력 부족")
        risk_scores.append(3)
    elif interest_coverage != 0 and interest_coverage < 2:
        risk_scores.append(2)
    
    loan_dep = safe_get(row, '차입금의존도_t', 0)
    if loan_dep > 50:
        risk_scores.append(2)
    elif loan_dep > 30:
        risk_scores.append(1)
    
    roa = safe_get(row, 'ROA_t', 0)
    if roa < -5:
        risk_scores.append(2)
    elif roa < 0:
        risk_scores.append(1)
    
    op_cf = safe_get(row, '영업활동현금흐름_t', 0)
    if op_cf < 0:
        risk_factors.append("영업현금흐름 음수")
        risk_scores.append(1)
    
    total_score = sum(risk_scores)
    severe_count = sum(1 for s in risk_scores if s >= 3)
    
    if total_score >= 8 or severe_count >= 2:
        risk_level = "위험"
    elif total_score >= 5 or severe_count >= 1:
        risk_level = "경고"
    elif total_score >= 2:
        risk_level = "주의"
    else:
        risk_level = "정상"
    
    return risk_level, risk_factors, total_score


def get_risk_class(risk_level: str) -> int:
    return {"정상": 0, "주의": 1, "경고": 2, "위험": 3}.get(risk_level, 0)


# =============================================================================
# 프롬프트 생성 (현재 정보만 - Regression용)
# =============================================================================

def build_base_prompt(row, max_chars: int = 2000) -> str:
    """현재(t) 정보만 포함한 기본 프롬프트"""
    if isinstance(row, pd.Series):
        row = row.to_dict()
    
    sections = []
    
    company_name = str(safe_get(row, '업체명_t', '해당 기업'))[:20]
    industry = str(safe_get(row, '업종_t', '제조업'))[:15]
    size = str(safe_get(row, '기업규모_t', '중소기업'))[:10]
    fiscal_year = safe_get(row, '회계연도_t', '')
    
    intro = f"{company_name}은(는) {industry} 업종의 {size}이다."
    sections.append(intro)
    
    revenue = safe_get(row, '매출액_t', 0)
    op_profit = safe_get(row, '영업이익_t', 0)
    net_income = safe_get(row, '당기순이익_t', 0)
    total_assets = safe_get(row, '총자산_t', 0)
    total_equity = safe_get(row, '총자본_t', 0)
    total_debt = safe_get(row, '부채총계_t', 0)
    
    finance = f"\n{fiscal_year}년 재무: "
    finance += f"매출 {format_money(revenue)}, "
    finance += f"영업이익 {format_money(op_profit)}, "
    finance += f"순이익 {format_money(net_income)}. "
    finance += f"자산 {format_money(total_assets)}, "
    finance += f"자본 {format_money(total_equity)}, "
    finance += f"부채 {format_money(total_debt)}."
    sections.append(finance)
    
    debt_ratio = safe_get(row, '부채비율_t', 0)
    op_margin = safe_get(row, '영업이익률_t', 0)
    roa = safe_get(row, 'ROA_t', 0)
    current_ratio = safe_get(row, '유동비율_t', 0)
    
    ratio_text = f"\n재무비율: 부채비율 {debt_ratio:.1f}%, 영업이익률 {op_margin:.1f}%, ROA {roa:.1f}%, 유동비율 {current_ratio:.1f}%."
    sections.append(ratio_text)
    
    external = str(safe_get(row, 'external_context', ''))
    if external and len(external) > 20:
        bsi_match = re.search(r'BSI[^\d]*(\d+\.?\d*)', external)
        if bsi_match:
            sections.append(f"\n외부환경: BSI {float(bsi_match.group(1)):.0f}.")
    
    sections.append(f"\n\n위 정보로 {company_name}의 내년 실적을 전망하라.")
    
    return truncate_text("".join(sections), max_chars)


# =============================================================================
# Reasoning 생성 (예측값 포함 - LM 학습용)
# =============================================================================

def build_reasoning_with_predictions(row, pred_dict: Dict[str, float],
                                      risk_factors: List[str],
                                      max_chars: int = 4000) -> str:
    """예측값을 포함한 Reasoning 생성 (LM 학습용)"""
    
    if isinstance(row, pd.Series):
        row = row.to_dict()
    
    company = safe_get(row, '업체명_t', '해당 기업')
    industry = safe_get(row, '업종_t', '제조업')
    size = safe_get(row, '기업규모_t', '중소기업')
    
    debt_ratio = safe_get(row, '부채비율_t', 0)
    op_margin = safe_get(row, '영업이익률_t', 0)
    current_ratio = safe_get(row, '유동비율_t', 0)
    roa = safe_get(row, 'ROA_t', 0)
    
    sections = []
    
    # =================================================================
    # 섹션 1: 예측 결과 요약 (핵심!)
    # =================================================================
    sec1 = f"""## 1. 예측 결과 요약
[재무상태표]
- 총자산: {pred_dict.get('총자산', 0):+.1f}%
- 총자본: {pred_dict.get('총자본', 0):+.1f}%
- 부채총계: {pred_dict.get('부채총계', 0):+.1f}%
- 유동자산: {pred_dict.get('유동자산', 0):+.1f}%

[손익계산서]
- 매출액: {pred_dict.get('매출액', 0):+.1f}%
- 영업이익률: {pred_dict.get('영업이익', 0):.1f}%
- 당기순이익률: {pred_dict.get('당기순이익', 0):.1f}%"""
    sections.append(sec1)
    
    # =================================================================
    # 섹션 2: 현재 재무 상태 진단
    # =================================================================
    if debt_ratio > 400:
        debt_status, debt_comment = "매우 위험", "과도한 부채로 재무 압박이 심각함"
    elif debt_ratio > 200:
        debt_status, debt_comment = "주의", "부채 부담이 높은 편임"
    elif debt_ratio > 100:
        debt_status, debt_comment = "보통", "적정 수준의 부채비율 유지"
    else:
        debt_status, debt_comment = "양호", "안정적인 재무구조"
    
    if op_margin > 10:
        profit_status, profit_comment = "우수", "높은 수익성 유지"
    elif op_margin > 5:
        profit_status, profit_comment = "양호", "적정 수익성 확보"
    elif op_margin > 0:
        profit_status, profit_comment = "보통", "낮은 수익성"
    else:
        profit_status, profit_comment = "적자", "영업손실 발생 중"
    
    if current_ratio > 200:
        liquid_status, liquid_comment = "우수", "충분한 유동성 확보"
    elif current_ratio > 100:
        liquid_status, liquid_comment = "양호", "적정 유동성 유지"
    elif current_ratio > 50:
        liquid_status, liquid_comment = "주의", "유동성 부족 우려"
    else:
        liquid_status, liquid_comment = "위험", "심각한 유동성 부족"
    
    sec2 = f"""## 2. 현재 재무 상태 진단
- 부채비율: {debt_ratio:.0f}% [{debt_status}] - {debt_comment}
- 영업이익률: {op_margin:.1f}% [{profit_status}] - {profit_comment}
- 유동비율: {current_ratio:.0f}% [{liquid_status}] - {liquid_comment}
- ROA: {roa:.1f}%"""
    sections.append(sec2)
    
    # =================================================================
    # 섹션 3: 예측 근거
    # =================================================================
    reasons = []
    
    asset_change = pred_dict.get('총자산', 0)
    if debt_ratio > 300 and op_margin < 0:
        reasons.append(f"- 높은 부채비율({debt_ratio:.0f}%)과 영업적자로 자산 확대 제한 → 총자산 {asset_change:+.1f}%")
    elif op_margin > 10:
        reasons.append(f"- 높은 수익성({op_margin:.1f}%)으로 내부 유보 증가 → 총자산 {asset_change:+.1f}%")
    else:
        reasons.append(f"- 현재 영업 추세 유지 → 총자산 {asset_change:+.1f}%")
    
    equity_change = pred_dict.get('총자본', 0)
    if op_margin > 5:
        reasons.append(f"- 영업이익 창출로 이익잉여금 적립 → 총자본 {equity_change:+.1f}%")
    elif op_margin < -5:
        reasons.append(f"- 심각한 영업적자로 자본 잠식 우려 → 총자본 {equity_change:+.1f}%")
    else:
        reasons.append(f"- 낮은 수익성으로 완만한 자본 변동 → 총자본 {equity_change:+.1f}%")
    
    debt_change = pred_dict.get('부채총계', 0)
    if debt_ratio > 400:
        reasons.append(f"- 과다 부채로 추가 차입 제한 → 부채총계 {debt_change:+.1f}%")
    elif op_margin < -5:
        reasons.append(f"- 영업적자 보전을 위한 차입 가능 → 부채총계 {debt_change:+.1f}%")
    else:
        reasons.append(f"- 현재 차입 수준 유지 → 부채총계 {debt_change:+.1f}%")
    
    revenue_change = pred_dict.get('매출액', 0)
    if op_margin > 10 and debt_ratio < 150:
        reasons.append(f"- 우수한 수익성과 안정적 재무로 성장 기대 → 매출액 {revenue_change:+.1f}%")
    elif op_margin < 0:
        reasons.append(f"- 영업적자로 사업 축소 가능성 → 매출액 {revenue_change:+.1f}%")
    else:
        reasons.append(f"- 업종 평균 수준 성장 → 매출액 {revenue_change:+.1f}%")
    
    sec3 = "## 3. 예측 근거\n" + "\n".join(reasons)
    sections.append(sec3)
    
    # =================================================================
    # 섹션 4: 리스크 요인
    # =================================================================
    risks = []
    if debt_ratio > 200:
        risks.append(f"- 부채비율 {debt_ratio:.0f}%로 재무 위험 존재")
    if op_margin < 0:
        risks.append(f"- 영업이익률 {op_margin:.1f}%로 영업적자 상태")
    if current_ratio > 0 and current_ratio < 100:
        risks.append(f"- 유동비율 {current_ratio:.0f}%로 단기 지급능력 부족")
    if roa < 0:
        risks.append(f"- ROA {roa:.1f}%로 자산 수익성 악화")
    
    if not risks:
        risks.append("- 주요 리스크 요인 없음")
    
    sec4 = "## 4. 리스크 요인\n" + "\n".join(risks[:5])
    sections.append(sec4)
    
    # =================================================================
    # 섹션 5: 종합 전망
    # =================================================================
    risk_score = 0
    if debt_ratio > 200: risk_score += 2
    if debt_ratio > 400: risk_score += 2
    if op_margin < 0: risk_score += 2
    if op_margin < -5: risk_score += 2
    if current_ratio > 0 and current_ratio < 100: risk_score += 1
    if current_ratio > 0 and current_ratio < 50: risk_score += 2
    
    if risk_score >= 6:
        outlook = "재무구조가 매우 취약하여 긴급한 개선이 필요하다."
        outlook_grade = "부정적"
    elif risk_score >= 3:
        outlook = "일부 재무지표에서 주의가 필요하다."
        outlook_grade = "중립"
    elif risk_score >= 1:
        outlook = "대체로 양호하나 일부 지표 모니터링이 필요하다."
        outlook_grade = "보통"
    else:
        outlook = "재무구조가 건전하고 수익성도 양호하다."
        outlook_grade = "긍정적"
    
    sec5 = f"""## 5. 종합 전망
전망 등급: {outlook_grade}
{outlook}"""
    sections.append(sec5)
    
    return truncate_text("\n\n".join(sections), max_chars)


# =============================================================================
# 모델 컴포넌트
# =============================================================================

class RegressionHead(nn.Module):
    def __init__(self, hidden_size: int, num_targets: int = 23, mlp_hidden: int = 1024):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden // 2, num_targets),
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.head(x)


class ClassifierHead(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.classifier(x)


class FinancialPredictorV3(nn.Module):
    """V3: Regression은 reason_start에서, LM은 전체 시퀀스"""
    
    def __init__(self, base_lm, tokenizer, num_targets=23,
                 num_risk_classes=4, mlp_hidden=1024,
                 target_types=None, target_indices=None):
        super().__init__()
        
        self.lm = base_lm
        self.tokenizer = tokenizer
        self.target_types = target_types or Config.TARGET_TYPES
        self.target_indices = target_indices
        self.num_targets = num_targets
        
        self.hidden_size = getattr(base_lm.config, "hidden_size", 5120)
        
        # 토큰 ID
        self.reason_start_id = tokenizer.convert_tokens_to_ids("[REASON]")
        self.reason_end_id = tokenizer.convert_tokens_to_ids("[/REASON]")
        
        # Heads
        self.regression_head = RegressionHead(self.hidden_size, num_targets, mlp_hidden)
        self.risk_classifier = ClassifierHead(self.hidden_size, num_risk_classes)
        
        self.lm_frozen = False
    
    def freeze_lm(self):
        if not self.lm_frozen:
            for param in self.lm.parameters():
                param.requires_grad = False
            self.lm_frozen = True
            print("\n🔒 LM Frozen!")
    
    def forward(self, input_ids, attention_mask, labels=None,
                regression_labels=None, risk_labels=None,
                reason_start_pos=None, reason_end_pos=None, **kwargs):
        """
        - Regression: reason_start_pos 위치 사용 (정답 못 봄)
        - LM: 전체 시퀀스 (정답 보고 생성 학습)
        """
        
        outputs = self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels if not self.lm_frozen else None,
            output_hidden_states=True,
            return_dict=True,
        )
        
        lm_loss = outputs.loss if not self.lm_frozen else None
        last_hidden = outputs.hidden_states[-1]
        
        batch_size = input_ids.size(0)
        batch_idx = torch.arange(batch_size, device=last_hidden.device)
        
        # ★ 핵심 변경: reason_start_pos 사용 (정답 보기 전)
        shared_repr = last_hidden[batch_idx, reason_start_pos, :]
        shared_repr = shared_repr.to(self.regression_head.head[1].weight.dtype)
        
        # Regression prediction
        raw_reg = self.regression_head(shared_repr)
        
        # 타겟 타입별 활성화
        y_pred_list = []
        for i in range(self.num_targets):
            if self.target_indices is not None:
                orig_idx = self.target_indices[i]
                t_type = self.target_types[orig_idx]
            else:
                t_type = self.target_types[i] if i < len(self.target_types) else 'rate'
            
            if t_type == 'rate':
                y_pred_list.append(2.0 * torch.tanh(raw_reg[:, i:i+1] / 2.0))
            elif t_type in ['margin', 'cf_ratio']:
                y_pred_list.append(0.5 * torch.tanh(raw_reg[:, i:i+1] / 0.5))
            elif t_type == 'cost_ratio':
                y_pred_list.append(1.5 * torch.sigmoid(raw_reg[:, i:i+1]))
            else:
                y_pred_list.append(torch.tanh(raw_reg[:, i:i+1]))
        
        y_pred = torch.cat(y_pred_list, dim=1)
        
        # Risk classification
        risk_logits = self.risk_classifier(shared_repr)
        
        # Losses
        reg_loss = None
        if regression_labels is not None:
            regression_labels = regression_labels.to(y_pred.device, y_pred.dtype)
            
            if self.target_indices is not None:
                w = torch.tensor([Config.TARGET_WEIGHTS[i] for i in self.target_indices],
                                device=y_pred.device, dtype=y_pred.dtype)
            else:
                w = torch.tensor(Config.TARGET_WEIGHTS[:self.num_targets],
                                device=y_pred.device, dtype=y_pred.dtype)
            
            reg_loss = weighted_smooth_l1_loss(
                y_pred, regression_labels, weights=w, beta=Config.REG_LOSS_BETA
            )
        
        risk_loss = None
        if risk_labels is not None:
            risk_labels = risk_labels.to(risk_logits.device)
            risk_loss = F.cross_entropy(risk_logits, risk_labels)
        
        return {
            "loss": None,
            "lm_loss": lm_loss,
            "reg_loss": reg_loss,
            "risk_loss": risk_loss,
            "y_pred": y_pred,
            "risk_logits": risk_logits,
        }


# =============================================================================
# 데이터셋
# =============================================================================

class FinancialDatasetV3(Dataset):
    """V3 데이터셋: reason_start_pos와 reason_end_pos 둘 다 저장"""
    
    def __init__(self, df, tokenizer, max_length=2048, config=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.config = config or Config()
        
        self.target_cols, self.target_indices = detect_available_targets(
            df, self.config.TARGET_COLS
        )
        self.current_cols = [col.replace('_t1', '_t') for col in self.target_cols]
        
        self.target_types = [self.config.TARGET_TYPES[i] for i in self.target_indices]
        self.target_names = [self.config.TARGET_NAMES[i] for i in self.target_indices]
        
        print(f"\n[Dataset V3] 사용 가능한 타겟: {len(self.target_cols)}개")
        for i, (col, t_type) in enumerate(zip(self.target_names, self.target_types)):
            print(f"  {i+1:2d}. {col:<12} ({t_type})")
        
        self.reason_start_id = tokenizer.convert_tokens_to_ids("[REASON]")
        self.reason_end_id = tokenizer.convert_tokens_to_ids("[/REASON]")
        
        self.data, self.label_counts = self._preprocess_all(df)
        print(f"\n전처리 완료: {len(self.data)}건")
        print(f"Risk 분포: {self.label_counts['risk']}")
    
    def _find_token_position(self, input_ids: torch.Tensor, token_id: int, find_last: bool = True) -> Optional[int]:
        positions = (input_ids == token_id).nonzero(as_tuple=True)[0]
        if len(positions) == 0:
            return None
        return positions[-1].item() if find_last else positions[0].item()
    
    def _preprocess_all(self, df):
        all_data = []
        skip_reasons = Counter()
        risk_counts = Counter()
        target_stats = {col: [] for col in self.target_cols}
        
        for idx in tqdm(range(len(df)), desc="Processing"):
            row = df.iloc[idx].to_dict()
            result = self._process_single(row)
            
            if result is None:
                skip_reasons['process_error'] += 1
            elif isinstance(result, str):
                skip_reasons[result] += 1
            else:
                all_data.append(result)
                risk_counts[result['risk_label'].item()] += 1
                
                values = result['regression_labels'].numpy()
                for i, col in enumerate(self.target_cols):
                    target_stats[col].append(values[i])
        
        print(f"\n  ✓ 처리: {len(all_data)}건, 스킵: {sum(skip_reasons.values())}건")
        if skip_reasons:
            print(f"  스킵 사유: {dict(skip_reasons)}")
        
        print("\n[타겟 통계]")
        for i, col in enumerate(self.target_cols):
            if target_stats[col]:
                vals = np.array(target_stats[col])
                t_type = self.target_types[i]
                print(f"  {self.target_names[i]:<12} ({t_type:<10}): "
                      f"mean={np.mean(vals):>7.2f}%, std={np.std(vals):>7.2f}%")
        
        label_counts = {
            'risk': {self.config.RISK_CLASSES[k]: v for k, v in risk_counts.items()},
        }
        
        return all_data, label_counts
    
    def _process_single(self, row):
        # === 타겟 계산 ===
        target_values = []
        current_values = []
        future_values = []
        
        revenue_t1 = safe_get(row, "매출액_t1", 0)
        
        for i, (t_col, c_col) in enumerate(zip(self.target_cols, self.current_cols)):
            current = safe_get(row, c_col, 0)
            future = safe_get(row, t_col, 0)
            
            current_values.append(current)
            future_values.append(future)
            
            t_type = self.target_types[i]
            
            if t_type == 'rate':
                value = calc_safe_change_rate(current, future,
                                               self.config.MIN_DENOMINATOR,
                                               self.config.MAX_CHANGE_RATE)
            elif t_type == 'margin':
                value = calc_ratio_to_revenue(future, revenue_t1,
                                               self.config.MAX_MARGIN_RATE, True)
            elif t_type == 'cost_ratio':
                value = calc_ratio_to_revenue(future, revenue_t1,
                                               self.config.MAX_COST_RATIO, False)
            elif t_type == 'cf_ratio':
                value = calc_ratio_to_revenue(future, revenue_t1,
                                               self.config.MAX_CF_RATIO, True)
            else:
                value = 0.0
            
            target_values.append(value)
        
        # === 예측값 딕셔너리 ===
        pred_dict = {name: val for name, val in zip(self.target_names, target_values)}
        
        # === Risk ===
        risk_level, risk_factors, _ = analyze_risk_factors_current_only(row)
        risk_class = get_risk_class(risk_level)
        
        # === 프롬프트 생성 ===
        base_prompt = build_base_prompt(row, max_chars=5000)
        reasoning = build_reasoning_with_predictions(row, pred_dict, risk_factors)
        
        base_prompt = truncate_to_tokens(base_prompt, self.tokenizer, self.config.MAX_PROMPT_TOKENS)
        reasoning = truncate_to_tokens(reasoning, self.tokenizer, self.config.MAX_REASONING_TOKENS)
        
        # 전체 텍스트: prompt + [REASON] + reasoning + [/REASON]
        full_text = f"{base_prompt}\n\n[REASON]\n{reasoning}\n[/REASON]"
        
        encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        # === 위치 찾기 ===
        reason_start = self._find_token_position(input_ids, self.reason_start_id)
        reason_end = self._find_token_position(input_ids, self.reason_end_id)
        
        if reason_start is None or reason_end is None:
            return 'tag_not_found'
        
        if reason_start >= reason_end:
            return 'invalid_tag_order'
        
        # === Labels (LM 학습용) ===
        # [REASON] 이후부터 학습 (reason_start + 1부터)
        labels = input_ids.clone()
        labels[:reason_start + 1] = -100  # [REASON]까지는 무시
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "regression_labels": torch.tensor(target_values, dtype=torch.float32),
            "current_values": torch.tensor(current_values, dtype=torch.float32),
            "future_values": torch.tensor(future_values, dtype=torch.float32),
            "risk_label": torch.tensor(risk_class, dtype=torch.long),
            "reason_start_pos": torch.tensor(reason_start, dtype=torch.long),  # ★ 추가
            "reason_end_pos": torch.tensor(reason_end, dtype=torch.long),
        }
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        reg_labels = item["regression_labels"].clone() / 100.0
        
        return {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
            "labels": item["labels"],
            "regression_labels": reg_labels,
            "current_values": item["current_values"],
            "future_values": item["future_values"],
            "risk_label": item["risk_label"],
            "reason_start_pos": item["reason_start_pos"],  # ★ 추가
            "reason_end_pos": item["reason_end_pos"],
        }
    
    def get_class_weights(self) -> Dict[str, torch.Tensor]:
        weights = {}
        risk_counts = self.label_counts.get("risk", {})
        total_r = sum(risk_counts.values())
        num_r = self.config.NUM_RISK_CLASSES
        w_r = [(total_r / (num_r * max(risk_counts.get(self.config.RISK_CLASSES[i], 1), 1)))
               if total_r > 0 else 1.0 for i in range(num_r)]
        weights["risk"] = torch.tensor(w_r, dtype=torch.float32)
        return weights


# =============================================================================
# 학습/평가 함수
# =============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, device, config, class_weights=None):
    model.train()
    
    total_loss, total_lm, total_reg, total_risk = 0, 0, 0, 0
    num_steps = 0
    
    risk_weight = class_weights["risk"].to(device) if class_weights else None
    
    pbar = tqdm(dataloader, desc="Training")
    
    for step, batch in enumerate(pbar):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            regression_labels=batch["regression_labels"],
            risk_labels=batch["risk_label"],
            reason_start_pos=batch["reason_start_pos"],  # ★ 변경
            reason_end_pos=batch["reason_end_pos"],
        )
        
        lm_loss = outputs["lm_loss"]
        reg_loss = outputs["reg_loss"]
        risk_loss_used = outputs["risk_loss"]
        
        if class_weights is not None and outputs["risk_logits"] is not None:
            risk_loss_used = F.cross_entropy(
                outputs["risk_logits"], batch["risk_label"], weight=risk_weight
            )
        
        loss = 0
        if lm_loss is not None:
            loss = loss + config.LAMBDA_LM * lm_loss
        if reg_loss is not None:
            loss = loss + config.LAMBDA_REG * reg_loss
        if risk_loss_used is not None:
            loss = loss + config.LAMBDA_RISK * risk_loss_used
        
        (loss / config.GRADIENT_ACCUMULATION).backward()
        
        total_loss += float(loss.detach().cpu())
        if lm_loss is not None:
            total_lm += float(lm_loss.detach().cpu())
        if reg_loss is not None:
            total_reg += float(reg_loss.detach().cpu())
        if risk_loss_used is not None:
            total_risk += float(risk_loss_used.detach().cpu())
        
        num_steps += 1
        
        if (step + 1) % config.GRADIENT_ACCUMULATION == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        lm_str = f"{total_lm/num_steps:.3f}" if total_lm > 0 else "frozen"
        pbar.set_postfix({
            "lm": lm_str,
            "reg": f"{total_reg/num_steps:.4f}",
            "risk": f"{total_risk/num_steps:.3f}",
        })
    
    return {
        "loss": total_loss / max(num_steps, 1),
        "lm_loss": total_lm / max(num_steps, 1),
        "reg_loss": total_reg / max(num_steps, 1),
        "risk_loss": total_risk / max(num_steps, 1),
    }


@torch.no_grad()
def evaluate(model, dataloader, device, config=None, class_weights=None):
    model.eval()
    
    total_reg, total_risk, total_lm = 0, 0, 0
    num_steps = 0
    
    risk_weight = class_weights["risk"].to(device) if class_weights else None
    
    all_preds, all_targets = [], []
    all_current_values, all_future_values = [], []
    all_risk_preds, all_risk_targets = [], []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            regression_labels=batch["regression_labels"],
            risk_labels=batch["risk_label"],
            reason_start_pos=batch["reason_start_pos"],  # ★ 변경
            reason_end_pos=batch["reason_end_pos"],
        )
        
        reg_loss = outputs["reg_loss"]
        risk_loss_used = outputs["risk_loss"]
        lm_loss = outputs["lm_loss"]
        
        if class_weights is not None and outputs["risk_logits"] is not None:
            risk_loss_used = F.cross_entropy(
                outputs["risk_logits"], batch["risk_label"], weight=risk_weight
            )
        
        if reg_loss is not None:
            total_reg += float(reg_loss.detach().cpu())
        if risk_loss_used is not None:
            total_risk += float(risk_loss_used.detach().cpu())
        if lm_loss is not None:
            total_lm += float(lm_loss.detach().cpu())
        
        num_steps += 1
        
        all_preds.append(outputs["y_pred"].cpu() * 100)
        all_targets.append(batch["regression_labels"].cpu() * 100)
        all_current_values.append(batch["current_values"].cpu())
        all_future_values.append(batch["future_values"].cpu())
        
        if outputs["risk_logits"] is not None:
            all_risk_preds.append(outputs["risk_logits"].argmax(dim=-1).cpu())
            all_risk_targets.append(batch["risk_label"].cpu())
    
    return {
        "reg_loss": total_reg / max(num_steps, 1),
        "risk_loss": total_risk / max(num_steps, 1),
        "lm_loss": total_lm / max(num_steps, 1),
        "preds": torch.cat(all_preds, dim=0).numpy(),
        "targets": torch.cat(all_targets, dim=0).numpy(),
        "current_values": torch.cat(all_current_values, dim=0).numpy(),
        "future_values": torch.cat(all_future_values, dim=0).numpy(),
        "risk_preds": torch.cat(all_risk_preds, dim=0).numpy() if all_risk_preds else None,
        "risk_targets": torch.cat(all_risk_targets, dim=0).numpy() if all_risk_targets else None,
    }


def print_metrics(results, dataset, title=""):
    target_names = dataset.target_names
    target_types = dataset.target_types
    
    print(f"\n{'='*80}")
    print(f"📊 {title}")
    print(f"{'='*80}")
    
    preds = results["preds"]
    targets = results["targets"]
    current_values = results["current_values"]
    future_values = results["future_values"]
    
    print(f"\n[예측 성능 - 타입별]")
    print(f"{'지표':<12} {'타입':<10} {'MAE':>8} {'RMSE':>8}")
    print("-" * 45)
    
    type_maes = {'rate': [], 'margin': [], 'cost_ratio': [], 'cf_ratio': []}
    
    for i in range(preds.shape[1]):
        t_type = target_types[i]
        mae = np.mean(np.abs(preds[:, i] - targets[:, i]))
        rmse = np.sqrt(np.mean((preds[:, i] - targets[:, i]) ** 2))
        type_maes[t_type].append(mae)
        print(f"{target_names[i]:<12} {t_type:<10} {mae:>7.2f}% {rmse:>7.2f}%")
    
    print("-" * 45)
    for t_type, maes in type_maes.items():
        if maes:
            print(f"{'평균 '+t_type:<22} {np.mean(maes):>7.2f}%")
    
    # MAPE (핵심 지표)
    print(f"\n[핵심 지표 - 절대값 복원 MAPE]")
    print(f"{'지표':<12} {'MAPE(%)':>10}")
    print("-" * 25)
    
    revenue_idx = None
    for i, name in enumerate(target_names):
        if name == "매출액":
            revenue_idx = i
            break
    
    if revenue_idx is not None:
        revenue_pred_rate = preds[:, revenue_idx]
        revenue_current = current_values[:, revenue_idx]
        denom_revenue = np.maximum(np.abs(revenue_current), Config.MIN_DENOMINATOR)
        revenue_pred_abs = revenue_current + denom_revenue * (revenue_pred_rate / 100.0)
    else:
        revenue_pred_abs = None
    
    key_indices = [i for i, name in enumerate(target_names)
                   if name in ["매출액", "영업이익", "당기순이익", "총자산", "총자본", "부채총계"]]
    
    for i in key_indices:
        t_type = target_types[i]
        target_abs = future_values[:, i]
        
        if t_type == 'rate':
            denom = np.maximum(np.abs(current_values[:, i]), Config.MIN_DENOMINATOR)
            pred_abs = current_values[:, i] + denom * (preds[:, i] / 100.0)
        else:
            if revenue_pred_abs is not None:
                pred_abs = revenue_pred_abs * (preds[:, i] / 100.0)
            else:
                continue
        
        mask = np.abs(target_abs) > 1e6
        if mask.sum() == 0:
            continue
        
        pred_valid = pred_abs[mask]
        target_valid = target_abs[mask]
        mape = np.mean(np.abs((target_valid - pred_valid) / (np.abs(target_valid) + 1e-8))) * 100
        print(f"{target_names[i]:<12} {mape:>10.1f}%")
    
    # Risk accuracy
    risk_preds = results.get("risk_preds")
    risk_targets = results.get("risk_targets")
    if risk_preds is not None and risk_targets is not None:
        acc = (risk_preds == risk_targets).mean() * 100
        print(f"\n[위기 진단 - Risk]")
        print(f"  정확도: {acc:.1f}%")


# =============================================================================
# 안전한 저장
# =============================================================================

def safe_save_checkpoint(model, tokenizer, save_dir, filename, target_info=None, history=None):
    os.makedirs(save_dir, exist_ok=True)
    
    temp_path = os.path.join(save_dir, f"{filename}.tmp")
    final_path = os.path.join(save_dir, filename)
    backup_path = os.path.join(save_dir, f"{filename}.backup")
    
    try:
        torch.save(model.state_dict(), temp_path)
        
        test_load = torch.load(temp_path, map_location='cpu')
        del test_load
        
        if os.path.exists(final_path):
            shutil.copy2(final_path, backup_path)
        
        shutil.move(temp_path, final_path)
        
        tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
        
        if target_info:
            with open(os.path.join(save_dir, "target_info.json"), 'w', encoding='utf-8') as f:
                json.dump(target_info, f, indent=2, ensure_ascii=False)
        
        if history:
            with open(os.path.join(save_dir, "history.json"), 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2)
        
        # Config 저장
        config_info = {
            "version": "v3",
            "model_name": Config.MODEL_NAME,
            "lambda_lm": Config.LAMBDA_LM,
            "lambda_reg": Config.LAMBDA_REG,
            "lambda_risk": Config.LAMBDA_RISK,
            "regression_position": "reason_start",  # ★ V3 핵심
            "saved_at": datetime.now().isoformat(),
        }
        with open(os.path.join(save_dir, "config.json"), 'w', encoding='utf-8') as f:
            json.dump(config_info, f, indent=2, ensure_ascii=False)
        
        try:
            model.lm.save_pretrained(os.path.join(save_dir, "lora"))
        except:
            pass
        
        print(f"  ✓ 저장 완료: {final_path}")
        return True
        
    except Exception as e:
        print(f"  ❌ 저장 실패: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if os.path.exists(backup_path) and not os.path.exists(final_path):
            shutil.copy2(backup_path, final_path)
        return False


# =============================================================================
# 메인
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default="./final_data/train.parquet")
    parser.add_argument("--val_path", type=str, default="./final_data/val.parquet")
    parser.add_argument("--sample_ratio", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr_lm", type=float, default=5e-6)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--save_dir", type=str, default="./checkpoints_v3")
    parser.add_argument("--lambda_reg", type=float, default=1.0)
    parser.add_argument("--lambda_risk", type=float, default=0.3)
    parser.add_argument("--lambda_lm", type=float, default=0.5)
    parser.add_argument("--no_class_weights", action="store_true")
    parser.add_argument("--freeze_lm", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    args = parser.parse_args()

    ddp_enabled, local_rank = ddp_setup()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    config = Config()
    config.BATCH_SIZE = args.batch_size
    config.GRADIENT_ACCUMULATION = args.grad_accum
    config.EPOCHS = args.epochs
    config.LR_LM = args.lr_lm
    config.LR_HEAD = args.lr_head
    config.MAX_LENGTH = args.max_length
    config.SAVE_DIR = args.save_dir
    config.LAMBDA_REG = args.lambda_reg
    config.LAMBDA_RISK = args.lambda_risk
    config.LAMBDA_LM = args.lambda_lm
    config.USE_CLASS_WEIGHTS = not args.no_class_weights
    config.EARLY_STOPPING_PATIENCE = args.early_stopping_patience

    if is_main_process():
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        print("=" * 80)
        print("🚀 Financial Predictor V3 (No Information Leakage)")
        print("=" * 80)
        print(f"DDP: {ddp_enabled} | Device: {device}")
        print(f"타겟 수: {config.NUM_TARGETS}개")
        print(f"★ Regression: reason_start_pos (정답 못 봄)")
        print(f"★ LM: 전체 시퀀스 (정답 보고 생성 학습)")
        print(f"LAMBDA_LM: {config.LAMBDA_LM}")
        print(f"LAMBDA_REG: {config.LAMBDA_REG}")
        print("=" * 80)

    if is_main_process():
        print(f"\n📥 Loading data...")

    train_df = pd.read_parquet(args.train_path)
    val_df = pd.read_parquet(args.val_path)

    if args.sample_ratio < 1.0:
        train_df = train_df.sample(frac=args.sample_ratio, random_state=42).reset_index(drop=True)
        val_df = val_df.sample(frac=args.sample_ratio, random_state=42).reset_index(drop=True)

    if is_main_process():
        print(f"  Train: {len(train_df):,}건")
        print(f"  Val: {len(val_df):,}건")

    if is_main_process():
        print(f"\n📥 Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    SPECIAL_TOKENS = {"additional_special_tokens": ["[REASON]", "[/REASON]"]}
    tokenizer.add_special_tokens(SPECIAL_TOKENS)

    if is_main_process():
        print(f"\n📥 Creating datasets (V3)...")

    train_dataset = FinancialDatasetV3(train_df, tokenizer, config.MAX_LENGTH, config)
    val_dataset = FinancialDatasetV3(val_df, tokenizer, config.MAX_LENGTH, config)

    actual_num_targets = len(train_dataset.target_cols)
    target_indices = train_dataset.target_indices

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if ddp_enabled else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if ddp_enabled else None

    train_dl = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
    )
    val_dl = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=True,
    )

    class_weights = None
    if config.USE_CLASS_WEIGHTS:
        class_weights = train_dataset.get_class_weights()
        if is_main_process():
            print(f"\n[Class Weights]")
            print(f"  Risk: {[f'{w:.2f}' for w in class_weights['risk'].tolist()]}")

    if is_main_process():
        print(f"\n📥 Loading model...")

    base_lm = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    base_lm.resize_token_embeddings(len(tokenizer))
    base_lm.config.use_cache = False
    base_lm.gradient_checkpointing_enable()
    base_lm.to(device)

    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    base_lm = get_peft_model(base_lm, lora_config)
    if is_main_process():
        base_lm.print_trainable_parameters()

    model = FinancialPredictorV3(
        base_lm=base_lm,
        tokenizer=tokenizer,
        num_targets=actual_num_targets,
        num_risk_classes=config.NUM_RISK_CLASSES,
        mlp_hidden=config.MLP_HIDDEN_DIM,
        target_types=config.TARGET_TYPES,
        target_indices=target_indices,
    ).to(device)

    if args.freeze_lm:
        model.freeze_lm()

    if ddp_enabled:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    m = model.module if isinstance(model, DDP) else model

    lm_params = [p for n, p in m.named_parameters() if "lm" in n and p.requires_grad]
    head_params = list(m.regression_head.parameters()) + list(m.risk_classifier.parameters())

    optimizer = torch.optim.AdamW([
        {"params": lm_params, "lr": config.LR_LM},
        {"params": head_params, "lr": config.LR_HEAD},
    ], weight_decay=0.01)

    total_steps = len(train_dl) * config.EPOCHS // config.GRADIENT_ACCUMULATION
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    target_info = {
        "target_cols": train_dataset.target_cols,
        "target_indices": train_dataset.target_indices,
        "target_names": train_dataset.target_names,
        "target_types": train_dataset.target_types,
    }

    if is_main_process():
        print("\n" + "=" * 80)
        print("🚀 학습 시작")
        print("=" * 80)

    best_reg_loss = float('inf')
    best_combined_loss = float('inf')
    history = []
    early_stop_counter = 0

    for epoch in range(config.EPOCHS):
        if ddp_enabled:
            train_sampler.set_epoch(epoch)

        if is_main_process():
            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1}/{config.EPOCHS}")
            print(f"{'='*80}")

        train_metrics = train_epoch(model, train_dl, optimizer, scheduler, device, config, class_weights)
        val_results = evaluate(model, val_dl, device, config=config, class_weights=class_weights)

        if is_main_process():
            risk_acc = (val_results["risk_preds"] == val_results["risk_targets"]).mean() * 100 \
                       if val_results["risk_preds"] is not None else 0

            print(f"\nTrain - LM: {train_metrics['lm_loss']:.4f}, Reg: {train_metrics['reg_loss']:.4f}")
            print(f"Val   - LM: {val_results['lm_loss']:.4f}, Reg: {val_results['reg_loss']:.4f}, Risk Acc: {risk_acc:.1f}%")
            print_metrics(val_results, train_dataset, f"Validation (Epoch {epoch+1})")

            history.append({
                "epoch": epoch + 1,
                "train": train_metrics,
                "val_reg_loss": val_results["reg_loss"],
                "val_lm_loss": val_results["lm_loss"],
                "risk_accuracy": risk_acc,
            })

            combined_loss = val_results["reg_loss"] + 0.3 * val_results["lm_loss"]

            if combined_loss < best_combined_loss - config.EARLY_STOPPING_MIN_DELTA:
                best_combined_loss = combined_loss
                best_reg_loss = val_results["reg_loss"]

                print(f"\n💾 Best model 저장 중...")
                success = safe_save_checkpoint(
                    m, tokenizer, config.SAVE_DIR, "best_model.pt",
                    target_info=target_info, history=history
                )

                if success:
                    print(f"✓ Best model saved! (combined: {best_combined_loss:.4f}, reg: {best_reg_loss:.4f})")
                    early_stop_counter = 0
                else:
                    print(f"⚠️ 저장 실패")
            else:
                early_stop_counter += 1
                print(f"\n⏳ No improvement ({early_stop_counter}/{config.EARLY_STOPPING_PATIENCE})")
                if early_stop_counter >= config.EARLY_STOPPING_PATIENCE:
                    print(f"\n🛑 Early stopping!")
                    break

        if ddp_enabled:
            dist.barrier()

    if is_main_process():
        print("\n" + "=" * 80)
        print("💾 최종 모델 저장")
        print("=" * 80)

        safe_save_checkpoint(
            m, tokenizer, config.SAVE_DIR, "final_model.pt",
            target_info=target_info, history=history
        )

        print("\n" + "=" * 80)
        print("🎉 학습 완료!")
        print("=" * 80)
        print(f"Best Combined Loss: {best_combined_loss:.4f}")
        print(f"Best Reg Loss: {best_reg_loss:.4f}")
        print(f"저장 위치: {config.SAVE_DIR}")

    if ddp_enabled:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

    """
    실행 예시:
    
    CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29505 \
        train_final_v3.py \
        --train_path ./final_data/train.parquet \
        --val_path ./final_data/val.parquet \
        --epochs 10 --batch_size 4 --grad_accum 4 \
        --lambda_lm 0.5 \
        --save_dir ./checkpoints_v3
    """

