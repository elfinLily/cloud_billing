# -*- coding: utf-8 -*-
"""
LLM 비교용 데이터 샘플러 (Data Sampler)

============================================================
주요 기능:
============================================================
1. 탐지 결과에서 Few-shot 예시 추출 (Positive/Negative)
2. 테스트 데이터 층화 샘플링 (Provider × 패턴 × 비용규모)
3. JSON 형식으로 저장

============================================================
입력:
  - results/over_provisioned.csv (과다 프로비저닝 탐지 결과)
  - results/unused_resources.csv (미사용 리소스 탐지 결과)
  - data/processed/resource_grouped.csv (정상 데이터용)

출력:
  - results/llm_comparison/sampled_data.json

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
"""

import pandas as pd
import numpy as np
import yaml
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class DataSampler:
    """
    LLM 비교용 데이터 샘플러
    
    ============================================================
    샘플링 전략: 층화 샘플링 (Stratified Sampling)
    ============================================================
    - Provider: GCP / AWS 균등
    - 패턴: 과다 프로비저닝 / 미사용 균등
    - 비용: High / Medium / Low 균등
    
    ============================================================
    출력 구조:
    ============================================================
    {
        "few_shot": {
            "over_provisioning": {"positive": [...], "negative": [...]},
            "unused_resources": {"positive": [...], "negative": [...]}
        },
        "test_data": [...]
    }
    """
    
    def __init__(self, config_path: str = 'config/focus_config.yaml'):
        """
        초기화
        
        Args:
            config_path: 설정 파일 경로
        """
        # ============================================================
        # Config 로드
        # ============================================================
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # ============================================================
        # 경로 설정 (config 기반)
        # ============================================================
        self.base_dir = Path(config_path).resolve().parent.parent
        
        data_config = self.config['data']
        llm_config = self.config.get('llm_comparison', {})
        sampling_config = llm_config.get('sampling', {})
        
        # 입력 경로
        self.over_provisioned_path = self.base_dir / data_config.get(
            'over_provisioned_output', 'results/over_provisioned.csv'
        )
        self.unused_resources_path = self.base_dir / data_config.get(
            'unused_resources_output', 'results/unused_resources.csv'
        )
        self.resource_grouped_path = self.base_dir / data_config.get(
            'resource_grouped_output', 'data/processed/resource_grouped.csv'
        )
        
        # 출력 경로
        self.output_dir = self.base_dir / llm_config.get('output_dir', 'results/llm_comparison')
        self.output_path = self.output_dir / 'sampled_data.json'
        
        # ============================================================
        # 샘플링 설정
        # ============================================================
        self.few_shot_positive = sampling_config.get('few_shot_positive', 10)
        self.few_shot_negative = sampling_config.get('few_shot_negative', 5)
        self.test_samples = sampling_config.get('test_samples', 30)
        
        # ============================================================
        # 데이터
        # ============================================================
        self.df_over_provisioned = None
        self.df_unused = None
        self.df_all = None
        
        # 샘플링 결과
        self.sampled_data = {
            'few_shot': {
                'over_provisioning': {'positive': [], 'negative': []},
                'unused_resources': {'positive': [], 'negative': []}
            },
            'test_data': [],
            'metadata': {}
        }
        
        # Few-shot에 사용된 ResourceId (테스트에서 제외)
        self.used_resource_ids = set()
    
    
    def load(self) -> 'DataSampler':
        """
        탐지 결과 데이터 로드
        
        Returns:
            self (메서드 체이닝)
        """
        print("\n" + "="*70)
        print("📂 데이터 로드")
        print("="*70)
        
        # 과다 프로비저닝 결과
        if self.over_provisioned_path.exists():
            self.df_over_provisioned = pd.read_csv(self.over_provisioned_path)
            print(f"   ✅ 과다 프로비저닝: {len(self.df_over_provisioned):,}건")
        else:
            print(f"   ⚠️ 파일 없음: {self.over_provisioned_path}")
            self.df_over_provisioned = pd.DataFrame()
        
        # 미사용 리소스 결과
        if self.unused_resources_path.exists():
            self.df_unused = pd.read_csv(self.unused_resources_path)
            print(f"   ✅ 미사용 리소스: {len(self.df_unused):,}건")
        else:
            print(f"   ⚠️ 파일 없음: {self.unused_resources_path}")
            self.df_unused = pd.DataFrame()
        
        # 전체 리소스 (Negative 샘플용)
        if self.resource_grouped_path.exists():
            self.df_all = pd.read_csv(self.resource_grouped_path)
            print(f"   ✅ 전체 리소스: {len(self.df_all):,}건")
        else:
            print(f"   ⚠️ 파일 없음: {self.resource_grouped_path}")
            self.df_all = pd.DataFrame()
        
        return self
    
    
    def _add_cost_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        비용 등급 컬럼 추가 (High/Medium/Low)
        
        Args:
            df: 입력 DataFrame
        
        Returns:
            비용 등급이 추가된 DataFrame
        """
        if df is None or len(df) == 0:
            return df
        
        df = df.copy()
        
        # 비용 컬럼 찾기
        cost_col = None
        for col in ['TotalHourlyCost', 'PotentialSavings', 'WastedCost']:
            if col in df.columns:
                cost_col = col
                break
        
        if cost_col is None:
            df['CostTier'] = 'Medium'
            return df
        
        # 비용 등급 분류 (삼분위)
        df[cost_col] = pd.to_numeric(df[cost_col], errors='coerce').fillna(0)
        
        q33 = df[cost_col].quantile(0.33)
        q66 = df[cost_col].quantile(0.66)
        
        def classify_cost(cost):
            if cost <= q33:
                return 'Low'
            elif cost <= q66:
                return 'Medium'
            else:
                return 'High'
        
        df['CostTier'] = df[cost_col].apply(classify_cost)
        
        return df
    
    
    def _stratified_sample(
        self, 
        df: pd.DataFrame, 
        n: int, 
        exclude_ids: set = None
    ) -> pd.DataFrame:
        """
        층화 샘플링 (Provider × CostTier 기준)
        
        Args:
            df: 입력 DataFrame
            n: 샘플 수
            exclude_ids: 제외할 ResourceId 집합
        
        Returns:
            샘플링된 DataFrame
        """
        if df is None or len(df) == 0:
            return pd.DataFrame()
        
        df = df.copy()
        
        # 제외할 ID 필터링
        if exclude_ids and 'ResourceId' in df.columns:
            df = df[~df['ResourceId'].isin(exclude_ids)]
        
        if len(df) == 0:
            return pd.DataFrame()
        
        # 비용 등급 추가
        df = self._add_cost_tier(df)
        
        # 층화 기준 컬럼 확인
        strata_cols = []
        if 'ProviderName' in df.columns:
            strata_cols.append('ProviderName')
        if 'CostTier' in df.columns:
            strata_cols.append('CostTier')
        
        if not strata_cols:
            # 층화 기준 없으면 무작위 샘플링
            return df.sample(n=min(n, len(df)), random_state=42)
        
        # 층화 샘플링
        sampled_dfs = []
        groups = df.groupby(strata_cols)
        n_groups = len(groups)
        samples_per_group = max(1, n // n_groups)
        
        for _, group_df in groups:
            sample_n = min(samples_per_group, len(group_df))
            if sample_n > 0:
                sampled_dfs.append(
                    group_df.sample(n=sample_n, random_state=42)
                )
        
        if not sampled_dfs:
            return pd.DataFrame()
        
        result = pd.concat(sampled_dfs, ignore_index=True)
        
        # 목표 수에 맞게 조정
        if len(result) > n:
            result = result.sample(n=n, random_state=42)
        elif len(result) < n and len(df) > len(result):
            # 부족하면 추가 샘플링
            remaining = df[~df.index.isin(result.index)]
            additional_n = min(n - len(result), len(remaining))
            if additional_n > 0:
                additional = remaining.sample(n=additional_n, random_state=42)
                result = pd.concat([result, additional], ignore_index=True)
        
        return result
    
    
    def _df_to_records(self, df: pd.DataFrame) -> List[Dict]:
        """
        DataFrame을 JSON 직렬화 가능한 레코드 리스트로 변환
        
        Args:
            df: 입력 DataFrame
        
        Returns:
            딕셔너리 리스트
        """
        if df is None or len(df) == 0:
            return []
        
        # NaN을 None으로 변환
        records = df.replace({np.nan: None}).to_dict('records')
        
        # float 정밀도 조정
        for record in records:
            for key, value in record.items():
                if isinstance(value, float):
                    record[key] = round(value, 4)
        
        return records
    
    
    def sample_few_shot(self) -> 'DataSampler':
        """
        Few-shot 예시 샘플링
        
        - 과다 프로비저닝: Positive N개, Negative M개
        - 미사용 리소스: Positive N개, Negative M개
        
        Returns:
            self (메서드 체이닝)
        """
        print("\n" + "="*70)
        print("🎯 Few-shot 예시 샘플링")
        print("="*70)
        print(f"   설정: Positive {self.few_shot_positive}개, Negative {self.few_shot_negative}개 (패턴당)")
        
        # ============================================================
        # 1. 과다 프로비저닝 Positive
        # ============================================================
        print(f"\n   [과다 프로비저닝]")
        
        if len(self.df_over_provisioned) > 0:
            op_positive = self._stratified_sample(
                self.df_over_provisioned, 
                self.few_shot_positive
            )
            self.sampled_data['few_shot']['over_provisioning']['positive'] = \
                self._df_to_records(op_positive)
            
            # 사용된 ID 기록
            if 'ResourceId' in op_positive.columns:
                self.used_resource_ids.update(op_positive['ResourceId'].tolist())
            
            print(f"      ✅ Positive: {len(op_positive)}건")
        else:
            print(f"      ⚠️ Positive: 데이터 없음")
        
        # ============================================================
        # 2. 과다 프로비저닝 Negative (정상 데이터에서 추출)
        # ============================================================
        if len(self.df_all) > 0 and len(self.df_over_provisioned) > 0:
            # 탐지된 ResourceId 제외
            detected_ids = set(self.df_over_provisioned['ResourceId'].tolist()) \
                if 'ResourceId' in self.df_over_provisioned.columns else set()
            
            # Compute 서비스만 필터링 (과다 프로비저닝 대상)
            df_normal = self.df_all.copy()
            if 'ResourceId' in df_normal.columns:
                df_normal = df_normal[~df_normal['ResourceId'].isin(detected_ids)]
            
            # CPU/Memory가 30% 이상인 것만 (정상)
            if 'AvgCPUUsage' in df_normal.columns:
                df_normal = df_normal[
                    (df_normal['AvgCPUUsage'] >= 0.3) | 
                    (df_normal['AvgCPUUsage'].isna())
                ]
            
            op_negative = self._stratified_sample(
                df_normal, 
                self.few_shot_negative,
                exclude_ids=self.used_resource_ids
            )
            self.sampled_data['few_shot']['over_provisioning']['negative'] = \
                self._df_to_records(op_negative)
            
            if 'ResourceId' in op_negative.columns:
                self.used_resource_ids.update(op_negative['ResourceId'].tolist())
            
            print(f"      ✅ Negative: {len(op_negative)}건")
        else:
            print(f"      ⚠️ Negative: 데이터 없음")
        
        # ============================================================
        # 3. 미사용 리소스 Positive
        # ============================================================
        print(f"\n   [미사용 리소스]")
        
        if len(self.df_unused) > 0:
            unused_positive = self._stratified_sample(
                self.df_unused, 
                self.few_shot_positive,
                exclude_ids=self.used_resource_ids
            )
            self.sampled_data['few_shot']['unused_resources']['positive'] = \
                self._df_to_records(unused_positive)
            
            if 'ResourceId' in unused_positive.columns:
                self.used_resource_ids.update(unused_positive['ResourceId'].tolist())
            
            print(f"      ✅ Positive: {len(unused_positive)}건")
        else:
            print(f"      ⚠️ Positive: 데이터 없음")
        
        # ============================================================
        # 4. 미사용 리소스 Negative (정상 데이터에서 추출)
        # ============================================================
        if len(self.df_all) > 0:
            # 미사용 탐지된 ID 제외
            detected_ids = set(self.df_unused['ResourceId'].tolist()) \
                if len(self.df_unused) > 0 and 'ResourceId' in self.df_unused.columns \
                else set()
            
            df_normal = self.df_all.copy()
            if 'ResourceId' in df_normal.columns:
                df_normal = df_normal[~df_normal['ResourceId'].isin(detected_ids)]
            
            # 비용이 발생하는 것만 (정상 사용)
            if 'TotalHourlyCost' in df_normal.columns:
                df_normal = df_normal[df_normal['TotalHourlyCost'] > 0]
            
            unused_negative = self._stratified_sample(
                df_normal, 
                self.few_shot_negative,
                exclude_ids=self.used_resource_ids
            )
            self.sampled_data['few_shot']['unused_resources']['negative'] = \
                self._df_to_records(unused_negative)
            
            if 'ResourceId' in unused_negative.columns:
                self.used_resource_ids.update(unused_negative['ResourceId'].tolist())
            
            print(f"      ✅ Negative: {len(unused_negative)}건")
        else:
            print(f"      ⚠️ Negative: 데이터 없음")
        
        return self
    
    
    def sample_test_data(self) -> 'DataSampler':
        """
        테스트 데이터 샘플링
        
        Few-shot에 사용되지 않은 데이터에서 층화 샘플링
        
        Returns:
            self (메서드 체이닝)
        """
        print("\n" + "="*70)
        print("🧪 테스트 데이터 샘플링")
        print("="*70)
        print(f"   설정: {self.test_samples}건 (Provider별 {self.test_samples // 2}건)")
        print(f"   제외: Few-shot에 사용된 {len(self.used_resource_ids)}건")
        
        # 과다 프로비저닝 + 미사용 리소스 합치기
        test_candidates = []
        
        if len(self.df_over_provisioned) > 0:
            df_op = self.df_over_provisioned.copy()
            df_op['_pattern_type'] = 'over_provisioned'
            test_candidates.append(df_op)
        
        if len(self.df_unused) > 0:
            df_unused = self.df_unused.copy()
            df_unused['_pattern_type'] = 'unused'
            test_candidates.append(df_unused)
        
        if not test_candidates:
            print("   ⚠️ 테스트 후보 데이터 없음")
            return self
        
        df_test_pool = pd.concat(test_candidates, ignore_index=True)
        
        if 'ResourceId' in df_test_pool.columns:
            df_test_pool = df_test_pool[
                ~df_test_pool['ResourceId'].isin(self.used_resource_ids)
            ]
        
        print(f"   후보 데이터: {len(df_test_pool):,}건")
        
        # ============================================================
        # AWS/GCP 균등 샘플링
        # ============================================================
        samples_per_provider = self.test_samples // 2
        
        sampled_list = []
        
        if 'ProviderName' in df_test_pool.columns:
            for provider in ['AWS', 'GCP']:
                df_provider = df_test_pool[df_test_pool['ProviderName'] == provider]
                
                if len(df_provider) > 0:
                    n = min(samples_per_provider, len(df_provider))
                    sampled = df_provider.sample(n=n, random_state=42)
                    sampled_list.append(sampled)
                    print(f"      • {provider}: {n}건 샘플링")
                else:
                    print(f"      ⚠️ {provider}: 데이터 없음")
        else:
            # ProviderName 없으면 기존 방식
            sampled_list.append(self._stratified_sample(df_test_pool, self.test_samples))
        
        if not sampled_list:
            print("   ⚠️ 샘플링 실패")
            return self
        
        test_sampled = pd.concat(sampled_list, ignore_index=True)
        
        self.sampled_data['test_data'] = self._df_to_records(test_sampled)
        
        # 통계 출력
        if '_pattern_type' in test_sampled.columns:
            pattern_counts = test_sampled['_pattern_type'].value_counts()
            print(f"\n   📊 패턴별 분포:")
            for pattern, count in pattern_counts.items():
                print(f"      • {pattern}: {count}건")
        
        if 'ProviderName' in test_sampled.columns:
            provider_counts = test_sampled['ProviderName'].value_counts()
            print(f"\n   📊 Provider별 분포:")
            for provider, count in provider_counts.items():
                print(f"      • {provider}: {count}건")
        
        print(f"\n   ✅ 테스트 데이터: {len(test_sampled)}건 샘플링 완료")
        
        return self
    
    
    def save(self) -> 'DataSampler':
        """
        샘플링 결과 JSON 저장
        
        Returns:
            self (메서드 체이닝)
        """
        print("\n" + "="*70)
        print("💾 결과 저장")
        print("="*70)
        
        # 디렉토리 생성
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 메타데이터 추가
        self.sampled_data['metadata'] = {
            'few_shot_positive_per_pattern': self.few_shot_positive,
            'few_shot_negative_per_pattern': self.few_shot_negative,
            'test_samples': self.test_samples,
            'total_few_shot': sum([
                len(self.sampled_data['few_shot']['over_provisioning']['positive']),
                len(self.sampled_data['few_shot']['over_provisioning']['negative']),
                len(self.sampled_data['few_shot']['unused_resources']['positive']),
                len(self.sampled_data['few_shot']['unused_resources']['negative']),
            ]),
            'total_test': len(self.sampled_data['test_data'])
        }
        
        # JSON 저장
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(self.sampled_data, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ 저장 완료: {self.output_path}")
        
        # 요약 출력
        print(f"\n   📊 샘플링 요약:")
        print(f"      [Few-shot]")
        print(f"        • 과다 프로비저닝 Positive: {len(self.sampled_data['few_shot']['over_provisioning']['positive'])}건")
        print(f"        • 과다 프로비저닝 Negative: {len(self.sampled_data['few_shot']['over_provisioning']['negative'])}건")
        print(f"        • 미사용 리소스 Positive: {len(self.sampled_data['few_shot']['unused_resources']['positive'])}건")
        print(f"        • 미사용 리소스 Negative: {len(self.sampled_data['few_shot']['unused_resources']['negative'])}건")
        print(f"      [Test]")
        print(f"        • 테스트 데이터: {len(self.sampled_data['test_data'])}건")
        
        return self
    
    
    def run(self) -> Dict:
        """
        전체 파이프라인 실행
        
        Returns:
            샘플링된 데이터 딕셔너리
        """
        print("\n" + "="*70)
        print("🚀 LLM 비교용 데이터 샘플러")
        print("="*70)
        
        self.load()
        self.sample_few_shot()
        self.sample_test_data()
        self.save()
        
        print("\n" + "="*70)
        print("✅ 샘플링 완료!")
        print("="*70)
        
        return self.sampled_data


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    sampler = DataSampler('config/focus_config.yaml')
    sampled_data = sampler.run()