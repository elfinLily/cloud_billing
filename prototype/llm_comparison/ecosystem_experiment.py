# -*- coding: utf-8 -*-
"""
생태계 시너지 실험 (Ecosystem Synergy Experiment)

============================================================
실험 목적:
============================================================
- GCP 데이터 → Gemini만 (Google 생태계)
- AWS 데이터 → Claude만 (Anthropic/AWS 파트너)
- 같은 회사 생태계 조합의 시너지 효과 검증

============================================================
핵심 변경 (v2):
============================================================
- 기존: prompt_*.txt 파일 로드 (이미 GCP+AWS 데이터 포함됨)
- 변경: 순수 템플릿 + {provider}, {test_data} 플레이스홀더 주입

============================================================
기존 모듈 재사용:
============================================================
- GeminiClient, ClaudeClient: llm_comparison 모듈에서 import
- sampled_data.json: 기존에 생성된 샘플 데이터 로드

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
============================================================
"""

import os
import sys
import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

# ============================================================
# 프로젝트 경로 설정
# ============================================================
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'llm_comparison'))

# ============================================================
# 기존 LLM 클라이언트 import
# ============================================================
from llm_comparison.gemini_client import GeminiClient
from llm_comparison.claude_client import ClaudeClient


class EcosystemExperiment:
    """
    생태계 시너지 실험 클래스
    
    ============================================================
    실험 설계:
    ============================================================
    - 실험 A (기존): 동일 데이터 → Gemini, Claude 둘 다
    - 실험 B (신규): GCP→Gemini, AWS→Claude 분리
    
    ============================================================
    데이터 흐름:
    ============================================================
    1. 기존 sampled_data.json 로드
    2. test_data에서 GCP/AWS 분리
    3. 순수 템플릿에 {provider}, {test_data} 주입
    4. GCP 데이터 → Gemini 호출
    5. AWS 데이터 → Claude 호출
    6. 결과 비교 및 저장
    """
    
    def __init__(self, config_path: str = 'config/focus_config.yaml'):
        """
        초기화
        
        Args:
            config_path: 설정 파일 경로
        """
        # config 로드
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.config_path = config_path
        
        # 경로 설정
        llm_config = self.config.get('llm_comparison', {})
        self.llm_output_dir = Path(llm_config.get('output_dir', 'results/llm_comparison'))
        self.output_dir = Path('results/ecosystem_experiment')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 기존 데이터 경로
        self.sampled_data_path = self.llm_output_dir / 'sampled_data.json'
        
        # 클라이언트 (나중에 초기화)
        self.gemini_client = None
        self.claude_client = None
        
        # 데이터
        self.sampled_data = None
        self.gcp_data = []
        self.aws_data = []
        self.gcp_prompt = None
        self.aws_prompt = None
        
        # 결과
        self.results = {
            'gcp_gemini': {'response': None, 'parsed': None, 'metrics': None},
            'aws_claude': {'response': None, 'parsed': None, 'metrics': None},
            'metadata': {
                'experiment_type': 'ecosystem_synergy',
                'timestamp': datetime.now().isoformat(),
                'description': 'GCP→Gemini, AWS→Claude 생태계 조합 실험'
            }
        }
        
        self.run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print("="*70)
        print("🔬 생태계 시너지 실험 (Ecosystem Synergy Experiment)")
        print("="*70)
        print(f"📌 실험 설계: GCP→Gemini, AWS→Claude 분리 분석")
        print(f"📂 기존 데이터: {self.sampled_data_path}")
        print(f"📂 출력 폴더: {self.output_dir}")
        print("="*70)
    
    
    def load_existing_data(self) -> 'EcosystemExperiment':
        """
        Step 1: 기존 sampled_data.json 로드
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 1: 기존 샘플 데이터 로드")
        print(f"{'─'*70}")
        
        if not self.sampled_data_path.exists():
            raise FileNotFoundError(f"❌ 샘플 데이터 없음: {self.sampled_data_path}\n"
                                    f"   먼저 run_comparison.py 실행하세요.")
        
        with open(self.sampled_data_path, 'r', encoding='utf-8') as f:
            self.sampled_data = json.load(f)
        
        # 메타데이터 출력
        metadata = self.sampled_data.get('metadata', {})
        print(f"   ✅ 로드 완료")
        print(f"      • 생성일: {metadata.get('created_at', 'N/A')}")
        print(f"      • Few-shot: {metadata.get('total_few_shot', 0)}건")
        print(f"      • Test: {metadata.get('total_test', 0)}건")
        
        return self
    
    
    def split_by_provider(self) -> 'EcosystemExperiment':
        """
        Step 2: test_data를 GCP/AWS로 분리
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 2: Provider별 데이터 분리")
        print(f"{'─'*70}")
        
        if self.sampled_data is None:
            raise ValueError("❌ 먼저 load_existing_data()를 실행하세요.")
        
        test_data = self.sampled_data.get('test_data', [])
        
        # Provider별 분리
        for item in test_data:
            provider = item.get('ProviderName', '').upper()
            if 'GCP' in provider or 'GOOGLE' in provider:
                self.gcp_data.append(item)
            elif 'AWS' in provider or 'AMAZON' in provider:
                self.aws_data.append(item)
        
        print(f"   ✅ 분리 완료")
        print(f"      • GCP 데이터: {len(self.gcp_data)}건")
        print(f"      • AWS 데이터: {len(self.aws_data)}건")
        
        if len(self.gcp_data) == 0:
            print(f"   ⚠️ GCP 데이터 없음! 전체 데이터로 테스트합니다.")
            self.gcp_data = test_data[:len(test_data)//2]
        
        if len(self.aws_data) == 0:
            print(f"   ⚠️ AWS 데이터 없음! 전체 데이터로 테스트합니다.")
            self.aws_data = test_data[len(test_data)//2:]
        
        return self
    
    
    def _get_system_template(self) -> str:
        """
        시스템 컨텍스트 템플릿 (데이터 없이 순수 템플릿만)
        
        핵심: {provider}와 {test_data} 플레이스홀더 포함
        
        Returns:
            str: 패턴 정의 + 컬럼 설명 + 비용 계산 기준 + 출력 형식
        """
        return """당신은 클라우드 FinOps 전문가입니다.
기업의 클라우드 비용 최적화를 위해 리소스 낭비 패턴을 분석합니다.

## 낭비 패턴 정의

### 패턴 1: 과다 프로비저닝 (Over-Provisioning)
- 정의: 할당된 리소스 대비 실제 사용률이 낮은 상태
- 탐지 기준:
  - CPU 사용률 < 30% (연속 24시간 이상)
  - Memory 사용률 < 30% (연속 24시간 이상)
- 대상: Compute 서비스 (VM, Container, Serverless)
- 조치: 인스턴스 다운사이징, 적정 스펙 재산정

### 패턴 2: 미사용 리소스 (Unused Resources)
- 정의: 생성 후 사용되지 않거나 방치된 리소스
- 탐지 기준:
  - 조건 A: CommitmentDiscountStatus = 'Unused' (예약 인스턴스 미사용)
  - 조건 B: 연속 72시간 이상 Zero Usage (EffectiveCost=0, ConsumedQuantity=0)
- 조치: 리소스 삭제, 예약 인스턴스 재할당

## 데이터 컬럼 설명
- ResourceId: 리소스 고유 식별자
- ProviderName: 클라우드 제공자 (GCP/AWS)
- ServiceName: 서비스명
- ResourceType: 리소스 유형
- TotalHourlyCost: 시간당 비용 (USD)
- AvgCPUUsage: 평균 CPU 사용률 (0~1, GCP만 해당)
- AvgMemoryUsage: 평균 Memory 사용률 (0~1, GCP만 해당)
- PredictedCPUClass: 예측된 CPU 등급 (Low/Medium/High, AWS만 해당)
- PredictedMemoryClass: 예측된 Memory 등급 (Low/Medium/High, AWS만 해당)
- ConsecutiveHours: 패턴 지속 시간
- ConsecutiveZeroHours: Zero Usage 지속 시간
- CommitmentDiscountStatus: 예약 할인 상태

## 비용 계산 기준
- TotalHourlyCost: 시간당 비용 (USD)
- 월간 비용 계산: TotalHourlyCost × 24시간 × 30일 = TotalHourlyCost × 720
- 예상 월간 절감액: (낭비 비율) × TotalHourlyCost × 720
- 모든 절감액은 반드시 **월간(Monthly)** 기준 USD로 출력

## 분석 요청

아래는 **{provider}** 클라우드 리소스 데이터입니다.
위에서 정의한 패턴 기준으로 분석하여 다음을 수행하세요:

1. **패턴 탐지**: 각 리소스가 낭비 패턴에 해당하는지 판단
2. **판단 근거**: 왜 그렇게 판단했는지 설명
3. **최적화 제안**: 구체적인 조치 방안 제시
4. **예상 절감액**: 월간 예상 절감 금액 (USD)
   - 계산식: TotalHourlyCost × 720 × 낭비비율
5. **우선순위**: High/Medium/Low 분류

### {provider} 리소스 데이터
{test_data}

### 출력 형식
반드시 아래 JSON 형식으로만 응답하세요. 다른 텍스트 없이 JSON만 출력하세요:

```json
{{
  "analysis_summary": {{
    "total_analyzed": 0,
    "over_provisioned_count": 0,
    "unused_count": 0,
    "normal_count": 0,
    "estimated_monthly_savings_usd": 0.0
  }},
  "resource_analysis": [
    {{
      "resource_id": "string",
      "provider": "{provider}",
      "pattern_detected": "over_provisioned | unused | normal",
      "confidence": "High | Medium | Low",
      "reasoning": "string",
      "recommended_action": "string",
      "estimated_monthly_savings_usd": 0.0,
      "priority": "High | Medium | Low"
    }}
  ],
  "top_recommendations": [
    "우선 조치 사항 1",
    "우선 조치 사항 2",
    "우선 조치 사항 3"
  ]
}}
```"""
    
    
    def build_prompts(self) -> 'EcosystemExperiment':
        """
        Step 3: GCP/AWS 각각의 프롬프트 생성
        
        핵심: 순수 템플릿에 {provider}와 {test_data}를 각각 주입
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 3: Provider별 프롬프트 생성")
        print(f"{'─'*70}")
        
        # 순수 템플릿 로드 (데이터 없음)
        template = self._get_system_template()
        
        # GCP 프롬프트 생성: {provider} → GCP, {test_data} → GCP 데이터
        gcp_data_str = json.dumps(self.gcp_data, ensure_ascii=False, indent=2)
        self.gcp_prompt = template.replace('{provider}', 'GCP').replace('{test_data}', gcp_data_str)
        
        # AWS 프롬프트 생성: {provider} → AWS, {test_data} → AWS 데이터
        aws_data_str = json.dumps(self.aws_data, ensure_ascii=False, indent=2)
        self.aws_prompt = template.replace('{provider}', 'AWS').replace('{test_data}', aws_data_str)
        
        print(f"   ✅ 프롬프트 생성 완료")
        print(f"      • GCP 프롬프트: {len(self.gcp_prompt):,}자 (데이터 {len(self.gcp_data)}건)")
        print(f"      • AWS 프롬프트: {len(self.aws_prompt):,}자 (데이터 {len(self.aws_data)}건)")
        
        return self
    
    
    def call_gemini_for_gcp(self) -> 'EcosystemExperiment':
        """
        Step 4-1: GCP 데이터 → Gemini API 호출
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 4-1: GCP 데이터 → Gemini 분석")
        print(f"{'─'*70}")
        
        if self.gcp_prompt is None:
            raise ValueError("❌ 먼저 build_prompts()를 실행하세요.")
        
        try:
            # Gemini 클라이언트 초기화
            self.gemini_client = GeminiClient(self.config_path)
            
            # API 호출
            print(f"   🔄 Gemini API 호출 중...")
            response = self.gemini_client.call_with_retry(self.gcp_prompt)
            
            # 결과 저장
            self.results['gcp_gemini']['response'] = response
            self.results['gcp_gemini']['metrics'] = self.gemini_client.get_metrics()
            
            # JSON 파싱
            parsed = self.gemini_client.parse_json_response(response)
            self.results['gcp_gemini']['parsed'] = parsed
            
            # 결과 출력
            metrics = self.results['gcp_gemini']['metrics']
            print(f"   ✅ Gemini 호출 성공")
            print(f"      • 응답 시간: {metrics.get('response_time', 0):.2f}초")
            print(f"      • 입력 토큰: {metrics.get('input_tokens', 0):,}")
            print(f"      • 출력 토큰: {metrics.get('output_tokens', 0):,}")
            
            if parsed:
                summary = parsed.get('analysis_summary', {})
                print(f"      • 분석 리소스: {summary.get('total_analyzed', 0)}건")
                print(f"      • 예상 절감액: ${summary.get('estimated_monthly_savings_usd', 0):,.2f}/월")
            else:
                print(f"   ⚠️ JSON 파싱 실패")
                
        except Exception as e:
            print(f"   ❌ Gemini 호출 실패: {e}")
            self.results['gcp_gemini']['metrics'] = {'error': str(e)}
        
        return self
    
    
    def call_claude_for_aws(self) -> 'EcosystemExperiment':
        """
        Step 4-2: AWS 데이터 → Claude API 호출
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 4-2: AWS 데이터 → Claude 분석")
        print(f"{'─'*70}")
        
        if self.aws_prompt is None:
            raise ValueError("❌ 먼저 build_prompts()를 실행하세요.")
        
        try:
            # Claude 클라이언트 초기화
            self.claude_client = ClaudeClient(self.config_path)
            
            # API 호출
            print(f"   🔄 Claude API 호출 중...")
            response = self.claude_client.call_with_retry(self.aws_prompt)
            
            # 결과 저장
            self.results['aws_claude']['response'] = response
            self.results['aws_claude']['metrics'] = self.claude_client.get_metrics()
            
            # JSON 파싱
            parsed = self.claude_client.parse_json_response(response)
            self.results['aws_claude']['parsed'] = parsed
            
            # 결과 출력
            metrics = self.results['aws_claude']['metrics']
            print(f"   ✅ Claude 호출 성공")
            print(f"      • 응답 시간: {metrics.get('response_time', 0):.2f}초")
            print(f"      • 입력 토큰: {metrics.get('input_tokens', 0):,}")
            print(f"      • 출력 토큰: {metrics.get('output_tokens', 0):,}")
            
            if parsed:
                summary = parsed.get('analysis_summary', {})
                print(f"      • 분석 리소스: {summary.get('total_analyzed', 0)}건")
                print(f"      • 예상 절감액: ${summary.get('estimated_monthly_savings_usd', 0):,.2f}/월")
            else:
                print(f"   ⚠️ JSON 파싱 실패")
                
        except Exception as e:
            print(f"   ❌ Claude 호출 실패: {e}")
            self.results['aws_claude']['metrics'] = {'error': str(e)}
        
        return self
    
    
    def compare_results(self) -> 'EcosystemExperiment':
        """
        Step 5: 결과 비교
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 5: 결과 비교")
        print(f"{'─'*70}")
        
        # 메트릭 비교 테이블
        print(f"\n   📊 성능 비교:")
        print(f"   {'─'*50}")
        print(f"   {'메트릭':<20} {'GCP-Gemini':>15} {'AWS-Claude':>15}")
        print(f"   {'─'*50}")
        
        gcp_metrics = self.results['gcp_gemini'].get('metrics', {})
        aws_metrics = self.results['aws_claude'].get('metrics', {})
        
        # 응답 시간
        gcp_time = gcp_metrics.get('response_time', 0)
        aws_time = aws_metrics.get('response_time', 0)
        print(f"   {'응답 시간 (초)':<20} {gcp_time:>15.2f} {aws_time:>15.2f}")
        
        # 토큰
        gcp_tokens = gcp_metrics.get('input_tokens', 0) + gcp_metrics.get('output_tokens', 0)
        aws_tokens = aws_metrics.get('input_tokens', 0) + aws_metrics.get('output_tokens', 0)
        print(f"   {'총 토큰':<20} {gcp_tokens:>15,} {aws_tokens:>15,}")
        
        # 입력 데이터 수
        print(f"   {'입력 데이터 (건)':<20} {len(self.gcp_data):>15} {len(self.aws_data):>15}")
        
        # 예상 절감액
        gcp_parsed = self.results['gcp_gemini'].get('parsed', {})
        aws_parsed = self.results['aws_claude'].get('parsed', {})
        
        gcp_savings = 0
        aws_savings = 0
        
        if gcp_parsed:
            gcp_savings = gcp_parsed.get('analysis_summary', {}).get('estimated_monthly_savings_usd', 0)
        if aws_parsed:
            aws_savings = aws_parsed.get('analysis_summary', {}).get('estimated_monthly_savings_usd', 0)
        
        print(f"   {'예상 절감액 ($/월)':<20} {gcp_savings:>15,.2f} {aws_savings:>15,.2f}")
        print(f"   {'─'*50}")
        
        # 비교 결과 저장
        self.results['comparison'] = {
            'gcp_gemini': {
                'response_time': gcp_time,
                'total_tokens': gcp_tokens,
                'estimated_savings': gcp_savings,
                'data_count': len(self.gcp_data)
            },
            'aws_claude': {
                'response_time': aws_time,
                'total_tokens': aws_tokens,
                'estimated_savings': aws_savings,
                'data_count': len(self.aws_data)
            }
        }
        
        return self
    
    
    def save_results(self) -> 'EcosystemExperiment':
        """
        Step 6: 결과 저장
        
        Returns:
            self (메서드 체이닝)
        """
        print(f"\n{'─'*70}")
        print(f"📌 Step 6: 결과 저장")
        print(f"{'─'*70}")
        
        # JSON 저장
        json_path = self.output_dir / f'ecosystem_experiment_{self.run_timestamp}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2, default=str)
        print(f"   📄 JSON: {json_path}")
        
        # 프롬프트 저장 (디버깅용)
        gcp_prompt_path = self.output_dir / f'gcp_prompt_{self.run_timestamp}.txt'
        with open(gcp_prompt_path, 'w', encoding='utf-8') as f:
            f.write(self.gcp_prompt)
        
        aws_prompt_path = self.output_dir / f'aws_prompt_{self.run_timestamp}.txt'
        with open(aws_prompt_path, 'w', encoding='utf-8') as f:
            f.write(self.aws_prompt)
        
        print(f"   📄 GCP 프롬프트: {gcp_prompt_path}")
        print(f"   📄 AWS 프롬프트: {aws_prompt_path}")
        
        print(f"\n   ✅ 저장 완료!")
        
        return self
    
    
    def run(self) -> Dict:
        """
        전체 실험 실행
        
        Returns:
            dict: 실험 결과
        """
        print("\n" + "="*70)
        print("🚀 생태계 시너지 실험 시작")
        print("="*70)
        
        (self
         .load_existing_data()
         .split_by_provider()
         .build_prompts()
         .call_gemini_for_gcp()
         .call_claude_for_aws()
         .compare_results()
         .save_results())
        
        print("\n" + "="*70)
        print("🎉 실험 완료!")
        print("="*70)
        
        return self.results


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("🔬 생태계 시너지 실험 (Ecosystem Synergy Experiment)")
    print("="*70)
    print("📌 논문: LLM 기반 클라우드 FinOps 자동화 시스템")
    print("📌 목적: GCP-Gemini vs AWS-Claude 생태계 조합 효과 검증")
    print("📌 핵심: GCP 데이터 → Gemini만, AWS 데이터 → Claude만")
    print("="*70)
    
    # 실험 생성 및 실행
    experiment = EcosystemExperiment('config/focus_config.yaml')
    results = experiment.run()
    
    print("\n🎉 모든 작업 완료!")