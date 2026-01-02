# -*- coding: utf-8 -*-
"""
LLM 비교 실행기 (Run Comparison)

============================================================
주요 기능:
============================================================
1. 데이터 샘플링 (Few-shot + Test)
2. 프롬프트 빌드
3. Gemini / Claude API 호출
4. 응답 비교 및 평가
5. 결과 저장 (JSON, CSV)

============================================================
실행 순서:
============================================================
DataSampler → PromptBuilder → GeminiClient/ClaudeClient
→ ResponseEvaluator → 결과 저장

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
"""

import json
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

from data_sampler import DataSampler
from prompt_builder import PromptBuilder
from gemini_client import GeminiClient
from claude_client import ClaudeClient


class LLMComparisonRunner:
    """
    LLM 비교 실행기
    
    ============================================================
    파이프라인:
    ============================================================
    1. 샘플링: 탐지 결과에서 Few-shot/Test 데이터 추출
    2. 프롬프트: 동일 프롬프트 생성
    3. API 호출: Gemini, Claude 각각 호출
    4. 평가: 응답 품질, 속도, 비용 비교
    5. 저장: 결과 파일 저장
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
        
        self.config_path = config_path
        llm_config = self.config.get('llm_comparison', {})
        
        # ============================================================
        # 출력 경로 (config 기반)
        # ============================================================
        self.output_dir = Path(llm_config.get('output_dir', 'results/llm_comparison'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # ============================================================
        # 컴포넌트 (지연 초기화)
        # ============================================================
        self.sampler = None
        self.prompt_builder = None
        self.gemini_client = None
        self.claude_client = None
        
        # ============================================================
        # 결과 저장
        # ============================================================
        self.sampled_data = None
        self.prompt = None
        self.results = {
            'gemini': {'response': None, 'parsed': None, 'metrics': None},
            'claude': {'response': None, 'parsed': None, 'metrics': None}
        }
        self.comparison = None
        
        # 실행 타임스탬프
        self.run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    
    def _print_header(self, title: str) -> None:
        """섹션 헤더 출력"""
        print(f"\n{'='*70}")
        print(f"🚀 {title}")
        print(f"{'='*70}")
    
    
    def _print_step(self, step: int, title: str) -> None:
        """단계 출력"""
        print(f"\n{'─'*70}")
        print(f"📌 Step {step}: {title}")
        print(f"{'─'*70}")
    
    
    def step1_sample_data(self, use_existing: bool = False) -> 'LLMComparisonRunner':
        """
        Step 1: 데이터 샘플링
        
        Args:
            use_existing: True면 기존 sampled_data.json 사용
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(1, "데이터 샘플링")
        
        sampled_path = self.output_dir / 'sampled_data.json'
        
        if use_existing and sampled_path.exists():
            # 기존 파일 사용
            print(f"   ℹ️ 기존 샘플 데이터 사용: {sampled_path}")
            with open(sampled_path, 'r', encoding='utf-8') as f:
                self.sampled_data = json.load(f)
        else:
            # 새로 샘플링
            self.sampler = DataSampler(self.config_path)
            self.sampled_data = self.sampler.run()
        
        # 요약
        metadata = self.sampled_data.get('metadata', {})
        print(f"\n   📊 샘플링 결과:")
        print(f"      • Few-shot: {metadata.get('total_few_shot', 0)}건")
        print(f"      • Test: {metadata.get('total_test', 0)}건")
        
        return self
    
    
    def step2_build_prompt(self) -> 'LLMComparisonRunner':
        """
        Step 2: 프롬프트 빌드
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(2, "프롬프트 빌드")
        
        if self.sampled_data is None:
            raise ValueError("❌ 먼저 step1_sample_data()를 실행하세요.")
        
        # 프롬프트 빌더 초기화
        self.prompt_builder = PromptBuilder(self.config_path)
        
        # Few-shot 예시 업데이트 (샘플링된 데이터 사용)
        if 'few_shot' in self.sampled_data:
            self.prompt_builder.few_shot_examples = self.sampled_data['few_shot']
        
        # 테스트 데이터로 프롬프트 빌드
        test_data = self.sampled_data.get('test_data', [])
        self.prompt = self.prompt_builder.build(test_data)
        
        # 통계
        stats = self.prompt_builder.get_prompt_stats(self.prompt)
        print(f"\n   📊 프롬프트 통계:")
        print(f"      • 문자 수: {stats['char_count']:,}")
        print(f"      • 추정 토큰: {stats['estimated_tokens']:,}")
        
        # 프롬프트 저장 (디버깅용)
        prompt_path = self.output_dir / f'prompt_{self.run_timestamp}.txt'
        self.prompt_builder.save_prompt(self.prompt, str(prompt_path))
        
        return self
    
    
    def step3_call_gemini(self) -> 'LLMComparisonRunner':
        """
        Step 3-1: Gemini API 호출
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(3, "Gemini API 호출")
        
        if self.prompt is None:
            raise ValueError("❌ 먼저 step2_build_prompt()를 실행하세요.")
        
        try:
            # 클라이언트 초기화
            self.gemini_client = GeminiClient(self.config_path)
            
            # API 호출
            response = self.gemini_client.call_with_retry(self.prompt)
            
            # 결과 저장
            self.results['gemini']['response'] = response
            self.results['gemini']['metrics'] = self.gemini_client.get_metrics()
            
            # JSON 파싱 시도
            parsed = self.gemini_client.parse_json_response(response)
            self.results['gemini']['parsed'] = parsed
            
            if parsed:
                print(f"   ✅ JSON 파싱 성공")
                summary = parsed.get('analysis_summary', {})
                print(f"      • 분석 리소스: {summary.get('total_analyzed', 0)}건")
                print(f"      • 예상 절감액: ${summary.get('estimated_monthly_savings_usd', 0):,.2f}/월")
            else:
                print(f"   ⚠️ JSON 파싱 실패 (원본 텍스트 저장됨)")
        
        except Exception as e:
            print(f"   ❌ Gemini 호출 실패: {e}")
            self.results['gemini']['metrics'] = {'error': str(e)}
        
        return self
    
    
    def step4_call_claude(self) -> 'LLMComparisonRunner':
        """
        Step 3-2: Claude API 호출
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(4, "Claude API 호출")
        
        if self.prompt is None:
            raise ValueError("❌ 먼저 step2_build_prompt()를 실행하세요.")
        
        try:
            # 클라이언트 초기화
            self.claude_client = ClaudeClient(self.config_path)
            
            # API 호출
            response = self.claude_client.call_with_retry(self.prompt)
            
            # 결과 저장
            self.results['claude']['response'] = response
            self.results['claude']['metrics'] = self.claude_client.get_metrics()
            
            # JSON 파싱 시도
            parsed = self.claude_client.parse_json_response(response)
            self.results['claude']['parsed'] = parsed
            
            if parsed:
                print(f"   ✅ JSON 파싱 성공")
                summary = parsed.get('analysis_summary', {})
                print(f"      • 분석 리소스: {summary.get('total_analyzed', 0)}건")
                print(f"      • 예상 절감액: ${summary.get('estimated_monthly_savings_usd', 0):,.2f}/월")
            else:
                print(f"   ⚠️ JSON 파싱 실패 (원본 텍스트 저장됨)")
        
        except Exception as e:
            print(f"   ❌ Claude 호출 실패: {e}")
            self.results['claude']['metrics'] = {'error': str(e)}
        
        return self
    
    
    def step5_compare_results(self) -> 'LLMComparisonRunner':
        """
        Step 4: 결과 비교
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(5, "결과 비교")
        
        gemini_metrics = self.results['gemini'].get('metrics', {})
        claude_metrics = self.results['claude'].get('metrics', {})
        
        gemini_parsed = self.results['gemini'].get('parsed', {})
        claude_parsed = self.results['claude'].get('parsed', {})
        
        # ============================================================
        # 비교 테이블 구성
        # ============================================================
        self.comparison = {
            'timestamp': self.run_timestamp,
            'metrics_comparison': {
                'response_time_sec': {
                    'gemini': gemini_metrics.get('response_time_sec', 0),
                    'claude': claude_metrics.get('response_time_sec', 0)
                },
                'input_tokens': {
                    'gemini': gemini_metrics.get('input_tokens', 0),
                    'claude': claude_metrics.get('input_tokens', 0)
                },
                'output_tokens': {
                    'gemini': gemini_metrics.get('output_tokens', 0),
                    'claude': claude_metrics.get('output_tokens', 0)
                },
                'total_tokens': {
                    'gemini': gemini_metrics.get('total_tokens', 0),
                    'claude': claude_metrics.get('total_tokens', 0)
                },
                'cost_usd': {
                    'gemini': gemini_metrics.get('cost_usd', 0),
                    'claude': claude_metrics.get('cost_usd', 0)
                }
            },
            'analysis_comparison': {
                'total_analyzed': {
                    'gemini': gemini_parsed.get('analysis_summary', {}).get('total_analyzed', 0) if gemini_parsed else 0,
                    'claude': claude_parsed.get('analysis_summary', {}).get('total_analyzed', 0) if claude_parsed else 0
                },
                'over_provisioned_count': {
                    'gemini': gemini_parsed.get('analysis_summary', {}).get('over_provisioned_count', 0) if gemini_parsed else 0,
                    'claude': claude_parsed.get('analysis_summary', {}).get('over_provisioned_count', 0) if claude_parsed else 0
                },
                'unused_count': {
                    'gemini': gemini_parsed.get('analysis_summary', {}).get('unused_count', 0) if gemini_parsed else 0,
                    'claude': claude_parsed.get('analysis_summary', {}).get('unused_count', 0) if claude_parsed else 0
                },
                'estimated_monthly_savings_usd': {
                    'gemini': sum(r.get('estimated_monthly_savings_usd', 0) for r in gemini_parsed.get('resource_analysis', [])) if gemini_parsed else 0,
                    'claude': sum(r.get('estimated_monthly_savings_usd', 0) for r in claude_parsed.get('resource_analysis', [])) if claude_parsed else 0
                }
            }
        }
        
        # ============================================================
        # 비교 결과 출력
        # ============================================================
        print(f"\n   📊 메트릭 비교:")
        print(f"   {'─'*50}")
        print(f"   {'항목':<25} {'Gemini':>12} {'Claude':>12}")
        print(f"   {'─'*50}")
        
        metrics = self.comparison['metrics_comparison']
        print(f"   {'응답 시간 (초)':<25} {metrics['response_time_sec']['gemini']:>12.2f} {metrics['response_time_sec']['claude']:>12.2f}")
        print(f"   {'입력 토큰':<25} {metrics['input_tokens']['gemini']:>12,} {metrics['input_tokens']['claude']:>12,}")
        print(f"   {'출력 토큰':<25} {metrics['output_tokens']['gemini']:>12,} {metrics['output_tokens']['claude']:>12,}")
        print(f"   {'총 토큰':<25} {metrics['total_tokens']['gemini']:>12,} {metrics['total_tokens']['claude']:>12,}")
        print(f"   {'비용 (USD)':<25} {metrics['cost_usd']['gemini']:>12.6f} {metrics['cost_usd']['claude']:>12.6f}")
        print(f"   {'─'*50}")
        
        print(f"\n   📊 분석 결과 비교:")
        print(f"   {'─'*50}")
        
        analysis = self.comparison['analysis_comparison']
        print(f"   {'분석 리소스 수':<25} {analysis['total_analyzed']['gemini']:>12} {analysis['total_analyzed']['claude']:>12}")
        print(f"   {'과다 프로비저닝':<25} {analysis['over_provisioned_count']['gemini']:>12} {analysis['over_provisioned_count']['claude']:>12}")
        print(f"   {'미사용 리소스':<25} {analysis['unused_count']['gemini']:>12} {analysis['unused_count']['claude']:>12}")
        print(f"   {'예상 절감액 ($/월)':<25} {analysis['estimated_monthly_savings_usd']['gemini']:>12,.2f} {analysis['estimated_monthly_savings_usd']['claude']:>12,.2f}")
        print(f"   {'─'*50}")

        # ============================================================
        # AWS/GCP 분리 분석 추가
        # ============================================================
        def analyze_by_provider(parsed, llm_name):
            if not parsed:
                return None
            
            resources = parsed.get('resource_analysis', [])
            
            result = {}
            for provider in ['AWS', 'GCP']:
                provider_res = [r for r in resources if r.get('provider') == provider]
                result[provider] = {
                    'total': len(provider_res),
                    'over_provisioned': len([r for r in provider_res if r.get('pattern_detected') == 'over_provisioned']),
                    'unused': len([r for r in provider_res if r.get('pattern_detected') == 'unused']),
                    'savings': sum(r.get('estimated_monthly_savings_usd', 0) for r in provider_res)
                }
            return result
        
        gemini_by_provider = analyze_by_provider(gemini_parsed, 'Gemini')
        claude_by_provider = analyze_by_provider(claude_parsed, 'Claude')
        
        # AWS/GCP 분리 출력
        print(f"\n   📊 AWS/GCP 분리 비교:")
        print(f"   {'─'*60}")
        
        for provider in ['AWS', 'GCP']:
            print(f"\n   [{provider}]")
            print(f"   {'항목':<20} {'Gemini':>15} {'Claude':>15}")
            print(f"   {'─'*50}")
            
            g = gemini_by_provider[provider] if gemini_by_provider else {}
            c = claude_by_provider[provider] if claude_by_provider else {}
            
            print(f"   {'분석 리소스 수':<20} {g.get('total', 0):>15} {c.get('total', 0):>15}")
            print(f"   {'과다 프로비저닝':<20} {g.get('over_provisioned', 0):>15} {c.get('over_provisioned', 0):>15}")
            print(f"   {'미사용 리소스':<20} {g.get('unused', 0):>15} {c.get('unused', 0):>15}")
            print(f"   {'예상 절감액 ($/월)':<20} {g.get('savings', 0):>15,.2f} {c.get('savings', 0):>15,.2f}")
        
        print(f"   {'─'*60}")
        
        return self
    
    
    def step6_save_results(self) -> 'LLMComparisonRunner':
        """
        Step 5: 결과 저장
        
        Returns:
            self (메서드 체이닝)
        """
        self._print_step(6, "결과 저장")
        
        # ============================================================
        # 1. Gemini 응답 저장
        # ============================================================
        gemini_path = self.output_dir / f'gemini_response_{self.run_timestamp}.json'
        with open(gemini_path, 'w', encoding='utf-8') as f:
            json.dump({
                'response_text': self.results['gemini'].get('response', ''),
                'parsed': self.results['gemini'].get('parsed'),
                'metrics': self.results['gemini'].get('metrics', {})
            }, f, indent=2, ensure_ascii=False)
        print(f"   ✅ Gemini 응답: {gemini_path}")
        
        # ============================================================
        # 2. Claude 응답 저장
        # ============================================================
        claude_path = self.output_dir / f'claude_response_{self.run_timestamp}.json'
        with open(claude_path, 'w', encoding='utf-8') as f:
            json.dump({
                'response_text': self.results['claude'].get('response', ''),
                'parsed': self.results['claude'].get('parsed'),
                'metrics': self.results['claude'].get('metrics', {})
            }, f, indent=2, ensure_ascii=False)
        print(f"   ✅ Claude 응답: {claude_path}")
        
        # ============================================================
        # 3. 비교 결과 저장
        # ============================================================
        comparison_path = self.output_dir / f'comparison_{self.run_timestamp}.json'
        with open(comparison_path, 'w', encoding='utf-8') as f:
            json.dump(self.comparison, f, indent=2, ensure_ascii=False)
        print(f"   ✅ 비교 결과: {comparison_path}")
        
        # ============================================================
        # 4. 비교 요약 CSV 저장
        # ============================================================
        summary_data = []
        
        metrics = self.comparison.get('metrics_comparison', {})
        analysis = self.comparison.get('analysis_comparison', {})
        
        for metric_name, values in metrics.items():
            summary_data.append({
                'category': 'metrics',
                'metric': metric_name,
                'gemini': values.get('gemini', 0),
                'claude': values.get('claude', 0)
            })
        
        for metric_name, values in analysis.items():
            summary_data.append({
                'category': 'analysis',
                'metric': metric_name,
                'gemini': values.get('gemini', 0),
                'claude': values.get('claude', 0)
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_csv_path = self.output_dir / f'comparison_summary_{self.run_timestamp}.csv'
        summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')
        print(f"   ✅ 비교 요약 CSV: {summary_csv_path}")
        
        # ============================================================
        # 5. 리소스별 분석 비교 CSV (있으면)
        # ============================================================
        gemini_parsed = self.results['gemini'].get('parsed', {})
        claude_parsed = self.results['claude'].get('parsed', {})
        
        if gemini_parsed and claude_parsed:
            gemini_resources = gemini_parsed.get('resource_analysis', [])
            claude_resources = claude_parsed.get('resource_analysis', [])
            
            if gemini_resources or claude_resources:
                # Gemini 결과
                gemini_df = pd.DataFrame(gemini_resources)
                if not gemini_df.empty:
                    gemini_df['llm'] = 'gemini'
                
                # Claude 결과
                claude_df = pd.DataFrame(claude_resources)
                if not claude_df.empty:
                    claude_df['llm'] = 'claude'
                
                # 합치기
                if not gemini_df.empty or not claude_df.empty:
                    combined_df = pd.concat([gemini_df, claude_df], ignore_index=True)
                    resource_csv_path = self.output_dir / f'resource_analysis_{self.run_timestamp}.csv'
                    combined_df.to_csv(resource_csv_path, index=False, encoding='utf-8-sig')
                    print(f"   ✅ 리소스 분석 CSV: {resource_csv_path}")
        
        return self
    
    
    def run(self, use_existing_samples: bool = False) -> Dict:
        """
        전체 파이프라인 실행
        
        Args:
            use_existing_samples: True면 기존 샘플 데이터 사용
        
        Returns:
            비교 결과 딕셔너리
        """
        self._print_header("LLM 비교 실행기")
        print(f"   📅 실행 시간: {self.run_timestamp}")
        print(f"   📂 출력 경로: {self.output_dir}")
        
        # 파이프라인 실행
        self.step1_sample_data(use_existing=use_existing_samples)
        self.step2_build_prompt()
        self.step3_call_gemini()
        self.step4_call_claude()
        self.step5_compare_results()
        self.step6_save_results()
        
        # 완료
        self._print_header("실행 완료")
        print(f"   📂 결과 파일: {self.output_dir}")
        
        return self.comparison
    
    
    def run_gemini_only(self, use_existing_samples: bool = False) -> Dict:
        """
        Gemini만 실행 (테스트용)
        
        Args:
            use_existing_samples: True면 기존 샘플 데이터 사용
        
        Returns:
            Gemini 결과 딕셔너리
        """
        self._print_header("Gemini Only 실행")
        
        self.step1_sample_data(use_existing=use_existing_samples)
        self.step2_build_prompt()
        self.step3_call_gemini()
        
        # 결과 저장
        gemini_path = self.output_dir / f'gemini_response_{self.run_timestamp}.json'
        with open(gemini_path, 'w', encoding='utf-8') as f:
            json.dump({
                'response_text': self.results['gemini'].get('response', ''),
                'parsed': self.results['gemini'].get('parsed'),
                'metrics': self.results['gemini'].get('metrics', {})
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n   ✅ 저장 완료: {gemini_path}")
        
        return self.results['gemini']
    
    
    def run_claude_only(self, use_existing_samples: bool = False) -> Dict:
        """
        Claude만 실행 (테스트용)
        
        Args:
            use_existing_samples: True면 기존 샘플 데이터 사용
        
        Returns:
            Claude 결과 딕셔너리
        """
        self._print_header("Claude Only 실행")
        
        self.step1_sample_data(use_existing=use_existing_samples)
        self.step2_build_prompt()
        self.step4_call_claude()
        
        # 결과 저장
        claude_path = self.output_dir / f'claude_response_{self.run_timestamp}.json'
        with open(claude_path, 'w', encoding='utf-8') as f:
            json.dump({
                'response_text': self.results['claude'].get('response', ''),
                'parsed': self.results['claude'].get('parsed'),
                'metrics': self.results['claude'].get('metrics', {})
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n   ✅ 저장 완료: {claude_path}")
        
        return self.results['claude']


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='LLM 비교 실행기')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'gemini', 'claude'],
                        help='실행 모드 (full/gemini/claude)')
    parser.add_argument('--use-existing', action='store_true',
                        help='기존 샘플 데이터 사용')
    parser.add_argument('--config', type=str, default='config/focus_config.yaml',
                        help='설정 파일 경로')
    
    args = parser.parse_args()
    
    # 실행기 초기화
    runner = LLMComparisonRunner(args.config)
    
    # 모드별 실행
    if args.mode == 'full':
        runner.run(use_existing_samples=args.use_existing)
    elif args.mode == 'gemini':
        runner.run_gemini_only(use_existing_samples=args.use_existing)
    elif args.mode == 'claude':
        runner.run_claude_only(use_existing_samples=args.use_existing)