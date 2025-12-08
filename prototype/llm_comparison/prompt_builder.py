# -*- coding: utf-8 -*-
"""
프롬프트 빌더 (Prompt Builder)

============================================================
주요 기능:
============================================================
1. config/prompts/ 폴더에서 프롬프트 템플릿 로드
2. Few-shot 예시 포맷팅
3. 테스트 데이터 삽입
4. 최종 프롬프트 조립

============================================================
프롬프트 구조 (3-Part):
============================================================
[Part 1] System Context - 패턴 정의, 판단 기준
[Part 2] Few-shot Examples - 학습 예시 (Positive/Negative)
[Part 3] Task Template - 분석 요청 + 테스트 데이터

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
"""

import json
import yaml
from pathlib import Path
from typing import Dict, List, Optional


class PromptBuilder:
    """
    프롬프트 빌더
    
    ============================================================
    사용 예시:
    ============================================================
    builder = PromptBuilder('config/focus_config.yaml')
    prompt = builder.build(test_data)
    ============================================================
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
        
        llm_config = self.config.get('llm_comparison', {})
        prompts_config = llm_config.get('prompts', {})
        self.base_dir = Path(config_path).resolve().parent.parent
        # ============================================================
        # 프롬프트 파일 경로 (config 기반)
        # ============================================================
        self.system_context_path = self.base_dir / prompts_config.get(
            'system_context', 'config/prompts/system_context.txt'
        )
        self.few_shot_path = self.base_dir / prompts_config.get(
            'few_shot_examples', 'config/prompts/few_shot_examples.json'
        )
        self.task_template_path = self.base_dir / prompts_config.get(
            'task_template', 'config/prompts/task_template.txt'
        )
        
        # ============================================================
        # 프롬프트 컴포넌트
        # ============================================================
        self.system_context = ""
        self.few_shot_examples = {}
        self.task_template = ""
        
        # 로드
        self._load_templates()
    
    
    def _load_templates(self) -> None:
        """
        프롬프트 템플릿 파일 로드
        """
        print("\n" + "="*70)
        print("📄 프롬프트 템플릿 로드")
        print("="*70)
        
        # ============================================================
        # Part 1: System Context
        # ============================================================
        if self.system_context_path.exists():
            with open(self.system_context_path, 'r', encoding='utf-8') as f:
                self.system_context = f.read().strip()
            print(f"   ✅ System Context: {len(self.system_context):,} chars")
        else:
            print(f"   ❌ 파일 없음: {self.system_context_path}")
        
        # ============================================================
        # Part 2: Few-shot Examples
        # ============================================================
        if self.few_shot_path.exists():
            with open(self.few_shot_path, 'r', encoding='utf-8') as f:
                self.few_shot_examples = json.load(f)
            
            # 예시 개수 확인
            op_pos = len(self.few_shot_examples.get('over_provisioning', {}).get('positive', []))
            op_neg = len(self.few_shot_examples.get('over_provisioning', {}).get('negative', []))
            un_pos = len(self.few_shot_examples.get('unused_resources', {}).get('positive', []))
            un_neg = len(self.few_shot_examples.get('unused_resources', {}).get('negative', []))
            
            print(f"   ✅ Few-shot Examples:")
            print(f"      • 과다 프로비저닝: Positive {op_pos}, Negative {op_neg}")
            print(f"      • 미사용 리소스: Positive {un_pos}, Negative {un_neg}")
        else:
            print(f"   ❌ 파일 없음: {self.few_shot_path}")
        
        # ============================================================
        # Part 3: Task Template
        # ============================================================
        if self.task_template_path.exists():
            with open(self.task_template_path, 'r', encoding='utf-8') as f:
                self.task_template = f.read().strip()
            print(f"   ✅ Task Template: {len(self.task_template):,} chars")
        else:
            print(f"   ❌ 파일 없음: {self.task_template_path}")
    
    
    def _format_few_shot_example(self, example: Dict, example_type: str) -> str:
        """
        단일 Few-shot 예시를 문자열로 포맷팅
        
        Args:
            example: 예시 딕셔너리
            example_type: 'positive' 또는 'negative'
        
        Returns:
            포맷팅된 문자열
        """
        data = example.get('data', {})
        judgment = example.get('judgment', '')
        reasoning = example.get('reasoning', '')
        
        # 데이터 JSON 문자열
        data_str = json.dumps(data, ensure_ascii=False, indent=2)
        
        # 포맷팅
        result = f"데이터:\n{data_str}\n"
        result += f"→ 판단: {judgment}\n"
        result += f"→ 이유: {reasoning}"
        
        # Positive인 경우 추가 정보
        if example_type == 'positive':
            action = example.get('recommended_action', '')
            savings = example.get('estimated_monthly_savings_usd', 0)
            if action:
                result += f"\n→ 권장 조치: {action}"
            if savings:
                result += f"\n→ 예상 월간 절감: ${savings:,.2f}"
        
        return result
    
    
    def _build_few_shot_section(self) -> str:
        """
        Few-shot 섹션 전체 빌드
        
        Returns:
            Few-shot 섹션 문자열
        """
        sections = []
        
        sections.append("## 학습 예시\n")
        
        # ============================================================
        # 과다 프로비저닝 예시
        # ============================================================
        op_examples = self.few_shot_examples.get('over_provisioning', {})
        
        # Positive
        op_positive = op_examples.get('positive', [])
        if op_positive:
            sections.append("### [과다 프로비저닝 - 탐지 대상 예시]")
            sections.append("다음은 과다 프로비저닝으로 판단되어야 하는 리소스입니다:\n")
            
            for i, example in enumerate(op_positive, 1):
                sections.append(f"**예시 {i}:**")
                sections.append(self._format_few_shot_example(example, 'positive'))
                sections.append("")
        
        # Negative
        op_negative = op_examples.get('negative', [])
        if op_negative:
            sections.append("### [과다 프로비저닝 - 정상 예시]")
            sections.append("다음은 정상으로 판단되어야 하는 리소스입니다:\n")
            
            for i, example in enumerate(op_negative, 1):
                sections.append(f"**예시 {i}:**")
                sections.append(self._format_few_shot_example(example, 'negative'))
                sections.append("")
        
        # ============================================================
        # 미사용 리소스 예시
        # ============================================================
        unused_examples = self.few_shot_examples.get('unused_resources', {})
        
        # Positive
        unused_positive = unused_examples.get('positive', [])
        if unused_positive:
            sections.append("### [미사용 리소스 - 탐지 대상 예시]")
            sections.append("다음은 미사용으로 판단되어야 하는 리소스입니다:\n")
            
            for i, example in enumerate(unused_positive, 1):
                sections.append(f"**예시 {i}:**")
                sections.append(self._format_few_shot_example(example, 'positive'))
                sections.append("")
        
        # Negative
        unused_negative = unused_examples.get('negative', [])
        if unused_negative:
            sections.append("### [미사용 리소스 - 정상 예시]")
            sections.append("다음은 정상으로 판단되어야 하는 리소스입니다:\n")
            
            for i, example in enumerate(unused_negative, 1):
                sections.append(f"**예시 {i}:**")
                sections.append(self._format_few_shot_example(example, 'negative'))
                sections.append("")
        
        return "\n".join(sections)
    
    
    def _format_test_data(self, test_data: List[Dict]) -> str:
        """
        테스트 데이터를 JSON 문자열로 포맷팅
        
        Args:
            test_data: 테스트 데이터 리스트
        
        Returns:
            JSON 문자열
        """
        # 불필요한 내부 컬럼 제거
        cleaned_data = []
        exclude_cols = ['_pattern_type', 'CostTier']
        
        for record in test_data:
            cleaned = {k: v for k, v in record.items() if k not in exclude_cols}
            cleaned_data.append(cleaned)
        
        return json.dumps(cleaned_data, ensure_ascii=False, indent=2)
    
    
    def build(self, test_data: List[Dict]) -> str:
        """
        최종 프롬프트 빌드
        
        Args:
            test_data: 테스트 데이터 리스트
        
        Returns:
            완성된 프롬프트 문자열
        """
        print("\n" + "="*70)
        print("🔧 프롬프트 빌드")
        print("="*70)
        
        # ============================================================
        # Part 1: System Context
        # ============================================================
        part1 = self.system_context
        print(f"   ✅ Part 1 (System): {len(part1):,} chars")
        
        # ============================================================
        # Part 2: Few-shot Examples
        # ============================================================
        part2 = self._build_few_shot_section()
        print(f"   ✅ Part 2 (Few-shot): {len(part2):,} chars")
        
        # ============================================================
        # Part 3: Task + Test Data
        # ============================================================
        test_data_str = self._format_test_data(test_data)
        part3 = self.task_template.replace('{test_data}', test_data_str)
        print(f"   ✅ Part 3 (Task): {len(part3):,} chars")
        print(f"      • 테스트 데이터: {len(test_data)}건")
        
        # ============================================================
        # 조립
        # ============================================================
        full_prompt = f"{part1}\n\n{part2}\n\n{part3}"
        
        print(f"\n   📊 최종 프롬프트: {len(full_prompt):,} chars")
        
        return full_prompt
    
    
    def build_from_sampled_file(self, sampled_data_path: str) -> str:
        """
        샘플링된 JSON 파일에서 프롬프트 빌드
        
        Args:
            sampled_data_path: sampled_data.json 경로
        
        Returns:
            완성된 프롬프트 문자열
        """
        # 샘플 데이터 로드
        with open(sampled_data_path, 'r', encoding='utf-8') as f:
            sampled_data = json.load(f)
        
        # Few-shot 예시 업데이트 (파일 대신 샘플 데이터 사용)
        if 'few_shot' in sampled_data:
            self.few_shot_examples = sampled_data['few_shot']
            print("   ℹ️ Few-shot 예시: sampled_data.json에서 로드")
        
        # 테스트 데이터 추출
        test_data = sampled_data.get('test_data', [])
        
        return self.build(test_data)
    
    
    def get_prompt_stats(self, prompt: str) -> Dict:
        """
        프롬프트 통계 반환
        
        Args:
            prompt: 프롬프트 문자열
        
        Returns:
            통계 딕셔너리
        """
        # 대략적인 토큰 수 추정 (영어: ~4 chars/token, 한국어: ~2 chars/token)
        # 혼합 텍스트이므로 ~3 chars/token 으로 추정
        estimated_tokens = len(prompt) // 3
        
        return {
            'char_count': len(prompt),
            'estimated_tokens': estimated_tokens,
            'line_count': prompt.count('\n') + 1
        }
    
    
    def save_prompt(self, prompt: str, output_path: str) -> None:
        """
        프롬프트를 파일로 저장 (디버깅/검토용)
        
        Args:
            prompt: 프롬프트 문자열
            output_path: 저장 경로
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(prompt)
        
        print(f"   💾 프롬프트 저장: {output_path}")


# ============================================================
# 메인 실행 (테스트용)
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 프롬프트 빌더 테스트")
    print("="*70)
    
    # 빌더 초기화
    builder = PromptBuilder('config/focus_config.yaml')
    
    # 샘플 데이터 파일이 있으면 사용
    sampled_path = Path('results/llm_comparison/sampled_data.json')
    
    if sampled_path.exists():
        prompt = builder.build_from_sampled_file(str(sampled_path))
    else:
        # 테스트용 더미 데이터
        test_data = [
            {
                "ResourceId": "test-vm-001",
                "ProviderName": "GCP",
                "ServiceName": "Compute Engine",
                "TotalHourlyCost": 0.15
            }
        ]
        prompt = builder.build(test_data)
    
    # 통계 출력
    stats = builder.get_prompt_stats(prompt)
    print(f"\n   📊 프롬프트 통계:")
    print(f"      • 문자 수: {stats['char_count']:,}")
    print(f"      • 추정 토큰: {stats['estimated_tokens']:,}")
    print(f"      • 라인 수: {stats['line_count']:,}")
    
    # 저장 (검토용)
    builder.save_prompt(prompt, 'results/llm_comparison/debug_prompt.txt')
    
    print("\n" + "="*70)
    print("✅ 테스트 완료!")
    print("="*70)