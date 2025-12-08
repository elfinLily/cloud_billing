# -*- coding: utf-8 -*-
"""
AWS/GCP 분리 분석 스크립트
"""

import json
from pathlib import Path


def analyze_by_provider():
    """최신 결과 파일에서 AWS/GCP 분리 분석"""
    
    output_dir = Path('results/llm_comparison')
    
    # 최신 파일 찾기
    gemini_files = sorted(output_dir.glob('gemini_response_*.json'), reverse=True)
    claude_files = sorted(output_dir.glob('claude_response_*.json'), reverse=True)
    
    if not gemini_files or not claude_files:
        print("❌ 결과 파일이 없습니다.")
        return
    
    gemini_path = gemini_files[0]
    claude_path = claude_files[0]
    
    print("="*70)
    print("📊 AWS/GCP 분리 분석")
    print("="*70)
    print(f"   Gemini: {gemini_path.name}")
    print(f"   Claude: {claude_path.name}")
    
    # 데이터 로드
    with open(gemini_path, 'r', encoding='utf-8') as f:
        gemini_data = json.load(f)
    
    with open(claude_path, 'r', encoding='utf-8') as f:
        claude_data = json.load(f)
    
    # 분석 함수
    def analyze_parsed(parsed, llm_name):
        if not parsed:
            print(f"\n   ⚠️ {llm_name}: 파싱된 데이터 없음")
            return
        
        resources = parsed.get('resource_analysis', [])
        
        aws_resources = [r for r in resources if r.get('provider') == 'AWS']
        gcp_resources = [r for r in resources if r.get('provider') == 'GCP']
        
        def calc_stats(res_list):
            over_prov = len([r for r in res_list if r.get('pattern_detected') == 'over_provisioned'])
            unused = len([r for r in res_list if r.get('pattern_detected') == 'unused'])
            normal = len([r for r in res_list if r.get('pattern_detected') == 'normal'])
            savings = sum(r.get('estimated_monthly_savings_usd', 0) for r in res_list)
            return {
                'total': len(res_list),
                'over_provisioned': over_prov,
                'unused': unused,
                'normal': normal,
                'savings': savings
            }
        
        aws_stats = calc_stats(aws_resources)
        gcp_stats = calc_stats(gcp_resources)
        
        print(f"\n{'─'*70}")
        print(f"🤖 {llm_name}")
        print(f"{'─'*70}")
        print(f"{'항목':<25} {'AWS':>15} {'GCP':>15}")
        print(f"{'─'*70}")
        print(f"{'분석 리소스 수':<25} {aws_stats['total']:>15} {gcp_stats['total']:>15}")
        print(f"{'과다 프로비저닝':<25} {aws_stats['over_provisioned']:>15} {gcp_stats['over_provisioned']:>15}")
        print(f"{'미사용 리소스':<25} {aws_stats['unused']:>15} {gcp_stats['unused']:>15}")
        print(f"{'정상':<25} {aws_stats['normal']:>15} {gcp_stats['normal']:>15}")
        print(f"{'예상 절감액 ($/월)':<25} {aws_stats['savings']:>15,.2f} {gcp_stats['savings']:>15,.2f}")
        
        return {'aws': aws_stats, 'gcp': gcp_stats}
    
    # Gemini 분석
    gemini_stats = analyze_parsed(gemini_data.get('parsed'), 'Gemini')
    
    # Claude 분석
    claude_stats = analyze_parsed(claude_data.get('parsed'), 'Claude')
    
    # 비교 테이블
    if gemini_stats and claude_stats:
        print(f"\n{'='*70}")
        print("📊 Gemini vs Claude 비교 (Provider별)")
        print(f"{'='*70}")
        
        print(f"\n[AWS]")
        print(f"{'항목':<25} {'Gemini':>15} {'Claude':>15}")
        print(f"{'─'*55}")
        print(f"{'분석 리소스 수':<25} {gemini_stats['aws']['total']:>15} {claude_stats['aws']['total']:>15}")
        print(f"{'과다 프로비저닝':<25} {gemini_stats['aws']['over_provisioned']:>15} {claude_stats['aws']['over_provisioned']:>15}")
        print(f"{'미사용 리소스':<25} {gemini_stats['aws']['unused']:>15} {claude_stats['aws']['unused']:>15}")
        print(f"{'예상 절감액 ($/월)':<25} {gemini_stats['aws']['savings']:>15,.2f} {claude_stats['aws']['savings']:>15,.2f}")
        
        print(f"\n[GCP]")
        print(f"{'항목':<25} {'Gemini':>15} {'Claude':>15}")
        print(f"{'─'*55}")
        print(f"{'분석 리소스 수':<25} {gemini_stats['gcp']['total']:>15} {claude_stats['gcp']['total']:>15}")
        print(f"{'과다 프로비저닝':<25} {gemini_stats['gcp']['over_provisioned']:>15} {claude_stats['gcp']['over_provisioned']:>15}")
        print(f"{'미사용 리소스':<25} {gemini_stats['gcp']['unused']:>15} {claude_stats['gcp']['unused']:>15}")
        print(f"{'예상 절감액 ($/월)':<25} {gemini_stats['gcp']['savings']:>15,.2f} {claude_stats['gcp']['savings']:>15,.2f}")
    
    print(f"\n{'='*70}")
    print("✅ 분석 완료!")
    print(f"{'='*70}")


if __name__ == "__main__":
    analyze_by_provider()