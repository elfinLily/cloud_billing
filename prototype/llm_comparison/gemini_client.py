# -*- coding: utf-8 -*-
"""
Gemini API 클라이언트

============================================================
주요 기능:
============================================================
1. Gemini API 호출
2. 응답 시간/토큰 측정
3. 비용 계산

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
"""

import os
import time
import json
from typing import Dict, Optional
import google.generativeai as genai

from base_client import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """
    Gemini API 클라이언트
    
    ============================================================
    사용 모델: gemini-1.5-pro (config에서 설정)
    API 키: .env의 GEMINI_API_KEY
    ============================================================
    """
    
    # Gemini 1.5 Pro 가격 (USD per 1K tokens, 2024년 기준)
    PRICE_INPUT_PER_1K = 0.00125    # $1.25 / 1M tokens
    PRICE_OUTPUT_PER_1K = 0.005     # $5.00 / 1M tokens
    
    
    def __init__(self, config_path: str = 'config/focus_config.yaml'):
        """
        초기화
        
        Args:
            config_path: 설정 파일 경로
        """
        super().__init__(config_path)
        
        # ============================================================
        # API 키 설정
        # ============================================================
        api_key = self._get_api_key()
        if not api_key:
            raise ValueError("❌ GEMINI_API_KEY가 .env에 없습니다.")
        
        genai.configure(api_key=api_key)
        
        # ============================================================
        # 모델 설정
        # ============================================================
        model_config = self._get_model_config()
        self.model_name = model_config.get('model', 'gemini-2.5-flash')
        self.max_tokens = model_config.get('max_tokens', 4096)
        self.temperature = model_config.get('temperature', 0.1)
        
        # 모델 초기화
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config={
                'max_output_tokens': self.max_tokens,
                'temperature': self.temperature
            }
        )
        
        print(f"   ✅ Gemini 클라이언트 초기화: {self.model_name}")
    
    
    def _get_api_key(self) -> str:
        """
        .env에서 Gemini API 키 로드
        
        Returns:
            API 키 문자열
        """
        return os.getenv('GEMINI_API_KEY', '')
    
    
    def _get_model_config(self) -> Dict:
        """
        config에서 Gemini 설정 로드
        
        Returns:
            모델 설정 딕셔너리
        """
        return self.llm_config.get('gemini', {
            'model': 'gemini-1.5-pro',
            'max_tokens': 4096,
            'temperature': 0.1
        })
    
    
    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        API 호출 비용 계산
        
        Args:
            input_tokens: 입력 토큰 수
            output_tokens: 출력 토큰 수
        
        Returns:
            비용 (USD)
        """
        input_cost = (input_tokens / 1000) * self.PRICE_INPUT_PER_1K
        output_cost = (output_tokens / 1000) * self.PRICE_OUTPUT_PER_1K
        return round(input_cost + output_cost, 6)
    
    
    def call(self, prompt: str) -> str:
        """
        Gemini API 호출
        
        Args:
            prompt: 전체 프롬프트 문자열
        
        Returns:
            LLM 응답 문자열
        """
        print(f"\n   🤖 Gemini API 호출 중...")
        
        try:
            # ============================================================
            # API 호출 (시간 측정)
            # ============================================================
            start_time = time.time()
            
            response = self.model.generate_content(prompt)
            
            elapsed = time.time() - start_time
            
            # ============================================================
            # 응답 추출
            # ============================================================
            try:
                response_text = response.text
            except Exception:
                response_text = ""
            self.last_response = response_text
            
            # ============================================================
            # 토큰 사용량 (Gemini API에서 제공)
            # ============================================================
            # 토큰 사용량 (Gemini API에서 제공, 없을 수도 있음)
            # 토큰 사용량 - count_tokens 사용
            try:
                # 입력 토큰 계산
                input_tokens = self.model.count_tokens(prompt).total_tokens
                
                # 출력 토큰 계산
                output_tokens = self.model.count_tokens(response_text).total_tokens
            except Exception as e:
                print(f"      ⚠️ 토큰 계산 실패: {e}")
                # 대략적인 추정 (문자수 / 4)
                input_tokens = len(prompt) // 4
                output_tokens = len(response_text) // 4
            
            total_tokens = input_tokens + output_tokens
            
            # ============================================================
            # 메트릭 저장
            # ============================================================
            self.last_metrics = {
                'model': self.model_name,
                'response_time_sec': round(elapsed, 2),
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': total_tokens,
                'cost_usd': self._calculate_cost(input_tokens, output_tokens)
            }
            
            print(f"      ✅ 응답 완료: {elapsed:.2f}초, {total_tokens} tokens")
            
            return response_text
        
        except Exception as e:
            print(f"      ❌ API 호출 실패: {e}")
            self.last_metrics = {
                'model': self.model_name,
                'response_time_sec': 0,
                'input_tokens': 0,
                'output_tokens': 0,
                'total_tokens': 0,
                'cost_usd': 0,
                'error': str(e)
            }
            return ""
    
    
    def call_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """
        재시도 로직 포함 API 호출
        
        Args:
            prompt: 프롬프트 문자열
            max_retries: 최대 재시도 횟수
        
        Returns:
            LLM 응답 문자열
        """
        for attempt in range(max_retries):
            response = self.call(prompt)
            if response:
                return response
            
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                print(f"      ⏳ {wait_time}초 후 재시도 ({attempt + 2}/{max_retries})...")
                time.sleep(wait_time)
        
        return ""