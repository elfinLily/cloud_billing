"""
LLM 클라이언트 베이스 클래스

============================================================
주요 기능:
============================================================
1. .env에서 API 키 로드
2. 공통 인터페이스 정의
3. 응답 시간/토큰 측정

============================================================
Author: Lily
Date: 2025-12
Purpose: 석사 논문 - LLM 기반 FinOps 자동화 시스템 성능 비교
"""

import os
import time
import json
import yaml
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dotenv import load_dotenv


class BaseLLMClient(ABC):
    """
    LLM 클라이언트 베이스 클래스 (추상 클래스)
    
    ============================================================
    공통 기능:
    ============================================================
    - .env 파일에서 API 키 로드
    - config에서 모델 설정 로드
    - 응답 시간 측정
    - 토큰 사용량 추적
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
        config_dir = Path(config_path).resolve().parent.parent
        env_path = config_dir / '.env'
        load_dotenv(env_path)

        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.llm_config = self.config.get('llm_comparison', {})
        
        # ============================================================
        # 결과 저장용
        # ============================================================
        self.last_response = None
        self.last_metrics = {
            'response_time_sec': 0,
            'input_tokens': 0,
            'output_tokens': 0,
            'total_tokens': 0,
            'cost_usd': 0
        }
    
    
    @abstractmethod
    def _get_api_key(self) -> str:
        """
        API 키 반환 (하위 클래스에서 구현)
        
        Returns:
            API 키 문자열
        """
        pass
    
    
    @abstractmethod
    def _get_model_config(self) -> Dict:
        """
        모델 설정 반환 (하위 클래스에서 구현)
        
        Returns:
            모델 설정 딕셔너리
        """
        pass
    
    
    @abstractmethod
    def call(self, prompt: str) -> str:
        """
        LLM API 호출 (하위 클래스에서 구현)
        
        Args:
            prompt: 전체 프롬프트 문자열
        
        Returns:
            LLM 응답 문자열
        """
        pass
    
    
    def _measure_time(self, func, *args, **kwargs):
        """
        함수 실행 시간 측정
        
        Args:
            func: 실행할 함수
            *args, **kwargs: 함수 인자
        
        Returns:
            (결과, 실행시간)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        return result, elapsed
    
    
    def parse_json_response(self, response: str) -> Optional[Dict]:
        import re
        
        try:
            # 1. ```json 블록 추출
            if '```json' in response:
                start = response.find('```json') + 7
                end = response.find('```', start)
                json_str = response[start:end].strip()
            elif '```' in response:
                start = response.find('```') + 3
                end = response.find('```', start)
                json_str = response[start:end].strip()
            else:
                # 2. { } 블록 직접 찾기
                match = re.search(r'\{[\s\S]*\}', response)
                if match:
                    json_str = match.group()
                else:
                    json_str = response.strip()
            
            # 3. 흔한 JSON 오류 수정
            json_str = re.sub(r',\s*}', '}', json_str)      # trailing comma }
            json_str = re.sub(r',\s*]', ']', json_str)      # trailing comma ]
            json_str = re.sub(r'"\s*\n\s*"', '", "', json_str)  # 줄바꿈 문제
            
            # 4. 잘린 JSON 복구 시도
            open_braces = json_str.count('{')
            close_braces = json_str.count('}')
            open_brackets = json_str.count('[')
            close_brackets = json_str.count(']')
            
            # 닫는 괄호 부족하면 추가
            json_str += '}' * (open_braces - close_braces)
            json_str += ']' * (open_brackets - close_brackets)
            
            return json.loads(json_str)
        
        except json.JSONDecodeError as e:
            print(f"   ⚠️ JSON 파싱 실패: {e}")
            print(f"   ⚠️ JSON 파싱 실패 (원본 텍스트 저장됨)")
            return None
        
        
    def get_metrics(self) -> Dict:
        """
        마지막 호출의 메트릭 반환
        
        Returns:
            메트릭 딕셔너리
        """
        return self.last_metrics.copy()