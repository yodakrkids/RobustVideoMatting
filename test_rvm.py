# test_rvm.py 파일 생성
import torch
from model import MattingNetwork

# 모델 로드 테스트
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"사용 중인 디바이스: {device}")

try:
    model = MattingNetwork('mobilenetv3').eval().to(device)
    model.load_state_dict(torch.load('model/rvm_mobilenetv3.pth', map_location=device))
    print("✓ 모델 로드 성공!")
except Exception as e:
    print(f"✗ 모델 로드 실패: {e}")